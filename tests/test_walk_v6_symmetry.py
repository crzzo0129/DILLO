"""Unit tests for Walk V6 homologous Z2 half-period trot symmetry and straightness gates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from dillo_mjx.deployment_walking_v2 import (
    DeployEvaluation,
    deploy_checkpoint_rank_v6,
    homologous_lr_joint_metrics,
)
from dillo_mjx.walking_deploy_v2 import actor_mirror_consistency_scope
from scripts.train_ppo_deploy_v6 import parse_args as parse_v6_args


class WalkV6SymmetryTests(unittest.TestCase):
    def _report(self, speed: float = 0.35, **overrides) -> DeployEvaluation:
        base = dict(
            survived_fraction=1.0,
            command_speed_m_s=speed,
            forward_speed_m_s=speed,
            lateral_speed_m_s=0.0,
            yaw_rate_rad_s=0.005,
            heading_change_rad=0.03,
            lateral_drift_m=0.02,
            front_hip_amplitude_ratio=1.0,
            front_hip_measured_amplitude_ratio=1.0,
            front_rear_pose_rms_rad=0.03,
            front_rear_leg_length_error_m=0.003,
            stand_action_delta_rms=0.005,
            stand_joint_velocity_rms_rad_s=0.04,
            stand_body_angular_velocity_rms_rad_s=0.02,
            stand_body_linear_velocity_rms_m_s=0.005,
            stand_action_rms=0.03,
            stand_height_std_m=0.001,
            moving_action_accel_rms_rad=0.025,
            moving_hf_energy_fraction=0.07,
            lr_joint_mean_rms_rad=0.015,
            lr_joint_amp_rms_rad=0.025,
        )
        base.update(overrides)
        return DeployEvaluation(**base)

    def test_homologous_metrics_zero_for_half_period_shifted_trot_and_high_for_v5_limp(self):
        t = np.arange(300, dtype=np.float64) * 0.02
        freq = 1.6  # 1.6 Hz stride frequency
        w = 2.0 * np.pi * freq

        # True Z2 half-period symmetric diagonal trot:
        # FL (phase 0) & FR (phase pi) share identical waveforms shifted by T/2!
        # RL (phase pi) & RR (phase 0) share identical waveforms shifted by T/2 (with opposite hip sign vs front)!
        q_sym = np.zeros((len(t), 12), dtype=np.float64)
        for leg_i, (ph, hip_sign) in enumerate(((0.0, 1.0), (np.pi, 1.0), (np.pi, -1.0), (0.0, -1.0))):
            q_sym[:, 3 * leg_i + 0] = 0.02 * np.sin(w * t + ph)
            q_sym[:, 3 * leg_i + 1] = 0.90 + 0.25 * hip_sign * np.sin(w * t + ph)
            q_sym[:, 3 * leg_i + 2] = 1.15 + 0.22 * np.maximum(0.0, np.sin(w * t + ph))

        mean_rms_sym, amp_rms_sym = homologous_lr_joint_metrics(q_sym)
        self.assertLess(mean_rms_sym, 0.01)
        self.assertLess(amp_rms_sym, 0.01)

        # Compare against actual measured Walk V5 diagonal-stilt bifurcation if diagnostic file exists
        diag_path = Path(__file__).resolve().parents[1] / "results" / "walk_v5_gait_diag.json"
        if diag_path.is_file():
            doc = json.loads(diag_path.read_text(encoding="utf-8"))
            q_v5 = np.asarray(doc["q"][50:], dtype=np.float64)
            mean_rms_v5, amp_rms_v5 = homologous_lr_joint_metrics(q_v5)
            self.assertGreater(mean_rms_v5, 0.50)
            self.assertGreater(amp_rms_v5, 0.10)

    def test_v6_checkpoint_rank_strictly_rejects_diagonal_stilt_limp_and_yaw_drift(self):
        clean_suite = [self._report(s) for s in (0.15, 0.35, 0.55)]
        # Walk V5 failure mode: low HF energy (0.08), survival 1.0, front_rear_pose_rms 0.04,
        # BUT massive lr_joint_mean_rms_rad (0.55 rad) and +0.90 rad (+52 deg) heading drift!
        v5_limp_suite = [
            self._report(
                s,
                moving_hf_energy_fraction=0.05,  # even smoother FFT cannot rescue a drifting limp in V6!
                lr_joint_mean_rms_rad=0.55,
                lr_joint_amp_rms_rad=0.16,
                heading_change_rad=0.90,
                yaw_rate_rad_s=0.11,
                lateral_drift_m=0.85,
            )
            for s in (0.15, 0.35, 0.55)
        ]
        self.assertGreater(
            deploy_checkpoint_rank_v6(clean_suite),
            deploy_checkpoint_rank_v6(v5_limp_suite),
        )

    def test_bidirectional_actor_mirror_scope_computes_lr_and_fb_losses(self):
        loss_mod = SimpleNamespace(
            compute_ppo_loss=lambda params, norm, data, rng, ppo_network, **kw: (
                1.0,
                {"total_loss": 1.0},
            )
        )
        # Asymmetric policy stub returning constant biased action regardless of obs
        biased_action = np.array([[0.3, -0.1, -0.4, -0.3, 0.2, 0.5, 0.2, -0.2, 0.4, -0.2, 0.3, -0.4]], dtype=np.float32)
        ppo_net = SimpleNamespace(
            policy_network=SimpleNamespace(apply=lambda norm, p, obs: np.broadcast_to(biased_action, (obs.shape[0], 12))),
            parametric_action_distribution=SimpleNamespace(mode=lambda logits: logits),
        )
        obs = np.zeros((4, 720), dtype=np.float32)
        obs[:, 6] = 0.40  # straight forward command
        data = SimpleNamespace(observation=obs)

        with actor_mirror_consistency_scope(
            loss_mod,
            weight=1.80,
            fb_weight=0.45,
            bidirectional=True,
            array_module=np,
            stop_gradient=lambda x: x,
            action_scale=None,
        ):
            total, metrics = loss_mod.compute_ppo_loss(
                SimpleNamespace(policy=None), None, data, None, ppo_net
            )
        self.assertGreater(float(metrics["actor_mirror_consistency_loss"]), 0.10)
        self.assertGreater(float(metrics["actor_fb_mirror_consistency_loss"]), 0.10)
        self.assertGreater(float(total), 1.20)

    def test_v6_cli_defaults_disable_axle_nullspace_and_enable_z2_trot_symmetry(self):
        args = parse_v6_args(["probe"])
        self.assertFalse(args.axle_mean_balance)
        self.assertAlmostEqual(args.fore_aft_ema_tau_s, 0.50)
        self.assertGreaterEqual(args.lr_ema_pose_weight, 0.40)
        self.assertGreaterEqual(args.lr_ema_amp_weight, 0.20)
        self.assertGreaterEqual(args.four_leg_length_weight, 0.25)
        total_posture = (
            args.fore_aft_pose_weight
            + args.fore_aft_leg_length_weight
            + args.lr_ema_pose_weight
            + args.lr_ema_amp_weight
            + args.four_leg_length_weight
            + args.diag_foot_weight
        )
        self.assertLessEqual(total_posture, 2.20)
        self.assertGreaterEqual(args.track_sigma, 0.08)
        self.assertLessEqual(args.alive_bonus, 4.0)
        self.assertTrue(args.bidirectional_mirror)
        self.assertFalse(args.scale_aware_mirror)
        self.assertGreaterEqual(args.mirror_weight, 0.25)
        self.assertLessEqual(args.mirror_weight, 0.80)
        self.assertFalse(args.selection_deploy_perturbations)
        self.assertTrue(args.v6_selection_metrics)


if __name__ == "__main__":
    unittest.main()
