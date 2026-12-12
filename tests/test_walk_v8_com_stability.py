from dataclasses import replace
import unittest

import numpy as np

from dillo_mjx.deployment_walking_v2 import (
    DeployEvaluation,
    deploy_checkpoint_rank_v8,
    mirror_deploy_action,
)
from dillo_mjx.kinematic_gait_reference import (
    GAIT_STYLE_PRESETS,
    causal_phase_matched_gait_terms,
    effective_cadence_hz,
    omnidirectional_trot_reference,
)
from scripts import train_ppo_deploy_v8


def _make_report(
    speed: float = 0.35,
    vz_rms: float = 0.055,
    wxy_rms: float = 0.32,
    acom_rms: float = 2.20,
) -> DeployEvaluation:
    return DeployEvaluation(
        survived_fraction=1.0,
        command_speed_m_s=speed,
        forward_speed_m_s=speed,
        lateral_speed_m_s=0.002,
        yaw_rate_rad_s=0.004,
        heading_change_rad=0.03,
        lateral_drift_m=0.02,
        front_hip_amplitude_ratio=1.0,
        front_hip_measured_amplitude_ratio=1.0,
        front_rear_pose_rms_rad=0.04,
        stand_action_delta_rms=1.0e-4,
        stand_joint_velocity_rms_rad_s=2.0e-3,
        stand_body_angular_velocity_rms_rad_s=1.0e-3,
        stand_action_rms=0.04,
        front_rear_leg_length_error_m=0.004,
        stand_body_linear_velocity_rms_m_s=5.0e-4,
        stand_height_std_m=3.0e-4,
        moving_action_accel_rms_rad=0.025,
        moving_hf_energy_fraction=0.05,
        lr_joint_mean_rms_rad=0.025,
        lr_joint_amp_rms_rad=0.040,
        rear_hip_amp_rad=0.28,
        ik_orbit_score=0.74,
        moving_vz_rms_m_s=vz_rms,
        moving_roll_pitch_rate_rms_rad_s=wxy_rms,
        moving_com_accel_rms_m_s2=acom_rms,
    )


class WalkV8CoMStabilityTests(unittest.TestCase):
    def test_pll_phase_lock_rewards_true_cadence_and_penalizes_3_2hz_rushing(self):
        style = GAIT_STYLE_PRESETS["style_ab_glide"]
        cmd = np.array([0.38, 0.0, 0.0], dtype=np.float32)
        dt = 0.02
        f_ref = float(effective_cadence_hz(np, cmd, style))
        self.assertGreaterEqual(f_ref, 1.50)
        self.assertLessEqual(f_ref, 1.76)

        # 1) Following the true ~1.71 Hz reference orbit with PLL active
        true_scores = []
        prev_phase = np.float32(-1.0)
        phase = 0.12
        for _ in range(60):
            ref0 = omnidirectional_trot_reference(np, phase, cmd, style)
            ref1 = omnidirectional_trot_reference(
                np, (phase + f_ref * dt) % 1.0, cmd, style
            )
            q0 = ref0["joint_pos"]
            q1, feet1, c1 = (
                ref1["joint_pos"],
                ref1["foot_pos_body"],
                ref1["stance_mask"],
            )
            qd0 = (q1 - q0) / dt
            terms = causal_phase_matched_gait_terms(
                np,
                q_prev=q0,
                qd_prev=qd0,
                q_next=q1,
                feet_body_next=feet1,
                contact_next=c1,
                command=cmd,
                dt_s=dt,
                style=style,
                prev_phase=prev_phase,
            )
            prev_phase = terms["target_phase"]
            true_scores.append(
                0.5 * (float(terms["joint_score"]) + float(terms["foot_score"]))
            )
            phase = (phase + f_ref * dt) % 1.0

        # 2) Rushing the orbit at 3.20 Hz (Walk V7 cadence shortcut) with PLL active
        rushed_scores = []
        prev_phase = np.float32(-1.0)
        phase = 0.12
        f_rush = 3.20
        for _ in range(60):
            ref0 = omnidirectional_trot_reference(np, phase, cmd, style)
            ref1 = omnidirectional_trot_reference(
                np, (phase + f_rush * dt) % 1.0, cmd, style
            )
            q0 = ref0["joint_pos"]
            q1, feet1, c1 = (
                ref1["joint_pos"],
                ref1["foot_pos_body"],
                ref1["stance_mask"],
            )
            qd0 = (q1 - q0) / dt
            terms = causal_phase_matched_gait_terms(
                np,
                q_prev=q0,
                qd_prev=qd0,
                q_next=q1,
                feet_body_next=feet1,
                contact_next=c1,
                command=cmd,
                dt_s=dt,
                style=style,
                prev_phase=prev_phase,
            )
            prev_phase = terms["target_phase"]
            rushed_scores.append(
                0.5 * (float(terms["joint_score"]) + float(terms["foot_score"]))
            )
            phase = (phase + f_rush * dt) % 1.0

        mean_true = float(np.mean(true_scores))
        mean_rushed = float(np.mean(rushed_scores))
        self.assertGreater(mean_true, 0.985)
        self.assertLess(mean_rushed, 0.62)
        self.assertGreater(mean_true - mean_rushed, 0.38)

    def test_pll_left_right_turn_mirror_invariance(self):
        style = GAIT_STYLE_PRESETS["style_ab_glide"]
        dt = 0.02
        cmd_l = np.array([0.28, 0.0, 0.60], dtype=np.float32)
        cmd_r = np.array([0.28, 0.0, -0.60], dtype=np.float32)
        perm_legs = [1, 0, 3, 2]

        prev_l = np.float32(-1.0)
        prev_r = np.float32(-1.0)
        phi_l = 0.05
        f_ref = float(effective_cadence_hz(np, cmd_l, style))
        for _ in range(25):
            ref0_l = omnidirectional_trot_reference(
                np, phi_l, cmd_l, style
            )
            phi_next_l = (phi_l + f_ref * dt) % 1.0
            ref1_l = omnidirectional_trot_reference(
                np, phi_next_l, cmd_l, style
            )
            q0_l = ref0_l["joint_pos"]
            q1_l, feet1_l, c1_l = (
                ref1_l["joint_pos"],
                ref1_l["foot_pos_body"],
                ref1_l["stance_mask"],
            )
            qd0_l = (q1_l - q0_l) / dt

            # Exact DILLO CAD mirror reflection into right-turn state
            q0_r = mirror_deploy_action(np, q0_l)
            qd0_r = mirror_deploy_action(np, qd0_l)
            q1_r = mirror_deploy_action(np, q1_l)
            feet1_r = feet1_l[perm_legs].copy()
            feet1_r[:, 1] *= -1.0
            c1_r = c1_l[perm_legs]

            t_l = causal_phase_matched_gait_terms(
                np,
                q_prev=q0_l,
                qd_prev=qd0_l,
                q_next=q1_l,
                feet_body_next=feet1_l,
                contact_next=c1_l,
                command=cmd_l,
                dt_s=dt,
                style=style,
                prev_phase=prev_l,
            )
            t_r = causal_phase_matched_gait_terms(
                np,
                q_prev=q0_r,
                qd_prev=qd0_r,
                q_next=q1_r,
                feet_body_next=feet1_r,
                contact_next=c1_r,
                command=cmd_r,
                dt_s=dt,
                style=style,
                prev_phase=prev_r,
            )
            self.assertAlmostEqual(
                float(t_l["joint_score"]), float(t_r["joint_score"]), places=4
            )
            self.assertAlmostEqual(
                float(t_l["foot_score"]), float(t_r["foot_score"]), places=4
            )
            prev_l = t_l["target_phase"]
            prev_r = t_r["target_phase"]
            phi_l = phi_next_l

    def test_v8_checkpoint_rank_prefers_calm_torso_and_com(self):
        calm_suite = [
            _make_report(0.15, vz_rms=0.040, wxy_rms=0.25, acom_rms=1.8),
            _make_report(0.35, vz_rms=0.058, wxy_rms=0.33, acom_rms=2.3),
            _make_report(0.55, vz_rms=0.075, wxy_rms=0.42, acom_rms=3.0),
        ]
        bouncy_v7_like_suite = [
            _make_report(0.15, vz_rms=0.120, wxy_rms=0.78, acom_rms=4.8),
            _make_report(0.35, vz_rms=0.157, wxy_rms=1.07, acom_rms=6.0),
            _make_report(0.55, vz_rms=0.185, wxy_rms=1.22, acom_rms=7.1),
        ]
        mildly_wobbly_suite = [
            _make_report(0.15, vz_rms=0.055, wxy_rms=0.38, acom_rms=2.5),
            _make_report(0.35, vz_rms=0.080, wxy_rms=0.48, acom_rms=3.2),
            _make_report(0.55, vz_rms=0.095, wxy_rms=0.58, acom_rms=4.0),
        ]
        r_calm = deploy_checkpoint_rank_v8(calm_suite)
        r_mild = deploy_checkpoint_rank_v8(mildly_wobbly_suite)
        r_bouncy = deploy_checkpoint_rank_v8(bouncy_v7_like_suite)
        frozen_suite = [
            replace(
                _make_report(s, vz_rms=0.0, wxy_rms=0.0, acom_rms=0.0),
                forward_speed_m_s=0.0,
                heading_change_rad=0.0,
                lateral_drift_m=0.0,
                rear_hip_amp_rad=0.02,
                ik_orbit_score=0.25,
            )
            for s in (0.15, 0.35, 0.55)
        ]
        r_frozen = deploy_checkpoint_rank_v8(frozen_suite)
        self.assertEqual(len(r_calm), 41)
        self.assertGreater(r_calm, r_mild)
        self.assertGreater(r_mild, r_bouncy)
        self.assertGreater(r_bouncy, r_frozen)

    def test_train_ppo_deploy_v8_cli_defaults(self):
        args = train_ppo_deploy_v8.parse_args(["probe"])
        self.assertEqual(args.ik_gait_style, "style_ab_glide")
        self.assertTrue(args.ik_pll_lock)
        self.assertTrue(args.v8_selection_metrics)
        self.assertAlmostEqual(args.lin_z_weight, 6.5)
        self.assertAlmostEqual(args.ang_xy_weight, 0.50)
        self.assertAlmostEqual(args.com_accel_weight, 0.40)
        self.assertAlmostEqual(args.torso_ang_accel_weight, 0.30)
        self.assertAlmostEqual(args.touchdown_impact_weight, 0.55)
        self.assertAlmostEqual(args.com_glide_weight, 1.10)
        self.assertAlmostEqual(args.stuck_stance_max_s, 0.42)
        self.assertAlmostEqual(args.short_air_min_s, 0.17)


if __name__ == "__main__":
    unittest.main()
