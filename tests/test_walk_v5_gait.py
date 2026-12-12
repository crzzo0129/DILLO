"""Unit tests for Walk V5 natural-cadence gait, FFT gating, and omnidirectional slope terrain."""

from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from dillo_mjx.deploy_terrain import (
    RoughTerrainConfig,
    composite_terrain_data,
    reference_terrain_data,
    surface_height,
)
from dillo_mjx.deployment_walking_v2 import (
    DeployEvaluation,
    deploy_checkpoint_rank_v5,
    joint_hf_energy_fraction,
)
from scripts.train_ppo_deploy_v5 import parse_args as parse_v5_args


class WalkV5MetricsAndTerrainTests(unittest.TestCase):
    def _clean_report(self, speed: float = 0.30, **overrides) -> DeployEvaluation:
        base = dict(
            survived_fraction=1.0,
            command_speed_m_s=speed,
            forward_speed_m_s=speed,
            lateral_speed_m_s=0.0,
            yaw_rate_rad_s=0.0,
            heading_change_rad=0.01,
            lateral_drift_m=0.01,
            front_hip_amplitude_ratio=1.0,
            front_hip_measured_amplitude_ratio=1.0,
            front_rear_pose_rms_rad=0.04,
            front_rear_leg_length_error_m=0.004,
            stand_action_delta_rms=0.005,
            stand_joint_velocity_rms_rad_s=0.05,
            stand_body_angular_velocity_rms_rad_s=0.02,
            stand_body_linear_velocity_rms_m_s=0.005,
            stand_action_rms=0.04,
            stand_height_std_m=0.001,
            moving_action_accel_rms_rad=0.025,
            moving_hf_energy_fraction=0.06,
        )
        base.update(overrides)
        return DeployEvaluation(**base)

    def test_fft_distinguishes_2hz_trot_from_7hz_vibration(self):
        dt = 0.02
        t = np.arange(400, dtype=np.float64)[:, None] * dt
        phases = np.array([[0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0]])
        natural_trot = 0.25 * np.sin(2.0 * np.pi * 2.1 * t + 2.0 * np.pi * phases)
        jitter_gait = 0.08 * np.sin(2.0 * np.pi * 6.9 * t + 2.0 * np.pi * phases)

        hf_trot = joint_hf_energy_fraction(natural_trot, dt)
        hf_jitter = joint_hf_energy_fraction(jitter_gait, dt)
        self.assertLess(hf_trot, 0.05)
        self.assertGreater(hf_jitter, 0.90)

    def test_v5_checkpoint_rank_rejects_high_frequency_vibration_and_jerk(self):
        clean_suite = [self._clean_report(s) for s in (0.10, 0.30, 0.60)]
        vibrating_suite = [
            self._clean_report(
                s,
                forward_speed_m_s=s,
                heading_change_rad=0.0,
                moving_hf_energy_fraction=0.85,
            )
            for s in (0.10, 0.30, 0.60)
        ]
        jerky_suite = [
            self._clean_report(
                s,
                moving_action_accel_rms_rad=0.16,
            )
            for s in (0.10, 0.30, 0.60)
        ]
        self.assertGreater(
            deploy_checkpoint_rank_v5(clean_suite),
            deploy_checkpoint_rank_v5(vibrating_suite),
        )
        self.assertGreater(
            deploy_checkpoint_rank_v5(clean_suite),
            deploy_checkpoint_rank_v5(jerky_suite),
        )

    def test_composite_terrain_omnidirectional_slope_and_flat_spawn_pad(self):
        slope_deg = 8.0
        span_m = 3.5
        rough_h = 0.038
        total_h = 2.4 * (span_m * math.tan(math.radians(slope_deg)) + rough_h + 0.05)
        cfg = RoughTerrainConfig(
            max_height_m=total_h,
            rough_max_height_m=rough_h,
            slope_max_deg=10.0,
            slope_probability=0.50,
            slope_span_m=span_m,
        )
        cfg.validate()
        noise = np.full((cfg.grid_size, cfg.grid_size), 0.5, dtype=np.float32)

        # Azimuth = 0 -> uphill along +X, downhill along -X, flat spawn pad at origin
        data_x = composite_terrain_data(np, noise, 0.0, slope_deg, 0.0, cfg)
        self.assertTrue(np.all((data_x >= 0.0) & (data_x <= 1.0)))

        z0 = float(surface_height(np, np.array([0.0, 0.0]), data_x, cfg))
        z_pad_edge = float(surface_height(np, np.array([0.30, 0.0]), data_x, cfg))
        z_up = float(surface_height(np, np.array([2.0, 0.0]), data_x, cfg))
        z_down = float(surface_height(np, np.array([-2.0, 0.0]), data_x, cfg))
        self.assertAlmostEqual(z0, 0.5 * total_h, places=4)
        self.assertAlmostEqual(z_pad_edge, z0, places=4)
        expected_delta = 2.0 * math.tan(math.radians(slope_deg))
        self.assertAlmostEqual(z_up - z0, expected_delta, delta=0.015)
        self.assertAlmostEqual(z_down - z0, -expected_delta, delta=0.015)

        # Reference terrain data uses rough_max_height_m (38 mm), not total_h (~1.39 m)
        ref = reference_terrain_data(cfg)
        z_span = float((ref.max() - ref.min()) * cfg.max_height_m)
        self.assertLessEqual(z_span, rough_h + 1.0e-3)
        self.assertGreater(z_span, 0.015)

    def test_v5_cli_defaults_preserve_abi_and_enable_structural_fixes(self):
        args = parse_v5_args(["probe"])
        self.assertEqual(args.command_stage, "mixed")
        self.assertTrue(args.omnidirectional_commands)
        self.assertTrue(args.domain_randomization)
        self.assertEqual(args.collision_model, "foot-spheres")
        self.assertAlmostEqual(args.terrain_max_height, 0.038)
        self.assertAlmostEqual(args.terrain_slope_max_deg, 10.0)
        self.assertAlmostEqual(args.fore_aft_ema_tau_s, 0.50)
        self.assertGreater(args.trot_phase_weight, 0.0)
        self.assertGreater(args.action_accel_weight, 0.0)
        self.assertTrue(args.command_aligned_lift)
        self.assertTrue(args.v5_selection_metrics)


if __name__ == "__main__":
    unittest.main()
