from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dillo_mjx.deployment_rolling_3d import (
    ROLLING_EFFECTIVE_ACTION_INDICES_3D,
)
from dillo_mjx.rolling_student_dr_ppo_3d import (
    controller_student_output_layer_name_3d,
    expand_ppo_actor_to_controller_3d,
    initialize_ppo_actor_from_student_3d,
    tanh_normal_scale_logit_3d,
)
from dillo_mjx.wrappers_rolling_student_dr_3d import (
    select_reset_lanes_rolling_3d,
)
from scripts import train_mjx_3d_roll_student_dr_ppo
from scripts.export_rtneural import convert as convert_rtneural


def _dense(rng, inputs, outputs):
    return {
        "kernel": rng.normal(size=(inputs, outputs)).astype(np.float32),
        "bias": rng.normal(size=(outputs,)).astype(np.float32),
    }


class RollingStudentDRPPOContractTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.student = {
            "params": {
                "hidden_0": _dense(rng, 5, 4),
                "hidden_1": _dense(rng, 4, 3),
                "location": _dense(rng, 3, 12),
            }
        }
        self.ppo = {
            "params": {
                "hidden_0": _dense(rng, 5, 4),
                "hidden_1": _dense(rng, 4, 3),
                "hidden_2": _dense(rng, 3, 16),
            }
        }

    @staticmethod
    def _elu(value):
        return np.where(value > 0.0, value, np.expm1(value))

    def test_student_initialization_preserves_effective_mean_action(self):
        initialized = initialize_ppo_actor_from_student_3d(
            np,
            self.ppo,
            self.student,
            hidden_layers=(4, 3),
            initial_std=0.05,
        )
        observation = np.linspace(-0.4, 0.4, 5, dtype=np.float32)
        hidden = observation
        for name in ("hidden_0", "hidden_1"):
            layer = self.student["params"][name]
            hidden = self._elu(hidden @ layer["kernel"] + layer["bias"])
        student_head = self.student["params"]["location"]
        student_action = np.tanh(
            hidden @ student_head["kernel"] + student_head["bias"]
        )
        ppo_head = initialized["params"]["hidden_2"]
        ppo_action = np.tanh(
            (hidden @ ppo_head["kernel"] + ppo_head["bias"])[:8]
        )

        np.testing.assert_allclose(
            ppo_action,
            student_action[list(ROLLING_EFFECTIVE_ACTION_INDICES_3D)],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_student_initialization_sets_requested_policy_std(self):
        initialized = initialize_ppo_actor_from_student_3d(
            np,
            self.ppo,
            self.student,
            hidden_layers=(4, 3),
            initial_std=0.05,
        )
        head = initialized["params"]["hidden_2"]
        np.testing.assert_array_equal(head["kernel"][:, 8:], 0.0)
        scale = np.logaddexp(0.0, head["bias"][8:]) + 0.001
        np.testing.assert_allclose(scale, 0.05, rtol=1e-6, atol=1e-6)

    def test_exported_ppo_student_head_is_accepted(self):
        expanded_student = {
            "params": {
                "hidden_0": self.student["params"]["hidden_0"],
                "hidden_1": self.student["params"]["hidden_1"],
                "hidden_2": self.student["params"]["location"],
            }
        }
        self.assertEqual(
            controller_student_output_layer_name_3d(
                expanded_student, hidden_layers=(4, 3)
            ),
            "hidden_2",
        )
        initialized = initialize_ppo_actor_from_student_3d(
            np,
            self.ppo,
            expanded_student,
            hidden_layers=(4, 3),
            initial_std=0.05,
        )
        expected = expanded_student["params"]["hidden_2"]
        actual = initialized["params"]["hidden_2"]
        np.testing.assert_array_equal(
            actual["kernel"][:, :8],
            expected["kernel"][:, list(ROLLING_EFFECTIVE_ACTION_INDICES_3D)],
        )
        np.testing.assert_array_equal(
            actual["bias"][:8],
            expected["bias"][list(ROLLING_EFFECTIVE_ACTION_INDICES_3D)],
        )

    def test_distillation_student_head_is_still_accepted(self):
        self.assertEqual(
            controller_student_output_layer_name_3d(
                self.student, hidden_layers=(4, 3)
            ),
            "location",
        )

    def test_export_expands_to_12_and_locks_abduction(self):
        initialized = initialize_ppo_actor_from_student_3d(
            np,
            self.ppo,
            self.student,
            hidden_layers=(4, 3),
            initial_std=0.05,
        )
        expanded = expand_ppo_actor_to_controller_3d(np, initialized)
        source = initialized["params"]["hidden_2"]
        target = expanded["params"]["hidden_2"]

        self.assertEqual(target["kernel"].shape, (3, 12))
        self.assertEqual(target["bias"].shape, (12,))
        np.testing.assert_array_equal(target["kernel"][:, [0, 3, 6, 9]], 0.0)
        np.testing.assert_array_equal(target["bias"][[0, 3, 6, 9]], 0.0)
        np.testing.assert_array_equal(
            target["kernel"][:, list(ROLLING_EFFECTIVE_ACTION_INDICES_3D)],
            source["kernel"][:, :8],
        )
        np.testing.assert_array_equal(
            target["bias"][list(ROLLING_EFFECTIVE_ACTION_INDICES_3D)],
            source["bias"][:8],
        )

        document = convert_rtneural(
            (
                {"mean": np.zeros(5), "std": np.ones(5)},
                expanded,
                {},
            ),
            {"action_scale": [1.0] * 12},
            activation="elu",
            observation_history=1,
        )
        self.assertEqual(document["in_shape"], [1, 5])
        self.assertEqual(document["out_shape"], [1, 12])

    def test_initial_std_validation(self):
        self.assertAlmostEqual(
            np.logaddexp(0.0, tanh_normal_scale_logit_3d(0.05)) + 0.001,
            0.05,
        )
        with self.assertRaises(ValueError):
            tanh_normal_scale_logit_3d(0.001)

    def test_full_reset_lane_selection_broadcasts_done(self):
        fresh = np.full((3, 2), 9.0)
        current = np.arange(6, dtype=np.float32).reshape(3, 2)
        selected = select_reset_lanes_rolling_3d(
            np, np.asarray((False, True, False)), fresh, current
        )
        np.testing.assert_array_equal(selected[0], current[0])
        np.testing.assert_array_equal(selected[1], fresh[1])
        np.testing.assert_array_equal(selected[2], current[2])

    def test_cli_defaults_to_first_reward_dr_ppo_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            student = root / "student_params"
            controller = root / "controller.json"
            student.write_bytes(b"placeholder")
            controller.write_text("{}", encoding="utf-8")
            args = train_mjx_3d_roll_student_dr_ppo.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--out",
                    str(root / "output"),
                    "--max-devices",
                    "4",
                ]
            )

        self.assertEqual(args.dr_strength, 0.25)
        self.assertEqual(args.student_anchor_weight, 0.02)
        self.assertEqual(args.minimum_success_turns, 5.0)
        self.assertEqual(args.terminate_lateral_drift_m, 0.50)
        self.assertEqual(args.envs, 64)
        self.assertEqual(args.eval_envs, 8)
        self.assertEqual(args.max_devices, 4)

    def test_primitive_geometry_selects_matching_reference_and_lateral_mode(self):
        default_prim = Path(__file__).resolve().parents[1] / "results" / "rollingquad_primitive_stiff_cem" / "03_strict_10s" / "best_phase_controller.json"
        if not default_prim.is_file():
            self.skipTest("local primitive CEM reference artifact under results/ not present")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            student = root / "student_params"
            student.write_bytes(b"placeholder")
            args = train_mjx_3d_roll_student_dr_ppo.parse_args(
                [
                    str(student),
                    "--geometry",
                    "rollingquad_2_primitive",
                    "--lateral-drift-diagnostic-only",
                    "--out",
                    str(root / "output"),
                ]
            )

        self.assertEqual(args.geometry, "rollingquad_2_primitive")
        self.assertIn("rollingquad_primitive_stiff_cem", str(args.controller))
        self.assertTrue(args.lateral_drift_diagnostic_only)

    def test_command_snapshots_accept_dr_and_custom_lateral_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            student = root / "student_params"
            controller = root / "controller.json"
            student.write_bytes(b"placeholder")
            controller.write_text("{}", encoding="utf-8")
            args = train_mjx_3d_roll_student_dr_ppo.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--command-conditioned",
                    "--rolling-snapshots",
                    "--dr-strength",
                    "0.25",
                    "--terminate-lateral-drift-m",
                    "0.50",
                    "--command-interval-s",
                    "10",
                    "--out",
                    str(root / "output"),
                ]
            )

        self.assertTrue(args.rolling_snapshots)
        self.assertEqual(args.dr_strength, 0.25)
        self.assertEqual(args.terminate_lateral_drift_m, 0.50)

    def test_cli_rejects_missing_restore_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            student = root / "student_params"
            controller = root / "controller.json"
            student.write_bytes(b"placeholder")
            controller.write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                train_mjx_3d_roll_student_dr_ppo.parse_args(
                    [
                        str(student),
                        "--restore-ppo",
                        str(root / "missing_params"),
                        "--controller",
                        str(controller),
                        "--out",
                        str(root / "output"),
                    ]
                )

    def test_full_spectrum_v7_recipe_configures_speed_turn_slope_and_mirror(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            student = root / "student_params"
            controller = root / "controller.json"
            student.write_bytes(b"placeholder")
            controller.write_text("{}", encoding="utf-8")
            args = train_mjx_3d_roll_student_dr_ppo.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--full-spectrum-v7-recipe",
                    "--out",
                    str(root / "output"),
                ]
            )

        self.assertTrue(args.command_conditioned)
        self.assertAlmostEqual(args.forward_command_min_m_s, 0.35)
        self.assertAlmostEqual(args.forward_command_max_m_s, 1.25)
        self.assertAlmostEqual(args.turn_command_max_rad_s, 0.40)
        self.assertEqual(args.forward_velocity_frame, "heading")
        self.assertAlmostEqual(args.abduction_action_scale, 0.13)
        self.assertAlmostEqual(args.mirror_weight, 0.20)
        self.assertAlmostEqual(args.slope_probability, 0.45)
        self.assertEqual(tuple(args.slope_angle_range_deg), (-8.0, 4.5))
        self.assertAlmostEqual(args.handoff_initial_speed_max_m_s, 1.25)
        self.assertAlmostEqual(args.learning_rate, 1.0e-4)

    def test_recondition_student_preserves_8dof_and_eliminates_dead_channel_explosion(self):
        from dillo_mjx.deployment_walking_v2 import mirror_deploy_observation

        rng = np.random.default_rng(42)
        mean_frames = rng.normal(0.0, 0.05, size=(20, 36)).astype(np.float32)
        std_frames = rng.uniform(0.04, 0.50, size=(20, 36)).astype(np.float32)
        # Simulate an 8-DoF student normalizer with 1e-3 clamp on dead channels
        mean_frames[:, [7, 9, 10, 24, 27, 30, 33]] = 1e-5
        mean_frames[:, 11] = 0.99998
        std_frames[:, [7, 9, 10, 11, 24, 27, 30, 33]] = 0.001

        student_720 = {
            "params": {
                "hidden_0": {
                    "kernel": (rng.normal(size=(720, 32)) / np.sqrt(720.0)).astype(np.float32),
                    "bias": rng.normal(0.0, 0.1, size=(32,)).astype(np.float32),
                },
                "hidden_1": {
                    "kernel": (rng.normal(size=(32, 16)) / np.sqrt(32.0)).astype(np.float32),
                    "bias": rng.normal(0.0, 0.1, size=(16,)).astype(np.float32),
                },
                "location": {
                    "kernel": (rng.normal(size=(16, 12)) / np.sqrt(16.0)).astype(np.float32),
                    "bias": rng.normal(0.0, 0.1, size=(12,)).astype(np.float32),
                },
            }
        }

        def forward(obs_batch, m_vec, s_vec, actor_tree):
            h = (obs_batch - m_vec) / s_vec
            for layer_name in ("hidden_0", "hidden_1"):
                layer = actor_tree["params"][layer_name]
                h = self._elu(h @ layer["kernel"] + layer["bias"])
            head = actor_tree["params"]["location"]
            return np.tanh(h @ head["kernel"] + head["bias"])

        new_mean, new_std, recond_actor = (
            train_mjx_3d_roll_student_dr_ppo.recondition_student_for_12dof_full_spectrum(
                mean_frames.reshape(-1),
                std_frames.reshape(-1),
                student_720,
                enable_abduction=True,
                full_spectrum=True,
            )
        )

        # 1. Exact output preservation on canonical 8-DoF observations
        obs_8dof = rng.normal(0.0, 0.25, size=(16, 20, 36)).astype(np.float32)
        obs_8dof[:, :, [7, 9, 10, 24, 27, 30, 33]] = 0.0
        obs_8dof[:, :, 11] = 1.0
        flat_8dof = obs_8dof.reshape(16, 720)
        orig_act = forward(
            flat_8dof, mean_frames.reshape(-1), std_frames.reshape(-1), student_720
        )
        recond_act = forward(flat_8dof, new_mean, new_std, recond_actor)
        np.testing.assert_allclose(recond_act, orig_act, rtol=1e-5, atol=1e-5)

        # 2. Zero step-0 perturbation from 12-DoF prev_act_abd noise & frame-19 zero desired_z
        obs_12dof = obs_8dof.copy()
        obs_12dof[:, :, [24, 27, 30, 33]] = rng.normal(0.0, 0.04, size=(16, 20, 4)).astype(
            np.float32
        )
        obs_12dof[:, 19, 11] = 0.0
        recond_noisy_act = forward(
            obs_12dof.reshape(16, 720), new_mean, new_std, recond_actor
        )
        np.testing.assert_allclose(recond_noisy_act, recond_act, rtol=1e-6, atol=1e-6)

        # 3. Normalizer commutes with mirror_deploy_observation
        x_any = rng.normal(0.0, 0.5, size=(8, 720)).astype(np.float32)
        lhs = (mirror_deploy_observation(np, x_any) - new_mean) / new_std
        rhs = mirror_deploy_observation(np, (x_any - new_mean) / new_std)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
