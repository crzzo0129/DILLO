"""Regression tests for the P0 and P1 training script & environment fixes."""

from __future__ import annotations

import ast
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import mujoco
import numpy as np

from dillo_mjx.config_transition_3d import Transition3DConfig
from dillo_mjx.config_walking_3d import Walking3DConfig
from dillo_mjx.deployment_walking_v2 import straight_speed_terms
from dillo_mjx.environment_3d import (
    _world_yaw_rate_3d,
    apply_physics_options_3d,
    model_path_3d,
    rolling_axis_stability_tilt_3d,
)
from dillo_mjx.full_reset_wrapper import (
    propagate_timeout_truncation,
    select_reset_lanes_brax,
)
from dillo_mjx.runtime import configure_cloud_runtime
from dillo_mjx.steering_calibration import load_steering_calibration
from dillo_mjx.terrain_3d import (
    SlopeTerrainConfig,
    flat_hfield_data_3d,
    hfield_data_3d,
    hfield_data_flat_column_major,
    terrain_surface_z_at,
    terrain_surface_z_from_hfield_xp,
)
from scripts import export_rtneural, export_transition_rtneural
from dillo_mjx import rolling_launcher_utils as low_speed_launcher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = importlib.util.find_spec("jax") is not None


class P0P1TrainingFixesTest(unittest.TestCase):
    def test_apply_physics_options_supports_transition_and_walking_configs(self):
        for cfg in (Transition3DConfig(), Walking3DConfig()):
            model = mujoco.MjModel.from_xml_path(str(model_path_3d(cfg.geometry)))
            apply_physics_options_3d(model, cfg)
            self.assertAlmostEqual(float(model.opt.timestep), cfg.physics_timestep)

    def test_propagate_timeout_truncation_excludes_failures_and_selects_lanes(self):
        info = {
            "truncation": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "time_out": np.array([1.0, 1.0, 0.0], dtype=np.float32),
        }
        metrics = {"failed": np.array([0.0, 1.0, 0.0], dtype=np.float32)}
        updated = propagate_timeout_truncation(np, info, metrics)
        np.testing.assert_allclose(updated["truncation"], [1.0, 0.0, 1.0])

        done = np.array([True, False])
        fresh = np.array([[10.0, 20.0], [30.0, 40.0]])
        current = np.array([[1.0, 2.0], [3.0, 4.0]])
        selected = select_reset_lanes_brax(np, done, fresh, current)
        np.testing.assert_allclose(selected, [[10.0, 20.0], [3.0, 4.0]])

    def test_straight_speed_terms_reverse_walking_sign(self):
        err_match, prog_match = straight_speed_terms(
            np,
            command_speed=-0.5,
            forward_speed=-0.5,
            error_weight=1.0,
            progress_weight=1.0,
        )
        err_wrong, prog_wrong = straight_speed_terms(
            np,
            command_speed=-0.5,
            forward_speed=0.5,
            error_weight=1.0,
            progress_weight=1.0,
        )
        self.assertAlmostEqual(float(err_match), 0.0, places=6)
        self.assertGreater(float(prog_match), 0.5)
        self.assertGreater(float(err_wrong), float(err_match))
        self.assertLess(float(prog_wrong), float(prog_match))

    def test_export_rtneural_identity_and_transition_default_batchnorm(self):
        kernel0 = np.array([[1.0, -0.5], [0.25, 0.75]], dtype=np.float32)
        bias0 = np.array([0.1, -0.2], dtype=np.float32)
        kernel1 = np.array([[0.5, 0.1], [-0.3, 0.2]], dtype=np.float32)
        bias1 = np.array([0.05, -0.05], dtype=np.float32)
        checkpoint = (
            {
                "mean": np.array([1.0, 0.0], dtype=np.float32),
                "std": np.array([1e-6, 1.0], dtype=np.float32),
            },
            {
                "params": {
                    "hidden_0": {"kernel": kernel0, "bias": bias0},
                    "hidden_1": {"kernel": kernel1, "bias": bias1},
                }
            },
            {},
        )
        cfg = {"action_scale": [0.5], "observation_history": 1}
        doc_id = export_rtneural.convert(
            checkpoint, cfg, activation="elu", normalization="identity"
        )
        self.assertEqual([layer["type"] for layer in doc_id["layers"]], ["dense", "dense"])
        obs = np.array([[0.2, -0.4], [1.0, 0.5]], dtype=np.float32)
        h = obs @ kernel0 + bias0
        h = np.where(h > 0.0, h, np.expm1(h))
        expected = np.tanh(h @ kernel1[:, :1] + bias1[:1])
        np.testing.assert_allclose(
            export_rtneural._run_layers(obs, doc_id["layers"]),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )

        # CLI parser for transition export must default to batchnorm
        old_argv = sys.argv
        captured = {}

        def fake_convert(ckpt, conf, *, runtime="static", normalization="batchnorm"):
            captured["normalization"] = normalization
            return {"in_shape": [1, 720], "out_shape": [1, 12]}

        orig_convert = export_transition_rtneural.convert_transition
        orig_load = export_transition_rtneural._load_checkpoint
        orig_read = export_transition_rtneural._read_config
        orig_write = export_transition_rtneural._write_json
        try:
            export_transition_rtneural.convert_transition = fake_convert
            export_transition_rtneural._load_checkpoint = lambda p: None
            export_transition_rtneural._read_config = lambda p: {}
            export_transition_rtneural._write_json = lambda p, d: None
            export_transition_rtneural.main(["ckpt.pkl", "out.json", "--config", "cfg.json"])
            self.assertEqual(captured["normalization"], "batchnorm")
        finally:
            sys.argv = old_argv
            export_transition_rtneural.convert_transition = orig_convert
            export_transition_rtneural._load_checkpoint = orig_load
            export_transition_rtneural._read_config = orig_read
            export_transition_rtneural._write_json = orig_write

    def test_terrain_surface_z_from_hfield_flat_uphill_downhill(self):
        xs = np.array([-1.0, 0.0, 4.0, 6.0], dtype=np.float64)
        for angle in (0.0, 6.0, -6.0):
            cfg = SlopeTerrainConfig(slope_angle_deg=angle)
            raw = flat_hfield_data_3d(cfg) if angle == 0.0 else hfield_data_3d(cfg)
            flat_cm = hfield_data_flat_column_major(cfg, raw)
            actual = terrain_surface_z_from_hfield_xp(np, xs, flat_cm, cfg)
            expected = terrain_surface_z_at(cfg, xs)
            np.testing.assert_allclose(actual, expected, atol=1e-3)

    def test_world_yaw_rate_and_heading_frame_tilt(self):
        # 90 deg pitch about world y: body +z points along world +x, body +x points along world -z.
        half = np.pi / 4.0
        quat = np.array([np.cos(half), 0.0, np.sin(half), 0.0], dtype=np.float64)
        # Pure angular velocity around body -x corresponds to world +z yaw rate!
        omega_body = np.array([-2.5, 0.3, 1.1], dtype=np.float64)
        yaw_rate = _world_yaw_rate_3d(np, quat, omega_body)
        self.assertAlmostEqual(float(yaw_rate), 2.5, places=6)

        heading, elevation = 0.8, 0.1
        axis = np.array(
            [
                -np.sin(heading) * np.cos(elevation),
                np.cos(heading) * np.cos(elevation),
                np.sin(elevation),
            ]
        )
        # Legacy heading_frame=False rejects pure heading with yaw_command=0 (contract in test_steering_calibration)
        self.assertGreater(
            rolling_axis_stability_tilt_3d(np, axis, 0.0, calibrated=True, heading_frame=False),
            0.5,
        )
        # Heading-frame mode isolates true elevation regardless of heading
        self.assertAlmostEqual(
            float(rolling_axis_stability_tilt_3d(np, axis, 0.0, calibrated=False, heading_frame=True)),
            elevation,
            places=6,
        )

    def test_configure_cloud_runtime_nvls_autotune_and_pyopengl(self):
        snapshot = dict(os.environ)
        try:
            for key in (
                "NCCL_NVLS_ENABLE",
                "XLA_FLAGS",
                "XLA_AUTOTUNE_CACHE_PATH",
                "MUJOCO_GL",
                "PYOPENGL_PLATFORM",
            ):
                os.environ.pop(key, None)
            configure_cloud_runtime(mujoco_gl="glfw", verbose=False)
            self.assertEqual(os.environ.get("NCCL_NVLS_ENABLE"), "0")
            self.assertNotIn("/tmp/xla_autotune_cache.json", os.environ.get("XLA_FLAGS", ""))
            self.assertNotIn("PYOPENGL_PLATFORM", os.environ)

            os.environ["MUJOCO_GL"] = "egl"
            configure_cloud_runtime(mujoco_gl="auto", verbose=False)
            self.assertEqual(os.environ.get("PYOPENGL_PLATFORM"), "egl")
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def test_walk3d_lazy_mediapy_and_ticker_start(self):
        walk3d_path = PROJECT_ROOT / "dillo_mjx" / "walking_ppo_core.py"
        deploy_path = PROJECT_ROOT / "dillo_mjx" / "walking_deploy_env.py"
        for script_path in (walk3d_path, deploy_path):
            tree = ast.parse(script_path.read_text(encoding="utf-8"))
            top_imports = [
                node for node in tree.body
                if isinstance(node, (ast.Import, ast.ImportFrom))
            ]
            for node in top_imports:
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                    self.assertNotIn("mediapy", names, msg=str(script_path))
                elif node.module == "mediapy":
                    self.fail(f"Top-level mediapy import in {script_path}")

        tree = ast.parse(walk3d_path.read_text(encoding="utf-8"))
        ticker_node = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "Ticker"
        )
        ns = {"time": __import__("time"), "_sys": sys}
        exec(compile(ast.Module(body=[ticker_node], type_ignores=[]), str(walk3d_path), "exec"), ns)
        ticker = ns["Ticker"](total_evals=10)
        ticker.on = False
        ticker.t0 = 0.0
        ticker.start()
        self.assertGreater(ticker.t0, 1_000_000_000.0)

    def test_steering_calibration_rejects_kp_scale_mismatch(self):
        from dillo_mjx.cem_reference import COEFFICIENT_NAMES, load_cem_reference
        from dillo_mjx.steering_calibration import text_sha256
        from scripts.calibrate_cem_steering import CONTROLLER, TASK

        asset = PROJECT_ROOT / "assets" / "controllers" / "rollingquad_abd10_high_speed_steering_v1.json"
        task = replace(
            TASK,
            forward_command_enabled=True,
            forward_command_min_m_s=0.4111,
            forward_command_max_m_s=0.811,
            turn_command_enabled=True,
        )
        model_path = model_path_3d(task.geometry)
        bad_task = replace(task, rolling_hip_knee_kp_scale=0.55)
        with tempfile.TemporaryDirectory() as tmp:
            if CONTROLLER.is_file():
                ctrl_path = CONTROLLER
                calib_path = asset
            else:
                ctrl_path = Path(tmp) / "controller.json"
                ctrl_path.write_text(
                    json.dumps(
                        {
                            "controller": "phase_locked_oscillator",
                            "raw_coefficients": {k: 0.0 for k in COEFFICIENT_NAMES},
                            "oscillator_rate_rad_s": 6.0,
                            "oscillator_coupling_per_s": 0.5,
                        }
                    ),
                    encoding="utf-8",
                )
                table = json.loads(asset.read_text(encoding="utf-8"))
                table["provenance"]["controller_text_sha256"] = text_sha256(ctrl_path)
                calib_path = Path(tmp) / "calib.json"
                calib_path.write_text(json.dumps(table), encoding="utf-8")
            reference = load_cem_reference(ctrl_path, minimum_residual_gain=0.15)
            with self.assertRaisesRegex(ValueError, "rolling_hip_knee_kp_scale"):
                load_steering_calibration(
                    calib_path, task=bad_task, reference=reference, model_path=model_path
                )
            ok = load_steering_calibration(
                calib_path,
                task=bad_task,
                reference=reference,
                model_path=model_path,
                allow_kp_scale_mismatch=True,
            )
            self.assertEqual(ok["validation_status"], "passed_cpu_holdout")

    def test_launcher_default_num_devices_respects_cuda_visible_devices(self):
        snapshot = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            self.assertEqual(low_speed_launcher._default_num_devices(4), 2)
            os.environ["CUDA_VISIBLE_DEVICES"] = "2"
            self.assertEqual(low_speed_launcher._default_num_devices(4), 1)
        finally:
            if snapshot is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = snapshot

    def test_deploy_env_v2_does_not_mutate_module_globals(self):
        deploy_v1 = (PROJECT_ROOT / "dillo_mjx" / "walking_deploy_env.py").read_text(encoding="utf-8")
        deploy_v2 = (PROJECT_ROOT / "dillo_mjx" / "walking_deploy_v2.py").read_text(encoding="utf-8")
        v1_tree = ast.parse(deploy_v1)
        v2_tree = ast.parse(deploy_v2)

        deploy_env_cls = next(
            node for node in v1_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "DeployEnv"
        )
        deploy_init = next(
            node for node in deploy_env_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        arg_names = [a.arg for a in deploy_init.args.args + deploy_init.args.kwonlyargs]
        self.assertIn("deploy_dr", arg_names)
        self.assertIn("obs_noise", arg_names)

        deploy_env_v2_cls = next(
            node for node in ast.walk(v2_tree)
            if isinstance(node, ast.ClassDef) and node.name == "DeployEnvV2"
        )
        v2_init = next(
            node for node in deploy_env_v2_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        v2_src = ast.get_source_segment(deploy_v2, v2_init) or ""
        self.assertIn("deploy_dr=bool(deploy_dr)", v2_src)
        self.assertIn("obs_noise=float(observation_noise)", v2_src)
        self.assertNotIn(".DEPLOY_DR =", v2_src)
        self.assertNotIn(".OBS_NOISE =", v2_src)

    def test_forward_velocity_cost_provides_overspeed_deceleration_gradient(self):
        from dillo_mjx.reward_3d import Rolling3DRewardConfig, reward_terms_3d
        from tests.test_mjx_3d_reward import zero_inputs

        default_cfg = Rolling3DRewardConfig()
        inputs = zero_inputs()
        inputs["forward_velocity"] = np.asarray(1.0, dtype=np.float32)
        inputs["forward_velocity_command"] = np.asarray(0.45, dtype=np.float32)
        default_terms = reward_terms_3d(np, default_cfg, inputs)
        self.assertAlmostEqual(float(default_terms["forward_velocity_cost"]), 0.0, places=6)

        huber_cfg = Rolling3DRewardConfig(
            forward_velocity=6.0,
            forward_velocity_sigma_m_s=0.15,
            forward_velocity_huber=0.8,
            roll_progress=0.0,
            turning_forward_velocity_scale=1.0,
        )
        moderate = dict(inputs)
        moderate["forward_velocity"] = np.asarray(0.70, dtype=np.float32)
        cost_100 = float(reward_terms_3d(np, huber_cfg, inputs)["forward_velocity_cost"])
        cost_070 = float(reward_terms_3d(np, huber_cfg, moderate)["forward_velocity_cost"])
        self.assertLess(cost_100, -2.5)
        self.assertLess(cost_100, cost_070)
        # Non-saturated Huber tail keeps a strong deceleration gradient above v=1.05, cmd=0.42.
        high_err = dict(inputs)
        high_err["forward_velocity"] = np.asarray(1.05, dtype=np.float32)
        high_err["forward_velocity_command"] = np.asarray(0.42, dtype=np.float32)
        high_err2 = dict(high_err)
        high_err2["forward_velocity"] = np.asarray(1.06, dtype=np.float32)
        slope = (
            float(reward_terms_3d(np, huber_cfg, high_err2)["forward_velocity_cost"])
            - float(reward_terms_3d(np, huber_cfg, high_err)["forward_velocity_cost"])
        ) / 0.01
        self.assertLess(slope, -4.0)

    def test_deceleration_recipe_never_incentivizes_early_suicide(self):
        from dillo_mjx.reward_3d import Rolling3DRewardConfig, reward_terms_3d
        from tests.test_mjx_3d_reward import zero_inputs

        cfg = Rolling3DRewardConfig(
            forward_velocity=6.0,
            forward_velocity_sigma_m_s=0.15,
            forward_velocity_huber=0.8,
            yaw_rate_command=3.0,
            roll_progress=0.0,
            turning_forward_velocity_scale=1.0,
        )
        braking_inputs = zero_inputs()
        braking_inputs["forward_velocity"] = np.asarray(1.05, dtype=np.float32)
        braking_inputs["forward_velocity_command"] = np.asarray(0.42, dtype=np.float32)
        braking_step = float(sum(reward_terms_3d(np, cfg, braking_inputs).values()))

        settled_inputs = zero_inputs()
        settled_inputs["forward_velocity"] = np.asarray(0.45, dtype=np.float32)
        settled_inputs["forward_velocity_command"] = np.asarray(0.45, dtype=np.float32)
        settled_step = float(sum(reward_terms_3d(np, cfg, settled_inputs).values()))

        discount = 0.99
        episode_return = sum(
            (discount**t) * (braking_step if t < 75 else settled_step)
            for t in range(500)
        )
        self.assertGreater(episode_return, 300.0)

    def test_reset_ppo_actor_policy_std_preserves_mean_and_sets_std(self):
        from dillo_mjx.rolling_student_dr_ppo_3d import reset_ppo_actor_policy_std_3d

        rng = np.random.default_rng(11)
        ppo_params = {
            "params": {
                "hidden_0": {
                    "kernel": rng.normal(size=(5, 4)).astype(np.float32),
                    "bias": rng.normal(size=(4,)).astype(np.float32),
                },
                "hidden_1": {
                    "kernel": rng.normal(size=(4, 16)).astype(np.float32),
                    "bias": rng.normal(size=(16,)).astype(np.float32),
                },
            }
        }
        updated = reset_ppo_actor_policy_std_3d(np, ppo_params, initial_std=0.05)
        old_head = ppo_params["params"]["hidden_1"]
        new_head = updated["params"]["hidden_1"]
        np.testing.assert_array_equal(new_head["kernel"][:, :8], old_head["kernel"][:, :8])
        np.testing.assert_array_equal(new_head["bias"][:8], old_head["bias"][:8])
        np.testing.assert_array_equal(new_head["kernel"][:, 8:], 0.0)
        actual_std = np.logaddexp(0.0, new_head["bias"][8:]) + 0.001
        np.testing.assert_allclose(actual_std, 0.05, atol=1e-6)

    def test_takeover_commands_handles_zero_slew_without_freezing(self):
        from dillo_mjx.rolling_speed_tracking import takeover_commands

        vx, yaw, active = takeover_commands(
            np, np.array([0.95]), np.array([0.45]), np.array([-0.06]), np.array([0.02]), 0.0, 0.0
        )
        np.testing.assert_allclose(vx, [0.45])
        np.testing.assert_allclose(yaw, [-0.06])
        self.assertFalse(bool(active[0]))

    def test_smoothed_asymmetric_overspeed_reward_eliminates_cycloid_bias(self):
        from dillo_mjx.reward_3d import Rolling3DRewardConfig, reward_terms_3d
        from tests.test_mjx_3d_reward import zero_inputs

        cfg = Rolling3DRewardConfig(
            forward_velocity=8.0,
            forward_velocity_sigma_m_s=0.10,
            forward_velocity_huber=0.6,
            use_smoothed_forward_velocity=True,
            overspeed_huber_multiplier=2.5,
            roll_progress=0.0,
            turning_forward_velocity_scale=1.0,
        )
        base = zero_inputs()
        base["forward_velocity_command"] = np.asarray(0.45, dtype=np.float32)

        def mean_reward_with_cycloid(v_cm):
            thetas = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
            vals = []
            for th in thetas:
                inp = dict(base)
                inp["forward_velocity"] = np.asarray(v_cm + 0.25 * np.cos(th), dtype=np.float32)
                inp["smoothed_forward_velocity"] = np.asarray(v_cm, dtype=np.float32)
                terms = reward_terms_3d(np, cfg, inp)
                vals.append(float(terms["forward_velocity"] + terms["forward_velocity_cost"]))
            return float(np.mean(vals))

        self.assertGreater(mean_reward_with_cycloid(0.45), mean_reward_with_cycloid(0.52))
        over = dict(base)
        over["smoothed_forward_velocity"] = np.asarray(0.55, dtype=np.float32)
        under = dict(base)
        under["smoothed_forward_velocity"] = np.asarray(0.35, dtype=np.float32)
        cost_over = float(reward_terms_3d(np, cfg, over)["forward_velocity_cost"])
        cost_under = float(reward_terms_3d(np, cfg, under)["forward_velocity_cost"])
        self.assertAlmostEqual(cost_over / cost_under, 2.5, places=5)

    def test_roll_student_ppo_deceleration_recipe_cli_defaults_and_overrides(self):
        from scripts import train_mjx_3d_roll_student_dr_ppo as ppo_script

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            student = root / "student_params"
            controller = root / "controller.json"
            student.write_bytes(b"placeholder")
            controller.write_text("{}", encoding="utf-8")
            args = ppo_script.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--command-conditioned",
                    "--rolling-snapshots",
                    "--deceleration-recipe",
                    "--out",
                    str(root / "out1"),
                ]
            )
            self.assertAlmostEqual(args.command_interval_s, 2.5)
            self.assertEqual(args.roll_progress_weight, 0.0)
            self.assertEqual(args.forward_tracking_weight, 8.0)
            self.assertEqual(args.yaw_tracking_weight, 3.5)
            self.assertEqual(args.forward_velocity_huber_weight, 0.6)
            self.assertAlmostEqual(args.forward_velocity_sigma, 0.10)
            self.assertTrue(args.use_smoothed_forward_velocity)
            self.assertAlmostEqual(args.overspeed_huber_multiplier, 2.5)
            self.assertTrue(args.resample_commands_on_reset)
            self.assertEqual(args.deceleration_command_probability, 0.5)
            self.assertEqual(args.student_anchor_weight, 0.0)
            self.assertEqual(args.handoff_speed_slew_m_s2, 0.0)
            self.assertAlmostEqual(args.initial_policy_std, 0.025)
            self.assertAlmostEqual(args.learning_rate, 1.0e-5)
            self.assertAlmostEqual(args.clipping_epsilon, 0.05)
            self.assertEqual(args.entropy_cost, 0.0)
            self.assertEqual(args.updates_per_batch, 1)
            self.assertAlmostEqual(args.reward_scaling, 0.1)
            self.assertTrue(args.reset_policy_std)

            critic_args = ppo_script.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--command-conditioned",
                    "--rolling-snapshots",
                    "--deceleration-recipe",
                    "--critic-only",
                    "--out",
                    str(root / "out_critic"),
                ]
            )
            self.assertFalse(critic_args.reset_policy_std)

            custom = ppo_script.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--command-conditioned",
                    "--rolling-snapshots",
                    "--deceleration-recipe",
                    "--command-interval-s",
                    "3.0",
                    "--learning-rate",
                    "0.0001",
                    "--no-reset-policy-std",
                    "--out",
                    str(root / "out2"),
                ]
            )
            self.assertAlmostEqual(custom.command_interval_s, 3.0)
            self.assertAlmostEqual(custom.learning_rate, 1.0e-4)
            self.assertFalse(custom.reset_policy_std)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_append_handoff_pool_aligns_single_segment_to_multi_segment(self):
        from dillo_mjx.rolling_student_snapshot_pool import append_handoff_pool

        mature = (
            {
                "v_cmd_sequence": np.array([[0.6], [0.5]], dtype=np.float32),
                "prior_sequence": np.ones((2, 1, 8), dtype=np.float32),
            },
            np.zeros((2, 4)),
        )
        handoff = (
            {
                "v_cmd_sequence": np.array([[0.45, 0.45, 0.45, 0.45]], dtype=np.float32),
                "prior_sequence": np.full((1, 4, 8), 2.0, dtype=np.float32),
            },
            np.ones((1, 4)),
        )
        merged = append_handoff_pool(mature, handoff)
        self.assertEqual(merged[0]["v_cmd_sequence"].shape, (3, 4))
        self.assertEqual(merged[0]["prior_sequence"].shape, (3, 4, 8))
        np.testing.assert_allclose(merged[0]["v_cmd_sequence"][0], [0.6, 0.6, 0.6, 0.6])
        np.testing.assert_allclose(merged[0]["v_cmd_sequence"][2], [0.45, 0.45, 0.45, 0.45])
        np.testing.assert_allclose(merged[0]["prior_sequence"][0], 1.0)
        np.testing.assert_allclose(merged[0]["prior_sequence"][2], 2.0)

    @unittest.skipUnless(HAS_JAX, "jax not installed")
    def test_full_reset_wrapper_imports_when_jax_present(self):
        from dillo_mjx.full_reset_wrapper import wrap_full_reset_brax_env

        self.assertTrue(callable(wrap_full_reset_brax_env))

    def test_closed_loop_cem_config_validation_and_defaults(self):
        from dillo_mjx.config_3d import Rolling3DConfig, validate_3d_config

        default_cfg = Rolling3DConfig()
        validate_3d_config(default_cfg)
        self.assertFalse(default_cfg.reference_speed_feedback_enabled)
        self.assertEqual(default_cfg.reference_yaw_feedback_gain, 0.0)
        self.assertAlmostEqual(default_cfg.reference_trim_gain, 0.25)
        self.assertAlmostEqual(default_cfg.reference_brake_deadband_m_s, 0.065)
        self.assertAlmostEqual(default_cfg.reference_accel_deadband_m_s, 0.050)
        enabled_cfg = replace(default_cfg, reference_speed_feedback_enabled=True)
        validate_3d_config(enabled_cfg)
        for bad in (
            replace(default_cfg, reference_speed_ema_tau_s=0.0),
            replace(default_cfg, reference_brake_gain=-0.1),
            replace(default_cfg, reference_trim_gain=-0.1),
            replace(default_cfg, reference_brake_deadband_m_s=-0.01),
            replace(default_cfg, reference_accel_deadband_m_s=-0.01),
            replace(default_cfg, reference_min_brake_scale=-1.2),
            replace(default_cfg, reference_min_brake_scale=0.5),
            replace(default_cfg, reference_yaw_feedback_gain=-0.1),
        ):
            with self.assertRaises(ValueError):
                validate_3d_config(bad)

    def test_distillation_deceleration_recipe_and_ppo_bootstrap_guard(self):
        from scripts import train_mjx_3d_roll_distillation as distill_script
        from scripts import train_mjx_3d_roll_student_dr_ppo as ppo_script

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            student = root / "student_params"
            controller = root / "cem.json"
            bank = root / "handoff_bank.npz"
            student.write_bytes(b"placeholder")
            controller.write_text("{}", encoding="utf-8")
            bank.write_bytes(b"placeholder")

            dargs = distill_script.parse_args(
                [
                    "--restore-student",
                    str(student),
                    "--controller",
                    str(controller),
                    "--handoff-bank",
                    str(bank),
                    "--deceleration-recipe",
                    "--deploy-dr",
                    "--deploy-dr-strength",
                    "0.25",
                    "--num-devices",
                    "2",
                    "--envs",
                    "1024",
                    "--eval-envs",
                    "256",
                    "--out",
                    str(root / "distill_out"),
                ]
            )
            self.assertTrue(dargs.command_conditioned)
            self.assertFalse(dargs.teacher_explicit_phase_observation)
            self.assertEqual(dargs.forward_velocity_frame, "heading")
            self.assertAlmostEqual(dargs.command_interval_s, 2.5)
            self.assertAlmostEqual(dargs.terminate_lateral_drift_m, 0.50)
            self.assertTrue(dargs.feedback_cem_teacher)
            self.assertAlmostEqual(dargs.deceleration_command_probability, 0.5)
            self.assertEqual(dargs.save_every, 1000)

            teacher_t = distill_script._task(
                episode_length=500, direct_effective_action=False, args=dargs
            )
            student_t = distill_script._task(
                episode_length=500, direct_effective_action=True, args=dargs
            )
            self.assertTrue(teacher_t.reference_speed_feedback_enabled)
            self.assertFalse(student_t.reference_speed_feedback_enabled)
            self.assertEqual(teacher_t.reference_yaw_feedback_gain, 0.0)
            self.assertAlmostEqual(teacher_t.reference_trim_gain, 0.25)
            self.assertAlmostEqual(teacher_t.reference_brake_deadband_m_s, 0.065)
            self.assertAlmostEqual(teacher_t.reference_accel_deadband_m_s, 0.050)
            self.assertAlmostEqual(student_t.terminate_lateral_drift_m, 0.50)

            pargs = ppo_script.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--command-conditioned",
                    "--rolling-snapshots",
                    "--deceleration-recipe",
                    "--out",
                    str(root / "ppo_out"),
                ]
            )
            self.assertFalse(pargs.bootstrap_on_timeout)
            pargs_explicit = ppo_script.parse_args(
                [
                    str(student),
                    "--controller",
                    str(controller),
                    "--command-conditioned",
                    "--rolling-snapshots",
                    "--deceleration-recipe",
                    "--bootstrap-on-timeout",
                    "--out",
                    str(root / "ppo_out2"),
                ]
            )
            self.assertTrue(pargs_explicit.bootstrap_on_timeout)


if __name__ == "__main__":
    unittest.main()
