#!/usr/bin/env python3
"""Controlled step-response deceleration and turning benchmark for rolling Students."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dillo_mjx.cem_reference import load_cem_reference
from dillo_mjx.deployment_rolling_3d import (
    ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
    controller_action_to_effective_action_3d,
)
from dillo_mjx.environment_3d import (
    ROLLINGQUAD_GEOMETRIES_3D,
    cem_controller_path_3d,
    forward_command_to_target_scale_3d,
    make_brax_env_3d,
    steering_prior_3d,
)
from dillo_mjx.environment_rolling_student_dr_3d import (
    make_rolling_student_dr_env_3d,
)
from dillo_mjx.randomization_3d import (
    RollingStudentDeployDomainRandomization,
)
from dillo_mjx.reward_3d import Rolling3DRewardConfig
from dillo_mjx.rolling_speed_tracking import (
    update_speed_settling,
    update_speed_window,
)
from dillo_mjx.rolling_student_dr_ppo_3d import (
    controller_student_output_layer_name_3d,
)
from dillo_mjx.rolling_student_snapshot_pool import (
    build_cem_snapshot_pool,
    build_handoff_snapshot_pool,
)
from dillo_mjx.runtime import configure_cloud_runtime
from dillo_mjx.startup_rolling_3d import with_stand_startup
from scripts.train_mjx_3d_roll_distillation import _task


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-student", type=Path, help="optional baseline student_params")
    parser.add_argument("--candidate-student", type=Path, help="optional candidate student_params")
    parser.add_argument(
        "--policy",
        action="append",
        default=[],
        help="labeled student_params path formatted as label=path",
    )
    parser.add_argument(
        "--geometry",
        choices=ROLLINGQUAD_GEOMETRIES_3D,
        default="rollingquad_2_abd10_no_self_collision",
    )
    parser.add_argument("--controller", type=Path)
    parser.add_argument("--handoff-bank", type=Path, required=True)
    parser.add_argument("--steering-calibration", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--episode-length", type=int, default=500)
    parser.add_argument("--minimum-success-turns", type=float, default=5.0)
    parser.add_argument("--hidden-layers", type=int, nargs="+", default=(512, 256, 128))
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--max-devices", type=int, default=1)
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    policies = []
    if args.baseline_student is not None:
        policies.append(("baseline", args.baseline_student))
    if args.candidate_student is not None:
        policies.append(("candidate", args.candidate_student))
    for entry in args.policy:
        if "=" not in entry:
            parser.error(f"--policy must be label=path, got {entry!r}")
        label, path = entry.split("=", 1)
        policies.append((label.strip(), Path(path.strip())))
    if not policies:
        parser.error("provide --baseline-student/--candidate-student or --policy label=path")
    for label, path in policies:
        if not label or not path.is_file():
            parser.error(f"invalid policy {label!r}: {path}")
    args.policies = policies
    if args.controller is None:
        args.controller = cem_controller_path_3d(args.geometry)
    if args.episodes < 4 or args.episodes % 2:
        parser.error("--episodes must be even and >= 4")
    return args


def _load_student_weights(path: Path, hidden_layers):
    import jax.numpy as jp
    from brax.io import model as model_io

    ckpt = model_io.load_params(path)
    normalizer, student_params = ckpt[0], ckpt[1]
    mean = jp.asarray(np.asarray(normalizer["mean"], dtype=np.float32))
    std = jp.asarray(np.asarray(normalizer["std"], dtype=np.float32))
    if mean.shape != (ROLLING_DEPLOY_OBSERVATION_SIZE_3D,) or std.shape != mean.shape:
        raise ValueError(f"Expected 720D student normalizer in {path}")
    layers = student_params["params"]
    head_name = controller_student_output_layer_name_3d(
        student_params, hidden_layers=tuple(hidden_layers)
    )
    hidden = tuple(
        (jp.asarray(layers[f"hidden_{idx}"]["kernel"]), jp.asarray(layers[f"hidden_{idx}"]["bias"]))
        for idx in range(len(hidden_layers))
    )
    head = (jp.asarray(layers[head_name]["kernel"]), jp.asarray(layers[head_name]["bias"]))
    return (mean, std, hidden, head)


def _apply_student_weights(obs_batch, weights):
    import jax.nn as jnn
    import jax.numpy as jp

    mean, std, hidden, head = weights
    x = (obs_batch - mean) / std
    for kernel, bias in hidden:
        x = jnn.elu(x @ kernel + bias)
    ctrl_action = jp.tanh(x @ head[0] + head[1])
    return controller_action_to_effective_action_3d(jp, ctrl_action)


def _load_student_policy_fn(path: Path, hidden_layers):
    import jax

    weights = _load_student_weights(path, hidden_layers)
    return jax.jit(lambda obs_batch: _apply_student_weights(obs_batch, weights))


def _override_commands(initial, v_seq_batch, yaw_seq_batch, task, env=None):
    import jax
    import jax.numpy as jp

    steering_table = getattr(getattr(env, "base_env", None), "steering_table", None)
    scale_seq = jax.vmap(lambda v: forward_command_to_target_scale_3d(jp, v))(v_seq_batch)
    if steering_table is not None:
        from dillo_mjx.steering_calibration import calibrated_steering_prior

        prior_seq = jax.vmap(lambda v, y: calibrated_steering_prior(jp, steering_table, v, y))(
            v_seq_batch, yaw_seq_batch
        )
    else:
        prior_seq = jax.vmap(
            lambda y: steering_prior_3d(jp, y, task.turn_command_k_turn, task.turn_command_prior_clip)
        )(yaw_seq_batch)
    v0 = v_seq_batch[:, 0]
    y0 = yaw_seq_batch[:, 0]
    actor_hist = initial.obs["state"].at[:, 6].set(v0).at[:, 7].set(0.0).at[:, 8].set(y0)
    new_info = {
        **initial.info,
        "v_cmd_sequence": v_seq_batch,
        "yaw_cmd_sequence": yaw_seq_batch,
        "scale_sequence": scale_seq,
        "prior_sequence": prior_seq,
        "forward_velocity_command": v0,
        "yaw_rate_command": y0,
        "actor_history": actor_hist,
    }
    return initial.replace(
        obs={**initial.obs, "state": actor_hist},
        info=new_info,
    )


def _summarize_trace(trace, scenario_name: str, minimum_turns: float, dt: float):
    active = trace["active"] > 0.5  # (N, T)
    steps_per_ep = np.sum(active, axis=1)
    failed = np.any(trace["failed"] > 0.5, axis=1)
    turns = np.sum(trace["turns_step"] * active, axis=1)
    success = (~failed) & (turns >= minimum_turns)
    total_active = max(float(np.sum(active)), 1.0)
    vx = trace["vx"]
    v_cmd = trace["v_cmd"]
    yaw = trace["yaw"]
    yaw_cmd = trace["yaw_cmd"]
    vx_abs_err = np.abs(vx - v_cmd)
    yaw_abs_err = np.abs(yaw - yaw_cmd)

    def window_mean(arr, start_s, end_s):
        i0 = max(0, int(round(start_s / dt)))
        i1 = min(arr.shape[1], int(round(end_s / dt)))
        sub_mask = active[:, i0:i1]
        if not np.any(sub_mask):
            return None
        return float(np.sum(arr[:, i0:i1] * sub_mask) / np.sum(sub_mask))

    out = {
        "episodes": int(active.shape[0]),
        "success_rate": float(np.mean(success)),
        "full_horizon_rate": float(np.mean((steps_per_ep == active.shape[1]) & (~failed))),
        "failure_rate": float(np.mean(failed)),
        "mean_turns": float(np.mean(turns)),
        "vx_mae_m_s": float(np.sum(vx_abs_err * active) / total_active),
        "vx_bias_m_s": float(np.sum((vx - v_cmd) * active) / total_active),
        "yaw_mae_rad_s": float(np.sum(yaw_abs_err * active) / total_active),
        "mean_vx_0_0_5s": window_mean(vx, 0.0, 0.5),
        "mean_vx_1_0_2_0s": window_mean(vx, 1.0, 2.0),
        "mean_vx_2_0_4_0s": window_mean(vx, 2.0, 4.0),
        "mean_vx_4_0_10_0s": window_mean(vx, 4.0, 10.0),
    }
    if scenario_name == "handoff_brake_045":
        n_ep, n_t = vx.shape
        win_steps = max(1, round(1.0 / dt))
        hold_steps = max(1, round(2.0 / dt)) + 1
        buf = np.zeros((n_ep, win_steps, 3), dtype=np.float32)
        streak = np.zeros((n_ep,), dtype=np.int32)
        first_time = np.full((n_ep,), -1.0, dtype=np.float32)
        win_err_sum = 0.0
        win_cnt = 0.0
        in_band_cnt = 0.0
        for t in range(n_t):
            alive = active[:, t] & (trace["failed"][:, t] < 0.5)
            buf, w_err, w_valid = update_speed_window(
                np, buf, vx[:, t], v_cmd[:, t], np.zeros((n_ep,), dtype=np.float32),
                np.full((n_ep,), t + 1, dtype=np.float32),
            )
            streak, first_time, inside = update_speed_settling(
                np, streak, first_time, w_err, w_valid, alive,
                (t + 1) * dt, dt=dt, hold_steps=hold_steps, tolerance=0.05,
            )
            mask = alive & w_valid
            win_err_sum += float(np.sum(np.abs(w_err) * mask))
            win_cnt += float(np.sum(mask))
            in_band_cnt += float(np.sum(inside & mask))
        reached = first_time >= 0
        out["windowed_vx_mae_m_s"] = (win_err_sum / win_cnt) if win_cnt > 0 else None
        out["windowed_in_band_fraction"] = (in_band_cnt / win_cnt) if win_cnt > 0 else None
        out["ever_sustained_tracking_rate"] = float(np.mean(reached))
        out["speed_settling_time_mean_s"] = float(np.mean(first_time[reached])) if np.any(reached) else None
    elif scenario_name == "mature_step_down_075_045_070":
        seg0 = window_mean(vx, 1.5, 2.5)
        seg12 = window_mean(vx, 3.5, 7.5)
        seg3 = window_mean(vx, 8.5, 10.0)
        out["seg0_tail_vx_m_s_target_075"] = seg0
        out["seg12_braked_vx_m_s_target_045"] = seg12
        out["seg3_reaccel_vx_m_s_target_070"] = seg3
        out["achieved_step_down_delta_m_s"] = (
            float(seg0 - seg12) if (seg0 is not None and seg12 is not None) else None
        )
    elif scenario_name.startswith("mature_turn_"):
        sign = np.where(yaw_cmd >= 0.0, 1.0, -1.0)
        signed_actual = yaw * sign
        ep_mean_actual = np.sum(yaw * active, axis=1) / np.maximum(steps_per_ep, 1.0)
        ep_cmd_sign = np.where(yaw_cmd[:, 0] >= 0.0, 1.0, -1.0)
        out["mean_signed_yaw_rate_rad_s"] = float(np.sum(signed_actual * active) / total_active)
        out["correct_direction_rate"] = float(np.mean((ep_mean_actual * ep_cmd_sign) > 0.0))
        out["full_horizon_correct_direction_rate"] = float(
            np.mean(((ep_mean_actual * ep_cmd_sign) > 0.0) & (steps_per_ep == active.shape[1]) & (~failed))
        )
    return out


def main(argv=None):
    args = parse_args(argv)
    configure_cloud_runtime(
        memory_fraction=args.memory_fraction,
        preallocate=False,
        xla_triton=False,
        mujoco_gl="disable",
        verbose=False,
    )
    import jax
    import jax.numpy as jp

    reference = load_cem_reference(
        args.controller, reference_weight=1.0, minimum_residual_gain=0.15
    )
    dummy_args = SimpleNamespace(
        command_conditioned=True,
        forward_command_min_m_s=0.45,
        forward_command_max_m_s=0.75,
        turn_command_min_rad_s=0.02,
        turn_command_max_rad_s=0.07,
        turn_command_straight_fraction=0.40,
        command_interval_s=2.5,
        steering_calibration=args.steering_calibration,
        forward_velocity_frame="heading",
        reset_pose="compact",
        stand_hold_s=0.2,
        stand_to_compact_s=1.0,
    )
    base_task = with_stand_startup(
        _task(
            episode_length=args.episode_length,
            direct_effective_action=True,
            geometry=args.geometry,
            explicit_phase_observation=False,
            args=dummy_args,
        ),
        dummy_args,
    )
    task = replace(
        base_task,
        terminate_lateral_drift_m=0.50,
        rolling_hip_knee_kp_scale=1.0,
        forward_velocity_frame="heading",
        handoff_speed_slew_m_s2=0.0,
        handoff_initial_speed_max_m_s=1.05,
        turn_command_interval_s=2.5,
    )
    reward_config = Rolling3DRewardConfig(
        forward_velocity=6.0,
        forward_velocity_sigma_m_s=0.15,
        turning_forward_velocity_scale=1.0,
        yaw_rate_command=3.0,
        yaw_rate_command_sigma_rad_s=0.05,
        roll_progress=0.0,
        residual_action=0.0,
        lateral_velocity=1.0,
        lateral_drift=1.5,
    )
    nominal_dr = RollingStudentDeployDomainRandomization().scaled(0.0)
    count = args.episodes
    dummy_student = _load_student_policy_fn(args.policies[0][1], args.hidden_layers)

    def make_eval_env(pool):
        base = make_brax_env_3d(task, reward_config=reward_config, cem_reference=reference, seed=args.seed)
        return make_rolling_student_dr_env_3d(
            base,
            nominal_dr,
            student_anchor_policy=lambda obs: dummy_student(obs[None, :])[0],
            student_anchor_weight=0.0,
            observation_noise_scale=0.0,
            minimum_success_turns=args.minimum_success_turns,
            command_conditioned=True,
            snapshot_pool=pool,
            resample_commands_on_reset=False,
            deceleration_command_probability=0.0,
        )

    teacher_task = replace(
        task,
        direct_effective_action=False,
        residual_pair_differential_scale=0.25,
        turn_command_interval_s=max(task.turn_command_interval_s, args.episode_length * 0.02),
    )
    teacher_env = make_brax_env_3d(
        teacher_task, reward_config=reward_config, cem_reference=reference, seed=args.seed
    )
    obs_env = make_eval_env(None)
    pool_devices = min(jax.local_device_count(), args.max_devices or jax.local_device_count())
    pool_count = ((max(count, 256) + pool_devices - 1) // pool_devices) * pool_devices
    mature_pool, _ = build_cem_snapshot_pool(
        teacher_env,
        obs_env,
        count=pool_count,
        seed=args.seed + 40_000,
        min_steps=100,
        max_steps=300,
        num_devices=pool_devices,
    )
    handoff_pool, _ = build_handoff_snapshot_pool(
        obs_env.base_env,
        args.handoff_bank,
        count=pool_count,
        seed=args.seed + 60_000,
        evaluation=True,
        num_devices=pool_devices,
    )
    mature_env = make_eval_env(mature_pool)
    handoff_env = make_eval_env(handoff_pool)
    dt = float(task.control_timestep)
    n_seg = handoff_env.base_env.num_command_segments
    assert n_seg == 4, f"Expected 4 command segments at 2.5s interval, got {n_seg}"

    half = count // 2
    yaw_pm = np.concatenate((np.full((half, n_seg), 0.06), np.full((count - half, n_seg), -0.06)), axis=0)
    scenarios = (
        ("handoff_brake_045", handoff_env, np.full((count, n_seg), 0.45), np.zeros((count, n_seg))),
        (
            "mature_step_down_075_045_070",
            mature_env,
            np.broadcast_to(np.array([0.75, 0.45, 0.45, 0.70], dtype=np.float32), (count, n_seg)),
            np.zeros((count, n_seg)),
        ),
        ("mature_turn_050", mature_env, np.full((count, n_seg), 0.50), yaw_pm),
        ("mature_turn_070", mature_env, np.full((count, n_seg), 0.70), yaw_pm),
    )

    reset_keys = jax.random.split(jax.random.PRNGKey(args.seed + 90_000), count)
    scenario_initials = {}
    for name, env, v_seq, y_seq in scenarios:
        init_state = jax.jit(jax.vmap(env.reset))(reset_keys)
        init_state = _override_commands(
            init_state,
            jp.asarray(v_seq, dtype=jp.float32),
            jp.asarray(y_seq, dtype=jp.float32),
            task,
            env=env,
        )
        jax.block_until_ready(init_state)
        scenario_initials[name] = init_state

    shared_step_batch = jax.jit(jax.vmap(handoff_env.step))

    @jax.jit
    def _rollout(s0, weights):
        def _step(carry, _):
            state, active = carry
            action = _apply_student_weights(state.obs["state"], weights)
            nxt = shared_step_batch(state, action)
            row = {
                "active": active.astype(jp.float32),
                "failed": nxt.metrics["failed"],
                "turns_step": nxt.metrics["roll_progress_rad"] / (2.0 * jp.pi),
                "vx": nxt.metrics["forward_velocity_m_s"],
                "v_cmd": nxt.metrics["forward_velocity_command"],
                "yaw": nxt.metrics["rolling_axis_heading_rate_rad_s"],
                "yaw_cmd": nxt.metrics["yaw_rate_command_rad_s"],
            }
            next_active = active & (nxt.done < 0.5)
            return (nxt, next_active), row

        _, trace = jax.lax.scan(
            _step, (s0, jp.ones((count,), dtype=jp.bool_)), None, length=args.episode_length
        )
        return trace

    def run_policy(label, policy_path):
        weights = _load_student_weights(policy_path, args.hidden_layers)
        results = {}
        for name, _, _, _ in scenarios:
            raw = jax.device_get(_rollout(scenario_initials[name], weights))
            trace = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in raw.items()}
            results[name] = _summarize_trace(trace, name, args.minimum_success_turns, dt)
        return results

    report = {
        "episodes": count,
        "episode_length": args.episode_length,
        "geometry": args.geometry,
        "handoff_bank": str(args.handoff_bank.resolve()),
        "policies": {},
    }
    for label, path in args.policies:
        report["policies"][label] = {
            "path": str(path.resolve()),
            "scenarios": run_policy(label, path),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[deceleration benchmark saved] {args.out}")
    for sc_name in [s[0] for s in scenarios]:
        print(f"\n=== {sc_name} ===")
        for label, _ in args.policies:
            m = report["policies"][label]["scenarios"][sc_name]
            print(f"  {label}: {json.dumps(m)}")


if __name__ == "__main__":
    main()
