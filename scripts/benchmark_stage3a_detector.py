#!/usr/bin/env python3
"""Stage 3A CPU MuJoCo benchmark: online transition latency & false-alarm verification."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import numpy as np

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
from dillo_mjx.terrain_detector_3d import (
    LearnedTerrainEstimator,
    ModeSwitchStateMachine,
    ProprioceptiveTerrainDetector,
)
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_ROLL_XML,
    DEFAULT_WALK_XML,
    PHYSICS_PROFILE,
    resolve_mesh_paths,
    robot_lowest_z,
    smooth_2d_binomial,
)
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, torso_gyro


EPISODE_STEPS = 550  # 11.0 s at 50 Hz
ZONE_FLAT_END_X_M = 2.20
ZONE_TRANSITION_X_M = 2.50


def build_strip_heightfield(
    *,
    scenario: str,
    seed: int,
    config: RoughTerrainConfig,
) -> tuple[np.ndarray, float]:
    """Build multi-zone strip heightfield along +x."""
    axis = np.linspace(-config.half_size_m, config.half_size_m, config.grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    edge = np.clip((config.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / config.edge_margin_m, 0.0, 1.0)
    edge = edge * edge * (3.0 - 2.0 * edge)

    if scenario == "roll_flat_control":
        return np.zeros(config.grid_size * config.grid_size, dtype=np.float32), 0.03

    if scenario in ("roll_flat_to_rough30", "walk_rough30_to_flat", "walk_rough30_control"):
        rng = np.random.default_rng(seed)
        noise = rng.uniform(0.0, 1.0, size=(config.grid_size, config.grid_size)).astype(np.float32)
        smooth = smooth_2d_binomial(noise, passes=1)
        span = max(float(np.max(smooth) - np.min(smooth)), 1e-6)
        norm = (smooth - float(np.min(smooth))) / span
        if scenario == "roll_flat_to_rough30":
            s = np.clip((xx - ZONE_FLAT_END_X_M) / (ZONE_TRANSITION_X_M - ZONE_FLAT_END_X_M), 0.0, 1.0)
            gate = s * s * (3.0 - 2.0 * s)
        elif scenario == "walk_rough30_to_flat":
            # Rough on [0.6, 2.2]m, returning smoothly to flat at >=2.5m.
            s_on = np.clip((xx - 0.40) / 0.25, 0.0, 1.0)
            s_off = np.clip((ZONE_TRANSITION_X_M - xx) / (ZONE_TRANSITION_X_M - ZONE_FLAT_END_X_M), 0.0, 1.0)
            gate = (s_on * s_on * (3.0 - 2.0 * s_on)) * (s_off * s_off * (3.0 - 2.0 * s_off))
        else:
            s_on = np.clip((xx - 0.40) / 0.25, 0.0, 1.0)
            gate = s_on * s_on * (3.0 - 2.0 * s_on)
        z_m = norm * gate * edge * 0.030
        max_z = max(float(np.max(z_m)), 0.01)
        return (z_m / max_z).astype(np.float32).reshape(-1), max_z

    if scenario == "roll_flat_to_slope6":
        tan_theta = math.tan(math.radians(6.0))
        x0 = ZONE_FLAT_END_X_M
        trans = 0.30
        s = np.clip((xx - x0) / trans, 0.0, 1.0)
        ramp_h = trans * (s**3 - 0.5 * s**4)
        linear_h = 0.5 * trans + np.maximum(xx - (x0 + trans), 0.0)
        z_m = tan_theta * np.where(xx <= x0, 0.0, np.where(xx < x0 + trans, ramp_h, linear_h)) * edge
        max_z = max(float(np.max(z_m)), 0.05)
        return np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1), max_z

    raise ValueError(f"Unknown scenario: {scenario!r}")


def run_stage3a_trial(task_args: dict) -> dict:
    scenario = task_args["scenario"]
    seed = int(task_args["seed"])
    mode = "roll" if scenario.startswith("roll_") else "walk"
    xml_path = Path(task_args["xml_path"])
    policy = Policy(Path(task_args["policy_path"]))

    base_xml = resolve_mesh_paths(xml_path.read_text(encoding="utf-8"), xml_path.parent)
    if mode == "walk":
        base_xml = limit_collision_hulls(base_xml, 256)
    cfg = RoughTerrainConfig(max_height_m=0.05, seed=seed)
    samples, max_z = build_strip_heightfield(scenario=scenario, seed=seed, config=cfg)
    model = mujoco.MjModel.from_xml_string(
        inject_heightfield(base_xml, RoughTerrainConfig(max_height_m=max_z, seed=seed))
    )
    model.hfield_data[:] = samples
    geom_name = "rollingquad_2" if mode == "walk" else "rollingquad_2_abd10_convex"
    apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry=geom_name)))
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)

    data = mujoco.MjData(model)
    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id
    model.actuator_gainprm[ai, 0] = policy.kps
    model.actuator_biasprm[ai, 1] = -policy.kps
    model.actuator_biasprm[ai, 2] = -policy.kds

    if mode == "walk":
        cmd = np.array([0.40, 0.0, 0.0], dtype=np.float32)
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        data.qpos[qi] = policy.center
        data.qvel[:] = 0.0
        data.ctrl[ai] = policy.center
        mujoco.mj_forward(model, data)
        data.qpos[2] += 0.0005 - robot_lowest_z(model, data)
        mujoco.mj_forward(model, data)
        history = cold_history()
        last_action = np.zeros(12, dtype=np.float32)
    else:
        cmd = np.array([0.55, 0.0, 0.0], dtype=np.float32)
        with np.load(task_args["handoff_bank"], allow_pickle=False) as bank:
            row_idx = seed % int(bank["qpos"].shape[0])
            data.qpos[:] = bank["qpos"][row_idx]
            data.qvel[:] = bank["qvel"][row_idx]
            data.ctrl[:] = bank["ctrl"][row_idx]
            history = np.asarray(bank["history"][row_idx], dtype=np.float32).reshape(20, 36).copy()
            last_action = np.asarray(bank["previous_action"][row_idx], dtype=np.float32).copy()
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        mujoco.mj_forward(model, data)
        low_z = robot_lowest_z(model, data)
        if low_z < 0.0005:
            data.qpos[2] += 0.0005 - low_z
            mujoco.mj_forward(model, data)
        history[:, 6:9] = cmd
        history[:, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    detector = (
        LearnedTerrainEstimator(Path(task_args["estimator_json"]))
        if task_args.get("estimator_json")
        else ProprioceptiveTerrainDetector()
    )
    fsm = ModeSwitchStateMachine(initial_state="ROLL" if mode == "roll" else "WALK")
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))

    failed = False
    crossed_time_s = None
    false_trigger = False
    detected = False
    detect_time_s = None
    detect_source = "none"
    survived_at_detect = False
    fsm_switched = False

    for _ in range(EPISODE_STEPS):
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = cmd
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - policy.center
        frame[24:36] = last_action

        history = np.roll(history, 1, axis=0)
        history[0] = frame

        det = detector.update(history, policy.scale, mode=mode, cmd_vx=float(cmd[0]))
        fsm_out = fsm.step(det, cmd_vx=float(cmd[0]), dt_s=CONTROL_DT_S)
        if fsm_out["transition_event"] is not None:
            fsm_switched = True

        x = float(data.qpos[0])
        t = float(data.time)
        if scenario in ("roll_flat_to_rough30", "roll_flat_to_slope6"):
            if x < ZONE_FLAT_END_X_M - 0.25 and det["rough_confirmed"]:
                false_trigger = True
            if crossed_time_s is None and x >= ZONE_FLAT_END_X_M - 0.15:
                crossed_time_s = t
            if not detected and crossed_time_s is not None and det["rough_confirmed"]:
                detected = True
                detect_time_s = t
                detect_source = det["trigger_source"]
                survived_at_detect = not failed
        elif scenario == "roll_flat_control":
            if det["rough_confirmed"]:
                false_trigger = True
        elif scenario == "walk_rough30_to_flat":
            if 1.20 <= x <= ZONE_FLAT_END_X_M and det["flat_confirmed"]:
                false_trigger = True
            if crossed_time_s is None and x >= ZONE_TRANSITION_X_M:
                crossed_time_s = t
            if not detected and crossed_time_s is not None and det["flat_confirmed"]:
                detected = True
                detect_time_s = t
                detect_source = "walk_flat"
                survived_at_detect = not failed
        elif scenario == "walk_rough30_control":
            if x >= 1.20 and det["flat_confirmed"]:
                false_trigger = True

        raw = np.clip(policy(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
        data.ctrl[ai] = policy.target(raw)
        last_action = raw

        for _ in range(repeat):
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                failed = True
                break
        if failed:
            break
        R = data.xmat[torso].reshape(3, 3)
        z = float(data.qpos[2])
        if abs(float(data.qpos[1])) > 1.20:
            failed = True
            break
        if mode == "walk":
            tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
            if z < 0.09 or z > 0.55 or tilt > 1.0:
                failed = True
                break
        else:
            axis_tilt = math.acos(float(np.clip(abs(R[1, 1]), 0.0, 1.0)))
            if z < 0.06 or z > 0.55 or axis_tilt > 0.85:
                failed = True
                break

    latency = (
        float(detect_time_s - crossed_time_s)
        if detected and detect_time_s is not None and crossed_time_s is not None
        else None
    )
    return {
        "scenario": scenario,
        "mode": mode,
        "seed": seed,
        "survived_episode": not failed,
        "max_x_m": float(data.qpos[0]),
        "crossed_boundary": crossed_time_s is not None,
        "false_trigger": bool(false_trigger),
        "detected": bool(detected),
        "latency_s": latency,
        "detect_source": detect_source,
        "survived_at_detect": bool(survived_at_detect),
        "fsm_switched": bool(fsm_switched),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-policy", type=Path, required=True)
    parser.add_argument("--roll-policy", type=Path, required=True)
    parser.add_argument("--handoff-bank", type=Path, required=True)
    parser.add_argument("--walk-xml", type=Path, default=DEFAULT_WALK_XML)
    parser.add_argument("--roll-xml", type=Path, default=DEFAULT_ROLL_XML)
    parser.add_argument("--estimator-json", type=Path, default=None, help="optional Stage 3B terrain_estimator.json")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    scenarios = (
        ("roll_flat_to_rough30", args.roll_policy, args.roll_xml),
        ("roll_flat_to_slope6", args.roll_policy, args.roll_xml),
        ("roll_flat_control", args.roll_policy, args.roll_xml),
        ("walk_rough30_to_flat", args.walk_policy, args.walk_xml),
        ("walk_rough30_control", args.walk_policy, args.walk_xml),
    )
    tasks = [
        {
            "scenario": sc,
            "seed": 300 + s,
            "policy_path": str(pol.resolve()),
            "xml_path": str(xml_p.resolve()),
            "handoff_bank": str(args.handoff_bank.resolve()),
            "estimator_json": str(args.estimator_json.resolve()) if args.estimator_json is not None else None,
        }
        for sc, pol, xml_p in scenarios
        for s in range(args.seeds)
    ]
    print(f"[Stage 3A] Running {len(tasks)} multi-zone detector trials on {args.workers} workers...", flush=True)
    if args.workers <= 1:
        rows = [run_stage3a_trial(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_stage3a_trial, tasks))

    summary = {}
    lines = [
        "# Stage 3A 纯本体在线地形检测器多区切换评测报告",
        "",
        "| 场景 | 回合数 | 误报率 | 检出率 | 平均检测延迟 (s) | 检出时存活率 | 主要触发源 | 最大前进距离 (m) |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for sc, _, _ in scenarios:
        grp = [r for r in rows if r["scenario"] == sc]
        latencies = [r["latency_s"] for r in grp if r["latency_s"] is not None]
        sources = [r["detect_source"] for r in grp if r["detect_source"] != "none"]
        agg = {
            "n": len(grp),
            "false_trigger_rate": float(np.mean([r["false_trigger"] for r in grp])),
            "detection_rate": float(np.mean([r["detected"] for r in grp])),
            "mean_latency_s": float(np.mean(latencies)) if latencies else None,
            "survived_at_detect_rate": float(np.mean([r["survived_at_detect"] for r in grp])),
            "mean_max_x_m": float(np.mean([r["max_x_m"] for r in grp])),
            "sources": sources,
        }
        summary[sc] = agg
        lat_str = "--" if agg["mean_latency_s"] is None else f"{agg['mean_latency_s']:.2f}"
        src_str = ",".join(sorted(set(sources))) if sources else "--"
        lines.append(
            f"| {sc} | {agg['n']} | {agg['false_trigger_rate']:.0%} | {agg['detection_rate']:.0%} | "
            f"{lat_str} | {agg['survived_at_detect_rate']:.0%} | {src_str} | {agg['mean_max_x_m']:.2f} |"
        )
    md_text = "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stage3a_report.json").write_text(json.dumps({"summary": summary, "trials": rows}, indent=2) + "\n", encoding="utf-8")
    (args.out / "stage3a_summary.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
