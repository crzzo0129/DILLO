#!/usr/bin/env python3
"""Collect labeled proprioceptive 20x36 sequences across diverse terrains for Stage 3B."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
from scripts.benchmark_stage3a_detector import build_strip_heightfield
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_ROLL_XML,
    DEFAULT_WALK_XML,
    PHYSICS_PROFILE,
    build_heightfield_samples,
    resolve_mesh_paths,
    robot_lowest_z,
)
from scripts.rolling_handoff import effective_action
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, torso_gyro


FRAME_NOISE_SIGMA = np.concatenate(
    [
        np.full(3, 0.20, dtype=np.float32),
        np.full(3, 0.05, dtype=np.float32),
        np.zeros(6, dtype=np.float32),
        np.full(12, 0.01, dtype=np.float32),
        np.zeros(12, dtype=np.float32),
    ]
)


def local_terrain_stats(
    x: float,
    y: float,
    samples: np.ndarray,
    max_z: float,
    config: RoughTerrainConfig,
    window_m: float = 0.35,
    heading_rad: float = 0.0,
) -> tuple[float, float]:
    """Return plane-detrended (rough_ptv_mm, signed_slope_deg along heading_rad) in +-window_m around (x, y)."""
    grid = samples.reshape(config.grid_size, config.grid_size) * float(max_z)
    step_m = 2.0 * config.half_size_m / (config.grid_size - 1)
    cx = (x + config.half_size_m) / step_m
    cy = (y + config.half_size_m) / step_m
    r = max(1, int(round(window_m / step_m)))
    ix0 = max(0, int(round(cx)) - r)
    ix1 = min(config.grid_size, int(round(cx)) + r + 1)
    iy0 = max(0, int(round(cy)) - r)
    iy1 = min(config.grid_size, int(round(cy)) + r + 1)
    patch = grid[iy0:iy1, ix0:ix1]
    if patch.size == 0:
        return 0.0, 0.0
    xs_local = (np.arange(ix0, ix1, dtype=np.float64) * step_m - config.half_size_m) - float(x)
    ys_local = (np.arange(iy0, iy1, dtype=np.float64) * step_m - config.half_size_m) - float(y)
    dx_grid, dy_grid = np.meshgrid(xs_local, ys_local, indexing="xy")
    A = np.column_stack([dx_grid.ravel(), dy_grid.ravel(), np.ones(patch.size, dtype=np.float64)])
    coeffs, _, _, _ = np.linalg.lstsq(A, patch.ravel().astype(np.float64), rcond=None)
    dz_dx, dz_dy = float(coeffs[0]), float(coeffs[1])
    directional_grad = dz_dx * math.cos(float(heading_rad)) + dz_dy * math.sin(float(heading_rad))
    residual = patch.ravel().astype(np.float64) - A @ coeffs
    rough_ptv_mm = float((np.max(residual) - np.min(residual)) * 1000.0)
    signed_slope_deg = float(math.degrees(math.atan(directional_grad)))
    return rough_ptv_mm, signed_slope_deg


def collect_one_episode(task_args: dict) -> dict:
    ep_id = int(task_args["episode_id"])
    mode = task_args["mode"]
    kind = task_args["kind"]
    level = float(task_args["level"])
    smooth_passes = int(task_args["smooth_passes"])
    cmd = np.asarray(task_args["cmd"], dtype=np.float32)
    noise_scale = float(task_args["noise_scale"])
    seed = int(task_args["seed"])
    rng = np.random.default_rng(seed)

    policy = Policy(Path(task_args["policy_path"]))
    xml_path = Path(task_args["xml_path"])
    base_xml = resolve_mesh_paths(xml_path.read_text(encoding="utf-8"), xml_path.parent)
    if mode == "walk" and "convex" not in xml_path.name:
        base_xml = limit_collision_hulls(base_xml, 256)

    cfg = RoughTerrainConfig(max_height_m=0.05, seed=seed)
    if kind in ("rough", "slope"):
        samples, max_z = build_heightfield_samples(
            terrain_type=kind,
            level=level,
            seed=seed,
            mode=mode,
            config=cfg,
            smooth_passes=smooth_passes,
        )
    elif kind == "downhill_to_flat":
        axis = np.linspace(-cfg.half_size_m, cfg.half_size_m, cfg.grid_size, dtype=np.float32)
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        edge = np.clip((cfg.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / cfg.edge_margin_m, 0.0, 1.0)
        edge = edge * edge * (3.0 - 2.0 * edge)
        # Elevated plateau x <= 0.3 -> -|level| deg downhill [0.3, 3.1] -> flat ground x >= 3.1
        tan_t = math.tan(math.radians(abs(float(level))))
        x0, x1, r = 0.30, 3.10, 0.40
        s_up = np.clip((xx - x0) / r, 0.0, 1.0)
        h_up = r * (s_up**3 - 0.5 * s_up**4)
        h_mid = np.clip(xx - (x0 + r), 0.0, max(0.0, (x1 - r) - (x0 + r)))
        s_dn = np.clip((xx - (x1 - r)) / r, 0.0, 1.0)
        h_dn = r * (s_dn - s_dn**3 + 0.5 * s_dn**4)
        drop = tan_t * (h_up + h_mid + h_dn)
        peak = float(np.max(drop))
        z_m = np.maximum(peak - drop, 0.0) * edge
        max_z = max(float(np.max(z_m)), 0.05)
        samples = np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1)
    else:
        samples, max_z = build_strip_heightfield(scenario=kind, seed=seed, config=cfg)

    cfg_for_xml = RoughTerrainConfig(max_height_m=max(float(max_z), 0.015), seed=seed)
    model = mujoco.MjModel.from_xml_string(
        inject_heightfield(base_xml, cfg_for_xml)
    )
    model.hfield_data[:] = samples
    geom_name = "rollingquad_2_abd10_convex" if "convex" in xml_path.name else ("rollingquad_2" if mode == "walk" else "rollingquad_2_abd10_convex")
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

    spawn_h = float(surface_height(np, np.array([0.0, 0.0], dtype=np.float32), samples, cfg_for_xml))
    if mode == "walk":
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        data.qpos[qi] = policy.center
        data.qvel[:] = 0.0
        data.ctrl[ai] = policy.center
        mujoco.mj_forward(model, data)
        data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
        mujoco.mj_forward(model, data)
        history = cold_history()
        last_target = policy.center.copy()
        last_action = np.zeros(12, dtype=np.float32)
        warmup_ticks = 30
    else:
        with np.load(task_args["handoff_bank"], allow_pickle=False) as bank:
            row_idx = seed % int(bank["qpos"].shape[0])
            data.qpos[:] = bank["qpos"][row_idx]
            data.qvel[:] = bank["qvel"][row_idx]
            data.ctrl[:] = bank["ctrl"][row_idx]
            history = np.asarray(bank["history"][row_idx], dtype=np.float32).reshape(20, 36).copy()
            last_action = np.asarray(bank["previous_action"][row_idx], dtype=np.float32).copy()
            last_target = policy.target(last_action)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        mujoco.mj_forward(model, data)
        low_z = robot_lowest_z(model, data)
        if low_z < spawn_h + 0.0005:
            data.qpos[2] += (spawn_h + 0.0005) - low_z
            mujoco.mj_forward(model, data)
        history[:, 6:9] = cmd
        history[:, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        warmup_ticks = 20

    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    steps = int(task_args.get("steps", 450))
    gyro_bias = rng.uniform(-0.03, 0.03, size=3).astype(np.float32) if noise_scale > 0.0 else np.zeros(3, dtype=np.float32)
    grav_bias = rng.uniform(-0.015, 0.015, size=3).astype(np.float32) if noise_scale > 0.0 else np.zeros(3, dtype=np.float32)
    enc_bias = rng.uniform(-0.01, 0.01, size=12).astype(np.float32) if noise_scale > 0.0 else np.zeros(12, dtype=np.float32)

    features_list = []
    labels_list = []
    rough_labels_list = []
    slope_labels_list = []
    rough_mm_list = []
    slope_deg_list = []
    mode_list = []

    for tick in range(steps):
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        step_cmd = cmd.copy()
        if mode == "roll" and kind == "downhill_to_flat":
            # Slew command smoothly from 0.45 m/s (downhill braking) to cmd[0] upon reaching flat toe (x >= 3.0 m)
            x_curr = float(data.qpos[0])
            if x_curr < 3.0:
                step_cmd[0] = 0.45
            else:
                ramp_u = min(1.0, (x_curr - 3.0) / 0.80)
                step_cmd[0] = float(0.45 + ramp_u * (float(cmd[0]) - 0.45))
        elif mode == "roll" and kind == "rough" and level == 0.0 and (ep_id % 3 == 0):
            # Include smooth flat-ground acceleration/deceleration ramps (0.45 <-> cmd[0]) so accelerating on flat is never confused with uphill
            phase_u = 0.5 * (1.0 - math.cos(2.0 * math.pi * float(tick) / 180.0))
            step_cmd[0] = float(0.45 + phase_u * (max(float(cmd[0]), 0.85) - 0.45))
        if abs(float(cmd[2])) < 1e-4 and (ep_id % 2 == 1):
            y_pos = float(data.qpos[1])
            if mode == "walk":
                hdg_c = math.atan2(float(R[1, 0]), float(R[0, 0]))
                des_c = float(np.clip(-0.25 * y_pos, -0.45, 0.45))
                step_cmd[2] = float(np.clip(-0.50 * math.atan2(math.sin(hdg_c - des_c), math.cos(hdg_c - des_c)), -0.30, 0.30))
            else:
                ax_err = math.atan2(-float(R[0, 1]), float(R[1, 1]))
                des_r = float(np.clip(-0.20 * y_pos, -0.35, 0.35))
                step_cmd[2] = float(np.clip(-1.0 * math.atan2(math.sin(ax_err - des_r), math.cos(ax_err - des_r)), -0.35, 0.35))
        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = step_cmd
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - policy.center
        frame[24:36] = last_action
        if noise_scale > 0.0:
            frame[0:3] += gyro_bias
            frame[3:6] += grav_bias
            frame[12:24] += enc_bias
            frame = frame + noise_scale * FRAME_NOISE_SIGMA * rng.normal(size=36).astype(np.float32)

        history = np.roll(history, 1, axis=0)
        history[0] = frame

        raw = np.clip(policy(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
        target = policy.target(raw)
        if "target_rate_limits_rad_s" in policy.doc:
            cap = np.asarray(policy.doc["target_rate_limits_rad_s"], dtype=np.float32) * float(policy.doc["target_rate_limit_timestep_s"])
            target = np.clip(target, last_target - cap, last_target + cap)
        data.ctrl[ai] = target
        last_target = target
        last_action = effective_action(policy, target)

        if tick >= warmup_ticks and tick % 2 == 0:
            x, y = float(data.qpos[0]), float(data.qpos[1])
            if abs(x) > cfg_for_xml.half_size_m - cfg_for_xml.edge_margin_m - 0.30:
                break
            heading_rad = (
                math.atan2(float(R[1, 0]), float(R[0, 0]))
                if mode == "walk"
                else math.atan2(-float(R[0, 1]), float(R[1, 1]))
            )
            # Measure roughness over +-0.35m (7x7 heightfield cells) so 30-38mm rough wavelengths are captured,
            # while measuring signed slope on the causal +-0.25m contact footprint.
            back_offset_m = 0.08 if mode == "walk" else 0.14
            ptv_mm, _ = local_terrain_stats(
                x,
                y,
                samples,
                max_z,
                cfg_for_xml,
                window_m=0.35,
                heading_rad=heading_rad,
            )
            _, slope_deg = local_terrain_stats(
                x - back_offset_m * math.cos(heading_rad),
                y - back_offset_m * math.sin(heading_rad),
                samples,
                max_z,
                cfg_for_xml,
                window_m=0.25,
                heading_rad=heading_rad,
            )
            if kind in ("slope", "roll_flat_to_slope6", "downhill_to_flat"):
                ptv_mm = 0.0
            # Head 1: discrete surface roughness classification (1=rough, 0=smooth, -1=margin)
            if ptv_mm >= 16.5:
                y_rough = 1
            elif ptv_mm <= 8.5:
                y_rough = 0
            else:
                y_rough = -1
            # Head 2: discrete 3-class slope classification (0=downhill, 1=flat, 2=uphill, -1=margin)
            if slope_deg <= -2.2:
                y_slope = 0
            elif -1.2 <= slope_deg <= 1.2:
                y_slope = 1
            elif slope_deg >= 2.2:
                y_slope = 2
            else:
                y_slope = -1
            # Legacy combined unrollable binary label kept for dataset metadata
            if ptv_mm >= 15.0 or slope_deg >= 2.5:
                y_bin = 1
            elif ptv_mm <= 8.0 and slope_deg <= 1.0:
                y_bin = 0
            else:
                y_bin = -1
            feat = np.concatenate(
                [
                    history.reshape(-1),
                    np.array([1.0 if mode == "walk" else 0.0, 1.0 if mode == "roll" else 0.0, float(step_cmd[0])], dtype=np.float32),
                ]
            )
            features_list.append(feat)
            labels_list.append(y_bin)
            rough_labels_list.append(y_rough)
            slope_labels_list.append(y_slope)
            rough_mm_list.append(ptv_mm)
            slope_deg_list.append(slope_deg)
            mode_list.append(0 if mode == "walk" else 1)

        failed = False
        for _ in range(repeat):
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                failed = True
                break
        if failed or abs(float(data.qpos[1])) > 2.80:
            break
        R = data.xmat[torso].reshape(3, 3)
        z_agl = float(data.qpos[2]) - float(
            surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg_for_xml)
        )
        if mode == "walk":
            if z_agl < 0.09 or z_agl > 0.55 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.05:
                break
        else:
            if z_agl < 0.04 or z_agl > 0.55 or math.asin(float(np.clip(abs(R[2, 1]), 0.0, 1.0))) > 0.65:
                break

    n = len(features_list)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "features": np.asarray(features_list, dtype=np.float32),
        "labels": np.asarray(labels_list, dtype=np.int32),
        "rough_labels": np.asarray(rough_labels_list, dtype=np.int32),
        "slope_labels": np.asarray(slope_labels_list, dtype=np.int32),
        "rough_mm": np.asarray(rough_mm_list, dtype=np.float32),
        "slope_deg": np.asarray(slope_deg_list, dtype=np.float32),
        "mode_id": np.asarray(mode_list, dtype=np.int32),
        "episode_id": np.full(n, ep_id, dtype=np.int32),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-policy", type=Path, required=True)
    parser.add_argument("--roll-policy", type=Path, required=True)
    parser.add_argument("--handoff-bank", type=Path, required=True)
    parser.add_argument("--walk-xml", type=Path, default=DEFAULT_ROLL_XML)
    parser.add_argument("--roll-xml", type=Path, default=DEFAULT_ROLL_XML)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    tasks = []
    ep_id = 0
    # Walk recipes
    walk_cmds = ([0.25, 0.0, 0.0], [0.38, 0.0, 0.0], [0.50, 0.0, 0.0], [0.35, 0.0, 0.25], [0.35, 0.0, -0.25])
    walk_terrains = [
        ("rough", 0.0, 1), ("rough", 0.0, 1), ("rough", 0.005, 1),
        ("rough", 0.015, 1), ("rough", 0.025, 1), ("rough", 0.030, 1),
        ("rough", 0.035, 1), ("rough", 0.030, 4),
        ("slope", 3.0, 0), ("slope", 6.0, 0), ("slope", 10.0, 0),
        ("slope", -3.0, 0), ("slope", -6.0, 0), ("slope", -10.0, 0),
        ("walk_rough30_to_flat", 0.030, 1), ("walk_rough30_to_flat", 0.030, 1),
        ("walk_rough30_control", 0.030, 1),
    ]
    for kind, lvl, passes in walk_terrains:
        for idx, cmd in enumerate(walk_cmds):
            for rep in range(2):
                tasks.append({
                    "episode_id": ep_id,
                    "mode": "walk",
                    "kind": kind,
                    "level": lvl,
                    "smooth_passes": passes,
                    "cmd": cmd,
                    "noise_scale": 0.0 if (ep_id % 4 == 0) else (0.35 if ep_id % 2 == 0 else 0.75),
                    "seed": 1000 + ep_id,
                    "steps": 450,
                    "policy_path": str(args.walk_policy.resolve()),
                    "xml_path": str(args.walk_xml.resolve()),
                    "handoff_bank": str(args.handoff_bank.resolve()),
                })
                ep_id += 1

    # Roll recipes (full V7 speed & steering spectrum: 0.40 - 1.10 m/s + +-0.25 rad/s turns)
    roll_cmds = (
        [0.40, 0.0, 0.0],
        [0.60, 0.0, 0.0],
        [0.85, 0.0, 0.0],
        [1.10, 0.0, 0.0],
        [0.65, 0.0, 0.25],
        [0.65, 0.0, -0.25],
    )
    roll_terrains = [
        ("rough", 0.0, 1), ("rough", 0.0, 1), ("rough", 0.005, 1),
        ("rough", 0.015, 1), ("rough", 0.025, 1), ("rough", 0.030, 1),
        ("rough", 0.035, 1), ("rough", 0.038, 1), ("rough", 0.035, 4),
        ("slope", 3.0, 0), ("slope", 6.0, 0), ("slope", 10.0, 0),
        ("slope", -3.0, 0), ("slope", -6.0, 0), ("slope", -10.0, 0),
        ("downhill_to_flat", -5.0, 0), ("downhill_to_flat", -6.0, 0),
        ("roll_flat_to_rough30", 0.030, 1), ("roll_flat_to_rough30", 0.030, 1),
        ("roll_flat_to_slope6", 6.0, 0),
    ]
    for kind, lvl, passes in roll_terrains:
        for cmd in roll_cmds:
            for rep in range(2):
                tasks.append({
                    "episode_id": ep_id,
                    "mode": "roll",
                    "kind": kind,
                    "level": lvl,
                    "smooth_passes": passes,
                    "cmd": cmd,
                    "noise_scale": 0.0 if (ep_id % 4 == 0) else (0.40 if ep_id % 2 == 0 else 0.90),
                    "seed": 2000 + ep_id,
                    "steps": 400,
                    "policy_path": str(args.roll_policy.resolve()),
                    "xml_path": str(args.roll_xml.resolve()),
                    "handoff_bank": str(args.handoff_bank.resolve()),
                })
                ep_id += 1

    print(f"[Stage 3B data] Collecting {len(tasks)} CPU MuJoCo episodes on {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(collect_one_episode, tasks))

    valid = [r for r in results if r["n"] > 0]
    features = np.concatenate([r["features"] for r in valid], axis=0)
    labels = np.concatenate([r["labels"] for r in valid], axis=0)
    rough_labels = np.concatenate([r["rough_labels"] for r in valid], axis=0)
    slope_labels = np.concatenate([r["slope_labels"] for r in valid], axis=0)
    rough_mm = np.concatenate([r["rough_mm"] for r in valid], axis=0)
    slope_deg = np.concatenate([r["slope_deg"] for r in valid], axis=0)
    mode_id = np.concatenate([r["mode_id"] for r in valid], axis=0)
    episode_id = np.concatenate([r["episode_id"] for r in valid], axis=0)

    args.out.mkdir(parents=True, exist_ok=True)
    out_npz = args.out / "dataset.npz"
    np.savez_compressed(
        out_npz,
        features=features,
        labels=labels,
        rough_labels=rough_labels,
        slope_labels=slope_labels,
        rough_mm=rough_mm,
        slope_deg=slope_deg,
        mode_id=mode_id,
        episode_id=episode_id,
    )
    meta = {
        "episodes": len(valid),
        "samples": int(len(labels)),
        "walk_samples": int(np.sum(mode_id == 0)),
        "roll_samples": int(np.sum(mode_id == 1)),
        "rough_smooth_samples": int(np.sum(rough_labels == 0)),
        "rough_pos_samples": int(np.sum(rough_labels == 1)),
        "slope_downhill_samples": int(np.sum(slope_labels == 0)),
        "slope_flat_samples": int(np.sum(slope_labels == 1)),
        "slope_uphill_samples": int(np.sum(slope_labels == 2)),
        "feature_dim": int(features.shape[1]),
    }
    (args.out / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3B data] Saved {out_npz}: {meta}", flush=True)


if __name__ == "__main__":
    main()
