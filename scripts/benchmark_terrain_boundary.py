#!/usr/bin/env python3
"""Stage 1 CPU MuJoCo benchmark: Walk vs Roll terrain boundary and 36x20 separability."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import numpy as np

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, torso_gyro


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WALK_XML = PROJECT_ROOT / "assets" / "rollingquad_description_2" / "mjcf" / "rollingquad.xml"
DEFAULT_ROLL_XML = (
    PROJECT_ROOT / "assets" / "rollingquad_description_2" / "mjcf" / "rollingquad_abd10_convex.xml"
)
CONTROL_DT_S = 0.02
PHYSICS_PROFILE = "cg12_dt2"
EPISODE_STEPS = 400  # 8.0 s at 50 Hz
WALK_TERRAIN_ACTIVE_X_M = 0.80
ROLL_TERRAIN_ACTIVE_X_M = 1.20


def resolve_mesh_paths(xml_text: str, xml_dir: Path) -> str:
    """Resolve relative <mesh file="..."> paths so from_xml_string works anywhere."""
    root = ET.fromstring(xml_text)
    for mesh in root.findall("./asset/mesh"):
        file_attr = mesh.get("file")
        if file_attr:
            path = Path(file_attr)
            if not path.is_absolute():
                mesh.set("file", (xml_dir / path).resolve().as_posix())
    return ET.tostring(root, encoding="unicode")


def smooth_2d_binomial(noise: np.ndarray, passes: int) -> np.ndarray:
    """Apply k separable binomial smoothing passes to 2-D noise."""
    out = np.asarray(noise, dtype=np.float32)
    for _ in range(max(0, int(passes))):
        out = (np.roll(out, 1, axis=0) + 2.0 * out + np.roll(out, -1, axis=0)) * 0.25
        out = (np.roll(out, 1, axis=1) + 2.0 * out + np.roll(out, -1, axis=1)) * 0.25
    return out


def build_heightfield_samples(
    *,
    terrain_type: str,
    level: float,
    seed: int,
    mode: str,
    config: RoughTerrainConfig,
    smooth_passes: int = 1,
) -> tuple[np.ndarray, float]:
    """Build normalized hfield_data in [0, 1] plus the true vertical size[2] in meters."""
    axis = np.linspace(-config.half_size_m, config.half_size_m, config.grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")

    if terrain_type == "rough":
        if level <= 0.0:
            return np.zeros(config.grid_size * config.grid_size, dtype=np.float32), max(config.max_height_m, 0.01)
        rng = np.random.default_rng(seed)
        noise = rng.uniform(0.0, 1.0, size=(config.grid_size, config.grid_size)).astype(np.float32)
        smooth = smooth_2d_binomial(noise, smooth_passes)
        span = max(float(np.max(smooth) - np.min(smooth)), 1e-6)
        norm = (smooth - float(np.min(smooth))) / span
        if mode == "walk":
            dist = np.sqrt(xx * xx + yy * yy)
            gate = np.clip((dist - config.spawn_radius_m) / config.transition_m, 0.0, 1.0)
        else:
            gate = np.clip((xx - 0.80) / 0.40, 0.0, 1.0)
        gate = gate * gate * (3.0 - 2.0 * gate)
        edge = np.clip((config.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / config.edge_margin_m, 0.0, 1.0)
        edge = edge * edge * (3.0 - 2.0 * edge)
        z_m = norm * gate * edge * float(level)
        max_z = max(float(np.max(z_m)), 0.01)
        return (z_m / max_z).astype(np.float32).reshape(-1), max_z

    if terrain_type == "slope":
        if abs(level) < 1e-9:
            return np.zeros(config.grid_size * config.grid_size, dtype=np.float32), 0.05
        tan_theta = math.tan(math.radians(abs(float(level))))
        x0 = 1.0
        trans = 0.50
        # Smoothstep ramp from x0 to x0 + trans, then linear slope beyond x0 + trans/2.
        s = np.clip((xx - x0) / trans, 0.0, 1.0)
        # Integral of smoothstep gives C1 height profile matching constant slope at x >= x0 + trans.
        ramp_h = trans * (s**3 - 0.5 * s**4)
        linear_h = 0.5 * trans + np.maximum(xx - (x0 + trans), 0.0)
        raw_h = tan_theta * np.where(xx <= x0, 0.0, np.where(xx < x0 + trans, ramp_h, linear_h))
        if float(level) >= 0.0:
            edge = np.clip((config.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / config.edge_margin_m, 0.0, 1.0)
            z_m = raw_h * (edge * edge * (3.0 - 2.0 * edge))
            max_z = max(float(np.max(z_m)), 0.05)
        else:
            # Downhill slope: start on an elevated plateau for xx <= x0 and descend smoothly along +x.
            max_drop = max(float(np.max(raw_h)), 0.05)
            edge = np.clip((config.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / config.edge_margin_m, 0.0, 1.0)
            z_m = np.maximum(max_drop - raw_h, 0.0) * (edge * edge * (3.0 - 2.0 * edge))
            max_z = max(float(np.max(z_m)), 0.05)
        return np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1), max_z

    raise ValueError(f"Unknown terrain_type: {terrain_type!r}")


def build_terrain_model(
    xml_path: Path,
    *,
    terrain_type: str,
    level: float,
    seed: int,
    mode: str,
    smooth_passes: int = 1,
    max_hull_vertices: int = 256,
) -> mujoco.MjModel:
    """Compile an MjModel with heightfield ground and cg12_dt2 physics options."""
    base_xml = xml_path.read_text(encoding="utf-8")
    resolved_xml = resolve_mesh_paths(base_xml, xml_path.parent)
    if max_hull_vertices > 0 and mode == "walk":
        resolved_xml = limit_collision_hulls(resolved_xml, max_hull_vertices)
    cfg = RoughTerrainConfig(max_height_m=max(abs(float(level)), 0.015), seed=seed)
    samples, max_z = build_heightfield_samples(
        terrain_type=terrain_type,
        level=level,
        seed=seed,
        mode=mode,
        config=cfg,
        smooth_passes=smooth_passes,
    )
    cfg_for_xml = RoughTerrainConfig(max_height_m=max_z, seed=seed)
    hfield_xml = inject_heightfield(resolved_xml, cfg_for_xml)
    model = mujoco.MjModel.from_xml_string(hfield_xml)
    model.hfield_data[:] = samples
    geom_name = "rollingquad_2" if mode == "walk" else "rollingquad_2_abd10_convex"
    profile = physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry=geom_name))
    apply_physics_options_3d(model, profile)
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    return model


def robot_lowest_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Compute world minimum Z among floor-colliding robot geoms (works on plane & hfield)."""
    lowest = float("inf")
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) == 0:
            continue
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue
        row = data.geom_xmat[g].reshape(3, 3)[2]
        kind = int(model.geom_type[g])
        size = model.geom_size[g]
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[g])
            start = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            verts = model.mesh_vert[start : start + count]
            bottom = float(np.min(verts @ row))
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            bottom = -float(size[0])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            bottom = -float(size[0]) - float(size[1]) * abs(float(row[2]))
        elif kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            bottom = -float(np.linalg.norm(row * size))
        elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            bottom = -float(size[0]) * float(np.linalg.norm(row[:2])) - float(size[1]) * abs(float(row[2]))
        else:
            bottom = -float(np.sum(np.abs(row) * size))
        lowest = min(lowest, float(data.geom_xpos[g, 2]) + bottom)
    return lowest


def extract_proprioceptive_features(hist: np.ndarray, scale: np.ndarray, mode: str) -> dict[str, float]:
    """Extract online-computable indicators purely from the 20x36 actor history."""
    gyro = hist[:, 0:3]
    grav = hist[:, 3:6]
    jerr = hist[:, 12:24]
    act = hist[:, 24:36] * scale[None, :]

    gyro_diff = np.diff(gyro, axis=0)
    gyro_hf_rms = float(np.sqrt(np.mean(gyro_diff * gyro_diff)))
    if mode == "walk":
        non_primary_gyro_std = float(np.mean(np.std(gyro[:, 0:2], axis=0)))
        gravity_jitter = float(np.mean(np.std(grav[:, 0:2], axis=0)))
    else:
        non_primary_gyro_std = float(np.mean(np.std(gyro[:, [0, 2]], axis=0)))
        gravity_jitter = float(np.std(grav[:, 1]))

    track_res = float(np.sqrt(np.mean((jerr[0] - act[0]) ** 2)))
    joint_diff_std = float(np.std(np.diff(jerr, axis=0)))
    roll_rate_std = float(np.std(gyro[:, 1]))
    return {
        "gyro_hf_rms": gyro_hf_rms,
        "non_primary_gyro_std": non_primary_gyro_std,
        "gravity_jitter": gravity_jitter,
        "joint_track_res": track_res,
        "joint_diff_std": joint_diff_std,
        "roll_rate_std": roll_rate_std,
    }


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Exact rank-based ROC-AUC in pure NumPy (returns None if single class)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_true]))
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)
    return float(auc)


def run_single_trial(task_args: dict) -> dict:
    """Run one deterministic closed-loop CPU trial for Walk or Roll."""
    mode = task_args["mode"]
    terrain_type = task_args["terrain_type"]
    level = float(task_args["level"])
    seed = int(task_args["seed"])
    smooth_passes = int(task_args.get("smooth_passes", 1))
    steps = int(task_args.get("steps", EPISODE_STEPS))

    policy = Policy(Path(task_args["policy_path"]))
    xml_path = Path(task_args["xml_path"])
    model = build_terrain_model(
        xml_path,
        terrain_type=terrain_type,
        level=level,
        seed=seed,
        mode=mode,
        smooth_passes=smooth_passes,
    )
    data = mujoco.MjData(model)

    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id
    model.actuator_gainprm[ai, 0] = policy.kps
    model.actuator_biasprm[ai, 1] = -policy.kps
    model.actuator_biasprm[ai, 2] = -policy.kds

    cfg_spawn = RoughTerrainConfig(max_height_m=float(model.hfield_size[0, 2]), seed=seed)
    spawn_h = float(surface_height(np, np.array([0.0, 0.0], dtype=np.float32), model.hfield_data, cfg_spawn))
    if mode == "walk":
        cmd = np.array([0.40, 0.0, 0.0], dtype=np.float32)
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        data.qpos[qi] = policy.center
        data.qvel[:] = 0.0
        data.ctrl[ai] = policy.center
        mujoco.mj_forward(model, data)
        data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
        mujoco.mj_forward(model, data)
        history = cold_history()
        last_action = np.zeros(12, dtype=np.float32)
        active_x_threshold = WALK_TERRAIN_ACTIVE_X_M
        push_on_tick = True
    else:
        cmd = np.array([0.55, 0.0, 0.0], dtype=np.float32)
        with np.load(task_args["handoff_bank"], allow_pickle=False) as bank:
            n_rows = int(bank["qpos"].shape[0])
            row_idx = seed % n_rows
            data.qpos[:] = bank["qpos"][row_idx]
            data.qvel[:] = bank["qvel"][row_idx]
            data.ctrl[:] = bank["ctrl"][row_idx]
            history = np.asarray(bank["history"][row_idx], dtype=np.float32).reshape(20, 36).copy()
            last_action = np.asarray(bank["previous_action"][row_idx], dtype=np.float32).copy()
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        mujoco.mj_forward(model, data)
        low_z = robot_lowest_z(model, data)
        if low_z < spawn_h + 0.0005:
            data.qpos[2] += (spawn_h + 0.0005) - low_z
            mujoco.mj_forward(model, data)
        history[:, 6:9] = cmd
        history[:, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        active_x_threshold = ROLL_TERRAIN_ACTIVE_X_M
        push_on_tick = True

    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    phys_dt = float(model.opt.timestep)

    # Optional: commanded-velocity schedule [(t_start_s, vx, vy, wz), ...] and
    # trajectory recording (every N control ticks) for offline replay/rendering.
    cmd_schedule = [tuple(map(float, row)) for row in task_args.get("cmd_schedule") or []]
    record_every = int(task_args.get("record_every", 0))
    traj: dict[str, list] = {"t": [], "qpos": [], "cmd": [], "vx": [], "heading_deg": []}

    failed = False
    fail_reason = ""
    entered_terrain = False
    entry_x = None
    entry_time = None
    max_abs_y = 0.0
    torque_sq_int = 0.0
    terrain_vx_samples = []
    feature_samples = []

    for tick in range(steps):
        if cmd_schedule:
            t_now = tick * CONTROL_DT_S
            for t_start, vx_c, vy_c, wz_c in cmd_schedule:
                if t_now >= t_start:
                    cmd = np.array([vx_c, vy_c, wz_c], dtype=np.float32)
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = cmd
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - policy.center
        frame[24:36] = last_action

        if push_on_tick:
            history = np.roll(history, 1, axis=0)
            history[0] = frame

        raw = np.clip(policy(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
        target = policy.target(raw)
        data.ctrl[ai] = target
        last_action = raw

        for _ in range(repeat):
            mujoco.mj_step(model, data)
            if data.qpos[0] >= active_x_threshold:
                tau = data.actuator_force[ai]
                torque_sq_int += float(np.sum(tau * tau)) * phys_dt
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                failed = True
                fail_reason = "nonfinite"
                break
        if failed:
            break

        R = data.xmat[torso].reshape(3, 3)
        z = float(data.qpos[2])
        y = float(data.qpos[1])
        x = float(data.qpos[0])
        max_abs_y = max(max_abs_y, abs(y))
        if record_every > 0 and tick % record_every == 0:
            if mode == "walk":
                hdg = math.atan2(float(R[1, 0]), float(R[0, 0]))
                vx_rec = float((R.T @ data.qvel[:3])[0])
            else:
                axis_r = R[:, 1]
                hdg = math.atan2(-float(axis_r[0]), float(axis_r[1]))
                vx_rec = math.cos(hdg) * float(data.qvel[0]) + math.sin(hdg) * float(data.qvel[1])
            traj["t"].append(float(data.time))
            traj["qpos"].append(data.qpos.astype(np.float32).tolist())
            traj["cmd"].append([float(c) for c in cmd])
            traj["vx"].append(vx_rec)
            traj["heading_deg"].append(math.degrees(hdg))

        if x >= active_x_threshold:
            if not entered_terrain:
                entered_terrain = True
                entry_x = x
                entry_time = float(data.time)
            if mode == "walk":
                terrain_vx_samples.append(float((R.T @ data.qvel[:3])[0]))
            else:
                axis = R[:, 1]
                heading = math.atan2(-float(axis[0]), float(axis[1]))
                vx_heading = math.cos(heading) * float(data.qvel[0]) + math.sin(heading) * float(data.qvel[1])
                terrain_vx_samples.append(vx_heading)
            feature_samples.append(extract_proprioceptive_features(history, policy.scale, mode))

        if abs(y) > 1.20:
            failed = True
            fail_reason = "lateral"
            break
        # Height checks above local ground (downhill slopes start on an elevated plateau).
        z = z - float(surface_height(np, np.array([x, y], dtype=np.float32), model.hfield_data, cfg_spawn))
        if mode == "walk":
            tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
            if z < 0.09 or z > 0.55 or tilt > 1.0:
                failed = True
                fail_reason = "tilt_or_height"
                break
        else:
            axis_tilt = math.acos(float(np.clip(abs(R[1, 1]), 0.0, 1.0)))
            if z < 0.06 or z > 0.55 or axis_tilt > 0.85:
                failed = True
                fail_reason = "axis_tilt_or_height"
                break

    final_x = float(data.qpos[0])
    final_time = float(data.time)
    terrain_dist = max(0.0, final_x - entry_x) if entered_terrain and entry_x is not None else 0.0
    terrain_time = max(0.0, final_time - entry_time) if entered_terrain and entry_time is not None else 0.0
    mean_vx = float(np.mean(terrain_vx_samples)) if terrain_vx_samples else 0.0
    vx_mae = float(np.mean(np.abs(np.asarray(terrain_vx_samples) - float(cmd[0])))) if terrain_vx_samples else float(cmd[0])

    agg_features = {}
    if feature_samples:
        for key in feature_samples[0]:
            agg_features[key] = float(np.mean([row[key] for row in feature_samples]))
    else:
        for key in ("gyro_hf_rms", "non_primary_gyro_std", "gravity_jitter",
                    "joint_track_res", "joint_diff_std", "roll_rate_std"):
            agg_features[key] = 0.0

    return {
        "mode": mode,
        "terrain_type": terrain_type,
        "level": level,
        "smooth_passes": smooth_passes,
        "seed": seed,
        "survived": not failed,
        "fail_reason": fail_reason,
        "entered_terrain": entered_terrain,
        "survival_time_on_terrain_s": terrain_time,
        "distance_on_terrain_m": terrain_dist,
        "total_distance_m": final_x,
        "mean_vx_m_s": mean_vx,
        "vx_mae_m_s": vx_mae,
        "max_abs_y_m": max_abs_y,
        "torque_sq_per_m": torque_sq_int / max(terrain_dist, 0.10) if entered_terrain else 0.0,
        **agg_features,
        **({"trajectory": traj, "fail_time_s": final_time} if record_every > 0 else {}),
    }


def _aggregate_group(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "survival_rate": float(np.mean([r["survived"] for r in rows])),
        "entered_rate": float(np.mean([r["entered_terrain"] for r in rows])),
        "mean_terrain_time_s": float(np.mean([r["survival_time_on_terrain_s"] for r in rows])),
        "mean_terrain_dist_m": float(np.mean([r["distance_on_terrain_m"] for r in rows])),
        "mean_vx_m_s": float(np.mean([r["mean_vx_m_s"] for r in rows])),
        "mean_vx_mae_m_s": float(np.mean([r["vx_mae_m_s"] for r in rows])),
        "mean_max_abs_y_m": float(np.mean([r["max_abs_y_m"] for r in rows])),
        "mean_torque_sq_per_m": float(np.mean([r["torque_sq_per_m"] for r in rows])),
        "gyro_hf_rms": float(np.mean([r["gyro_hf_rms"] for r in rows])),
        "non_primary_gyro_std": float(np.mean([r["non_primary_gyro_std"] for r in rows])),
        "gravity_jitter": float(np.mean([r["gravity_jitter"] for r in rows])),
        "joint_track_res": float(np.mean([r["joint_track_res"] for r in rows])),
        "joint_diff_std": float(np.mean([r["joint_diff_std"] for r in rows])),
    }


def compute_separability_report(rows: list[dict], *, mode: str) -> dict:
    """Compute ROC-AUC separating flat (0 mm) from rough (>= threshold mm) on entered episodes."""
    rough_rows = [r for r in rows if r["mode"] == mode and r["terrain_type"] == "rough" and r["entered_terrain"]]
    flat = [r for r in rough_rows if r["level"] <= 1e-6]
    features = ("gyro_hf_rms", "non_primary_gyro_std", "gravity_jitter", "joint_track_res", "joint_diff_std")
    report = {}
    if not flat:
        return report
    flat_stats = {f: (float(np.mean([r[f] for r in flat])), max(float(np.std([r[f] for r in flat])), 1e-6)) for f in features}
    for thr_mm in (10.0, 20.0, 30.0):
        pos = [r for r in rough_rows if r["level"] * 1000.0 >= thr_mm - 1e-6]
        if not pos:
            continue
        subset = flat + pos
        labels = np.array([r["level"] * 1000.0 >= thr_mm - 1e-6 for r in subset], dtype=bool)
        aucs = {}
        for f in features:
            scores = np.array([r[f] for r in subset], dtype=np.float64)
            aucs[f] = roc_auc(labels, scores)
        z_scores = np.array(
            [sum((r[f] - flat_stats[f][0]) / flat_stats[f][1] for f in ("gyro_hf_rms", "non_primary_gyro_std", "gravity_jitter", "joint_diff_std"))
             for r in subset],
            dtype=np.float64,
        )
        aucs["z_sum_score"] = roc_auc(labels, z_scores)
        report[f"flat_vs_ge_{int(thr_mm)}mm"] = {"n_flat": len(flat), "n_rough": len(pos), "auc": aucs}
    return report


def format_markdown_summary(report: dict) -> str:
    lines = [
        "# Stage 1 起伏地形物理边界与本体感知可分性报告",
        "",
        f"- Walk 策略：`{report['walk_policy']}`",
        f"- Roll 策略：`{report['roll_policy']}`",
        f"- 仿真配置：`{report['physics_profile']}`（50 Hz, 8.0 s / 回合）",
        "",
    ]
    for mode in ("walk", "roll"):
        lines.append(f"## {'行走 (Walk)' if mode == 'walk' else '滚动 (Roll)'} 地形扫描结果")
        lines.append("")
        lines.append("| 地形类型 | 参数 | 平滑阶 | 存活率 | 地形里程 (m) | 均速 (m/s) | 力矩²/m | gyro_hf | grav_jitter | joint_diff |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key, agg in report["summary"][mode].items():
            ttype, lvl_str, pass_str = key.split("|")
            lines.append(
                f"| {ttype} | {lvl_str} | {pass_str} | {agg['survival_rate']:.0%} | "
                f"{agg['mean_terrain_dist_m']:.2f} | {agg['mean_vx_m_s']:.3f} | {agg['mean_torque_sq_per_m']:.2f} | "
                f"{agg['gyro_hf_rms']:.3f} | {agg['gravity_jitter']:.4f} | {agg['joint_diff_std']:.4f} |"
            )
        lines.append("")
        lines.append(f"### {'行走' if mode == 'walk' else '滚动'} 纯本体特征 ROC-AUC（区分平地 0 mm vs 起伏）")
        lines.append("")
        sep = report["separability"].get(mode, {})
        if not sep:
            lines.append("- 无足够样本计算 ROC-AUC。")
        else:
            lines.append("| 对比阈值 | gyro_hf_rms | non_primary_gyro | gravity_jitter | joint_track_res | joint_diff_std | z_sum_score |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for thr, entry in sep.items():
                a = entry["auc"]
                fmt = lambda k: "--" if a.get(k) is None else f"{a[k]:.3f}"
                lines.append(
                    f"| {thr} (平地{entry['n_flat']}/起伏{entry['n_rough']}) | "
                    f"{fmt('gyro_hf_rms')} | {fmt('non_primary_gyro_std')} | {fmt('gravity_jitter')} | "
                    f"{fmt('joint_track_res')} | {fmt('joint_diff_std')} | {fmt('z_sum_score')} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-policy", type=Path, required=True)
    parser.add_argument("--roll-policy", type=Path, required=True)
    parser.add_argument("--handoff-bank", type=Path, required=True)
    parser.add_argument("--walk-xml", type=Path, default=DEFAULT_WALK_XML)
    parser.add_argument("--roll-xml", type=Path, default=DEFAULT_ROLL_XML)
    parser.add_argument("--heights-mm", type=float, nargs="+", default=[0.0, 5.0, 10.0, 20.0, 30.0, 40.0])
    parser.add_argument("--rough-passes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--slopes-deg", type=float, nargs="+", default=[0.0, 3.0, 6.0, 10.0])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=EPISODE_STEPS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for p in (args.walk_policy, args.roll_policy, args.handoff_bank, args.walk_xml, args.roll_xml):
        if not p.is_file():
            raise FileNotFoundError(p)

    tasks = []
    for mode, pol, xml_p in (
        ("walk", args.walk_policy, args.walk_xml),
        ("roll", args.roll_policy, args.roll_xml),
    ):
        for h_mm in args.heights_mm:
            passes_list = [1] if h_mm <= 0.0 else args.rough_passes
            for p_count in passes_list:
                for s in range(args.seeds):
                    tasks.append({
                        "mode": mode,
                        "terrain_type": "rough",
                        "level": h_mm / 1000.0,
                        "smooth_passes": p_count,
                        "seed": 100 + s,
                        "steps": args.steps,
                        "policy_path": str(pol.resolve()),
                        "xml_path": str(xml_p.resolve()),
                        "handoff_bank": str(args.handoff_bank.resolve()),
                    })
        for deg in args.slopes_deg:
            if deg == 0.0:
                continue
            for s in range(args.seeds):
                tasks.append({
                    "mode": mode,
                    "terrain_type": "slope",
                    "level": deg,
                    "smooth_passes": 0,
                    "seed": 200 + s,
                    "steps": args.steps,
                    "policy_path": str(pol.resolve()),
                    "xml_path": str(xml_p.resolve()),
                    "handoff_bank": str(args.handoff_bank.resolve()),
                })

    print(f"[Stage 1] Running {len(tasks)} CPU MuJoCo trials across {args.workers} workers...", flush=True)
    if args.workers <= 1:
        rows = [run_single_trial(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_single_trial, tasks))

    summary = {"walk": {}, "roll": {}}
    for mode in ("walk", "roll"):
        grouped: dict[str, list[dict]] = {}
        for r in rows:
            if r["mode"] != mode:
                continue
            if r["terrain_type"] == "rough":
                key = f"rough|{r['level']*1000.0:.0f}mm|k={r['smooth_passes']}"
            else:
                key = f"slope|{r['level']:.0f}deg|--"
            grouped.setdefault(key, []).append(r)
        for key, grp in grouped.items():
            summary[mode][key] = _aggregate_group(grp)

    separability = {
        mode: compute_separability_report(rows, mode=mode)
        for mode in ("walk", "roll")
    }
    report = {
        "walk_policy": str(args.walk_policy),
        "roll_policy": str(args.roll_policy),
        "handoff_bank": str(args.handoff_bank),
        "physics_profile": PHYSICS_PROFILE,
        "summary": summary,
        "separability": separability,
        "trials": rows,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "boundary_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = format_markdown_summary(report)
    (args.out / "boundary_summary.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
