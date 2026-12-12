#!/usr/bin/env python3
"""Quantitative closed-loop MuJoCo evaluation comparing Walk V5 vs Walk V6."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_symmetry import mirror_action, mirror_observation
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.deployment_walking_v2 import homologous_lr_joint_metrics, joint_hf_energy_fraction
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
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


def build_walk_model(xml_path: Path, *, rough_max_m: float = 0.0, slope_deg: float = 0.0, seed: int = 711):
    base_xml = resolve_mesh_paths(xml_path.read_text(encoding="utf-8"), xml_path.parent)
    if xml_path == DEFAULT_WALK_XML:
        base_xml = limit_collision_hulls(base_xml, 256)
    geom_name = "rollingquad_2_abd10_convex" if "abd10" in xml_path.name else "rollingquad_2"

    cfg_base = RoughTerrainConfig(half_size_m=8.0, grid_size=161, max_height_m=0.05, seed=seed)
    axis = np.linspace(-cfg_base.half_size_m, cfg_base.half_size_m, cfg_base.grid_size, dtype=np.float32)
    xx, _ = np.meshgrid(axis, axis, indexing="xy")

    z_m = np.zeros_like(xx, dtype=np.float32)
    if rough_max_m > 0.0:
        rng = np.random.default_rng(seed)
        noise = smooth_2d_binomial(rng.uniform(0.0, 1.0, size=xx.shape).astype(np.float32), passes=1)
        norm = (noise - float(np.min(noise))) / max(float(np.max(noise) - np.min(noise)), 1e-6)
        up = np.clip((xx - 0.35) / 0.25, 0.0, 1.0)
        z_m = z_m + norm * (up * up * (3.0 - 2.0 * up)) * float(rough_max_m)
    if abs(slope_deg) > 1e-6:
        tan_t = math.tan(math.radians(abs(slope_deg)))
        ramp = np.clip(xx - 0.40, 0.0, 6.0)
        if slope_deg > 0:
            z_m = z_m + tan_t * ramp
        else:
            max_drop = float(tan_t * 6.0)
            z_m = z_m + (max_drop - tan_t * ramp)

    max_z = max(float(np.max(z_m)), 0.02)
    samples = np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1)
    cfg = RoughTerrainConfig(half_size_m=8.0, grid_size=161, max_height_m=max_z, seed=seed)
    xml_h = inject_heightfield(base_xml, cfg)
    model = mujoco.MjModel.from_xml_string(xml_h)
    model.hfield_data[:] = samples
    apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry=geom_name)))
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    return model, samples, cfg


def half_period_lr_correlation(q_traj: np.ndarray, dt: float) -> dict[str, float]:
    """Compute max phase-shifted cross-correlation between homologous L/R joints."""
    q = np.asarray(q_traj, dtype=np.float64)
    if q.shape[0] < 60:
        return {"hip_corr": 0.0, "knee_corr": 0.0, "half_period_lag_s": 0.0}
    # Estimate dominant stride period from FL hip FFT
    sig = q[:, 1] - np.mean(q[:, 1])
    freqs = np.fft.rfftfreq(sig.shape[0], d=dt)
    spec = np.abs(np.fft.rfft(sig))
    band = (freqs >= 0.7) & (freqs <= 4.0)
    f0 = float(freqs[band][int(np.argmax(spec[band]))]) if np.any(band) else 1.6
    period_steps = max(6, int(round((1.0 / max(f0, 0.5)) / dt)))
    half_min = max(2, int(round(0.32 * period_steps)))
    half_max = max(half_min + 1, int(round(0.68 * period_steps)))

    def best_lag_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
        a0 = a - np.mean(a)
        b0 = b - np.mean(b)
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        if denom < 1e-8:
            return 0.0, half_min
        best_c = -1.0
        best_k = half_min
        for k in range(half_min, min(half_max + 1, a0.shape[0] // 2)):
            u = a0[:-k]
            v = b0[k:]
            c = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))
            if c > best_c:
                best_c = c
                best_k = k
        return best_c, best_k

    c_f_hip, k_fh = best_lag_corr(q[:, 1], q[:, 4])
    c_r_hip, _ = best_lag_corr(q[:, 7], q[:, 10])
    c_f_knee, _ = best_lag_corr(q[:, 2], q[:, 5])
    c_r_knee, _ = best_lag_corr(q[:, 8], q[:, 11])
    return {
        "stride_freq_hz": round(f0, 3),
        "half_period_lag_s": round(k_fh * dt, 3),
        "hip_lr_half_period_corr": round(0.5 * (c_f_hip + c_r_hip), 4),
        "knee_lr_half_period_corr": round(0.5 * (c_f_knee + c_r_knee), 4),
    }


def evaluate_policy_rollout(
    pol: Policy,
    *,
    cmd: tuple[float, float, float],
    duration_s: float = 10.0,
    warmup_s: float = 2.0,
    xml_path: Path = DEFAULT_WALK_XML,
    rough_max_m: float = 0.0,
    slope_deg: float = 0.0,
    record_25hz_s: float = 0.0,
) -> dict:
    model, samples, cfg = build_walk_model(xml_path, rough_max_m=rough_max_m, slope_deg=slope_deg)
    data = mujoco.MjData(model)
    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id
    model.actuator_gainprm[ai, 0] = pol.kps
    model.actuator_biasprm[ai, 1] = -pol.kps
    model.actuator_biasprm[ai, 2] = -pol.kds

    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    data.qpos[qi] = pol.center
    data.qvel[:] = 0.0
    data.ctrl[ai] = pol.center
    mujoco.mj_forward(model, data)
    spawn_h = float(surface_height(np, np.array([0.0, 0.0], dtype=np.float32), samples, cfg))
    data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    history = cold_history()
    last_action = np.zeros(12, dtype=np.float32)
    cmd_arr = np.array(cmd, dtype=np.float32)
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    total_ticks = int(round(duration_s / CONTROL_DT_S))
    warmup_ticks = int(round(warmup_s / CONTROL_DT_S))

    t0_mirror_err = None
    q_steady = []
    act_steady = []
    vx_steady = []
    vy_steady = []
    wz_steady = []
    survived = True
    hdg_8s_deg = None
    y_8s_m = None

    rec_t, rec_q, rec_xy, rec_hdg = [], [], [], []

    for tick in range(total_ticks):
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = cmd_arr
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - pol.center
        frame[24:36] = last_action
        history = np.roll(history, 1, axis=0)
        history[0] = frame
        flat_obs = history.reshape(-1)
        raw = np.clip(pol(flat_obs), -1.0, 1.0).astype(np.float32)
        if t0_mirror_err is None:
            mir_obs = mirror_observation(np, flat_obs[None, :], reflection="left_right")[0]
            mir_act = mirror_action(np, np.clip(pol(mir_obs), -1.0, 1.0).astype(np.float32)[None, :], reflection="left_right")[0]
            t0_mirror_err = float(np.linalg.norm(raw - mir_act))

        data.ctrl[ai] = pol.target(raw)
        last_action = raw
        for _ in range(repeat):
            mujoco.mj_step(model, data)

        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        v_b = R.T @ data.qvel[:3]
        w_w = R @ gyro
        hdg_deg = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
        z_g = float(surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg))

        if record_25hz_s > 0.0 and float(data.time) <= record_25hz_s + 1e-6 and (tick % 2 == 0):
            rec_t.append(round(float(data.time), 2))
            rec_q.append([round(float(v), 3) for v in data.qpos[qi]])
            rec_xy.append([round(float(data.qpos[0]), 3), round(float(data.qpos[1]), 3)])
            rec_hdg.append(round(hdg_deg, 2))

        if hdg_8s_deg is None and float(data.time) >= 8.0 - 1e-6:
            hdg_8s_deg = round(hdg_deg, 2)
            y_8s_m = round(float(data.qpos[1]), 3)

        if float(data.qpos[2]) - z_g < 0.08 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.05:
            survived = False
            break

        if tick >= warmup_ticks:
            q_steady.append(data.qpos[qi].copy())
            act_steady.append(pol.target(raw).copy())
            vx_steady.append(float(v_b[0]))
            vy_steady.append(float(v_b[1]))
            wz_steady.append(float(w_w[2]))

    R_end = data.xmat[torso].reshape(3, 3)
    hdg_end_deg = round(math.degrees(math.atan2(float(R_end[1, 0]), float(R_end[0, 0]))), 2)
    q_arr = np.asarray(q_steady, dtype=np.float64) if q_steady else np.zeros((0, 12))
    act_arr = np.asarray(act_steady, dtype=np.float64) if act_steady else np.zeros((0, 12))
    lr_mean_rms, lr_amp_rms = homologous_lr_joint_metrics(q_arr)
    hf_frac = joint_hf_energy_fraction(q_arr, CONTROL_DT_S)
    corr_info = half_period_lr_correlation(q_arr, CONTROL_DT_S)

    leg_stats = {}
    if q_arr.shape[0] > 0:
        for leg_idx, leg_name in enumerate(("FL", "FR", "RL", "RR")):
            sub = q_arr[:, leg_idx * 3 : (leg_idx + 1) * 3]
            amp = np.percentile(sub, 95, axis=0) - np.percentile(sub, 5, axis=0)
            leg_stats[leg_name] = {
                "mean_rad": [round(float(v), 3) for v in np.mean(sub, axis=0)],
                "amp_rad": [round(float(v), 3) for v in amp],
            }

    out = {
        "survived": survived,
        "t0_mirror_err_l2": round(float(t0_mirror_err or 0.0), 4),
        "vx_mean_m_s": round(float(np.mean(vx_steady)), 3) if vx_steady else 0.0,
        "vy_mean_m_s": round(float(np.mean(vy_steady)), 3) if vy_steady else 0.0,
        "wz_mean_rad_s": round(float(np.mean(wz_steady)), 4) if wz_steady else 0.0,
        "hdg_8s_deg": hdg_8s_deg if hdg_8s_deg is not None else hdg_end_deg,
        "y_8s_m": y_8s_m if y_8s_m is not None else round(float(data.qpos[1]), 3),
        "hdg_10s_deg": hdg_end_deg,
        "x_10s_m": round(float(data.qpos[0]), 3),
        "y_10s_m": round(float(data.qpos[1]), 3),
        "lr_joint_mean_rms_rad": round(float(lr_mean_rms), 4),
        "lr_joint_amp_rms_rad": round(float(lr_amp_rms), 4),
        "hf_energy_ge_4p5hz": round(float(hf_frac), 4),
        **corr_info,
        "legs": leg_stats,
    }
    if record_25hz_s > 0.0:
        out["trace_25hz"] = {"t": rec_t, "q": rec_q, "xy": rec_xy, "hdg": rec_hdg}
    return out


def evaluate_suite(policy_path: Path) -> dict:
    pol = Policy(policy_path)
    return {
        "policy": str(policy_path),
        "flat_0p15_cad": evaluate_policy_rollout(pol, cmd=(0.15, 0.0, 0.0)),
        "flat_0p35_cad": evaluate_policy_rollout(pol, cmd=(0.35, 0.0, 0.0)),
        "flat_0p40_cad": evaluate_policy_rollout(pol, cmd=(0.40, 0.0, 0.0), record_25hz_s=8.0),
        "flat_0p55_cad": evaluate_policy_rollout(pol, cmd=(0.55, 0.0, 0.0)),
        "flat_0p40_abd10": evaluate_policy_rollout(pol, cmd=(0.40, 0.0, 0.0), xml_path=DEFAULT_ROLL_XML),
        "turn_left_0p60": evaluate_policy_rollout(pol, cmd=(0.35, 0.0, 0.60), duration_s=6.0, warmup_s=1.0),
        "turn_right_0p60": evaluate_policy_rollout(pol, cmd=(0.35, 0.0, -0.60), duration_s=6.0, warmup_s=1.0),
        "rough_35mm": evaluate_policy_rollout(pol, cmd=(0.45, 0.0, 0.0), rough_max_m=0.035),
        "uphill_8deg": evaluate_policy_rollout(pol, cmd=(0.45, 0.0, 0.0), slope_deg=8.0),
        "stand_zero": evaluate_policy_rollout(pol, cmd=(0.0, 0.0, 0.0), duration_s=6.0, warmup_s=1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v5",
        type=Path,
        default=REPO_ROOT / "results" / "deploy_policies_v5_v7" / "walk_v5_rtneural.json",
    )
    parser.add_argument(
        "--v6",
        type=Path,
        default=REPO_ROOT / "results" / "deploy_policies_v5_v7" / "walk_v6_rtneural.json",
    )
    parser.add_argument(
        "--v7",
        type=Path,
        default=REPO_ROOT / "results" / "deploy_policies_v5_v7" / "walk_v7_rtneural.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "walk_v6_vs_v5_diag.json",
    )
    args = parser.parse_args()

    result = {}
    if args.v5.is_file():
        print(f"Evaluating V5: {args.v5}")
        result["v5"] = evaluate_suite(args.v5)
    if args.v6.is_file():
        print(f"Evaluating V6: {args.v6}")
        result["v6"] = evaluate_suite(args.v6)
    if args.v7.is_file():
        print(f"Evaluating V7: {args.v7}")
        result["v7"] = evaluate_suite(args.v7)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for tag, suite in result.items():
        print(f"\n=== {tag.upper()} SUMMARY ===")
        for case_name, rep in suite.items():
            if not isinstance(rep, dict):
                continue
            print(
                f"  {case_name:18s}: surv={rep['survived']} vx={rep['vx_mean_m_s']:+.3f} "
                f"wz={rep['wz_mean_rad_s']:+.4f} hdg8={rep['hdg_8s_deg']:+6.2f}deg "
                f"hdg10={rep['hdg_10s_deg']:+6.2f}deg y10={rep['y_10s_m']:+.3f}m "
                f"lr_mean={rep['lr_joint_mean_rms_rad']:.3f} lr_amp={rep['lr_joint_amp_rms_rad']:.3f} "
                f"hip_corr={rep['hip_lr_half_period_corr']:+.3f} knee_corr={rep['knee_lr_half_period_corr']:+.3f} "
                f"hf={rep['hf_energy_ge_4p5hz']:.1%} mir0={rep['t0_mirror_err_l2']:.4f}"
            )


if __name__ == "__main__":
    main()
