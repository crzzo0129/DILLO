#!/usr/bin/env python3
"""500 Hz physics-rate 6-DOF torso & true whole-body CoM (subtree_com) vibration benchmark.

Evaluates deploy RTNeural policies (720->12) in real CPU MuJoCo mj_step physics
(500 Hz physics, 50 Hz control, exact C++ neural_controller PD kp=5.0, kd=0.1)
across:
  - flat_cruise_038: cmd = [0.38, 0.0, 0.0] (10 s, 2 s warmup)
  - flat_fast_052:   cmd = [0.52, 0.0, 0.0] (10 s, 2 s warmup)
  - turn_left_060:   cmd = [0.28, 0.0, +0.60] (8 s, 1.5 s warmup)
  - turn_right_060:  cmd = [0.28, 0.0, -0.60] (8 s, 1.5 s warmup)
  - quiet_stand:     cmd = [0.00, 0.0, 0.0] (6 s, 1.0 s warmup)
"""

from __future__ import annotations

import argparse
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
from dillo_mjx.deploy_terrain import limit_collision_hulls
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import (
    apply_physics_options_3d,
    disable_rollingquad_self_collision_3d,
)
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_WALK_XML,
    PHYSICS_PROFILE,
    resolve_mesh_paths,
    robot_lowest_z,
)
from scripts.simulate_rolling_policy_sequence import (
    Policy,
    cold_history,
    torso_gyro,
    wrap,
)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def dominant_freq_hz(sig: np.ndarray, dt: float, f_min: float = 0.6, f_max: float = 15.0) -> float:
    centered = np.asarray(sig, dtype=np.float64) - float(np.mean(sig))
    if len(centered) < 32 or float(np.std(centered)) < 1.0e-9:
        return 0.0
    win = np.hanning(len(centered))
    spec = np.abs(np.fft.rfft(centered * win)) ** 2
    freqs = np.fft.rfftfreq(len(centered), d=dt)
    mask = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(mask):
        return 0.0
    sub_f = freqs[mask]
    sub_s = spec[mask]
    return float(sub_f[int(np.argmax(sub_s))])


def run_scenario(pol: Policy, cmd_vec: tuple[float, float, float], duration_s: float = 10.0, warmup_s: float = 2.0) -> dict:
    base_xml = resolve_mesh_paths(
        DEFAULT_WALK_XML.read_text(encoding="utf-8"), DEFAULT_WALK_XML.parent
    )
    base_xml = limit_collision_hulls(base_xml, 256)
    m = mujoco.MjModel.from_xml_string(base_xml)
    apply_physics_options_3d(
        m,
        physics_profile_3d(
            PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2")
        ),
    )
    m.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(m)
    d = mujoco.MjData(m)

    jnts = np.array([m.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = m.jnt_qposadr[jnts]
    di = m.jnt_dofadr[jnts]
    ai = np.array([m.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    tid = m.body("torso").id
    foot_sids = np.array(
        [
            m.site(f"{leg}_foot_site").id
            for leg in ("front_left", "front_right", "rear_left", "rear_right")
        ]
    )

    m.actuator_gainprm[ai, 0] = pol.kps
    m.actuator_biasprm[ai, 1] = -pol.kps
    m.actuator_biasprm[ai, 2] = -pol.kds
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    d.qpos[qi] = pol.center
    d.ctrl[ai] = pol.center
    mujoco.mj_forward(m, d)
    d.qpos[2] += 0.0005 - robot_lowest_z(m, d)
    mujoco.mj_forward(m, d)

    sim_dt = float(m.opt.timestep)
    substeps = max(1, int(round(CONTROL_DT_S / sim_dt)))
    total_ctrl_steps = int(round(duration_s / CONTROL_DT_S))
    warmup_ctrl_steps = int(round(warmup_s / CONTROL_DT_S))

    hist = cold_history()
    last_act = np.zeros(12, dtype=np.float32)
    cmd = np.asarray(cmd_vec, dtype=np.float32)

    com_pos_500 = []
    torso_pos_500 = []
    rpy_500 = []
    gyro_b_500 = []
    lin_b_500 = []
    grf_fz_500 = []
    hip_fl_50 = []
    act_50 = []
    survived = True
    init_yaw_post_warm = None
    init_xy_post_warm = None

    for c_step in range(total_ctrl_steps):
        R_torso = d.xmat[tid].reshape(3, 3)
        gyro = torso_gyro(m, d, tid)
        proj_g = R_torso.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame = np.concatenate(
            [
                gyro,
                proj_g,
                cmd,
                np.array([0.0, 0.0, 1.0], dtype=np.float32),
                (d.qpos[qi] - pol.center).astype(np.float32),
                last_act,
            ]
        )
        hist[:] = np.roll(hist, 1, axis=0)
        hist[0] = frame
        act = np.clip(pol(hist.reshape(-1)), -1.0, 1.0).astype(np.float32)
        last_act = act
        d.ctrl[ai] = np.clip(
            pol.target(act),
            m.actuator_ctrlrange[ai, 0],
            m.actuator_ctrlrange[ai, 1],
        )

        if c_step == warmup_ctrl_steps:
            _, _, init_yaw_post_warm = quat_to_rpy(d.qpos[3:7])
            init_xy_post_warm = d.qpos[:2].copy()

        if c_step >= warmup_ctrl_steps:
            hip_fl_50.append(float(d.qpos[qi[1]]))
            act_50.append(act.copy())

        for _ in range(substeps):
            mujoco.mj_step(m, d)
            R_t = d.xmat[tid].reshape(3, 3)
            up_z = float(R_t[2, 2])
            if float(d.qpos[2]) < 0.095 or up_z < 0.45 or not np.all(np.isfinite(d.qpos)):
                survived = False
                break
            if c_step >= warmup_ctrl_steps:
                com_pos_500.append(d.subtree_com[tid].copy())
                torso_pos_500.append(d.xpos[tid].copy())
                rpy_500.append(quat_to_rpy(d.qpos[3:7]))
                gyro_b_500.append(torso_gyro(m, d, tid).copy())
                lin_b_500.append((R_t.T @ d.qvel[:3]).copy())

                total_fz = 0.0
                c_force = np.zeros(6, dtype=np.float64)
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    mujoco.mj_contactForce(m, d, ci, c_force)
                    # contact frame axis 0 is normal pointing from geom1 -> geom2
                    normal_world = np.asarray(con.frame[:3], dtype=np.float64)
                    f_world = c_force[0] * normal_world
                    total_fz += abs(float(f_world[2]))
                grf_fz_500.append(total_fz)
        if not survived:
            break

    com_arr = np.asarray(com_pos_500, dtype=np.float64)
    torso_arr = np.asarray(torso_pos_500, dtype=np.float64)
    rpy_arr = np.asarray(rpy_500, dtype=np.float64)
    gyro_arr = np.asarray(gyro_b_500, dtype=np.float64)
    lin_arr = np.asarray(lin_b_500, dtype=np.float64)
    grf_arr = np.asarray(grf_fz_500, dtype=np.float64)
    act_arr = np.asarray(act_50, dtype=np.float64)

    com_vel = np.gradient(com_arr, sim_dt, axis=0)
    com_acc = np.gradient(com_vel, sim_dt, axis=0)
    # Trim 5 substeps on edges of numerical gradient
    com_vel_c = com_vel[5:-5]
    com_acc_c = com_acc[5:-5]
    gyro_acc_c = np.gradient(gyro_arr, sim_dt, axis=0)[5:-5]

    _, _, end_yaw = quat_to_rpy(d.qpos[3:7])
    dyaw = wrap(end_yaw - (init_yaw_post_warm or 0.0))
    total_mass = float(np.sum(m.body_mass))
    bw_n = total_mass * 9.81

    return {
        "survived": survived,
        "forward_vx_mean_m_s": float(np.mean(lin_arr[:, 0])),
        "lateral_vy_mean_m_s": float(np.mean(lin_arr[:, 1])),
        "yaw_wz_mean_rad_s": float(np.mean(gyro_arr[:, 2])),
        "heading_drift_deg": math.degrees(dyaw),
        "gait_cadence_hz": dominant_freq_hz(np.asarray(hip_fl_50), CONTROL_DT_S, 0.7, 6.0),
        "com_bounce_freq_hz": dominant_freq_hz(com_arr[:, 2], sim_dt, 1.0, 14.0),
        "com_z_p2p_mm": float(
            (np.percentile(com_arr[:, 2], 97.5) - np.percentile(com_arr[:, 2], 2.5)) * 1000.0
        ),
        "torso_z_p2p_mm": float(
            (np.percentile(torso_arr[:, 2], 97.5) - np.percentile(torso_arr[:, 2], 2.5)) * 1000.0
        ),
        "torso_vz_rms_m_s": float(np.sqrt(np.mean(lin_arr[:, 2] ** 2))),
        "com_vz_rms_m_s": float(np.sqrt(np.mean(com_vel_c[:, 2] ** 2))),
        "roll_p2p_deg": math.degrees(
            float(np.percentile(rpy_arr[:, 0], 97.5) - np.percentile(rpy_arr[:, 0], 2.5))
        ),
        "pitch_p2p_deg": math.degrees(
            float(np.percentile(rpy_arr[:, 1], 97.5) - np.percentile(rpy_arr[:, 1], 2.5))
        ),
        "wx_roll_rms_rad_s": float(np.sqrt(np.mean(gyro_arr[:, 0] ** 2))),
        "wy_pitch_rms_rad_s": float(np.sqrt(np.mean(gyro_arr[:, 1] ** 2))),
        "wxy_rms_rad_s": float(np.sqrt(np.mean(gyro_arr[:, 0] ** 2 + gyro_arr[:, 1] ** 2))),
        "com_ax_rms_m_s2": float(np.sqrt(np.mean(com_acc_c[:, 0] ** 2))),
        "com_ay_rms_m_s2": float(np.sqrt(np.mean(com_acc_c[:, 1] ** 2))),
        "com_az_rms_m_s2": float(np.sqrt(np.mean(com_acc_c[:, 2] ** 2))),
        "com_a3d_rms_m_s2": float(np.sqrt(np.mean(com_acc_c ** 2))),
        "torso_ang_acc_xy_rms_rad_s2": float(
            np.sqrt(np.mean(gyro_acc_c[:, :2] ** 2))
        ),
        "grf_fz_p98_N": float(np.percentile(grf_arr, 98)),
        "grf_fz_p98_bw_ratio": float(np.percentile(grf_arr, 98) / bw_n),
        "action_delta_rms": float(np.sqrt(np.mean(np.diff(act_arr, axis=0) ** 2))),
    }


def evaluate_policy(policy_path: Path) -> dict:
    pol = Policy(policy_path)
    scenarios = {
        "flat_cruise_038": (0.38, 0.0, 0.0, 10.0, 2.0),
        "flat_fast_052": (0.52, 0.0, 0.0, 10.0, 2.0),
        "turn_left_060": (0.28, 0.0, 0.60, 8.0, 1.5),
        "turn_right_060": (0.28, 0.0, -0.60, 8.0, 1.5),
        "quiet_stand": (0.0, 0.0, 0.0, 6.0, 1.0),
    }
    out = {"policy": str(policy_path), "scenarios": {}}
    for name, (vx, vy, wz, dur, warm) in scenarios.items():
        res = run_scenario(pol, (vx, vy, wz), duration_s=dur, warmup_s=warm)
        out["scenarios"][name] = res
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    results = {}
    for p in args.policies:
        path = Path(p)
        results[path.stem] = evaluate_policy(path)
        c = results[path.stem]["scenarios"]["flat_cruise_038"]
        print(
            f"[{path.stem}] vx={c['forward_vx_mean_m_s']:.3f} "
            f"f_gait={c['gait_cadence_hz']:.2f}Hz "
            f"CoM_z_p2p={c['com_z_p2p_mm']:.2f}mm "
            f"Torso_vz={c['torso_vz_rms_m_s']:.3f}m/s "
            f"Roll_p2p={c['roll_p2p_deg']:.2f}deg "
            f"Pitch_p2p={c['pitch_p2p_deg']:.2f}deg "
            f"wxy_rms={c['wxy_rms_rad_s']:.3f}rad/s "
            f"a3d_com={c['com_a3d_rms_m_s2']:.2f}m/s2 "
            f"Fz_p98={c['grf_fz_p98_N']:.1f}N ({c['grf_fz_p98_bw_ratio']:.2f}xBW)"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
