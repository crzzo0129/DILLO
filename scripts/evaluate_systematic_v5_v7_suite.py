#!/usr/bin/env python3
"""Comprehensive CPU MuJoCo quantitative evaluation for Walk V5, Roll V7, and Stand->Roll V6."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import numpy as np

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.deployment_walking_v2 import joint_hf_energy_fraction
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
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
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, remap, torso_gyro, wrap


def _dominant_freq_hz(joint_positions: np.ndarray, dt_s: float) -> float:
    arr = np.asarray(joint_positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 32:
        return 0.0
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(arr.shape[0], d=float(dt_s))
    power = np.sum(np.abs(np.fft.rfft(centered, axis=0)) ** 2, axis=1)
    mask = freqs >= 0.6
    if not np.any(mask):
        return 0.0
    idx = int(np.argmax(power[mask]))
    return float(freqs[mask][idx])


def eval_walk_suite(walk_policy_path: Path, walk_xml: Path) -> dict:
    pol = Policy(walk_policy_path)
    base_xml = resolve_mesh_paths(walk_xml.read_text(encoding="utf-8"), walk_xml.parent)
    base_xml = limit_collision_hulls(base_xml, 256)

    cases = [
        ("flat_stand_0.00", "rough", 0.0, [0.0, 0.0, 0.0], 8.0),
        ("flat_0.15", "rough", 0.0, [0.15, 0.0, 0.0], 10.0),
        ("flat_0.35", "rough", 0.0, [0.35, 0.0, 0.0], 10.0),
        ("flat_0.60", "rough", 0.0, [0.60, 0.0, 0.0], 10.0),
        ("flat_turn_+0.60", "rough", 0.0, [0.30, 0.0, 0.60], 8.0),
        ("flat_turn_-0.60", "rough", 0.0, [0.30, 0.0, -0.60], 8.0),
        ("flat_inplace_+0.75", "rough", 0.0, [0.0, 0.0, 0.75], 8.0),
        ("rough_35mm_0.40", "rough", 0.035, [0.40, 0.0, 0.0], 10.0),
        ("uphill_+8deg_0.38", "slope", 8.0, [0.38, 0.0, 0.0], 10.0),
        ("downhill_-8deg_0.38", "slope", -8.0, [0.38, 0.0, 0.0], 10.0),
    ]
    results = {}
    for idx, (name, kind, level, cmd_vec, dur_s) in enumerate(cases):
        cmd = np.asarray(cmd_vec, dtype=np.float32)
        cfg = RoughTerrainConfig(max_height_m=0.05, seed=700 + idx)
        samples, max_z = build_heightfield_samples(
            terrain_type=kind, level=level, seed=700 + idx, mode="walk", config=cfg, smooth_passes=1 if kind == "rough" else 0
        )
        cfg_xml = RoughTerrainConfig(max_height_m=max(float(max_z), 0.015), seed=700 + idx)
        model = mujoco.MjModel.from_xml_string(inject_heightfield(base_xml, cfg_xml))
        model.hfield_data[:] = samples
        apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2")))
        model.dof_damping[:6] = 0.0
        disable_rollingquad_self_collision_3d(model)
        data = mujoco.MjData(model)
        joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
        qi = model.jnt_qposadr[joints]
        ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
        torso = model.body("torso").id
        model.actuator_gainprm[ai, 0] = pol.kps
        model.actuator_biasprm[ai, 1] = -pol.kps
        model.actuator_biasprm[ai, 2] = -pol.kds

        spawn_h = float(surface_height(np, np.array([0.0, 0.0], dtype=np.float32), samples, cfg_xml))
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        data.qpos[qi] = pol.center
        data.qvel[:] = 0.0
        data.ctrl[ai] = pol.center
        mujoco.mj_forward(model, data)
        data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
        mujoco.mj_forward(model, data)

        history = cold_history()
        last_action = np.zeros(12, dtype=np.float32)
        repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
        steps = int(round(dur_s / CONTROL_DT_S))
        warmup = int(round(2.0 / CONTROL_DT_S))

        vx_list, wz_list, q_list = [], [], []
        survived = True
        R0 = data.xmat[torso].reshape(3, 3)
        hdg0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
        for tick in range(steps):
            R = data.xmat[torso].reshape(3, 3)
            gyro = torso_gyro(model, data, torso)
            frame = np.zeros(36, dtype=np.float32)
            frame[0:3] = gyro
            frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            frame[6:9] = cmd
            frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            frame[12:24] = data.qpos[qi] - pol.center
            frame[24:36] = last_action
            history = np.roll(history, 1, axis=0)
            history[0] = frame
            raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
            data.ctrl[ai] = pol.target(raw)
            last_action = raw
            for _ in range(repeat):
                mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all():
                    survived = False
                    break
            if not survived:
                break
            R = data.xmat[torso].reshape(3, 3)
            z_agl = float(data.qpos[2]) - float(
                surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg_xml)
            )
            if z_agl < 0.08 or z_agl > 0.55 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.05:
                survived = False
                break
            if tick >= warmup:
                v_body = R.T @ data.qvel[:3]
                w_world = R @ gyro
                vx_list.append(float(v_body[0]))
                wz_list.append(float(w_world[2]))
                q_list.append(np.asarray(data.qpos[qi], dtype=np.float64).copy())

        R_end = data.xmat[torso].reshape(3, 3)
        hdg_end = math.atan2(float(R_end[1, 0]), float(R_end[0, 0]))
        q_arr = np.asarray(q_list, dtype=np.float64)
        hf_frac = joint_hf_energy_fraction(q_arr, CONTROL_DT_S) if len(q_arr) >= 16 else float("nan")
        dom_hz = _dominant_freq_hz(q_arr, CONTROL_DT_S) if len(q_arr) >= 32 else float("nan")
        ddq_rms = float(np.sqrt(np.mean(np.diff(q_arr, n=2, axis=0) ** 2))) if len(q_arr) >= 4 else float("nan")
        results[name] = {
            "survived": survived,
            "cmd": cmd_vec,
            "mean_vx_m_s": float(np.mean(vx_list)) if vx_list else float("nan"),
            "mean_wz_rad_s": float(np.mean(wz_list)) if wz_list else float("nan"),
            "heading_change_deg": float(math.degrees(wrap(hdg_end - hdg0))),
            "hf_energy_ge_4p5hz": hf_frac,
            "dominant_gait_hz": dom_hz,
            "ddjoint_rms_rad": ddq_rms,
        }
    return results


def eval_roll_suite(roll_policy_path: Path, roll_xml: Path, handoff_bank: Path) -> dict:
    pol = Policy(roll_policy_path)
    base_xml = resolve_mesh_paths(roll_xml.read_text(encoding="utf-8"), roll_xml.parent)
    cases = [
        ("flat_0.38", "rough", 0.0, [0.38, 0.0, 0.0], 8.0, 4),
        ("flat_0.60", "rough", 0.0, [0.60, 0.0, 0.0], 8.0, 4),
        ("flat_0.90", "rough", 0.0, [0.90, 0.0, 0.0], 8.0, 4),
        ("flat_1.20", "rough", 0.0, [1.20, 0.0, 0.0], 8.0, 4),
        ("turn_left_+0.35", "rough", 0.0, [0.65, 0.0, 0.35], 7.0, 4),
        ("turn_right_-0.35", "rough", 0.0, [0.65, 0.0, -0.35], 7.0, 4),
        ("downhill_-6deg_brake_0.45", "slope", -6.0, [0.45, 0.0, 0.0], 8.0, 4),
    ]
    results = {}
    with np.load(handoff_bank, allow_pickle=False) as bank_data:
        bank = {k: np.asarray(bank_data[k]) for k in ("qpos", "qvel", "ctrl", "history", "previous_action")}

    for idx, (name, kind, level, cmd_vec, dur_s, n_seeds) in enumerate(cases):
        cmd = np.asarray(cmd_vec, dtype=np.float32)
        cfg = RoughTerrainConfig(half_size_m=12.0, grid_size=241, max_height_m=0.05, seed=800 + idx)
        samples, max_z = build_heightfield_samples(
            terrain_type=kind, level=level, seed=800 + idx, mode="roll", config=cfg, smooth_passes=0
        )
        cfg_xml = RoughTerrainConfig(half_size_m=12.0, grid_size=241, max_height_m=max(float(max_z), 0.015), seed=800 + idx)
        model = mujoco.MjModel.from_xml_string(inject_heightfield(base_xml, cfg_xml))
        model.hfield_data[:] = samples
        apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex")))
        model.dof_damping[:6] = 0.0
        disable_rollingquad_self_collision_3d(model)
        joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
        qi = model.jnt_qposadr[joints]
        ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
        torso = model.body("torso").id
        model.actuator_gainprm[ai, 0] = pol.kps
        model.actuator_biasprm[ai, 1] = -pol.kps
        model.actuator_biasprm[ai, 2] = -pol.kds
        repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
        steps = int(round(dur_s / CONTROL_DT_S))
        warmup = int(round(1.5 / CONTROL_DT_S))

        surv_list, vx_means, yaw_rates, hdg_deltas = [], [], [], []
        for s in range(n_seeds):
            data = mujoco.MjData(model)
            row = (s * 13 + idx * 7) % int(bank["qpos"].shape[0])
            data.qpos[:] = bank["qpos"][row]
            data.qvel[:] = bank["qvel"][row]
            data.ctrl[:] = bank["ctrl"][row]
            history = bank["history"][row].astype(np.float32).reshape(20, 36).copy()
            prev_act = bank["previous_action"][row].astype(np.float32).copy()
            # Map 12-action history properly even when abduction scale changed
            old_scale = np.array([0.0, 0.8, 1.2] * 4, dtype=np.float32)
            last_target = pol.center + old_scale * prev_act
            data.qpos[0] = 0.0
            data.qpos[1] = 0.0
            spawn_h = float(surface_height(np, np.array([0.0, 0.0], dtype=np.float32), samples, cfg_xml))
            mujoco.mj_forward(model, data)
            low_z = robot_lowest_z(model, data)
            if low_z < spawn_h + 0.0005:
                data.qpos[2] += (spawn_h + 0.0005) - low_z
                mujoco.mj_forward(model, data)
            history[:, 6:9] = cmd
            history[:, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            R0 = data.xmat[torso].reshape(3, 3)
            psi_prev = math.atan2(-float(R0[0, 1]), float(R0[1, 1]))
            psi_init = psi_prev
            psi_accum = 0.0
            prev_xy = np.array([float(data.qpos[0]), float(data.qpos[1])], dtype=np.float64)
            v_steps, w_steps = [], []
            survived = True
            for tick in range(steps):
                R = data.xmat[torso].reshape(3, 3)
                gyro = torso_gyro(model, data, torso)
                history = np.roll(history, 1, axis=0)
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = cmd
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - pol.center
                history[0, 24:36] = effective_action(pol, last_target)
                raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
                target = pol.target(raw)
                if "target_rate_limits_rad_s" in pol.doc:
                    cap = np.asarray(pol.doc["target_rate_limits_rad_s"], dtype=np.float32) * float(pol.doc["target_rate_limit_timestep_s"])
                    target = np.clip(target, last_target - cap, last_target + cap)
                history[0, 24:36] = effective_action(pol, target)
                last_target = target
                data.ctrl[ai] = target
                for _ in range(repeat):
                    mujoco.mj_step(model, data)
                    if not np.isfinite(data.qpos).all():
                        survived = False
                        break
                if not survived:
                    break
                R = data.xmat[torso].reshape(3, 3)
                psi = math.atan2(-float(R[0, 1]), float(R[1, 1]))
                dpsi = wrap(psi - psi_prev)
                psi_accum += dpsi
                xy = np.array([float(data.qpos[0]), float(data.qpos[1])], dtype=np.float64)
                dxy = xy - prev_xy
                psi_mid = psi_prev + 0.5 * dpsi
                v_hdg = float(dxy[0] * math.cos(psi_mid) + dxy[1] * math.sin(psi_mid)) / CONTROL_DT_S
                psi_prev = psi
                prev_xy = xy
                elev = math.asin(float(np.clip(abs(R[2, 1]), 0.0, 1.0)))
                z_agl = float(data.qpos[2]) - float(
                    surface_height(np, np.array([xy[0], xy[1]], dtype=np.float32), samples, cfg_xml)
                )
                if z_agl < 0.04 or z_agl > 0.55 or elev > 0.65:
                    survived = False
                    break
                if tick >= warmup:
                    v_steps.append(v_hdg)
                    w_steps.append(dpsi / CONTROL_DT_S)
            surv_list.append(float(survived))
            if v_steps:
                vx_means.append(float(np.mean(v_steps)))
                yaw_rates.append(float(np.mean(w_steps)))
                hdg_deltas.append(float(math.degrees(psi_accum)))
        results[name] = {
            "survival_rate": float(np.mean(surv_list)),
            "cmd": cmd_vec,
            "mean_vx_m_s": float(np.mean(vx_means)) if vx_means else float("nan"),
            "mean_yaw_rate_rad_s": float(np.mean(yaw_rates)) if yaw_rates else float("nan"),
            "mean_heading_change_deg": float(np.mean(hdg_deltas)) if hdg_deltas else float("nan"),
            "max_abs_heading_change_deg": float(np.max(np.abs(hdg_deltas))) if hdg_deltas else float("nan"),
        }
    return results


def eval_s2r_handoff_suite(walk_policy_path: Path, s2r_policy_path: Path, roll_policy_path: Path, xml_path: Path) -> dict:
    walk_pol = Policy(walk_policy_path)
    s2r_pol = Policy(s2r_policy_path)
    roll_pol = Policy(roll_policy_path)
    base_xml = resolve_mesh_paths(xml_path.read_text(encoding="utf-8"), xml_path.parent)
    model = mujoco.MjModel.from_xml_string(base_xml)
    apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex")))
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))

    def apply_pd(p: Policy):
        model.actuator_gainprm[ai, 0] = p.kps
        model.actuator_biasprm[ai, 1] = -p.kps
        model.actuator_biasprm[ai, 2] = -p.kds

    # Trigger Walk -> Settle -> Stand->Roll -> Roll at 8 different walk phases (2.0..2.7 s)
    trigger_times = np.linspace(2.0, 2.7, 8)
    captures, roll_survivals, hdg_shifts_deg, walk_to_roll_shifts_deg = [], [], [], []
    for t_trig in trigger_times:
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        data.qpos[qi] = walk_pol.center
        data.qvel[:] = 0.0
        data.ctrl[ai] = walk_pol.center
        mujoco.mj_forward(model, data)
        data.qpos[2] += 0.0005 - robot_lowest_z(model, data)
        mujoco.mj_forward(model, data)

        mode = "WALK"
        apply_pd(walk_pol)
        history = cold_history()
        last_target = walk_pol.center.copy()
        s2r_last_raw = np.zeros(12, dtype=np.float32)
        settle_ticks = 0
        s2r_ticks = 0
        rolled = 0.0
        prev_pitch = 0.0
        pre_settle_hdg = 0.0
        pre_s2r_hdg = 0.0
        captured = False
        survived = True

        for tick in range(int(round(8.0 / CONTROL_DT_S))):
            t_s = tick * CONTROL_DT_S
            R = data.xmat[torso].reshape(3, 3)
            gyro = torso_gyro(model, data, torso)
            pitch = math.atan2(float(R[2, 0]), float(R[2, 2]))

            if mode == "WALK" and t_s >= float(t_trig):
                mode = "SETTLE"
                settle_ticks = 0
                pre_settle_hdg = math.atan2(-float(R[0, 1]), float(R[1, 1]))
            if mode == "SETTLE":
                settle_ticks += 1
                vx_b = float(R[0, 0] * data.qvel[0] + R[1, 0] * data.qvel[1])
                wz_w = float((R @ gyro)[2])
                q_c = np.asarray(data.qpos[qi], dtype=np.float32)
                asym = float(np.max(np.abs(q_c[[0, 1, 2, 6, 7, 8]] - q_c[[3, 4, 5, 9, 10, 11]])))
                if (settle_ticks >= 13 and abs(vx_b) <= 0.10 and abs(wz_w) <= 0.12 and asym <= 0.14) or settle_ticks >= 35:
                    mode = "S2R"
                    s2r_ticks = 0
                    rolled = 0.0
                    prev_pitch = pitch
                    pre_s2r_hdg = math.atan2(-float(R[0, 1]), float(R[1, 1]))
                    apply_pd(s2r_pol)
                    history = cold_history()
                    s2r_last_raw = np.zeros(12, dtype=np.float32)

            if mode in ("WALK", "SETTLE"):
                pol = walk_pol
                cmd = np.array([0.45, 0.0, 0.0], dtype=np.float32) if mode == "WALK" else np.zeros(3, dtype=np.float32)
                history = np.roll(history, 1, axis=0)
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = cmd
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - pol.center
                history[0, 24:36] = effective_action(pol, last_target)
                target = pol.target(np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32))
                history[0, 24:36] = effective_action(pol, target)
            elif mode == "S2R":
                pol = s2r_pol
                rolled += wrap(pitch - prev_pitch)
                prev_pitch = pitch
                s2r_ticks += 1
                history = np.roll(history, 1, axis=0)
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = 0.0
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - pol.center
                history[0, 24:36] = s2r_last_raw
                raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
                s2r_last_raw = raw
                target = pol.target(raw)
                if s2r_ticks >= 35 and abs(rolled) >= 0.9 * math.pi and float(gyro[1]) >= 3.5 and abs(float(R[2, 1])) <= math.sin(math.radians(18.0)):
                    cand = history.copy()
                    cand[0, 24:36] = raw
                    cand[:, 6:9] = np.array([0.75, 0.0, 0.0], dtype=np.float32)
                    cand[:, 9:12] = [0, 0, 1]
                    cand[:, 12:24] += pol.center - roll_pol.center
                    targs = np.clip(pol.center + cand[:, 24:36] * pol.scale, pol.low, pol.high)
                    targs[0] = target
                    acts = np.zeros((20, 12), dtype=np.float32)
                    mv = roll_pol.scale != 0
                    acts[:, mv] = (targs[:, mv] - roll_pol.center[mv]) / roll_pol.scale[mv]
                    cand[:, 24:36] = np.clip(acts, -1.0, 1.0)
                    captured = True
                    post_hdg = math.atan2(-float(R[0, 1]), float(R[1, 1]))
                    hdg_shifts_deg.append(float(math.degrees(wrap(post_hdg - pre_s2r_hdg))))
                    walk_to_roll_shifts_deg.append(float(math.degrees(wrap(post_hdg - pre_settle_hdg))))
                    history = cand
                    mode = "ROLL"
                    apply_pd(roll_pol)
            else:
                pol = roll_pol
                history = np.roll(history, 1, axis=0)
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = np.array([0.75, 0.0, 0.0], dtype=np.float32)
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - pol.center
                history[0, 24:36] = effective_action(pol, last_target)
                raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
                target = pol.target(raw)
                if "target_rate_limits_rad_s" in pol.doc:
                    cap = np.asarray(pol.doc["target_rate_limits_rad_s"], dtype=np.float32) * float(pol.doc["target_rate_limit_timestep_s"])
                    target = np.clip(target, last_target - cap, last_target + cap)
                history[0, 24:36] = effective_action(pol, target)

            last_target = target
            data.ctrl[ai] = target
            for _ in range(repeat):
                mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all():
                    survived = False
                    break
            if not survived:
                break
            R_chk = data.xmat[torso].reshape(3, 3)
            if mode == "ROLL" and math.asin(float(np.clip(abs(R_chk[2, 1]), 0.0, 1.0))) > 0.65:
                survived = False
                break

        captures.append(float(captured))
        roll_survivals.append(float(captured and survived))

    return {
        "trials": len(trigger_times),
        "capture_rate": float(np.mean(captures)),
        "post_roll_survival_rate": float(np.mean(roll_survivals)),
        "heading_shifts_deg": hdg_shifts_deg,
        "mean_abs_heading_shift_deg": float(np.mean(np.abs(hdg_shifts_deg))) if hdg_shifts_deg else float("nan"),
        "max_abs_heading_shift_deg": float(np.max(np.abs(hdg_shifts_deg))) if hdg_shifts_deg else float("nan"),
        "walk_to_roll_shifts_deg": walk_to_roll_shifts_deg,
        "mean_abs_walk_to_roll_shift_deg": float(np.mean(np.abs(walk_to_roll_shifts_deg))) if walk_to_roll_shifts_deg else float("nan"),
        "max_abs_walk_to_roll_shift_deg": float(np.max(np.abs(walk_to_roll_shifts_deg))) if walk_to_roll_shifts_deg else float("nan"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-policy", type=Path)
    parser.add_argument("--roll-policy", type=Path)
    parser.add_argument("--s2r-policy", type=Path)
    parser.add_argument("--handoff-bank", type=Path, default=Path("results/handoff_bank.npz"))
    parser.add_argument("--walk-xml", type=Path, default=DEFAULT_WALK_XML)
    parser.add_argument("--roll-xml", type=Path, default=DEFAULT_ROLL_XML)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    report = {}
    if args.walk_policy is not None:
        report["walk_v5"] = eval_walk_suite(args.walk_policy, args.walk_xml)
    if args.roll_policy is not None:
        report["roll_v7"] = eval_roll_suite(args.roll_policy, args.roll_xml, args.handoff_bank)
    if args.walk_policy is not None and args.s2r_policy is not None and args.roll_policy is not None:
        report["stand_to_roll_v6_handoff"] = eval_s2r_handoff_suite(
            args.walk_policy, args.s2r_policy, args.roll_policy, args.roll_xml
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
