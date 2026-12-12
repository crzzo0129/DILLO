#!/usr/bin/env python3
"""Stage 4 CPU MuJoCo benchmark: Walk-only vs Roll-only vs Autonomous Switching."""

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

from dillo_mjx.cem_reference import load_cem_reference
from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
from dillo_mjx.terrain_detector_3d import (
    LearnedTerrainEstimator,
    ModeSwitchStateMachine,
    ProprioceptiveTerrainDetector,
)
from scripts import evaluate_3d_symmetric_cem_reference as cem_bridge
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_ROLL_XML,
    PHYSICS_PROFILE,
    resolve_mesh_paths,
    robot_lowest_z,
    smooth_2d_binomial,
)
from scripts.rolling_handoff import RollingHandoff, effective_action
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, remap, torso_gyro, wrap


TRACK_CFG = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=0.05, seed=901)
START_X_M = -7.50
TARGET_GOAL_X_M = 7.00  # 14.5 m composite course
ALL_STAGE4_TRACKS = ("roll_first", "walk_first", "slope_test", "composite_slope_rough")


def build_composite_track(track_name: str, seed: int) -> tuple[np.ndarray, float]:
    """Build 20x20 m composite heightfield along +x from x=-7.5 to +9.5 m."""
    axis = np.linspace(-TRACK_CFG.half_size_m, TRACK_CFG.half_size_m, TRACK_CFG.grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0.0, 1.0, size=(TRACK_CFG.grid_size, TRACK_CFG.grid_size)).astype(np.float32)
    smooth = smooth_2d_binomial(noise, passes=1)
    norm = (smooth - float(np.min(smooth))) / max(float(np.max(smooth) - np.min(smooth)), 1e-6)
    edge = np.clip((TRACK_CFG.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / 0.50, 0.0, 1.0)
    edge = edge * edge * (3.0 - 2.0 * edge)

    def band(x0: float, x1: float, ramp: float = 0.30) -> np.ndarray:
        up = np.clip((xx - x0) / ramp, 0.0, 1.0)
        dn = np.clip((x1 - xx) / ramp, 0.0, 1.0)
        up = up * up * (3.0 - 2.0 * up)
        dn = dn * dn * (3.0 - 2.0 * dn)
        return up * dn

    def c1_rise(x0: float, x1: float, slope_deg: float, ramp: float = 0.40) -> np.ndarray:
        tan_t = math.tan(math.radians(abs(float(slope_deg))))
        r = min(float(ramp), 0.45 * (x1 - x0))
        s_up = np.clip((xx - x0) / r, 0.0, 1.0)
        h_up = r * (s_up**3 - 0.5 * s_up**4)
        h_mid = np.clip(xx - (x0 + r), 0.0, max(0.0, (x1 - r) - (x0 + r)))
        s_dn = np.clip((xx - (x1 - r)) / r, 0.0, 1.0)
        h_dn = r * (s_dn - s_dn**3 + 0.5 * s_dn**4)
        return tan_t * (h_up + h_mid + h_dn)

    if track_name == "walk_first":
        gate = np.maximum(band(-6.8, -3.5), band(2.0, 5.5))
        z_m = norm * gate * edge * 0.035
    elif track_name == "roll_first":
        gate = band(-2.5, 1.5)
        z_m = norm * gate * edge * 0.038
    elif track_name == "slope_test":
        # Flat [-7.5,-4.5] -> +6deg uphill [-4.5,-1.5] -> plateau [-1.5,+1.0] -> -6deg downhill [+1.0,+4.0] -> flat
        z_m = (c1_rise(-4.5, -1.5, 6.0) - c1_rise(1.0, 4.0, 6.0)) * edge
        z_m = np.maximum(z_m, 0.0)
    elif track_name == "composite_slope_rough":
        # Flat [-7.5,-5.0] -> +5deg uphill [-5.0,-2.5] -> plateau [-2.5,-0.5] -> -5deg downhill [-0.5,+2.0] -> 35mm rough [+2.0,+5.0] -> flat
        slope_z = np.maximum(c1_rise(-5.0, -2.5, 5.0) - c1_rise(-0.5, 2.0, 5.0), 0.0)
        rough_z = norm * band(2.0, 5.0) * 0.035
        z_m = (slope_z + rough_z) * edge
    else:
        raise ValueError(f"Unknown track_name: {track_name!r}")

    max_z = max(float(np.max(z_m)), 0.01)
    return np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1), max_z


def run_stage4_trial(task_args: dict) -> dict:
    strategy = task_args["strategy"]  # walk_only | roll_only | auto_switch
    track_name = task_args["track_name"]
    seed = int(task_args["seed"])
    max_seconds = float(task_args.get("max_seconds", 30.0))

    policies = {
        "walk": Policy(Path(task_args["walk_policy"])),
        "s2r": Policy(Path(task_args["s2r_policy"])),
        "roll": Policy(Path(task_args["roll_policy"])),
        "r2s": Policy(Path(task_args["r2s_policy"])),
    }

    xml_path = Path(task_args["xml_path"])
    base_xml = resolve_mesh_paths(xml_path.read_text(encoding="utf-8"), xml_path.parent)
    samples, max_z = build_composite_track(track_name, seed)
    cfg_for_xml = RoughTerrainConfig(half_size_m=TRACK_CFG.half_size_m, grid_size=TRACK_CFG.grid_size, max_height_m=max_z, seed=seed)
    model = mujoco.MjModel.from_xml_string(inject_heightfield(base_xml, cfg_for_xml))
    model.hfield_data[:] = samples
    apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex")))
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)

    data = mujoco.MjData(model)
    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    vi = model.jnt_dofadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id

    def apply_pd(pol: Policy):
        model.actuator_gainprm[ai, 0] = pol.kps
        model.actuator_biasprm[ai, 1] = -pol.kps
        model.actuator_biasprm[ai, 2] = -pol.kds

    start_in_roll = (strategy == "roll_only") or (
        strategy == "auto_switch" and track_name in ("roll_first", "slope_test", "composite_slope_rough")
    )
    if start_in_roll:
        with np.load(task_args["handoff_bank"], allow_pickle=False) as bank:
            row_idx = seed % int(bank["qpos"].shape[0])
            data.qpos[:] = bank["qpos"][row_idx]
            data.qvel[:] = bank["qvel"][row_idx]
            data.ctrl[:] = bank["ctrl"][row_idx]
            history = np.asarray(bank["history"][row_idx], dtype=np.float32).reshape(20, 36).copy()
            last_target = policies["roll"].target(np.asarray(bank["previous_action"][row_idx], dtype=np.float32))
        data.qpos[0] = START_X_M
        data.qpos[1] = 0.0
        mujoco.mj_forward(model, data)
        low_z = robot_lowest_z(model, data)
        if low_z < 0.0005:
            data.qpos[2] += 0.0005 - low_z
            mujoco.mj_forward(model, data)
        mode = "ROLL"
        apply_pd(policies["roll"])
        history[:, 6:9] = np.array([0.55, 0.0, 0.0], dtype=np.float32)
        history[:, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        data.qpos[0] = START_X_M
        data.qpos[1] = 0.0
        data.qpos[qi] = policies["walk"].center
        data.qvel[:] = 0.0
        data.ctrl[ai] = policies["walk"].center
        mujoco.mj_forward(model, data)
        data.qpos[2] += 0.0005 - robot_lowest_z(model, data)
        mujoco.mj_forward(model, data)
        mode = "WALK"
        apply_pd(policies["walk"])
        history = cold_history()
        last_target = policies["walk"].center.copy()

    estimator = (
        LearnedTerrainEstimator(Path(task_args["estimator_json"]))
        if task_args.get("estimator_json")
        else ProprioceptiveTerrainDetector()
    )
    s2r_mode = str(task_args.get("s2r_mode", "ppo"))
    settle_before_roll = bool(task_args.get("settle_before_roll", s2r_mode == "ppo"))
    roll_cruise_vx = float(task_args.get("roll_cruise_vx", 0.85))
    roll_downhill_vx = float(task_args.get("roll_downhill_vx", 0.45))
    roll_max_yaw_cmd = float(task_args.get("roll_max_yaw_cmd", 0.35))
    fsm = ModeSwitchStateMachine(
        initial_state="ROLL" if start_in_roll else "WALK",
        dwell_s=2.5,
        brake_vx_m_s=0.55,
        safe_stand_speed_m_s=0.68,
        brake_timeout_s=0.60,
        settle_before_roll=settle_before_roll,
    )

    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    phys_dt = float(model.opt.timestep)
    max_ticks = int(round(max_seconds / CONTROL_DT_S))

    switches = []
    failed = False
    fail_reason = ""
    goal_reached = False
    goal_time_s = None
    torque_sq_int = 0.0
    max_abs_y = 0.0

    # State variables for transitions
    s2r_ticks = 0
    s2r_last_raw = np.zeros(12, dtype=np.float32)
    rolled = 0.0
    R0 = data.xmat[torso].reshape(3, 3)
    prev_pitch = math.atan2(float(R0[2, 0]), float(R0[2, 2]))
    compact_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "compact")
    compact_q = np.asarray(model.key_qpos[compact_id][qi], dtype=np.float32) if compact_id >= 0 else policies["s2r"].center.copy()
    crouch_ramp_s = float(task_args.get("crouch_ramp_s", 0.0))
    crouch_settle_s = float(task_args.get("crouch_settle_s", 0.15))
    s2r_crouch_phase = False
    s2r_crouch_ticks = 0
    s2r_start_q = compact_q.copy()
    cem_ctrl = None
    planar_ai = None
    abd_ai = None
    cem_path = Path(task_args["cem_controller"]) if task_args.get("cem_controller") else None
    if (s2r_mode == "cem_crouch" or strategy == "auto_switch") and cem_path is not None and cem_path.is_file():
        cem_ctrl = load_cem_reference(cem_path)
        cem_bridge.activate_planar_geometry(cem_bridge.PUPPER_ORIGINAL_SHELL_60_PARAMETERS)
        planar_ai = np.asarray([model.actuator(n + "_servo").id for n in cem_bridge.JOINT_NAMES_3D], dtype=int)
        abd_ai = ai[[0, 3, 6, 9]]
    cem_phase = 0.0
    cem_rolling_ph = 0.0
    cem_ticks = 0
    handoff = None
    post_s2r_ticks = 9999
    current_roll_vx = float(roll_cruise_vx)
    s2r_window_ticks = 0
    startup_history = None
    r2s_armed = False
    r2s_active = False
    r2s_wait_s = 0.0
    r2s_stall_s = 0.0
    r2s_stable_s = 0.0
    r2s_active_s = 0.0
    r2s_retries = 0
    r2s_use_cem = False
    r2s_curl_ticks = 0
    r2s_curl_start_q = compact_q.copy()
    det: dict = {}
    record_every = int(task_args.get("record_every", 0))
    traj: dict[str, list] = {"t": [], "qpos": [], "mode": [], "det": []}

    for tick in range(max_ticks):
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        pitch = math.atan2(float(R[2, 0]), float(R[2, 2]))
        x = float(data.qpos[0])
        y = float(data.qpos[1])
        z = float(data.qpos[2])
        max_abs_y = max(max_abs_y, abs(y))

        if x >= TARGET_GOAL_X_M and not goal_reached:
            goal_reached = True
            goal_time_s = float(data.time)
            break

        # Update detector only in steady WALK / SETTLE_FOR_ROLL or ROLL/BRAKE
        if strategy == "auto_switch":
            if mode in ("WALK", "SETTLE_FOR_ROLL"):
                heading_det = math.atan2(float(R[1, 0]), float(R[0, 0]))
                desired_hdg_det = float(np.clip(-0.25 * y, -0.45, 0.45))
                yaw_cmd_det = float(np.clip(-0.50 * wrap(heading_det - desired_hdg_det), -0.30, 0.30))
                det_cmd = np.zeros(3, dtype=np.float32) if mode == "SETTLE_FOR_ROLL" else np.array([0.45, 0.0, yaw_cmd_det], dtype=np.float32)
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = det_cmd
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - policies["walk"].center
                history[0, 24:36] = effective_action(policies["walk"], last_target)
                det = estimator.update(
                    history,
                    policies["walk"].scale,
                    mode="walk",
                    cmd_vx=0.45 if mode == "WALK" else 0.0,
                )
                q_curr = np.asarray(data.qpos[qi], dtype=np.float32)
                lr_asym = float(np.max(np.abs(q_curr[[0, 1, 2, 6, 7, 8]] - q_curr[[3, 4, 5, 9, 10, 11]])))
                vx_body = float(R[0, 0] * data.qvel[0] + R[1, 0] * data.qvel[1])
                wz_world = float(R[2, 0] * gyro[0] + R[2, 1] * gyro[1] + R[2, 2] * gyro[2])
                fsm_out = fsm.step(
                    det,
                    cmd_vx=0.45,
                    dt_s=CONTROL_DT_S,
                    est_speed_m_s=vx_body,
                    est_wz_rad_s=wz_world,
                    lr_joint_asym_rad=lr_asym,
                )
                if fsm_out["transition_event"] == "WALK->SETTLE_FOR_ROLL":
                    mode = "SETTLE_FOR_ROLL"
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "WALK->SETTLE_FOR_ROLL"})
                elif fsm_out["transition_event"] == "SETTLE_FOR_ROLL->WALK":
                    mode = "WALK"
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "SETTLE_FOR_ROLL->WALK"})
                elif fsm_out["transition_event"] in ("WALK->STAND_TO_ROLL", "SETTLE_FOR_ROLL->STAND_TO_ROLL"):
                    mode = "STAND_TO_ROLL"
                    s2r_ticks = 0
                    rolled = 0.0
                    prev_pitch = pitch
                    s2r_window_ticks = 0
                    if s2r_mode == "cem_crouch":
                        s2r_crouch_phase = True
                        s2r_crouch_ticks = 0
                        s2r_start_q = np.asarray(data.qpos[qi], dtype=np.float32)
                        cem_phase = 0.0
                        cem_rolling_ph = 0.0
                        cem_ticks = 0
                        history = cold_history()
                        history[:, 6:9] = np.array([roll_cruise_vx, 0.0, 0.0], dtype=np.float32)
                        apply_pd(policies["roll"])
                        switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": fsm_out["transition_event"]})
                    else:
                        apply_pd(policies["s2r"])
                        if crouch_ramp_s > 0.0:
                            s2r_crouch_phase = True
                            s2r_crouch_ticks = 0
                            s2r_start_q = np.asarray(data.qpos[qi], dtype=np.float32)
                            switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "WALK->CROUCH_FOR_ROLL"})
                        else:
                            s2r_crouch_phase = False
                            history = cold_history()
                            s2r_last_raw = np.zeros(12, dtype=np.float32)
                            switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": fsm_out["transition_event"]})
            elif mode in ("ROLL", "BRAKE_FOR_STAND"):
                post_s2r_ticks += 1
                ramp_u = min(1.0, post_s2r_ticks / 45.0)
                ramped_cruise_vx = 0.55 + ramp_u * (roll_cruise_vx - 0.55)
                is_downhill = bool(det.get("downhill_confirmed")) or (
                    det.get("slope_class") == "downhill"
                ) or (float(det.get("pred_signed_slope_deg", 0.0)) <= -2.5)
                desired_roll_vx = roll_downhill_vx if is_downhill else ramped_cruise_vx
                current_roll_vx = float(np.clip(desired_roll_vx, current_roll_vx - 0.025, current_roll_vx + 0.012))
                active_roll_vx = current_roll_vx
                cmd_vx_det = active_roll_vx if mode == "ROLL" else 0.55
                axis_det = R[:, 1]
                axis_err_det = math.atan2(-float(axis_det[0]), float(axis_det[1]))
                desired_roll_hdg_det = float(np.clip(-0.20 * y, -0.35, 0.35))
                req_yaw_det = float(np.clip(-1.0 * wrap(axis_err_det - desired_roll_hdg_det), -roll_max_yaw_cmd, roll_max_yaw_cmd))
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = np.array([cmd_vx_det, 0.0, req_yaw_det], dtype=np.float32)
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - policies["roll"].center
                history[0, 24:36] = effective_action(policies["roll"], last_target)
                det = estimator.update(history, policies["roll"].scale, mode="roll", cmd_vx=cmd_vx_det)
                vx_est = float(abs(gyro[1]) * 0.1275)
                fsm_out = fsm.step(det, cmd_vx=cmd_vx_det, dt_s=CONTROL_DT_S, est_speed_m_s=vx_est)
                if fsm_out["transition_event"] == "ROLL->BRAKE_FOR_STAND":
                    mode = "BRAKE_FOR_STAND"
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": f"ROLL->BRAKE({det['trigger_source']})"})
                elif fsm_out["transition_event"] == "BRAKE_FOR_STAND->ROLL_TO_STAND":
                    mode = "ROLL_TO_STAND"
                    r2s_armed = True
                    r2s_active = False
                    r2s_wait_s = 0.0
                    r2s_stall_s = 0.0
                    r2s_stable_s = 0.0
                    r2s_active_s = 0.0
                    r2s_retries = 0
                    r2s_use_cem = False
                    r2s_curl_ticks = 0
                    r2s_curl_start_q = np.asarray(data.qpos[qi], dtype=np.float32)
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "BRAKE->ROLL_TO_STAND_ARMED"})

        # Execute active controller
        if mode in ("WALK", "SETTLE_FOR_ROLL"):
            pol = policies["walk"]
            heading = math.atan2(float(R[1, 0]), float(R[0, 0]))
            desired_hdg = float(np.clip(-0.25 * y, -0.45, 0.45))
            yaw_cmd = float(np.clip(-0.50 * wrap(heading - desired_hdg), -0.30, 0.30))
            if mode == "SETTLE_FOR_ROLL":
                # Closed-loop symmetric 4-foot stand settle before Stand->Roll V6
                applied_cmd = np.zeros(3, dtype=np.float32)
            else:
                applied_cmd = np.array([0.45, 0.0, yaw_cmd], dtype=np.float32)
            raw = _step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
            target = pol.target(raw)
        elif mode == "STAND_TO_ROLL":
            if s2r_mode == "cem_crouch":
                pol = policies["roll"]
                if s2r_crouch_phase:
                    s2r_crouch_ticks += 1
                    u = min(1.0, s2r_crouch_ticks / 18.0)
                    target = (1.0 - u) * s2r_start_q + u * compact_q
                    if s2r_crouch_ticks >= 22:
                        s2r_crouch_phase = False
                        cem_phase = 0.0
                        cem_rolling_ph = 0.0
                        cem_ticks = 0
                else:
                    cem_ticks += 1
                    cem_phase = float(cem_bridge.advance_oscillator(np, cem_rolling_ph, cem_phase, CONTROL_DT_S, cem_ctrl, rate_scale=1.0))
                    planar = cem_bridge.planar_cem_target(cem_phase, cem_ctrl, apply_foot_gap_projection=True)
                    cmd_full = data.ctrl.copy()
                    cmd_full[planar_ai] = cem_bridge.map_planar_to_curl_3d_targets(planar)
                    cmd_full[abd_ai] = np.deg2rad([-10.0, -10.0, 10.0, 10.0])
                    target = cmd_full[ai].astype(np.float32)
                history[0, 0:3] = gyro
                history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                history[0, 6:9] = np.array([0.55, 0.0, 0.0], dtype=np.float32)
                history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                history[0, 12:24] = data.qpos[qi] - pol.center
                history[0, 24:36] = effective_action(pol, last_target)
                if (not s2r_crouch_phase) and ((cem_ticks >= 50 and float(gyro[1]) >= 5.0 and abs(float(R[2, 1])) <= 0.28) or (cem_ticks >= 160 and float(gyro[1]) >= 3.5)):
                    mode = "ROLL"
                    handoff = None
                    startup_history = None
                    fsm.complete_stand_to_roll()
                    estimator.reset()
                    apply_pd(policies["roll"])
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "STAND_TO_ROLL->ROLL"})
            else:
                pol = policies["s2r"]
                if s2r_crouch_phase:
                    s2r_crouch_ticks += 1
                    ramp_ticks = max(1, int(round(crouch_ramp_s / CONTROL_DT_S)))
                    settle_ticks = max(0, int(round(crouch_settle_s / CONTROL_DT_S)))
                    u = min(1.0, s2r_crouch_ticks / ramp_ticks)
                    target = (1.0 - u) * s2r_start_q + u * compact_q
                    if s2r_crouch_ticks >= ramp_ticks + settle_ticks:
                        s2r_crouch_phase = False
                        s2r_ticks = 0
                        rolled = 0.0
                        prev_pitch = pitch
                        s2r_window_ticks = 0
                        history = cold_history()
                        s2r_last_raw = np.zeros(12, dtype=np.float32)
                        switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "CROUCH->STAND_TO_ROLL"})
                else:
                    rolled += wrap(pitch - prev_pitch)
                    prev_pitch = pitch
                    s2r_ticks += 1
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
                        cand_cmd = np.array([roll_cruise_vx, 0.0, 0.0], dtype=np.float32)
                        cand = history.copy()
                        cand[0, 24:36] = raw
                        cand[:, 6:9] = cand_cmd
                        cand[:, 9:12] = [0, 0, 1]
                        cand[:, 12:24] += pol.center - policies["roll"].center
                        targs = np.clip(pol.center + cand[:, 24:36] * pol.scale, pol.low, pol.high)
                        targs[0] = target
                        acts = np.zeros((20, 12), dtype=np.float32)
                        mv = policies["roll"].scale != 0
                        acts[:, mv] = (targs[:, mv] - policies["roll"].center[mv]) / policies["roll"].scale[mv]
                        cand[:, 24:36] = np.clip(acts, -1.0, 1.0)
                        cand[0, 0:3] = gyro
                        cand[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                        cand[0, 12:24] = data.qpos[qi] - policies["roll"].center
                        startup_history = None
                        history = cand
                        pol = policies["roll"]
                        mode = "ROLL"
                        post_s2r_ticks = 0
                        current_roll_vx = 0.55
                        handoff = None
                        fsm.complete_stand_to_roll()
                        estimator.reset()
                        apply_pd(policies["roll"])
                        switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "STAND_TO_ROLL->ROLL"})
        elif mode in ("ROLL", "BRAKE_FOR_STAND"):
            pol = policies["roll"]
            if strategy != "auto_switch":
                current_roll_vx = float(roll_cruise_vx)
            if mode == "ROLL":
                req_vx = current_roll_vx
            else:
                req_vx = 0.55
            axis = R[:, 1]
            axis_err = math.atan2(-float(axis[0]), float(axis[1]))
            desired_roll_hdg = float(np.clip(-0.20 * y, -0.35, 0.35))
            req_yaw = float(np.clip(-1.0 * wrap(axis_err - desired_roll_hdg), -roll_max_yaw_cmd, roll_max_yaw_cmd))
            if handoff is not None:
                handoff.tick(RollingHandoff.healthy(float(R[2, 1]), float(gyro[1])), req_vx, req_yaw)
                applied_cmd = np.array([handoff.vx, 0.0, handoff.yaw], dtype=np.float32)
            else:
                applied_cmd = np.array([req_vx, 0.0, req_yaw], dtype=np.float32)
            raw = _step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
            target = pol.target(raw)
            if handoff is not None and handoff.stage == "blending" and startup_history is not None:
                s_raw = _step_policy(policies["s2r"], startup_history, np.zeros(3, dtype=np.float32), R, gyro, data.qpos[qi], last_target)
                target = (1.0 - handoff.alpha) * policies["s2r"].target(s_raw) + handoff.alpha * target
                startup_history = np.roll(startup_history, 1, axis=0)
                startup_history[0, 24:36] = effective_action(policies["s2r"], target)
                target = np.clip(target, last_target - 0.12, last_target + 0.12)
            elif "target_rate_limits_rad_s" in pol.doc:
                cap = np.asarray(pol.doc["target_rate_limits_rad_s"], dtype=np.float32) * float(pol.doc["target_rate_limit_timestep_s"])
                target = np.clip(target, last_target - cap, last_target + cap)
            handoff = None if handoff is not None and handoff.alpha >= 1.0 and handoff.stage == "rolling" else handoff
        elif mode == "ROLL_TO_STAND":
            if r2s_armed and not r2s_active:
                r2s_wait_s += CONTROL_DT_S
                r2s_stall_s = r2s_stall_s + CONTROL_DT_S if abs(float(gyro[1])) < 1.2 else 0.0
                in_pitch_window = abs(wrap(pitch - math.pi / 2.0)) <= math.radians(12.0) and float(gyro[1]) >= 2.3
                near_upright = math.radians(-58.0) <= pitch <= math.radians(42.0) and abs(float(gyro[1])) <= 3.6
                if (not r2s_use_cem) and cem_ctrl is not None and (r2s_stall_s >= 0.25 or r2s_wait_s >= 0.70) and not (in_pitch_window or near_upright):
                    r2s_use_cem = True
                    r2s_curl_ticks = 0
                    r2s_curl_start_q = np.asarray(data.qpos[qi], dtype=np.float32)
                    cem_phase = 0.0
                    cem_rolling_ph = 0.0
                    apply_pd(policies["roll"])
                if in_pitch_window or near_upright:
                    r2s_active = True
                    history = cold_history()
                    history[0, 24:36] = effective_action(policies["r2s"], last_target)
                    apply_pd(policies["r2s"])
                    r2s_active_s = 0.0
                    r2s_stable_s = 0.0
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "ROLL_TO_STAND_TRIGGERED"})
                elif r2s_wait_s >= 4.0:
                    failed = True
                    fail_reason = "r2s_failed"
                    break
            if not r2s_active:
                pol = policies["roll"]
                if not r2s_use_cem:
                    axis = R[:, 1]
                    axis_err = math.atan2(-float(axis[0]), float(axis[1]))
                    req_yaw = float(np.clip(-0.60 * axis_err, -0.10, 0.10))
                    # Advance shell over top-dead-center when stalled upside-down on uphill/rough
                    # Conserve rebound potential energy when rocking back in a valley (gyro_y < -0.3), then drive full 1.30 m/s forward over apex
                    adv_vx = 0.0 if float(gyro[1]) < -0.3 else (1.30 if float(gyro[1]) < 3.4 else 0.58)
                    raw = _step_policy(pol, history, np.array([adv_vx, 0.0, req_yaw], dtype=np.float32), R, gyro, data.qpos[qi], last_target)
                    target = pol.target(raw)
                    if "target_rate_limits_rad_s" in pol.doc:
                        cap = np.asarray(pol.doc["target_rate_limits_rad_s"], dtype=np.float32) * float(pol.doc["target_rate_limit_timestep_s"])
                        target = np.clip(target, last_target - cap, last_target + cap)
                else:
                    r2s_curl_ticks += 1
                    if r2s_curl_ticks <= 12:
                        u = min(1.0, r2s_curl_ticks / 12.0)
                        target = (1.0 - u) * r2s_curl_start_q + u * compact_q
                    else:
                        cem_phase = float(cem_bridge.advance_oscillator(np, cem_rolling_ph, cem_phase, CONTROL_DT_S, cem_ctrl, rate_scale=1.0))
                        planar = cem_bridge.planar_cem_target(cem_phase, cem_ctrl, apply_foot_gap_projection=True)
                        cmd_full = data.ctrl.copy()
                        cmd_full[planar_ai] = cem_bridge.map_planar_to_curl_3d_targets(planar)
                        cmd_full[abd_ai] = np.deg2rad([-10.0, -10.0, 10.0, 10.0])
                        target = cmd_full[ai].astype(np.float32)
            else:
                pol = policies["r2s"]
                r2s_active_s += CONTROL_DT_S
                raw = _step_policy(pol, history, np.zeros(3, dtype=np.float32), R, gyro, data.qpos[qi], last_target)
                target = pol.target(raw)
                if "target_rate_limits_rad_s" in pol.doc:
                    cap = np.asarray(pol.doc["target_rate_limits_rad_s"]) * float(pol.doc["target_rate_limit_timestep_s"])
                    target = np.clip(target, last_target - cap, last_target + cap)
                tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
                stable = tilt < 0.35 and float(np.max(np.abs(data.qvel[vi]))) <= 0.80 and float(np.max(np.abs(gyro))) <= 0.80
                r2s_stable_s = r2s_stable_s + CONTROL_DT_S if stable else 0.0
                if (r2s_stable_s >= 0.25 and tilt < 0.40) or (r2s_active_s >= 2.8 and tilt < 0.60):
                    mode = "WALK"
                    history = cold_history()
                    history[:, 24:36] = effective_action(policies["walk"], last_target)
                    fsm.complete_roll_to_stand()
                    estimator.reset()
                    apply_pd(policies["walk"])
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "ROLL_TO_STAND->WALK"})
                elif r2s_active_s >= 1.4 and tilt > math.radians(95.0) and r2s_retries < 2:
                    r2s_retries += 1
                    r2s_active = False
                    r2s_use_cem = cem_ctrl is not None
                    r2s_curl_ticks = 0
                    r2s_curl_start_q = np.asarray(data.qpos[qi], dtype=np.float32)
                    r2s_wait_s = 0.0
                    r2s_stall_s = 0.0
                    r2s_active_s = 0.0
                    r2s_stable_s = 0.0
                    cem_phase = 0.0
                    cem_rolling_ph = 0.0
                    history = cold_history()
                    history[0, 24:36] = effective_action(policies["roll"], last_target)
                    apply_pd(policies["roll"])
                    switches.append({"time_s": round(float(data.time), 2), "x": round(x, 2), "event": "ROLL_TO_STAND->SELF_RIGHT_RETRY"})
                elif r2s_active_s >= 3.5:
                    failed = True
                    fail_reason = "r2s_failed"
                    break

        history = np.roll(history, 1, axis=0)
        history[0, 24:36] = effective_action(pol, target)
        last_target = target
        data.ctrl[ai] = target

        for _ in range(repeat):
            mujoco.mj_step(model, data)
            cem_rolling_ph += phys_dt * float(data.qvel[4])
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
        z_ground = float(
            surface_height(
                np,
                np.array([float(data.qpos[0]), float(data.qpos[1])], dtype=np.float32),
                samples,
                cfg_for_xml,
            )
        )
        z_agl = z - z_ground
        if abs(float(data.qpos[1])) > 3.5:
            failed = True
            fail_reason = "lateral"
            break
        if mode in ("WALK", "SETTLE_FOR_ROLL"):
            tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
            if z_agl < 0.08 or z_agl > 0.55 or tilt > 1.1:
                failed = True
                fail_reason = "walk_fall"
                break
        elif mode in ("ROLL", "BRAKE_FOR_STAND"):
            axis_tilt = math.asin(float(np.clip(abs(R[2, 1]), 0.0, 1.0)))
            if z_agl < 0.05 or z_agl > 0.55 or axis_tilt > 0.70:
                failed = True
                fail_reason = "roll_tip"
                break
        if record_every > 0 and tick % record_every == 0:
            traj["t"].append(float(data.time))
            traj["qpos"].append(data.qpos.astype(np.float32).tolist())
            traj["mode"].append(mode)
            traj["det"].append({
                k: float(v) for k, v in det.items()
                if isinstance(v, (bool, int, float, np.floating, np.integer))
            })

    dist = max(0.0, float(data.qpos[0]) - START_X_M)
    elapsed = max(float(data.time), 1e-4)
    return {
        "track": track_name,
        "strategy": strategy,
        "seed": seed,
        "goal_reached": bool(goal_reached),
        "survived": not failed,
        "fail_reason": fail_reason,
        "distance_m": dist,
        "elapsed_s": elapsed,
        "mean_vx_m_s": dist / elapsed,
        "torque_sq_per_m": torque_sq_int / max(dist, 0.25),
        "max_abs_y_m": max_abs_y,
        "num_switches": len(switches),
        "switches": switches,
        **({"trajectory": traj} if record_every > 0 else {}),
    }


def _step_policy(pol: Policy, history: np.ndarray, cmd: np.ndarray, R: np.ndarray, gyro: np.ndarray, qpos_joints: np.ndarray, last_target: np.ndarray) -> np.ndarray:
    history[0, 0:3] = gyro
    history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
    history[0, 6:9] = cmd
    history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    history[0, 12:24] = qpos_joints - pol.center
    history[0, 24:36] = effective_action(pol, last_target)
    return np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-policy", type=Path, required=True)
    parser.add_argument("--s2r-policy", type=Path, required=True)
    parser.add_argument("--roll-policy", type=Path, required=True)
    parser.add_argument("--r2s-policy", type=Path, required=True)
    parser.add_argument("--handoff-bank", type=Path, required=True)
    parser.add_argument("--estimator-json", type=Path, default=None)
    parser.add_argument("--xml", type=Path, default=DEFAULT_ROLL_XML)
    parser.add_argument("--s2r-mode", choices=("cem_crouch", "ppo"), default="ppo")
    parser.add_argument("--settle-before-roll", action=argparse.BooleanOptionalAction, default=None,
                        help="closed-loop symmetric Walk [0,0,0] stance settle before Stand->Roll (default True for ppo)")
    parser.add_argument("--roll-cruise-vx", type=float, default=0.85,
                        help="high-speed rolling cruise command on smooth flat ground (m/s)")
    parser.add_argument("--roll-downhill-vx", type=float, default=0.45,
                        help="controlled regenerative-braking rolling command when downhill is classified (m/s)")
    parser.add_argument("--roll-max-yaw-cmd", type=float, default=0.35,
                        help="maximum rolling steering rate command in rad/s")
    parser.add_argument("--cem-controller", type=Path, default=Path("results/rollingquad_abd10_high_speed_zero_contact_refine_smoke/01_zero_contact_speed_refine/best_phase_controller.json"))
    parser.add_argument("--tracks", nargs="+", choices=ALL_STAGE4_TRACKS, default=("roll_first", "walk_first"))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--crouch-ramp-s", type=float, default=0.0)
    parser.add_argument("--crouch-settle-s", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    settle_flag = (args.s2r_mode == "ppo") if args.settle_before_roll is None else bool(args.settle_before_roll)

    tasks = []
    for track in args.tracks:
        for strategy in ("walk_only", "roll_only", "auto_switch"):
            for s in range(args.seeds):
                tasks.append({
                    "track_name": track,
                    "strategy": strategy,
                    "seed": 400 + s,
                    "max_seconds": args.max_seconds,
                    "crouch_ramp_s": args.crouch_ramp_s,
                    "crouch_settle_s": args.crouch_settle_s,
                    "s2r_mode": args.s2r_mode,
                    "settle_before_roll": settle_flag,
                    "roll_cruise_vx": args.roll_cruise_vx,
                    "roll_downhill_vx": args.roll_downhill_vx,
                    "roll_max_yaw_cmd": args.roll_max_yaw_cmd,
                    "cem_controller": str(args.cem_controller.resolve()),
                    "walk_policy": str(args.walk_policy.resolve()),
                    "s2r_policy": str(args.s2r_policy.resolve()),
                    "roll_policy": str(args.roll_policy.resolve()),
                    "r2s_policy": str(args.r2s_policy.resolve()),
                    "handoff_bank": str(args.handoff_bank.resolve()),
                    "estimator_json": str(args.estimator_json.resolve()) if args.estimator_json else None,
                    "xml_path": str(args.xml.resolve()),
                })

    print(f"[Stage 4] Running {len(tasks)} composite-track closed-loop episodes...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_stage4_trial, tasks))

    lines = [
        "# Stage 4 复合地形自主切换闭环消融评测报告",
        "",
        "| 赛道 | 策略模式 | 完赛率 | 存活率 | 平均里程 (m) | 平均前进速度 (m/s) | 力矩²/m | 平均切换事件 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {}
    for track in args.tracks:
        for strategy in ("walk_only", "roll_only", "auto_switch"):
            grp = [r for r in rows if r["track"] == track and r["strategy"] == strategy]
            agg = {
                "n": len(grp),
                "goal_rate": float(np.mean([r["goal_reached"] for r in grp])),
                "survival_rate": float(np.mean([r["survived"] for r in grp])),
                "mean_distance_m": float(np.mean([r["distance_m"] for r in grp])),
                "mean_elapsed_s": float(np.mean([r["elapsed_s"] for r in grp])),
                "mean_vx_m_s": float(np.mean([r["mean_vx_m_s"] for r in grp])),
                "mean_torque_sq_per_m": float(np.mean([r["torque_sq_per_m"] for r in grp])),
                "mean_switches": float(np.mean([r["num_switches"] for r in grp])),
            }
            summary[f"{track}|{strategy}"] = agg
            lines.append(
                f"| {track} | {strategy} | {agg['goal_rate']:.0%} | {agg['survival_rate']:.0%} | "
                f"{agg['mean_distance_m']:.2f} | {agg['mean_vx_m_s']:.3f} | {agg['mean_torque_sq_per_m']:.2f} | "
                f"{agg['mean_switches']:.1f} |"
            )

    md_text = "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stage4_report.json").write_text(json.dumps({"summary": summary, "trials": rows}, indent=2) + "\n", encoding="utf-8")
    (args.out / "stage4_summary.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
