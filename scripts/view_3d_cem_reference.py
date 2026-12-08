from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image

from scripts.evaluate_3d_symmetric_cem_reference import (
    DEFAULT_CONTROLLER_PATH,
    DEFAULT_XML_PATH,
    activate_planar_geometry,
    map_planar_to_curl_3d_targets,
    override_reference_foot_gap,
    planar_cem_target,
    scaled_planar_target,
    startup_target_scale,
)
from dillo.model_3d import JOINT_NAMES_3D
from dillo.parameters import (
    FIXED_PARAMETERS,
    PUPPER_ORIGINAL_SHELL_60_PARAMETERS,
    REAL_GEOMETRY_PARAMETERS,
)
from dillo_mjx.cem_reference import (
    advance_oscillator,
    load_cem_reference,
    wrapped_phase_error,
)
from dillo_mjx.config_3d import (
    PHYSICS_PROFILE_NAMES_3D,
    Rolling3DConfig,
    physics_profile_3d,
)
from dillo_mjx.environment_3d import apply_physics_options_3d
from dillo_mjx.startup_rolling_3d import (
    add_stand_startup_arguments, reset_pose_arrays_3d, rolling_elapsed_3d,
    stand_startup_action_3d, with_stand_startup,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default=DEFAULT_XML_PATH)
    parser.add_argument("--controller", default=DEFAULT_CONTROLLER_PATH)
    parser.add_argument(
        "--geometry",
        choices=("baseline", "real", "pupper60", "rollingquad_2"),
        default="rollingquad_2",
    )
    parser.add_argument("--minimum-foot-gap-mm", type=float, default=None)
    parser.add_argument("--foot-gap-tracking-margin-mm", type=float, default=None)
    parser.add_argument(
        "--physics-profile",
        choices=PHYSICS_PROFILE_NAMES_3D,
        default="reference",
    )
    parser.add_argument("--duration", type=float, default=10.0)
    add_stand_startup_arguments(parser)
    parser.add_argument(
        "--direct-reference-from-stand",
        action="store_true",
        help="Reset at stand and apply the rolling reference immediately, without a stand-to-compact controller.",
    )
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--initial-phase-rad", type=float, default=0.0)
    parser.add_argument("--phase-rate-scale", type=float, default=1.0)
    parser.add_argument("--target-scale", type=float, default=1.0)
    parser.add_argument(
        "--startup-target-scale",
        type=float,
        default=0.0,
        help="Use 0 to match the 2-D compact-to-reference startup ramp.",
    )
    parser.add_argument(
        "--target-ramp-duration-s",
        type=float,
        default=0.25,
    )
    parser.add_argument("--startup-target-boost", type=float, default=0.0)
    parser.add_argument(
        "--startup-target-boost-duration-s",
        type=float,
        default=0.25,
    )
    parser.add_argument("--linear-phase", action="store_true")
    parser.add_argument("--kp", type=float, default=5.0)
    parser.add_argument("--kd", type=float, default=0.1)
    parser.add_argument("--torque-limit", type=float, default=3.0)
    parser.add_argument(
        "--front-abduction-deg",
        type=float,
        default=None,
        help="Fixed front-leg abduction angle (deg); positive is outward. "
        "Default: use the model's baked keyframe value.",
    )
    parser.add_argument(
        "--rear-abduction-deg",
        type=float,
        default=None,
        help="Fixed rear-leg abduction angle (deg); positive is outward. "
        "Default: use the model's baked keyframe value.",
    )
    parser.add_argument(
        "--stand-abduction-deg",
        type=float,
        default=None,
        help=(
            "Abduction qpos applied at a stand reset (deg). Default: keep the "
            "model's baked stand keyframe abduction. Pass 0 for neutral legs "
            "that the rolling targets then abduct (stand abd=0)."
        ),
    )
    parser.add_argument(
        "--differential-residual",
        type=float,
        nargs=4,
        metavar=("FRONT_HIP", "FRONT_KNEE", "REAR_HIP", "REAR_KNEE"),
        default=(0.0, 0.0, 0.0, 0.0),
        help="Constant raw left/right differential residual, clipped to [-1, 1].",
    )
    parser.add_argument("--residual-gain", type=float, default=0.30)
    parser.add_argument("--differential-scale", type=float, default=0.25)
    parser.add_argument("--realtime", type=float, default=1.0)
    parser.add_argument("--camera-distance", type=float, default=0.9)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-18.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gif", type=Path, default=None)
    parser.add_argument("--gif-fps", type=float, default=20.0)
    parser.add_argument("--gif-width", type=int, default=720)
    parser.add_argument("--gif-height", type=int, default=540)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Show contact points, contact forces, and centers of mass in GIFs.",
    )
    return parser.parse_args(argv)


def _reset(model, data, qpos_indices, actuator_ids, ctrl):
    mujoco.mj_resetDataKeyframe(model, data, model.key("compact").id)
    data.qpos[qpos_indices] = ctrl
    data.qvel[:] = 0.0
    data.ctrl[actuator_ids] = ctrl
    mujoco.mj_forward(model, data)


def _rolling_axis_tilt(rotation):
    body_y_axis = rotation[:, 1]
    alignment = float(np.clip(abs(body_y_axis[1]), 0.0, 1.0))
    return math.acos(alignment)


def _target_for_phase(
    phase,
    config,
    target_scale,
    startup_scale,
    ramp_duration_s,
    startup_boost,
    startup_boost_duration_s,
    elapsed_s,
    ctrl_low,
    ctrl_high,
):
    planar = planar_cem_target(phase, config)
    planar = scaled_planar_target(
        planar,
        startup_target_scale(
            elapsed_s,
            target_scale=target_scale,
            startup_scale=startup_scale,
            ramp_duration_s=ramp_duration_s,
            startup_boost=startup_boost,
            startup_boost_duration_s=startup_boost_duration_s,
        ),
    )
    return np.clip(map_planar_to_curl_3d_targets(planar), ctrl_low, ctrl_high)


def run(argv=None):
    args = parse_args(argv)
    geometry_parameters = {
        "baseline": FIXED_PARAMETERS,
        "real": REAL_GEOMETRY_PARAMETERS,
        "pupper60": PUPPER_ORIGINAL_SHELL_60_PARAMETERS,
        "rollingquad_2": PUPPER_ORIGINAL_SHELL_60_PARAMETERS,
    }[args.geometry]
    activate_planar_geometry(geometry_parameters)
    if args.duration <= 0.0 or args.control_dt <= 0.0 or args.realtime <= 0.0:
        raise SystemExit("--duration, --control-dt and --realtime must be positive")
    if args.kp < 0.0 or args.kd < 0.0 or args.torque_limit <= 0.0:
        raise SystemExit("--kp/--kd must be nonnegative and --torque-limit positive")
    if (args.front_abduction_deg is None) != (args.rear_abduction_deg is None):
        raise SystemExit(
            "provide both --front-abduction-deg and --rear-abduction-deg, or neither"
        )
    if args.front_abduction_deg is not None and not (
        math.isfinite(args.front_abduction_deg)
        and math.isfinite(args.rear_abduction_deg)
    ):
        raise SystemExit("abduction targets must be finite")
    if args.stand_abduction_deg is not None and not math.isfinite(
        args.stand_abduction_deg
    ):
        raise SystemExit("--stand-abduction-deg must be finite")
    if not np.isfinite(args.differential_residual).all():
        raise SystemExit("differential residual values must be finite")
    if not 0.0 <= args.residual_gain <= 1.0:
        raise SystemExit("--residual-gain must be in [0, 1]")
    if not 0.0 <= args.differential_scale <= 1.0:
        raise SystemExit("--differential-scale must be in [0, 1]")
    if not math.isfinite(args.target_scale) or args.target_scale < 0.0:
        raise SystemExit("--target-scale must be nonnegative")
    if args.startup_target_scale is not None:
        if (
            not math.isfinite(args.startup_target_scale)
            or args.startup_target_scale < 0.0
        ):
            raise SystemExit("--startup-target-scale must be nonnegative")
    if (
        not math.isfinite(args.target_ramp_duration_s)
        or args.target_ramp_duration_s <= 0.0
    ):
        raise SystemExit("--target-ramp-duration-s must be positive")
    if (
        not math.isfinite(args.startup_target_boost)
        or args.startup_target_boost < 0.0
    ):
        raise SystemExit("--startup-target-boost must be nonnegative")
    if (
        not math.isfinite(args.startup_target_boost_duration_s)
        or args.startup_target_boost_duration_s <= 0.0
    ):
        raise SystemExit("--startup-target-boost-duration-s must be positive")
    if args.gif_fps <= 0.0 or args.gif_width <= 0 or args.gif_height <= 0:
        raise SystemExit("--gif-fps/--gif-width/--gif-height must be positive")

    config = override_reference_foot_gap(
        load_cem_reference(args.controller),
        args.minimum_foot_gap_mm,
        args.foot_gap_tracking_margin_mm,
    )
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    task = physics_profile_3d(args.physics_profile, Rolling3DConfig(
        episode_length=max(1, round(args.duration / 0.02)),
        reference_ramp_start_scale=args.startup_target_scale,
    ))
    task = with_stand_startup(task, args)
    apply_physics_options_3d(model, task)
    data = mujoco.MjData(model)
    joint_ids = np.asarray([model.joint(name).id for name in JOINT_NAMES_3D])
    qpos_indices = np.asarray([model.jnt_qposadr[joint_id] for joint_id in joint_ids])
    actuator_ids = np.asarray(
        [model.actuator(f"{name}_servo").id for name in JOINT_NAMES_3D]
    )
    abduction_joint_names = (
        "front_left_hip_abduction",
        "front_right_hip_abduction",
        "rear_left_hip_abduction",
        "rear_right_hip_abduction",
    )
    abduction_joint_ids = np.asarray(
        [model.joint(name).id for name in abduction_joint_names], dtype=np.int32
    )
    abduction_qpos_indices = np.asarray(
        [model.jnt_qposadr[joint_id] for joint_id in abduction_joint_ids],
        dtype=np.int32,
    )
    abduction_actuator_ids = np.asarray(
        [model.actuator(f"{name}_servo").id for name in abduction_joint_names],
        dtype=np.int32,
    )
    override_abduction = args.front_abduction_deg is not None
    abduction_ctrl = None
    if override_abduction:
        abduction_ctrl = np.deg2rad(
            np.asarray(
                [
                    args.front_abduction_deg,
                    args.front_abduction_deg,
                    args.rear_abduction_deg,
                    args.rear_abduction_deg,
                ],
                dtype=np.float64,
            )
        )
        abduction_ctrl = np.clip(
            abduction_ctrl,
            model.actuator_ctrlrange[abduction_actuator_ids, 0],
            model.actuator_ctrlrange[abduction_actuator_ids, 1],
        )
    ctrl_low = np.asarray(model.actuator_ctrlrange[actuator_ids, 0], dtype=np.float64)
    ctrl_high = np.asarray(model.actuator_ctrlrange[actuator_ids, 1], dtype=np.float64)
    raw_differential = np.clip(
        np.asarray(args.differential_residual, dtype=np.float64), -1.0, 1.0
    )
    differential = (
        args.residual_gain * args.differential_scale * raw_differential
    )
    differential_action = np.asarray(
        (
            differential[0], differential[1],
            -differential[0], -differential[1],
            differential[2], differential[3],
            -differential[2], -differential[3],
        ),
        dtype=np.float64,
    )
    differential_target_offset = differential_action * np.asarray(
        (0.8, 1.2, 0.8, 1.2, 0.8, 1.2, 0.8, 1.2),
        dtype=np.float64,
    )
    model.actuator_gainprm[actuator_ids, 0] = args.kp
    model.actuator_biasprm[actuator_ids, 1] = -args.kp
    model.actuator_biasprm[actuator_ids, 2] = -args.kd
    model.actuator_forcerange[actuator_ids, 0] = -args.torque_limit
    model.actuator_forcerange[actuator_ids, 1] = args.torque_limit
    model.actuator_gainprm[abduction_actuator_ids, 0] = args.kp
    model.actuator_biasprm[abduction_actuator_ids, 1] = -args.kp
    model.actuator_biasprm[abduction_actuator_ids, 2] = -args.kd
    model.actuator_forcerange[abduction_actuator_ids, 0] = -args.torque_limit
    model.actuator_forcerange[abduction_actuator_ids, 1] = args.torque_limit

    phase = float(args.initial_phase_rad)
    rolling_phase = 0.0
    initial_ctrl = np.clip(_target_for_phase(
        phase,
        config,
        args.target_scale,
        args.startup_target_scale,
        args.target_ramp_duration_s,
        args.startup_target_boost,
        args.startup_target_boost_duration_s,
        0.0,
        ctrl_low,
        ctrl_high,
    ) + differential_target_offset, ctrl_low, ctrl_high)
    _, stand_action = reset_pose_arrays_3d(model, task)
    if task.reset_pose == "stand" or args.direct_reference_from_stand:
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
        mujoco.mj_forward(model, data)
    else:
        _reset(model, data, qpos_indices, actuator_ids, initial_ctrl)
    if override_abduction:
        data.qpos[abduction_qpos_indices] = abduction_ctrl
        data.ctrl[abduction_actuator_ids] = abduction_ctrl
    if (
        (task.reset_pose == "stand" or args.direct_reference_from_stand)
        and args.stand_abduction_deg is not None
    ):
        data.qpos[abduction_qpos_indices] = float(
            np.deg2rad(args.stand_abduction_deg)
        )
    mujoco.mj_forward(model, data)
    start_x = float(data.qpos[0])
    start_y = float(data.qpos[1])
    torso_id = model.body("torso").id
    control_repeat = max(1, round(args.control_dt / model.opt.timestep))
    control_dt = control_repeat * float(model.opt.timestep)
    control_steps = max(1, round(args.duration / control_dt))
    tilt_values = []
    saturation_values = []
    phase_rate_values = []
    frames = []
    next_frame_time = 0.0
    startup_handoff = None
    peak_torque_nm = 0.0
    renderer = None
    render_camera = None
    render_option = mujoco.MjvOption()
    if args.diagnostics:
        render_option.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
        render_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        render_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    if args.gif is not None:
        renderer = mujoco.Renderer(
            model,
            height=args.gif_height,
            width=args.gif_width,
        )
        render_camera = mujoco.MjvCamera()
        render_camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        render_camera.trackbodyid = torso_id
        render_camera.azimuth = args.azimuth
        render_camera.elevation = args.elevation
        render_camera.distance = args.camera_distance

    viewer_context = _null_viewer()
    if not args.headless:
        from mujoco import viewer as mujoco_viewer

        viewer_context = mujoco_viewer.launch_passive(model, data)

    with viewer_context as viewer:
        if viewer is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = torso_id
            viewer.cam.azimuth = args.azimuth
            viewer.cam.elevation = args.elevation
            viewer.cam.distance = args.camera_distance
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

        for step in range(control_steps):
            if viewer is not None and not viewer.is_running():
                break
            wall_start = time.perf_counter()
            for _ in range(control_repeat):
                previous_phase = phase
                rolling_active = (
                    True if args.direct_reference_from_stand
                    else float(data.time) >= task.rolling_start_time_s
                )
                if (
                    (task.reset_pose == "stand" or args.direct_reference_from_stand)
                    and rolling_active
                    and startup_handoff is None
                ):
                    startup_handoff = {
                        "time_s": float(data.time), "qpos": data.qpos.tolist(),
                        "qvel": data.qvel.tolist(),
                        "compact_joint_error_max_rad": float(np.max(np.abs(
                            data.qpos[qpos_indices] - model.key("compact").ctrl[actuator_ids]
                        ))),
                    }
                if not args.linear_phase and rolling_active:
                    phase = float(
                        advance_oscillator(
                            np,
                            rolling_phase,
                            phase,
                            float(model.opt.timestep),
                            config,
                            rate_scale=args.phase_rate_scale,
                        )
                    )
                ctrl = _target_for_phase(
                    phase,
                    config,
                    args.target_scale,
                    args.startup_target_scale,
                    args.target_ramp_duration_s,
                    args.startup_target_boost,
                    args.startup_target_boost_duration_s,
                    (
                        float(data.time)
                        if args.direct_reference_from_stand
                        else float(rolling_elapsed_3d(np, data.time, task))
                    ),
                    ctrl_low,
                    ctrl_high,
                )
                if task.reset_pose == "stand" and not args.direct_reference_from_stand:
                    ctrl = np.clip(ctrl + stand_startup_action_3d(
                        np, data.time, stand_action, task
                    ) * np.asarray(task.action_scales), ctrl_low, ctrl_high)
                ctrl = np.clip(
                    ctrl + differential_target_offset, ctrl_low, ctrl_high
                )
                data.ctrl[actuator_ids] = ctrl
                if override_abduction:
                    data.ctrl[abduction_actuator_ids] = abduction_ctrl
                mujoco.mj_step(model, data)
                if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                    raise RuntimeError(f"nonfinite physics at {data.time}s")
                peak_torque_nm = max(peak_torque_nm, float(np.max(np.abs(data.actuator_force))))
                rolling_phase += float(data.qvel[4]) * float(model.opt.timestep)
                phase_rate_values.append(
                    (args.phase_rate_scale * config.oscillator_rate_rad_s if rolling_active else 0.0)
                    if args.linear_phase
                    else (phase - previous_phase) / float(model.opt.timestep)
                )
            rotation = data.xmat[torso_id].reshape(3, 3)
            tilt_values.append(_rolling_axis_tilt(rotation))
            saturation_values.append(
                float(
                    np.mean(
                        np.abs(data.actuator_force[actuator_ids])
                        >= 0.99 * args.torque_limit
                    )
                )
            )
            if args.linear_phase and rolling_active:
                phase += (
                    args.phase_rate_scale
                    * config.oscillator_rate_rad_s
                    * control_dt
                )
            if renderer is not None and float(data.time) >= next_frame_time:
                renderer.update_scene(
                    data,
                    camera=render_camera,
                    scene_option=render_option,
                )
                frames.append(Image.fromarray(renderer.render()))
                next_frame_time += 1.0 / args.gif_fps
            if viewer is not None:
                viewer.sync()
                remaining = control_dt / args.realtime - (time.perf_counter() - wall_start)
                if remaining > 0:
                    time.sleep(remaining)

    if renderer is not None:
        renderer.close()
    if args.gif is not None:
        if not frames:
            raise RuntimeError("No GIF frames were rendered")
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        frame_duration_ms = max(1, round(1000.0 / args.gif_fps))
        frames[0].save(
            args.gif,
            save_all=True,
            append_images=frames[1:],
            duration=frame_duration_ms,
            loop=0,
            optimize=False,
        )

    elapsed = len(tilt_values) * control_dt
    return {
        "status": "ok",
        "physics_profile": args.physics_profile,
        "geometry": args.geometry,
        "foot_diameter_mm": 2000.0 * geometry_parameters.foot_radius,
        "shell_contact_radius_m": geometry_parameters.shell_contact_radius,
        "solver": task.solver_name,
        "elapsed_s": float(elapsed),
        "reset_pose": (
            "stand_direct" if args.direct_reference_from_stand else task.reset_pose
        ),
        "stand_abduction_deg": args.stand_abduction_deg,
        "stand_hold_s": task.stand_hold_s,
        "stand_to_compact_s": task.stand_to_compact_s,
        "rolling_start_time_s": task.rolling_start_time_s,
        "startup_handoff": startup_handoff,
        "startup_included_in_elapsed": True,
        "state_overwritten_after_reset": False,
        "peak_torque_nm": peak_torque_nm,
        "mujoco_warning_counts": [int(w.number) for w in data.warning],
        "distance_x_m": float(data.qpos[0] - start_x),
        "distance_y_m": float(data.qpos[1] - start_y),
        "distance_as_shell_turns": float(
            (data.qpos[0] - start_x)
            / max(
                2.0 * math.pi * geometry_parameters.shell_contact_radius,
                1.0e-9,
            )
        ),
        "phase_lock_enabled": not args.linear_phase,
        "target_scale": float(args.target_scale),
        "startup_target_scale": (
            None
            if args.startup_target_scale is None
            else float(args.startup_target_scale)
        ),
        "target_ramp_duration_s": float(args.target_ramp_duration_s),
        "startup_target_boost": float(args.startup_target_boost),
        "startup_target_boost_duration_s": (
            float(args.startup_target_boost_duration_s)
        ),
        "reference_turns": float(
            (phase - args.initial_phase_rad) / (2.0 * math.pi)
        ),
        "rolling_phase_turns": float(rolling_phase / (2.0 * math.pi)),
        "phase_error_final_rad": float(
            wrapped_phase_error(np, rolling_phase, phase)
        ),
        "oscillator_rate_mean_rad_s": float(np.mean(phase_rate_values)),
        "gif": str(args.gif.resolve()) if args.gif is not None else "",
        "gif_frames": len(frames),
        "rolling_axis_tilt_rms_rad": float(np.sqrt(np.mean(np.square(tilt_values)))),
        "rolling_axis_tilt_max_rad": float(np.max(tilt_values)),
        "torque_saturation_fraction": float(np.mean(saturation_values)),
    }


class _null_viewer:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def main(argv=None):
    print(json.dumps(run(argv), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
