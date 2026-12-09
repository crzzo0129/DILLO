#!/usr/bin/env python3
"""Distill a CEM or privileged 3-D rolling teacher into the real Pupper ABI.

The teacher keeps its privileged simulator observation (69 values with phase
feedback, or 65 for legacy checkpoints) and eight residual channels.
Teacher-controlled rollouts supervise a student that receives the
real controller's newest-first 36 x 20 observation history and predicts the
complete 12-motor normalized command.  The target is the *effective* CEM plus
residual action, never the residual alone.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import functools
import json
import math
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np

from dillo_mjx.cem_reference import load_cem_reference
from dillo_mjx.config_3d import (
    PHYSICS_PROFILE_NAMES_3D,
    Rolling3DConfig,
    physics_profile_3d,
)
from dillo_mjx.deployment_rolling_3d import (
    CONTROLLER_JOINT_NAMES_3D,
    HARDWARE_CONTROLLER_JOINT_NAMES_3D,
    HARDWARE_IMU_PUBLISH_FREQUENCY_HZ_3D,
    HARDWARE_POLICY_FREQUENCY_HZ_3D,
    ROLLING_CONTROLLER_ACTION_MASK_3D,
    ROLLING_CONTROLLER_ACTION_SIZE_3D,
    ROLLING_DEPLOY_OBSERVATION_HISTORY_3D,
    ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
    controller_action_to_effective_action_3d,
    effective_action_to_controller_action_3d,
    initial_rolling_deploy_history_3d,
    push_rolling_deploy_frame_3d,
    rolling_deploy_frame_3d,
)
from dillo_mjx.environment_3d import (
    FORWARD_COMMAND_LOOKUP_SPEEDS_M_S,
    OBSERVATION_SIZE_3D,
    PHASE_FEEDBACK_SIZE_3D,
    ROLLINGQUAD_GEOMETRIES_3D,
    cem_controller_path_3d,
)
from dillo_mjx.runtime import configure_cloud_runtime, describe_runtime
from dillo_mjx.startup_rolling_3d import add_stand_startup_arguments, with_stand_startup
from dillo_mjx.rolling_diagnostics_3d import (
    lateral_state_features_3d,
    save_lateral_trace,
)
from dillo_mjx.randomization_3d import (
    RollingStudentDeployDomainRandomization,
)


PRESETS = {
    "smoke": {
        "envs": 32,
        "stats_steps": 8,
        "train_steps": 32,
        "dagger_steps": 16,
        "eval_envs": 16,
    },
    "h200": {
        "envs": 2048,
        "stats_steps": 500,
        "train_steps": 20_000,
        "dagger_steps": 10_000,
        "eval_envs": 256,
    },
}

TEACHER_HIDDEN_LAYERS = (256, 256, 128)
TEACHER_INITIAL_STD = 0.10
STUDENT_HIDDEN_LAYERS = (512, 256, 128)
# The accepted rolling teacher controls hip/knee only.  Keeping the four
# abduction scales at exactly zero makes the exported controller hold the
# compact pose even if the student's nominally-zero outputs have fit error.
CONTROLLER_ACTION_SCALES = np.asarray((0.0, 0.8, 1.2) * 4)

EVALUATION_FAILURE_METRICS = (
    "failure_nonfinite",
    "failure_nonfinite_action",
    "failure_nonfinite_physics",
    "failure_root_low",
    "failure_root_high",
    "failure_lateral_drift",
    "failure_axis_tilt",
    "failure_forbidden_depth",
    "failure_forbidden_contact",
)

# The privileged 65-value teacher observation places the world-frame base
# linear velocity at channels 9, 10, 11 (the mirror contract in
# environment_3d.py labels those channels "root linear velocity").  This is
# the privileged state the student's auxiliary estimator reconstructs from the
# 36 x 20 real-controller observation history.
PRIVILEGED_BASE_VELOCITY_INDICES_3D = (9, 10, 11)


def privileged_base_velocity_3d(observation):
    """Extract privileged world-frame base linear velocity from a 65-D obs."""

    return observation[..., PRIVILEGED_BASE_VELOCITY_INDICES_3D]


def action_only_student_params(params):
    """Return policy params without the auxiliary velocity estimator head.

    The deployable RTNeural actor must remain a single 720 -> ... -> 12 dense
    chain; the velocity head only participates in distillation training.  This
    helper works on both plain mappings and Flax FrozenDict values.
    """

    inner = dict(params["params"])
    inner.pop("velocity_estimator", None)
    return {**params, "params": inner}


def dagger_teacher_probability(step, total_steps, start, end):
    """Linear expert-intervention schedule, including both endpoints."""

    fraction = step / max(total_steps - 1, 1)
    return start + fraction * (end - start)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Distill the accepted rolling teacher to real observations"
    )
    parser.add_argument("teacher", type=Path, nargs="?", help="privileged teacher params_best; omitted for CEM-only teacher")
    parser.add_argument("--teacher-source", choices=("cem", "privileged"), default=None,
                        help="default: privileged when teacher path is given, otherwise CEM")
    parser.add_argument(
        "--teacher-explicit-phase-observation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "use the current 69-D privileged teacher observation; disable "
            "only for a legacy 65-D checkpoint"
        ),
    )
    parser.add_argument("--command-conditioned", action="store_true",
                        help="condition BC/DAgger on [vx, vy, yaw_rate] and enable CEM speed/turn commands")
    parser.add_argument("--forward-command-min-m-s", type=float,
                        default=FORWARD_COMMAND_LOOKUP_SPEEDS_M_S[0])
    parser.add_argument("--forward-command-max-m-s", type=float,
                        default=FORWARD_COMMAND_LOOKUP_SPEEDS_M_S[-1])
    parser.add_argument("--turn-command-min-rad-s", type=float, default=0.02)
    parser.add_argument("--turn-command-max-rad-s", type=float, default=0.08)
    parser.add_argument("--turn-command-straight-fraction", type=float, default=0.40)
    parser.add_argument("--steering-calibration", type=Path, default=None,
                        help="Validated speed/yaw steering table; enables elevation-only tilt for commanded turns")
    parser.add_argument("--command-interval-s", type=float, default=10.0,
                        help="command hold duration; keep >= episode duration for fixed-command teacher trajectories")
    parser.add_argument("--forward-velocity-frame", choices=("world", "heading"), default="world")
    parser.add_argument("--terminate-lateral-drift-m", type=float, default=None,
                        help="override lateral drift termination threshold in meters (default keeps config_3d 0.20 m)")
    parser.add_argument("--handoff-bank", type=Path, default=None,
                        help="NPZ from collect_rolling_handoff_bank; enables cached mature+handoff reset mix for DAgger")
    parser.add_argument("--handoff-fraction", type=float, default=0.5)
    parser.add_argument("--snapshot-pool-size", type=int, default=512)
    parser.add_argument("--deceleration-command-probability", type=float, default=0.0,
                        help="probability of forcing a lower segment-0 speed command when resampling mixed-pool resets")
    parser.add_argument("--feedback-cem-teacher", action="store_true",
                        help="enable closed-loop heading-speed and yaw-rate feedback on the CEM reference teacher")
    parser.add_argument("--reference-brake-gain", type=float, default=3.8)
    parser.add_argument("--reference-accel-gain", type=float, default=2.8)
    parser.add_argument("--reference-trim-gain", type=float, default=0.0)
    parser.add_argument("--reference-brake-deadband-m-s", type=float, default=0.065)
    parser.add_argument("--reference-accel-deadband-m-s", type=float, default=0.050)
    parser.add_argument("--reference-min-brake-scale", type=float, default=-0.05)
    parser.add_argument("--reference-speed-ema-tau-s", type=float, default=0.06)
    parser.add_argument("--reference-yaw-feedback-gain", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=0,
                        help="save intermediate action-only checkpoints every N DAgger updates")
    parser.add_argument("--deceleration-recipe", action="store_true",
                        help="apply closed-loop braking CEM teacher + variable 2.5s command + mixed handoff DAgger defaults")
    parser.add_argument("--random-cem-snapshots", action="store_true",
                        help="start BC and DAgger rollouts after a random CEM-teacher warmup")
    parser.add_argument("--snapshot-warmup-min-steps", type=int, default=20)
    parser.add_argument("--snapshot-warmup-max-steps", type=int, default=300)
    parser.add_argument("--snapshot-segment-steps", type=int, default=100)
    parser.add_argument("--snapshot-pool-refresh-steps", type=int, default=100,
                        help="refresh DAgger per-environment reset snapshots every N updates; reuse between refreshes")
    parser.add_argument("--dagger-snapshot-sampling", choices=("uniform", "low_speed_focus"),
                        default="uniform", help="DAgger only: low_speed_focus samples speed bins "
                        "60/20/20 and restarts the episode timeout at student takeover; eval stays uniform")
    parser.add_argument("--num-devices", type=int, default=1,
                        help="local JAX devices for synchronous data parallelism; --envs is the GLOBAL batch")
    parser.add_argument(
        "--geometry",
        choices=ROLLINGQUAD_GEOMETRIES_3D,
        default="rollingquad_2_abd10_no_self_collision",
        help="collision geometry used by both the teacher and Student rollout",
    )
    parser.add_argument(
        "--physics-profile",
        choices=PHYSICS_PROFILE_NAMES_3D,
        default="cg20",
        help="physics solver and timestep profile (default: cg20)",
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="load --restore-student, skip all training and save evaluation.json; diagnostics are optional",
    )
    parser.add_argument(
        "--record-diagnostics", action="store_true",
        help="record signed lateral state and same-state teacher action errors during evaluation",
    )
    parser.add_argument(
        "--eval-seed", type=int,
        help="independent evaluation reset seed; defaults to seed+100000 in eval-only mode",
    )
    parser.add_argument("--eval-environment-seed", type=int,
                        help="evaluation reset salt; defaults to eval-seed, or seed when eval-seed is absent")
    parser.add_argument("--eval-snapshot-cache", type=Path,
                        help="save/reuse an exact nominal CEM evaluation state/history pool (NPZ); training never uses it")
    parser.add_argument("--record-rollout-episodes", type=int, nargs="+",
                        help="with eval-only, save qpos/qvel trajectories for these zero-based episode indices")
    parser.add_argument(
        "--restore-student",
        type=Path,
        help=(
            "existing student_params checkpoint; reuse its normalizer and "
            "skip statistics plus behavior cloning, then run DAgger"
        ),
    )
    parser.add_argument(
        "--preset", choices=tuple(PRESETS), default="smoke"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-existing-output", action="store_true")
    parser.add_argument(
        "--controller",
        type=Path,
        help="CEM reference; defaults to the reference for --geometry",
    )
    parser.add_argument(
        "--lateral-drift-diagnostic-only",
        action="store_true",
        help=(
            "measure the 0.20 m lateral envelope without terminating or "
            "counting it as a physical failure"
        ),
    )
    parser.add_argument("--envs", type=int)
    parser.add_argument("--stats-steps", type=int)
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--dagger-steps", type=int)
    parser.add_argument("--eval-envs", type=int)
    parser.add_argument("--episode-length", type=int, default=500)
    add_stand_startup_arguments(parser)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--dagger-learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--dagger-teacher-start-probability", type=float, default=0.25
    )
    parser.add_argument(
        "--dagger-teacher-end-probability", type=float, default=0.0
    )
    parser.add_argument(
        "--hidden-layers",
        type=int,
        nargs="+",
        default=list(STUDENT_HIDDEN_LAYERS),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observation-noise-scale", type=float, default=1.0)
    parser.add_argument(
        "--velocity-loss-weight",
        type=float,
        default=0.2,
        help=(
            "weight of the privileged base-linear-velocity reconstruction "
            "auxiliary loss; zero disables the estimator supervision"
        ),
    )
    parser.add_argument(
        "--terrain-enabled",
        action="store_true",
        help=(
            "enable slope terrain (flat->slope->flat heightfield) in the "
            "teacher BC and student DAgger rollouts"
        ),
    )
    parser.add_argument(
        "--terrain-slope-probability",
        type=float,
        default=0.30,
        help="fraction of parallel envs receiving a slope; the rest stay flat",
    )
    parser.add_argument(
        "--terrain-max-angle-deg",
        type=float,
        default=2.0,
        help="slope angle magnitude for the up/down terrain mix",
    )
    parser.add_argument(
        "--deploy-dr",
        action="store_true",
        help=(
            "continue an existing Student with deploy-style physics, "
            "calibration, latency and deadline randomization"
        ),
    )
    parser.add_argument(
        "--deploy-dr-strength",
        type=float,
        default=1.0,
        help=(
            "fraction of the train_ppo_deploy.py DR envelope; use "
            "0.25, 0.50 and 1.0 as a continuation curriculum"
        ),
    )
    parser.add_argument(
        "--minimum-closed-loop-turns",
        type=float,
        default=5.0,
        help="minimum net turns required for a closed-loop success",
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--memory-fraction", type=float, default=0.80)
    parser.add_argument(
        "--mujoco-gl",
        choices=("auto", "egl", "glfw", "osmesa", "disable"),
        default="disable",
    )
    raw_argv = sys.argv[1:] if argv is None else list(argv)

    def _flag_set(flag: str) -> bool:
        return any(tok == flag or tok.startswith(flag + "=") for tok in raw_argv)

    args = parser.parse_args(raw_argv)
    if args.deceleration_recipe:
        args.command_conditioned = True
        args.teacher_explicit_phase_observation = False
        args.random_cem_snapshots = True
        args.feedback_cem_teacher = True
        if not _flag_set("--forward-velocity-frame"):
            args.forward_velocity_frame = "heading"
        if not _flag_set("--command-interval-s"):
            args.command_interval_s = 2.5
        if args.terminate_lateral_drift_m is None:
            args.terminate_lateral_drift_m = 0.50
        if not _flag_set("--deceleration-command-probability"):
            args.deceleration_command_probability = 0.5
        if not _flag_set("--save-every"):
            args.save_every = 1000
    if args.steering_calibration is not None and not args.command_conditioned:
        parser.error("--steering-calibration requires --command-conditioned")
    if args.handoff_bank is not None:
        if not args.handoff_bank.is_file():
            parser.error(f"handoff bank does not exist: {args.handoff_bank}")
        if not args.command_conditioned or args.teacher_explicit_phase_observation:
            parser.error("--handoff-bank requires --command-conditioned and --no-teacher-explicit-phase-observation")
        if args.forward_velocity_frame != "heading":
            parser.error("--handoff-bank requires --forward-velocity-frame heading")
        if args.terrain_enabled:
            parser.error("--handoff-bank currently supports flat ground (terrain disabled)")
    if not math.isfinite(args.handoff_fraction) or not 0.0 < args.handoff_fraction < 1.0:
        parser.error("--handoff-fraction must be in (0, 1)")
    if args.snapshot_pool_size < 4:
        parser.error("--snapshot-pool-size must be >= 4")
    if not math.isfinite(args.deceleration_command_probability) or not 0.0 <= args.deceleration_command_probability <= 1.0:
        parser.error("--deceleration-command-probability must be in [0, 1]")
    if args.terminate_lateral_drift_m is not None and (not math.isfinite(args.terminate_lateral_drift_m) or args.terminate_lateral_drift_m <= 0.0):
        parser.error("--terminate-lateral-drift-m must be finite and positive")
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    if not math.isfinite(args.reference_trim_gain) or args.reference_trim_gain < 0.0:
        parser.error("--reference-trim-gain must be finite and nonnegative")
    for flag_name in ("reference_brake_deadband_m_s", "reference_accel_deadband_m_s"):
        val = getattr(args, flag_name)
        if not math.isfinite(val) or val < 0.0:
            parser.error(f"--{flag_name.replace('_', '-')} must be finite and nonnegative")
    if args.teacher_source is None:
        args.teacher_source = "privileged" if args.teacher is not None else "cem"
    if args.controller is None:
        args.controller = cem_controller_path_3d(args.geometry)
    if args.eval_only:
        if args.restore_student is None:
            parser.error("--eval-only requires --restore-student")
        if args.eval_seed is None:
            args.eval_seed = args.seed + 100_000
    for name in (
        "envs",
        "stats_steps",
        "train_steps",
        "dagger_steps",
        "eval_envs",
    ):
        if getattr(args, name) is None:
            setattr(args, name, PRESETS[args.preset][name])
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.episode_length < 1 or args.log_every < 1:
        parser.error("--episode-length and --log-every must be positive")
    if args.snapshot_pool_refresh_steps < 1 or args.snapshot_segment_steps < 1:
        parser.error("snapshot refresh and segment steps must be positive")
    if args.num_devices < 1 or args.envs % args.num_devices or args.eval_envs % args.num_devices:
        parser.error("--num-devices must be positive and divide --envs and --eval-envs")
    if args.num_devices > 1 and args.terrain_enabled:
        parser.error("multi-device distillation currently supports flat physics only")
    if args.num_devices > 1 and args.deploy_dr and args.handoff_bank is None:
        parser.error("multi-device distillation with --deploy-dr requires --handoff-bank")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite and positive")
    if (
        not math.isfinite(args.dagger_learning_rate)
        or args.dagger_learning_rate <= 0.0
    ):
        parser.error("--dagger-learning-rate must be finite and positive")
    for name in (
        "dagger_teacher_start_probability",
        "dagger_teacher_end_probability",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            parser.error(
                f"--{name.replace('_', '-')} must be between zero and one"
            )
    if (
        not math.isfinite(args.observation_noise_scale)
        or args.observation_noise_scale < 0.0
    ):
        parser.error("--observation-noise-scale must be finite and nonnegative")
    if (
        not math.isfinite(args.velocity_loss_weight)
        or args.velocity_loss_weight < 0.0
    ):
        parser.error("--velocity-loss-weight must be finite and nonnegative")
    if (
        not math.isfinite(args.terrain_slope_probability)
        or not 0.0 < args.terrain_slope_probability <= 1.0
    ):
        parser.error("--terrain-slope-probability must be in (0, 1]")
    if (
        not math.isfinite(args.terrain_max_angle_deg)
        or args.terrain_max_angle_deg <= 0.0
    ):
        parser.error("--terrain-max-angle-deg must be finite and positive")
    if (
        not math.isfinite(args.deploy_dr_strength)
        or not 0.0 <= args.deploy_dr_strength <= 1.0
    ):
        parser.error("--deploy-dr-strength must be between zero and one")
    if args.deploy_dr and args.restore_student is None:
        parser.error("--deploy-dr requires --restore-student")
    if (
        not math.isfinite(args.minimum_closed_loop_turns)
        or args.minimum_closed_loop_turns < 0.0
    ):
        parser.error(
            "--minimum-closed-loop-turns must be finite and nonnegative"
        )
    if args.teacher_source == "privileged" and (
            args.teacher is None or not args.teacher.is_file()):
        parser.error("--teacher-source privileged requires an existing teacher checkpoint")
    if args.teacher_source == "cem" and args.teacher is not None:
        parser.error("omit the positional teacher checkpoint when --teacher-source cem")
    for name in ("forward_command_min_m_s", "forward_command_max_m_s",
                 "turn_command_min_rad_s", "turn_command_max_rad_s", "command_interval_s"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.forward_command_min_m_s > args.forward_command_max_m_s:
        parser.error("forward command minimum must not exceed maximum")
    if args.turn_command_min_rad_s > args.turn_command_max_rad_s:
        parser.error("turn command minimum must not exceed maximum")
    if not 0 <= args.turn_command_straight_fraction <= 1:
        parser.error("--turn-command-straight-fraction must be in [0,1]")
    if args.random_cem_snapshots:
        if not args.command_conditioned:
            parser.error("--random-cem-snapshots requires --command-conditioned")
        if not (20 <= args.snapshot_warmup_min_steps <= args.snapshot_warmup_max_steps):
            parser.error("snapshot warmup must satisfy 20 <= min <= max")
        if args.snapshot_warmup_max_steps + args.snapshot_segment_steps > args.episode_length:
            parser.error("snapshot max warmup + segment steps must not exceed episode length")
        if args.handoff_bank is None:
            if args.command_interval_s < args.episode_length * 0.02:
                parser.error("random snapshot training currently requires commands fixed for the full episode")
            if args.deploy_dr or args.terrain_enabled or args.reset_pose != "compact":
                parser.error("random CEM snapshots without --handoff-bank require nominal flat compact-reset training")
        else:
            if args.snapshot_pool_size % args.num_devices:
                parser.error("--snapshot-pool-size must be divisible by --num-devices")
    if args.dagger_snapshot_sampling != "uniform":
        if not args.random_cem_snapshots or args.forward_command_min_m_s >= args.forward_command_max_m_s:
            parser.error("focused DAgger sampling requires random CEM snapshots and a nonzero speed range")
    if args.eval_snapshot_cache is not None and not args.random_cem_snapshots:
        parser.error("--eval-snapshot-cache requires --random-cem-snapshots")
    if args.record_rollout_episodes is not None:
        if not args.eval_only:
            parser.error("--record-rollout-episodes requires --eval-only")
        if any(i < 0 or i >= args.eval_envs for i in args.record_rollout_episodes):
            parser.error("recorded episode indices must be within eval-envs")
    if args.restore_student is not None and not args.restore_student.is_file():
        parser.error(
            f"student checkpoint does not exist: {args.restore_student}"
        )
    if not args.controller.is_file():
        parser.error(f"CEM controller does not exist: {args.controller}")
    if (
        args.out.exists()
        and any(args.out.iterdir())
        and not args.allow_existing_output
    ):
        parser.error(
            f"output directory is not empty: {args.out}; choose a new path"
        )
    return args


def student_controller_config(model, *, action_scales=CONTROLLER_ACTION_SCALES):
    """Build metadata consumed by export_rtneural and neural_controller."""

    import mujoco

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "compact")
    if key_id < 0:
        raise ValueError("missing compact keyframe")
    actuator_ids = []
    for joint_name in CONTROLLER_JOINT_NAMES_3D:
        actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{joint_name}_servo",
        )
        if actuator_id < 0:
            raise ValueError(f"missing actuator: {joint_name}_servo")
        actuator_ids.append(int(actuator_id))
    actuator_ids = np.asarray(actuator_ids, dtype=np.int32)
    compact = np.asarray(model.key_ctrl[key_id, actuator_ids])
    limits = np.asarray(model.actuator_ctrlrange[actuator_ids])
    kp = np.asarray(model.actuator_gainprm[actuator_ids, 0])
    kd = -np.asarray(model.actuator_biasprm[actuator_ids, 2])
    return {
        "use_imu": True,
        "control_orientation": False,
        "observation_history": ROLLING_DEPLOY_OBSERVATION_HISTORY_3D,
        "kp": float(np.median(kp)),
        "kd": float(np.median(kd)),
        "kps": [float(value) for value in kp],
        "kds": [float(value) for value in kd],
        "action_scale": [float(value) for value in action_scales],
        "default_joint_pos": [float(value) for value in compact],
        "joint_lower_limits": [float(value) for value in limits[:, 0]],
        "joint_upper_limits": [float(value) for value in limits[:, 1]],
    }


def _task(
    *,
    episode_length,
    direct_effective_action=False,
    geometry="rollingquad_2",
    lateral_drift_diagnostic_only=False,
    terrain_enabled=False,
    terrain_slope_angle_deg=0.0,
    explicit_phase_observation=True,
    args=None,
):
    profile_name = getattr(args, "physics_profile", None) or "cg20"
    task = physics_profile_3d(
        profile_name,
        Rolling3DConfig(
            geometry=geometry,
            self_collision_enabled=(
                geometry
                not in (
                    "rollingquad_2_abd10_no_self_collision",
                    "rollingquad_2_abd10_convex",
                )
            ),
            episode_length=episode_length,
            reset_joint_noise_rad=0.005,
            reset_velocity_noise=0.005,
            reset_root_velocity_noise=0.0,
            reset_pair_differential_scale=None,
            reset_axis_tilt_noise_rad=0.0,
            reference_phase_rate_scale=1.0,
            reference_action_scale=1.0,
            reference_ramp_start_scale=0.0,
            reference_ramp_duration_s=0.25,
            residual_pair_differential_scale=(
                None if direct_effective_action else 0.25
            ),
            terrain_enabled=terrain_enabled,
            terrain_slope_angle_deg=terrain_slope_angle_deg,
            # Phase feedback belongs only to the privileged teacher. The
            # deployable student still receives its independent 720-D history.
            explicit_phase_observation=explicit_phase_observation,
            direct_effective_action=direct_effective_action,
            lateral_drift_termination=(
                not lateral_drift_diagnostic_only
            ),
        ),
    )
    if args is not None and args.command_conditioned:
        task = replace(
            task,
            lateral_command_enabled=False,
            lateral_command_fixed=0.0,
            forward_command_enabled=True,
            forward_command_min_m_s=args.forward_command_min_m_s,
            forward_command_max_m_s=args.forward_command_max_m_s,
            forward_velocity_frame=getattr(args, "forward_velocity_frame", "world"),
            turn_command_enabled=True,
            turn_command_min_rad_s=args.turn_command_min_rad_s,
            turn_command_max_rad_s=args.turn_command_max_rad_s,
            turn_command_straight_fraction=args.turn_command_straight_fraction,
            turn_command_left_fraction=(1.0 - args.turn_command_straight_fraction) / 2.0,
            turn_command_right_fraction=(1.0 - args.turn_command_straight_fraction) / 2.0,
            turn_command_interval_s=args.command_interval_s,
            steering_calibration_path=(str(args.steering_calibration)
                if getattr(args, "steering_calibration", None) else None),
        )
    if args is not None and getattr(args, "terminate_lateral_drift_m", None) is not None:
        task = replace(task, terminate_lateral_drift_m=args.terminate_lateral_drift_m)
    if args is not None and getattr(args, "feedback_cem_teacher", False) and not direct_effective_action:
        task = replace(
            task,
            reference_speed_feedback_enabled=True,
            reference_speed_ema_tau_s=args.reference_speed_ema_tau_s,
            reference_brake_gain=args.reference_brake_gain,
            reference_accel_gain=args.reference_accel_gain,
            reference_trim_gain=getattr(args, "reference_trim_gain", 0.0),
            reference_brake_deadband_m_s=getattr(args, "reference_brake_deadband_m_s", 0.065),
            reference_accel_deadband_m_s=getattr(args, "reference_accel_deadband_m_s", 0.050),
            reference_min_brake_scale=args.reference_min_brake_scale,
            reference_yaw_feedback_gain=getattr(args, "reference_yaw_feedback_gain", 0.0),
        )
    return task


def main(argv=None):
    args = parse_args(argv)
    configure_cloud_runtime(
        memory_fraction=args.memory_fraction,
        preallocate=False,
        xla_triton=False,
        mujoco_gl=args.mujoco_gl,
        verbose=False,
    )

    import jax
    import jax.numpy as jp
    from brax.io import model as model_io
    from brax.envs.wrappers import training as brax_training_wrappers
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    import flax.linen as linen
    import optax

    from dillo_mjx.distillation_execution import BatchExecution, timed_stage
    execution = BatchExecution(args.num_devices)
    print(f"[devices] {execution.description}; global_envs={args.envs} "
          f"envs/device={args.envs // args.num_devices}", flush=True)

    from dillo_mjx.environment_3d import make_brax_env_3d
    from dillo_mjx.randomization_3d import (
        make_student_deploy_domain_randomization_fn_3d,
        make_terrain_randomization_fn_3d,
    )
    from dillo_mjx.terrain_3d import slope_terrain_config_from_task
    from scripts.export_rtneural import convert as convert_rtneural
    from dillo_mjx.ppo_networks import (
        _zero_centered_residual_network_factory,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    reference = load_cem_reference(
        args.controller,
        reference_weight=1.0,
        minimum_residual_gain=0.15,
    )
    teacher_task = with_stand_startup(
        _task(
            episode_length=args.episode_length,
            geometry=args.geometry,
            lateral_drift_diagnostic_only=(
                args.lateral_drift_diagnostic_only
            ),
            terrain_enabled=args.terrain_enabled,
            terrain_slope_angle_deg=0.0,
            explicit_phase_observation=(
                args.teacher_explicit_phase_observation
            ),
            args=args,
        ),
        args,
    )
    if args.random_cem_snapshots:
        print(
            "[startup] random mature rolling states generated by the CEM "
            f"teacher ({args.snapshot_warmup_min_steps}-"
            f"{args.snapshot_warmup_max_steps} warmup steps)",
            flush=True,
        )
    else:
        print(
            f"[startup] reset={teacher_task.reset_pose} "
            f"rolling_start={teacher_task.rolling_start_time_s:g}s",
            flush=True,
        )
    teacher_env = make_brax_env_3d(
        teacher_task,
        cem_reference=reference,
        seed=args.seed,
    )
    expected_teacher_observation_size = OBSERVATION_SIZE_3D + (
        PHASE_FEEDBACK_SIZE_3D
        if args.teacher_explicit_phase_observation
        else 0
    )
    if (
        teacher_env.observation_size != expected_teacher_observation_size
        or teacher_env.action_size != 8
    ):
        raise RuntimeError(
            "teacher contract mismatch: expected "
            f"obs={expected_teacher_observation_size} action=8, got "
            f"obs={teacher_env.observation_size} action={teacher_env.action_size}"
        )

    if args.teacher_source == "privileged":
        teacher_factory = _zero_centered_residual_network_factory(
            TEACHER_HIDDEN_LAYERS,
            "elu",
            TEACHER_INITIAL_STD,
            reflection_equivariant=False,
        )
        teacher_networks = teacher_factory(
            teacher_env.observation_size,
            teacher_env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
        )
        teacher_params = model_io.load_params(args.teacher)
        teacher_policy = ppo_networks.make_inference_fn(teacher_networks)(
            teacher_params, deterministic=True
        )
        teacher_policy_batch = jax.jit(
            jax.vmap(lambda observation, key: teacher_policy(observation, key)[0])
        )
        teacher_description = str(args.teacher.resolve())
    else:
        # In residual mode, zero policy action leaves the validated CEM
        # reference, speed lookup and steering prior fully in control.
        teacher_policy_batch = jax.jit(
            lambda observation, keys: jp.zeros((observation.shape[0], 8), dtype=observation.dtype)
        )
        teacher_description = "cem_reference_only"
    from dillo_mjx.distillation_eval_snapshots import evaluation_environment_seed
    eval_environment_seed = evaluation_environment_seed(
        args.seed, args.eval_seed, args.eval_environment_seed)
    if args.terrain_enabled:
        teacher_terrain_fn = make_terrain_randomization_fn_3d(
            slope_terrain_config_from_task(teacher_task),
            slope_probability=args.terrain_slope_probability,
            max_angle_deg=args.terrain_max_angle_deg,
        )
        teacher_train_keys = jax.random.split(
            jax.random.PRNGKey(args.seed + 10_000), args.envs
        )
        teacher_train_wrapper = brax_training_wrappers.DomainRandomizationVmapWrapper(
            teacher_env,
            lambda model: teacher_terrain_fn(model, teacher_train_keys),
        )
        reset_batch = jax.jit(teacher_train_wrapper.reset)
        step_batch = jax.jit(teacher_train_wrapper.step)
        teacher_eval_keys = jax.random.split(
            jax.random.PRNGKey(args.seed + 20_000), args.eval_envs
        )
        teacher_eval_wrapper = brax_training_wrappers.DomainRandomizationVmapWrapper(
            teacher_env,
            lambda model: teacher_terrain_fn(model, teacher_eval_keys),
        )
        eval_teacher_reset_batch = jax.jit(teacher_eval_wrapper.reset)
    else:
        reset_batch = execution.batch_jit(jax.vmap(teacher_env.reset))
        step_batch = execution.batch_jit(jax.vmap(teacher_env.step))
        eval_teacher_reset_batch = execution.batch_jit(jax.vmap(
            lambda key: teacher_env.reset(key, seed=eval_environment_seed)))

    controller_qpos_indices = []
    import mujoco

    for name in CONTROLLER_JOINT_NAMES_3D:
        joint_id = mujoco.mj_name2id(
            teacher_env.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise RuntimeError(f"missing deployment joint: {name}")
        controller_qpos_indices.append(
            int(teacher_env.mj_model.jnt_qposadr[joint_id])
        )
    controller_qpos_indices = jp.asarray(controller_qpos_indices)
    config = student_controller_config(teacher_env.mj_model)
    config["training_reset_pose"] = teacher_task.reset_pose
    config["startup_actions_provided_by"] = "student_network"
    config["command_order"] = ["vx_m_s", "vy_m_s", "yaw_rate_rad_s"]
    config["command_conditioned"] = args.command_conditioned
    config["forward_velocity_frame"] = teacher_task.forward_velocity_frame
    compact_position = jp.asarray(config["default_joint_pos"])
    frame_sigma = jp.concatenate(
        (
            jp.full((3,), 0.20),
            jp.full((3,), 0.05),
            jp.zeros((6,)),
            jp.full((12,), 0.01),
            jp.zeros((12,)),
        )
    )
    initial_history = initial_rolling_deploy_history_3d(jp)
    zero_encoder_bias = jp.zeros(
        (args.envs, ROLLING_CONTROLLER_ACTION_SIZE_3D)
    )

    def deployment_observation(
        state,
        history,
        previous_controller_action,
        encoder_bias,
        noise_key,
        noise_scale,
    ):
        data = state.pipeline_state
        rotation = data.xmat[:, teacher_env.torso_body_id].reshape((-1, 3, 3))
        rotation_t = jp.swapaxes(rotation, -1, -2)
        angular_world = data.cvel[:, teacher_env.torso_body_id, :3]
        angular_body = jp.einsum("bij,bj->bi", rotation_t, angular_world)
        gravity_world = jp.broadcast_to(
            jp.asarray((0.0, 0.0, -1.0)), angular_body.shape
        )
        projected_gravity = jp.einsum(
            "bij,bj->bi", rotation_t, gravity_world
        )
        joint_offset = (
            data.qpos[:, controller_qpos_indices] - compact_position
            + encoder_bias
        )
        frame = rolling_deploy_frame_3d(
            jp,
            angular_velocity_body=angular_body,
            projected_gravity=projected_gravity,
            joint_position_offset=joint_offset,
            last_action=previous_controller_action,
            command=jp.stack(
                (state.info["forward_velocity_command"],
                 state.info["lateral_velocity_command"],
                 state.info["yaw_rate_command"]),
                axis=-1,
            ) if args.command_conditioned else None,
        )
        if noise_scale > 0.0:
            frame = frame + noise_scale * frame_sigma * jax.random.normal(
                noise_key, frame.shape
            )
        return push_rolling_deploy_frame_3d(jp, history, frame)

    deployment_observation = jax.jit(
        deployment_observation, static_argnums=(5,)
    )

    class StudentPolicy(linen.Module):
        hidden_layers: tuple[int, ...]

        @linen.compact
        def __call__(self, observation):
            value = observation
            for index, width in enumerate(self.hidden_layers):
                value = linen.Dense(width, name=f"hidden_{index}")(value)
                value = linen.elu(value)
            latent = value
            action = linen.Dense(
                ROLLING_CONTROLLER_ACTION_SIZE_3D,
                name="location",
            )(latent)
            action = jp.tanh(action) * jp.asarray(
                ROLLING_CONTROLLER_ACTION_MASK_3D
            )
            # Auxiliary privileged-state estimator head: reconstructs the
            # world-frame base linear velocity from the shared history encoder.
            velocity = linen.Dense(3, name="velocity_estimator")(latent)
            return action, velocity

    student = StudentPolicy(tuple(args.hidden_layers))
    rng = jax.random.PRNGKey(args.seed)
    restored_student_checkpoint = (
        model_io.load_params(args.restore_student)
        if args.restore_student is not None
        else None
    )

    snapshot_reset_cache = {}

    def plain_reset_rollout(rng_key, batch_size, *, evaluation=False):
        reset_keys = jax.random.split(rng_key, batch_size)
        state = (eval_teacher_reset_batch if evaluation else reset_batch)(reset_keys)
        history = jp.broadcast_to(
            initial_history, (batch_size, ROLLING_DEPLOY_OBSERVATION_SIZE_3D)
        )
        previous_controller_action = jp.zeros(
            (batch_size, ROLLING_CONTROLLER_ACTION_SIZE_3D)
        )
        return state, history, previous_controller_action

    def make_snapshot_reset(batch_size, *, evaluation=False):
        @execution.batch_jit
        def snapshot_reset(rng_key):
            rng_key, reset_key, warmup_key = jax.random.split(rng_key, 3)
            state, history, previous_action = plain_reset_rollout(reset_key, batch_size, evaluation=evaluation)
            warmup_steps = jax.random.randint(
                warmup_key, (batch_size,), args.snapshot_warmup_min_steps,
                args.snapshot_warmup_max_steps + 1,
            )

            def choose(mask, new_value, old_value):
                shaped = jp.reshape(mask, mask.shape + (1,) * (new_value.ndim - mask.ndim))
                return jp.where(shaped, new_value, old_value)

            def warmup(carry, index):
                current, current_history, current_previous, lane_failed = carry
                step_key = jax.random.fold_in(rng_key, index)
                policy_key, noise_key = jax.random.split(step_key)
                candidate_history = deployment_observation(
                    current, current_history, current_previous,
                    jp.zeros((batch_size, ROLLING_CONTROLLER_ACTION_SIZE_3D)),
                    noise_key, 0.0,
                )
                residual = teacher_policy_batch(
                    current.obs, jax.random.split(policy_key, batch_size)
                )
                candidate = step_batch(current, residual)
                candidate_previous = effective_action_to_controller_action_3d(
                    jp, candidate.info["last_action"]
                )
                step_failed = candidate.done >= 0.5
                next_failed = lane_failed | ((index < warmup_steps) & step_failed)
                take = (index < warmup_steps) & (~step_failed) & (~lane_failed)
                current = jax.tree_util.tree_map(
                    lambda new, old: choose(take, new, old), candidate, current
                )
                current_history = choose(take, candidate_history, current_history)
                current_previous = choose(take, candidate_previous, current_previous)
                return (current, current_history, current_previous, next_failed), None

            (final_state, final_history, final_previous, lane_failed), _ = jax.lax.scan(
                warmup,
                (
                    state,
                    history,
                    previous_action,
                    jp.zeros((batch_size,), dtype=bool),
                ),
                jp.arange(args.snapshot_warmup_max_steps),
            )
            valid = ~lane_failed
            fallback_index = jp.argmax(valid)
            safe_indices = jp.where(
                jp.any(valid),
                jp.where(valid, jp.arange(batch_size), fallback_index),
                jp.arange(batch_size),
            )
            return jax.tree_util.tree_map(
                lambda value: value[safe_indices],
                (final_state, final_history, final_previous),
            )

        return snapshot_reset

    def reset_rollout(rng_key, batch_size, *, evaluation=False):
        if not args.random_cem_snapshots:
            return plain_reset_rollout(rng_key, batch_size, evaluation=evaluation)
        cache_key = (batch_size, evaluation)
        if cache_key not in snapshot_reset_cache:
            snapshot_reset_cache[cache_key] = make_snapshot_reset(batch_size, evaluation=evaluation)
        with timed_stage(f"CEM snapshots batch={batch_size}"):
            result = snapshot_reset_cache[cache_key](rng_key)
            jax.block_until_ready(result)
        return result

    rng, reset_key = jax.random.split(rng)
    if restored_student_checkpoint is None:
        state, history, previous_controller_action = reset_rollout(
            reset_key, args.envs
        )
    observation_sum = jp.zeros((ROLLING_DEPLOY_OBSERVATION_SIZE_3D,))
    observation_square_sum = jp.zeros_like(observation_sum)
    observation_count = 0

    print(
        "[distillation contract]\n"
        f"  teacher={teacher_description} "
        f"obs={teacher_env.observation_size} residual_action=8\n"
        f"  student_obs=36x20={ROLLING_DEPLOY_OBSERVATION_SIZE_3D} "
        "student_action=12 effective_motor_command\n"
        f"  simulation=50Hz hardware={HARDWARE_POLICY_FREQUENCY_HZ_3D:g}Hz\n"
        f"  stats_steps={args.stats_steps} bc_steps={args.train_steps} "
        f"dagger_steps={args.dagger_steps} "
        f"envs={args.envs}\n"
        f"  command=[vx,vy,yaw_rate] conditioned={args.command_conditioned} "
        f"vx=[{args.forward_command_min_m_s:g},{args.forward_command_max_m_s:g}]m/s "
        f"yaw=0/{args.turn_command_min_rad_s:g}..{args.turn_command_max_rad_s:g}rad/s\n"
        f"  random_cem_snapshots={args.random_cem_snapshots} "
        f"warmup={args.snapshot_warmup_min_steps}..{args.snapshot_warmup_max_steps} steps",
        flush=True,
    )

    stats_steps_to_run = (
        0 if restored_student_checkpoint is not None else args.stats_steps
    )
    for step in range(stats_steps_to_run):
        rng, policy_key, noise_key = jax.random.split(rng, 3)
        policy_keys = jax.random.split(policy_key, args.envs)
        history = deployment_observation(
            state,
            history,
            previous_controller_action,
            zero_encoder_bias,
            noise_key,
            args.observation_noise_scale,
        )
        active_mask = (state.done < 0.5).astype(jp.float32)
        observation_sum += jp.sum(history * active_mask[:, None], axis=0)
        observation_square_sum += jp.sum(
            jp.square(history) * active_mask[:, None], axis=0
        )
        observation_count += jp.sum(active_mask)
        teacher_action = teacher_policy_batch(state.obs, policy_keys)
        state = step_batch(state, teacher_action)
        previous_controller_action = effective_action_to_controller_action_3d(
            jp, state.info["last_action"]
        )
        reset_interval = args.snapshot_segment_steps if args.random_cem_snapshots else args.episode_length
        if (step + 1) % reset_interval == 0:
            rng, reset_key = jax.random.split(rng)
            state, history, previous_controller_action = reset_rollout(
                reset_key, args.envs
            )

    if restored_student_checkpoint is None:
        observation_mean = observation_sum / observation_count
        observation_variance = jp.maximum(
            observation_square_sum / observation_count
            - jp.square(observation_mean),
            1e-6,
        )
        observation_std = jp.sqrt(observation_variance)
    else:
        restored_normalizer = restored_student_checkpoint[0]
        observation_mean = jp.asarray(restored_normalizer["mean"])
        observation_std = jp.asarray(restored_normalizer["std"])
        if (
            observation_mean.shape
            != (ROLLING_DEPLOY_OBSERVATION_SIZE_3D,)
            or observation_std.shape
            != (ROLLING_DEPLOY_OBSERVATION_SIZE_3D,)
        ):
            raise RuntimeError(
                "restored student normalizer must contain 720-value mean/std"
            )
        print(
            "[restore student]\n"
            f"  checkpoint={args.restore_student.resolve()}\n"
            "  skipping observation statistics and behavior cloning",
            flush=True,
        )
    rng, init_key, reset_key = jax.random.split(rng, 3)
    student_params = (
        student.init(
            init_key,
            jp.zeros((1, ROLLING_DEPLOY_OBSERVATION_SIZE_3D)),
        )
        if restored_student_checkpoint is None
        else restored_student_checkpoint[1]
    )
    # model_io restores arrays as NumPy values, whereas freshly initialized
    # Flax parameters are JAX arrays.  Normalize both paths before using JAX's
    # indexed-update API and before initializing the DAgger optimizer.
    student_params = jax.tree_util.tree_map(jp.asarray, student_params)

    # The C++ controller writes raw network output back into the last-action
    # observation even when action_scale is zero.  Projecting the final layer
    # therefore matters: it keeps the exported RTNeural model's four locked
    # abduction outputs exactly zero, not merely close to zero on teacher data.
    from flax.core import FrozenDict, freeze, unfreeze

    params_were_frozen = isinstance(student_params, FrozenDict)
    mutable_student_params = unfreeze(student_params)
    if (
        "location" not in mutable_student_params["params"]
        and "hidden_3" in mutable_student_params["params"]
    ):
        mutable_student_params["params"]["location"] = mutable_student_params[
            "params"
        ].pop("hidden_3")
    location_params = mutable_student_params["params"]["location"]
    locked_indices = jp.asarray((0, 3, 6, 9))
    location_params["kernel"] = location_params["kernel"].at[
        :, locked_indices
    ].set(0.0)
    location_params["bias"] = location_params["bias"].at[
        locked_indices
    ].set(0.0)
    student_params = (
        freeze(mutable_student_params)
        if params_were_frozen
        else mutable_student_params
    )
    velocity_estimator_available = (
        not args.eval_only or "velocity_estimator" in student_params["params"]
    )
    if "velocity_estimator" not in student_params["params"]:
        # Backward compatibility: student checkpoints saved before the
        # auxiliary velocity head was introduced have no "velocity_estimator"
        # layer.  Merge in a freshly initialized head so the shared-encoder
        # module can still be applied; its supervision is gated by
        # --velocity-loss-weight and the head is stripped again before export.
        fresh_head = student.init(
            jax.random.PRNGKey(args.seed + 999_983),
            jp.zeros((1, ROLLING_DEPLOY_OBSERVATION_SIZE_3D)),
        )["params"]["velocity_estimator"]
        mutable_student_params = unfreeze(student_params)
        mutable_student_params["params"]["velocity_estimator"] = fresh_head
        student_params = (
            freeze(mutable_student_params)
            if isinstance(student_params, FrozenDict)
            else mutable_student_params
        )
        print(
            "[restore student] checkpoint predates the velocity estimator; "
            "initialized a fresh auxiliary head",
            flush=True,
        )
    velocity_loss_weight = float(args.velocity_loss_weight)
    student_params = jax.device_put(student_params, execution.replicated)
    observation_mean = jax.device_put(observation_mean, execution.replicated)
    observation_std = jax.device_put(observation_std, execution.replicated)

    def make_train_step(current_optimizer):
        @functools.partial(
            execution.jax.jit,
            in_shardings=(
                execution.replicated,
                execution.replicated,
                execution.batch,
                execution.batch,
                execution.batch,
                execution.batch,
            ),
            out_shardings=(execution.replicated,) * 4,
        )
        def train_step(
            params, opt_state, observation, target, velocity_target, sample_mask
        ):
            normalized = (observation - observation_mean) / observation_std
            weight = sample_mask.astype(jp.float32)
            weight_sum = jp.maximum(jp.sum(weight), 1.0)

            def loss_fn(current_params):
                prediction, velocity_estimate = student.apply(
                    current_params, normalized
                )
                # The four abduction outputs are structurally locked at zero.
                # Report and optimize only the eight controlled hip/knee
                # channels so the BC/DAgger diagnostics are not diluted.
                error = controller_action_to_effective_action_3d(
                    jp, prediction - target
                )
                per_sample_action_mse = jp.mean(jp.square(error), axis=-1)
                action_mse = jp.sum(per_sample_action_mse * weight) / weight_sum
                velocity_error = velocity_estimate - velocity_target
                per_sample_velocity_mse = jp.mean(
                    jp.square(velocity_error), axis=-1
                )
                velocity_mse = (
                    jp.sum(per_sample_velocity_mse * weight) / weight_sum
                )
                loss = action_mse + velocity_loss_weight * velocity_mse
                masked_abs = jp.abs(error) * weight[:, None]
                return loss, (
                    jp.sqrt(action_mse),
                    jp.max(masked_abs),
                    jp.sqrt(velocity_mse),
                )

            (loss, diagnostics), gradients = jax.value_and_grad(
                loss_fn, has_aux=True
            )(params)
            updates, next_opt_state = current_optimizer.update(
                gradients, opt_state, params
            )
            next_params = optax.apply_updates(params, updates)
            return next_params, next_opt_state, loss, diagnostics

        return train_step

    optimizer = optax.adam(args.learning_rate)
    optimizer_state = optimizer.init(student_params)
    train_step = make_train_step(optimizer)

    if restored_student_checkpoint is None:
        state, history, previous_controller_action = reset_rollout(
            reset_key, args.envs
        )
    loss_history = []
    bc_steps_to_run = (
        0 if restored_student_checkpoint is not None else args.train_steps
    )
    for step in range(bc_steps_to_run):
        rng, policy_key, noise_key = jax.random.split(rng, 3)
        policy_keys = jax.random.split(policy_key, args.envs)
        history = deployment_observation(
            state,
            history,
            previous_controller_action,
            zero_encoder_bias,
            noise_key,
            args.observation_noise_scale,
        )
        teacher_action = teacher_policy_batch(state.obs, policy_keys)
        next_state = step_batch(state, teacher_action)
        target = effective_action_to_controller_action_3d(
            jp, next_state.info["last_action"]
        )
        velocity_target = privileged_base_velocity_3d(state.obs)
        sample_mask = (state.done < 0.5) & (
            next_state.metrics["failure_nonfinite"] < 0.5
        )
        (
            student_params,
            optimizer_state,
            loss,
            diagnostics,
        ) = train_step(
            student_params,
            optimizer_state,
            history,
            target,
            velocity_target,
            sample_mask,
        )
        state = next_state
        previous_controller_action = target
        reset_interval = args.snapshot_segment_steps if args.random_cem_snapshots else args.episode_length
        if (step + 1) % reset_interval == 0:
            rng, reset_key = jax.random.split(rng)
            state, history, previous_controller_action = reset_rollout(
                reset_key, args.envs
            )
        if step == 0 or (step + 1) % args.log_every == 0:
            record = {
                "stage": "behavior_cloning",
                "step": step + 1,
                "loss": float(loss),
                "action_rmse": float(diagnostics[0]),
                "action_max_abs": float(diagnostics[1]),
                "velocity_rmse": float(diagnostics[2]),
            }
            loss_history.append(record)
            print(
                f"[student {step + 1:>6}/{args.train_steps}] "
                f"loss={record['loss']:.6g} "
                f"rmse={record['action_rmse']:.5f} "
                f"max={record['action_max_abs']:.5f} "
                f"vel_rmse={record['velocity_rmse']:.4f}",
                flush=True,
            )

    # Run the distilled policy without the CEM teacher.  The environment's
    # direct mode interprets the eight hip/knee channels as the complete
    # normalized motor command, exactly matching the supervised target.
    direct_task = _task(
        episode_length=args.episode_length,
        direct_effective_action=True,
        geometry=args.geometry,
        lateral_drift_diagnostic_only=(
            args.lateral_drift_diagnostic_only
        ),
        terrain_enabled=args.terrain_enabled,
        terrain_slope_angle_deg=0.0,
        explicit_phase_observation=args.teacher_explicit_phase_observation,
        args=args,
    )
    direct_task = with_stand_startup(direct_task, args)
    direct_env = make_brax_env_3d(
        direct_task,
        cem_reference=reference,
        seed=args.seed + 50_000,
    )
    if direct_env.observation_size != teacher_env.observation_size:
        raise RuntimeError(
            "DAgger contract mismatch: direct states must retain the "
            f"teacher's {teacher_env.observation_size}-D observation, got "
            f"{direct_env.observation_size}"
        )
    deploy_dr_settings = (
        RollingStudentDeployDomainRandomization().scaled(
            args.deploy_dr_strength
        )
        if args.deploy_dr
        else None
    )
    if deploy_dr_settings is not None:
        print(
            "[deploy DR]\n"
            f"  strength={args.deploy_dr_strength:g} "
            f"friction={deploy_dr_settings.sliding_friction} "
            f"torso_mass={deploy_dr_settings.torso_mass_scale} "
            f"leg_mass={deploy_dr_settings.leg_mass_scale}\n"
            f"  inertia={deploy_dr_settings.inertia_scale} "
            f"kp={deploy_dr_settings.motor_kp_scale} "
            f"kd={deploy_dr_settings.motor_kd_scale} "
            f"torque={deploy_dr_settings.motor_torque_scale}\n"
            f"  latency={deploy_dr_settings.action_latency_probabilities} "
            "for 0/20/40ms; "
            f"deadline_miss="
            f"{deploy_dr_settings.control_deadline_miss_probability:.1%} "
            f"motor_zero=±{deploy_dr_settings.motor_zero_bias_rad:.4f}rad "
            f"encoder=±{deploy_dr_settings.encoder_fixed_bias_rad:.4f}rad",
            flush=True,
        )

    def batched_direct_environment(env, batch_size, model_seed):
        """Create nominal vmap or per-environment randomized MJX calls."""

        if not args.terrain_enabled and deploy_dr_settings is None:
            return (
                None,
                execution.batch_jit(jax.vmap(env.reset)),
                execution.batch_jit(jax.vmap(env.step)),
            )

        terrain_fn = (
            make_terrain_randomization_fn_3d(
                slope_terrain_config_from_task(direct_task),
                slope_probability=args.terrain_slope_probability,
                max_angle_deg=args.terrain_max_angle_deg,
            )
            if args.terrain_enabled
            else None
        )
        deploy_fn = (
            make_student_deploy_domain_randomization_fn_3d(
                deploy_dr_settings,
                torso_body_id=env.torso_body_id,
            )
            if deploy_dr_settings is not None
            else None
        )
        model_keys = jax.random.split(
            jax.random.PRNGKey(model_seed), batch_size
        )

        def combined_randomization_fn(model):
            if terrain_fn is not None and deploy_fn is not None:
                terrain_model, _ = terrain_fn(model, model_keys)
                deploy_keys = jax.vmap(
                    lambda key: jax.random.fold_in(key, 0xD100)
                )(model_keys)
                deploy_model, deploy_in_axes = deploy_fn(model, deploy_keys)
                return (
                    deploy_model.tree_replace(
                        {"hfield_data": terrain_model.hfield_data}
                    ),
                    deploy_in_axes.tree_replace({"hfield_data": 0}),
                )
            if terrain_fn is not None:
                return terrain_fn(model, model_keys)
            return deploy_fn(model, model_keys)

        wrapper = brax_training_wrappers.DomainRandomizationVmapWrapper(
            env,
            combined_randomization_fn,
        )
        if len(execution.devices) > 1:
            def _shard_sys_leaf(leaf, axis):
                if axis == 0 and getattr(leaf, "ndim", 0) >= 1 and leaf.shape[0] == batch_size:
                    return jax.device_put(leaf, execution.batch)
                return jax.device_put(leaf, execution.replicated)

            wrapper._sys_v = jax.tree_util.tree_map(
                _shard_sys_leaf, wrapper._sys_v, wrapper._in_axes
            )
            return (
                wrapper,
                execution.batch_jit(wrapper.reset),
                execution.batch_jit(wrapper.step),
            )
        return wrapper, jax.jit(wrapper.reset), jax.jit(wrapper.step)

    (
        direct_train_wrapper,
        direct_reset_batch,
        direct_step_raw_batch,
    ) = batched_direct_environment(
        direct_env, args.envs, args.seed + 60_000
    )

    def make_active_batch_step(raw_step):
        @execution.batch_jit
        def step_if_active(state, action, active):
            candidate = raw_step(state, action)

            def choose(current, next_value):
                mask = jp.reshape(
                    active,
                    active.shape + (1,) * (next_value.ndim - active.ndim),
                )
                return jp.where(mask, next_value, current)

            return jax.tree_util.tree_map(choose, state, candidate)

        return step_if_active

    student_apply_batch = jax.jit(
        lambda params, observation: student.apply(
            params,
            (observation - observation_mean) / observation_std,
        )
    )

    def student_policy_batch(params, observation):
        return student_apply_batch(params, observation)[0]

    def student_velocity_batch(params, observation):
        return student_apply_batch(params, observation)[1]

    def make_episode_randomization(batch_size):
        if deploy_dr_settings is None:
            @jax.jit
            def attach_nominal(state, key):
                del key
                return state

            @jax.jit
            def transport_nominal(state, action, key):
                del key
                return state, action, jp.zeros((), dtype=jp.float32)

            return attach_nominal, transport_nominal

        probabilities = jp.asarray(
            deploy_dr_settings.action_latency_probabilities
        )

        @execution.batch_jit
        def attach_randomization(state, key, previous_controller_action=None):
            latency_key, motor_key, encoder_key = jax.random.split(key, 3)
            applied0 = (
                jp.zeros((batch_size, ROLLING_CONTROLLER_ACTION_SIZE_3D))
                if previous_controller_action is None
                else previous_controller_action
            )
            queue0 = jp.broadcast_to(
                applied0[:, None, :],
                (batch_size, 3, ROLLING_CONTROLLER_ACTION_SIZE_3D),
            )
            info = {
                **state.info,
                "deploy_action_queue": queue0,
                "deploy_applied_action": applied0,
                "deploy_latency_steps": jax.random.choice(
                    latency_key,
                    3,
                    shape=(batch_size,),
                    p=probabilities,
                ),
                "motor_zero_bias_ctrl": jax.random.uniform(
                    motor_key,
                    (batch_size, ROLLING_CONTROLLER_ACTION_SIZE_3D),
                    minval=-deploy_dr_settings.motor_zero_bias_rad,
                    maxval=deploy_dr_settings.motor_zero_bias_rad,
                ),
                "encoder_bias": jax.random.uniform(
                    encoder_key,
                    (batch_size, ROLLING_CONTROLLER_ACTION_SIZE_3D),
                    minval=-deploy_dr_settings.encoder_fixed_bias_rad,
                    maxval=deploy_dr_settings.encoder_fixed_bias_rad,
                ),
            }
            return state.replace(info=info)

        @jax.jit
        def transport_randomized(state, action, key):
            queue = jp.concatenate(
                (action[:, None, :], state.info["deploy_action_queue"][:, :-1]),
                axis=1,
            )
            delayed = jp.take_along_axis(
                queue,
                state.info["deploy_latency_steps"][:, None, None],
                axis=1,
            )[:, 0, :]
            deadline_missed = jax.random.uniform(
                key, (batch_size,)
            ) < deploy_dr_settings.control_deadline_miss_probability
            applied = jp.where(
                deadline_missed[:, None],
                state.info["deploy_applied_action"],
                delayed,
            )
            info = {
                **state.info,
                "deploy_action_queue": queue,
                "deploy_applied_action": applied,
            }
            return (
                state.replace(info=info),
                applied,
                jp.mean(deadline_missed.astype(jp.float32)),
            )

        return attach_randomization, transport_randomized

    attach_train_episode_randomization, transport_train_action = (
        make_episode_randomization(args.envs)
    )

    train_mixed_pool = None
    eval_mixed_pool = None
    sample_train_mixed_batch = None
    sample_eval_mixed_batch = None
    if args.handoff_bank is not None:
        from dillo_mjx.environment_3d import (
            forward_command_to_target_scale_3d,
            steering_prior_3d,
        )
        from dillo_mjx.environment_rolling_student_dr_3d import (
            make_rolling_student_dr_env_3d,
        )
        from dillo_mjx.rolling_student_snapshot_pool import (
            append_handoff_pool,
            build_cem_snapshot_pool,
            build_handoff_snapshot_pool,
        )
        from dillo_mjx.steering_calibration import calibrated_steering_prior
        from mujoco import mjx

        pool_teacher_task = replace(
            teacher_task,
            reference_speed_feedback_enabled=False,
            turn_command_interval_s=max(
                teacher_task.turn_command_interval_s,
                args.episode_length * 0.02,
            ),
        )
        pool_teacher_env = make_brax_env_3d(
            pool_teacher_task, cem_reference=reference, seed=args.seed
        )
        obs_helper = make_rolling_student_dr_env_3d(
            direct_env,
            RollingStudentDeployDomainRandomization().scaled(0.0),
            student_anchor_policy=lambda o: jp.zeros((8,), dtype=jp.float32),
            student_anchor_weight=0.0,
            observation_noise_scale=0.0,
            command_conditioned=True,
        )
        pool_warmup_min = max(100, args.snapshot_warmup_min_steps)
        pool_warmup_max = max(pool_warmup_min, args.snapshot_warmup_max_steps)

        def _build_mixed_pool(mature_count, *, seed_offset, evaluation):
            mature_p, _ = build_cem_snapshot_pool(
                pool_teacher_env,
                obs_helper,
                count=mature_count,
                seed=args.seed + seed_offset,
                min_steps=pool_warmup_min,
                max_steps=pool_warmup_max,
                num_devices=args.num_devices,
            )
            n_handoff = max(
                1,
                round(
                    mature_p[1].shape[0]
                    * args.handoff_fraction
                    / (1.0 - args.handoff_fraction)
                ),
            )
            n_handoff = (
                (n_handoff + args.num_devices - 1) // args.num_devices
            ) * args.num_devices
            handoff_p, _ = build_handoff_snapshot_pool(
                direct_env,
                args.handoff_bank,
                count=n_handoff,
                seed=args.seed + seed_offset + 20_000,
                evaluation=evaluation,
                num_devices=args.num_devices,
            )
            merged = append_handoff_pool(mature_p, handoff_p)
            return jax.device_put(
                jax.tree_util.tree_map(jp.asarray, merged),
                execution.replicated,
            )

        if not args.eval_only:
            train_mixed_pool = _build_mixed_pool(
                args.snapshot_pool_size, seed_offset=30_000, evaluation=False
            )
        eval_pool_count = (
            (max(args.eval_envs, 128) + args.num_devices - 1) // args.num_devices
        ) * args.num_devices
        eval_mixed_pool = _build_mixed_pool(
            eval_pool_count, seed_offset=40_000, evaluation=True
        )

        def _make_mixed_sampler(pool, batch_size, env_wrapper, raw_env):
            pool_size = int(pool[1].shape[0])
            n_seg = raw_env.num_command_segments
            v_min = float(raw_env.config.forward_command_min_m_s)
            v_max = float(raw_env.config.forward_command_max_m_s)
            decel_prob = float(args.deceleration_command_probability)
            straight_limit = float(raw_env.config.turn_command_straight_fraction)
            left_limit = straight_limit + float(raw_env.config.turn_command_left_fraction)
            yaw_min = float(raw_env.config.turn_command_min_rad_s)
            yaw_max = float(raw_env.config.turn_command_max_rad_s)
            steering_table = getattr(raw_env, "steering_table", None)

            def _resample_one(key, data_i, psi0):
                k_fwd, k_dflag, k_dval, k_tuni, k_tmag = jax.random.split(key, 5)
                v_seq = jax.random.uniform(
                    k_fwd, shape=(n_seg,), minval=v_min, maxval=v_max
                )
                if decel_prob > 0.0:
                    if raw_env.config.forward_velocity_frame == "heading":
                        v0_phys = data_i.qvel[0] * jp.cos(psi0) + data_i.qvel[1] * jp.sin(psi0)
                    else:
                        v0_phys = data_i.qvel[0]
                    decel_active = jax.random.uniform(k_dflag) < decel_prob
                    decel_hi = jp.maximum(v_min, jp.minimum(v0_phys - 0.15, v_max))
                    v_decel = jax.random.uniform(
                        k_dval, shape=(), minval=v_min, maxval=decel_hi
                    )
                    v_seq = v_seq.at[0].set(
                        jp.where(decel_active, v_decel, v_seq[0])
                    )
                t_uni = jax.random.uniform(k_tuni, shape=(n_seg,))
                t_mag = jax.random.uniform(
                    k_tmag, shape=(n_seg,), minval=yaw_min, maxval=yaw_max
                )
                y_seq = jp.where(
                    t_uni < straight_limit,
                    0.0,
                    jp.where(t_uni < left_limit, t_mag, -t_mag),
                )
                s_seq = forward_command_to_target_scale_3d(jp, v_seq)
                if steering_table is not None:
                    p_seq = calibrated_steering_prior(jp, steering_table, v_seq, y_seq)
                else:
                    p_seq = steering_prior_3d(
                        jp, y_seq, raw_env.config.turn_command_k_turn,
                        raw_env.config.turn_command_prior_clip,
                    )
                return v_seq, y_seq, s_seq, p_seq

            def sample_batch(rng_key):
                idx_key, cmd_key = jax.random.split(rng_key)
                indices = jax.random.randint(idx_key, (batch_size,), 0, pool_size)
                state_b, hist_b, prev_b = jax.tree_util.tree_map(
                    lambda value: jp.take(value, indices, axis=0), pool
                )
                data_in = state_b.pipeline_state.replace(
                    qacc_warmstart=jp.zeros_like(
                        state_b.pipeline_state.qacc_warmstart
                    )
                )
                if env_wrapper is not None:
                    data_b = jax.vmap(
                        lambda sys_i, d: mjx.forward(sys_i, d),
                        in_axes=(env_wrapper._in_axes, 0),
                    )(env_wrapper._sys_v, data_in)
                else:
                    data_b = jax.vmap(
                        lambda d: mjx.forward(raw_env.sys, d)
                    )(data_in)
                cmd_keys = jax.random.split(cmd_key, batch_size)
                v_seq_b, y_seq_b, s_seq_b, p_seq_b = jax.vmap(_resample_one)(
                    cmd_keys, data_b, state_b.info["initial_rolling_axis_heading"]
                )
                v0 = v_seq_b[:, 0]
                y0 = y_seq_b[:, 0]
                contacts_b = jax.vmap(raw_env._contact_metrics)(data_b)
                info_b = {
                    **state_b.info,
                    "step_count": jp.zeros_like(state_b.info["step_count"]),
                    "v_cmd_sequence": v_seq_b,
                    "yaw_cmd_sequence": y_seq_b,
                    "scale_sequence": s_seq_b,
                    "prior_sequence": p_seq_b,
                    "forward_velocity_command": v0,
                    "yaw_rate_command": y0,
                    "forward_command_scale": s_seq_b[:, 0],
                    "previous_same_side_foot_contact": (
                        contacts_b["same_side_foot_count"] > 0
                    ),
                }

                def _obs_one(d, c, inf):
                    psi0 = inf["initial_rolling_axis_heading"]
                    drift = (
                        -(d.qpos[0] - inf["initial_root_x"]) * jp.sin(psi0)
                        + (d.qpos[1] - inf["initial_root_y"]) * jp.cos(psi0)
                        if raw_env.config.forward_velocity_frame == "heading"
                        else d.qpos[1] - inf["initial_root_y"]
                    )
                    return jp.nan_to_num(
                        raw_env._observation(
                            d,
                            inf["last_action"],
                            c,
                            axis_tilt=raw_env._rolling_axis_tilt(
                                d, inf["yaw_rate_command"]
                            ),
                            reference_action_value=inf["last_reference_action"],
                            oscillator_phase=inf["oscillator_phase"],
                            rolling_phase=inf["rolling_phase"],
                            action_ramp=jp.asarray(1.0, dtype=jp.float32),
                            lateral_drift=drift,
                            lateral_velocity_command=inf[
                                "lateral_velocity_command"
                            ],
                            forward_velocity_command=inf[
                                "forward_velocity_command"
                            ],
                            yaw_rate_command=inf["yaw_rate_command"],
                            rolling_axis_heading_rate=inf[
                                "rolling_axis_heading_rate"
                            ],
                        )
                    )

                obs_b = jax.vmap(_obs_one)(data_b, contacts_b, info_b)
                hist_frames = hist_b.reshape((batch_size, ROLLING_DEPLOY_OBSERVATION_HISTORY_3D, 36))
                hist_frames = hist_frames.at[:, :, 6].set(v0[:, None])
                hist_frames = hist_frames.at[:, :, 7].set(0.0)
                hist_frames = hist_frames.at[:, :, 8].set(y0[:, None])
                hist_b = hist_frames.reshape((batch_size, ROLLING_DEPLOY_OBSERVATION_SIZE_3D))
                state_b = state_b.replace(
                    pipeline_state=data_b,
                    obs=obs_b,
                    reward=jp.zeros_like(state_b.reward),
                    done=jp.zeros_like(state_b.done),
                    metrics=jax.tree_util.tree_map(jp.zeros_like, state_b.metrics),
                    info=info_b,
                )
                return state_b, hist_b, prev_b

            return execution.batch_jit(sample_batch)

        if train_mixed_pool is not None:
            sample_train_mixed_batch = _make_mixed_sampler(
                train_mixed_pool, args.envs, direct_train_wrapper, direct_env
            )

    dagger_sampling_history = []

    @execution.batch_jit
    def gather_dagger_snapshots(pool, indices):
        return jax.tree_util.tree_map(lambda value: value[indices], pool)

    def reset_dagger_rollout(key):
        pool = reset_rollout(key, args.envs)
        if args.dagger_snapshot_sampling == "uniform":
            if args.random_cem_snapshots:
                state_u, hist_u, prev_u = pool
                state_u = state_u.replace(info={
                    **state_u.info,
                    "step_count": jp.zeros_like(state_u.info["step_count"]),
                })
                return state_u, hist_u, prev_u
            return pool
        from dillo_mjx.distillation_curriculum import low_speed_snapshot_indices
        # Only command vectors cross to the host. Gather the entire paired
        # state/history/action tree on device using the same indices.
        indices, sampling = low_speed_snapshot_indices(
            jax.device_get(pool[0].info["forward_velocity_command"]),
            jax.device_get(pool[0].info["yaw_rate_command"]),
            speed_min=args.forward_command_min_m_s,
            speed_max=args.forward_command_max_m_s,
            straight_fraction=args.turn_command_straight_fraction,
            seed=np.asarray(jax.device_get(jax.random.fold_in(key, 9271)), dtype=np.uint32),
        )
        reset_state, reset_history, reset_previous = gather_dagger_snapshots(pool, jp.asarray(indices))
        reset_state = reset_state.replace(info={
            **reset_state.info,
            "step_count": jp.zeros_like(reset_state.info["step_count"]),
        })
        dagger_sampling_history.append(sampling)
        print(f"[DAgger sampling] low/medium/high=60/20/20; "
              f"unique={sampling['unique_snapshots']}/{args.envs}; "
              f"takeover horizon={args.episode_length * direct_task.control_timestep:.2f}s", flush=True)
        return reset_state, reset_history, reset_previous

    from dillo_mjx.distillation_execution import make_reset_finished_rollouts
    reset_finished_rollouts = make_reset_finished_rollouts()

    if not args.eval_only:
        # Preserve the expensive BC result even if DAgger is interrupted.
        model_io.save_params(args.out / "student_params_before_dagger", (
            {"mean": np.asarray(observation_mean), "std": np.asarray(observation_std)},
            jax.tree_util.tree_map(np.asarray, student_params), {},
        ))
        print(f"[saved before DAgger] {args.out / 'student_params_before_dagger'}", flush=True)

    # Online DAgger: visit states under the current student (with a decaying
    # amount of expert intervention), ask the privileged teacher for the
    # complete effective command at those exact states, and update the student
    # on that label before moving on.  This attacks the covariate shift that
    # ordinary teacher-forced behavior cloning cannot see.
    if not args.eval_only:
        dagger_optimizer = optax.adam(args.dagger_learning_rate)
        dagger_optimizer_state = dagger_optimizer.init(student_params)
        dagger_train_step = make_train_step(dagger_optimizer)
        rng, dagger_reset_key, dagger_episode_key = jax.random.split(rng, 3)
        if sample_train_mixed_batch is not None:
            dagger_reset_state, dagger_reset_history, dagger_reset_previous = sample_train_mixed_batch(dagger_reset_key)
        else:
            dagger_reset_state, dagger_reset_history, dagger_reset_previous = reset_dagger_rollout(dagger_reset_key)
        dagger_state = attach_train_episode_randomization(
            dagger_reset_state, dagger_episode_key, dagger_reset_previous
        ) if deploy_dr_settings is not None else attach_train_episode_randomization(
            dagger_reset_state, dagger_episode_key
        )
        if deploy_dr_settings is not None and sample_train_mixed_batch is not None:
            hist_frames = dagger_reset_history.reshape(
                (args.envs, ROLLING_DEPLOY_OBSERVATION_HISTORY_3D, 36)
            )
            hist_frames = hist_frames.at[:, :, 12:24].add(
                dagger_state.info["encoder_bias"][:, None, :]
            )
            dagger_reset_history = hist_frames.reshape(
                (args.envs, ROLLING_DEPLOY_OBSERVATION_SIZE_3D)
            )
        dagger_history = dagger_reset_history
        dagger_previous_controller_action = dagger_reset_previous
    dagger_loss_history = []
    if args.eval_only:
        print("[evaluation only] BC=0 DAgger=0; no checkpoint updates", flush=True)
    else:
        print(
            "[DAgger]\n"
            f"  steps={args.dagger_steps} lr={args.dagger_learning_rate:g} "
            "teacher_intervention="
            f"{args.dagger_teacher_start_probability:.1%}->"
            f"{args.dagger_teacher_end_probability:.1%}\n"
            f"  deploy_dr={args.deploy_dr} "
            f"strength={args.deploy_dr_strength:g}", flush=True,
        )

    @jax.jit
    def dagger_update(student_params, dagger_optimizer_state, dagger_state,
                      dagger_history, dagger_previous_controller_action, rng,
                      step, reset_pool):
        (
            rng,
            policy_key,
            noise_key,
            mixture_key,
            transport_key,
            reset_key,
            reset_episode_key,
        ) = (
            jax.random.split(rng, 7)
        )
        policy_keys = jax.random.split(policy_key, args.envs)
        dagger_history = deployment_observation(
            dagger_state,
            dagger_history,
            dagger_previous_controller_action,
            dagger_state.info.get(
                "encoder_bias", zero_encoder_bias
            ),
            noise_key,
            args.observation_noise_scale,
        )
        student_controller_action = student_policy_batch(
            student_params, dagger_history
        )

        # teacher_env and direct_env share the same MJX/state/info structure.
        # teacher_env.step is evaluated on a copy solely to recover the full
        # CEM+residual action; its next physics state is never used by DAgger.
        teacher_residual_action = teacher_policy_batch(
            dagger_state.obs, policy_keys
        )
        teacher_label_state = step_batch(
            dagger_state, teacher_residual_action
        )
        teacher_controller_action = (
            effective_action_to_controller_action_3d(
                jp, teacher_label_state.info["last_action"]
            )
        )
        velocity_target = privileged_base_velocity_3d(dagger_state.obs)
        sample_mask = (dagger_state.done < 0.5) & (
            teacher_label_state.metrics["failure_nonfinite"] < 0.5
        )
        (
            student_params,
            dagger_optimizer_state,
            loss,
            diagnostics,
        ) = dagger_train_step(
            student_params,
            dagger_optimizer_state,
            dagger_history,
            teacher_controller_action,
            velocity_target,
            sample_mask,
        )

        teacher_probability = dagger_teacher_probability(
            step,
            args.dagger_steps,
            args.dagger_teacher_start_probability,
            args.dagger_teacher_end_probability,
        )
        use_teacher = jax.random.bernoulli(
            mixture_key,
            teacher_probability,
            (args.envs,),
        )
        behavior_controller_action = jp.where(
            use_teacher[:, None],
            teacher_controller_action,
            student_controller_action,
        )
        (
            dagger_state,
            applied_controller_action,
            deadline_miss_rate,
        ) = transport_train_action(
            dagger_state, behavior_controller_action, transport_key
        )
        behavior_effective_action = controller_action_to_effective_action_3d(
            jp, applied_controller_action
        )
        dagger_state = direct_step_raw_batch(
            dagger_state, behavior_effective_action
        )
        dagger_previous_controller_action = behavior_controller_action

        if sample_train_mixed_batch is not None:
            reset_state, reset_history, reset_previous = sample_train_mixed_batch(
                reset_key
            )
        elif args.random_cem_snapshots:
            slot_indices = jax.random.randint(
                reset_key, (args.envs,), 0, args.envs
            )
            reset_state, reset_history, reset_previous = jax.tree_util.tree_map(
                lambda value: value[slot_indices], reset_pool
            )
        else:
            reset_keys = jax.random.split(reset_key, args.envs)
            reset_state = direct_reset_batch(reset_keys)
            reset_history = jp.broadcast_to(initial_history, dagger_history.shape)
            reset_previous = jp.zeros_like(dagger_previous_controller_action)
        if deploy_dr_settings is not None:
            reset_state = attach_train_episode_randomization(
                reset_state, reset_episode_key, reset_previous
            )
            if sample_train_mixed_batch is not None:
                hist_frames = reset_history.reshape(
                    (args.envs, ROLLING_DEPLOY_OBSERVATION_HISTORY_3D, 36)
                )
                hist_frames = hist_frames.at[:, :, 12:24].add(
                    reset_state.info["encoder_bias"][:, None, :]
                )
                reset_history = hist_frames.reshape(
                    (args.envs, ROLLING_DEPLOY_OBSERVATION_SIZE_3D)
                )
        else:
            reset_state = attach_train_episode_randomization(
                reset_state, reset_episode_key
            )
        (
            dagger_state,
            dagger_history,
            dagger_previous_controller_action,
            reset_rate,
        ) = reset_finished_rollouts(
            dagger_state,
            reset_state,
            dagger_history,
            dagger_previous_controller_action,
            reset_history,
            reset_previous,
        )

        return (student_params, dagger_optimizer_state, dagger_state,
                dagger_history, dagger_previous_controller_action, rng,
                loss, diagnostics, jp.mean(use_teacher), deadline_miss_rate,
                reset_rate)

    # A complete update is compiled together: teacher-label dead physics can
    # be eliminated and all reset decisions stay on device. Snapshots remain
    # paired with their observation history and previous controller action.
    reset_pool = None
    if not args.eval_only and args.random_cem_snapshots and sample_train_mixed_batch is None:
        reset_pool = (dagger_reset_state, dagger_reset_history, dagger_reset_previous)
    dagger_started = time.perf_counter()
    last_log_time = dagger_started
    last_log_step = 0
    with timed_stage("DAgger training") if not args.eval_only else nullcontext():
        for step in range(0 if args.eval_only else args.dagger_steps):
            if (args.random_cem_snapshots and sample_train_mixed_batch is None and step > 0
                    and step % args.snapshot_pool_refresh_steps == 0):
                rng, pool_key = jax.random.split(rng)
                reset_pool = reset_dagger_rollout(pool_key)
            with timed_stage("DAgger first update / JIT") if step == 0 else nullcontext():
                (student_params, dagger_optimizer_state, dagger_state,
                 dagger_history, dagger_previous_controller_action, rng,
                 loss, diagnostics, teacher_fraction, deadline_miss_rate,
                 reset_rate) = dagger_update(
                    student_params, dagger_optimizer_state, dagger_state,
                    dagger_history, dagger_previous_controller_action, rng,
                    jp.asarray(step, dtype=jp.int32), reset_pool,
                )
                if step == 0:
                    jax.block_until_ready((student_params, dagger_state))
            teacher_probability = dagger_teacher_probability(
                step, args.dagger_steps, args.dagger_teacher_start_probability,
                args.dagger_teacher_end_probability,
            )

            if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.dagger_steps:
                jax.block_until_ready((student_params, dagger_state))
                now = time.perf_counter()
                updates_per_second = (step + 1 - last_log_step) / max(now - last_log_time, 1e-9)
                last_log_time, last_log_step = now, step + 1
                record = {
                    "elapsed_s": now - dagger_started,
                    "updates_per_second": updates_per_second,
                    "env_steps_per_second": args.envs * updates_per_second,
                    "stage": "dagger",
                    "step": step + 1,
                    "loss": float(loss),
                    "action_rmse": float(diagnostics[0]),
                    "action_max_abs": float(diagnostics[1]),
                    "velocity_rmse": float(diagnostics[2]),
                    "teacher_probability": float(teacher_probability),
                    "teacher_fraction": float(teacher_fraction),
                    "deadline_miss_rate": float(deadline_miss_rate),
                    "reset_rate": float(reset_rate),
                }
                dagger_loss_history.append(record)
                loss_history.append(record)
                print(
                    f"[dagger {step + 1:>6}/{args.dagger_steps}] "
                    f"loss={record['loss']:.6g} "
                    f"rmse={record['action_rmse']:.5f} "
                    f"max={record['action_max_abs']:.5f} "
                    f"vel_rmse={record['velocity_rmse']:.4f} "
                    f"expert={record['teacher_fraction']:.1%} "
                    f"miss={record['deadline_miss_rate']:.1%} "
                    f"reset={record['reset_rate']:.1%} "
                    f"updates/s={updates_per_second:.2f} "
                    f"env_steps/s={record['env_steps_per_second']:.0f}",
                    flush=True,
                )
            if args.save_every > 0 and ((step + 1) % args.save_every == 0 or step + 1 == args.dagger_steps):
                ckpt_dir = args.out / "checkpoints" / f"dagger_{step + 1:06d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_deploy_params = action_only_student_params(student_params)
                model_io.save_params(
                    ckpt_dir / "student_params",
                    (
                        {
                            "mean": np.asarray(observation_mean),
                            "std": np.asarray(observation_std),
                        },
                        jax.tree_util.tree_map(np.asarray, ckpt_deploy_params),
                        {},
                    ),
                )
                print(f"[saved checkpoint] {ckpt_dir / 'student_params'}", flush=True)

    direct_eval_env = make_brax_env_3d(
        direct_task,
        cem_reference=reference,
        seed=eval_environment_seed + 70_000,
    )
    (
        direct_eval_wrapper,
        direct_eval_reset_batch,
        direct_eval_step_raw_batch,
    ) = batched_direct_environment(
        direct_eval_env,
        args.eval_envs,
        args.eval_seed if args.eval_seed is not None else args.seed + 80_000,
    )
    direct_eval_step_batch = make_active_batch_step(
        direct_eval_step_raw_batch
    )
    attach_eval_episode_randomization, transport_eval_action = (
        make_episode_randomization(args.eval_envs)
    )
    rng, eval_reset_key = jax.random.split(rng)
    if args.eval_seed is not None:
        eval_reset_key = jax.random.PRNGKey(args.eval_seed)
    eval_reset_key, eval_episode_key = jax.random.split(eval_reset_key)
    eval_reset_keys = jax.random.split(eval_reset_key, args.eval_envs)
    eval_snapshot_manifest = None
    if eval_mixed_pool is not None:
        sample_eval_mixed_batch = _make_mixed_sampler(
            eval_mixed_pool, args.eval_envs, direct_eval_wrapper, direct_eval_env
        )
        eval_base_state, eval_history, eval_previous_controller_action = sample_eval_mixed_batch(
            eval_reset_key
        )
    elif args.random_cem_snapshots:
        cache = args.eval_snapshot_cache
        if cache is not None:
            import hashlib
            from dillo_mjx.distillation_eval_snapshots import load_snapshot_arrays, save_snapshot_arrays
            cache_contract = {
                "teacher_task": asdict(teacher_task), "envs": args.eval_envs,
                "environment_seed": eval_environment_seed,
                "reset_key": np.asarray(jax.device_get(eval_reset_key)).tolist(),
                "warmup_min": args.snapshot_warmup_min_steps,
                "warmup_max": args.snapshot_warmup_max_steps,
                "controller_sha256": hashlib.sha256(args.controller.read_bytes()).hexdigest(),
                "calibration_sha256": (hashlib.sha256(args.steering_calibration.read_bytes()).hexdigest()
                                       if args.steering_calibration else None),
                "model_xml_sha256": hashlib.sha256(teacher_env.model_path.read_bytes()).hexdigest(),
                "environment_code_sha256": hashlib.sha256(
                    (Path(__file__).resolve().parents[1] / "dillo_mjx/environment_3d.py").read_bytes()).hexdigest(),
            }
            # Normalize dataclass tuples and paths to their JSON representation.
            cache_contract = json.loads(json.dumps(cache_contract))
        if cache is not None and cache.is_file():
            # The reset template supplies only pytree structure, shapes and dtypes;
            # all numerical leaves are replaced by the saved mature rolling pool.
            template = plain_reset_rollout(eval_reset_key, args.eval_envs, evaluation=True)
            pairs, definition = jax.tree_util.tree_flatten_with_path(template)
            paths = [jax.tree_util.keystr(path) for path, _ in pairs]
            arrays, eval_snapshot_manifest = load_snapshot_arrays(
                cache, [value for _, value in pairs], paths, cache_contract)
            pool = jax.tree_util.tree_unflatten(definition, [jp.asarray(a) for a in arrays])
            pool = jax.tree_util.tree_map(lambda a: jax.device_put(a, execution.batch), pool)
            print(f"[evaluation snapshots] loaded {cache}; teacher warmup reused", flush=True)
        else:
            pool = reset_rollout(eval_reset_key, args.eval_envs, evaluation=True)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                pairs, _ = jax.tree_util.tree_flatten_with_path(pool)
                paths = [jax.tree_util.keystr(path) for path, _ in pairs]
                eval_snapshot_manifest = save_snapshot_arrays(
                    cache, jax.device_get([value for _, value in pairs]), paths, cache_contract)
                print(f"[evaluation snapshots] saved {cache}", flush=True)
        eval_base_state, eval_history, eval_previous_controller_action = pool
        if eval_snapshot_manifest is not None:
            print(f"[evaluation snapshots] sha256={eval_snapshot_manifest['initial_state_sha256']}", flush=True)
    else:
        eval_base_state = direct_eval_reset_batch(eval_reset_keys)
        eval_history = jp.broadcast_to(
            initial_history,
            (args.eval_envs, ROLLING_DEPLOY_OBSERVATION_SIZE_3D),
        )
        eval_previous_controller_action = jp.zeros(
            (args.eval_envs, ROLLING_CONTROLLER_ACTION_SIZE_3D)
        )
    eval_warmup_steps = eval_base_state.info["step_count"]
    if args.random_cem_snapshots:
        # Start the student's timeout budget at takeover, not at the beginning
        # of teacher warmup. Keep physics time, oscillator phase, histories and
        # progress potentials intact: rewinding those would change the state
        # being evaluated. Snapshot mode requires commands fixed for an entire
        # episode, so restarting this counter cannot change the command segment.
        eval_base_state = eval_base_state.replace(info={
            **eval_base_state.info,
            "step_count": jp.zeros_like(eval_warmup_steps),
        })
    print(
        f"[evaluation] student horizon={args.episode_length} steps "
        f"({args.episode_length * direct_task.control_timestep:.2f}s) after takeover; "
        "teacher warmup excluded; failures terminate early",
        flush=True,
    )
    eval_state = attach_eval_episode_randomization(
        eval_base_state, eval_episode_key, eval_previous_controller_action
    ) if deploy_dr_settings is not None else attach_eval_episode_randomization(
        eval_base_state, eval_episode_key
    )
    if deploy_dr_settings is not None and eval_mixed_pool is not None:
        eval_hist_frames = eval_history.reshape(
            (args.eval_envs, ROLLING_DEPLOY_OBSERVATION_HISTORY_3D, 36)
        )
        eval_hist_frames = eval_hist_frames.at[:, :, 12:24].add(
            eval_state.info["encoder_bias"][:, None, :]
        )
        eval_history = eval_hist_frames.reshape(
            (args.eval_envs, ROLLING_DEPLOY_OBSERVATION_SIZE_3D)
        )
    eval_active = jp.ones((args.eval_envs,), dtype=jp.bool_)
    eval_failed = jp.zeros_like(eval_active)
    eval_non_lateral_failed = jp.zeros_like(eval_active)
    eval_steps = jp.zeros((args.eval_envs,), dtype=jp.int32)
    eval_roll_progress = jp.zeros((args.eval_envs,))
    eval_failure_flags = {
        name: jp.zeros_like(eval_active)
        for name in EVALUATION_FAILURE_METRICS
    }
    abduction_square_sum = jp.asarray(0.0)
    abduction_sample_count = jp.asarray(0, dtype=jp.int32)
    abduction_max_abs = jp.asarray(0.0)
    abduction_indices = jp.asarray((0, 3, 6, 9))
    eval_deadline_miss_sum = jp.asarray(0.0)
    velocity_error_square_sum = jp.asarray(0.0)
    velocity_error_sample_count = jp.asarray(0, dtype=jp.int32)
    forward_tracking_abs_sum = jp.asarray(0.0)
    yaw_tracking_abs_sum = jp.asarray(0.0)
    tracking_sample_count = jp.asarray(0, dtype=jp.int32)
    eval_forward_commands = jp.asarray(eval_state.info["forward_velocity_command"])
    eval_yaw_commands = jp.asarray(eval_state.info["yaw_rate_command"])
    eval_forward_error_per_episode = jp.zeros((args.eval_envs,))
    eval_yaw_error_per_episode = jp.zeros((args.eval_envs,))
    eval_command_changed = jp.zeros((args.eval_envs,), dtype=jp.bool_)
    diagnostic_frames = []
    rollout_indices = jp.asarray(args.record_rollout_episodes or [], dtype=jp.int32)
    render_frames = []

    def capture_render_frame(state):
        metrics = ("forward_velocity_m_s", "rolling_axis_heading_rate_rad_s", "axis_tilt_rad",
                   "lateral_drift_m", *EVALUATION_FAILURE_METRICS)
        return jax.device_get({
            "qpos": state.pipeline_state.qpos[rollout_indices],
            "qvel": state.pipeline_state.qvel[rollout_indices],
            "reward": state.reward[rollout_indices],
            **{name: state.metrics[name][rollout_indices] for name in metrics},
        })

    if args.record_rollout_episodes:
        render_frames.append(capture_render_frame(eval_state))
    # Training length and training seed must not select evaluation noise or labels.
    if args.eval_seed is not None:
        rng = jax.random.fold_in(jax.random.PRNGKey(args.eval_seed), 81001)
    diagnostic_rng = jax.random.PRNGKey(eval_environment_seed + 200_000)

    @jax.jit
    def diagnostic_frame(before, after, active, student_action, teacher_action, label_valid, turns):
        def state_values(state):
            data = state.pipeline_state
            rotation = data.xmat[:, direct_env.torso_body_id].reshape((-1, 3, 3))
            return lateral_state_features_3d(
                jp, data.qpos, data.qvel, rotation, state.info["initial_root_y"]
            )

        return {
            "time_s": before.pipeline_state.time,
            "next_time_s": after.pipeline_state.time,
            "active": active,
            **state_values(before),
            **{f"next_{name}": value for name, value in state_values(after).items()},
            "student_action": student_action,
            "teacher_action": teacher_action,
            "teacher_label_valid": label_valid,
            "turns": turns,
            "failed": after.metrics["failed"] > 0.5,
            "lateral_failed": after.metrics["failure_lateral_drift"] > 0.5,
        }

    if args.record_diagnostics:
        print(
            "[lateral diagnostics] teacher queries only; no interventions. "
            "Recording active transitions including termination.", flush=True,
        )

    for eval_step in range(args.episode_length):
        # Nominal acceptance remains noise-free.  A deploy-DR evaluation uses
        # the same observation corruption that the continuation stage sees.
        rng, eval_noise_key, eval_transport_key = jax.random.split(rng, 3)
        eval_encoder_bias = eval_state.info.get(
            "encoder_bias",
            jp.zeros(
                (args.eval_envs, ROLLING_CONTROLLER_ACTION_SIZE_3D)
            ),
        )
        eval_history = deployment_observation(
            eval_state,
            eval_history,
            eval_previous_controller_action,
            eval_encoder_bias,
            eval_noise_key,
            args.observation_noise_scale if args.deploy_dr else 0.0,
        )
        controller_action = student_policy_batch(
            student_params, eval_history
        )
        velocity_estimate = student_velocity_batch(
            student_params, eval_history
        )
        velocity_error = jp.where(
            eval_active[:, None],
            velocity_estimate - privileged_base_velocity_3d(eval_state.obs),
            0.0,
        )
        velocity_error_square_sum += jp.sum(jp.square(velocity_error))
        velocity_error_sample_count += 3 * jp.sum(
            eval_active.astype(jp.int32)
        )
        abduction_action = jp.take(
            controller_action, abduction_indices, axis=-1
        )
        active_abduction = jp.where(
            eval_active[:, None], abduction_action, 0.0
        )
        abduction_square_sum += jp.sum(jp.square(active_abduction))
        abduction_sample_count += 4 * jp.sum(eval_active.astype(jp.int32))
        abduction_max_abs = jp.maximum(
            abduction_max_abs,
            jp.max(jp.abs(active_abduction)),
        )
        raw_effective_action = controller_action_to_effective_action_3d(
            jp, controller_action
        )
        if args.record_diagnostics:
            diagnostic_rng, label_key = jax.random.split(diagnostic_rng)
            label_keys = jax.random.split(label_key, args.eval_envs)
            label_residual = teacher_policy_batch(eval_state.obs, label_keys)
            # Query a copy of the same PRE-step student state, exactly as in
            # DAgger. Never feed the resulting physics state into the rollout.
            label_state = step_batch(eval_state, label_residual)
            label_action = label_state.info["last_action"]
            label_valid = label_state.metrics["failure_nonfinite"] < 0.5
        was_active = eval_active
        (
            eval_state,
            eval_applied_controller_action,
            eval_deadline_miss_rate,
        ) = transport_eval_action(
            eval_state, controller_action, eval_transport_key
        )
        eval_deadline_miss_sum += eval_deadline_miss_rate
        applied_effective_action = controller_action_to_effective_action_3d(
            jp, eval_applied_controller_action
        )
        next_eval_state = direct_eval_step_batch(
            eval_state, applied_effective_action, was_active
        )
        if args.record_rollout_episodes:
            render_frames.append(capture_render_frame(next_eval_state))
        eval_roll_progress += jp.where(
            was_active,
            next_eval_state.metrics["roll_progress_rad"],
            0.0,
        )
        forward_tracking_abs_sum += jp.sum(jp.where(
            was_active, next_eval_state.metrics["forward_velocity_error_abs_m_s"], 0.0
        ))
        yaw_tracking_abs_sum += jp.sum(jp.where(
            was_active, next_eval_state.metrics["yaw_rate_error_abs_rad_s"], 0.0
        ))
        tracking_sample_count += jp.sum(was_active.astype(jp.int32))
        eval_forward_error_per_episode += jp.where(
            was_active, next_eval_state.metrics["forward_velocity_error_abs_m_s"], 0.0
        )
        eval_yaw_error_per_episode += jp.where(
            was_active, next_eval_state.metrics["yaw_rate_error_abs_rad_s"], 0.0
        )
        eval_command_changed |= was_active & (
            (jp.abs(next_eval_state.info["forward_velocity_command"] - eval_forward_commands) > 1e-6)
            | (jp.abs(next_eval_state.info["yaw_rate_command"] - eval_yaw_commands) > 1e-6)
        )
        if args.record_diagnostics:
            diagnostic_frames.append(jax.device_get(diagnostic_frame(
                eval_state, next_eval_state, was_active, raw_effective_action,
                label_action, label_valid, eval_roll_progress / (2.0 * math.pi),
            )))
        eval_steps += was_active.astype(jp.int32)
        failed_now = (
            next_eval_state.metrics["failed"] > 0.5
        ) & was_active
        non_lateral_failed_now = (
            next_eval_state.metrics["failed_non_lateral"] > 0.5
        ) & was_active
        eval_failed = eval_failed | failed_now
        eval_non_lateral_failed = (
            eval_non_lateral_failed | non_lateral_failed_now
        )
        for name in EVALUATION_FAILURE_METRICS:
            eval_failure_flags[name] = eval_failure_flags[name] | (
                (next_eval_state.metrics[name] > 0.5) & was_active
            )
        eval_active = was_active & (next_eval_state.done < 0.5)
        eval_state = next_eval_state
        eval_previous_controller_action = jp.where(
            was_active[:, None],
            controller_action,
            eval_previous_controller_action,
        )
        if (
            eval_step == 0 or (eval_step + 1) % args.log_every == 0
            or eval_step + 1 == args.episode_length
        ):
            print(
                f"[evaluation {eval_step + 1}/{args.episode_length}] "
                f"active_after_step={int(jp.sum(eval_active))}/{args.eval_envs}",
                flush=True,
            )

    eval_turns = np.asarray(
        jax.device_get(eval_roll_progress / (2.0 * math.pi))
    )
    eval_failed_np = np.asarray(jax.device_get(eval_failed))
    eval_non_lateral_failed_np = np.asarray(
        jax.device_get(eval_non_lateral_failed)
    )
    eval_lateral_failed_np = np.asarray(
        jax.device_get(eval_failure_flags["failure_lateral_drift"])
    )
    eval_strict_failed_np = (
        eval_non_lateral_failed_np | eval_lateral_failed_np
    )
    failure_rates = {
        name: float(
            np.mean(np.asarray(jax.device_get(flags), dtype=np.float64))
        )
        for name, flags in eval_failure_flags.items()
    }
    movement_success = (
        (~eval_failed_np)
        & (eval_turns >= args.minimum_closed_loop_turns)
    )
    non_lateral_movement_success = (
        (~eval_non_lateral_failed_np)
        & (eval_turns >= args.minimum_closed_loop_turns)
    )
    strict_movement_success = (
        (~eval_strict_failed_np)
        & (eval_turns >= args.minimum_closed_loop_turns)
    )
    closed_loop_evaluation = {
        "episodes": args.eval_envs,
        "episode_length": args.episode_length,
        "duration_s": args.episode_length * direct_task.control_timestep,
        "duration_basis": "student_control_after_takeover_excluding_teacher_warmup",
        "teacher_warmup_steps_per_episode": np.asarray(jax.device_get(eval_warmup_steps)).tolist(),
        "student_steps_per_episode": np.asarray(jax.device_get(eval_steps)).tolist(),
        "student_duration_s_per_episode": (
            np.asarray(jax.device_get(eval_steps)) * direct_task.control_timestep
        ).tolist(),
        "full_horizon_rate": float(jp.mean((eval_steps == args.episode_length).astype(jp.float32))),
        "deploy_dr": args.deploy_dr,
        "deploy_dr_strength": args.deploy_dr_strength if args.deploy_dr else 0.0,
        "observation_noise_scale": (
            args.observation_noise_scale if args.deploy_dr else 0.0
        ),
        "mean_deadline_miss_rate": float(
            eval_deadline_miss_sum / args.episode_length
        ),
        "minimum_success_turns": args.minimum_closed_loop_turns,
        "failure_free_rate": float(1.0 - np.mean(eval_failed_np)),
        "success_rate": float(np.mean(movement_success)),
        "strict_failure_free_rate": float(
            1.0 - np.mean(eval_strict_failed_np)
        ),
        "strict_success_rate": float(np.mean(strict_movement_success)),
        "non_lateral_failure_free_rate": float(
            1.0 - np.mean(eval_non_lateral_failed_np)
        ),
        "non_lateral_success_rate": float(
            np.mean(non_lateral_movement_success)
        ),
        "mean_turns": float(np.mean(eval_turns)),
        "median_turns": float(np.median(eval_turns)),
        "minimum_turns": float(np.min(eval_turns)),
        "maximum_turns": float(np.max(eval_turns)),
        "mean_episode_steps": float(
            np.mean(np.asarray(jax.device_get(eval_steps)))
        ),
        "forward_command_min_m_s": float(jp.min(eval_forward_commands)),
        "forward_command_max_m_s": float(jp.max(eval_forward_commands)),
        "yaw_command_min_rad_s": float(jp.min(eval_yaw_commands)),
        "yaw_command_max_rad_s": float(jp.max(eval_yaw_commands)),
        "mean_forward_tracking_abs_error_m_s": float(
            forward_tracking_abs_sum / jp.maximum(tracking_sample_count, 1)
        ),
        "mean_yaw_tracking_abs_error_rad_s": float(
            yaw_tracking_abs_sum / jp.maximum(tracking_sample_count, 1)
        ),
        "abduction_output_rms": float(
            jp.sqrt(
                abduction_square_sum
                / jp.maximum(abduction_sample_count, 1)
            )
        ),
        "abduction_output_max_abs": float(abduction_max_abs),
        "velocity_estimator_available": velocity_estimator_available,
        "velocity_estimation_rmse": float(
            jp.sqrt(
                velocity_error_square_sum
                / jp.maximum(velocity_error_sample_count, 1)
            )
        ) if velocity_estimator_available else None,
        "failure_rates": failure_rates,
    }
    velocity_rmse_text = (
        f"{closed_loop_evaluation['velocity_estimation_rmse']:.4f} m/s"
        if velocity_estimator_available else "unavailable (action-only checkpoint)"
    )
    print(
        "[student closed loop]\n"
        f"  student_horizon={closed_loop_evaluation['duration_s']:.2f}s "
        f"full_horizon={closed_loop_evaluation['full_horizon_rate']:.1%} "
        f"mean_student_duration={float(jp.mean(eval_steps)) * direct_task.control_timestep:.2f}s\n"
        f"  success={closed_loop_evaluation['success_rate']:.1%} "
        "strict_success="
        f"{closed_loop_evaluation['strict_success_rate']:.1%} "
        "non_lateral_success="
        f"{closed_loop_evaluation['non_lateral_success_rate']:.1%} "
        f"failure_free={closed_loop_evaluation['failure_free_rate']:.1%} "
        f"turns_mean={closed_loop_evaluation['mean_turns']:.3f} "
        f"turns_min={closed_loop_evaluation['minimum_turns']:.3f} "
        f"velocity_rmse={velocity_rmse_text}\n"
        f"  vx_abs_error={closed_loop_evaluation['mean_forward_tracking_abs_error_m_s']:.4f}m/s "
        f"yaw_abs_error={closed_loop_evaluation['mean_yaw_tracking_abs_error_rad_s']:.4f}rad/s\n"
        f"  abduction_rms="
        f"{closed_loop_evaluation['abduction_output_rms']:.6f} "
        f"abduction_max="
        f"{closed_loop_evaluation['abduction_output_max_abs']:.6f}",
        flush=True,
    )

    from dillo_mjx.distillation_evaluation import save_command_evaluation
    command_evaluation = save_command_evaluation(
        args.out,
        forward_commands=np.asarray(jax.device_get(eval_forward_commands)),
        yaw_commands=np.asarray(jax.device_get(eval_yaw_commands)),
        command_changed=np.asarray(jax.device_get(eval_command_changed)),
        steps=np.asarray(jax.device_get(eval_steps)),
        warmup_steps=np.asarray(jax.device_get(eval_warmup_steps)),
        turns=eval_turns,
        forward_error_sum=np.asarray(jax.device_get(eval_forward_error_per_episode)),
        yaw_error_sum=np.asarray(jax.device_get(eval_yaw_error_per_episode)),
        failed=eval_failed_np,
        failure_flags={name: np.asarray(jax.device_get(value))
                       for name, value in eval_failure_flags.items()},
        episode_length=args.episode_length,
        control_timestep=direct_task.control_timestep,
        speed_min=args.forward_command_min_m_s,
        speed_max=args.forward_command_max_m_s,
        minimum_turns=args.minimum_closed_loop_turns,
        rolling_radius=float(direct_eval_env.rolling_radius),
    )
    closed_loop_evaluation["command_evaluation"] = command_evaluation
    command_evaluation["evaluation_environment_seed"] = eval_environment_seed
    if eval_snapshot_manifest is not None:
        command_evaluation["initial_state_sha256"] = eval_snapshot_manifest["initial_state_sha256"]
    with (args.out / "command_evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump(command_evaluation, handle, indent=2, allow_nan=False)
    if render_frames:
        rollout_dir = args.out / "rollouts"
        rollout_dir.mkdir(exist_ok=True)
        stacked = {name: np.stack([frame[name] for frame in render_frames]) for name in render_frames[0]}
        for column, episode in enumerate(args.record_rollout_episodes):
            summary = command_evaluation["per_episode"][episode]
            count = int(summary["student_steps"]) + 1
            values = {name: value[:count, column] for name, value in stacked.items()}
            values["reward"][0] = 0  # Initial snapshot reward belongs to teacher warmup.
            np.savez_compressed(rollout_dir / f"episode_{episode:03d}.npz", **values,
                control_dt=direct_task.control_timestep, seed_index=episode,
                mode=f"STUDENT vx={summary['forward_command_m_s']:.3f} yaw={summary['yaw_command_rad_s']:+.3f}",
                forward_command_m_s=summary["forward_command_m_s"],
                yaw_command_rad_s=summary["yaw_command_rad_s"],
                geometry=args.geometry, student=str(args.restore_student.resolve()),
                initial_state_sha256=command_evaluation.get("initial_state_sha256", ""))
        print(f"[saved visualization trajectories] {rollout_dir}", flush=True)

    lateral_diagnostics = None
    if args.record_diagnostics:
        trace = {
            name: np.stack([frame[name] for frame in diagnostic_frames])
            for name in diagnostic_frames[0]
        }
        lateral_diagnostics = save_lateral_trace(args.out, trace)
        print(
            "[lateral diagnostics]\n"
            f"  failed_y_positive={lateral_diagnostics['lateral_failure_positive_count']} "
            f"failed_y_negative={lateral_diagnostics['lateral_failure_negative_count']}\n"
            f"  common_error_rmse={lateral_diagnostics['common_error']['rmse']} "
            f"differential_error_rmse={lateral_diagnostics['differential_error']['rmse']}\n"
            f"  reports={args.out / 'lateral_diagnostics.json'}", flush=True,
        )

    if args.eval_only:
        report = {
            "mode": "evaluation_only_no_training_or_checkpoint_export",
            "teacher": teacher_description,
            "student": str(args.restore_student.resolve()),
            "controller": str(args.controller.resolve()),
            "eval_seed": args.eval_seed,
            "eval_environment_seed": eval_environment_seed,
            "evaluation_snapshot_manifest": eval_snapshot_manifest,
            "eval_reset_keys": np.asarray(jax.device_get(eval_reset_keys)).tolist(),
            "closed_loop_task": asdict(direct_task),
            "teacher_task": asdict(teacher_task),
            "deploy_domain_randomization": (
                asdict(deploy_dr_settings)
                if deploy_dr_settings is not None
                else None
            ),
            "observation_noise_scale": (
                args.observation_noise_scale if args.deploy_dr else 0.0
            ),
            "closed_loop_evaluation": closed_loop_evaluation,
            "lateral_diagnostics": lateral_diagnostics,
        }
        with (args.out / "evaluation.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"[saved evaluation only] {args.out / 'evaluation.json'}", flush=True)
        return

    normalizer = {
        "mean": np.asarray(observation_mean),
        "std": np.asarray(observation_std),
    }
    # The resumed-from checkpoint keeps the auxiliary velocity estimator so
    # --restore-student can continue the reconstruction loss.  The deployable
    # RTNeural actor is stripped back to the single action-output chain.
    deploy_params = action_only_student_params(student_params)
    checkpoint = (
        normalizer,
        jax.tree_util.tree_map(np.asarray, student_params),
        {},
    )
    deploy_checkpoint = (
        normalizer,
        jax.tree_util.tree_map(np.asarray, deploy_params),
        {},
    )
    checkpoint_path = args.out / "student_params"
    model_io.save_params(checkpoint_path, checkpoint)
    with (args.out / "controller_config.json").open(
        "w", encoding="utf-8"
    ) as config_file:
        json.dump(config, config_file, indent=2)
        config_file.write("\n")
    rtneural = convert_rtneural(
        deploy_checkpoint,
        config,
        activation="elu",
        observation_history=ROLLING_DEPLOY_OBSERVATION_HISTORY_3D,
        normalization="batchnorm",
    )
    rtneural["joint_names"] = list(HARDWARE_CONTROLLER_JOINT_NAMES_3D)
    with (args.out / "student_rtneural.json").open(
        "w", encoding="utf-8"
    ) as output_file:
        json.dump(rtneural, output_file, separators=(",", ":"))
        output_file.write("\n")

    run_config = {
        "teacher": teacher_description,
        "controller": str(args.controller.resolve()),
        "runtime": describe_runtime(),
        "teacher_task": asdict(teacher_task),
        "closed_loop_task": asdict(direct_task),
        "deploy_domain_randomization": (
            asdict(deploy_dr_settings)
            if deploy_dr_settings is not None
            else None
        ),
        "student_observation_size": ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
        "student_action_size": ROLLING_CONTROLLER_ACTION_SIZE_3D,
        "velocity_loss_weight": args.velocity_loss_weight,
        "privileged_velocity_indices": list(
            PRIVILEGED_BASE_VELOCITY_INDICES_3D
        ),
        "hardware_policy_frequency_hz": HARDWARE_POLICY_FREQUENCY_HZ_3D,
        "hardware_imu_publish_frequency_hz": (
            HARDWARE_IMU_PUBLISH_FREQUENCY_HZ_3D
        ),
        "simulation_policy_frequency_hz": 1.0 / teacher_task.control_timestep,
        "args": {
            name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()
        },
        "loss_history": loss_history,
        "dagger_loss_history": dagger_loss_history,
        "dagger_sampling_history": dagger_sampling_history,
        "evaluation_snapshot_manifest": eval_snapshot_manifest,
        "closed_loop_evaluation": closed_loop_evaluation,
        "eval_reset_keys": np.asarray(jax.device_get(eval_reset_keys)).tolist(),
        "lateral_diagnostics": lateral_diagnostics,
    }
    with (args.out / "distillation.json").open(
        "w", encoding="utf-8"
    ) as output_file:
        json.dump(run_config, output_file, indent=2)
        output_file.write("\n")
    print(
        "[saved]\n"
        f"  checkpoint={checkpoint_path}\n"
        f"  rtneural={args.out / 'student_rtneural.json'}\n"
        f"  config={args.out / 'controller_config.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
