#!/usr/bin/env python3
"""Reward-driven deploy-DR PPO fine-tuning for an existing rolling Student."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import inspect
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from dillo_mjx.cem_reference import load_cem_reference
from dillo_mjx.config_3d import PHYSICS_PROFILE_NAMES_3D
from dillo_mjx.deployment_rolling_3d import (
    HARDWARE_CONTROLLER_JOINT_NAMES_3D,
    ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
    controller_action_to_effective_action_3d,
    effective_action_to_controller_action_3d,
)
from dillo_mjx.deployment_walking_v2 import (
    mirror_deploy_action,
    mirror_deploy_observation,
)
from dillo_mjx.environment_3d import (
    FORWARD_COMMAND_LOOKUP_SPEEDS_M_S,
    ROLLINGQUAD_GEOMETRIES_3D,
    cem_controller_path_3d,
)
from dillo_mjx.randomization_3d import (
    RollingStudentDeployDomainRandomization,
)
from dillo_mjx.rolling_student_dr_ppo_3d import (
    ROLLING_STUDENT_PPO_ACTION_SIZE_3D,
    ROLLING_STUDENT_PPO_CRITIC_OBSERVATION_SIZE_3D,
    controller_student_output_layer_name_3d,
    expand_ppo_actor_to_controller_3d,
    initialize_ppo_actor_from_student_3d,
    reset_ppo_actor_policy_std_3d,
)
from dillo_mjx.runtime import configure_cloud_runtime, describe_runtime
from dillo_mjx.startup_rolling_3d import (
    add_stand_startup_arguments,
    with_stand_startup,
)
from scripts.train_mjx_3d_roll_distillation import (
    _task,
    student_controller_config,
)


PRESETS = {
    "smoke": {
        "steps": 65_536,
        "envs": 64,
        "eval_envs": 8,
        "num_evals": 4,
        "batch_size": 64,
        "num_minibatches": 4,
    },
    "4090": {
        "steps": 10_000_000,
        "envs": 512,
        "eval_envs": 64,
        "num_evals": 10,
        "batch_size": 256,
        "num_minibatches": 8,
    },
    "h200": {
        "steps": 20_000_000,
        "envs": 2048,
        "eval_envs": 256,
        "num_evals": 10,
        "batch_size": 256,
        "num_minibatches": 8,
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path, help="existing student_params")
    parser.add_argument(
        "--geometry",
        choices=ROLLINGQUAD_GEOMETRIES_3D,
        default="rollingquad_2",
        help="collision geometry used for Student DR rollouts",
    )
    parser.add_argument(
        "--physics-profile",
        choices=PHYSICS_PROFILE_NAMES_3D,
        default="cg20",
        help="physics solver and timestep profile (default: cg20)",
    )
    parser.add_argument(
        "--abduction-action-scale",
        type=float,
        default=0.0,
        help="optional small abduction action scale in radians around baked +-10 deg (e.g. 0.13; max 0.15)",
    )
    parser.add_argument(
        "--restore-ppo",
        type=Path,
        help="PPO params file or exact native Brax checkpoint step directory; restores actor, critic and normalizer",
    )
    parser.add_argument(
        "--controller",
        type=Path,
        help="CEM reference; defaults to the reference for --geometry",
    )
    parser.add_argument(
        "--lateral-drift-diagnostic-only",
        action="store_true",
        help=(
            "measure the configured lateral envelope without terminating or "
            "counting it as a physical failure"
        ),
    )
    parser.add_argument(
        "--terminate-lateral-drift-m",
        type=float,
        default=0.50,
        help="lateral displacement counted as failure; default 0.50 m for rolling DR continuation",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-existing-output", action="store_true")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="smoke")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--eval-envs", type=int)
    parser.add_argument("--num-evals", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-minibatches", type=int)
    parser.add_argument("--episode-length", type=int, default=500)
    parser.add_argument("--minimum-success-turns", type=float, default=5.0)
    parser.add_argument("--command-conditioned", action="store_true",
                        help="fine-tune a command-conditioned student with speed/turn tracking rewards")
    parser.add_argument("--forward-command-min-m-s", type=float, default=FORWARD_COMMAND_LOOKUP_SPEEDS_M_S[0])
    parser.add_argument("--forward-command-max-m-s", type=float, default=FORWARD_COMMAND_LOOKUP_SPEEDS_M_S[-1])
    parser.add_argument("--turn-command-min-rad-s", type=float, default=0.02)
    parser.add_argument("--turn-command-max-rad-s", type=float, default=0.08)
    parser.add_argument("--turn-command-straight-fraction", type=float, default=0.40)
    parser.add_argument("--steering-calibration", type=Path, default=None,
                        help="Validated speed/yaw steering table; enables elevation-only tilt for commanded turns")
    parser.add_argument("--command-interval-s", type=float, default=10.0)
    parser.add_argument("--forward-velocity-frame", choices=("world", "heading"), default="world")
    parser.add_argument('--gradient-diagnostics', action='store_true')
    parser.add_argument('--checkpoint-selection', choices=('success','handoff_speed'), default='success')
    parser.add_argument('--tracking-success-drop', type=float, default=.03,
                        help='allowed absolute success/full-horizon drop for best speed checkpoint selection only')
    parser.add_argument('--exploration-stop-drop', type=float, default=.15)
    parser.add_argument('--exploration-stop-patience', type=int, default=3)
    parser.add_argument('--exploration-warmup-steps', type=int, default=245760)
    parser.add_argument('--no-performance-stop', action='store_true',
                        help='disable success/survival-based early stops; finite-value checks remain enabled')
    parser.add_argument("--handoff-bank", type=Path, help="NPZ from collect_rolling_handoff_bank")
    parser.add_argument("--handoff-fraction", type=float, default=0.5)
    parser.add_argument("--handoff-speed-slew-m-s2", type=float, default=0.15)
    parser.add_argument("--handoff-initial-speed-max-m-s", type=float, default=1.05)
    parser.add_argument("--rolling-snapshots", action=argparse.BooleanOptionalAction, default=None,
                        help="start PPO and its evaluation from cached rolling states; default on for command-conditioned training")
    parser.add_argument("--snapshot-pool-size", type=int, default=512)
    parser.add_argument("--eval-snapshot-pool-size", type=int, default=256)
    parser.add_argument("--snapshot-sampling", choices=("uniform", "tracking_focus"), default="uniform",
                        help="training reset sampling; tracking_focus uses speed masses 40/20/40 and 60 percent straight")
    parser.add_argument("--snapshot-warmup-min-steps", type=int, default=100)
    parser.add_argument("--snapshot-warmup-max-steps", type=int, default=300)
    add_stand_startup_arguments(parser)
    parser.add_argument("--dr-strength", type=float, default=0.25)
    parser.add_argument("--rolling-hip-knee-kp-scale", type=float, default=1.0,
                        help="scale nominal hip/knee P only; 1.1 gives P=5.5, abduction P=5 and all D=0.1")
    parser.add_argument("--student-anchor-weight", type=float, default=0.02)
    parser.add_argument("--forward-tracking-weight", type=float,
                        help="override command-conditioned forward tracking reward weight")
    parser.add_argument("--roll-progress-weight", type=float, default=None,
                        help="override command-conditioned roll progress reward weight (0 disables speed bias)")
    parser.add_argument("--forward-velocity-huber-weight", type=float, default=None,
                        help="Huber/bounded-linear overspeed & underspeed penalty weight (strong deceleration gradient)")
    parser.add_argument("--forward-velocity-sigma", type=float, default=None,
                        help="forward velocity tracking scale in m/s")
    parser.add_argument("--use-smoothed-forward-velocity", action=argparse.BooleanOptionalAction, default=None,
                        help="evaluate speed tracking on cycle-smoothed heading speed instead of noisy 20ms torso velocity")
    parser.add_argument("--overspeed-huber-multiplier", type=float, default=None,
                        help="asymmetric penalty multiplier when smoothed forward speed exceeds command")
    parser.add_argument("--yaw-tracking-weight", type=float,
                        help="override command-conditioned yaw tracking reward weight")
    parser.add_argument("--yaw-rate-command-huber-weight", type=float, default=None,
                        help="Huber/bounded-linear turning-rate tracking penalty weight (strong large-turn gradient)")
    parser.add_argument("--yaw-rate-command-sigma", type=float, default=None,
                        help="turning-rate tracking sigma in rad/s (default 0.05)")
    parser.add_argument("--use-smoothed-yaw-rate", action=argparse.BooleanOptionalAction, default=None,
                        help="track cycle-smoothed rolling-axis heading rate instead of raw 20ms difference")
    parser.add_argument("--turning-forward-velocity-scale", type=float, default=None,
                        help="fraction of forward-velocity tracking retained during turns (0..1)")
    parser.add_argument("--turning-camber-per-rad-s", type=float, default=None,
                        help="camber lean allowance (rad per rad/s of yaw_cmd) exempt from axis_tilt penalty during turns")
    parser.add_argument("--turning-max-camber-rad", type=float, default=None,
                        help="ceiling on camber lean allowance during turns (rad)")
    parser.add_argument("--slope-angle-range-deg", type=float, nargs=2, default=(0.0, 0.0),
                        metavar=("MIN_DEG", "MAX_DEG"),
                        help="SE(3)-consistent slope gravity randomization range in degrees (negative=downhill, positive=uphill)")
    parser.add_argument("--slope-probability", type=float, default=0.0,
                        help="fraction of parallel rolling lanes receiving randomized slopes")
    parser.add_argument("--yaw-cost-weight", type=float, default=None,
                        help="straight-line Huber yaw heading penalty weight")
    parser.add_argument("--lateral-drift-cost-weight", type=float, default=None,
                        help="straight-line Huber lateral drift penalty weight")
    parser.add_argument("--mirror-weight", type=float, default=0.0,
                        help="L/R mirror equivariance loss weight on rolling actor")
    parser.add_argument("--resample-commands-on-reset", action="store_true",
                        help="resample variable command segments at every snapshot reset")
    parser.add_argument("--deceleration-command-probability", type=float, default=None,
                        help="probability of forcing a lower initial speed command on snapshot reset")
    parser.add_argument("--deceleration-recipe", action="store_true",
                        help="apply Step 1 variable-command + Huber overspeed penalty + active deceleration defaults")
    parser.add_argument("--full-spectrum-v7-recipe", action="store_true",
                        help="apply Roll V7 full-spectrum (0.35-1.25 m/s, +-0.40 rad/s turning, camber lean, slope braking, 12-DoF mirror) defaults")
    parser.add_argument("--observation-noise-scale", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--learning-rate-schedule", choices=("none", "adaptive_kl"), default="none",
                        help="use Brax's per-minibatch KL-based learning rate adaptation")
    parser.add_argument("--desired-kl", type=float, default=0.01)
    parser.add_argument("--min-learning-rate", type=float, default=1.0e-7)
    parser.add_argument("--max-learning-rate", type=float,
                        help="adaptive learning rate ceiling; defaults to --learning-rate")
    parser.add_argument("--entropy-cost", type=float, default=1.0e-4)
    parser.add_argument("--initial-policy-std", type=float, default=0.05)
    parser.add_argument(
        "--reset-policy-std",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="when using --restore-ppo, reset the actor exploration std to --initial-policy-std while preserving mean weights",
    )
    parser.add_argument("--discounting", type=float, default=0.99)
    parser.add_argument("--unroll-length", type=int, default=20)
    parser.add_argument("--updates-per-batch", type=int, default=4)
    parser.add_argument("--critic-only", action="store_true",
                        help="freeze all actor parameters (including exploration std), train only the critic")
    parser.add_argument("--eval-only", action="store_true",
                        help="run fixed evaluation of the student or --restore-ppo, without PPO updates")
    parser.add_argument("--compare-ppo", type=Path, nargs="+",
                        help="with --eval-only, compare additional PPO files on the same cached initial states")
    parser.add_argument("--fixed-eval-observation-noise-scale", type=float, default=0.0,
                        help="fixed evaluator observation noise; identical random keys are reused across policies")
    parser.add_argument("--clipping-epsilon", type=float, default=0.3)
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--reward-scaling", type=float, default=1.0)
    parser.add_argument("--bootstrap-on-timeout", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fixed-eval-envs", type=int, default=None,
                        help="paired deterministic episodes at every checkpoint; default 64 for DR=0, otherwise disabled")
    parser.add_argument("--fixed-eval-seed", type=int, default=123456)
    parser.add_argument("--stop-success-drop", type=float,
                        help="stop after saving a checkpoint if fixed success drops this fraction below step zero")
    parser.add_argument("--training-metrics-steps", type=int, default=40960)
    parser.add_argument("--log-training-episodes", action="store_true",
                        help="enable per-device episode callbacks; PPO interval metrics are always reported at evaluations")
    parser.add_argument(
        "--hidden-layers", type=int, nargs="+", default=(512, 256, 128)
    )
    parser.add_argument(
        "--critic-hidden-layers", type=int, nargs="+", default=(256, 256, 128)
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-devices", type=int)
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument(
        "--mujoco-gl",
        choices=("auto", "egl", "glfw", "osmesa", "disable"),
        default="disable",
    )
    raw_argv = sys.argv[1:] if argv is None else list(argv)

    def _flag_set(flag: str) -> bool:
        return any(tok == flag or tok.startswith(flag + "=") for tok in raw_argv)

    args = parser.parse_args(raw_argv)
    if args.full_spectrum_v7_recipe:
        args.command_conditioned = True
        if not _flag_set("--forward-command-min-m-s"):
            args.forward_command_min_m_s = 0.35
        if not _flag_set("--forward-command-max-m-s"):
            args.forward_command_max_m_s = 1.25
        if not _flag_set("--turn-command-min-rad-s"):
            args.turn_command_min_rad_s = 0.05
        if not _flag_set("--turn-command-max-rad-s"):
            args.turn_command_max_rad_s = 0.40
        if not _flag_set("--turn-command-straight-fraction"):
            args.turn_command_straight_fraction = 0.40
        if not _flag_set("--forward-velocity-frame"):
            args.forward_velocity_frame = "heading"
        if not _flag_set("--command-interval-s"):
            args.command_interval_s = 2.5
        if args.roll_progress_weight is None:
            args.roll_progress_weight = 0.0
        if args.forward_tracking_weight is None:
            args.forward_tracking_weight = 8.0
        if args.forward_velocity_huber_weight is None:
            args.forward_velocity_huber_weight = 1.0
        if args.forward_velocity_sigma is None:
            args.forward_velocity_sigma = 0.12
        if args.use_smoothed_forward_velocity is None:
            args.use_smoothed_forward_velocity = True
        if args.overspeed_huber_multiplier is None:
            args.overspeed_huber_multiplier = 2.5
        if args.yaw_tracking_weight is None:
            args.yaw_tracking_weight = 6.0
        if args.yaw_rate_command_huber_weight is None:
            args.yaw_rate_command_huber_weight = 1.5
        if args.yaw_rate_command_sigma is None:
            args.yaw_rate_command_sigma = 0.10
        if args.use_smoothed_yaw_rate is None:
            args.use_smoothed_yaw_rate = True
        if args.turning_forward_velocity_scale is None:
            args.turning_forward_velocity_scale = 0.75
        if args.turning_camber_per_rad_s is None:
            args.turning_camber_per_rad_s = 0.55
        if args.turning_max_camber_rad is None:
            args.turning_max_camber_rad = 0.26
        if args.yaw_cost_weight is None:
            args.yaw_cost_weight = 1.5
        if args.lateral_drift_cost_weight is None:
            args.lateral_drift_cost_weight = 1.5
        if not _flag_set("--mirror-weight"):
            args.mirror_weight = 0.20
        if not _flag_set("--abduction-action-scale"):
            args.abduction_action_scale = 0.13
        if args.deceleration_command_probability is None:
            args.deceleration_command_probability = 0.30
        args.resample_commands_on_reset = True
        if not _flag_set("--student-anchor-weight"):
            args.student_anchor_weight = 0.0
        if not _flag_set("--handoff-speed-slew-m-s2"):
            args.handoff_speed_slew_m_s2 = 0.0
        if not _flag_set("--slope-angle-range-deg"):
            args.slope_angle_range_deg = (-8.0, 4.5)
        if not _flag_set("--slope-probability"):
            args.slope_probability = 0.45
        if not _flag_set("--learning-rate-schedule"):
            args.learning_rate_schedule = "none" if args.critic_only else "adaptive_kl"
        if not _flag_set("--desired-kl"):
            args.desired_kl = 0.01
        if not _flag_set("--learning-rate"):
            args.learning_rate = 3.0e-4 if args.critic_only else 1.0e-4
        if not _flag_set("--initial-policy-std"):
            args.initial_policy_std = 0.04
        if not _flag_set("--clipping-epsilon"):
            args.clipping_epsilon = 0.10
        if not _flag_set("--entropy-cost"):
            args.entropy_cost = 0.0
        if not _flag_set("--updates-per-batch"):
            args.updates_per_batch = 2
        if not _flag_set("--reward-scaling"):
            args.reward_scaling = 0.1
        if not _flag_set("--bootstrap-on-timeout") and not _flag_set("--no-bootstrap-on-timeout"):
            if abs(args.reward_scaling - 1.0) > 1e-12:
                args.bootstrap_on_timeout = False
        if args.reset_policy_std is None:
            args.reset_policy_std = not (args.critic_only or args.eval_only)
    if args.deceleration_recipe:
        if not _flag_set("--command-interval-s"):
            args.command_interval_s = 2.5
        if args.roll_progress_weight is None:
            args.roll_progress_weight = 0.0
        if args.forward_tracking_weight is None:
            args.forward_tracking_weight = 8.0
        if args.yaw_tracking_weight is None:
            args.yaw_tracking_weight = 3.5
        if args.forward_velocity_huber_weight is None:
            args.forward_velocity_huber_weight = 0.6
        if args.forward_velocity_sigma is None:
            args.forward_velocity_sigma = 0.10
        if args.use_smoothed_forward_velocity is None:
            args.use_smoothed_forward_velocity = True
        if args.overspeed_huber_multiplier is None:
            args.overspeed_huber_multiplier = 2.5
        if args.deceleration_command_probability is None:
            args.deceleration_command_probability = 0.5
        args.resample_commands_on_reset = True
        if not _flag_set("--student-anchor-weight"):
            args.student_anchor_weight = 0.0
        if not _flag_set("--handoff-speed-slew-m-s2"):
            args.handoff_speed_slew_m_s2 = 0.0
        if not _flag_set("--initial-policy-std"):
            args.initial_policy_std = 0.025
        if not _flag_set("--learning-rate"):
            args.learning_rate = 1.0e-5
        if not _flag_set("--clipping-epsilon"):
            args.clipping_epsilon = 0.05
        if not _flag_set("--entropy-cost"):
            args.entropy_cost = 0.0
        if not _flag_set("--updates-per-batch"):
            args.updates_per_batch = 1
        if not _flag_set("--reward-scaling"):
            args.reward_scaling = 0.1
        if not _flag_set("--bootstrap-on-timeout") and not _flag_set("--no-bootstrap-on-timeout"):
            if abs(args.reward_scaling - 1.0) > 1e-12:
                args.bootstrap_on_timeout = False
        if args.reset_policy_std is None:
            args.reset_policy_std = not (args.critic_only or args.eval_only)
    if args.reset_policy_std is None:
        args.reset_policy_std = False
    if args.deceleration_command_probability is None:
        args.deceleration_command_probability = 0.0
    if args.steering_calibration is not None and not args.command_conditioned:
        parser.error("--steering-calibration requires --command-conditioned")
    if not 0.0 <= args.abduction_action_scale <= 0.15:
        parser.error("--abduction-action-scale must be in [0.0, 0.15] rad")
    if args.full_spectrum_v7_recipe and not _flag_set("--handoff-initial-speed-max-m-s"):
        args.handoff_initial_speed_max_m_s = max(
            args.handoff_initial_speed_max_m_s,
            args.forward_command_max_m_s,
        )
    if args.fixed_eval_envs is None:
        args.fixed_eval_envs = 64 if args.dr_strength == 0 else 0
    if args.rolling_snapshots is None:
        args.rolling_snapshots = args.command_conditioned
    if args.handoff_bank is not None:
        if not args.handoff_bank.is_file() or not args.command_conditioned or not args.rolling_snapshots:
            parser.error("--handoff-bank requires an existing bank, commands and rolling snapshots")
        if args.forward_velocity_frame != "heading" or args.snapshot_sampling != "uniform":
            parser.error("handoff training requires heading-frame speed and uniform mixed-pool sampling")
        if args.rolling_hip_knee_kp_scale != 1.0:
            parser.error("handoff bank was collected at P=5; use --rolling-hip-knee-kp-scale 1")
    if not math.isfinite(args.handoff_fraction) or not 0 < args.handoff_fraction < 1:
        parser.error("--handoff-fraction must be in (0,1)")
    if not math.isfinite(args.handoff_speed_slew_m_s2) or args.handoff_speed_slew_m_s2 < 0:
        parser.error("handoff_speed_slew_m_s2 must be finite and nonnegative")
    if not math.isfinite(args.handoff_initial_speed_max_m_s) or args.handoff_initial_speed_max_m_s <= 0:
        parser.error("handoff_initial_speed_max_m_s must be finite and positive")
    if args.controller is None:
        args.controller = cem_controller_path_3d(args.geometry)
    values = PRESETS[args.preset].copy()
    for name in values:
        override = getattr(args, name)
        if override is not None:
            values[name] = override
        if values[name] < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
        setattr(args, name, values[name])
    for path, name in (
        (args.student, "student"),
        (args.controller, "controller"),
    ):
        if not path.is_file():
            parser.error(f"{name} file does not exist: {path}")
    if args.restore_ppo is not None:
        if not args.restore_ppo.exists():
            parser.error(f"PPO params do not exist: {args.restore_ppo}")
        if args.restore_ppo.is_dir() and not args.restore_ppo.name.isdecimal():
            parser.error("--restore-ppo directory must name an exact numeric Brax checkpoint step, not its parent")
    if args.compare_ppo:
        if not args.eval_only:
            parser.error("--compare-ppo requires --eval-only")
        for path in args.compare_ppo:
            if not path.is_file():
                parser.error(f"comparison expects a PPO params file: {path}")
    if args.out.exists() and any(args.out.iterdir()) and not args.allow_existing_output:
        parser.error(f"output directory is not empty: {args.out}")
    for value, name in (
        (args.dr_strength, "--dr-strength"),
        (args.student_anchor_weight, "--student-anchor-weight"),
        (args.mirror_weight, "--mirror-weight"),
        (args.observation_noise_scale, "--observation-noise-scale"),
        (args.fixed_eval_observation_noise_scale, "--fixed-eval-observation-noise-scale"),
        (args.entropy_cost, "--entropy-cost"),
        (args.minimum_success_turns, "--minimum-success-turns"),
    ):
        if not math.isfinite(value) or value < 0.0:
            parser.error(f"{name} must be finite and nonnegative")
    if args.dr_strength > 1.0:
        parser.error("--dr-strength must not exceed one")
    if not math.isfinite(args.rolling_hip_knee_kp_scale) or not 0 < args.rolling_hip_knee_kp_scale <= 2:
        parser.error("--rolling-hip-knee-kp-scale must be finite and in (0,2]")
    if args.snapshot_sampling != "uniform" and not (args.command_conditioned and args.rolling_snapshots):
        parser.error("tracking-focused sampling requires command-conditioned rolling snapshots")
    for name in (
        "forward_tracking_weight",
        "yaw_tracking_weight",
        "roll_progress_weight",
        "forward_velocity_huber_weight",
        "yaw_cost_weight",
        "lateral_drift_cost_weight",
    ):
        value = getattr(args, name)
        if value is not None and (not args.command_conditioned or not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} requires command-conditioned mode and a finite nonnegative value")
    if args.forward_velocity_sigma is not None and (
        not args.command_conditioned
        or not math.isfinite(args.forward_velocity_sigma)
        or args.forward_velocity_sigma <= 0
    ):
        parser.error("--forward-velocity-sigma requires command-conditioned mode and a finite positive value")
    if args.overspeed_huber_multiplier is not None and (
        not args.command_conditioned
        or not math.isfinite(args.overspeed_huber_multiplier)
        or args.overspeed_huber_multiplier <= 0
    ):
        parser.error("--overspeed-huber-multiplier requires command-conditioned mode and a finite positive value")
    if not math.isfinite(args.deceleration_command_probability) or not 0.0 <= args.deceleration_command_probability <= 1.0:
        parser.error("--deceleration-command-probability must be finite and in [0,1]")
    for name in ("forward_command_min_m_s", "forward_command_max_m_s",
                 "turn_command_min_rad_s", "turn_command_max_rad_s", "command_interval_s"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.forward_command_min_m_s > args.forward_command_max_m_s or args.turn_command_min_rad_s > args.turn_command_max_rad_s:
        parser.error("command minima must not exceed maxima")
    if not 0 <= args.turn_command_straight_fraction <= 1:
        parser.error("--turn-command-straight-fraction must be in [0,1]")
    if args.rolling_snapshots:
        if not args.command_conditioned or args.reset_pose != "compact":
            parser.error("rolling snapshots require --command-conditioned and the compact CEM warmup pose")
        if not (20 <= args.snapshot_warmup_min_steps <= args.snapshot_warmup_max_steps < args.episode_length):
            parser.error("snapshot warmup must satisfy 20 <= min <= max < episode length")
        if min(args.snapshot_pool_size, args.eval_snapshot_pool_size) < 4:
            parser.error("snapshot pools require at least four candidates")
        if args.command_interval_s < args.episode_length * 0.02:
            args.resample_commands_on_reset = True
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        parser.error("--learning-rate must be finite and positive")
    if (
        not math.isfinite(args.terminate_lateral_drift_m)
        or args.terminate_lateral_drift_m <= 0.0
    ):
        parser.error("--terminate-lateral-drift-m must be finite and positive")
    if args.max_learning_rate is None:
        args.max_learning_rate = args.learning_rate
    for name in ("desired_kl", "min_learning_rate", "max_learning_rate"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.learning_rate_schedule == "adaptive_kl":
        if not args.min_learning_rate <= args.learning_rate <= args.max_learning_rate:
            parser.error("adaptive learning rate requires min <= initial <= max")
        if args.critic_only:
            parser.error("use a constant learning rate for --critic-only; actor KL is zero when frozen")
    if not math.isfinite(args.initial_policy_std) or args.initial_policy_std <= 0.001:
        parser.error("--initial-policy-std must be greater than 0.001")
    if args.reset_policy_std and (args.critic_only or args.eval_only):
        parser.error("--reset-policy-std cannot be combined with --critic-only or --eval-only")
    if not 0.0 < args.discounting <= 1.0:
        parser.error("--discounting must be in (0, 1]")
    if args.episode_length < 1 or args.unroll_length < 1 or args.updates_per_batch < 1:
        parser.error("episode and rollout lengths must be positive")
    if args.handoff_bank is not None:
        if args.handoff_initial_speed_max_m_s < args.forward_command_max_m_s:
            parser.error('handoff initial speed cap must cover the final command range')
        speed_slew_time = (
            (args.handoff_initial_speed_max_m_s - args.forward_command_min_m_s) / args.handoff_speed_slew_m_s2
            if args.handoff_speed_slew_m_s2 > 0
            else 0.0
        )
        transition_limit = max(speed_slew_time, args.turn_command_max_rad_s / .07)
        if args.handoff_speed_slew_m_s2 > 0 and transition_limit + 2. > args.episode_length * .02:
            parser.error('handoff evaluation must leave at least 2 seconds after the longest command ramp')
    if args.fixed_eval_envs < 0 or args.training_metrics_steps < 1:
        parser.error("fixed-eval-envs must be nonnegative and training-metrics-steps positive")
    if args.eval_only and args.fixed_eval_envs < 1:
        parser.error("--eval-only requires --fixed-eval-envs > 0")
    if not math.isfinite(args.tracking_success_drop) or not 0 <= args.tracking_success_drop <= .1:
        parser.error('--tracking-success-drop must be finite and in [0,0.1]')
    if not math.isfinite(args.exploration_stop_drop) or not 0 < args.exploration_stop_drop <= 1:
        parser.error('--exploration-stop-drop must be in (0,1]')
    if args.exploration_stop_patience < 1 or args.exploration_warmup_steps < 0:
        parser.error('exploration patience must be positive and warmup steps nonnegative')
    if args.checkpoint_selection == 'handoff_speed' and (args.handoff_bank is None or args.fixed_eval_envs < 1):
        parser.error('handoff speed selection requires handoff bank and fixed evaluation')
    if not math.isfinite(args.clipping_epsilon) or not 0 < args.clipping_epsilon < 1:
        parser.error("--clipping-epsilon must be in (0,1)")
    if not math.isfinite(args.reward_scaling) or args.reward_scaling <= 0:
        parser.error("--reward-scaling must be finite and positive")
    if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("--max-grad-norm must be finite and positive")
    if args.stop_success_drop is not None and (args.fixed_eval_envs < 1 or not 0 < args.stop_success_drop <= 1):
        parser.error("--stop-success-drop requires fixed evaluation and a value in (0,1]")
    if args.batch_size * args.num_minibatches % args.envs:
        parser.error("batch-size * num-minibatches must be divisible by envs")
    if args.max_devices is not None:
        if args.max_devices < 1:
            parser.error("--max-devices must be positive")
        if args.envs % args.max_devices or args.eval_envs % args.max_devices:
            parser.error("training and evaluation envs must divide across devices")
    return args


@contextmanager
def rolling_actor_mirror_scope(
    loss_module,
    *,
    weight: float,
    array_module,
    stop_gradient,
    use_abduction: bool,
):
    """Add L/R mirror equivariance loss to the rolling PPO Actor objective."""
    if weight <= 0.0:
        yield
        return

    original = loss_module.compute_ppo_loss

    def compute_with_mirror(params, normalizer_params, data, rng, ppo_network, **kwargs):
        base_loss, metrics = original(
            params, normalizer_params, data, rng, ppo_network, **kwargs
        )
        observation = data.observation
        state_obs = observation["state"] if isinstance(observation, dict) else observation
        mirrored_state = mirror_deploy_observation(array_module, state_obs)
        mirrored_obs = (
            {**observation, "state": mirrored_state}
            if isinstance(observation, dict)
            else mirrored_state
        )
        policy_apply = ppo_network.policy_network.apply
        distribution = ppo_network.parametric_action_distribution
        canonical_logits = policy_apply(normalizer_params, params.policy, observation)
        mirrored_logits = policy_apply(normalizer_params, params.policy, mirrored_obs)
        canonical = stop_gradient(distribution.mode(canonical_logits))
        mirrored_act = distribution.mode(mirrored_logits)
        if use_abduction:
            mirrored_cmp = mirror_deploy_action(array_module, mirrored_act)
        else:
            perm8 = array_module.asarray((2, 3, 0, 1, 6, 7, 4, 5))
            mirrored_cmp = mirrored_act[..., perm8]
        consistency = array_module.mean(array_module.square(mirrored_cmp - canonical))
        weighted = weight * consistency
        metrics = dict(metrics)
        metrics["actor_mirror_loss"] = consistency
        metrics["actor_mirror_weighted_loss"] = weighted
        return base_loss + weighted, metrics

    loss_module.compute_ppo_loss = compute_with_mirror
    try:
        yield
    finally:
        loss_module.compute_ppo_loss = original


def recondition_student_for_12dof_full_spectrum(
    mean_np: np.ndarray,
    std_np: np.ndarray,
    student_actor_params: dict,
    *,
    enable_abduction: bool = True,
    full_spectrum: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Affinely recondition an 8-DoF Student normalizer and hidden_0 for 12-DoF V7 PPO.

    Preserves exact 8-DoF deterministic predictions on canonical inputs while:
    1. Zeroing untouched random Glorot hidden_0 rows on dead 8-DoF channels
       (cmd_vy, desired_z, and prev_act_abd) after folding their canonical
       constant contributions into hidden_0 bias, preventing 1/0.001 = 1000x
       abduction exploration-noise blowup and uninitialized history saturation.
    2. Symmetrizing L/R normalizer statistics so normalization commutes exactly
       with mirror_deploy_observation.
    3. Applying well-conditioned scale floors for full-spectrum speed/turn
       commands, camber gravity, and abduction feedback via exact affine
       rescaling of active hidden_0 rows.
    """
    mean_arr = np.asarray(mean_np, dtype=np.float64)
    std_arr = np.asarray(std_np, dtype=np.float64)
    if mean_arr.shape != (ROLLING_DEPLOY_OBSERVATION_SIZE_3D,):
        raise ValueError("Student normalizer must contain a 720-value mean")
    if std_arr.shape != mean_arr.shape or not np.all(
        np.isfinite(std_arr) & (std_arr > 0.0)
    ):
        raise ValueError("Student normalizer std must be 720 positive values")

    old_mean = mean_arr.reshape(20, 36)
    old_std = std_arr.reshape(20, 36)
    new_mean = old_mean.copy()
    new_std = old_std.copy()

    # Signed lateral channels flip sign under mirror_deploy_observation -> mean must be 0.
    new_mean[:, [0, 2, 4, 7, 8, 10]] = 0.0
    # Canonical constants for dead 8-DoF channels (desired_world_z = [0, 0, 1], prev_act_abd = 0).
    new_mean[:, 9] = np.where(old_std[:, 9] <= 0.005, 0.0, new_mean[:, 9])
    new_mean[:, 11] = np.where(old_std[:, 11] <= 0.005, 1.0, new_mean[:, 11])
    if enable_abduction:
        for col in (24, 27, 30, 33):
            new_mean[:, col] = np.where(
                old_std[:, col] <= 0.005, 0.0, new_mean[:, col]
            )

    # Symmetrize L/R leg pairs (FL<->FR and RL<->RR) on joint offsets (12:24) and prev_act (24:36).
    for left_start, right_start in ((12, 15), (18, 21), (24, 27), (30, 33)):
        pair_mean = 0.5 * (
            new_mean[:, left_start : left_start + 3]
            + new_mean[:, right_start : right_start + 3]
        )
        pair_std = np.sqrt(
            0.5
            * (
                np.square(new_std[:, left_start : left_start + 3])
                + np.square(new_std[:, right_start : right_start + 3])
            )
        )
        new_mean[:, left_start : left_start + 3] = pair_mean
        new_mean[:, right_start : right_start + 3] = pair_mean
        new_std[:, left_start : left_start + 3] = pair_std
        new_std[:, right_start : right_start + 3] = pair_std

    if full_spectrum:
        new_std[:, 4] = np.maximum(new_std[:, 4], 0.15)
        new_std[:, 6] = np.maximum(new_std[:, 6], 0.25)
        new_std[:, 7] = np.maximum(new_std[:, 7], 0.20)
        new_std[:, 8] = np.maximum(new_std[:, 8], 0.22)
        new_std[:, 9:12] = np.maximum(new_std[:, 9:12], 0.20)
    if enable_abduction:
        new_std[:, [12, 15, 18, 21]] = np.maximum(
            new_std[:, [12, 15, 18, 21]], 0.08
        )
        new_std[:, [24, 27, 30, 33]] = np.maximum(
            new_std[:, [24, 27, 30, 33]], 0.35
        )

    candidate_dead_cols = [7, 9, 10, 11] + (
        [24, 27, 30, 33] if enable_abduction else []
    )
    dead_mask = np.zeros((20, 36), dtype=bool)
    for col in candidate_dead_cols:
        dead_mask[:, col] = old_std[:, col] <= 0.005
    dead_flat = dead_mask.reshape(-1)
    active_flat = ~dead_flat

    params_map = dict(student_actor_params["params"])
    hidden0 = dict(params_map["hidden_0"])
    w0 = np.asarray(hidden0["kernel"], dtype=np.float64)
    b0 = np.asarray(hidden0["bias"], dtype=np.float64)
    if w0.shape[0] != ROLLING_DEPLOY_OBSERVATION_SIZE_3D:
        raise ValueError(f"Expected hidden_0 input dim 720, got {w0.shape[0]}")

    old_mean_flat = old_mean.reshape(-1)
    old_std_flat = old_std.reshape(-1)
    new_mean_flat = new_mean.reshape(-1)
    new_std_flat = new_std.reshape(-1)

    b0_new = b0 + ((new_mean_flat - old_mean_flat) / old_std_flat) @ w0
    w0_new = np.zeros_like(w0)
    w0_new[active_flat] = w0[active_flat] * (
        new_std_flat[active_flat, None] / old_std_flat[active_flat, None]
    )
    hidden0["kernel"] = w0_new.astype(np.float32)
    hidden0["bias"] = b0_new.astype(np.float32)
    params_map["hidden_0"] = hidden0
    reconditioned_actor = {**student_actor_params, "params": params_map}
    return (
        new_mean_flat.astype(np.float32),
        new_std_flat.astype(np.float32),
        reconditioned_actor,
    )


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(value.item())


def main(argv=None):
    args = parse_args(argv)
    configure_cloud_runtime(
        memory_fraction=args.memory_fraction,
        preallocate=False,
        xla_triton=False,
        mujoco_gl=args.mujoco_gl,
        verbose=True,
    )

    import jax
    import jax.numpy as jp
    import jax.nn as jnn
    from brax.io import model as model_io
    from brax.training import networks as training_networks
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo

    from dillo_mjx.environment_3d import make_brax_env_3d
    from dillo_mjx.environment_rolling_student_dr_3d import (
        make_rolling_student_dr_env_3d,
    )
    from dillo_mjx.randomization_3d import (
        make_student_deploy_domain_randomization_fn_3d,
    )
    from dillo_mjx.wrappers_rolling_student_dr_3d import (
        wrap_rolling_student_dr_3d,
    )
    from scripts.export_rtneural import convert as convert_rtneural

    signature = inspect.signature(ppo.train).parameters
    for required in ("restore_params", "randomization_fn", "wrap_env_fn"):
        if required not in signature:
            raise SystemExit(f"Installed Brax PPO lacks required {required}")
    if not args.eval_only and "policy_params_fn" not in signature:
        raise SystemExit("Installed Brax PPO lacks policy_params_fn; cannot save/evaluate each policy")
    adaptive_kwargs = {}
    if args.learning_rate_schedule == "adaptive_kl":
        adaptive_kwargs = {
            "learning_rate_schedule": "ADAPTIVE_KL",
            "desired_kl": args.desired_kl,
            "learning_rate_schedule_min_lr": args.min_learning_rate,
            "learning_rate_schedule_max_lr": args.max_learning_rate,
        }
        missing = sorted(set(adaptive_kwargs) - set(signature))
        if missing:
            raise SystemExit(f"Installed Brax PPO lacks adaptive KL options: {missing}")
    args.out.mkdir(parents=True, exist_ok=True)

    student_checkpoint = model_io.load_params(args.student)
    student_normalizer = student_checkpoint[0]
    raw_student_params = jax.tree_util.tree_map(np.asarray, student_checkpoint[1])
    frozen_mean_np = np.asarray(student_normalizer["mean"])
    frozen_std_np = np.asarray(student_normalizer["std"])
    if frozen_mean_np.shape != (ROLLING_DEPLOY_OBSERVATION_SIZE_3D,):
        raise ValueError("Student normalizer must contain a 720-value mean")
    if frozen_std_np.shape != frozen_mean_np.shape or not np.all(
        np.isfinite(frozen_std_np) & (frozen_std_np > 0.0)
    ):
        raise ValueError("Student normalizer std must be 720 positive values")
    if args.abduction_action_scale > 0.0 or args.full_spectrum_v7_recipe:
        frozen_mean_np, frozen_std_np, raw_student_params = (
            recondition_student_for_12dof_full_spectrum(
                frozen_mean_np,
                frozen_std_np,
                raw_student_params,
                enable_abduction=args.abduction_action_scale > 0.0,
                full_spectrum=bool(args.full_spectrum_v7_recipe),
            )
        )
        print(
            "[reconditioned student normalizer & hidden_0] "
            f"abduction={args.abduction_action_scale > 0.0} "
            f"full_spectrum={bool(args.full_spectrum_v7_recipe)} "
            f"min_std={float(np.min(frozen_std_np)):.4f}",
            flush=True,
        )
    student_params = jax.tree_util.tree_map(jp.asarray, raw_student_params)
    frozen_mean = jp.asarray(frozen_mean_np)
    frozen_std = jp.asarray(frozen_std_np)

    student_layers = student_params["params"]
    student_head_name = controller_student_output_layer_name_3d(
        student_params, hidden_layers=tuple(args.hidden_layers)
    )

    @jax.jit
    def student_anchor_policy(observation):
        value = (observation - frozen_mean) / frozen_std
        for index in range(len(args.hidden_layers)):
            layer = student_layers[f"hidden_{index}"]
            value = jnn.elu(value @ layer["kernel"] + layer["bias"])
        head = student_layers[student_head_name]
        controller_action = jp.tanh(value @ head["kernel"] + head["bias"])
        effective = controller_action_to_effective_action_3d(
            jp, controller_action
        )
        if args.abduction_action_scale > 0.0:
            return effective_action_to_controller_action_3d(jp, effective)
        return effective

    reference = load_cem_reference(
        args.controller,
        reference_weight=1.0,
        minimum_residual_gain=0.15,
    )
    task = with_stand_startup(
        _task(
            episode_length=args.episode_length,
            direct_effective_action=True,
            geometry=args.geometry,
            explicit_phase_observation=False,
            args=args,
            lateral_drift_diagnostic_only=(
                args.lateral_drift_diagnostic_only
            ),
        ),
        args,
    )
    task = replace(
        task,
        terminate_lateral_drift_m=args.terminate_lateral_drift_m,
        rolling_hip_knee_kp_scale=args.rolling_hip_knee_kp_scale,
        forward_velocity_frame=args.forward_velocity_frame,
        handoff_speed_slew_m_s2=args.handoff_speed_slew_m_s2 if args.handoff_bank else 0.0,
        handoff_initial_speed_max_m_s=args.handoff_initial_speed_max_m_s,
    )
    deploy_settings = RollingStudentDeployDomainRandomization().scaled(
        args.dr_strength
    )
    from dillo_mjx.reward_3d import Rolling3DRewardConfig
    reward_config = Rolling3DRewardConfig()
    if args.command_conditioned:
        # Tracking peaks at the requested speed. Keep rolling/stability terms
        # as support, with no pressure to reproduce the teacher's actions.
        reward_config = replace(
            reward_config,
            forward_velocity=4.0, forward_velocity_sigma_m_s=0.15,
            turning_forward_velocity_scale=1.0,
            yaw_rate_command=2.0, yaw_rate_command_sigma_rad_s=0.05,
            roll_progress=0.5, residual_action=0.0,
            # Existing exponential straight-line rewards are masked during
            # commanded turns; world-y penalties must not oppose turning.
            lateral_velocity=1.0, lateral_drift=1.5,
        )
        overrides = {name: value for name, value in (
            ("forward_velocity", args.forward_tracking_weight),
            ("yaw_rate_command", args.yaw_tracking_weight),
            ("yaw_rate_command_huber", args.yaw_rate_command_huber_weight),
            ("yaw_rate_command_sigma_rad_s", args.yaw_rate_command_sigma),
            ("use_smoothed_yaw_rate", args.use_smoothed_yaw_rate),
            ("turning_forward_velocity_scale", args.turning_forward_velocity_scale),
            ("turning_camber_per_rad_s", args.turning_camber_per_rad_s),
            ("turning_max_camber_rad", args.turning_max_camber_rad),
            ("roll_progress", args.roll_progress_weight),
            ("forward_velocity_huber", args.forward_velocity_huber_weight),
            ("forward_velocity_sigma_m_s", args.forward_velocity_sigma),
            ("use_smoothed_forward_velocity", args.use_smoothed_forward_velocity),
            ("overspeed_huber_multiplier", args.overspeed_huber_multiplier),
            ("yaw_cost", args.yaw_cost_weight),
            ("lateral_drift_cost", args.lateral_drift_cost_weight)) if value is not None}
        reward_config = replace(reward_config, **overrides)
    critic_observation_size = ROLLING_STUDENT_PPO_CRITIC_OBSERVATION_SIZE_3D + (3 if args.command_conditioned else 0)

    def make_env(
        seed,
        noise_scale,
        snapshot_pool=None,
        snapshot_sampling_cdf=None,
        *,
        nominal=False,
        resample_commands=False,
        deceleration_probability=0.0,
    ):
        base = make_brax_env_3d(task, reward_config=reward_config, cem_reference=reference, seed=seed)
        return make_rolling_student_dr_env_3d(
            base,
            RollingStudentDeployDomainRandomization().scaled(0.0) if nominal else deploy_settings,
            student_anchor_policy=student_anchor_policy,
            student_anchor_weight=args.student_anchor_weight,
            observation_noise_scale=noise_scale,
            minimum_success_turns=args.minimum_success_turns,
            command_conditioned=args.command_conditioned,
            snapshot_pool=snapshot_pool,
            snapshot_sampling_cdf=snapshot_sampling_cdf,
            resample_commands_on_reset=resample_commands,
            deceleration_command_probability=deceleration_probability,
            abduction_action_scale=args.abduction_action_scale,
        )

    train_pool = eval_pool = None
    snapshot_summary = None
    if args.rolling_snapshots:
        from dillo_mjx.rolling_student_snapshot_pool import build_cem_snapshot_pool
        pool_devices = min(jax.local_device_count(), args.max_devices or jax.local_device_count())
        if args.snapshot_pool_size % pool_devices or args.eval_snapshot_pool_size % pool_devices:
            raise ValueError("snapshot candidate counts must be divisible by the selected device count")
        teacher_task = replace(
            task,
            direct_effective_action=False,
            residual_pair_differential_scale=0.25,
            turn_command_interval_s=max(task.turn_command_interval_s, args.episode_length * 0.02),
        )
        teacher_env = make_brax_env_3d(teacher_task, reward_config=reward_config, cem_reference=reference, seed=args.seed)
        observation_env = make_env(args.seed, 0.0)
        pool_kwargs = dict(min_steps=args.snapshot_warmup_min_steps,
                           max_steps=args.snapshot_warmup_max_steps, num_devices=pool_devices)
        train_pool_summary = None
        if not args.eval_only:
            train_pool, train_pool_summary = build_cem_snapshot_pool(
                teacher_env, observation_env, count=args.snapshot_pool_size, seed=args.seed + 30000, **pool_kwargs)
        eval_pool, eval_pool_summary = build_cem_snapshot_pool(
            teacher_env, observation_env, count=args.eval_snapshot_pool_size, seed=args.seed + 40000, **pool_kwargs)
        snapshot_summary = {"training": train_pool_summary, "evaluation": eval_pool_summary}
        if args.handoff_bank is not None:
            from dillo_mjx.rolling_student_snapshot_pool import (
                build_handoff_snapshot_pool, append_handoff_pool)
            def add_handoff(mature, seed, evaluation):
                n = max(1, round(mature[1].shape[0] * args.handoff_fraction / (1-args.handoff_fraction)))
                n = ((n + pool_devices - 1) // pool_devices) * pool_devices
                handoff_pool, details = build_handoff_snapshot_pool(
                    observation_env.base_env, args.handoff_bank, count=n, seed=seed,
                    evaluation=evaluation, num_devices=pool_devices)
                details['actual_handoff_fraction'] = n / (n + mature[1].shape[0])
                return append_handoff_pool(mature, handoff_pool), details
            if train_pool is not None:
                train_pool, snapshot_summary['handoff_training'] = add_handoff(train_pool,args.seed+50000,False)
            eval_pool, snapshot_summary['handoff_evaluation'] = add_handoff(eval_pool,args.seed+60000,True)
        snapshot_summary["deploy_dr_reset_contract"] = (
            "Each nominal rolling snapshot keeps qpos/qvel/ctrl/time, phase, command and "
            "actor history; contacts and other derived MJX state are recomputed with "
            "the lane-specific randomized model at reset."
        )
    train_sampling_cdf = None
    sampling_summary = {"mode": "uniform"}
    if train_pool is not None and args.snapshot_sampling == "tracking_focus":
        from dillo_mjx.rolling_student_snapshot_pool import tracking_focus_snapshot_cdf
        train_sampling_cdf, sampling_summary = tracking_focus_snapshot_cdf(
            train_pool, speed_min=args.forward_command_min_m_s, speed_max=args.forward_command_max_m_s)
        print(f"[training snapshot sampling] {sampling_summary}", flush=True)
    train_env = make_env(
        args.seed,
        args.observation_noise_scale,
        train_pool,
        train_sampling_cdf,
        resample_commands=args.resample_commands_on_reset,
        deceleration_probability=args.deceleration_command_probability,
    )
    eval_env = make_env(
        args.seed + 10_000,
        args.observation_noise_scale,
        eval_pool,
        resample_commands=args.resample_commands_on_reset,
        deceleration_probability=args.deceleration_command_probability,
    )
    if train_env.observation_size != {
        "state": ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
        "privileged_state": critic_observation_size,
    }:
        raise RuntimeError("asymmetric rolling observation contract mismatch")

    def hybrid_preprocess(observation, statistics):
        if observation.shape[-1] == ROLLING_DEPLOY_OBSERVATION_SIZE_3D:
            return (observation - frozen_mean) / frozen_std
        return running_statistics.normalize(observation, statistics)

    def network_factory(observation_size, action_size, preprocess_observations_fn):
        del preprocess_observations_fn
        networks = ppo_networks.make_ppo_networks(
            observation_size,
            action_size,
            preprocess_observations_fn=hybrid_preprocess,
            policy_hidden_layer_sizes=tuple(args.hidden_layers),
            value_hidden_layer_sizes=tuple(args.critic_hidden_layers),
            activation=jnn.elu,
            policy_obs_key="state",
            value_obs_key="privileged_state",
            distribution_type="tanh_normal",
        )
        original_init = networks.policy_network.init

        def initialize_policy(key):
            initialized = original_init(key)
            if args.restore_ppo is not None:
                return initialized
            return initialize_ppo_actor_from_student_3d(
                jp,
                initialized,
                student_params,
                hidden_layers=tuple(args.hidden_layers),
                initial_std=args.initial_policy_std,
                action_size=train_env.action_size,
            )

        def apply_policy(normalizer, params, observation):
            if args.critic_only:
                params = jax.tree_util.tree_map(jax.lax.stop_gradient, params)
            return networks.policy_network.apply(normalizer, params, observation)

        policy_network = training_networks.FeedForwardNetwork(
            init=initialize_policy,
            apply=apply_policy,
        )
        return replace(networks, policy_network=policy_network)

    initialized_networks = network_factory(
        train_env.observation_size,
        train_env.action_size,
        running_statistics.normalize,
    )
    running_statistics_supports_mode = (
        "mode" in inspect.signature(running_statistics.init_state).parameters
    )
    if args.restore_ppo is None:
        policy_key, value_key = jax.random.split(
            jax.random.PRNGKey(args.seed + 20_000)
        )
        normalizer = running_statistics.init_state(
            {
                "state": jp.zeros((ROLLING_DEPLOY_OBSERVATION_SIZE_3D,)),
                "privileged_state": jp.zeros(
                    (critic_observation_size,)
                ),
            },
            **({"mode": "ema"} if running_statistics_supports_mode else {}),
        )
        restore_params = (
            normalizer,
            initialized_networks.policy_network.init(policy_key),
            initialized_networks.value_network.init(value_key),
        )
        restore_source = "existing_student_actor_plus_fresh_privileged_critic"
    else:
        if args.restore_ppo.is_dir():
            from brax.training.agents.ppo import checkpoint as ppo_checkpoint
            restore_params = ppo_checkpoint.load(str(args.restore_ppo.resolve()))
        else:
            restore_params = model_io.load_params(args.restore_ppo)
        restore_source = str(args.restore_ppo.resolve())
        if args.reset_policy_std:
            restore_params = (
                restore_params[0],
                reset_ppo_actor_policy_std_3d(
                    np, restore_params[1], initial_std=args.initial_policy_std
                ),
                restore_params[2],
            )
            print(
                f"[reset policy std] preserved restored actor mean; reset exploration std to {args.initial_policy_std:g}",
                flush=True,
            )

    randomization_fn = (
        None
        if (args.dr_strength == 0.0 and args.slope_probability <= 0.0)
        else make_student_deploy_domain_randomization_fn_3d(
            deploy_settings,
            torso_body_id=train_env.torso_body_id,
            slope_angle_range_deg=tuple(float(x) for x in args.slope_angle_range_deg),
            slope_probability=float(args.slope_probability),
        )
    )
    args.out.mkdir(parents=True, exist_ok=True)
    controller_config = student_controller_config(train_env.mj_model)
    if args.abduction_action_scale > 0.0:
        controller_config["action_scale"] = [float(args.abduction_action_scale), 0.8, 1.2] * 4
    controller_config['forward_velocity_frame'] = task.forward_velocity_frame
    if args.handoff_bank is not None:
        if task.handoff_speed_slew_m_s2 > 0:
            from dillo_mjx.rolling_student_snapshot_pool import read_handoff_bank, handoff_split_indices
            handoff_bank, _ = read_handoff_bank(args.handoff_bank)
            training_rows, _ = handoff_split_indices(handoff_bank['trajectory_id'])
            controller_config['export_contract'] = 'rolling_command_ppo_36x20_heading_handoff_v3'
            controller_config['handoff_command_transition'] = {
                'initial_speed_source':'per_snapshot_measured_1s_heading_speed_in_training',
                'runtime_initial_speed_estimate_m_s':float(np.clip(np.median(handoff_bank['speed'][training_rows]),
                    task.forward_command_min_m_s,task.handoff_initial_speed_max_m_s)),
                'runtime_estimate_note':'Training-split median is an approximate deployment fallback, not a live velocity measurement.',
                'speed_slew_m_s2':task.handoff_speed_slew_m_s2,
                'yaw_slew_rad_s2':task.handoff_yaw_slew_rad_s2,
                'initial_speed_max_m_s':task.handoff_initial_speed_max_m_s,
                'final_speed_range_m_s':[task.forward_command_min_m_s,task.forward_command_max_m_s],
                'requires_matching_runtime_upgrade':True}
            print(f"[handoff tracking] frame={task.forward_velocity_frame} final_vx="
                  f"{task.forward_command_min_m_s}..{task.forward_command_max_m_s} "
                  f"slew={task.handoff_speed_slew_m_s2}m/s^2; fixed final commands, 10s recipe", flush=True)
        else:
            print(f"[handoff tracking] frame={task.forward_velocity_frame} final_vx="
                  f"{task.forward_command_min_m_s}..{task.forward_command_max_m_s} "
                  f"direct takeover (slew=0); compatible with rolling_command_ppo_36x20_batchnorm_v1", flush=True)
    history = []
    pending_survival_stop = None

    def progress(step, metrics):
        clean = {name: _float(value) for name, value in metrics.items()}
        record = {"step": int(step), **clean}
        history.append(record)
        with (args.out / "metrics_history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
            handle.write("\n")
        if "eval/episode_movement_success" not in clean:
            selected = {name: value for name, value in clean.items()
                        if any(word in name for word in ("loss", "kl", "entropy", "policy_dist", "learning_rate", "grad"))}
            print(f"[PPO training] step={int(step):,} {selected}", flush=True)
            if pending_survival_stop is not None:
                raise SystemExit(pending_survival_stop)
            return
        turns = clean.get("eval/episode_roll_progress_rad", 0.0) / (
            2.0 * math.pi
        )
        failed = clean.get("eval/episode_failed", 0.0)
        non_lateral_failed = clean.get(
            "eval/episode_failed_non_lateral", 0.0
        )
        success = clean.get("eval/episode_movement_success", 0.0)
        non_lateral_success = clean.get(
            "eval/episode_movement_success_non_lateral", 0.0
        )
        lateral = clean.get("eval/episode_failure_lateral_drift", 0.0)
        anchor = clean.get("eval/episode_student_anchor_action_rmse", 0.0)
        length = max(clean.get("eval/avg_episode_length", 1.0), 1.0)
        vx_mae = clean.get("eval/episode_forward_velocity_error_abs_m_s", 0.0) / length
        yaw_mae = clean.get("eval/episode_yaw_rate_error_abs_rad_s", 0.0) / length
        print(
            f"[Student DR PPO eval] step={int(step):,} "
            f"turns={turns:.3f} success={success:.1%} "
            f"non_lateral_success={non_lateral_success:.1%} "
            f"failed={failed:.1%} "
            f"non_lateral_failed={non_lateral_failed:.1%} "
            f"lateral={lateral:.1%} anchor_rmse/step={anchor / length:.5f} "
            f"vx_mae={vx_mae:.4f}m/s yaw_mae={yaw_mae:.4f}rad/s",
            flush=True,
        )
        reasons = {name.removeprefix("eval/episode_"): value for name, value in clean.items()
                   if name.startswith("eval/episode_failure_") and not name.endswith("_std")}
        learning = {name: value for name, value in clean.items()
                    if name.startswith("training/") and any(word in name for word in ("loss", "kl", "entropy", "policy_dist", "learning_rate", "grad"))}
        print(f"  failures={reasons}\n  PPO={learning}", flush=True)
        with (args.out / "metrics_history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
            handle.write("\n")

        # Brax calls policy_params_fn before writing this epoch's training
        # metrics. Delay survival stops until here, without another PPO update.
        if pending_survival_stop is not None:
            raise SystemExit(pending_survival_stop)

    optional_train_kwargs = dict(adaptive_kwargs)
    for name, value in (("clipping_epsilon", args.clipping_epsilon),
                        ("max_grad_norm", args.max_grad_norm)):
        if value is not None:
            if name not in signature:
                raise SystemExit(f"Installed Brax PPO lacks {name}; upgrade or choose compatible options")
            optional_train_kwargs[name] = value
    if "log_training_metrics" in signature:
        optional_train_kwargs["log_training_metrics"] = args.log_training_episodes
    if "training_metrics_steps" in signature:
        optional_train_kwargs["training_metrics_steps"] = args.training_metrics_steps
    if "save_checkpoint_path" in signature:
        optional_train_kwargs["save_checkpoint_path"] = str(
            (args.out / "ppo_checkpoint").resolve()
        )
    if (
        running_statistics_supports_mode
        and "normalize_observations_mode" in signature
    ):
        optional_train_kwargs["normalize_observations_mode"] = "ema"
    if "bootstrap_on_timeout" in signature:
        optional_train_kwargs["bootstrap_on_timeout"] = args.bootstrap_on_timeout
    if "restore_value_fn" in signature:
        optional_train_kwargs["restore_value_fn"] = True
    if args.max_devices is not None:
        if "max_devices_per_host" not in signature:
            raise SystemExit("Installed Brax cannot limit devices per host")
        optional_train_kwargs["max_devices_per_host"] = args.max_devices

    run_config = {
        "mode": "evaluation_only" if args.eval_only else ("critic_only_warmup" if args.critic_only else "reward_dr_ppo_not_imitation_learning"),
        "student": str(args.student.resolve()),
        "restore_source": restore_source,
        "controller": str(args.controller.resolve()),
        "task": asdict(task),
        "deploy_domain_randomization": asdict(deploy_settings),
        "actor_observation": "real_controller_36x20",
        "actor_observation_size": ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
        "critic_observation": "privileged_65d_plus_command" if args.command_conditioned else "privileged_65d",
        "critic_observation_size": critic_observation_size,
        "reward_config": asdict(reward_config),
        "snapshot_pools": snapshot_summary,
        "training_snapshot_sampling": sampling_summary,
        "policy_action_size": train_env.action_size,
        "abduction_action_scale": args.abduction_action_scale,
        "controller_action_size": 12,
        "student_anchor_weight": args.student_anchor_weight,
        "runtime": describe_runtime(),
        "brax_ppo_train_parameters": sorted(signature),
        "brax_optional_train_kwargs": optional_train_kwargs.copy(),
        "args": {
            name: ([str(item) for item in value] if name == "compare_ppo" and value is not None
                   else str(value) if isinstance(value, Path) else value)
            for name, value in vars(args).items()
        },
    }
    with (args.out / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)
        handle.write("\n")
    with (args.out / "controller_config.json").open("w", encoding="utf-8") as handle:
        json.dump(controller_config, handle, indent=2)
        handle.write("\n")

    from dillo_mjx.rolling_ppo_diagnostics import make_fixed_evaluator, write_json
    fixed_evaluate = None
    fixed_history = []
    if args.fixed_eval_envs:
        fixed_env = make_env(args.seed + 10000, args.fixed_eval_observation_noise_scale, eval_pool,
                             nominal=True)
        fixed_evaluate, fixed_manifest = make_fixed_evaluator(
            fixed_env, initialized_networks, student_anchor_policy,
            count=args.fixed_eval_envs, seed=args.fixed_eval_seed,
            episode_length=args.episode_length, minimum_turns=args.minimum_success_turns,
            speed_bounds=(args.forward_command_min_m_s, args.forward_command_max_m_s)
            if args.command_conditioned else None,
            observation_noise_scale=args.fixed_eval_observation_noise_scale,
        )
        fixed_manifest["physics_mode"] = "nominal_physics_and_no_deploy_DR; regular PPO evaluation reports DR performance"
        fixed_manifest["terminate_lateral_drift_m"] = task.terminate_lateral_drift_m
        fixed_manifest["rolling_hip_knee_kp_scale"] = task.rolling_hip_knee_kp_scale
        fixed_manifest["forward_velocity_frame"] = task.forward_velocity_frame
        write_json(args.out / "fixed_eval_manifest.json", fixed_manifest)
    initial_actor = None

    def capture_policy(step, make_policy, params):
        del make_policy
        nonlocal initial_actor, pending_survival_stop
        step = int(step)
        host_params = jax.tree_util.tree_map(np.asarray, params)
        checkpoint_dir = args.out / "checkpoints" / f"{step:012d}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Save before diagnostics or a stop condition so a failing policy is
        # available for comparison. These files do not contain optimizer state.
        model_io.save_params(checkpoint_dir / "params", host_params)
        actor = expand_ppo_actor_to_controller_3d(np, host_params[1])
        model_io.save_params(checkpoint_dir / "student_params", (
            {"mean": frozen_mean_np, "std": frozen_std_np}, actor, {},
        ))
        if initial_actor is None:
            initial_actor = jax.tree_util.tree_map(lambda x: np.array(x, copy=True), host_params[1])
        parameters_finite = all(np.all(np.isfinite(leaf))
                                for leaf in jax.tree_util.tree_leaves(host_params))
        if not parameters_finite:
            write_json(args.out / "stopped.json", {
                "reason": "nonfinite PPO parameters or normalizer", "checkpoint": str(checkpoint_dir),
            })
            raise SystemExit(f"Stopped after saving {checkpoint_dir}: nonfinite PPO parameters")
        parameter_delta = float(np.max([
            np.max(np.abs(new - old))
            for new, old in zip(jax.tree_util.tree_leaves(host_params[1]),
                                jax.tree_util.tree_leaves(initial_actor))
        ]))
        if fixed_evaluate is not None:
            record = {"step": step, "checkpoint": str(checkpoint_dir),
                      "actor_max_parameter_delta_from_start": parameter_delta,
                      **fixed_evaluate(params)}
            fixed_history.append(record)
            write_json(checkpoint_dir / "fixed_eval.json", record)
            write_json(args.out / "fixed_eval_history.json", fixed_history)
            if not record["diagnostics_finite"]:
                write_json(args.out / "stopped.json", {
                    "reason": "nonfinite fixed evaluation diagnostics", "checkpoint": str(checkpoint_dir),
                })
                raise SystemExit(f"Stopped after saving {checkpoint_dir}: nonfinite fixed evaluation")
            best = max(fixed_history, key=lambda item: (
                item["success_rate"], -(item.get("steady_forward_mae_m_s")
                    if item.get("steady_forward_mae_m_s") is not None else item["forward_mae_m_s"]),
                -item["yaw_mae_rad_s"]))
            selection = 'Highest fixed-panel success, then lowest steady vx MAE, then yaw MAE; requires independent validation.'
            if args.checkpoint_selection == 'handoff_speed':
                from dillo_mjx.rolling_speed_tracking import select_speed_checkpoint
                best = select_speed_checkpoint(fixed_history, args.tracking_success_drop)
                selection = ('Lowest handoff 1s-window vx MAE among checkpoints retaining baseline success '
                             'and each reset source full-horizon rate within '+str(args.tracking_success_drop)+
                             '; then handoff instantaneous steady vx MAE and yaw MAE. Independent validation required.')
            write_json(args.out / "best_fixed_checkpoint.json", {
                "step": best["step"], "checkpoint": best["checkpoint"],
                "success_rate": best["success_rate"], "forward_mae_m_s": best["forward_mae_m_s"],
                "steady_forward_mae_m_s": best.get("steady_forward_mae_m_s"),
                "handoff_tracking": best['tracking_by_reset_source'].get('handoff'),
                "yaw_mae_rad_s": best["yaw_mae_rad_s"],
                "selection": selection,
            })
            print(
                f"[fixed PPO eval] step={step:,} success={record['success_rate']:.1%} "
                f"failed={record['failure_rate']:.1%} vx_mae={record['forward_mae_m_s']:.4f} "
                f"vx_bias={record['forward_bias_m_s']:+.4f} yaw_mae={record['yaw_mae_rad_s']:.4f} "
                f"action_delta={record['same_state_student_action_rmse']:.5f} "
                f"std={record['mean_pre_tanh_policy_std']:.5f} "
                f"actor_param_delta={parameter_delta:.6g}\n  failures={record['failure_counts']}", flush=True,
            )
            if args.handoff_bank is not None:
                print(f"  transition_vx_mae={record['transition_forward_mae_m_s']} "
                      f"steady_vx_mae={record['steady_forward_mae_m_s']} "
                      f"steady_reached={record['steady_phase_reached_episodes']}/{args.fixed_eval_envs}\n"
                      f"  reset_sources={record['tracking_by_reset_source']}", flush=True)
            if (not args.eval_only and not args.no_performance_stop
                    and args.checkpoint_selection == 'handoff_speed' and step > 0):
                from dillo_mjx.rolling_speed_tracking import exploration_should_stop
                if exploration_should_stop(fixed_history, drop=args.exploration_stop_drop,
                        patience=args.exploration_stop_patience, warmup_steps=args.exploration_warmup_steps):
                    write_json(args.out/'stopped.json', {'reason':'persistent survival regression after exploration warmup',
                        'checkpoint':str(checkpoint_dir),'best_checkpoint':best['checkpoint'],
                        'tolerance':args.exploration_stop_drop, 'patience':args.exploration_stop_patience,
                        'warmup_steps':args.exploration_warmup_steps})
                    pending_survival_stop = f'Stopped after saving {checkpoint_dir} and training metrics: survival regression during speed training'
            # The legacy single-evaluation guard must not bypass exploration.
            if (pending_survival_stop is None and not args.eval_only and not args.no_performance_stop
                    and args.checkpoint_selection != 'handoff_speed' and args.stop_success_drop is not None and step > 0
                    and record["success_rate"] < fixed_history[0]["success_rate"] - args.stop_success_drop):
                write_json(args.out / "stopped.json", {
                    "reason": "fixed evaluation success dropped below baseline tolerance",
                    "baseline_success": fixed_history[0]["success_rate"],
                    "current_success": record["success_rate"], "checkpoint": str(checkpoint_dir),
                })
                raise SystemExit(f"Stopped after saving {checkpoint_dir}: fixed success regression")
        if args.critic_only and parameter_delta != 0:
            raise RuntimeError(f"critic-only actor unexpectedly changed; saved {checkpoint_dir}")

    if args.eval_only:
        if args.compare_ppo:
            # One evaluator, one set of initial states; no repeated CEM bank
            # generation for the additional policies. No PPO optimization.
            sources = [restore_source, *[str(path.resolve()) for path in args.compare_ppo]]
            for index, source in enumerate(sources):
                params = restore_params if index == 0 else model_io.load_params(args.compare_ppo[index - 1])
                record = {"policy_index": index, "policy_source": source, **fixed_evaluate(params)}
                fixed_history.append(record)
                write_json(args.out / "fixed_eval_history.json", fixed_history)
                if not record["diagnostics_finite"]:
                    raise SystemExit(f"Nonfinite comparison diagnostics for {source}; report saved")
                groups = record["command_evaluation"]
                summaries = {"overall": record} if groups is None else {
                    "overall": groups["overall"], **groups["by_speed"], **groups["by_turn"]}
                print(f"[paired comparison] policy={index} source={source}", flush=True)
                for name, summary in summaries.items():
                    if summary["episodes"]:
                        print(f"  {name}: n={summary['episodes']} success={summary['success_rate']:.1%} "
                              f"vx_mae={summary['forward_mae_m_s']:.4f} yaw_mae={summary['yaw_mae_rad_s']:.4f}", flush=True)
            print(f"[comparison saved] {args.out / 'fixed_eval_history.json'}", flush=True)
            return
        capture_policy(0, None, restore_params)
        print(f"[evaluation only] saved {args.out / 'fixed_eval_history.json'}; no PPO updates", flush=True)
        return
    optional_train_kwargs["policy_params_fn"] = capture_policy

    print(
        "[rolling Student DR PPO]\n"
        f"  student={args.student.resolve()}\n"
        f"  restore={restore_source}\n"
        f"  actor=720D-real -> {train_env.action_size}D-effective critic={critic_observation_size}D-privileged\n"
        f"  command_conditioned={args.command_conditioned} "
        f"vx={args.forward_command_min_m_s:g}..{args.forward_command_max_m_s:g}m/s\n"
        f"  reset={'cached rolling snapshots' if args.rolling_snapshots else args.reset_pose} "
        f"student_horizon={args.episode_length * task.control_timestep:.2f}s; warmup excluded\n"
        f"  DR strength={args.dr_strength:g} anchor={args.student_anchor_weight:g} "
        f"noise={args.observation_noise_scale:g}\n"
        f"  critic_only={args.critic_only} clip={args.clipping_epsilon:g} "
        f"max_grad_norm={args.max_grad_norm} updates/batch={args.updates_per_batch}\n"
        f"  learning_rate={args.learning_rate:g} schedule={args.learning_rate_schedule} "
        f"desired_kl={args.desired_kl:g} adaptive_lr_bounds="
        f"{args.min_learning_rate:g}..{args.max_learning_rate:g}\n"
        f"  geometry={args.geometry} lateral_termination="
        f"{task.lateral_drift_termination} "
        f"lateral_limit={task.terminate_lateral_drift_m:g}m\n"
        f"  steps={args.steps:,} envs={args.envs} eval_envs={args.eval_envs}",
        flush=True,
    )
    started = time.perf_counter()
    from brax.training.agents.ppo import losses as ppo_losses
    from dillo_mjx.rolling_ppo_gradient_diagnostics import train_with_gradient_diagnostics
    with rolling_actor_mirror_scope(
        ppo_losses,
        weight=args.mirror_weight,
        array_module=jp,
        stop_gradient=jax.lax.stop_gradient,
        use_abduction=args.abduction_action_scale > 0.0,
    ):
        _, final_params, final_metrics = train_with_gradient_diagnostics(
            ppo, enabled=args.gradient_diagnostics,
            environment=train_env,
            eval_env=eval_env,
            wrap_env_fn=wrap_rolling_student_dr_3d,
            randomization_fn=randomization_fn,
            restore_params=restore_params,
            num_timesteps=args.steps,
            episode_length=args.episode_length,
            action_repeat=1,
            num_envs=args.envs,
            num_eval_envs=args.eval_envs,
            num_evals=args.num_evals,
            learning_rate=args.learning_rate,
            entropy_cost=args.entropy_cost,
            discounting=args.discounting,
            reward_scaling=args.reward_scaling,
            unroll_length=args.unroll_length,
            batch_size=args.batch_size,
            num_minibatches=args.num_minibatches,
            num_updates_per_batch=args.updates_per_batch,
            normalize_observations=True,
            deterministic_eval=True,
            network_factory=network_factory,
            seed=args.seed,
            progress_fn=progress,
            **optional_train_kwargs,
        )
    params_path = args.out / "params_final"
    model_io.save_params(params_path, final_params)

    controller_actor = expand_ppo_actor_to_controller_3d(
        np, jax.tree_util.tree_map(np.asarray, final_params[1])
    )
    export_checkpoint = (
        {
            "mean": np.asarray(frozen_mean),
            "std": np.asarray(frozen_std),
        },
        controller_actor,
        {},
    )
    # Keep the action-only deterministic checkpoint compatible with the same
    # standalone distillation evaluator and RTNeural deployment exporter.
    model_io.save_params(args.out / "student_params", export_checkpoint)
    rtneural = convert_rtneural(
        export_checkpoint,
        controller_config,
        activation="elu",
        observation_history=20,
        normalization="batchnorm",
    )
    rtneural["joint_names"] = list(HARDWARE_CONTROLLER_JOINT_NAMES_3D)
    with (args.out / "student_rtneural.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(rtneural, handle, separators=(",", ":"))
        handle.write("\n")
    best_fixed_meta = args.out / "best_fixed_checkpoint.json"
    if best_fixed_meta.is_file():
        best_info = json.loads(best_fixed_meta.read_text(encoding="utf-8"))
        best_student_file = Path(best_info["checkpoint"]) / "student_params"
        if best_student_file.is_file():
            best_ckpt = model_io.load_params(best_student_file)
            best_rtneural = convert_rtneural(
                best_ckpt,
                controller_config,
                activation="elu",
                observation_history=20,
                normalization="batchnorm",
            )
            best_rtneural["joint_names"] = list(HARDWARE_CONTROLLER_JOINT_NAMES_3D)
            with (args.out / "student_best_rtneural.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(best_rtneural, handle, separators=(",", ":"))
                handle.write("\n")
    with (args.out / "metrics_history.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(history, handle, indent=2)
        handle.write("\n")
    summary = {
        **run_config,
        "elapsed_s": time.perf_counter() - started,
        "params_final": str(params_path.resolve()),
        "rtneural": str((args.out / "student_rtneural.json").resolve()),
        "final_metrics": {
            name: _float(value) for name, value in (final_metrics or {}).items()
        },
    }
    with (args.out / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(
        "[saved]\n"
        f"  PPO={params_path}\n"
        f"  student={args.out / 'student_params'}\n"
        f"  deploy={args.out / 'student_rtneural.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
