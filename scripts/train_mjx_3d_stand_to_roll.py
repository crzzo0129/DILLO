#!/usr/bin/env python3
"""BC warm-start and staged PPO for one-policy stand-to-roll training.

Examples:
  python -m scripts.train_mjx_3d_stand_to_roll --stage bc --out results/stand_to_roll
  python -m scripts.train_mjx_3d_stand_to_roll --stage rolling_orbit \
      --bc-params results/stand_to_roll/bc/bc_params --out results/stand_to_roll
  python -m scripts.train_mjx_3d_stand_to_roll --stage mixed_75 \
      --bc-params results/stand_to_roll/bc/bc_params \
      --restore-checkpoint results/stand_to_roll/rolling_orbit/ppo_checkpoint \
      --out results/stand_to_roll

Every PPO stage uses the same actor, the same fixed BC observation normalizer,
the same reward weights, and pure policy actions. Snapshot resets precede
the static compact-to-stand curriculum. Version 2 requires retraining BC.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import inspect
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from dillo_mjx.config_3d import GEOMETRY_NAMES_3D, PHYSICS_PROFILE_NAMES_3D
from dillo_mjx.config_stand_to_roll import (
    STAND_TO_ROLL_CURRICULUM_STAGES,
    StandToRollConfig,
    stand_to_roll_curriculum_config,
)
from dillo_mjx.deployment_rolling_3d import (
    CONTROLLER_JOINT_NAMES_3D,
    ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
)
from dillo_mjx.environment_3d import model_path_3d
from dillo_mjx.full_reset_wrapper import wrap_full_reset_brax_env
from dillo_mjx.runtime import configure_cloud_runtime, describe_runtime
from dillo_mjx.stand_to_roll_training import (
    STAND_TO_ROLL_ACTION_SIZE,
    STAND_TO_ROLL_HIDDEN_LAYERS,
    action_center_and_scale,
    build_cem_bc_dataset,
    initialize_ppo_actor_from_bc,
    observation_normalizer,
    preprocess_observation,
    BC_CONTRACT_VERSION,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CEM_DATA = PROJECT_ROOT / "results" / "cem_cycle_data" / "cem_cycles.npz"
PRESETS = {
    "cpu_smoke": {
        "steps": 2048,
        "envs": 4,
        "eval_envs": 4,
        "num_evals": 2,
        "batch_size": 8,
        "num_minibatches": 2,
    },
    "smoke": {
        "steps": 131_072,
        "envs": 64,
        "eval_envs": 16,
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
        "batch_size": 512,
        "num_minibatches": 16,
    },
}


def _print_eval(title, metrics, *, training=False):
    """Compact, log-file-friendly output; full metrics remain in JSON."""
    def value(name, fmt=".3f", suffix=""):
        key = f"eval/episode_{name}" if training else name
        number = metrics.get(key)
        return "--" if number is None else f"{number:{fmt}}{suffix}"

    length = metrics.get("eval/avg_episode_length" if training else "avg_episode_length")
    length_text = "--" if length is None else f"{length:.1f} steps"
    print("\n" + "-" * 68)
    print(title)
    print(f"  Insurance {value('insurance_success', '.1%'):>7}   "
          f"Capture {value('captured', '.1%'):>7}   Failed {value('failed', '.1%'):>7}")
    print(f"  Roll      {value('roll_progress'):>7} rad   "
          f"Sustain {value('sustain_seconds', '.2f'):>7} s   Episode {length_text}")
    print(f"  Failures  lateral {value('failure_lateral', '.1%')} | "
          f"tilt {value('failure_axis_tilt', '.1%')} | height {value('failure_height', '.1%')}")
    print(f"            nonfinite {value('failure_nonfinite', '.1%')} | "
          f"contact {value('forbidden_contact', '.3f')} (episode sum)")
    print(f"  Reward    total {value('reward')} | lateral {value('reward_lateral')} | "
          f"sustain {value('reward_sustain')}")
    print(f"  Torque    base {value('reward_torque_base')} | excess {value('reward_torque_excess')}")
    print(f"  Handoff reward {value('reward_handoff_bonus')} (episode mean; max 2)")
    symmetry_prefix = "eval/episode_" if training else ""
    symmetry_duration = metrics.get(symmetry_prefix + "pre_capture_duration_s", 0.0)
    symmetry_integral = metrics.get(symmetry_prefix + "action_asymmetry_square_integral")
    symmetry_rms = (f"{math.sqrt(max(0.0, symmetry_integral / symmetry_duration)):.4f} rad"
                    if symmetry_integral is not None and symmetry_duration > 0 else "--")
    print(f"  Symmetry  reward {value('reward_action_symmetry')} | target L/R RMS {symmetry_rms} (pre-capture)")
    prefix = "eval/episode_" if training else ""
    captured = metrics.get(prefix + "captured", 0.0)
    def at_capture(name):
        number = metrics.get(prefix + name)
        return "--" if number is None or captured <= 0 else f"{number / captured:.3f}"
    print(f"  Handoff   |y| {at_capture('capture_abs_y_m')} m | "
          f"|vy| {at_capture('capture_abs_vy_m_s')} m/s | "
          f"axis {at_capture('capture_axis_error_rad')} rad | "
          f"|hdg| {at_capture('capture_heading_error_rad')} rad (captured episodes)")
    if training:
        def stat(key, fmt):
            number = metrics.get(key)
            return "--" if number is None else format(number, fmt)
        print(f"  PPO       KL {stat('training/kl_mean', '.4f')} | "
              f"LR {stat('training/learning_rate', '.1e')} | "
              f"train SPS {stat('training/sps', ',.0f')}")
    print("-" * 68, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("bc",) + STAND_TO_ROLL_CURRICULUM_STAGES,
                        required=True)
    parser.add_argument("--geometry", choices=GEOMETRY_NAMES_3D, default="rollingquad_2_abd10")
    parser.add_argument("--physics-profile", choices=PHYSICS_PROFILE_NAMES_3D, default="cg20")
    parser.add_argument("--post-capture-speed-limit", type=float, default=0.72,
                        help="soft post-capture forward speed ceiling in m/s (zero penalty before capture)")
    parser.add_argument("--overspeed-penalty", type=float, default=0.0,
                        help="post-capture quadratic overspeed penalty weight")
    parser.add_argument("--out", type=Path, default=Path("results/mjx_3d_stand_to_roll"))
    parser.add_argument("--cem-data", type=Path, default=DEFAULT_CEM_DATA)
    parser.add_argument("--startup-data", type=Path,
                        help="Pre-action startup BC dataset; never used as matcher data")
    parser.add_argument("--static-eval", action="store_true",
                        help="BC-only evaluation with exactly zero reset velocity and 0 snapshot probability")
    parser.add_argument("--static-curriculum", action="store_true",
                        help="Start slightly_open from BC, then restore subsequent posture stages; zero reset velocity, no snapshots or observation noise")
    parser.add_argument("--bc-params", type=Path)
    parser.add_argument("--restore-checkpoint", type=Path)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="smoke")
    parser.add_argument("--steps", type=int, help="Override PPO total environment steps only")
    parser.add_argument("--insurance-turns", type=int, choices=(1, 2), default=1,
                        help="End successfully after this many net turns following capture")
    parser.add_argument("--limit-torque", action="store_true", help="3 Nm cap with guarded handoff-quality fine-tuning; no excess torque penalty")
    parser.add_argument("--hard-torque-limit-nm", type=float, default=0.0,
                        help="enforce hardware actuator torque cap (e.g. 3.0 Nm) during curriculum training without fine-tuning abort guards")
    parser.add_argument("--mirror-weight", type=float, default=0.0,
                        help="12-DoF L/R Actor mirror equivariance loss weight (e.g. 0.25)")
    parser.add_argument("--heading-drift-weight", type=float, default=0.0,
                        help="per-second signed rolling-axis heading conservation penalty weight")
    parser.add_argument("--heading-drift-scale-rad", type=float, default=0.06,
                        help="tolerance scale for signed rolling-axis heading error in rad (~3.4 deg)")
    parser.add_argument("--yaw-rate-weight", type=float, default=0.0,
                        help="per-second world yaw-rate damping penalty weight")
    parser.add_argument("--yaw-rate-scale-rad-s", type=float, default=0.25,
                        help="tolerance scale for world yaw rate in rad/s")
    parser.add_argument("--handoff-y-weight", type=float, default=0.0,
                        help="pre-capture lateral displacement penalty weight")
    parser.add_argument("--handoff-vy-weight", type=float, default=0.0,
                        help="pre-capture lateral velocity penalty weight")
    parser.add_argument("--handoff-axis-weight", type=float, default=0.0,
                        help="pre-capture rolling-axis tilt penalty weight")
    parser.add_argument("--handoff-bonus-weight", type=float, default=None,
                        help="one-shot straight-handoff quality bonus at capture")
    parser.add_argument("--reset-vx-range", type=float, nargs=2, default=(0.0, 0.0),
                        metavar=("MIN_VX", "MAX_VX"),
                        help="optional post-walk settled forward velocity perturbation range in m/s")
    parser.add_argument("--reset-trot-split-rad", type=float, default=0.0,
                        help="optional post-walk diagonal trot split-stance amplitude in rad")
    parser.add_argument("--learning-rate-schedule", choices=("none", "adaptive_kl"), default="none",
                        help="optional Brax adaptive KL learning-rate control")
    parser.add_argument("--desired-kl", type=float, default=0.008)
    parser.add_argument("--min-learning-rate", type=float, default=1.0e-6)
    parser.add_argument("--max-learning-rate", type=float, default=None)
    parser.add_argument("--clipping-epsilon", type=float, default=None,
                        help="PPO surrogate clipping epsilon (e.g. 0.10)")
    parser.add_argument("--symmetric-v6-recipe", action="store_true",
                        help="apply Stand->Roll V6 symmetric heading-preserving curriculum defaults")
    parser.add_argument("--critic-only", action="store_true",
                        help="freeze actor parameters (stop_gradient) to warm up value function on BC actor")
    parser.add_argument("--symmetry-reward", type=float, default=0.0,
                        help="Maximum per-second reward for matching left/right target angles before capture; try 0.05")
    parser.add_argument("--symmetry-scale-rad", type=float, default=0.01,
                        help="Tolerance scale for the largest left/right target-angle difference; independent of reward weight")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-layers", type=int, nargs="+",
                        default=STAND_TO_ROLL_HIDDEN_LAYERS)
    parser.add_argument("--initial-policy-std", type=float, default=0.02)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-evals", type=int, default=None, help="Evaluations including step zero; torque fine-tuning defaults to 11")
    parser.add_argument("--max-success-drop", type=float, default=0.10,
                        help="Torque fine-tuning stops at eval if capture/insurance drops by more than this absolute fraction from step zero")
    parser.add_argument("--entropy-cost", type=float, default=0.0)
    parser.add_argument("--discounting", type=float, default=0.99)
    parser.add_argument("--unroll-length", type=int, default=20)
    parser.add_argument("--updates-per-batch", type=int, default=1)
    parser.add_argument("--max-kl", type=float, default=1.0,
                        help="Abort at evaluation callbacks when reported KL exceeds this limit.")
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate the BC actor without PPO updates; no restore checkpoint.")
    parser.add_argument("--bc-steps", type=int, default=5000)
    parser.add_argument("--bc-batch-size", type=int, default=256)
    parser.add_argument("--bc-learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--mujoco-gl", default="disable")
    parser.add_argument("--dry-run", action="store_true")
    raw_argv = list(argv) if argv is not None else None
    def _flag_set(flag: str) -> bool:
        import sys as _sys
        tokens = raw_argv if raw_argv is not None else _sys.argv[1:]
        return any(tok == flag or tok.startswith(flag + "=") for tok in tokens)

    args = parser.parse_args(argv)
    if args.symmetric_v6_recipe and args.stage != "bc":
        if not _flag_set("--hard-torque-limit-nm"):
            args.hard_torque_limit_nm = 3.0
        if not _flag_set("--mirror-weight"):
            args.mirror_weight = 0.15
        if not _flag_set("--symmetry-reward"):
            args.symmetry_reward = 0.15
        if not _flag_set("--symmetry-scale-rad"):
            args.symmetry_scale_rad = 0.04
        if not _flag_set("--heading-drift-weight"):
            args.heading_drift_weight = 1.2
        if not _flag_set("--heading-drift-scale-rad"):
            args.heading_drift_scale_rad = 0.08
        if not _flag_set("--yaw-rate-weight"):
            args.yaw_rate_weight = 0.6
        if not _flag_set("--yaw-rate-scale-rad-s"):
            args.yaw_rate_scale_rad_s = 0.30
        if not _flag_set("--handoff-y-weight"):
            args.handoff_y_weight = 0.4
        if not _flag_set("--handoff-vy-weight"):
            args.handoff_vy_weight = 0.3
        if not _flag_set("--handoff-axis-weight"):
            args.handoff_axis_weight = 0.5
        if args.handoff_bonus_weight is None:
            args.handoff_bonus_weight = 4.0
        if not _flag_set("--post-capture-speed-limit"):
            args.post_capture_speed_limit = 0.78
        if not _flag_set("--overspeed-penalty"):
            args.overspeed_penalty = 1.5
        if not _flag_set("--learning-rate-schedule"):
            args.learning_rate_schedule = "none" if args.critic_only else "adaptive_kl"
        if not _flag_set("--desired-kl"):
            args.desired_kl = 0.005
        if args.learning_rate is None:
            args.learning_rate = 3.0e-4 if args.critic_only else 1.0e-5
        if args.max_learning_rate is None:
            args.max_learning_rate = 3.0e-4 if args.critic_only else 2.5e-5
        if args.clipping_epsilon is None:
            args.clipping_epsilon = 0.06
        if not _flag_set("--updates-per-batch"):
            args.updates_per_batch = 2 if args.critic_only else 1
        if not _flag_set("--initial-policy-std"):
            args.initial_policy_std = 0.03
        if not _flag_set("--max-kl"):
            args.max_kl = 2.5
        if args.stage in ("semi_stand", "full_stand") and not _flag_set("--reset-vx-range"):
            args.reset_vx_range = (-0.02, 0.16)
        if not _flag_set("--reset-trot-split-rad"):
            args.reset_trot_split_rad = {
                "crouch": 0.10,
                "semi_stand": 0.28,
                "full_stand": 0.48,
            }.get(args.stage, 0.0)
    if not math.isfinite(args.symmetry_reward) or args.symmetry_reward < 0:
        parser.error("--symmetry-reward must be finite and nonnegative")
    if not math.isfinite(args.symmetry_scale_rad) or args.symmetry_scale_rad <= 0:
        parser.error("--symmetry-scale-rad must be finite and positive")
    if not math.isfinite(args.post_capture_speed_limit) or args.post_capture_speed_limit <= 0:
        parser.error("--post-capture-speed-limit must be finite and positive")
    if not math.isfinite(args.overspeed_penalty) or args.overspeed_penalty < 0:
        parser.error("--overspeed-penalty must be finite and nonnegative")
    if args.symmetry_reward > 0 and args.stage == "bc":
        parser.error("--symmetry-reward applies to PPO stages only")
    if args.learning_rate is None:
        args.learning_rate = 1e-6 if args.limit_torque else 2e-5
    if args.num_evals is None and args.limit_torque:
        args.num_evals = 11
    if args.num_evals is not None and args.num_evals < 2:
        parser.error("--num-evals must be >=2")
    if not math.isfinite(args.max_success_drop) or not 0 <= args.max_success_drop <= 1:
        parser.error("--max-success-drop must be in [0, 1]")
    if args.steps is not None and (args.steps < 1 or args.stage == "bc" or args.eval_only):
        parser.error("--steps must be positive and applies only to PPO training")
    if args.static_curriculum and args.stage not in (
            "slightly_open", "crouch", "semi_stand", "full_stand"):
        parser.error("--static-curriculum applies to slightly_open through full_stand")
    if args.startup_data is not None and (args.stage != "bc" or not args.startup_data.is_file()):
        parser.error("--startup-data requires --stage bc and an existing dataset")
    if args.static_eval and (not args.eval_only or args.stage != "compact"):
        parser.error("--static-eval requires --stage compact --eval-only")
    if not args.cem_data.is_file() and not args.dry_run:
        parser.error(f"CEM data does not exist: {args.cem_data}")
    if args.stage != "bc" and args.bc_params is None and not args.dry_run:
        parser.error("PPO stages require --bc-params for the fixed normalizer")
    if args.eval_only and (args.stage == "bc" or args.restore_checkpoint is not None):
        parser.error("--eval-only evaluates BC at a PPO stage without --restore-checkpoint")
    direct_start = (args.static_curriculum or args.symmetric_v6_recipe) and args.stage == "slightly_open"
    if args.stage not in ("bc", "rolling_orbit") and args.restore_checkpoint is None and not args.eval_only and not direct_start:
        parser.error("stages after rolling_orbit must restore the preceding PPO checkpoint")
    if args.stage == "rolling_orbit" and args.restore_checkpoint is not None:
        parser.error("rolling_orbit starts from BC; do not pass --restore-checkpoint")
    if args.initial_policy_std <= 0.001 or args.updates_per_batch < 1:
        parser.error("initial policy std must exceed 0.001; updates must be positive")
    if args.bc_steps < 1 or args.bc_batch_size < 1:
        parser.error("BC step and batch counts must be positive")
    for value, name in (
        (args.learning_rate, "learning rate"),
        (args.bc_learning_rate, "BC learning rate"),
        (args.initial_policy_std, "initial policy std"),
        (args.max_kl, "max KL"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            parser.error(f"{name} must be finite and positive")
    return args


def _controller_qpos_indices(model):
    import mujoco

    result = []
    for name in CONTROLLER_JOINT_NAMES_3D:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"missing controller joint: {name}")
        result.append(int(model.jnt_qposadr[joint_id]))
    return np.asarray(result)


def _train_bc(args, stage_out):
    import flax.linen as linen
    import jax
    import jax.numpy as jp
    import mujoco
    import optax
    from brax.io import model as model_io

    task = StandToRollConfig(
        geometry=args.geometry,
        physics_profile=args.physics_profile,
    )
    center, scale = action_center_and_scale(task)
    model = mujoco.MjModel.from_xml_path(str(model_path_3d(task.geometry)))
    observations, targets = build_cem_bc_dataset(
        args.cem_data,
        controller_qpos_indices=_controller_qpos_indices(model),
        controller_actuator_indices=np.asarray([
            model.actuator(f"{name}_servo").id for name in CONTROLLER_JOINT_NAMES_3D
        ]),
        action_center=center,
        action_scale=scale,
    )
    # A contiguous holdout plus a history-sized gap avoids shared frames.
    split = int(len(observations) * 0.8)
    validation_start = split + 20
    if split < 1 or validation_start >= len(observations):
        raise ValueError("CEM dataset too short for a temporal holdout with a 20-frame gap")
    normalizer = observation_normalizer(observations[:split])
    train_ids = np.arange(split)
    validation_ids = np.arange(validation_start, len(observations))
    startup_ids = None
    startup_validation_ids = np.asarray([], dtype=int)
    if args.startup_data is not None:
        with np.load(args.startup_data) as bank:
            if int(bank["schema_version"]) != 1:
                raise ValueError("Unsupported startup dataset schema")
            startup_obs = np.asarray(bank["observations"], dtype=np.float32)
            startup_actions = np.asarray(bank["actions"], dtype=np.float32)
            episodes = np.asarray(bank["episode_id"])
            startup_mask = np.asarray(bank["startup"], dtype=bool)
            if (not np.allclose(bank["action_center"], center)
                    or not np.allclose(bank["action_scale"], scale)):
                raise ValueError("Startup action mapping differs from actor")
        n = len(startup_obs)
        if (startup_obs.shape != (n, 720) or startup_actions.shape != (n, 12)
                or episodes.shape != (n,) or startup_mask.shape != (n,)
                or not np.isfinite(startup_obs).all() or not np.isfinite(startup_actions).all()
                or np.max(np.abs(startup_actions)) > 1.0):
            raise ValueError("Invalid startup observation/action arrays")
        unique = np.unique(episodes)
        if len(unique) < 5:
            raise ValueError("At least five successful startup episodes required")
        train_episodes = unique[:max(1, int(len(unique) * 0.8))]
        training = np.isin(episodes, train_episodes)
        offset = len(observations)
        startup_ids = offset + np.flatnonzero(training & startup_mask)
        steady_ids = offset + np.flatnonzero(training & ~startup_mask)
        startup_validation_ids = offset + np.flatnonzero(~training & startup_mask)
        if not len(startup_ids) or not len(startup_validation_ids):
            raise ValueError("Startup windows missing in train/held-out episodes")
        train_ids = np.concatenate((train_ids, steady_ids))
        validation_ids = np.concatenate((validation_ids, offset + np.flatnonzero(~training)))
        observations = np.concatenate((observations, startup_obs))
        targets = np.concatenate((targets, startup_actions))
        normalizer = observation_normalizer(observations[np.concatenate((train_ids, startup_ids))])
    initial_params = None
    if args.bc_params is not None:
        normalizer, initial_params = model_io.load_params(args.bc_params)
        if int(normalizer.get("contract_version", 0)) != BC_CONTRACT_VERSION:
            raise ValueError("BC fine-tuning requires v2 parameters")
    normalized = preprocess_observation(np, observations, normalizer)

    class BCPolicy(linen.Module):
        hidden_layers: tuple[int, ...]

        @linen.compact
        def __call__(self, observation):
            value = observation
            for index, width in enumerate(self.hidden_layers):
                value = linen.Dense(width, name=f"hidden_{index}")(value)
                value = linen.elu(value)
            return jp.tanh(linen.Dense(12, name="location")(value))

    policy = BCPolicy(tuple(args.hidden_layers))
    rng = jax.random.PRNGKey(args.seed)
    rng, init_key = jax.random.split(rng)
    params = policy.init(init_key, jp.zeros((1, 720), dtype=jp.float32))
    if initial_params is not None:
        if jax.tree_util.tree_structure(params) != jax.tree_util.tree_structure(initial_params):
            raise ValueError("BC fine-tuning network structure mismatch")
        if any(a.shape != np.shape(b) for a, b in zip(
                jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(initial_params))):
            raise ValueError("BC fine-tuning network widths mismatch")
        params = jax.tree_util.tree_map(jp.asarray, initial_params)
    optimizer = optax.adam(args.bc_learning_rate)
    optimizer_state = optimizer.init(params)

    @jax.jit
    def update(current, opt_state, obs, target):
        def loss_fn(p):
            prediction = policy.apply(p, obs)
            error = prediction - target
            return jp.mean(jp.square(error)), (
                jp.sqrt(jp.mean(jp.square(error))), jp.max(jp.abs(error))
            )
        (loss, diagnostics), gradients = jax.value_and_grad(
            loss_fn, has_aux=True
        )(current)
        updates, next_opt_state = optimizer.update(gradients, opt_state, current)
        return optax.apply_updates(current, updates), next_opt_state, loss, diagnostics

    history = []
    for step in range(args.bc_steps):
        rng, batch_key = jax.random.split(rng)
        if startup_ids is None:
            indices = jp.asarray(train_ids)[jax.random.randint(
                batch_key, (args.bc_batch_size,), 0, len(train_ids))]
        else:
            startup_key, steady_key = jax.random.split(batch_key)
            count = max(1, args.bc_batch_size // 2)
            indices = jp.concatenate((
                jp.asarray(startup_ids)[jax.random.randint(startup_key, (count,), 0, len(startup_ids))],
                jp.asarray(train_ids)[jax.random.randint(steady_key, (args.bc_batch_size - count,), 0, len(train_ids))],
            ))
        params, optimizer_state, loss, diagnostics = update(
            params,
            optimizer_state,
            jp.asarray(normalized)[indices],
            jp.asarray(targets)[indices],
        )
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.bc_steps:
            row = {
                "step": step + 1,
                "loss": float(loss),
                "rmse": float(diagnostics[0]),
                "max_abs_error": float(diagnostics[1]),
            }
            history.append(row)
            if step == 0:
                print("\n  BC update       Loss          RMSE       Max error", flush=True)
            print(f"  {step + 1:>6,}/{args.bc_steps:<6,}  {row['loss']:>11.5g}  "
                  f"{row['rmse']:>11.5f}  {row['max_abs_error']:>11.5f}", flush=True)

    checkpoint = (
        {name: np.asarray(value) for name, value in normalizer.items()},
        jax.tree_util.tree_map(np.asarray, params),
    )
    model_io.save_params(stage_out / "bc_params", checkpoint)
    report = {
        "contract_version": BC_CONTRACT_VERSION,
        "training_samples": len(train_ids) + (len(startup_ids) if startup_ids is not None else 0),
        "startup_training_samples": len(startup_ids) if startup_ids is not None else 0,
        "startup_data": str(args.startup_data) if args.startup_data else None,
        "initialized_from": str(args.bc_params) if args.bc_params else None,
        "validation_samples": len(validation_ids),
        "startup_validation_rmse": (float(jp.sqrt(jp.mean(jp.square(
            policy.apply(params, jp.asarray(normalized[startup_validation_ids]))
            - jp.asarray(targets[startup_validation_ids]))))) if len(startup_validation_ids) else None),
        "validation_rmse": float(jp.sqrt(jp.mean(jp.square(
            policy.apply(params, jp.asarray(normalized[validation_ids]))
            - jp.asarray(targets[validation_ids]))))),
        "samples": int(observations.shape[0]),
        "observation_size": int(observations.shape[1]),
        "action_size": int(targets.shape[1]),
        "cem_data": str(args.cem_data.resolve()),
        "action_center": center.tolist(),
        "action_scale": scale.tolist(),
        "history": history,
    }
    (stage_out / "bc_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _train_ppo(args, stage_out):
    import jax
    import jax.numpy as jp
    import jax.nn as jnn
    from brax.io import model as model_io
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo

    from dillo_mjx.environment_stand_to_roll_3d import (
        make_stand_to_roll_env_3d,
    )

    bc_normalizer, bc_params = model_io.load_params(args.bc_params)
    if args.restore_checkpoint is not None:
        checkpoint = args.restore_checkpoint.resolve()
        config_path = next((parent / "training_config.json"
                            for parent in (checkpoint, *checkpoint.parents)
                            if (parent / "training_config.json").is_file()), None)
        if config_path is None:
            raise ValueError("Restore requires the preceding stage's training_config.json")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        expected = STAND_TO_ROLL_CURRICULUM_STAGES[
            STAND_TO_ROLL_CURRICULUM_STAGES.index(args.stage) - 1]
        if (previous.get("pipeline") != "one_policy_bc_then_snapshot_reset_curriculum_v2"
                or previous.get("stage") not in (expected, args.stage)
                or previous.get("bc_sha256") != hashlib.sha256(args.bc_params.read_bytes()).hexdigest()):
            raise ValueError("Restore must use the same or preceding v2 stage and identical BC normalization/weights")
    if int(bc_normalizer.get("contract_version", 0)) != BC_CONTRACT_VERSION:
        raise ValueError("Legacy BC checkpoint: retrain --stage bc into a new output directory (contract v2)")
    mean = jp.asarray(bc_normalizer["mean"])
    std = jp.asarray(bc_normalizer["std"])
    if (mean.shape != (720,) or std.shape != (720,) or bool(jp.any(std <= 0.0))
            or not bool(jp.all(jp.isfinite(mean))) or not bool(jp.all(jp.isfinite(std)))):
        raise ValueError("BC normalizer must contain positive 720-value mean/std")
    bc_params = jax.tree_util.tree_map(jp.asarray, bc_params)
    task = _capture_task(args)
    if args.static_eval:
        task = replace(task, reset_velocity_noise_rad_s=0.0, snapshot_reset_probability=0.0)
    if args.static_curriculum:
        task = replace(task, reset_velocity_noise_rad_s=0.0,
                       snapshot_reset_probability=0.0, observation_noise_enabled=False)
    train_env = make_stand_to_roll_env_3d(task, matcher_npz=args.cem_data, seed=args.seed)
    eval_env = make_stand_to_roll_env_3d(
        StandToRollConfig(**{**asdict(task), "observation_noise_enabled": False}),
        matcher_npz=args.cem_data,
        seed=args.seed + 10_000,
    )
    if train_env.observation_size != 720 or train_env.action_size != 12:
        raise RuntimeError("stand-to-roll actor contract must be obs=720, action=12")

    def fixed_preprocess(observation, unused_statistics):
        del unused_statistics
        return preprocess_observation(jp, observation, {
            "mean": mean, "std": std, "clip": float(bc_normalizer["clip"]),
        })

    def network_factory(observation_size, action_size, preprocess_observations_fn):
        del preprocess_observations_fn
        networks = ppo_networks.make_ppo_networks(
            observation_size,
            action_size,
            preprocess_observations_fn=fixed_preprocess,
            policy_hidden_layer_sizes=tuple(args.hidden_layers),
            value_hidden_layer_sizes=tuple(args.hidden_layers),
            activation=jnn.elu,
            distribution_type="tanh_normal",
        )
        if args.restore_checkpoint is None:
            original_init = networks.policy_network.init

            def init(key):
                return initialize_ppo_actor_from_bc(
                    jp,
                    original_init(key),
                    bc_params,
                    hidden_layers=tuple(args.hidden_layers),
                    initial_std=args.initial_policy_std,
                )

            networks = replace(
                networks,
                policy_network=replace(networks.policy_network, init=init),
            )
        if args.critic_only:
            orig_apply = networks.policy_network.apply

            def frozen_apply(normalizer, params, observation):
                params = jax.tree_util.tree_map(jax.lax.stop_gradient, params)
                return orig_apply(normalizer, params, observation)

            networks = replace(
                networks,
                policy_network=replace(networks.policy_network, apply=frozen_apply),
            )
        return networks

    preset = dict(PRESETS[args.preset])
    if args.num_evals is not None:
        preset["num_evals"] = args.num_evals
    if args.steps is not None:
        preset["steps"] = args.steps
    if args.eval_only:
        networks = network_factory(720, 12, fixed_preprocess)
        actor = networks.policy_network.init(jax.random.PRNGKey(args.seed))
        def policy(obs):
            logits = networks.policy_network.apply(None, actor, obs)
            return networks.parametric_action_distribution.mode(logits)
        # Check the actual Brax distribution output against the BC forward pass.
        reset = jax.jit(jax.vmap(eval_env.reset))
        step_env = jax.jit(jax.vmap(eval_env.step))
        act = jax.jit(policy)
        state = reset(jax.random.split(jax.random.PRNGKey(args.seed), preset["eval_envs"]))
        value = fixed_preprocess(state.obs, None)
        for i in range(len(args.hidden_layers)):
            layer = bc_params["params"][f"hidden_{i}"]
            value = jnn.elu(value @ layer["kernel"] + layer["bias"])
        layer = bc_params["params"]["location"]
        expected = jp.tanh(value @ layer["kernel"] + layer["bias"])
        error = float(jp.max(jp.abs(act(state.obs) - expected)))
        if not math.isfinite(error) or error > 1e-5:
            raise RuntimeError(f"BC/PPO deterministic output mismatch: {error}")
        alive = jp.ones((preset["eval_envs"],), dtype=bool)
        totals = {name: jp.zeros_like(alive, dtype=jp.float32) for name in state.metrics}
        lengths = jp.zeros_like(alive, dtype=jp.float32)
        for _ in range(task.episode_length):
            state = step_env(state, act(state.obs))
            totals = {name: value + jp.where(alive, state.metrics[name], 0.0)
                      for name, value in totals.items()}
            lengths = lengths + alive
            alive = alive & (~state.done.astype(bool))
        result = {name: float(jp.mean(value)) for name, value in totals.items()}
        result["avg_episode_length"] = float(jp.mean(lengths))
        result["bc_ppo_max_action_error"] = error
        result["reset_velocity_noise_rad_s"] = task.reset_velocity_noise_rad_s
        result["snapshot_reset_probability"] = task.snapshot_reset_probability
        (stage_out / "bc_closed_loop_eval.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    progress_history = []

    def progress(step, metrics):
        row = {"step": int(step)}
        for name, value in metrics.items():
            try:
                row[name] = float(value)
            except (TypeError, ValueError):
                row[name] = float(value.item())
        progress_history.append(row)
        (stage_out / "metrics_history.json").write_text(
            json.dumps(progress_history, indent=2) + "\n", encoding="utf-8")
        kl = row.get("training/kl_mean", 0.0)
        if any(not math.isfinite(v) for v in row.values()) or kl > args.max_kl:
            (stage_out / "training_aborted.json").write_text(
                json.dumps({"reason": "nonfinite metrics or excessive KL", "metrics": row}, indent=2)
                + "\n", encoding="utf-8")
            _print_eval(f"PPO {args.stage} | ABORTED at {int(step):,} steps", row, training=True)
            raise RuntimeError(f"PPO instability at step {step}: KL={kl}; see training_aborted.json")
        percent = min(100.0, 100.0 * int(step) / preset["steps"])
        elapsed = time.perf_counter() - started
        _print_eval(
            f"PPO {args.stage} | {int(step):,}/{preset['steps']:,} ({percent:.1f}%)"
            f" | {elapsed / 60:.1f} min", row, training=True)
        if args.limit_torque:
            baseline = progress_history[0]
            keys = ("eval/episode_captured", "eval/episode_insurance_success")
            if baseline["step"] != 0 or any(key not in baseline or key not in row for key in keys):
                raise RuntimeError("Success guard requires a step-zero capture/insurance evaluation")
            if any(row[key] < baseline[key] - args.max_success_drop for key in keys):
                report = {"reason": "capture or insurance regression from initial policy",
                          "baseline": baseline, "metrics": row,
                          "max_success_drop": args.max_success_drop,
                          "original_checkpoint": str(args.restore_checkpoint),
                          "note": "Training stopped; no automatic rollback. Keep the original checkpoint; intermediate policies require independent evaluation."}
                (stage_out / "training_aborted.json").write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8")
                raise RuntimeError("Success regression: stopped fine-tuning; see training_aborted.json. Keep original checkpoint.")

    train_parameters = inspect.signature(ppo.train).parameters
    kwargs = {}
    if "save_checkpoint_path" in train_parameters:
        kwargs["save_checkpoint_path"] = str((stage_out / "ppo_checkpoint").resolve())
    else:
        raise RuntimeError("Brax PPO must support save_checkpoint_path")
    if "max_grad_norm" in train_parameters:
        kwargs["max_grad_norm"] = 0.5
    if "wrap_env_fn" in train_parameters:
        kwargs["wrap_env_fn"] = wrap_full_reset_brax_env
    if args.restore_checkpoint is not None:
        if "restore_checkpoint_path" not in train_parameters:
            raise RuntimeError("installed Brax PPO cannot restore curriculum checkpoints")
        kwargs["restore_checkpoint_path"] = str(args.restore_checkpoint.resolve())
    if args.clipping_epsilon is not None and "clipping_epsilon" in train_parameters:
        kwargs["clipping_epsilon"] = float(args.clipping_epsilon)
    if args.learning_rate_schedule == "adaptive_kl":
        max_lr = args.max_learning_rate if args.max_learning_rate is not None else args.learning_rate * 2.0
        for k, v in (
            ("learning_rate_schedule", "ADAPTIVE_KL"),
            ("desired_kl", float(args.desired_kl)),
            ("learning_rate_schedule_min_lr", float(args.min_learning_rate)),
            ("learning_rate_schedule_max_lr", float(max_lr)),
        ):
            if k in train_parameters:
                kwargs[k] = v

    from brax.training.agents.ppo import losses as ppo_losses
    from dillo_mjx.walking_deploy_v2 import actor_mirror_consistency_scope

    _, action_scale_vec = action_center_and_scale(task)
    started = time.perf_counter()
    with actor_mirror_consistency_scope(
        ppo_losses,
        weight=0.0 if args.critic_only else float(args.mirror_weight),
        array_module=jp,
        stop_gradient=jax.lax.stop_gradient,
        action_scale=jp.asarray(action_scale_vec, dtype=jp.float32),
    ):
        _, params, final_metrics = ppo.train(
            environment=train_env,
            eval_env=eval_env,
            num_timesteps=preset["steps"],
            episode_length=task.episode_length,
            action_repeat=1,
            num_envs=preset["envs"],
            num_eval_envs=preset["eval_envs"],
            num_evals=preset["num_evals"],
            learning_rate=args.learning_rate,
            entropy_cost=args.entropy_cost,
            discounting=args.discounting,
            reward_scaling=1.0,
            unroll_length=args.unroll_length,
            batch_size=preset["batch_size"],
            num_minibatches=preset["num_minibatches"],
            num_updates_per_batch=args.updates_per_batch,
            normalize_observations=False,
            deterministic_eval=True,
            network_factory=network_factory,
            seed=args.seed,
            progress_fn=progress,
            **kwargs,
        )
    model_io.save_params(stage_out / "params_final", params)
    clean_metrics = {name: float(value) for name, value in (final_metrics or {}).items()}
    capture_rate = clean_metrics.get("eval/episode_captured", 0.0)
    failure_rate = clean_metrics.get("eval/episode_failed", 1.0)
    def selection_key(row):
        capture = row.get("eval/episode_captured", 0.0)
        capture_time = row.get("eval/episode_capture_time_s", 0.0) / max(capture, 1e-12)
        hdg_err = row.get("eval/episode_capture_heading_error_rad", 0.0) / max(capture, 1e-12)
        if args.limit_torque or args.symmetric_v6_recipe or args.heading_drift_weight > 0:
            quality = row.get("eval/episode_reward_handoff_bonus", 0.0) / max(capture, 1e-12)
            return (capture, row.get("eval/episode_insurance_success", 0.0),
                    -hdg_err if capture > 0 else -math.inf,
                    quality,
                    -capture_time if capture > 0 else -math.inf)
        return (capture, row.get("eval/episode_insurance_success", 0.0),
                -capture_time if capture > 0 else -math.inf)

    # Resolve only checkpoint directories that actually exist after training;
    # never assume callback/save ordering or label final parameters as best.
    checkpoint_root = stage_out / "ppo_checkpoint"
    checkpoints = {int(path.name): str(path.resolve()) for path in checkpoint_root.iterdir()
                   if path.is_dir() and path.name.isdigit()}
    evaluated = [row for row in progress_history if "eval/episode_captured" in row]
    saved = [row for row in evaluated if row["step"] in checkpoints]
    best_saved = max(saved, key=selection_key) if saved else None
    best_evaluation = max(evaluated, key=selection_key) if evaluated else None
    best_report = {
        "selection_order": (["capture_rate", "insurance_success_rate", "higher_mean_capture_handoff_bonus",
                             "shorter_mean_capture_time"] if args.limit_torque
                            else ["capture_rate", "insurance_success_rate", "shorter_mean_capture_time"]),
        "best_evaluation": best_evaluation,
        "best_saved_metrics": best_saved,
        "checkpoint": checkpoints[best_saved["step"]] if best_saved else None,
        "note": "Step zero may have no saved checkpoint. params_final always contains the final policy.",
    }
    (stage_out / "best_checkpoint.json").write_text(
        json.dumps(best_report, indent=2) + "\n", encoding="utf-8")
    summary = {
        "stage": args.stage,
        "task": asdict(task),
        "elapsed_s": time.perf_counter() - started,
        "final_metrics": clean_metrics,
        "capture_rate": capture_rate,
        "failure_rate": failure_rate,
        "insurance_success_rate": clean_metrics.get("eval/episode_insurance_success", 0.0),
        "best_checkpoint": best_report,
        "stage_passed": (capture_rate >= 0.80 and failure_rate <= 0.20
                         and clean_metrics.get("eval/episode_insurance_success", 0.0) >= 0.80),
        "next_stage": (
            STAND_TO_ROLL_CURRICULUM_STAGES[
                STAND_TO_ROLL_CURRICULUM_STAGES.index(args.stage) + 1
            ]
            if args.stage != STAND_TO_ROLL_CURRICULUM_STAGES[-1]
            else None
        ),
    }
    (stage_out / "metrics_history.json").write_text(
        json.dumps(progress_history, indent=2) + "\n", encoding="utf-8"
    )
    (stage_out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _capture_task(args):
    # Capture dominates bounded short-roll reward. Keep actor/normalizer ABI.
    base = StandToRollConfig(
        geometry=args.geometry,
        physics_profile=args.physics_profile,
    )
    torque_cap = (
        3.0
        if args.limit_torque
        else float(args.hard_torque_limit_nm)
    )
    handoff_bonus = (
        float(args.handoff_bonus_weight)
        if args.handoff_bonus_weight is not None
        else (2.0 if args.limit_torque else 0.0)
    )
    return replace(stand_to_roll_curriculum_config(args.stage, base=base),
                   torque_hard_limit_nm=torque_cap,
                   physical_roll_capture_enabled=bool(args.symmetric_v6_recipe),
                   bounded_v6_penalties=bool(args.symmetric_v6_recipe),
                   handoff_axis_scale_rad=0.15 if args.symmetric_v6_recipe else 0.05,
                   reward_torque_excess=0.0,
                   reward_lateral_before_capture=0.0,
                   reward_handoff_y=float(args.handoff_y_weight),
                   reward_handoff_vy=float(args.handoff_vy_weight),
                   reward_handoff_axis=float(args.handoff_axis_weight),
                   reward_handoff_bonus=handoff_bonus,
                   reward_heading_drift=float(args.heading_drift_weight),
                   heading_drift_scale_rad=float(args.heading_drift_scale_rad),
                   reward_yaw_rate=float(args.yaw_rate_weight),
                   yaw_rate_scale_rad_s=float(args.yaw_rate_scale_rad_s),
                   reset_forward_velocity_min_m_s=float(args.reset_vx_range[0]),
                   reset_forward_velocity_max_m_s=float(args.reset_vx_range[1]),
                   reset_trot_split_rad=float(args.reset_trot_split_rad),
                   reward_action_symmetry=args.symmetry_reward,
                   action_symmetry_scale_rad=args.symmetry_scale_rad,
                   post_capture_speed_limit_m_s=args.post_capture_speed_limit,
                   reward_post_capture_overspeed=args.overspeed_penalty,
                   load_diagnostics=args.limit_torque,
                   post_capture_turns=args.insurance_turns,
                   reward_capture_bonus=10.0,
                   reward_insurance_bonus=4.0 if args.symmetric_v6_recipe else 2.0,
                   reward_compact_progress=2.5 if args.symmetric_v6_recipe else 0.20,
                   reward_roll_progress=1.2 if args.symmetric_v6_recipe else 0.1,
                   reward_cem_progress=0.25, reward_cem_orbit=0.0,
                   reward_sustain=0.0,
                   reward_wait_capture=0.05 if args.symmetric_v6_recipe else 0.1,
                   reward_lateral=1.0 if args.symmetric_v6_recipe else 0.5,
                   terminate_lateral_m=0.80 if args.symmetric_v6_recipe else 2.0)


def main(argv=None):
    args = parse_args(argv)
    task = None if args.stage == "bc" else _capture_task(args)
    if args.static_eval:
        task = replace(task, reset_velocity_noise_rad_s=0.0, snapshot_reset_probability=0.0)
    if args.static_curriculum:
        task = replace(task, reset_velocity_noise_rad_s=0.0,
                       snapshot_reset_probability=0.0, observation_noise_enabled=False)
    payload = {
        "pipeline": "one_policy_bc_then_snapshot_reset_curriculum_v2",
        "objective": "capture_then_short_roll_v1",
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "stage": args.stage,
        "actor_observation": "train_ppo_deploy 36x20 newest-first",
        "actor_observation_size": ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
        "action_size": STAND_TO_ROLL_ACTION_SIZE,
        "cem_online_control": False,
        "teacher_shaping_annealed": False,
        "task": asdict(task) if task else None,
        "preset": {**PRESETS[args.preset], **({"steps": args.steps} if args.steps is not None else {}),
                   **({"num_evals": args.num_evals} if args.num_evals is not None else {})},
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return payload
    stage_out = args.out / (f"eval_bc_{args.stage}" if args.eval_only else args.stage)
    if stage_out.exists() and any(stage_out.iterdir()):
        raise SystemExit(f"output directory is not empty: {stage_out}")
    configure_cloud_runtime(
        memory_fraction=args.memory_fraction,
        preallocate=False,
        xla_triton=False,
        mujoco_gl=args.mujoco_gl,
        verbose=True,
    )
    stage_out.mkdir(parents=True, exist_ok=True)
    payload["runtime"] = describe_runtime()
    if args.bc_params is not None:
        payload["bc_sha256"] = hashlib.sha256(args.bc_params.read_bytes()).hexdigest()
    (stage_out / "training_config.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    mode = "BC evaluation" if args.eval_only else ("BC training" if args.stage == "bc" else "PPO training")
    print("\n" + "=" * 68)
    print(f"{mode} | {args.stage}")
    if args.stage != "bc":
        p = payload["preset"]
        print(f"  Budget    {p['steps']:,} steps | envs {p['envs']} | eval envs {p['eval_envs']}")
        print(f"  Reset     alpha [{task.reset_alpha_min:.2f}, {task.reset_alpha_max:.2f}]"
              f" | snapshots {task.snapshot_reset_probability:.0%}")
        print(f"  Noise     velocity +/-{task.reset_velocity_noise_rad_s:g}"
              f" | observation {'on' if task.observation_noise_enabled else 'off'}")
    print(f"  Output    {stage_out}")
    print("=" * 68, flush=True)
    result = _train_bc(args, stage_out) if args.stage == "bc" else _train_ppo(args, stage_out)
    if args.stage == "bc":
        print(f"\nBC complete | samples {result['samples']:,}")
        print(f"  Validation RMSE: {result['validation_rmse']:.5f}")
        if result.get("startup_validation_rmse") is not None:
            print(f"  Startup validation RMSE: {result['startup_validation_rmse']:.5f}")
        report_name = "bc_summary.json"
    elif args.eval_only:
        _print_eval(f"BC evaluation complete | {args.stage}", result)
        print(f"  BC/PPO action mismatch: {result['bc_ppo_max_action_error']:.3g}")
        report_name = "bc_closed_loop_eval.json"
    else:
        status = "PASS" if result["stage_passed"] else "NOT PASSED"
        print(f"\nStage {args.stage}: {status} | elapsed {result['elapsed_s'] / 60:.1f} min")
        print(f"  Required: capture >=80%, insurance ({args.insurance_turns} turn(s)) >=80%, failed <=20%")
        print(f"  Best saved checkpoint: {result['best_checkpoint']['checkpoint']}")
        if result["stage_passed"] and result["next_stage"]:
            print(f"  Next stage: {result['next_stage']}")
        report_name = "summary.json"
    print(f"  Full report: {stage_out / report_name}", flush=True)
    return result


if __name__ == "__main__":
    main()
