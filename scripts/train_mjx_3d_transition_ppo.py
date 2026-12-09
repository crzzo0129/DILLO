"""Train the 3-D BRAKE + DEPLOY + STABILIZE transition policy with PPO."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
from dillo_mjx.transition_console import format_transition_eval, summarize_raw_evaluation

from dillo_mjx.config_transition_3d import (
    TRANSITION_ACTOR_OBSERVATION_SIZE_3D,
    TRANSITION_CRITIC_OBSERVATION_SIZE_3D,
    TRANSITION_CURRICULUM_STAGE_NAMES_3D,
    TRANSITION_GEOMETRY_NAMES_3D,
    TRANSITION_PHYSICS_PROFILE_NAMES_3D,
    Transition3DConfig,
    transition_curriculum_config_3d,
    transition_physics_profile_3d,
)
from dillo_mjx.reward_transition_3d import (
    Transition3DRewardConfig, smooth_stand_reward_config_3d,
    smooth_deploy_reward_config_3d,
    smooth_deploy_v3_reward_config_3d,
    guided_absolute_reward_config_3d,
    guided_landing_reward_config_3d,
    guided_hold_reward_config_3d, guided_hold_robust_reward_config_3d,
)
from dillo_mjx.failure_transition_3d import (
    TRANSITION_FAILURE_CAUSE_NAMES_3D,
    transition_failure_breakdown_3d,
    transition_failure_mode_breakdown_3d,
    transition_source_breakdown_3d,
)
from dillo_mjx.runtime import configure_cloud_runtime, describe_runtime
from dillo_mjx.transition_domain_randomization_3d import DR_RANGES
from dillo_mjx.training_transition_3d import (
    TRANSITION_INITIAL_POLICY_STD, TRANSITION_TRAINING_REVISION,
    initialize_transition_actor, transition_scale_logit, transition_curriculum_acceptance,
    resolve_transition_checkpoint,
)
from dillo_mjx.transition_snapshot_cli_3d import (
    add_cycle_selection_arguments, apply_cycle_selection_arguments,
)


PRESETS_TRANSITION_3D = {
    "finetune_1m": {
        "steps": 1_048_576, "envs": 64, "eval_envs": 44, "num_evals": 11,
        "batch_size": 64, "num_minibatches": 4,
    },
    "cpu_smoke": {
        "steps": 1536, "envs": 2, "eval_envs": 2, "num_evals": 2,
        "batch_size": 8, "num_minibatches": 2,
    },
    "smoke": {
        "steps": 131_072,
        "envs": 64,
        "eval_envs": 8,
        "num_evals": 4,
        "batch_size": 64,
        "num_minibatches": 4,
    },
    "4090": {
        "steps": 8_000_000,
        "envs": 512,
        "eval_envs": 64,
        "num_evals": 10,
        "batch_size": 512,
        "num_minibatches": 16,
    },
    "h200": {
        "steps": 16_000_000,
        "envs": 2048,
        "eval_envs": 256,
        "num_evals": 10,
        "batch_size": 1024,
        "num_minibatches": 32,
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=TRANSITION_CURRICULUM_STAGE_NAMES_3D,
        default="walking_start",
    )
    parser.add_argument("--geometry", choices=TRANSITION_GEOMETRY_NAMES_3D,
                        default="rollingquad_2")
    parser.add_argument("--dynamic-roll-to-stand", action="store_true",
                        help="unrestricted recovery followed by continuous standing verification")
    parser.add_argument("--handcrafted-reference-residual", action="store_true",
                        help="zero action follows the 90-degree fast-deploy reference")
    parser.add_argument("--stand-abduction-zero", action="store_true")
    parser.add_argument("--reward-profile", choices=("default", "smooth_stand", "smooth_deploy", "smooth_deploy_v3", "guided_absolute", "guided_landing", "guided_hold", "guided_hold_robust"),
                        default="default")
    parser.add_argument("--reference-deploy-duration", type=float, default=None,
                        help="deployment window in seconds (v3: 0.30; other profiles: 0.15)")
    parser.add_argument("--reference-residual-scale", type=float, default=0.35)
    parser.add_argument("--target-rate-limits", type=float, nargs=3, metavar=("ABD", "HIP", "KNEE"),
                        help="rad/s per joint type; guided_absolute defaults to 6 16 16")
    parser.add_argument("--robustness", choices=("none", "mild", "deploy_dr"), default="none",
                        help="deploy_dr: mild physical model DR, no pushes; mild: legacy push experiment")
    parser.add_argument("--eval-perturbations", action="store_true",
                        help="eval-only stress test with selected robustness and sensor noise")
    parser.add_argument("--roll-snapshots", type=Path)
    parser.add_argument("--eval-roll-snapshots", type=Path,
                        help="held-out reference trajectories, required for dynamic snapshot training")
    parser.add_argument("--snapshot-tail-fraction", type=float, default=1.0)
    parser.add_argument("--terrain-max-height", type=float, default=0.0,
                        help="rough heightfield max height in meters (0.0 keeps flat floor)")
    parser.add_argument("--snapshot-speed-scale-min", type=float, default=1.0,
                        help="minimum velocity multiplier U[min, 1.05] applied to roll snapshots")
    parser.add_argument("--snapshot-tilt-jitter-rad", type=float, default=0.0,
                        help="small roll/pitch orientation jitter amplitude in radians on snapshots")
    add_cycle_selection_arguments(parser)
    parser.add_argument("--preset", choices=tuple(PRESETS_TRANSITION_3D), default="smoke")
    parser.add_argument(
        "--physics-profile",
        choices=TRANSITION_PHYSICS_PROFILE_NAMES_3D,
        default="newton4",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/mjx_3d_transition_ppo")
    )
    parser.add_argument("--restore-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--eval-only", action="store_true",
        help="load frozen Transition weights and run independent episodes without PPO updates",
    )
    parser.add_argument(
        "--eval-params", type=Path, default=None,
        help="params_final/params_best file for --eval-only (alternative to an Orbax checkpoint)",
    )
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--save-rollouts", action="store_true",
                        help="save each eval-only episode as a renderable rollout NPZ")
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--entropy-cost", type=float, default=3.0e-4)
    parser.add_argument("--initial-policy-std", type=float, default=TRANSITION_INITIAL_POLICY_STD,
                        help="fresh actor pre-tanh std; never changes restored weights")
    parser.add_argument("--discounting", type=float, default=0.985)
    parser.add_argument("--unroll-length", type=int, default=24)
    parser.add_argument("--updates-per-batch", type=int, default=4)
    parser.add_argument("--hidden-layers", type=int, nargs="+", default=(256, 256, 128))
    parser.add_argument("--memory-fraction", type=float, default=0.90)
    parser.add_argument("--mujoco-gl", default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def build_task(args) -> Transition3DConfig:
    if args.reward_profile in ("smooth_stand", "smooth_deploy", "smooth_deploy_v3", "guided_absolute", "guided_landing", "guided_hold", "guided_hold_robust") and (
        not args.dynamic_roll_to_stand or args.handcrafted_reference_residual
    ):
        raise ValueError("smoothing profiles require absolute dynamic Roll to Stand")
    if args.eval_perturbations and (not args.eval_only or args.robustness == "none"):
        raise ValueError("--eval-perturbations requires --eval-only --robustness mild")
    if args.robustness != "none" and (not args.dynamic_roll_to_stand or args.handcrafted_reference_residual):
        raise ValueError("robustness requires absolute dynamic Roll to Stand")
    allowed_training_geometry = (
        ("rollingquad_2_abd10_no_self_collision",)
        if args.handcrafted_reference_residual
        # Absolute (non-residual) Roll to Stand may train on the analytic
        # primitive model OR the abd10 no-self-collision mesh. The mesh variant
        # is the deployment Option B path that reuses the existing handoff bank
        # and the "model unchanged" requirement; it is guarded only against the
        # unrelated plain rollingquad_2 walking mesh.
        else ("rollingquad_2_primitive", "rollingquad_2_abd10_no_self_collision", "rollingquad_2_abd10_convex", "rollingquad_2_primitive_abd10")
    )
    if args.dynamic_roll_to_stand and args.geometry not in allowed_training_geometry and not args.eval_only:
        if args.handcrafted_reference_residual:
            raise ValueError(
                "handcrafted Roll to Stand requires the abd10 no-self-collision model"
            )
        raise ValueError(
            "Roll to Stand training requires the primitive or abd10 no-self-collision geometry"
        )
    task = transition_curriculum_config_3d(
        args.stage, Transition3DConfig(
            geometry=args.geometry, curriculum_stage=args.stage,
            dynamic_roll_to_stand=args.dynamic_roll_to_stand,
            handcrafted_reference_residual=args.handcrafted_reference_residual,
            stand_abduction_zero=args.stand_abduction_zero,
            reference_deploy_duration_s=(args.reference_deploy_duration
                if args.reference_deploy_duration is not None else
                0.30 if args.reward_profile in ("smooth_deploy_v3", "guided_absolute", "guided_landing", "guided_hold", "guided_hold_robust") else 0.15),
            target_rate_limits_rad_s=(tuple(args.target_rate_limits) * 4
                if args.target_rate_limits is not None else
                (6.0,) * 12 if args.reward_profile in ("guided_hold", "guided_hold_robust") else
                (6.0, 16.0, 16.0) * 4 if args.reward_profile in ("guided_absolute", "guided_landing") else ()),
            reference_residual_scale=args.reference_residual_scale,
            physics_timestep=0.001 if args.dynamic_roll_to_stand else Transition3DConfig().physics_timestep,
            ready_hold_s=1.0 if args.dynamic_roll_to_stand else 0.40,
            episode_length=500 if args.dynamic_roll_to_stand else 350,
            # Match scripts/train_ppo_deploy.py exactly for the actor ABI.
            observation_noise_velocity=0.20 if args.handcrafted_reference_residual else 0.05,
            observation_noise_gravity=0.05 if args.handcrafted_reference_residual else 0.02,
            observation_noise_joint_position=0.01,
            roll_snapshots_path=str(args.roll_snapshots.resolve())
            if args.roll_snapshots else None,
            snapshot_tail_fraction=args.snapshot_tail_fraction,
            terrain_max_height_m=args.terrain_max_height,
            snapshot_speed_scale_min=args.snapshot_speed_scale_min,
            snapshot_tilt_jitter_rad=args.snapshot_tilt_jitter_rad,
        )
    )
    if args.terrain_max_height > 0.0:
        task = replace(
            task,
            ready_upright_tilt_rad=0.30,
            ready_root_height_min_m=0.115,
            ready_root_height_max_m=0.213,
            stabilize_failure_root_height_min_m=0.10,
            failure_root_height_min_m=0.08,
        )
    if args.robustness == "deploy_dr":
        task = replace(task, domain_randomization=True, push_acceleration_m_s2=0.0)
    if args.robustness == "mild":
        task = replace(task, push_acceleration_m_s2=0.4,
                       observation_noise_velocity=0.075, observation_noise_gravity=0.025,
                       observation_noise_joint_position=0.012)
    return transition_physics_profile_3d(
        args.physics_profile, apply_cycle_selection_arguments(task, args))


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(value.item())


def make_transition_networks(observation_size, action_size,
                             preprocess_observations_fn, *, hidden_layers=(256, 256, 128),
                             initial_std=TRANSITION_INITIAL_POLICY_STD):
    """One shared actor architecture for PPO and cloud export parity tests."""
    from brax.training.agents.ppo import networks as ppo_networks
    import jax.nn as jnn
    import jax.numpy as jp
    transition_scale_logit(initial_std)
    nets = ppo_networks.make_ppo_networks(
        observation_size, action_size,
        preprocess_observations_fn=preprocess_observations_fn,
        policy_hidden_layer_sizes=tuple(hidden_layers),
        value_hidden_layer_sizes=tuple(hidden_layers),
        activation=jnn.elu,
        policy_obs_key="state", value_obs_key="privileged_state",
    )
    original_init = nets.policy_network.init

    def init(key):
        return initialize_transition_actor(
            jp, original_init(key), hidden_layers, action_size, initial_std)

    return replace(nets, policy_network=replace(nets.policy_network, init=init))


def evaluate_transition_policy(env, policy, *, count, seed, rollout_dir=None):
    """Evaluate frozen weights in independent raw-environment episodes.

    This deliberately bypasses PPO training and its auto-reset wrapper.  Every
    terminal metric is accumulated once per lane, which makes phase/cycle
    conditional rates auditable from the saved arrays.
    """
    import jax

    if getattr(env, "fixed_snapshot_evaluation", False):
        count = int(env.roll_snapshots["qpos"].shape[0])
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    if getattr(env, "fixed_snapshot_evaluation", False):
        import jax.numpy as jp
        state = jax.jit(jax.vmap(env.reset_from_snapshot_index))(keys, jp.arange(count))
    else:
        state = jax.jit(jax.vmap(env.reset))(keys)
    recorded = []
    if rollout_dir is not None:
        recorded.append(jax.device_get((state.pipeline_state.qpos,
                                       state.pipeline_state.qvel,
                                       state.pipeline_state.ctrl)))

    def one_step(single_state, key):
        action = policy(single_state.obs, key)[0]
        return env.step(single_state, action)

    batched_step = jax.jit(jax.vmap(one_step))
    totals = {name: np.zeros(count, dtype=np.float64)
              for name in env._zero_metrics()}
    active = np.ones(count, dtype=bool)
    terminal_step = np.zeros(count, dtype=np.int32)
    for step_index in range(env.config.episode_length):
        step_keys = jax.random.split(
            jax.random.fold_in(jax.random.PRNGKey(seed + 1), step_index), count
        )
        next_state = batched_step(state, step_keys)
        if rollout_dir is not None:
            recorded.append(jax.device_get((next_state.pipeline_state.qpos,
                                           next_state.pipeline_state.qvel,
                                           next_state.pipeline_state.ctrl)))
        metrics = jax.device_get(next_state.metrics)
        for name in totals:
            values = np.asarray(metrics[name], dtype=np.float64)
            totals[name] += values * active
        done = np.asarray(jax.device_get(next_state.done)) > 0
        newly_done = active & done
        terminal_step[newly_done] = step_index + 1
        active &= ~done
        state = next_state
        if step_index % 50 == 49:
            print(
                f"[transition eval-only] step={step_index + 1}/"
                f"{env.config.episode_length} active={int(active.sum())}/{count}",
                flush=True,
            )
        if not active.any():
            break

    means = {
        "eval/episode_" + name: float(values.mean())
        for name, values in totals.items()
    }
    success = totals["transition_success"] > 0
    failed = totals["failed"] > 0
    timeout = totals["timeout"] > 0
    report = {
        "episodes": count,
        "seed": seed,
        "success_rate": float(success.mean()),
        "failure_rate": float(failed.mean()),
        "timeout_rate": float(timeout.mean()),
        "outcome_consistency_error": float(
            success.mean() + failed.mean() + timeout.mean() - 1.0
        ),
        "mean_episode_length": float(terminal_step.mean()),
        "incomplete_episodes": int(active.sum()),
        "failure_breakdown": transition_failure_breakdown_3d(means),
        "failure_mode_breakdown": transition_failure_mode_breakdown_3d(means),
        "source_breakdown": transition_source_breakdown_3d(
            means, phase_bins=env.source_phase_bins, cycles=env.source_cycles,
            episode_count=count,
        ),
        "passes_nominal_curriculum_thresholds": bool(
            success.mean() >= 0.9 and failed.mean() <= 0.05
            and timeout.mean() <= 0.05 and not active.any()
        ),
        "policy_updates": 0,
    }
    arrays = {**totals, "terminal_step": terminal_step,
              "recorded_steps": np.where(terminal_step > 0, terminal_step, step_index + 1)}
    report["metrics"] = summarize_raw_evaluation(arrays)
    report["mean_episode_length"] = report["metrics"]["eval/avg_episode_length"]
    if rollout_dir is not None:
        rollout_dir = Path(rollout_dir)
        rollout_dir.mkdir(parents=True, exist_ok=True)
        trajectories = [np.stack([frame[i] for frame in recorded]) for i in range(3)]
        for lane in range(count):
            end = int(terminal_step[lane]) + 1 if terminal_step[lane] else len(recorded)
            np.savez_compressed(
                rollout_dir / f"episode_{lane:03d}.npz",
                **{name: values[:end, lane] for name, values in
                   zip(("qpos", "qvel", "ctrl"), trajectories)},
                control_dt=env.config.control_timestep,
                success=success[lane], failed=failed[lane], timeout=timeout[lane],
            )
        report["rollout_directory"] = str(rollout_dir)
    return report, arrays


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.save_rollouts and not args.eval_only:
        raise SystemExit("--save-rollouts requires --eval-only")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise SystemExit("--learning-rate must be positive")
    if not math.isfinite(args.entropy_cost) or args.entropy_cost < 0:
        raise SystemExit("--entropy-cost must be finite and nonnegative")
    transition_scale_logit(args.initial_policy_std)
    if args.unroll_length < 1 or args.updates_per_batch < 1:
        raise SystemExit("rollout and update lengths must be positive")
    if args.eval_envs < 1:
        raise SystemExit("--eval-envs must be positive")
    if args.eval_only:
        if (args.restore_checkpoint is None) == (args.eval_params is None):
            raise SystemExit(
                "--eval-only requires exactly one of --restore-checkpoint or --eval-params"
            )
    elif args.eval_params is not None:
        raise SystemExit("--eval-params is only valid with --eval-only")

    task = build_task(args)
    if task.dynamic_roll_to_stand and args.stage.startswith("brake_") and not args.eval_only and not args.dry_run:
        if args.eval_roll_snapshots is None:
            raise SystemExit("dynamic training requires --eval-roll-snapshots collected with an independent seed")
        if args.roll_snapshots and args.eval_roll_snapshots.resolve() == args.roll_snapshots.resolve():
            raise SystemExit("training and evaluation snapshot banks must be distinct trajectories")
    if args.stage.startswith("brake_") and not args.roll_snapshots and not args.dry_run:
        raise SystemExit("BRAKE stages require --roll-snapshots; no synthetic "
                         "or artificially slowed fallback is used")
    reward = Transition3DRewardConfig()
    if task.dynamic_roll_to_stand:
        # Impact force is not measured by the legacy MJX implementation.
        # Do not advertise an effective impact penalty until it is implemented.
        reward = replace(reward, brake_speed=0.0, brake_progress=0.0,
                         brake_capture=0.0, stabilize_pose=0.0,
                         nonfoot_contact=0.0, impact=0.0)
    if args.reward_profile == "smooth_stand":
        reward = smooth_stand_reward_config_3d()
    elif args.reward_profile == "smooth_deploy":
        reward = smooth_deploy_reward_config_3d()
    elif args.reward_profile == "smooth_deploy_v3":
        reward = smooth_deploy_v3_reward_config_3d()
    elif args.reward_profile == "guided_absolute":
        reward = guided_absolute_reward_config_3d()
    elif args.reward_profile == "guided_landing":
        reward = guided_landing_reward_config_3d()
    elif args.reward_profile == "guided_hold":
        reward = guided_hold_reward_config_3d()
    elif args.reward_profile == "guided_hold_robust":
        reward = guided_hold_robust_reward_config_3d()
    preset = dict(PRESETS_TRANSITION_3D[args.preset])
    if args.preset == "finetune_1m":
        if args.eval_roll_snapshots is None:
            raise SystemExit("finetune_1m requires --eval-roll-snapshots for exhaustive evaluation")
        with np.load(args.eval_roll_snapshots, allow_pickle=False) as bank:
            preset["eval_envs"] = len(bank["qpos"])
    stage_out = args.out / args.stage
    payload = {
        "training_revision": TRANSITION_TRAINING_REVISION,
        "contract_version": "transition_neural_controller_36x20_v3",
        "actor_observation_size": TRANSITION_ACTOR_OBSERVATION_SIZE_3D,
        "critic_observation_size": TRANSITION_CRITIC_OBSERVATION_SIZE_3D,
        "actor_activation": "elu",
        "actor_distribution": "default_tanh_normal",
        "control": ("90deg linear-reference plus residual; ABD=0 stand"
                    if task.handcrafted_reference_residual else
                    "dynamic roll-to-stand; no brake gate; 1s stand + 2s verification")
                   if task.dynamic_roll_to_stand else "one policy; fixed Walking action center; no external brake",
        "reset_source": "roll_snapshots" if args.stage.startswith("brake_")
                        else "walking_start_neighborhood",
        "task": asdict(task),
        "eval_roll_snapshots": str(args.eval_roll_snapshots.resolve()) if args.eval_roll_snapshots else None,
        "reward": asdict(reward),
        "reward_profile": args.reward_profile,
        "robustness": args.robustness,
        "domain_randomization_ranges": (DR_RANGES if task.domain_randomization else None),
        "eval_perturbations": args.eval_perturbations,
        "evaluation_sampling": "fixed_all_snapshots" if args.preset == "finetune_1m" else "random",
        "training": {
            **preset,
            "learning_rate": args.learning_rate,
            "entropy_cost": args.entropy_cost,
            "discounting": args.discounting,
            "unroll_length": args.unroll_length,
            "updates_per_batch": args.updates_per_batch,
            "hidden_layers": list(args.hidden_layers),
            "initial_policy_std": args.initial_policy_std,
            "actor_init": "zero_location_fixed_small_initial_scale",
            "episode_reset": "full_task_state_with_fresh_rng",
        },
        "run_mode": "evaluation_only" if args.eval_only else "training",
        "eval_only": {
            "episodes": args.eval_envs,
            "seed": args.eval_seed if args.eval_seed is not None else args.seed + 20_000,
            "params": str(args.eval_params.resolve()) if args.eval_params else None,
            "policy_updates": 0,
        } if args.eval_only else None,
        "restore_checkpoint": (
            str(args.restore_checkpoint.resolve())
            if args.restore_checkpoint is not None
            else None
        ),
        "curriculum_order": list(TRANSITION_CURRICULUM_STAGE_NAMES_3D),
        "curriculum_next_stage": (
            TRANSITION_CURRICULUM_STAGE_NAMES_3D[
                TRANSITION_CURRICULUM_STAGE_NAMES_3D.index(args.stage) + 1
            ]
            if args.stage != TRANSITION_CURRICULUM_STAGE_NAMES_3D[-1]
            else None
        ),
        "seed": args.seed,
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    if args.restore_checkpoint is not None:
        requested = args.restore_checkpoint
        args.restore_checkpoint = resolve_transition_checkpoint(requested)
        payload["restore_checkpoint_requested"] = str(requested.resolve())
        payload["restore_checkpoint"] = str(args.restore_checkpoint)
        print(f"[restore Transition] {args.restore_checkpoint}", flush=True)
    if args.eval_params is not None:
        args.eval_params = args.eval_params.resolve()
        if not args.eval_params.is_file():
            raise ValueError(f"evaluation params file does not exist: {args.eval_params}")
        payload["eval_only"]["params"] = str(args.eval_params)

    if stage_out.exists() and any(stage_out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {stage_out}. "
                         "Use a new --out; existing weights/logs will not be overwritten.")

    # Validate cycle/phase coverage before importing JAX or creating outputs.
    if args.stage.startswith("brake_"):
        from scripts.inspect_transition_roll_snapshots import inspect_bank
        if task.dynamic_roll_to_stand and not args.eval_only:
            from dillo_mjx.reference_bank_contract_3d import validate_reference_split
            payload["reference_split"] = validate_reference_split(
                args.roll_snapshots, args.eval_roll_snapshots, task)
        payload["snapshot_selection"] = inspect_bank(args.roll_snapshots, task)
        if args.eval_roll_snapshots:
            payload["eval_snapshot_selection"] = inspect_bank(args.eval_roll_snapshots, task)
        selection = payload["snapshot_selection"]
        print(f"[ROLL snapshots] samples={selection.get('selected_samples')} "
              f"selection={selection.get('selection')} "
              f"coverage={selection.get('coverage_complete')} "
              f"velocities_modified={selection.get('velocities_modified')}", flush=True)

    configure_cloud_runtime(
        memory_fraction=args.memory_fraction,
        mujoco_gl=args.mujoco_gl,
        verbose=True,
    )
    from brax.io import model as model_io

    from dillo_mjx.environment_transition_3d import (
        make_brax_transition_env_3d,
    )
    if not args.eval_only:
        from brax.training.agents.ppo import train as ppo
        from dillo_mjx.wrappers_transition_3d import wrap_transition_3d
        if "wrap_env_fn" not in inspect.signature(ppo.train).parameters:
            raise SystemExit("Installed Brax must support wrap_env_fn for full Transition resets")

    payload["runtime"] = describe_runtime()
    if args.robustness == "deploy_dr":
        print(f"[DR] deploy_dr | no pushes | eval={'DR' if args.eval_perturbations else 'nominal'}", flush=True)
        print(f"  model ranges: {DR_RANGES}", flush=True)
    elif args.robustness != "none":
        print(f"[robustness] {args.robustness} | push <= {task.push_acceleration_m_s2:g}m/s2 "
              f"for {task.push_duration_s:g}s | probability={task.push_probability:.0%} "
              f"onset={task.push_start_range_s}s | "
              f"eval={'perturbed + sensor noise' if args.eval_perturbations else 'clean'}",
              flush=True)
    stage_out.mkdir(parents=True, exist_ok=True)
    (stage_out / "training_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if "snapshot_selection" in payload:
        (stage_out / "snapshot_selection.json").write_text(
            json.dumps(payload["snapshot_selection"], indent=2) + "\n", encoding="utf-8")
    eval_env = make_brax_transition_env_3d(
        replace(task, observation_noise_enabled=args.eval_perturbations,
                domain_randomization=task.domain_randomization and args.eval_perturbations,
                push_acceleration_m_s2=task.push_acceleration_m_s2 if args.eval_perturbations else 0.0,
                roll_snapshots_path=str(args.eval_roll_snapshots.resolve())
                if args.eval_roll_snapshots else task.roll_snapshots_path),
        reward_config=reward, seed=args.seed + 10_000
    )
    train_env = None if args.eval_only else make_brax_transition_env_3d(
        task, reward_config=reward, seed=args.seed
    )
    eval_env.fixed_snapshot_evaluation = args.preset == "finetune_1m"
    if eval_env.fixed_snapshot_evaluation:
        preset["eval_envs"] = int(eval_env.roll_snapshots["qpos"].shape[0])
    from dillo_mjx.deployment_transition_3d import transition_controller_metadata_3d
    (stage_out / "deployment_config.json").write_text(
        json.dumps(transition_controller_metadata_3d(eval_env.mj_model, task),
                   indent=2) + "\n", encoding="utf-8")

    def network_factory(observation_size, action_size, preprocess_observations_fn):
        return make_transition_networks(
            observation_size, action_size, preprocess_observations_fn,
            hidden_layers=args.hidden_layers, initial_std=args.initial_policy_std)

    if args.eval_only:
        from brax.training.acme import running_statistics
        from brax.training.agents.ppo import networks as ppo_networks
        networks = network_factory(
            eval_env.observation_size, eval_env.action_size,
            running_statistics.normalize,
        )
        if args.eval_params is not None:
            params = model_io.load_params(args.eval_params)
            parameter_source = str(args.eval_params)
        else:
            from brax.training.agents.ppo import checkpoint as ppo_checkpoint
            params = ppo_checkpoint.load(str(args.restore_checkpoint))
            parameter_source = str(args.restore_checkpoint)
        policy = ppo_networks.make_inference_fn(networks)(params, deterministic=True)
        eval_seed = args.eval_seed if args.eval_seed is not None else args.seed + 20_000
        started = time.perf_counter()
        report, arrays = evaluate_transition_policy(
            eval_env, policy, count=args.eval_envs, seed=eval_seed,
            rollout_dir=stage_out / "rollouts" if args.save_rollouts else None,
        )
        report.update(
            stage=args.stage,
            training_revision=TRANSITION_TRAINING_REVISION,
            parameter_source=parameter_source,
            elapsed_s=time.perf_counter() - started,
            snapshot_selection=payload.get("snapshot_selection"),
        )
        (stage_out / "evaluation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        np.savez_compressed(stage_out / "evaluation_arrays.npz", **arrays)
        eval_metrics = report["metrics"]
        print(format_transition_eval(0, eval_metrics, stage=args.stage,
              control_dt=task.control_timestep, source_report=report["source_breakdown"]), flush=True)
        print(f"[evaluation saved] {stage_out / 'evaluation.json'}", flush=True)
        if args.save_rollouts:
            print(f"[rollouts saved] {stage_out / 'rollouts'}", flush=True)
        return report

    history = []

    def progress(step, metrics):
        clean = {name: _float(value) for name, value in metrics.items()}
        history.append({"step": int(step), **clean})
        source_report = transition_source_breakdown_3d(
            clean, phase_bins=eval_env.source_phase_bins,
            cycles=eval_env.source_cycles, episode_count=preset["eval_envs"],
        )
        print(format_transition_eval(step, clean, stage=args.stage,
              control_dt=task.control_timestep, source_report=source_report), flush=True)

    checkpoint_kwargs = {}
    train_parameters = inspect.signature(ppo.train).parameters
    if "save_checkpoint_path" in train_parameters:
        checkpoint_kwargs["save_checkpoint_path"] = str(
            (stage_out / "ppo_checkpoint").resolve()
        )
    if args.restore_checkpoint is not None:
        if "restore_checkpoint_path" not in train_parameters:
            raise SystemExit("Installed Brax cannot restore PPO checkpoints")
        checkpoint_kwargs["restore_checkpoint_path"] = str(
            args.restore_checkpoint.resolve()
        )

    print(
        f"[transition PPO] stage={args.stage} preset={args.preset} "
        f"steps={preset['steps']:,} envs={preset['envs']} "
        f"eval_envs={preset['eval_envs']} reward={args.reward_profile}",
        flush=True,
    )
    started = time.perf_counter()
    _, params, final_metrics = ppo.train(
        environment=train_env,
        eval_env=eval_env,
        wrap_env_fn=wrap_transition_3d,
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
        normalize_observations=True,
        deterministic_eval=True,
        network_factory=network_factory,
        seed=args.seed,
        progress_fn=progress,
        **checkpoint_kwargs,
    )
    model_io.save_params(stage_out / "params_final", params)
    (stage_out / "metrics_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    acceptance = transition_curriculum_acceptance(history)
    clean_final_metrics = {
        name: _float(value) for name, value in (final_metrics or {}).items()
    }
    summary = {
        "stage": args.stage,
        "training_revision": TRANSITION_TRAINING_REVISION,
        "elapsed_s": time.perf_counter() - started,
        "params": str((stage_out / "params_final").resolve()),
        "final_metrics": clean_final_metrics,
        "failure_breakdown": transition_failure_breakdown_3d(clean_final_metrics),
        "failure_mode_breakdown": transition_failure_mode_breakdown_3d(
            clean_final_metrics
        ),
        "source_breakdown": transition_source_breakdown_3d(
            clean_final_metrics, phase_bins=eval_env.source_phase_bins,
            cycles=eval_env.source_cycles, episode_count=preset["eval_envs"],
        ),
        "curriculum_next_stage": payload["curriculum_next_stage"],
        "stage_passed": acceptance["passed"],
        "snapshot_selection": payload.get("snapshot_selection"),
        "acceptance": acceptance,
        "next_stage": payload["curriculum_next_stage"] if acceptance["passed"] else None,
    }
    (stage_out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    status = "PASS" if acceptance["passed"] else "NOT PASSED"
    print(f"\n[result] {status} | elapsed {summary['elapsed_s'] / 60:.1f} min"
          f" | checked steps {acceptance['evaluated_steps']}", flush=True)
    if acceptance["reasons"]:
        print("  reasons: " + ", ".join(acceptance["reasons"]), flush=True)
    print(f"  weights: {stage_out / 'params_final'}\n"
          f"  summary: {stage_out / 'summary.json'}\n"
          f"  history: {stage_out / 'metrics_history.json'}", flush=True)


if __name__ == "__main__":
    main()
