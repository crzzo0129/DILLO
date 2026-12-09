"""Dependency-light configuration for the 3-D roll-to-walk transition task."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
import math
from dillo_mjx.deployment_rolling_3d import (
    ROLLING_DEPLOY_SINGLE_OBSERVATION_SIZE_3D,
    ROLLING_DEPLOY_OBSERVATION_HISTORY_3D,
    HARDWARE_POLICY_FREQUENCY_HZ_3D,
)


TRANSITION_GEOMETRY_NAMES_3D = (
    "rollingquad_2", "rollingquad_2_primitive",
    "rollingquad_2_abd10_no_self_collision",
    "rollingquad_2_abd10_convex",
    "rollingquad_2_primitive_abd10",
)
TRANSITION_PHYSICS_PROFILE_NAMES_3D = ("accurate", "newton4", "cg12", "cg12_dt2")
TRANSITION_CURRICULUM_STAGE_NAMES_3D = (
    "walking_start",
    "deploy_near_stand",
    "deploy_capture",
    "brake_early",
    "brake_later",
    "brake_full",
)

TRANSITION_ACTION_SIZE_3D = 12
TRANSITION_SINGLE_OBSERVATION_SIZE_3D = ROLLING_DEPLOY_SINGLE_OBSERVATION_SIZE_3D
TRANSITION_OBSERVATION_HISTORY_3D = ROLLING_DEPLOY_OBSERVATION_HISTORY_3D
TRANSITION_ACTOR_OBSERVATION_SIZE_3D = (
    TRANSITION_SINGLE_OBSERVATION_SIZE_3D * TRANSITION_OBSERVATION_HISTORY_3D
)
TRANSITION_CRITIC_OBSERVATION_SIZE_3D = 86


class TransitionMode3D(IntEnum):
    """Internal modes owned by one transition policy."""

    BRAKE = 0
    DEPLOY = 1
    STABILIZE = 2
    READY = 3


@dataclass(frozen=True)
class Transition3DConfig:
    """Task, curriculum, and deployment-gate constants.

    Twelve actions are centered on the Walking startup pose in ALL modes.
    Curriculum changes initial states, never plays a braking/deployment motion.
    """

    geometry: str = "rollingquad_2"
    dynamic_roll_to_stand: bool = False
    handcrafted_reference_residual: bool = False
    stand_abduction_zero: bool = False
    reference_deploy_duration_s: float = 0.15
    reference_residual_scale: float = 0.35
    target_rate_limits_rad_s: tuple[float, ...] = ()
    stand_verification_s: float = 2.0
    physics_profile: str = "newton4"
    curriculum_stage: str = "walking_start"
    walking_start_keyframe: str = "stand"
    # train_ppo_deploy.DeployEnv: NOMINAL_H + 0.0005, identity quaternion,
    # DEFAULT_POSE and zero qvel. No settling or invented intermediate pose.
    walking_start_height_offset_m: float = 0.0005
    # Current ROS manager 520 Hz / repeat_action 10 = nominal 52 Hz inference.
    physics_timestep: float = 1.0 / (HARDWARE_POLICY_FREQUENCY_HZ_3D * 20)
    action_repeat: int = 20
    episode_length: int = 350
    solver_name: str = "newton"
    integrator_name: str = "implicitfast"
    cone_name: str = "elliptic"
    jacobian_name: str = "dense"
    solver_iterations: int = 4
    solver_ls_iterations: int = 4
    geom_friction_scale: float = 1.0
    floor_friction_scale: float = 1.0
    floor_contact_friction_override: bool = False
    body_mass_scale: float = 1.0
    body_mass_left_scale: float = 1.0
    body_mass_right_scale: float = 1.0
    actuator_gain_scale: float = 1.0
    disable_root_damping: bool = True

    # Fixed per-joint symmetric scale, then joint-limit clipping: same as C++.
    action_range_fraction: float = 1.0

    brake_timeout_s: float = 2.5
    deploy_timeout_s: float = 3.0
    deploy_gate_linear_speed_m_s: float = 0.35
    deploy_gate_angular_speed_rad_s: float = 2.5
    deploy_gate_tilt_rad: float = 1.20
    deploy_gate_hold_s: float = 0.08
    stabilize_min_s: float = 0.25
    ready_hold_s: float = 0.40
    ready_linear_speed_m_s: float = 0.12
    ready_angular_speed_rad_s: float = 0.45
    ready_upright_tilt_rad: float = 0.22
    ready_joint_error_rad: float = 0.20
    ready_root_height_min_m: float = 0.1280029248
    ready_root_height_max_m: float = 0.1930029248
    ready_min_foot_contacts: int = 3
    failure_root_height_min_m: float = 0.09
    failure_root_height_max_m: float = 0.55
    # Debounced STABILIZE-only guard; shell contact is allowed during BRAKE
    # and DEPLOY. These are simulation termination rules, not hardware estop.
    stabilize_failure_grace_s: float = 0.30
    stabilize_bad_support_hold_s: float = 0.25
    stabilize_failure_root_height_min_m: float = 0.12
    stabilize_failure_joint_error_rad: float = 0.65
    stabilize_failure_tilt_rad: float = 0.65
    stabilize_failure_min_foot_contacts: int = 2

    # Reset distributions are overwritten by transition_curriculum_config_3d.
    reset_start_mode: int = int(TransitionMode3D.STABILIZE)
    reset_compact_fraction_range: tuple[float, float] = (0.0, 0.0)
    reset_joint_noise_rad: float = 0.0
    reset_joint_velocity_rad_s: float = 0.0
    reset_linear_speed_m_s: float = 0.0
    reset_angular_speed_rad_s: float = 0.0
    reset_tilt_rad: float = 0.0
    reset_roll_phase_range_rad: tuple[float, float] = (0.0, 0.0)
    # BRAKE resets must come from complete ROLL state snapshots, not poses.
    roll_snapshots_path: str | None = None
    snapshot_tail_fraction: float = 1.0
    snapshot_min_turns: float = 1.0
    snapshot_max_turns: float | None = None  # Exclusive upper bound.
    snapshot_roll_direction: int = 1
    snapshot_phase_bins: int = 8
    terrain_max_height_m: float = 0.0
    snapshot_speed_scale_min: float = 1.0
    snapshot_tilt_jitter_rad: float = 0.0

    observation_noise_enabled: bool = True
    observation_noise_level: float = 1.0
    observation_noise_velocity: float = 0.05
    observation_noise_gravity: float = 0.02
    observation_noise_joint_position: float = 0.01
    observation_limit: float = 100.0
    # One finite horizontal force pulse per episode; snapshots stay unmodified.
    domain_randomization: bool = False
    push_acceleration_m_s2: float = 0.0
    push_probability: float = 0.8
    push_start_range_s: tuple[float, float] = (0.8, 2.4)
    push_duration_s: float = 0.12

    @property
    def control_timestep(self) -> float:
        return self.physics_timestep * self.action_repeat


@dataclass(frozen=True)
class ReadyToWalkSample3D:
    linear_speed_m_s: float
    angular_speed_rad_s: float
    upright_tilt_rad: float
    joint_error_rad: float
    root_height_m: float
    foot_contacts: int
    finite: bool = True


def smoothstep01(value):
    """C1 interpolation that works with Python, NumPy, and JAX scalars."""

    clipped = min(max(float(value), 0.0), 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def ready_to_walk_reasons_3d(
    sample: ReadyToWalkSample3D,
    config: Transition3DConfig | None = None,
) -> tuple[str, ...]:
    """Return failed READY gate names for deployment/runtime diagnostics."""

    task = config or Transition3DConfig()
    reasons: list[str] = []
    if not sample.finite or not all(math.isfinite(value) for value in (
        sample.linear_speed_m_s, sample.angular_speed_rad_s,
        sample.upright_tilt_rad, sample.joint_error_rad,
        sample.root_height_m, sample.foot_contacts,
    )):
        reasons.append("nonfinite")
    if sample.linear_speed_m_s > task.ready_linear_speed_m_s:
        reasons.append("linear_speed")
    if sample.angular_speed_rad_s > task.ready_angular_speed_rad_s:
        reasons.append("angular_speed")
    if sample.upright_tilt_rad > task.ready_upright_tilt_rad:
        reasons.append("upright_tilt")
    if sample.joint_error_rad > task.ready_joint_error_rad:
        reasons.append("joint_error")
    if not (
        task.ready_root_height_min_m
        <= sample.root_height_m
        <= task.ready_root_height_max_m
    ):
        reasons.append("root_height")
    if sample.foot_contacts < task.ready_min_foot_contacts:
        reasons.append("foot_contacts")
    return tuple(reasons)


def is_ready_to_walk_3d(
    sample: ReadyToWalkSample3D,
    config: Transition3DConfig | None = None,
) -> bool:
    return not ready_to_walk_reasons_3d(sample, config)


def stabilize_failure_update_3d(xp, config, *, mode, mode_steps, previous_bad_steps,
                                root_height, joint_error, tilt, foot_contacts,
                                nonfoot_contacts):
    """Consecutive bad support/posture after STABILIZE settling grace only."""
    grace = math.ceil(config.stabilize_failure_grace_s / config.control_timestep)
    hold = math.ceil(config.stabilize_bad_support_hold_s / config.control_timestep)
    active = (mode == int(TransitionMode3D.STABILIZE)) & (mode_steps >= grace)
    bad = ((root_height < config.stabilize_failure_root_height_min_m)
           | (joint_error > config.stabilize_failure_joint_error_rad)
           | (tilt > config.stabilize_failure_tilt_rad)
           | (foot_contacts < config.stabilize_failure_min_foot_contacts)
           | (nonfoot_contacts > 0))
    count = xp.where(active & bad, previous_bad_steps + 1, 0)
    return count, active & (count >= hold)


def transition_curriculum_config_3d(
    stage: str,
    config: Transition3DConfig | None = None,
) -> Transition3DConfig:
    """Apply the backward curriculum from easy deployment to full braking."""

    base = config or Transition3DConfig()
    if stage == "walking_start":
        result = replace(
            base, curriculum_stage=stage,
            reset_start_mode=int(TransitionMode3D.STABILIZE),
            reset_compact_fraction_range=(0.0, 0.0),
            reset_joint_noise_rad=0.0, reset_joint_velocity_rad_s=0.0,
            reset_linear_speed_m_s=0.0, reset_angular_speed_rad_s=0.0,
            reset_tilt_rad=0.0, reset_roll_phase_range_rad=(0.0, 0.0),
        )
    elif stage == "deploy_near_stand":
        result = replace(
            base,
            curriculum_stage=stage,
            reset_start_mode=int(TransitionMode3D.DEPLOY),
            reset_compact_fraction_range=(0.0, 0.20),
            reset_joint_noise_rad=0.02, reset_joint_velocity_rad_s=0.10,
            reset_linear_speed_m_s=0.05,
            reset_angular_speed_rad_s=0.15,
            reset_tilt_rad=0.08,
            reset_roll_phase_range_rad=(-0.15, 0.15),
        )
    elif stage == "deploy_capture":
        result = replace(
            base,
            curriculum_stage=stage,
            reset_start_mode=int(TransitionMode3D.DEPLOY),
            reset_compact_fraction_range=(0.20, 0.85),
            reset_joint_noise_rad=0.04, reset_joint_velocity_rad_s=0.20,
            reset_linear_speed_m_s=0.20,
            reset_angular_speed_rad_s=1.25,
            reset_tilt_rad=0.55,
            reset_roll_phase_range_rad=(-0.80, 0.80),
        )
    elif stage in ("brake_early", "brake_later", "brake_full"):
        low, high = {"brake_early": (1.0, 2.0), "brake_later": (2.0, 4.0),
                     "brake_full": (1.0, None)}[stage]
        result = replace(
            base,
            curriculum_stage=stage,
            reset_start_mode=int(TransitionMode3D.BRAKE),
            snapshot_min_turns=low, snapshot_max_turns=high,
        )
    elif stage == "brake_low":
        raise ValueError("brake_low was retired: use brake_early (real turns 1-2), "
                         "then brake_later and brake_full; no low-speed filter")
    else:
        raise ValueError(f"unknown transition curriculum stage: {stage}")
    validate_transition_config_3d(result)
    return result


def transition_physics_profile_3d(
    name: str,
    config: Transition3DConfig | None = None,
) -> Transition3DConfig:
    base = config or Transition3DConfig()
    if name == "accurate":
        return replace(
            base, physics_profile=name, solver_name="newton",
            solver_iterations=20, solver_ls_iterations=10,
        )
    if name == "newton4":
        return replace(
            base, physics_profile=name, solver_name="newton",
            solver_iterations=4, solver_ls_iterations=4,
        )
    if name == "cg12":
        return replace(
            base, physics_profile=name, solver_name="cg",
            solver_iterations=12, solver_ls_iterations=6,
        )
    if name == "cg12_dt2":
        return replace(
            base, physics_profile=name, solver_name="cg",
            physics_timestep=0.002, action_repeat=10,
            solver_iterations=12, solver_ls_iterations=6,
        )
    raise ValueError(f"unknown transition physics profile: {name}")


def validate_transition_config_3d(config: Transition3DConfig) -> None:
    if (not math.isfinite(config.push_acceleration_m_s2)
            or config.push_acceleration_m_s2 < 0
            or not 0 <= config.push_probability <= 1
            or not math.isfinite(config.push_duration_s) or config.push_duration_s <= 0
            or len(config.push_start_range_s) != 2
            or any(not math.isfinite(v) for v in config.push_start_range_s)
            or not 0 <= config.push_start_range_s[0] <= config.push_start_range_s[1]):
        raise ValueError("invalid transition push configuration")
    if config.target_rate_limits_rad_s:
        if (len(config.target_rate_limits_rad_s) != 12 or
                any(not math.isfinite(v) or v <= 0 for v in config.target_rate_limits_rad_s)):
            raise ValueError("target rate limits must contain 12 finite positive values")
        if not config.dynamic_roll_to_stand or config.handcrafted_reference_residual:
            raise ValueError("target rate limiting requires absolute dynamic Roll to Stand")
    if not math.isfinite(config.stand_verification_s) or config.stand_verification_s < 0:
        raise ValueError("stand verification duration must be finite and nonnegative")
    if not math.isfinite(config.reference_deploy_duration_s) or config.reference_deploy_duration_s <= 0:
        raise ValueError("reference deploy duration must be finite and positive")
    if not math.isfinite(config.reference_residual_scale) or not 0 <= config.reference_residual_scale <= 1:
        raise ValueError("reference residual scale must be in [0,1]")
    if config.geometry not in TRANSITION_GEOMETRY_NAMES_3D:
        raise ValueError(f"unknown transition geometry: {config.geometry}")
    if config.curriculum_stage not in TRANSITION_CURRICULUM_STAGE_NAMES_3D:
        raise ValueError(
            f"unknown transition curriculum stage: {config.curriculum_stage}"
        )
    positive = (
        config.physics_timestep,
        config.action_repeat,
        config.episode_length,
        config.brake_timeout_s,
        config.deploy_timeout_s,
        config.deploy_gate_hold_s,
        config.stabilize_min_s,
        config.ready_hold_s,
        config.observation_limit,
        config.stabilize_failure_grace_s,
        config.stabilize_bad_support_hold_s,
        config.stabilize_failure_joint_error_rad,
        config.stabilize_failure_tilt_rad,
    )
    if any(not math.isfinite(float(value)) or value <= 0 for value in positive):
        raise ValueError("transition timing and step values must be positive")
    if not 0.0 < config.action_range_fraction <= 1.0:
        raise ValueError("action_range_fraction must be in (0, 1]")
    if not 0.0 < config.snapshot_tail_fraction <= 1.0:
        raise ValueError("snapshot_tail_fraction must be in (0, 1]")
    if not config.walking_start_keyframe:
        raise ValueError("Walking startup keyframe is required")
    if not math.isfinite(config.snapshot_min_turns) or config.snapshot_min_turns < 1.0:
        raise ValueError("snapshot_min_turns must be finite and >= 1 (exclude startup)")
    if config.snapshot_max_turns is not None and (
            not math.isfinite(config.snapshot_max_turns)
            or config.snapshot_max_turns <= config.snapshot_min_turns):
        raise ValueError("snapshot_max_turns must exceed snapshot_min_turns")
    for value in (config.snapshot_min_turns, config.snapshot_max_turns):
        if value is not None and int(value) != value:
            raise ValueError("snapshot turn bounds must be whole cycles")
    if config.snapshot_roll_direction not in (-1, 1):
        raise ValueError("snapshot_roll_direction must be +1 or -1")
    if not isinstance(config.snapshot_phase_bins, int) or config.snapshot_phase_bins < 2:
        raise ValueError("snapshot_phase_bins must be an integer >= 2")
    if not math.isfinite(config.terrain_max_height_m) or config.terrain_max_height_m < 0.0:
        raise ValueError("terrain_max_height_m must be finite and nonnegative")
    if (not math.isfinite(config.snapshot_speed_scale_min)
            or not 0.0 <= config.snapshot_speed_scale_min <= 1.0):
        raise ValueError("snapshot_speed_scale_min must be finite and in [0, 1]")
    if (not math.isfinite(config.snapshot_tilt_jitter_rad)
            or config.snapshot_tilt_jitter_rad < 0.0):
        raise ValueError("snapshot_tilt_jitter_rad must be finite and nonnegative")
    if config.ready_root_height_min_m >= config.ready_root_height_max_m:
        raise ValueError("READY root-height bounds must be ordered")
    if not 1 <= config.ready_min_foot_contacts <= 4:
        raise ValueError("ready_min_foot_contacts must be in [1, 4]")
    if not 1 <= config.stabilize_failure_min_foot_contacts <= config.ready_min_foot_contacts:
        raise ValueError("STABILIZE minimum contacts must be in [1, READY minimum]")
    if not (config.failure_root_height_min_m
            <= config.stabilize_failure_root_height_min_m < config.ready_root_height_min_m):
        raise ValueError("STABILIZE failure height must lie below READY and above global failure")
    low, high = config.reset_compact_fraction_range
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError("reset_compact_fraction_range must lie in [0, 1]")
