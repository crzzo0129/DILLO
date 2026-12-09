"""Dependency-light configuration for 3-D curl rolling MJX tasks."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math


PHYSICS_PROFILE_NAMES_3D = (
    "reference",
    "newton4",
    "newton8",
    "cg12",
    "cg12_dt2",
    "cg20",
)

GEOMETRY_NAMES_3D = (
    "baseline",
    "real",
    "pupper_open60",
    "rollingquad_2",
    "rollingquad_2_simple_convex",
    "rollingquad_2_primitive",
    # Full CAD mesh with front/rear abduction baked to -10 deg / +10 deg so the
    # folded shanks clear each other under the selective self-collision ABI.
    "rollingquad_2_abd10",
    "rollingquad_2_abd10_no_self_collision",
    "rollingquad_2_abd10_convex",
    # Analytic-primitive collision with the same -10/+10 deg abduction offset.
    # This is the training geometry; the full CAD mesh is used only for
    # verification because mesh-vs-mesh contact is too expensive for MJX.
    "rollingquad_2_primitive_abd10",
)


@dataclass(frozen=True)
class Rolling3DConfig:
    """Task constants for the first 3-D CEM-reference rolling env."""

    geometry: str = "rollingquad_2"
    physics_profile: str = "reference"
    physics_timestep: float = 0.001
    solver_name: str = "newton"
    integrator_name: str = "implicitfast"
    cone_name: str = "elliptic"
    jacobian_name: str = "dense"
    geom_friction_scale: float = 1.0
    floor_friction_scale: float = 1.0
    floor_contact_friction_override: bool = False
    # When False, rollingquad robot geoms collide with the floor only (no
    # self-collision).  Use the full CAD mesh without self-collision once the
    # baked abduction offset has been shown to avoid self-contact.
    self_collision_enabled: bool = True
    body_mass_scale: float = 1.0
    body_mass_left_scale: float = 1.0
    body_mass_right_scale: float = 1.0
    actuator_gain_scale: float = 1.0
    rolling_hip_knee_kp_scale: float = 1.0
    action_repeat: int = 20
    episode_length: int = 500
    action_scales: tuple[float, ...] = (
        0.8,
        1.2,
        0.8,
        1.2,
        0.8,
        1.2,
        0.8,
        1.2,
    )
    startup_action_ramp_s: float = 0.25
    # Opt-in physical startup; compact remains the action origin in both modes.
    reset_pose: str = "compact"
    stand_hold_s: float = 0.2
    stand_to_compact_s: float = 1.0
    reset_joint_noise_rad: float = 0.005
    reset_velocity_noise: float = 0.005
    reset_root_velocity_noise: float = 0.0
    reset_pair_differential_scale: float | None = None
    reset_axis_tilt_noise_rad: float = 0.0
    reference_phase_rate_scale: float = 1.0
    reference_action_scale: float = 1.0
    reference_ramp_start_scale: float | None = 0.0
    reference_ramp_duration_s: float = 0.25
    reference_startup_boost: float = 0.0
    reference_startup_boost_duration_s: float = 0.25
    reference_speed_feedback_enabled: bool = False
    reference_speed_ema_tau_s: float = 0.06
    reference_brake_gain: float = 3.8
    reference_accel_gain: float = 2.8
    reference_trim_gain: float = 0.0
    reference_brake_deadband_m_s: float = 0.065
    reference_accel_deadband_m_s: float = 0.050
    reference_min_brake_scale: float = -0.05
    reference_yaw_feedback_gain: float = 0.0
    reference_yaw_ema_tau_s: float = 0.16
    residual_pair_differential_scale: float | None = None
    lateral_reflex_gain: float = 0.0
    lateral_reflex_position_gain: float = 2.0
    lateral_reflex_velocity_gain: float = 2.0
    lateral_command_enabled: bool = False
    lateral_command_max: float = 0.15
    lateral_command_probability: float = 0.20
    lateral_command_error_limit: float = 0.20
    lateral_command_fixed: float | None = None
    # Straight-line forward-velocity command (v_cmd). When enabled the CEM
    # reference amplitude is scaled by a target-scale lookup on v_cmd, so the
    # reference shape stays the same while the commanded rolling speed changes.
    forward_command_enabled: bool = False
    forward_command_min_m_s: float = 0.40
    forward_command_max_m_s: float = 0.90
    forward_command_fixed_m_s: float | None = None
    forward_velocity_frame: str = "world"
    # Only measured handoff snapshots use this initial command transition.
    handoff_speed_slew_m_s2: float = 0.0
    handoff_yaw_slew_rad_s2: float = 0.07
    handoff_initial_speed_max_m_s: float = 1.05
    # Turning angular-velocity command (yaw_rate_cmd). Turning is learned via
    # the 8-D differential residual; a small steering prior from the validated
    # constant differential pattern [a, a, a, -a] helps PPO find the direction.
    turn_command_enabled: bool = False
    turn_command_max_rad_s: float = 0.08
    turn_command_min_rad_s: float = 0.02
    turn_command_straight_fraction: float = 0.40
    turn_command_left_fraction: float = 0.30
    turn_command_right_fraction: float = 0.30
    turn_command_interval_s: float = 1.5
    turn_command_k_turn: float = 5.0
    turn_command_prior_clip: float = 0.5
    turn_command_fixed_rad_s: float | None = None
    # Opt-in measured effective-action lookup. Legacy recipes remain unchanged.
    steering_calibration_path: str | None = None
    explicit_phase_observation: bool = False
    direct_effective_action: bool = False
    disable_root_damping: bool = True

    terminate_root_z_min: float | None = 0.025
    terminate_root_z_low_duration_s: float = 0.20
    terminate_root_z_max: float = 0.80
    terminate_lateral_drift_m: float = 0.20
    # Keep measuring the nominal lateral envelope even when it is not a
    # terminal failure.  This is useful for rolling deployments where lateral
    # motion is acceptable but falls, invalid contacts and numerical failures
    # must still terminate immediately.
    lateral_drift_termination: bool = True
    terminate_axis_tilt_rad: float = 0.50
    terminate_axis_tilt_duration_s: float = 0.10
    terminate_forbidden_depth_m: float = 0.004
    terminate_forbidden_contact_duration_s: float = 0.20

    # Slope terrain (flat -> slope -> flat).  Disabled by default so the
    # existing flat-rolling pipeline is unchanged; terrain_3d.py builds the
    # MuJoCo heightfield from these values.
    terrain_enabled: bool = False
    terrain_slope_angle_deg: float = 0.0
    terrain_slope_start_distance_m: float = 3.0
    terrain_transition_length_m: float = 0.5
    terrain_slope_length_m: float = 2.0
    terrain_extent_x_m: float = 16.0
    terrain_extent_y_m: float = 3.0

    solver_iterations: int = 20
    solver_ls_iterations: int = 10

    @property
    def control_timestep(self) -> float:
        return self.physics_timestep * self.action_repeat

    @property
    def rolling_start_time_s(self) -> float:
        return (
            self.stand_hold_s + self.stand_to_compact_s
            if self.reset_pose == "stand" else 0.0
        )


def validate_3d_config(config: Rolling3DConfig) -> None:
    if config.forward_velocity_frame not in ("world", "heading"):
        raise ValueError("forward_velocity_frame must be world or heading")
    if not math.isfinite(config.handoff_speed_slew_m_s2) or config.handoff_speed_slew_m_s2 < 0:
        raise ValueError("handoff_speed_slew_m_s2 must be finite and nonnegative")
    for name in ("handoff_yaw_slew_rad_s2", "handoff_initial_speed_max_m_s"):
        if not math.isfinite(getattr(config, name)) or getattr(config, name) <= 0:
            raise ValueError(name + " must be finite and positive")
    if config.reset_pose not in ("compact", "stand"):
        raise ValueError("reset_pose must be compact or stand")
    if not math.isfinite(config.stand_hold_s) or config.stand_hold_s < 0.0:
        raise ValueError("stand_hold_s must be finite and nonnegative")
    _validate_positive_duration(config.stand_to_compact_s, "stand_to_compact_s")
    if config.reset_pose == "stand":
        if config.reference_ramp_start_scale != 0.0:
            raise ValueError("stand startup requires reference_ramp_start_scale=0")
        _validate_positive_duration(config.startup_action_ramp_s, "startup_action_ramp_s")
        if config.rolling_start_time_s >= config.episode_length * config.control_timestep:
            raise ValueError("episode must extend beyond the stand startup")
    if config.geometry not in GEOMETRY_NAMES_3D:
        raise ValueError(
            f"unknown 3-D geometry: {config.geometry!r}; "
            f"expected one of {GEOMETRY_NAMES_3D}"
        )
    if len(config.action_scales) != 8:
        raise ValueError("3-D action_scales must contain 8 values")
    if any(not math.isfinite(value) or value <= 0.0 for value in config.action_scales):
        raise ValueError("3-D action scales must be finite and positive")
    if config.action_repeat < 1 or config.episode_length < 1:
        raise ValueError("action_repeat and episode_length must be positive")
    for value, name in (
        (config.geom_friction_scale, "geom_friction_scale"),
        (config.floor_friction_scale, "floor_friction_scale"),
        (config.body_mass_scale, "body_mass_scale"),
        (config.body_mass_left_scale, "body_mass_left_scale"),
        (config.body_mass_right_scale, "body_mass_right_scale"),
        (config.actuator_gain_scale, "actuator_gain_scale"),
        (config.rolling_hip_knee_kp_scale, "rolling_hip_knee_kp_scale"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    for value, name in (
        (config.reset_joint_noise_rad, "reset_joint_noise_rad"),
        (config.reset_velocity_noise, "reset_velocity_noise"),
        (config.reset_root_velocity_noise, "reset_root_velocity_noise"),
        (config.reset_axis_tilt_noise_rad, "reset_axis_tilt_noise_rad"),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if config.reset_pair_differential_scale is not None:
        if (
            not math.isfinite(config.reset_pair_differential_scale)
            or not 0.0 <= config.reset_pair_differential_scale <= 1.0
        ):
            raise ValueError(
                "reset_pair_differential_scale must be in [0, 1]"
            )
    if not math.isfinite(config.reference_phase_rate_scale):
        raise ValueError("reference_phase_rate_scale must be finite")
    if (
        not math.isfinite(config.reference_action_scale)
        or config.reference_action_scale <= 0.0
    ):
        raise ValueError("reference_action_scale must be finite and positive")
    if config.reference_ramp_start_scale is not None:
        if (
            not math.isfinite(config.reference_ramp_start_scale)
            or config.reference_ramp_start_scale < 0.0
        ):
            raise ValueError(
                "reference_ramp_start_scale must be finite and nonnegative"
            )
    _validate_positive_duration(
        config.reference_ramp_duration_s,
        "reference_ramp_duration_s",
    )
    if (
        not math.isfinite(config.reference_startup_boost)
        or config.reference_startup_boost < 0.0
    ):
        raise ValueError("reference_startup_boost must be finite and nonnegative")
    _validate_positive_duration(
        config.reference_startup_boost_duration_s,
        "reference_startup_boost_duration_s",
    )
    if not isinstance(config.reference_speed_feedback_enabled, bool):
        raise ValueError("reference_speed_feedback_enabled must be boolean")
    for value, name in (
        (config.reference_speed_ema_tau_s, "reference_speed_ema_tau_s"),
        (config.reference_yaw_ema_tau_s, "reference_yaw_ema_tau_s"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    for value, name in (
        (config.reference_brake_gain, "reference_brake_gain"),
        (config.reference_accel_gain, "reference_accel_gain"),
        (config.reference_trim_gain, "reference_trim_gain"),
        (config.reference_brake_deadband_m_s, "reference_brake_deadband_m_s"),
        (config.reference_accel_deadband_m_s, "reference_accel_deadband_m_s"),
        (config.reference_yaw_feedback_gain, "reference_yaw_feedback_gain"),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if (
        not math.isfinite(config.reference_min_brake_scale)
        or not -1.0 <= config.reference_min_brake_scale <= 0.36
    ):
        raise ValueError("reference_min_brake_scale must be finite and in [-1.0, 0.36]")
    if config.residual_pair_differential_scale is not None:
        if (
            not math.isfinite(config.residual_pair_differential_scale)
            or not 0.0 <= config.residual_pair_differential_scale <= 1.0
        ):
            raise ValueError(
                "residual_pair_differential_scale must be in [0, 1]"
            )
    for value, name in (
        (config.lateral_reflex_gain, "lateral_reflex_gain"),
        (config.lateral_reflex_position_gain, "lateral_reflex_position_gain"),
        (config.lateral_reflex_velocity_gain, "lateral_reflex_velocity_gain"),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if config.lateral_reflex_gain < 0.0:
        raise ValueError("lateral_reflex_gain must be nonnegative")
    for value, name in (
        (config.lateral_command_max, "lateral_command_max"),
        (config.lateral_command_probability, "lateral_command_probability"),
        (config.lateral_command_error_limit, "lateral_command_error_limit"),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if config.lateral_command_max < 0.0:
        raise ValueError("lateral_command_max must be nonnegative")
    if not 0.0 <= config.lateral_command_probability <= 1.0:
        raise ValueError(
            "lateral_command_probability must be in [0, 1]"
        )
    if config.lateral_command_error_limit <= 0.0:
        raise ValueError("lateral_command_error_limit must be positive")
    if config.lateral_command_fixed is not None and not math.isfinite(
        config.lateral_command_fixed
    ):
        raise ValueError("lateral_command_fixed must be finite")
    if not isinstance(config.forward_command_enabled, bool):
        raise ValueError("forward_command_enabled must be boolean")
    for value, name in (
        (config.forward_command_min_m_s, "forward_command_min_m_s"),
        (config.forward_command_max_m_s, "forward_command_max_m_s"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if config.forward_command_min_m_s > config.forward_command_max_m_s:
        raise ValueError(
            "forward_command_min_m_s must not exceed forward_command_max_m_s"
        )
    if config.forward_command_fixed_m_s is not None and not math.isfinite(
        config.forward_command_fixed_m_s
    ):
        raise ValueError("forward_command_fixed_m_s must be finite")
    if not isinstance(config.turn_command_enabled, bool):
        raise ValueError("turn_command_enabled must be boolean")
    for value, name in (
        (config.turn_command_max_rad_s, "turn_command_max_rad_s"),
        (config.turn_command_min_rad_s, "turn_command_min_rad_s"),
        (config.turn_command_straight_fraction, "turn_command_straight_fraction"),
        (config.turn_command_left_fraction, "turn_command_left_fraction"),
        (config.turn_command_right_fraction, "turn_command_right_fraction"),
        (config.turn_command_interval_s, "turn_command_interval_s"),
        (config.turn_command_k_turn, "turn_command_k_turn"),
        (config.turn_command_prior_clip, "turn_command_prior_clip"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    for value, name in (
        (config.turn_command_straight_fraction, "turn_command_straight_fraction"),
        (config.turn_command_left_fraction, "turn_command_left_fraction"),
        (config.turn_command_right_fraction, "turn_command_right_fraction"),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if config.turn_command_min_rad_s > config.turn_command_max_rad_s:
        raise ValueError(
            "turn_command_min_rad_s must not exceed turn_command_max_rad_s"
        )
    if config.turn_command_fixed_rad_s is not None and not math.isfinite(
        config.turn_command_fixed_rad_s
    ):
        raise ValueError("turn_command_fixed_rad_s must be finite")
    if not isinstance(config.explicit_phase_observation, bool):
        raise ValueError("explicit_phase_observation must be boolean")
    if not isinstance(config.direct_effective_action, bool):
        raise ValueError("direct_effective_action must be boolean")
    if not isinstance(config.lateral_drift_termination, bool):
        raise ValueError("lateral_drift_termination must be boolean")
    if not isinstance(config.floor_contact_friction_override, bool):
        raise ValueError("floor_contact_friction_override must be boolean")
    if not isinstance(config.self_collision_enabled, bool):
        raise ValueError("self_collision_enabled must be boolean")
    if not isinstance(config.terrain_enabled, bool):
        raise ValueError("terrain_enabled must be boolean")
    if not math.isfinite(config.terrain_slope_angle_deg):
        raise ValueError("terrain_slope_angle_deg must be finite")
    for value, name in (
        (config.terrain_slope_start_distance_m, "terrain_slope_start_distance_m"),
        (config.terrain_transition_length_m, "terrain_transition_length_m"),
        (config.terrain_slope_length_m, "terrain_slope_length_m"),
        (config.terrain_extent_x_m, "terrain_extent_x_m"),
        (config.terrain_extent_y_m, "terrain_extent_y_m"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if config.terminate_root_z_min is not None:
        if (
            not math.isfinite(config.terminate_root_z_min)
            or config.terminate_root_z_min < 0.0
        ):
            raise ValueError("terminate_root_z_min must be finite and nonnegative")
        _validate_positive_duration(
            config.terminate_root_z_low_duration_s,
            "terminate_root_z_low_duration_s",
        )
    for value, name in (
        (config.terminate_root_z_max, "terminate_root_z_max"),
        (config.terminate_lateral_drift_m, "terminate_lateral_drift_m"),
        (config.terminate_axis_tilt_rad, "terminate_axis_tilt_rad"),
        (config.terminate_forbidden_depth_m, "terminate_forbidden_depth_m"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    _validate_positive_duration(
        config.terminate_axis_tilt_duration_s,
        "terminate_axis_tilt_duration_s",
    )
    _validate_positive_duration(
        config.terminate_forbidden_contact_duration_s,
        "terminate_forbidden_contact_duration_s",
    )


def smoothstep_ramp(xp, elapsed_s, duration_s: float):
    if duration_s <= 0.0:
        return xp.ones_like(elapsed_s)
    normalized = xp.clip(elapsed_s / duration_s, 0.0, 1.0)
    return normalized * normalized * (3.0 - 2.0 * normalized)


def physics_profile_3d(
    name: str,
    config: Rolling3DConfig | None = None,
) -> Rolling3DConfig:
    base = config or Rolling3DConfig()
    if name == "reference":
        return replace(
            base,
            physics_profile="reference",
            physics_timestep=0.001,
            solver_name="newton",
            integrator_name="implicitfast",
            cone_name="elliptic",
            jacobian_name="dense",
            action_repeat=20,
            solver_iterations=20,
            solver_ls_iterations=10,
        )
    if name == "newton4":
        return replace(
            base,
            physics_profile="newton4",
            physics_timestep=0.001,
            solver_name="newton",
            integrator_name="implicitfast",
            cone_name="elliptic",
            jacobian_name="dense",
            action_repeat=20,
            solver_iterations=4,
            solver_ls_iterations=4,
        )
    if name == "newton8":
        return replace(
            base,
            physics_profile="newton8",
            physics_timestep=0.001,
            solver_name="newton",
            integrator_name="implicitfast",
            cone_name="elliptic",
            jacobian_name="dense",
            action_repeat=20,
            solver_iterations=8,
            solver_ls_iterations=8,
        )
    if name == "cg12":
        return replace(
            base,
            physics_profile="cg12",
            physics_timestep=0.001,
            solver_name="cg",
            integrator_name="implicitfast",
            cone_name="elliptic",
            jacobian_name="dense",
            action_repeat=20,
            solver_iterations=12,
            solver_ls_iterations=6,
        )
    if name == "cg12_dt2":
        return replace(
            base,
            physics_profile="cg12_dt2",
            physics_timestep=0.002,
            solver_name="cg",
            integrator_name="implicitfast",
            cone_name="elliptic",
            jacobian_name="dense",
            action_repeat=10,
            solver_iterations=12,
            solver_ls_iterations=6,
        )
    if name == "cg20":
        return replace(
            base,
            physics_profile="cg20",
            physics_timestep=0.001,
            solver_name="cg",
            integrator_name="implicitfast",
            cone_name="elliptic",
            jacobian_name="dense",
            action_repeat=20,
            solver_iterations=20,
            solver_ls_iterations=10,
        )
    raise ValueError(f"unknown 3-D physics profile: {name}")


def _validate_positive_duration(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
