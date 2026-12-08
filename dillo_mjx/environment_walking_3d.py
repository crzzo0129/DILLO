"""Brax-compatible MJX environment for reference-free 3-D walking."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dillo.model_3d import FOOT_SITE_NAMES_3D
from dillo.parameters import PUPPER_ORIGINAL_SHELL_60_PARAMETERS
from dillo_mjx.config_walking_3d import (
    Walking3DConfig,
    validate_walking_3d_config,
    walking_geometry_config_3d,
)
from dillo_mjx.environment_3d import (
    apply_physics_options_3d,
    configure_pupper_shell_collisions_3d,
    geometry_parameters_3d,
    model_path_3d,
)
from dillo_mjx.reward_walking_3d import (
    WALKING_REWARD_TERM_NAMES_3D,
    Walking3DRewardConfig,
    reward_terms_walking_3d,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WALKING_MODEL_PATH_3D = (
    PROJECT_ROOT
    / "assets"
    / "curl_robot_3d_pupper_r127p5_open60_width120.xml"
)


def freejoint_body_velocity_3d(xp, rotation, qvel):
    """Return torso-frame linear and angular velocity for a free joint.

    MuJoCo stores free-joint translation velocity in the world frame but its
    rotational velocity in the body's local frame.
    """

    return rotation.T @ qvel[:3], qvel[3:6]


def heading_frame_planar_velocity_3d(xp, rotation, world_linear_velocity):
    """Return horizontal velocity in the torso heading frame.

    Only the torso's yaw determines this frame.  Roll, pitch, and world-z
    velocity therefore cannot leak into the forward/lateral tracking reward.
    """

    heading_x = rotation[:2, 0]
    heading_norm = xp.linalg.norm(heading_x)
    heading_x = xp.where(
        heading_norm > 1.0e-6,
        heading_x / xp.maximum(heading_norm, 1.0e-6),
        xp.asarray((1.0, 0.0)),
    )
    heading_y = xp.stack((-heading_x[1], heading_x[0]))
    world_xy = world_linear_velocity[:2]
    return xp.stack(
        (xp.dot(world_xy, heading_x), xp.dot(world_xy, heading_y))
    )


def torso_local_points_3d(xp, rotation, torso_position, world_points):
    """Express world points in the translating and rotating torso frame."""

    del xp
    return (world_points - torso_position) @ rotation


def normalized_command_progress_3d(xp, planar_velocity, command):
    """Target-relative directional progress, saturated at commanded speed."""

    command_speed = xp.linalg.norm(command[:2])
    command_direction = command[:2] / xp.maximum(command_speed, 1.0e-6)
    directional_speed = xp.dot(planar_velocity[:2], command_direction)
    progress_ratio = directional_speed / xp.maximum(command_speed, 1.0e-6)
    return xp.where(
        command_speed > 0.05,
        xp.clip(progress_ratio, 0.0, 1.0),
        xp.asarray(0.0),
    )


def command_overspeed_3d(xp, planar_velocity, command, margin_m_s):
    """Return positive speed excess along a nonzero planar command."""

    command_speed = xp.linalg.norm(command[:2])
    command_direction = command[:2] / xp.maximum(command_speed, 1.0e-6)
    directional_speed = xp.dot(planar_velocity[:2], command_direction)
    return xp.where(
        command_speed > 0.05,
        xp.maximum(directional_speed - command_speed - margin_m_s, 0.0),
        xp.asarray(0.0),
    )


def required_forward_progress_3d(
    xp,
    forward_command_m_s,
    *,
    window_s,
    command_ratio,
    cap_m,
):
    """Return a speed-relative progress floor capped in metres."""

    return xp.minimum(
        cap_m,
        command_ratio * xp.maximum(forward_command_m_s, 0.0) * window_s,
    )


def swing_clearance_reward_3d(
    xp,
    foot_contact,
    foot_height,
    torso_local_foot_velocity_xy,
    *,
    clearance_m,
    swing_speed_m_s,
    target_sigma_m=None,
    target_tracking=0.0,
):
    """Reward moving swing feet near a useful clearance target.

    Foot speed must already be expressed in the torso frame, so neither rigid
    translation nor rotation can masquerade as a leg swing.  Averaging over
    all four feet keeps the scale independent of the airborne foot count.
    """

    swing = ~foot_contact
    minimum_clearance_score = xp.clip(
        foot_height / max(clearance_m, 1.0e-4), 0.0, 1.0
    )
    target_sigma_m = (
        max(0.5 * clearance_m, 1.0e-4)
        if target_sigma_m is None
        else max(target_sigma_m, 1.0e-4)
    )
    target_clearance_score = xp.exp(
        -xp.square((foot_height - clearance_m) / target_sigma_m)
    )
    target_tracking = xp.clip(xp.asarray(target_tracking), 0.0, 1.0)
    clearance_score = (
        (1.0 - target_tracking) * minimum_clearance_score
        + target_tracking * target_clearance_score
    )
    swing_speed = xp.linalg.norm(torso_local_foot_velocity_xy, axis=1)
    swing_speed_fraction = xp.clip(
        swing_speed / max(swing_speed_m_s, 1.0e-4), 0.0, 1.0
    )
    return xp.mean(
        swing.astype(foot_height.dtype)
        * clearance_score
        * swing_speed_fraction
    )


TROT_PHASE_OFFSETS_3D = (0.0, 0.5, 0.5, 0.0)
WALKING_FOOT_LABELS_3D = ("fl", "fr", "rl", "rr")
WALKING_ACTION_GROUP_LABELS_3D = ("abduction", "hip", "knee")
WALKING_ACTION_SATURATION_THRESHOLD_3D = 0.95
WALKING_LEFT_RIGHT_LEG_PERMUTATION_3D = (1, 0, 3, 2)


def mirror_walking_leg_values_3d(xp, values):
    """Swap FL/FR and RL/RR values without changing joint signs."""

    values_by_leg = xp.reshape(values, values.shape[:-1] + (4, -1))
    mirrored = values_by_leg[
        ..., xp.asarray(WALKING_LEFT_RIGHT_LEG_PERMUTATION_3D), :
    ]
    return xp.reshape(mirrored, values.shape)


def mirror_walking_linear_velocity_3d(xp, velocity):
    """Reflect a body-frame polar vector across the sagittal plane."""

    return velocity * xp.asarray((1.0, -1.0, 1.0))


def mirror_walking_angular_velocity_3d(xp, velocity):
    """Reflect a body-frame axial vector across the sagittal plane."""

    return velocity * xp.asarray((-1.0, 1.0, -1.0))


def mirror_walking_projected_gravity_3d(xp, gravity):
    """Reflect torso-frame gravity across the sagittal plane."""

    return gravity * xp.asarray((1.0, -1.0, 1.0))


def mirror_walking_command_3d(xp, command):
    """Keep forward speed and reverse lateral speed and yaw rate."""

    return command * xp.asarray((1.0, -1.0, -1.0))


def mirror_walking_phase_features_3d(xp, phase_features):
    """Shift the diagonal-trot phase by half a cycle."""

    return -phase_features


def mirror_walking_heading_features_3d(xp, heading_features):
    """Reflect heading (cos, sin) across the sagittal plane.

    Heading is encoded as (cos, sin) of the torso yaw angle.  A left/right
    reflection maps yaw to -yaw, so the cosine is unchanged while the sine
    flips sign.
    """

    return heading_features * xp.asarray((1.0, -1.0))


def mirror_walking_action_3d(xp, action):
    """Convert walking actions between canonical and mirrored leg order."""

    return mirror_walking_leg_values_3d(xp, action)


def mirror_walking_actor_observation_3d(
    xp,
    observation,
    *,
    asymmetric_observation_enabled,
    gait_phase_enabled,
    heading_observation_enabled,
):
    """Reflect an Actor observation while preserving leading batch axes."""

    if asymmetric_observation_enabled:
        expected_size = (
            WALKING_ASYMMETRIC_ACTOR_OBSERVATION_SIZE_3D
            + (
                WALKING_HEADING_OBSERVATION_SIZE_3D
                if heading_observation_enabled
                else 0
            )
        )
        if observation.shape[-1] != expected_size:
            raise ValueError(
                "asymmetric walking Actor observation must have size "
                f"{expected_size}"
            )
        components = (
            mirror_walking_angular_velocity_3d(xp, observation[..., 0:3]),
            mirror_walking_projected_gravity_3d(xp, observation[..., 3:6]),
            mirror_walking_command_3d(xp, observation[..., 6:9]),
            mirror_walking_phase_features_3d(xp, observation[..., 9:11]),
            mirror_walking_leg_values_3d(xp, observation[..., 11:23]),
            mirror_walking_leg_values_3d(xp, observation[..., 23:35]),
            mirror_walking_action_3d(xp, observation[..., 35:47]),
            *(
                (
                    mirror_walking_heading_features_3d(
                        xp, observation[..., 47:49]
                    ),
                )
                if heading_observation_enabled
                else ()
            ),
        )
        return xp.concatenate(components, axis=-1)

    expected_size = (
        WALKING_PHASE_OBSERVATION_SIZE_3D
        if gait_phase_enabled
        else WALKING_OBSERVATION_SIZE_3D
    )
    if observation.shape[-1] != expected_size:
        raise ValueError(
            f"walking Actor observation must have size {expected_size}"
        )
    components = (
        mirror_walking_linear_velocity_3d(xp, observation[..., 0:3]),
        mirror_walking_angular_velocity_3d(xp, observation[..., 3:6]),
        mirror_walking_projected_gravity_3d(xp, observation[..., 6:9]),
        mirror_walking_command_3d(xp, observation[..., 9:12]),
        mirror_walking_leg_values_3d(xp, observation[..., 12:24]),
        mirror_walking_leg_values_3d(xp, observation[..., 24:36]),
        mirror_walking_action_3d(xp, observation[..., 36:48]),
        *(
            (
                mirror_walking_phase_features_3d(
                    xp, observation[..., 48:50]
                ),
            )
            if gait_phase_enabled
            else ()
        ),
    )
    return xp.concatenate(components, axis=-1)


def gait_phase_features_3d(xp, phase):
    """Encode a normalized gait phase without a wrap discontinuity."""

    angle = 2.0 * np.pi * phase
    return xp.stack((xp.sin(angle), xp.cos(angle)))


def diagonal_contact_schedule_3d(xp, phase, duty_factor):
    """Return desired FL/FR/RL/RR stance flags for a diagonal trot."""

    leg_phase = xp.mod(phase + xp.asarray(TROT_PHASE_OFFSETS_3D), 1.0)
    return leg_phase < duty_factor


def contact_schedule_reward_3d(xp, foot_contact, desired_contact):
    """Fraction of feet whose measured contact matches the phase schedule."""

    return xp.mean((foot_contact == desired_contact).astype(xp.float32))


WALKING_JOINT_NAMES_3D = tuple(
    f"{leg}_{joint}"
    for leg in ("front_left", "front_right", "rear_left", "rear_right")
    for joint in ("hip_abduction", "hip", "knee")
)
WALKING_ACTION_SIZE_3D = 12
WALKING_OBSERVATION_SIZE_3D = 48
WALKING_PHASE_OBSERVATION_SIZE_3D = WALKING_OBSERVATION_SIZE_3D + 2
WALKING_ASYMMETRIC_ACTOR_OBSERVATION_SIZE_3D = 47
WALKING_ASYMMETRIC_CRITIC_OBSERVATION_SIZE_3D = 74
WALKING_HEADING_OBSERVATION_SIZE_3D = 2
FOOT_GEOM_NAMES_3D = (
    "front_left_foot_proxy",
    "front_right_foot_proxy",
    "rear_left_foot_proxy",
    "rear_right_foot_proxy",
)
EXPECTED_WALKING_JOINT_AXES_3D = {
    "front_left_hip_abduction": (1.0, 0.0, 0.0),
    "front_left_hip": (0.0, -1.0, 0.0),
    "front_left_knee": (0.0, 1.0, 0.0),
    "front_right_hip_abduction": (-1.0, 0.0, 0.0),
    "front_right_hip": (0.0, -1.0, 0.0),
    "front_right_knee": (0.0, 1.0, 0.0),
    "rear_left_hip_abduction": (1.0, 0.0, 0.0),
    "rear_left_hip": (0.0, 1.0, 0.0),
    "rear_left_knee": (0.0, -1.0, 0.0),
    "rear_right_hip_abduction": (-1.0, 0.0, 0.0),
    "rear_right_hip": (0.0, 1.0, 0.0),
    "rear_right_knee": (0.0, -1.0, 0.0),
}
EXPECTED_ROLLINGQUAD_2_WORLD_JOINT_AXES_3D = {
    "front_left_hip_abduction": (-0.872069, 0.0, 0.489382),
    "front_left_hip": (0.0, -1.0, 0.0),
    "front_left_knee": (0.0, 1.0, 0.0),
    "front_right_hip_abduction": (0.872069, 0.0, -0.489382),
    "front_right_hip": (0.0, -1.0, 0.0),
    "front_right_knee": (0.0, 1.0, 0.0),
    "rear_left_hip_abduction": (-0.872069, 0.0, -0.489382),
    "rear_left_hip": (0.0, 1.0, 0.0),
    "rear_left_knee": (0.0, -1.0, 0.0),
    "rear_right_hip_abduction": (0.872069, 0.0, 0.489382),
    "rear_right_hip": (0.0, 1.0, 0.0),
    "rear_right_knee": (0.0, -1.0, 0.0),
}


def validate_walking_morphology_3d(
    model,
    geometry=PUPPER_ORIGINAL_SHELL_60_PARAMETERS,
    *,
    geometry_name: str = "pupper_open60",
) -> None:
    """Reject models that do not match the mirrored planar-leg convention."""

    import mujoco

    if tuple(WALKING_JOINT_NAMES_3D) != tuple(EXPECTED_WALKING_JOINT_AXES_3D):
        raise ValueError("unexpected 3-D walking joint order")
    rollingquad_2 = geometry_name.startswith("rollingquad_2")
    data = mujoco.MjData(model) if rollingquad_2 else None
    if data is not None:
        mujoco.mj_forward(model, data)
    expected_axes = (
        EXPECTED_ROLLINGQUAD_2_WORLD_JOINT_AXES_3D
        if rollingquad_2
        else EXPECTED_WALKING_JOINT_AXES_3D
    )
    actuator_ids = []
    for joint_name, expected_axis in expected_axes.items():
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        if joint_id < 0:
            raise ValueError(f"missing walking joint: {joint_name}")
        actual_axis = (
            data.xaxis[joint_id] if data is not None else model.jnt_axis[joint_id]
        )
        if not np.allclose(actual_axis, expected_axis, atol=2e-5):
            raise ValueError(
                f"walking joint axis changed for {joint_name}: "
                f"{actual_axis}"
            )
        actuator_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{joint_name}_servo"
        )
        if actuator_id < 0:
            raise ValueError(f"missing walking actuator: {joint_name}_servo")
        actuator_ids.append(actuator_id)
        if int(model.actuator_trnid[actuator_id, 0]) != joint_id:
            raise ValueError(
                f"walking actuator is bound to wrong joint: {joint_name}_servo"
            )
    if actuator_ids != list(range(len(WALKING_JOINT_NAMES_3D))):
        raise ValueError("walking actuators are not in canonical policy order")
    for prefix in ("front_left", "front_right", "rear_left", "rear_right"):
        thigh_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_thigh"
        )
        shank_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_shank"
        )
        foot_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_foot_proxy"
        )
        if min(thigh_id, shank_id, foot_id) < 0:
            raise ValueError(f"incomplete walking leg chain: {prefix}")
        if rollingquad_2:
            foot_site_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_foot_site"
            )
            if foot_site_id < 0:
                raise ValueError(f"missing walking foot site: {prefix}")
            if int(model.geom_bodyid[foot_id]) != shank_id:
                raise ValueError(f"walking foot geom is on wrong body: {prefix}")
            if int(model.site_bodyid[foot_site_id]) != shank_id:
                raise ValueError(f"walking foot site is on wrong body: {prefix}")
        else:
            if not np.isclose(
                abs(model.body_pos[shank_id, 2]),
                geometry.upper_length,
                atol=1e-8,
            ):
                raise ValueError(f"walking upper-link length changed: {prefix}")
            if not np.isclose(
                abs(model.geom_pos[foot_id, 2]),
                geometry.lower_length,
                atol=1e-8,
            ):
                raise ValueError(f"walking lower-link length changed: {prefix}")
            if not np.isclose(
                model.geom_size[foot_id, 0],
                geometry.foot_radius,
                atol=1e-8,
            ):
                raise ValueError(f"walking foot radius changed: {prefix}")
        hip_body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{prefix}_hip_abduction_body",
        )
        thigh_position = (
            model.body_pos[hip_body_id]
            if hip_body_id >= 0
            else model.body_pos[thigh_id]
        )
        expected_x_sign = 1.0 if prefix.startswith("front") else -1.0
        expected_y_sign = 1.0 if prefix.endswith("left") else -1.0
        if thigh_position[0] * expected_x_sign <= 0.0:
            raise ValueError(f"walking front/rear layout changed: {prefix}")
        if thigh_position[1] * expected_y_sign <= 0.0:
            raise ValueError(f"walking left/right rail layout changed: {prefix}")


def _load_walking_dependencies_3d():
    try:
        import jax
        import jax.numpy as jp
        import mujoco
        from brax.envs.base import Env, State
        from mujoco import mjx
    except ImportError as exc:
        raise RuntimeError(
            "3-D walking MJX dependencies are unavailable. Install "
            "requirements-mjx.txt on the Linux GPU instance."
        ) from exc
    return jax, jp, mujoco, mjx, Env, State


def make_brax_walking_env_3d(
    config: Walking3DConfig | None = None,
    *,
    reward_config: Walking3DRewardConfig | None = None,
    seed: int = 0,
):
    """Create a direct-action walking task with no gait trajectory."""

    task = walking_geometry_config_3d(config or Walking3DConfig())
    validate_walking_3d_config(task)
    reward_settings = reward_config or Walking3DRewardConfig()
    jax, jp, mujoco, mjx, Env, State = _load_walking_dependencies_3d()

    class CurlRobot3DWalkingMJXEnv(Env):
        def __init__(self):
            self.config = task
            self.reward_config = reward_settings
            self.seed = seed
            self.model_path = model_path_3d(task.geometry)
            self.geometry_parameters = geometry_parameters_3d(task.geometry)
            self.mj_model = mujoco.MjModel.from_xml_path(str(self.model_path))
            configure_pupper_shell_collisions_3d(
                self.mj_model, enabled=False
            )
            validate_walking_morphology_3d(
                self.mj_model,
                self.geometry_parameters,
                geometry_name=task.geometry,
            )
            apply_physics_options_3d(self.mj_model, task)
            total_mass = float(np.sum(self.mj_model.body_mass))
            self.angular_momentum_scale = max(
                total_mass
                * self.geometry_parameters.torso_length
                * max(task.desired_speed_m_s, 0.10),
                1.0e-4,
            )
            self.cpu_data = mujoco.MjData(self.mj_model)
            # Brax's DomainRandomizationVmapWrapper requires the physics model
            # under ``env.sys`` and temporarily replaces it for every vmapped
            # environment.  All dynamics calls below must therefore read
            # ``self.sys`` rather than retaining a separate model reference.
            self.sys = mjx.put_model(self.mj_model)
            self.base_data = mjx.put_data(self.mj_model, self.cpu_data)

            def object_id(object_type, name):
                value = mujoco.mj_name2id(self.mj_model, object_type, name)
                if value < 0:
                    raise ValueError(f"missing MuJoCo object: {name}")
                return int(value)

            key_id = object_id(
                mujoco.mjtObj.mjOBJ_KEY, task.reset_keyframe_name
            )
            self.reset_qpos = jp.asarray(self.mj_model.key_qpos[key_id])
            self.nominal_ctrl = jp.asarray(self.mj_model.key_ctrl[key_id])
            self.action_scales = jp.asarray(task.action_scales)
            self.torso_body_id = object_id(
                mujoco.mjtObj.mjOBJ_BODY, "torso"
            )
            self.floor_geom_id = object_id(
                mujoco.mjtObj.mjOBJ_GEOM, "floor"
            )
            self.foot_geom_id_values = tuple(
                object_id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in FOOT_GEOM_NAMES_3D
            )
            self.foot_geom_ids = jp.asarray(
                self.foot_geom_id_values, dtype=jp.int32
            )
            self.foot_site_ids = jp.asarray(
                [
                    object_id(mujoco.mjtObj.mjOBJ_SITE, name)
                    for name in FOOT_SITE_NAMES_3D
                ],
                dtype=jp.int32,
            )
            self.foot_body_ids = jp.asarray(
                [
                    object_id(
                        mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_shank"
                    )
                    for prefix in (
                        "front_left",
                        "front_right",
                        "rear_left",
                        "rear_right",
                    )
                ],
                dtype=jp.int32,
            )
            joint_ids = [
                object_id(mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in WALKING_JOINT_NAMES_3D
            ]
            self.joint_qpos_indices = jp.asarray(
                [
                    int(self.mj_model.jnt_qposadr[joint_id])
                    for joint_id in joint_ids
                ],
                dtype=jp.int32,
            )
            self.joint_dof_indices = jp.asarray(
                [
                    int(self.mj_model.jnt_dofadr[joint_id])
                    for joint_id in joint_ids
                ],
                dtype=jp.int32,
            )
            self.joint_low = jp.asarray(
                [self.mj_model.jnt_range[joint_id, 0] for joint_id in joint_ids]
            )
            self.joint_high = jp.asarray(
                [self.mj_model.jnt_range[joint_id, 1] for joint_id in joint_ids]
            )
            joint_mid = 0.5 * (self.joint_low + self.joint_high)
            soft_half_range = (
                0.5
                * (self.joint_high - self.joint_low)
                * task.soft_joint_limit_fraction
            )
            self.soft_joint_low = joint_mid - soft_half_range
            self.soft_joint_high = joint_mid + soft_half_range
            self.soft_joint_margin = jp.maximum(
                self.soft_joint_low - self.joint_low,
                self.joint_high - self.soft_joint_high,
            )
            actuator_ids = [
                object_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_servo")
                for name in WALKING_JOINT_NAMES_3D
            ]
            self.actuator_ids = jp.asarray(actuator_ids, dtype=jp.int32)
            self.force_limits = jp.asarray(
                np.abs(self.mj_model.actuator_forcerange[actuator_ids, 1])
            )
            self.root_low_steps = _duration_to_steps(
                task.terminate_root_z_low_duration_s, task.control_timestep
            )
            self.upright_tilt_steps = _duration_to_steps(
                task.terminate_upright_tilt_duration_s,
                task.control_timestep,
            )
            self.airborne_steps = _duration_to_steps(
                task.terminate_airborne_duration_s, task.control_timestep
            )
            self.nonfoot_contact_steps = _duration_to_steps(
                task.terminate_nonfoot_contact_duration_s,
                task.control_timestep,
            )
            self.self_contact_steps = _duration_to_steps(
                task.terminate_self_contact_duration_s,
                task.control_timestep,
            )
            self.stagnation_window_steps = _duration_to_steps(
                reward_settings.stagnation_window_s,
                task.control_timestep,
            )
            self.low_progress_window_steps = _duration_to_steps(
                task.terminate_low_progress_window_s,
                task.control_timestep,
            )
            self.low_progress_duration_steps = _duration_to_steps(
                task.terminate_low_progress_duration_s,
                task.control_timestep,
            )

        @property
        def observation_size(self):
            if task.asymmetric_observation_enabled:
                if not task.gait_phase_enabled:
                    raise ValueError(
                        "asymmetric Unitree-style observations require gait phase"
                    )
                heading_extra = (
                    WALKING_HEADING_OBSERVATION_SIZE_3D
                    if task.heading_observation_enabled
                    else 0
                )
                return {
                    "state": (
                        WALKING_ASYMMETRIC_ACTOR_OBSERVATION_SIZE_3D
                        + heading_extra
                    ),
                    "privileged_state": (
                        WALKING_ASYMMETRIC_CRITIC_OBSERVATION_SIZE_3D
                        + heading_extra
                    ),
                }
            return (
                WALKING_PHASE_OBSERVATION_SIZE_3D
                if task.gait_phase_enabled
                else WALKING_OBSERVATION_SIZE_3D
            )

        @property
        def action_size(self):
            return WALKING_ACTION_SIZE_3D

        @property
        def backend(self):
            return "mjx"

        def _zero_metrics(self):
            zero = jp.zeros((), dtype=jp.float32)
            return {
                "reward": zero,
                "reward_total": zero,
                **{
                    f"reward_{name}": zero
                    for name in WALKING_REWARD_TERM_NAMES_3D
                },
                "forward_velocity_m_s": zero,
                "forward_progress_m": zero,
                "velocity_error_m_s": zero,
                "vertical_velocity_m_s": zero,
                "roll_pitch_angular_velocity_rms": zero,
                "root_x_m": zero,
                "root_y_m": zero,
                "root_z_m": zero,
                "root_height_error_m": zero,
                "lateral_drift_m": zero,
                "lateral_progress_m": zero,
                "lateral_velocity_m_s": zero,
                "upright_tilt_rad": zero,
                "heading_error_rad": zero,
                "heading_change_rad": zero,
                "heading_abs_peak_increment_rad": zero,
                "yaw_rate_rad_s": zero,
                "foot_contact_count": zero,
                "foot_air_time_reward": zero,
                "foot_air_time_mean_s": zero,
                "touchdown_count": zero,
                "touchdown_air_time_sum_s": zero,
                "gait_contact_reward": zero,
                "swing_clearance_reward": zero,
                "foot_clearance_cost": zero,
                "gait_phase": zero,
                "foot_slip_rms_m_s": zero,
                "nonfoot_ground_contact_count": zero,
                "nonfoot_ground_depth_m": zero,
                "nonfoot_ground_max_force_n": zero,
                "nonfoot_ground_peak_force_n": zero,
                "self_contact_count": zero,
                "self_contact_depth_m": zero,
                "airborne_active": zero,
                "airborne_step_count": zero,
                "root_low_step_count": zero,
                "upright_tilt_step_count": zero,
                "nonfoot_contact_step_count": zero,
                "self_contact_step_count": zero,
                "low_progress_step_count": zero,
                "action_rms": zero,
                "action_rate_rms": zero,
                "joint_velocity_rms_rad_s": zero,
                "joint_limit_cost": zero,
                "normalized_torque_rms": zero,
                "desired_speed_m_s": zero,
                "command_forward_velocity_m_s": zero,
                "command_lateral_velocity_m_s": zero,
                "command_yaw_rate_rad_s": zero,
                "planar_velocity_error_m_s": zero,
                "overspeed_m_s": zero,
                "yaw_rate_error_rad_s": zero,
                "progress_window_m": zero,
                "stagnation_fraction": zero,
                "low_progress_window_m": zero,
                "low_progress_required_m": zero,
                "low_progress_active": zero,
                "failed": zero,
                "timeout": zero,
                "failure_nonfinite": zero,
                "failure_nonfinite_action": zero,
                "failure_nonfinite_physics": zero,
                "failure_root_low": zero,
                "failure_root_high": zero,
                "failure_upright_tilt": zero,
                "lateral_drift_exceeded": zero,
                "failure_airborne": zero,
                "failure_nonfoot_depth": zero,
                "failure_nonfoot_contact": zero,
                "failure_self_contact_depth": zero,
                "failure_self_contact": zero,
                "failure_low_progress": zero,
                **{
                    f"foot_contact_{label}": zero
                    for label in WALKING_FOOT_LABELS_3D
                },
                **{
                    f"foot_air_time_{label}_s": zero
                    for label in WALKING_FOOT_LABELS_3D
                },
                **{
                    f"touchdown_count_{label}": zero
                    for label in WALKING_FOOT_LABELS_3D
                },
                **{
                    f"touchdown_air_time_sum_{label}_s": zero
                    for label in WALKING_FOOT_LABELS_3D
                },
                **{
                    f"foot_slip_{label}_m_s": zero
                    for label in WALKING_FOOT_LABELS_3D
                },
                **{
                    f"action_rms_{label}": zero
                    for label in WALKING_FOOT_LABELS_3D
                },
                **{
                    f"action_rms_{label}": zero
                    for label in WALKING_ACTION_GROUP_LABELS_3D
                },
                **{
                    f"action_saturation_{label}": zero
                    for label in WALKING_ACTION_GROUP_LABELS_3D
                },
                "action_rms_left_right_delta": zero,
            }

        def _sanitize_observation(self, observation):
            return jax.tree_util.tree_map(
                lambda value: jp.nan_to_num(
                    value, nan=0.0, posinf=0.0, neginf=0.0
                ),
                observation,
            )

        def reset(self, rng):
            rng = jax.random.fold_in(rng, self.seed)
            joint_key, velocity_key, root_velocity_key, command_key = (
                jax.random.split(rng, 4)
            )
            mirror_key = jax.random.fold_in(rng, 10_001)
            joint_noise = jax.random.uniform(
                joint_key,
                shape=(WALKING_ACTION_SIZE_3D,),
                minval=-task.reset_joint_noise_rad,
                maxval=task.reset_joint_noise_rad,
            )
            velocity_noise = jax.random.uniform(
                velocity_key,
                shape=(self.mj_model.nv,),
                minval=-task.reset_velocity_noise,
                maxval=task.reset_velocity_noise,
            )
            velocity_noise = velocity_noise.at[:2].set(
                jax.random.uniform(
                    root_velocity_key,
                    shape=(2,),
                    minval=-task.reset_root_xy_velocity_noise_m_s,
                    maxval=task.reset_root_xy_velocity_noise_m_s,
                )
            )
            velocity_noise = velocity_noise.at[5].set(
                jax.random.uniform(
                    jax.random.fold_in(root_velocity_key, 1),
                    shape=(),
                    minval=-task.reset_root_yaw_rate_noise_rad_s,
                    maxval=task.reset_root_yaw_rate_noise_rad_s,
                )
            )
            command = self._sample_command(command_key)
            symmetry_mirrored = jp.asarray(
                task.symmetry_augmentation_enabled
            ) & jax.random.bernoulli(
                mirror_key, p=task.symmetry_mirror_probability
            )
            start_target = jp.clip(
                self.nominal_ctrl + joint_noise,
                self.joint_low,
                self.joint_high,
            )
            qpos = self.reset_qpos.at[self.joint_qpos_indices].set(start_target)
            qpos = qpos.at[0].set(0.0)
            qpos = qpos.at[1].set(0.0)
            data = self.base_data.replace(
                qpos=qpos,
                qvel=velocity_noise,
                ctrl=start_target,
            )
            data = mjx.forward(self.sys, data)
            contacts = self._contact_metrics(data)
            body = self._body_metrics(data)
            foot_position = data.site_xpos[self.foot_site_ids]
            torso_rotation = jp.reshape(
                data.xmat[self.torso_body_id], (3, 3)
            )
            foot_position_local = torso_local_points_3d(
                jp,
                torso_rotation,
                data.xpos[self.torso_body_id],
                foot_position,
            )
            last_foot_contact = contacts["foot_ground"] > 0.0
            info = {
                "initial_root_y": data.qpos[1],
                "previous_root_x": data.qpos[0],
                "previous_root_y": data.qpos[1],
                "previous_heading_error": body["heading_error"],
                "unwrapped_heading_error": body["heading_error"],
                "heading_abs_peak_rad": jp.abs(body["heading_error"]),
                "previous_foot_position": foot_position,
                "previous_foot_position_local": foot_position_local,
                "progress_position_history": jp.tile(
                    data.qpos[:2][None, :],
                    (self.stagnation_window_steps, 1),
                ),
                "progress_history_index": jp.asarray(0, dtype=jp.int32),
                "low_progress_position_history": jp.tile(
                    data.qpos[:2][None, :],
                    (self.low_progress_window_steps, 1),
                ),
                "low_progress_history_index": jp.asarray(0, dtype=jp.int32),
                "last_foot_contact": last_foot_contact,
                "foot_air_time": jp.zeros((4,), dtype=jp.float32),
                "gait_phase": jp.asarray(0.0, dtype=jp.float32),
                "last_policy_action": jp.zeros(
                    (WALKING_ACTION_SIZE_3D,), dtype=jp.float32
                ),
                "last_joint_velocity": data.qvel[self.joint_dof_indices],
                "last_target": start_target,
                "root_low_step_count": jp.asarray(0, dtype=jp.int32),
                "upright_tilt_step_count": jp.asarray(0, dtype=jp.int32),
                "airborne_step_count": jp.asarray(0, dtype=jp.int32),
                "nonfoot_contact_step_count": jp.asarray(0, dtype=jp.int32),
                "self_contact_step_count": jp.asarray(0, dtype=jp.int32),
                "low_progress_step_count": jp.asarray(0, dtype=jp.int32),
                "nonfoot_ground_peak_force_n": jp.zeros(
                    (), dtype=jp.float32
                ),
                "step_count": jp.asarray(0, dtype=jp.int32),
                "command": command,
                "command_locked": jp.asarray(False),
                "command_step_count": jp.asarray(0, dtype=jp.int32),
                "symmetry_mirrored": symmetry_mirrored,
                "time_out": jp.zeros((), dtype=jp.float32),
                "rng": rng,
            }
            observation = self._observation(
                data,
                contacts,
                body,
                initial_root_y=data.qpos[1],
                policy_action=info["last_policy_action"],
                command=command,
                gait_phase=info["gait_phase"],
                foot_air_time=info["foot_air_time"],
                symmetry_mirrored=symmetry_mirrored,
                noise_key=jax.random.fold_in(rng, 99),
            )
            return State(
                data,
                self._sanitize_observation(observation),
                jp.zeros((), dtype=jp.float32),
                jp.zeros((), dtype=jp.float32),
                metrics=self._zero_metrics(),
                info=info,
            )

        def reset_for_evaluation(
            self,
            rng,
            command,
            gait_phase,
            symmetry_mirrored=False,
        ):
            """Reset with a fixed command and caller-selected gait phase.

            The override is represented in the initial observation and the
            command remains locked for the whole rollout.  The optional mirror
            flag supports frozen-policy equivariance diagnostics; ordinary
            evaluation and training reset behavior are unchanged.
            """

            state = self.reset(rng)
            command = jp.asarray(command, dtype=state.info["command"].dtype)
            symmetry_mirrored = jp.asarray(symmetry_mirrored, dtype=jp.bool_)
            gait_phase = jp.mod(
                jp.asarray(gait_phase, dtype=state.info["gait_phase"].dtype),
                1.0,
            )
            contacts = self._contact_metrics(state.pipeline_state)
            body = self._body_metrics(state.pipeline_state)
            info = {
                **state.info,
                "command": command,
                "command_locked": jp.asarray(True),
                "command_step_count": jp.asarray(0, dtype=jp.int32),
                "gait_phase": gait_phase,
                "symmetry_mirrored": symmetry_mirrored,
            }
            observation = self._observation(
                state.pipeline_state,
                contacts,
                body,
                initial_root_y=info["initial_root_y"],
                policy_action=info["last_policy_action"],
                command=command,
                gait_phase=gait_phase,
                foot_air_time=info["foot_air_time"],
                symmetry_mirrored=info["symmetry_mirrored"],
                noise_key=jax.random.fold_in(rng, 99),
            )
            return state.replace(
                obs=self._sanitize_observation(observation),
                info=info,
            )

        def step(self, state, action):
            step_rng = jax.random.fold_in(
                state.info["rng"], state.info["step_count"]
            )
            command_steps = max(
                1, int(round(task.command_resample_time_s / task.control_timestep))
            )
            # The action was produced from state.obs and must therefore be
            # rewarded against the same command that state.obs contained.
            # A newly sampled command is exposed only in the next observation.
            command = state.info["command"]
            next_command_step_count = state.info["command_step_count"] + 1
            resample_next_command = (
                ~state.info["command_locked"]
            ) & (next_command_step_count >= command_steps)
            next_command = jax.lax.cond(
                resample_next_command,
                lambda key: self._sample_command(key),
                lambda key: command,
                step_rng,
            )
            progress_command_changed = resample_next_command & (
                jp.linalg.norm(next_command[:2] - command[:2]) > 1.0e-6
            )
            action_finite = jp.all(jp.isfinite(action))
            actor_policy_action = jp.nan_to_num(
                jp.clip(action, -1.0, 1.0),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            policy_action = jp.where(
                state.info["symmetry_mirrored"],
                mirror_walking_action_3d(jp, actor_policy_action),
                actor_policy_action,
            )
            control_dt = task.control_timestep
            target = jp.clip(
                self.nominal_ctrl
                + policy_action * self.action_scales,
                self.joint_low,
                self.joint_high,
            )
            data = state.pipeline_state.replace(ctrl=target)

            def physics_step(carry, _):
                return mjx.step(self.sys, carry), None

            candidate_data = jax.lax.scan(
                physics_step, data, (), length=task.action_repeat
            )[0]
            _, _, candidate_contact_distance = self._contact_arrays(
                candidate_data
            )
            physics_finite = (
                jp.all(jp.isfinite(candidate_data.qpos))
                & jp.all(jp.isfinite(candidate_data.qvel))
                & jp.all(jp.isfinite(candidate_data.qacc))
                & jp.all(jp.isfinite(candidate_data.actuator_force))
                & jp.all(jp.isfinite(candidate_data.xpos))
                & jp.all(jp.isfinite(candidate_data.xmat))
                & jp.all(jp.isfinite(candidate_data.site_xpos))
                & jp.all(jp.isfinite(candidate_contact_distance))
            )
            transition_finite = action_finite & physics_finite
            data = jax.lax.cond(
                transition_finite,
                lambda _: candidate_data,
                lambda _: state.pipeline_state,
                operand=None,
            )
            policy_action = jp.where(
                transition_finite,
                policy_action,
                state.info["last_policy_action"],
            )
            target = jp.where(
                transition_finite, target, state.info["last_target"]
            )
            contacts = self._contact_metrics(data)
            body = self._body_metrics(data)
            rotation = jp.reshape(data.xmat[self.torso_body_id], (3, 3))
            body_linear_velocity, body_angular_velocity = (
                freejoint_body_velocity_3d(jp, rotation, data.qvel)
            )
            reward_planar_velocity = heading_frame_planar_velocity_3d(
                jp, rotation, data.qvel[:3]
            )
            root_x, root_y, root_z = data.qpos[:3]
            root_xy = data.qpos[:2]
            progress_history_index = state.info["progress_history_index"]
            progress_reference_xy = state.info[
                "progress_position_history"
            ][progress_history_index]
            world_window_displacement = jp.concatenate(
                (root_xy - progress_reference_xy, jp.zeros((1,)))
            )
            heading_window_displacement = heading_frame_planar_velocity_3d(
                jp, rotation, world_window_displacement
            )
            command_speed = jp.linalg.norm(command[:2])
            command_direction = command[:2] / jp.maximum(
                command_speed, 1.0e-6
            )
            progress_window_m = jp.dot(
                heading_window_displacement, command_direction
            )
            progress_window_ready = (
                state.info["command_step_count"] + 1
                >= self.stagnation_window_steps
            )
            stagnation_fraction = jp.where(
                progress_window_ready & (command_speed > 0.05),
                jp.clip(
                    (
                        reward_settings.stagnation_min_progress_m
                        - progress_window_m
                    )
                    / max(
                        reward_settings.stagnation_min_progress_m,
                        1.0e-6,
                    ),
                    0.0,
                    1.0,
                ),
                jp.asarray(0.0),
            )

            low_progress_history_index = state.info[
                "low_progress_history_index"
            ]
            low_progress_reference_xy = state.info[
                "low_progress_position_history"
            ][low_progress_history_index]
            low_progress_world_displacement = jp.concatenate(
                (root_xy - low_progress_reference_xy, jp.zeros((1,)))
            )
            low_progress_heading_displacement = (
                heading_frame_planar_velocity_3d(
                    jp, rotation, low_progress_world_displacement
                )
            )
            low_progress_window_m = low_progress_heading_displacement[0]
            low_progress_required_m = required_forward_progress_3d(
                jp,
                command[0],
                window_s=task.terminate_low_progress_window_s,
                command_ratio=task.terminate_low_progress_command_ratio,
                cap_m=task.terminate_low_progress_cap_m,
            )
            low_progress_window_ready = (
                state.info["command_step_count"] + 1
                >= self.low_progress_window_steps
            )
            low_progress_active = (
                task.terminate_low_progress_enabled
                & low_progress_window_ready
                & (command[0] > 0.05)
                & (low_progress_window_m < low_progress_required_m)
            )
            low_progress_step_count = _next_active_count(
                jp,
                low_progress_active,
                state.info["low_progress_step_count"],
            )
            updated_low_progress_history = state.info[
                "low_progress_position_history"
            ].at[low_progress_history_index].set(root_xy)
            reset_low_progress_history = jp.tile(
                root_xy[None, :], (self.low_progress_window_steps, 1)
            )
            low_progress_position_history = jp.where(
                progress_command_changed,
                reset_low_progress_history,
                updated_low_progress_history,
            )
            next_low_progress_history_index = jp.where(
                progress_command_changed,
                jp.asarray(0, dtype=jp.int32),
                (low_progress_history_index + 1)
                % self.low_progress_window_steps,
            )
            updated_progress_history = state.info[
                "progress_position_history"
            ].at[progress_history_index].set(root_xy)
            reset_progress_history = jp.tile(
                root_xy[None, :], (self.stagnation_window_steps, 1)
            )
            progress_position_history = jp.where(
                progress_command_changed,
                reset_progress_history,
                updated_progress_history,
            )
            next_progress_history_index = jp.where(
                progress_command_changed,
                jp.asarray(0, dtype=jp.int32),
                (progress_history_index + 1) % self.stagnation_window_steps,
            )
            forward_velocity = reward_planar_velocity[0]
            lateral_velocity = reward_planar_velocity[1]
            vertical_velocity = body_linear_velocity[2]
            yaw_rate = body_angular_velocity[2]
            planar_velocity_error = jp.linalg.norm(
                reward_planar_velocity - command[:2]
            )
            overspeed = command_overspeed_3d(
                jp,
                reward_planar_velocity,
                command,
                reward_settings.overspeed_margin_m_s,
            )
            roll_pitch_angular_velocity_squared = jp.mean(
                jp.square(body_angular_velocity[:2])
            )
            forward_progress = root_x - state.info["previous_root_x"]
            lateral_progress = root_y - state.info["previous_root_y"]
            lateral_drift = root_y - state.info["initial_root_y"]
            root_height_error = root_z - task.nominal_root_height_m
            heading_delta = jp.arctan2(
                jp.sin(
                    body["heading_error"]
                    - state.info["previous_heading_error"]
                ),
                jp.cos(
                    body["heading_error"]
                    - state.info["previous_heading_error"]
                ),
            )
            unwrapped_heading_error = (
                state.info["unwrapped_heading_error"] + heading_delta
            )
            heading_abs_peak_rad = jp.maximum(
                state.info["heading_abs_peak_rad"],
                jp.abs(unwrapped_heading_error),
            )
            heading_abs_peak_increment_rad = (
                heading_abs_peak_rad
                - state.info["heading_abs_peak_rad"]
            )

            foot_contact = contacts["foot_ground"] > 0.0
            gait_phase = state.info["gait_phase"]
            desired_foot_contact = diagonal_contact_schedule_3d(
                jp, gait_phase, task.gait_duty_factor
            )
            gait_contact_reward = jp.where(
                task.gait_phase_enabled,
                contact_schedule_reward_3d(
                    jp, foot_contact, desired_foot_contact
                ),
                jp.asarray(0.0),
            )
            foot_position = data.site_xpos[self.foot_site_ids]
            foot_height = jp.maximum(
                foot_position[:, 2] - task.foot_radius_m, 0.0
            )
            foot_velocity_xy = (
                foot_position[:, :2]
                - state.info["previous_foot_position"][:, :2]
            ) / control_dt
            foot_vertical_velocity = (
                foot_position[:, 2]
                - state.info["previous_foot_position"][:, 2]
            ) / control_dt
            foot_position_local = torso_local_points_3d(
                jp,
                rotation,
                data.xpos[self.torso_body_id],
                foot_position,
            )
            foot_velocity_local_xy = (
                foot_position_local[:, :2]
                - state.info["previous_foot_position_local"][:, :2]
            ) / control_dt
            swing_clearance_reward = swing_clearance_reward_3d(
                jp,
                foot_contact,
                foot_height,
                foot_velocity_local_xy,
                clearance_m=reward_settings.swing_clearance_m,
                swing_speed_m_s=(
                    reward_settings.swing_clearance_speed_m_s
                ),
                target_sigma_m=(
                    reward_settings.swing_clearance_target_sigma_m
                ),
                target_tracking=(
                    reward_settings.swing_clearance_target_tracking
                ),
            )
            foot_clearance_cost = jp.mean(
                jp.square(
                    (
                        foot_height
                        - reward_settings.foot_clearance_target_m
                    )
                    / max(reward_settings.foot_clearance_target_m, 1.0e-4)
                )
                * (
                    jp.linalg.norm(foot_velocity_local_xy, axis=1)
                    / max(reward_settings.swing_clearance_speed_m_s, 1.0e-4)
                )
                * (~foot_contact).astype(jp.float32)
            )
            foot_slip_velocity_squared = (
                jp.sum(
                    foot_contact
                    * jp.sum(jp.square(foot_velocity_xy), axis=1)
                )
                / jp.maximum(jp.sum(foot_contact), 1).astype(jp.float32)
            )
            foot_slip_speed = jp.where(
                foot_contact,
                jp.linalg.norm(foot_velocity_xy, axis=1),
                0.0,
            )
            air_time_at_touchdown = state.info["foot_air_time"] + control_dt
            touchdown = foot_contact & (~state.info["last_foot_contact"])
            soft_landing_cost = jp.mean(
                touchdown.astype(jp.float32)
                * jp.square(
                    jp.minimum(foot_vertical_velocity, 0.0)
                    / max(
                        reward_settings.soft_landing_velocity_m_s,
                        1.0e-4,
                    )
                )
            )
            air_time_span = max(
                reward_settings.foot_air_time_cap_s
                - reward_settings.foot_air_time_threshold_s,
                1.0e-4,
            )
            foot_air_time_reward = jp.mean(
                jp.where(
                    touchdown,
                    jp.clip(
                        air_time_at_touchdown
                        - reward_settings.foot_air_time_threshold_s,
                        0.0,
                        air_time_span,
                    )
                    / air_time_span,
                    0.0,
                )
            )
            foot_air_time = jp.where(
                foot_contact,
                0.0,
                air_time_at_touchdown,
            )
            touchdown_count = jp.sum(touchdown).astype(jp.float32)
            touchdown_air_time_sum_s = jp.sum(
                jp.where(touchdown, air_time_at_touchdown, 0.0)
            )

            joint_position = data.qpos[self.joint_qpos_indices]
            joint_velocity = data.qvel[self.joint_dof_indices]
            joint_acceleration_squared = jp.mean(
                jp.square(
                    (joint_velocity - state.info["last_joint_velocity"])
                    / control_dt
                )
            )
            action_rate_cost = jp.mean(
                jp.square(policy_action - state.info["last_policy_action"])
            )
            action_magnitude_cost = jp.mean(jp.square(policy_action))
            action_by_leg = policy_action.reshape((4, 3))
            leg_action_rms = jp.sqrt(
                jp.mean(
                    jp.square(action_by_leg),
                    axis=1,
                )
            )
            action_group_rms = jp.sqrt(
                jp.mean(jp.square(action_by_leg), axis=0)
            )
            action_group_saturation = jp.mean(
                (
                    jp.abs(action_by_leg)
                    >= WALKING_ACTION_SATURATION_THRESHOLD_3D
                ).astype(jp.float32),
                axis=0,
            )
            action_rms_left_right_delta = 0.5 * (
                leg_action_rms[0]
                + leg_action_rms[2]
                - leg_action_rms[1]
                - leg_action_rms[3]
            )
            joint_velocity_squared = jp.mean(jp.square(joint_velocity))
            lower_violation = jp.maximum(
                self.soft_joint_low - joint_position, 0.0
            )
            upper_violation = jp.maximum(
                joint_position - self.soft_joint_high, 0.0
            )
            normalized_limit_violation = (
                lower_violation + upper_violation
            ) / jp.maximum(self.soft_joint_margin, 1.0e-4)
            joint_limit_cost = jp.mean(
                jp.square(normalized_limit_violation)
            )
            command_is_still = jp.linalg.norm(command) < 0.05
            stand_still_cost = jp.where(
                command_is_still,
                jp.mean(jp.square(joint_position - self.nominal_ctrl)),
                0.0,
            )
            normalized_torque = (
                data.actuator_force[self.actuator_ids]
                / jp.maximum(self.force_limits, 1.0e-6)
            )
            torque_cost = jp.mean(jp.square(normalized_torque))
            projected_gravity_xy_squared = jp.sum(
                jp.square(rotation.T @ jp.asarray((0.0, 0.0, -1.0)))[:2]
            )
            angular_momentum_squared = jp.mean(
                jp.square(
                    data._impl.subtree_angmom[self.torso_body_id]
                    / self.angular_momentum_scale
                )
            )

            root_low_active = root_z < task.terminate_root_z_min
            upright_tilt_active = (
                body["upright_tilt"] > task.terminate_upright_tilt_rad
            )
            airborne_active = contacts["foot_ground_count"] < 0.5
            nonfoot_active = (
                contacts["nonfoot_ground_max_force_n"]
                > task.terminate_nonfoot_force_min_n
            )
            self_contact_active = contacts["self_contact_count"] > 0.0
            root_low_step_count = _next_active_count(
                jp, root_low_active, state.info["root_low_step_count"]
            )
            upright_tilt_step_count = _next_active_count(
                jp,
                upright_tilt_active,
                state.info["upright_tilt_step_count"],
            )
            airborne_step_count = _next_active_count(
                jp, airborne_active, state.info["airborne_step_count"]
            )
            nonfoot_contact_step_count = _next_active_count(
                jp,
                nonfoot_active,
                state.info["nonfoot_contact_step_count"],
            )
            self_contact_step_count = _next_active_count(
                jp,
                self_contact_active,
                state.info["self_contact_step_count"],
            )
            nonfoot_ground_peak_force_n = jp.maximum(
                state.info["nonfoot_ground_peak_force_n"],
                contacts["nonfoot_ground_max_force_n"],
            )
            # Brax forms episode metrics by summing per-step metrics.  Emitting
            # only the positive peak increment makes the episode sum equal the
            # actual peak force instead of an average of per-step maxima.
            nonfoot_ground_peak_force_increment_n = (
                nonfoot_ground_peak_force_n
                - state.info["nonfoot_ground_peak_force_n"]
            )

            failure_nonfinite_action = ~action_finite
            failure_nonfinite_physics = action_finite & (~physics_finite)
            failure_nonfinite = ~transition_finite
            failure_root_low = root_low_step_count >= self.root_low_steps
            failure_root_high = root_z > task.terminate_root_z_max
            failure_upright_tilt = (
                upright_tilt_step_count >= self.upright_tilt_steps
            )
            lateral_drift_exceeded = (
                jp.abs(lateral_drift) > task.diagnostic_lateral_drift_m
            )
            failure_airborne = airborne_step_count >= self.airborne_steps
            failure_nonfoot_depth = (
                contacts["nonfoot_ground_depth"]
                > task.terminate_nonfoot_depth_m
            )
            failure_nonfoot_contact = (
                nonfoot_contact_step_count >= self.nonfoot_contact_steps
            )
            failure_self_contact_depth = (
                contacts["self_contact_depth"]
                > task.terminate_self_contact_depth_m
            )
            failure_self_contact = (
                self_contact_step_count >= self.self_contact_steps
            )
            failure_low_progress = (
                task.terminate_low_progress_enabled
                & (
                    low_progress_step_count
                    >= self.low_progress_duration_steps
                )
            )
            failed_bool = (
                failure_nonfinite
                | failure_root_low
                | failure_root_high
                | failure_upright_tilt
                | failure_airborne
                | failure_nonfoot_depth
                | failure_nonfoot_contact
                | failure_self_contact_depth
                | failure_self_contact
                | failure_low_progress
            )
            failure_severe = failed_bool & (~failure_nonfinite)
            step_count = state.info["step_count"] + 1
            timeout_bool = (step_count >= task.episode_length) & (~failed_bool)
            # Brax PPO bootstraps healthy time limits via info["time_out"],
            # while genuine failures remain ordinary terminal transitions.
            done = (failed_bool | timeout_bool).astype(jp.float32)
            remaining_fraction = jp.maximum(
                task.episode_length - step_count, 0
            ).astype(jp.float32) / max(task.episode_length - 1, 1)

            raw_reward_terms = reward_terms_walking_3d(
                jp,
                reward_settings,
                {
                    "planar_velocity_error_norm": planar_velocity_error,
                    "overspeed": overspeed,
                    "yaw_rate_error": yaw_rate - command[2],
                    "linear_command_active": (
                        jp.linalg.norm(command[:2]) > 0.05
                    ),
                    "normalized_forward_velocity": (
                        normalized_command_progress_3d(
                            jp, reward_planar_velocity, command
                        )
                    ),
                    "upright_tilt": body["upright_tilt"],
                    "stagnation_fraction": stagnation_fraction,
                    "root_height_error": root_height_error,
                    "heading_error": body["heading_error"],
                    "lateral_velocity": lateral_velocity,
                    "lateral_drift": lateral_drift,
                    "vertical_velocity": vertical_velocity,
                    "roll_pitch_angular_velocity_squared": (
                        roll_pitch_angular_velocity_squared
                    ),
                    "projected_gravity_xy_squared": (
                        projected_gravity_xy_squared
                    ),
                    "angular_momentum_squared": angular_momentum_squared,
                    "foot_air_time_reward": foot_air_time_reward,
                    "gait_contact_reward": gait_contact_reward,
                    "locomotion_active": (
                        jp.linalg.norm(command[:2]) > 0.05
                    ).astype(jp.float32),
                    "swing_clearance_reward": swing_clearance_reward,
                    "foot_clearance_cost": foot_clearance_cost,
                    "foot_slip_velocity_squared": (
                        foot_slip_velocity_squared
                    ),
                    "soft_landing_cost": soft_landing_cost,
                    "action_rate_cost": action_rate_cost,
                    "action_magnitude_cost": action_magnitude_cost,
                    "joint_velocity_squared": joint_velocity_squared,
                    "joint_acceleration_squared": (
                        joint_acceleration_squared
                    ),
                    "joint_limit_cost": joint_limit_cost,
                    "stand_still_cost": stand_still_cost,
                    "torque_cost": torque_cost,
                    "nonfoot_contact_active": nonfoot_active.astype(
                        jp.float32
                    ),
                    "nonfoot_depth": contacts["nonfoot_ground_depth"],
                    "self_contact_active": self_contact_active.astype(
                        jp.float32
                    ),
                    "self_contact_depth": contacts["self_contact_depth"],
                    "failed": failed_bool.astype(jp.float32),
                    "failure_severe": failure_severe.astype(jp.float32),
                    "failure_nonfinite": failure_nonfinite.astype(jp.float32),
                    "remaining_fraction": remaining_fraction,
                },
            )
            raw_reward_terms = {
                name: (
                    value
                    if name in ("termination", "early_termination")
                    else jp.where(failure_nonfinite, 0.0, value)
                )
                for name, value in raw_reward_terms.items()
            }
            reward = jp.nan_to_num(
                sum(raw_reward_terms.values()),
                nan=-reward_settings.nonfinite_termination,
                posinf=-reward_settings.nonfinite_termination,
                neginf=-reward_settings.nonfinite_termination,
            )
            rewards = {
                f"reward_{name}": jp.nan_to_num(
                    value, nan=0.0, posinf=0.0, neginf=0.0
                )
                for name, value in raw_reward_terms.items()
            }

            info = {
                **state.info,
                "previous_root_x": root_x,
                "previous_root_y": root_y,
                "previous_heading_error": body["heading_error"],
                "unwrapped_heading_error": unwrapped_heading_error,
                "heading_abs_peak_rad": heading_abs_peak_rad,
                "previous_foot_position": foot_position,
                "previous_foot_position_local": foot_position_local,
                "progress_position_history": progress_position_history,
                "progress_history_index": next_progress_history_index,
                "low_progress_position_history": (
                    low_progress_position_history
                ),
                "low_progress_history_index": (
                    next_low_progress_history_index
                ),
                "last_foot_contact": foot_contact,
                "foot_air_time": foot_air_time,
                "gait_phase": jp.mod(
                    gait_phase + control_dt / task.gait_cycle_time_s, 1.0
                ),
                "last_policy_action": policy_action,
                "last_joint_velocity": joint_velocity,
                "last_target": target,
                "root_low_step_count": root_low_step_count,
                "upright_tilt_step_count": upright_tilt_step_count,
                "airborne_step_count": airborne_step_count,
                "nonfoot_contact_step_count": nonfoot_contact_step_count,
                "self_contact_step_count": self_contact_step_count,
                "low_progress_step_count": jp.where(
                    progress_command_changed,
                    jp.asarray(0, dtype=jp.int32),
                    low_progress_step_count,
                ),
                "nonfoot_ground_peak_force_n": (
                    nonfoot_ground_peak_force_n
                ),
                "step_count": step_count,
                "command": next_command,
                "command_step_count": jp.where(
                    resample_next_command,
                    jp.asarray(0, dtype=jp.int32),
                    next_command_step_count,
                ),
                "time_out": timeout_bool.astype(jp.float32),
            }
            metrics = {
                "reward": reward,
                "reward_total": reward,
                **rewards,
                "forward_velocity_m_s": forward_velocity,
                "forward_progress_m": forward_progress,
                "velocity_error_m_s": forward_velocity - command[0],
                "vertical_velocity_m_s": vertical_velocity,
                "roll_pitch_angular_velocity_rms": jp.sqrt(
                    roll_pitch_angular_velocity_squared
                ),
                "root_x_m": root_x,
                "root_y_m": root_y,
                "root_z_m": root_z,
                "root_height_error_m": root_height_error,
                "lateral_drift_m": lateral_drift,
                "lateral_progress_m": lateral_progress,
                "lateral_velocity_m_s": lateral_velocity,
                "upright_tilt_rad": body["upright_tilt"],
                "heading_error_rad": body["heading_error"],
                "heading_change_rad": heading_delta,
                "heading_abs_peak_increment_rad": (
                    heading_abs_peak_increment_rad
                ),
                "yaw_rate_rad_s": yaw_rate,
                "foot_contact_count": contacts["foot_ground_count"],
                "foot_air_time_reward": foot_air_time_reward,
                "foot_air_time_mean_s": jp.mean(foot_air_time),
                "touchdown_count": touchdown_count,
                "touchdown_air_time_sum_s": touchdown_air_time_sum_s,
                "gait_contact_reward": gait_contact_reward,
                "swing_clearance_reward": swing_clearance_reward,
                "foot_clearance_cost": foot_clearance_cost,
                "gait_phase": gait_phase,
                "foot_slip_rms_m_s": jp.sqrt(foot_slip_velocity_squared),
                **{
                    f"foot_contact_{label}": foot_contact[index].astype(
                        jp.float32
                    )
                    for index, label in enumerate(WALKING_FOOT_LABELS_3D)
                },
                **{
                    f"foot_air_time_{label}_s": foot_air_time[index]
                    for index, label in enumerate(WALKING_FOOT_LABELS_3D)
                },
                **{
                    f"touchdown_count_{label}": touchdown[index].astype(
                        jp.float32
                    )
                    for index, label in enumerate(WALKING_FOOT_LABELS_3D)
                },
                **{
                    f"touchdown_air_time_sum_{label}_s": jp.where(
                        touchdown[index], air_time_at_touchdown[index], 0.0
                    )
                    for index, label in enumerate(WALKING_FOOT_LABELS_3D)
                },
                **{
                    f"foot_slip_{label}_m_s": foot_slip_speed[index]
                    for index, label in enumerate(WALKING_FOOT_LABELS_3D)
                },
                **{
                    f"action_rms_{label}": leg_action_rms[index]
                    for index, label in enumerate(WALKING_FOOT_LABELS_3D)
                },
                **{
                    f"action_rms_{label}": action_group_rms[index]
                    for index, label in enumerate(
                        WALKING_ACTION_GROUP_LABELS_3D
                    )
                },
                **{
                    f"action_saturation_{label}": (
                        action_group_saturation[index]
                    )
                    for index, label in enumerate(
                        WALKING_ACTION_GROUP_LABELS_3D
                    )
                },
                "action_rms_left_right_delta": (
                    action_rms_left_right_delta
                ),
                "nonfoot_ground_contact_count": contacts[
                    "nonfoot_ground_count"
                ],
                "nonfoot_ground_depth_m": contacts[
                    "nonfoot_ground_depth"
                ],
                "nonfoot_ground_max_force_n": contacts[
                    "nonfoot_ground_max_force_n"
                ],
                "nonfoot_ground_peak_force_n": (
                    nonfoot_ground_peak_force_increment_n
                ),
                "self_contact_count": contacts["self_contact_count"],
                "self_contact_depth_m": contacts["self_contact_depth"],
                "airborne_active": airborne_active.astype(jp.float32),
                "airborne_step_count": airborne_step_count.astype(jp.float32),
                "root_low_step_count": root_low_step_count.astype(jp.float32),
                "upright_tilt_step_count": upright_tilt_step_count.astype(
                    jp.float32
                ),
                "nonfoot_contact_step_count": (
                    nonfoot_contact_step_count.astype(jp.float32)
                ),
                "self_contact_step_count": self_contact_step_count.astype(
                    jp.float32
                ),
                "low_progress_step_count": low_progress_step_count.astype(
                    jp.float32
                ),
                "action_rms": jp.sqrt(action_magnitude_cost),
                "action_rate_rms": jp.sqrt(action_rate_cost),
                "joint_velocity_rms_rad_s": jp.sqrt(joint_velocity_squared),
                "joint_limit_cost": joint_limit_cost,
                "normalized_torque_rms": jp.sqrt(torque_cost),
                "desired_speed_m_s": command[0],
                "command_forward_velocity_m_s": command[0],
                "command_lateral_velocity_m_s": command[1],
                "command_yaw_rate_rad_s": command[2],
                "planar_velocity_error_m_s": planar_velocity_error,
                "overspeed_m_s": overspeed,
                "yaw_rate_error_rad_s": jp.abs(yaw_rate - command[2]),
                "progress_window_m": progress_window_m,
                "stagnation_fraction": stagnation_fraction,
                "low_progress_window_m": low_progress_window_m,
                "low_progress_required_m": low_progress_required_m,
                "low_progress_active": low_progress_active.astype(
                    jp.float32
                ),
                "failed": failed_bool.astype(jp.float32),
                "timeout": timeout_bool.astype(jp.float32),
                "failure_nonfinite": failure_nonfinite.astype(jp.float32),
                "failure_nonfinite_action": (
                    failure_nonfinite_action.astype(jp.float32)
                ),
                "failure_nonfinite_physics": (
                    failure_nonfinite_physics.astype(jp.float32)
                ),
                "failure_root_low": failure_root_low.astype(jp.float32),
                "failure_root_high": failure_root_high.astype(jp.float32),
                "failure_upright_tilt": failure_upright_tilt.astype(
                    jp.float32
                ),
                "lateral_drift_exceeded": lateral_drift_exceeded.astype(
                    jp.float32
                ),
                "failure_airborne": failure_airborne.astype(jp.float32),
                "failure_nonfoot_depth": failure_nonfoot_depth.astype(
                    jp.float32
                ),
                "failure_nonfoot_contact": failure_nonfoot_contact.astype(
                    jp.float32
                ),
                "failure_self_contact_depth": (
                    failure_self_contact_depth.astype(jp.float32)
                ),
                "failure_self_contact": failure_self_contact.astype(
                    jp.float32
                ),
                "failure_low_progress": failure_low_progress.astype(
                    jp.float32
                ),
            }
            observation = self._observation(
                data,
                contacts,
                body,
                initial_root_y=state.info["initial_root_y"],
                policy_action=policy_action,
                command=next_command,
                gait_phase=info["gait_phase"],
                foot_air_time=foot_air_time,
                symmetry_mirrored=state.info["symmetry_mirrored"],
                noise_key=jax.random.fold_in(step_rng, 99),
            )
            metrics = {
                name: jp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                for name, value in metrics.items()
            }
            return State(
                data,
                self._sanitize_observation(observation),
                reward,
                done,
                metrics=metrics,
                info=info,
            )

        def _contact_arrays(self, data):
            contact = data.contact
            if hasattr(contact, "geom1"):
                return contact.geom1, contact.geom2, contact.dist
            return contact.geom[:, 0], contact.geom[:, 1], contact.dist

        def _geom_in_ids(self, geom, ids):
            return jp.any(geom[:, None] == ids[None, :], axis=1)

        def _contact_metrics(self, data):
            geom1, geom2, distance = self._contact_arrays(data)
            valid = (geom1 >= 0) & (geom2 >= 0) & (distance <= 0.0)
            ground = valid & (
                (geom1 == self.floor_geom_id)
                | (geom2 == self.floor_geom_id)
            )
            geom1_foot = self._geom_in_ids(geom1, self.foot_geom_ids)
            geom2_foot = self._geom_in_ids(geom2, self.foot_geom_ids)
            foot_ground = jp.stack(
                [
                    jp.any(
                        ground & ((geom1 == foot_id) | (geom2 == foot_id))
                    ).astype(jp.float32)
                    for foot_id in self.foot_geom_id_values
                ]
            )
            nonfoot_ground = ground & (~geom1_foot) & (~geom2_foot)
            self_contact = valid & (~ground)
            contact_address = jp.asarray(
                data.contact.efc_address, dtype=jp.int32
            )
            valid_address = (
                (contact_address >= 0)
                & (contact_address + 2 < data._impl.efc_force.shape[0])
            )
            safe_address = jp.clip(
                contact_address, 0, data._impl.efc_force.shape[0] - 3
            )
            contact_force = jp.stack(
                tuple(
                    data._impl.efc_force[safe_address + offset]
                    for offset in range(3)
                ),
                axis=1,
            )
            contact_force_norm = jp.where(
                valid_address,
                jp.linalg.norm(contact_force, axis=1),
                0.0,
            )
            return {
                "foot_ground": foot_ground,
                "foot_ground_count": jp.sum(foot_ground),
                "nonfoot_ground_count": jp.sum(nonfoot_ground).astype(
                    jp.float32
                ),
                "nonfoot_ground_depth": jp.max(
                    jp.where(nonfoot_ground, -distance, 0.0)
                ),
                "nonfoot_ground_max_force_n": jp.max(
                    jp.where(nonfoot_ground, contact_force_norm, 0.0)
                ),
                "self_contact_count": jp.sum(self_contact).astype(jp.float32),
                "self_contact_depth": jp.max(
                    jp.where(self_contact, -distance, 0.0)
                ),
            }

        def _body_metrics(self, data):
            rotation = jp.reshape(data.xmat[self.torso_body_id], (3, 3))
            body_x_axis = rotation[:, 0]
            body_y_axis = rotation[:, 1]
            body_z_axis = rotation[:, 2]
            upright_tilt = jp.arccos(jp.clip(body_z_axis[2], -1.0, 1.0))
            heading_error = jp.arctan2(body_x_axis[1], body_x_axis[0])
            return {
                "body_x_axis": body_x_axis,
                "body_y_axis": body_y_axis,
                "body_z_axis": body_z_axis,
                "upright_tilt": upright_tilt,
                "heading_error": heading_error,
            }

        def _observation(
            self,
            data,
            contacts,
            body,
            *,
            initial_root_y,
            policy_action,
            command,
            gait_phase,
            foot_air_time,
            symmetry_mirrored,
            noise_key,
        ):
            del body, initial_root_y
            joint_position = data.qpos[self.joint_qpos_indices]
            joint_velocity = data.qvel[self.joint_dof_indices]
            rotation = jp.reshape(data.xmat[self.torso_body_id], (3, 3))
            body_linear_velocity, body_angular_velocity = (
                freejoint_body_velocity_3d(jp, rotation, data.qvel)
            )
            projected_gravity = rotation.T @ jp.asarray((0.0, 0.0, -1.0))
            body_x_axis = rotation[:, 0]
            heading_features = jp.stack((body_x_axis[0], body_x_axis[1]))
            command_scale = jp.asarray(
                (
                    task.observation_scale_command_linear_velocity,
                    task.observation_scale_command_linear_velocity,
                    task.observation_scale_command_yaw_rate,
                )
            )
            phase_features = gait_phase_features_3d(jp, gait_phase)
            mirrored_components = (
                mirror_walking_linear_velocity_3d(jp, body_linear_velocity),
                mirror_walking_angular_velocity_3d(jp, body_angular_velocity),
                mirror_walking_projected_gravity_3d(jp, projected_gravity),
                mirror_walking_command_3d(jp, command),
                mirror_walking_phase_features_3d(jp, phase_features),
                mirror_walking_leg_values_3d(
                    jp, joint_position - self.nominal_ctrl
                ),
                mirror_walking_leg_values_3d(jp, joint_velocity),
                mirror_walking_action_3d(jp, policy_action),
                mirror_walking_heading_features_3d(jp, heading_features),
            )
            canonical_components = (
                body_linear_velocity,
                body_angular_velocity,
                projected_gravity,
                command,
                phase_features,
                joint_position - self.nominal_ctrl,
                joint_velocity,
                policy_action,
                heading_features,
            )
            (
                actor_body_linear_velocity,
                actor_body_angular_velocity,
                actor_projected_gravity,
                actor_command,
                actor_phase_features,
                actor_joint_position,
                actor_joint_velocity,
                actor_policy_action,
                actor_heading_features,
            ) = tuple(
                jp.where(symmetry_mirrored, mirrored, canonical)
                for mirrored, canonical in zip(
                    mirrored_components, canonical_components
                )
            )
            if task.asymmetric_observation_enabled:
                # Unitree/MjLab-style actor observation.  Phase is only a clock;
                # it never maps to a joint pose or action reference.
                canonical_physical_actor = jp.concatenate(
                    (
                        body_angular_velocity,
                        projected_gravity,
                        command,
                        phase_features,
                        joint_position - self.nominal_ctrl,
                        joint_velocity,
                        policy_action,
                        *(
                            (heading_features,)
                            if task.heading_observation_enabled
                            else ()
                        ),
                    )
                )
                physical_actor = jp.concatenate(
                    (
                        actor_body_angular_velocity,
                        actor_projected_gravity,
                        actor_command,
                        actor_phase_features,
                        actor_joint_position,
                        actor_joint_velocity,
                        actor_policy_action,
                        *(
                            (actor_heading_features,)
                            if task.heading_observation_enabled
                            else ()
                        ),
                    )
                )
                actor_scale = jp.concatenate(
                    (
                        jp.full((3,), task.observation_scale_angular_velocity),
                        jp.full(
                            (3,), task.observation_scale_projected_gravity
                        ),
                        command_scale,
                        jp.full((2,), task.observation_scale_gait_phase),
                        jp.full((12,), task.observation_scale_joint_position),
                        jp.full((12,), task.observation_scale_joint_velocity),
                        jp.full((12,), task.observation_scale_previous_action),
                        *(
                            (jp.full((2,), 1.0),)
                            if task.heading_observation_enabled
                            else ()
                        ),
                    )
                )
                noise_scale = task.observation_noise_level * jp.concatenate(
                    (
                        jp.full(
                            (3,), task.observation_noise_angular_velocity_rad_s
                        ),
                        jp.full((3,), task.observation_noise_gravity),
                        jp.zeros((3,)),
                        jp.zeros((2,)),
                        jp.full(
                            (12,), task.observation_noise_joint_position_rad
                        ),
                        jp.full(
                            (12,), task.observation_noise_joint_velocity_rad_s
                        ),
                        jp.zeros((12,)),
                        *(
                            (jp.zeros((2,)),)
                            if task.heading_observation_enabled
                            else ()
                        ),
                    )
                )
            else:
                canonical_physical_actor = jp.concatenate(
                    (
                        body_linear_velocity,
                        body_angular_velocity,
                        projected_gravity,
                        command,
                        joint_position - self.nominal_ctrl,
                        joint_velocity,
                        policy_action,
                        *((phase_features,) if task.gait_phase_enabled else ()),
                    )
                )
                physical_actor = jp.concatenate(
                    (
                        actor_body_linear_velocity,
                        actor_body_angular_velocity,
                        actor_projected_gravity,
                        actor_command,
                        actor_joint_position,
                        actor_joint_velocity,
                        actor_policy_action,
                        *(
                            (actor_phase_features,)
                            if task.gait_phase_enabled
                            else ()
                        ),
                    )
                )
                actor_scale = jp.concatenate(
                    (
                        jp.full((3,), task.observation_scale_linear_velocity),
                        jp.full((3,), task.observation_scale_angular_velocity),
                        jp.full(
                            (3,), task.observation_scale_projected_gravity
                        ),
                        command_scale,
                        jp.full((12,), task.observation_scale_joint_position),
                        jp.full((12,), task.observation_scale_joint_velocity),
                        jp.full((12,), task.observation_scale_previous_action),
                        *(
                            (jp.full((2,), task.observation_scale_gait_phase),)
                            if task.gait_phase_enabled
                            else ()
                        ),
                    )
                )
                noise_scale = task.observation_noise_level * jp.concatenate(
                    (
                        jp.full(
                            (3,), task.observation_noise_linear_velocity_m_s
                        ),
                        jp.full(
                            (3,), task.observation_noise_angular_velocity_rad_s
                        ),
                        jp.full((3,), task.observation_noise_gravity),
                        jp.zeros((3,)),
                        jp.full(
                            (12,), task.observation_noise_joint_position_rad
                        ),
                        jp.full(
                            (12,), task.observation_noise_joint_velocity_rad_s
                        ),
                        jp.zeros((12,)),
                        *((jp.zeros((2,)),) if task.gait_phase_enabled else ()),
                    )
                )
            clean_actor = physical_actor * actor_scale
            clean_canonical_actor = canonical_physical_actor * actor_scale
            if task.observation_noise_enabled:
                noise = jax.random.uniform(
                    noise_key,
                    shape=physical_actor.shape,
                    minval=-1.0,
                    maxval=1.0,
                )
                actor_observation = (
                    physical_actor + noise * noise_scale
                ) * actor_scale
            else:
                actor_observation = clean_actor
            if not task.asymmetric_observation_enabled:
                return actor_observation

            foot_position = data.site_xpos[self.foot_site_ids]
            foot_height = jp.maximum(
                foot_position[:, 2] - task.foot_radius_m, 0.0
            )
            # MuJoCo cfrc_ext stores spatial torque then force for each body.
            # This is critic-only privileged simulation state.
            foot_contact_force = data._impl.cfrc_ext[
                self.foot_body_ids, 3:6
            ]
            privileged_observation = jp.concatenate(
                (
                    clean_canonical_actor,
                    body_linear_velocity
                    * task.observation_scale_linear_velocity,
                    foot_height * task.observation_scale_foot_height,
                    foot_air_time * task.observation_scale_foot_air_time,
                    contacts["foot_ground"]
                    * task.observation_scale_foot_contact,
                    jp.ravel(foot_contact_force)
                    * task.observation_scale_foot_contact_force,
                )
            )
            return {
                "state": actor_observation,
                "privileged_state": privileged_observation,
            }

        def _sample_command(self, rng):
            forward_key, lateral_key, yaw_key, stop_key = jax.random.split(rng, 4)
            command = jp.asarray(
                (
                    jax.random.uniform(
                        forward_key,
                        minval=task.command_forward_velocity_range_m_s[0],
                        maxval=task.command_forward_velocity_range_m_s[1],
                    ),
                    jax.random.uniform(
                        lateral_key,
                        minval=task.command_lateral_velocity_range_m_s[0],
                        maxval=task.command_lateral_velocity_range_m_s[1],
                    ),
                    jax.random.uniform(
                        yaw_key,
                        minval=task.command_yaw_rate_range_rad_s[0],
                        maxval=task.command_yaw_rate_range_rad_s[1],
                    ),
                )
            )
            stopped = jax.random.bernoulli(
                stop_key, task.command_deadband_probability
            )
            return jp.where(stopped, jp.zeros_like(command), command)

    return CurlRobot3DWalkingMJXEnv()


def _duration_to_steps(duration_s: float, control_timestep: float) -> int:
    return max(1, int(np.ceil(duration_s / control_timestep)))


def _next_active_count(xp, active, previous_count):
    return xp.where(
        active,
        previous_count + 1,
        xp.asarray(0, dtype=xp.int32),
    )
