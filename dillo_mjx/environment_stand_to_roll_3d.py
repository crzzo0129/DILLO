"""Pure-policy stand-to-roll MJX environment with fixed teacher shaping.

The actor controls every physics step.  CEM is never evaluated as a controller:
its recorded orbit is used only for distance shaping and the capture milestone.
The actor observation is the deployable 36 x 20 contract from
``scripts/train_ppo_deploy.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dillo_mjx.cem_matcher import build_reference_dict, cem_match_xp
from dillo_mjx.reset_grounding import make_floor_clearance
from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.config_stand_to_roll import (
    StandToRollConfig,
    validate_stand_to_roll_config,
)
from dillo_mjx.deployment_rolling_3d import (
    CONTROLLER_JOINT_NAMES_3D,
    ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
    initial_rolling_deploy_history_3d,
    push_rolling_deploy_frame_3d,
    rolling_deploy_frame_3d,
)
from dillo_mjx.environment_3d import (
    apply_physics_options_3d,
    disable_rollingquad_self_collision_3d,
    geometry_parameters_3d,
    model_path_3d,
)
from dillo_mjx.stand_to_roll_training import (
    action_center_and_scale, build_cem_bc_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACTION_SIZE_STAND_TO_ROLL = 12
OBSERVATION_SIZE_STAND_TO_ROLL = ROLLING_DEPLOY_OBSERVATION_SIZE_3D
ABDUCTION_ACTION_INDICES = (0, 3, 6, 9)


def _load_dependencies():
    try:
        import jax
        import jax.numpy as jp
        import mujoco
        from brax.envs.base import Env, State
        from mujoco import mjx
    except ImportError as exc:
        raise RuntimeError("stand-to-roll MJX dependencies are unavailable") from exc
    return jax, jp, mujoco, mjx, Env, State


def make_stand_to_roll_env_3d(
    config: StandToRollConfig | None = None,
    *,
    matcher_npz: Path | None = None,
    seed: int = 0,
):
    """Build the one-policy stand-to-roll environment."""

    config = config or StandToRollConfig()
    validate_stand_to_roll_config(config)
    jax, jp, mujoco, mjx, Env, State = _load_dependencies()
    physics = physics_profile_3d(
        config.physics_profile,
        Rolling3DConfig(
            geometry=config.geometry, episode_length=config.episode_length
        ),
    )
    matcher_path = Path(matcher_npz or (
        PROJECT_ROOT / "results" / "cem_cycle_data" / "cem_cycles.npz"
    ))
    if not matcher_path.is_file():
        raise FileNotFoundError(f"CEM matcher data not found: {matcher_path}")

    from dillo_mjx.cem_matcher import CEMStateMatcher

    matcher = CEMStateMatcher(matcher_path, num_bins=200)
    reference = {
        name: jp.asarray(value)
        for name, value in build_reference_dict(matcher).items()
    }

    class StandToRollEnv(Env):
        def __init__(self):
            self.config = config
            self.seed = seed
            self.geometry_parameters = geometry_parameters_3d(config.geometry)
            self.model_path = model_path_3d(config.geometry)
            self.mj_model = mujoco.MjModel.from_xml_path(str(self.model_path))
            apply_physics_options_3d(self.mj_model, physics)
            if not config.self_collision_enabled:
                disable_rollingquad_self_collision_3d(self.mj_model)
            if config.torque_hard_limit_nm > 0:
                # Force ranges are actuator-side; account for transmission gear.
                for name in CONTROLLER_JOINT_NAMES_3D:
                    aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_servo")
                    jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
                    if (aid < 0 or jid < 0 or self.mj_model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT
                            or self.mj_model.actuator_trnid[aid, 0] != jid
                            or np.count_nonzero(self.mj_model.actuator_trnid[:, 0] == jid) != 1):
                        raise ValueError("Torque clamp requires one direct joint actuator per controlled joint")
                    gear = abs(float(self.mj_model.actuator_gear[aid, 0]))
                    if gear <= 0:
                        raise ValueError("Joint actuator gear must be nonzero")
                    limit = config.torque_hard_limit_nm / gear
                    low, high = -limit, limit
                    if self.mj_model.actuator_forcelimited[aid]:
                        low = max(low, float(self.mj_model.actuator_forcerange[aid, 0]))
                        high = min(high, float(self.mj_model.actuator_forcerange[aid, 1]))
                    if low >= high:
                        raise ValueError("Existing actuator limits conflict with torque clamp")
                    self.mj_model.actuator_forcelimited[aid] = True
                    self.mj_model.actuator_forcerange[aid] = (low, high)
            self.cpu_data = mujoco.MjData(self.mj_model)
            self.mjx_model = mjx.put_model(self.mj_model)
            self.base_data = mjx.put_data(self.mj_model, self.cpu_data)

            def object_id(obj_type, name):
                value = mujoco.mj_name2id(self.mj_model, obj_type, name)
                if value < 0:
                    raise ValueError(f"missing MuJoCo object: {name}")
                return int(value)

            self.torso_body_id = object_id(mujoco.mjtObj.mjOBJ_BODY, "torso")
            self.floor_geom_id = object_id(mujoco.mjtObj.mjOBJ_GEOM, "floor")
            self.floor_clearance = make_floor_clearance(self.mj_model, self.floor_geom_id, jp)
            qpos_indices = []
            dof_indices = []
            joint_ids = []
            for name in CONTROLLER_JOINT_NAMES_3D:
                joint_id = object_id(mujoco.mjtObj.mjOBJ_JOINT, name)
                joint_ids.append(joint_id)
                qpos_indices.append(int(self.mj_model.jnt_qposadr[joint_id]))
                dof_indices.append(int(self.mj_model.jnt_dofadr[joint_id]))
            self.controller_qpos_indices = jp.asarray(qpos_indices, dtype=jp.int32)
            self.controller_dof_indices = jp.asarray(dof_indices, dtype=jp.int32)
            joint_ids = np.asarray(joint_ids)
            self.joint_low = jp.asarray(self.mj_model.jnt_range[joint_ids, 0])
            self.joint_high = jp.asarray(self.mj_model.jnt_range[joint_ids, 1])
            center, scale = action_center_and_scale(config)
            self.action_center = jp.asarray(center)
            self.action_scale = jp.asarray(scale)
            self.controller_actuator_indices = jp.asarray([
                object_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_servo")
                for name in CONTROLLER_JOINT_NAMES_3D
            ])
            self.snapshot_history = None
            if config.snapshot_reset_probability > 0:
                histories, _ = build_cem_bc_dataset(
                    matcher_path, controller_qpos_indices=qpos_indices,
                    controller_actuator_indices=np.asarray(self.controller_actuator_indices),
                    action_center=center, action_scale=scale,
                )
                with np.load(matcher_path) as bank:
                    snapshot_qpos = np.array(bank["qpos"][19:-1], copy=True)
                    snapshot_qvel = np.array(bank["qvel"][19:-1], copy=True)
                if (snapshot_qpos.shape != (len(histories), self.mj_model.nq)
                        or snapshot_qvel.shape != (len(histories), self.mj_model.nv)
                        or not np.isfinite(snapshot_qpos).all()
                        or not np.isfinite(snapshot_qvel).all()):
                    raise ValueError("snapshot bank does not match model state dimensions")
                # Flat floor is translation invariant; keep recorded orientation
                # and velocities, but remove accumulated world displacement.
                snapshot_qpos[:, :2] = 0.0
                self.snapshot_qpos = jp.asarray(snapshot_qpos)
                self.snapshot_qvel = jp.asarray(snapshot_qvel)
                self.snapshot_history = jp.asarray(histories)

            compact_id = object_id(mujoco.mjtObj.mjOBJ_KEY, "compact")
            stand_id = object_id(mujoco.mjtObj.mjOBJ_KEY, "stand")
            compact_qpos = np.array(self.mj_model.key_qpos[compact_id], copy=True)
            stand_qpos = np.array(self.mj_model.key_qpos[stand_id], copy=True)
            stand_qpos[
                np.asarray(qpos_indices)[np.asarray(ABDUCTION_ACTION_INDICES)]
            ] = 0.0
            self.compact_qpos = jp.asarray(compact_qpos)
            self.stand_qpos = jp.asarray(stand_qpos)
            self.compact_joint_position = self.compact_qpos[
                self.controller_qpos_indices
            ]

            self.force_limits = jp.asarray(
                np.maximum(np.abs(self.mj_model.actuator_forcerange[:, 1]), 1e-6)
            )
            self.rolling_radius = self.geometry_parameters.shell_contact_radius
            self.physics_timestep = float(self.mj_model.opt.timestep)
            self.action_repeat = max(
                1, round(config.control_timestep / self.physics_timestep)
            )
            self.capture_sustain_steps = max(
                1, round(config.capture_sustain_s / config.control_timestep)
            )
            self.frame_sigma = jp.concatenate(
                (
                    jp.full((3,), config.observation_noise_angular_velocity_rad_s),
                    jp.full((3,), config.observation_noise_gravity),
                    jp.zeros((6,)),
                    jp.full((12,), config.observation_noise_joint_position_rad),
                    jp.zeros((12,)),
                )
            )

        @property
        def observation_size(self):
            return OBSERVATION_SIZE_STAND_TO_ROLL

        @property
        def action_size(self):
            return ACTION_SIZE_STAND_TO_ROLL

        @property
        def backend(self):
            return "mjx"

        @property
        def sys(self):
            return self.mjx_model

        @sys.setter
        def sys(self, value):
            self.mjx_model = value

        def _body_rotation(self, data):
            return jp.reshape(data.xmat[self.torso_body_id], (3, 3))

        def _frame(self, data, last_action, noise_key):
            rotation = self._body_rotation(data)
            angular_world = data.cvel[self.torso_body_id, :3]
            angular_body = rotation.T @ angular_world
            gravity = rotation.T @ jp.asarray((0.0, 0.0, -1.0))
            joint_offset = (
                data.qpos[self.controller_qpos_indices] - self.action_center
            )
            frame = rolling_deploy_frame_3d(
                jp,
                angular_velocity_body=angular_body,
                projected_gravity=gravity,
                joint_position_offset=joint_offset,
                last_action=last_action,
            )
            if config.observation_noise_enabled:
                frame = frame + self.frame_sigma * jax.random.normal(
                    noise_key, frame.shape
                )
            return jp.clip(
                jp.nan_to_num(frame),
                -config.observation_limit,
                config.observation_limit,
            )

        def _match(self, data):
            # Raw MuJoCo storage order matches the qpos/qvel arrays used to fit
            # cem_matcher.py.  Actor observations remain in controller order.
            return cem_match_xp(
                jp,
                reference,
                data.qpos[7:19],
                data.qvel[6:18],
                self._body_rotation(data),
                data.qvel[3:6],
            )

        def _contact_arrays(self, data):
            if hasattr(data.contact, "geom1"):
                return data.contact.geom1, data.contact.geom2, data.contact.dist
            return data.contact.geom[:, 0], data.contact.geom[:, 1], data.contact.dist

        def _forbidden_contact(self, data):
            geom1, geom2, dist = self._contact_arrays(data)
            valid = (geom1 >= 0) & (geom2 >= 0) & (dist <= 0.0)
            floor = (geom1 == self.floor_geom_id) | (geom2 == self.floor_geom_id)
            return jp.any(valid & (~floor))

        def _axis_tilt(self, data):
            body_y = self._body_rotation(data)[:, 1]
            return jp.arccos(jp.clip(jp.abs(body_y[1]), 0.0, 1.0))

        def _rolling_axis_heading(self, data):
            body_y = self._body_rotation(data)[:, 1]
            return jp.arctan2(-body_y[0], body_y[1])

        def _world_yaw_rate(self, data):
            return data.cvel[self.torso_body_id, 2]

        def _zero_metrics(self, distance, alpha, root_z):
            zero = jp.zeros((), dtype=jp.float32)
            return {
                "reward": zero,
                "load_duration_s": zero,
                "contact_peak_n": zero,
                "contact_total_peak_n": zero,
                "contact_normal_impulse_ns": zero,
                **{f"torque_{i}_{suffix}": zero for i in range(12)
                   for suffix in ("peak_nm", "square_integral", "over2_s", "at3_s")},
                "lateral_cost": zero,
                "sustain_seconds": zero,
                "reward_lateral": zero,
                "reward_sustain": zero,
                "reset_z_correction_m": zero,
                "reset_floor_gap_m": zero,
                "roll_progress": zero,
                "cem_progress": zero,
                "cem_orbit": jp.exp(-distance),
                "compact_progress": zero,
                "capture_bonus": zero,
                "captured": zero,
                "capture_time_s": zero,
                "capture_abs_y_m": zero,
                "capture_abs_vy_m_s": zero,
                "capture_axis_error_rad": zero,
                "capture_heading_error_rad": zero,
                "final_heading_error_rad": zero,
                "capture_forward_speed_m_s": zero,
                "reward_post_capture_overspeed": zero,
                "reward_torque_base": zero,
                "reward_torque_excess": zero,
                "reward_handoff_y": zero,
                "reward_handoff_vy": zero,
                "reward_handoff_axis": zero,
                "reward_handoff_bonus": zero,
                "reward_heading_drift": zero,
                "reward_yaw_rate": zero,
                "reward_action_symmetry": zero,
                "pre_capture_duration_s": zero,
                "action_asymmetry_square_integral": zero,
                "cem_distance": distance,
                "reset_alpha": alpha,
                "root_z_m": root_z,
                "axis_tilt_rad": zero,
                "forbidden_contact": zero,
                "failed": zero,
                "timeout": zero,
                "failure_nonfinite": zero,
                "failure_height": zero,
                "failure_lateral": zero,
                "failure_axis_tilt": zero,
                "snapshot_episode": zero,
                "sustained_success": zero,
                "insurance_success": zero,
                "post_capture_turns": zero,
                "action_saturation": zero,
            }

        def reset(self, rng):
            (
                alpha_key,
                joint_key,
                trot_key,
                velocity_key,
                vx_key,
                obs_key,
                next_rng,
                bank_key,
                mix_key,
            ) = jax.random.split(
                jax.random.fold_in(rng, self.seed), 9
            )
            alpha = jax.random.uniform(
                alpha_key,
                (),
                minval=config.reset_alpha_min,
                maxval=config.reset_alpha_max,
            )
            qpos = (1.0 - alpha) * self.compact_qpos + alpha * self.stand_qpos
            quat = qpos[3:7] / jp.maximum(jp.linalg.norm(qpos[3:7]), 1e-6)
            qpos = qpos.at[3:7].set(quat)
            joint_noise = jax.random.uniform(
                joint_key,
                (12,),
                minval=-config.reset_joint_noise_rad,
                maxval=config.reset_joint_noise_rad,
            )
            if config.reset_trot_split_rad > 0.0:
                trot_split = alpha * jax.random.uniform(
                    trot_key,
                    (),
                    minval=-config.reset_trot_split_rad,
                    maxval=config.reset_trot_split_rad,
                )
                trot_pattern = jp.asarray(
                    (
                        0.0, 0.65, 1.0,
                        0.0, -0.65, -1.0,
                        0.0, -0.65, -1.0,
                        0.0, 0.65, 1.0,
                    ),
                    dtype=jp.float32,
                )
                joint_noise = joint_noise + trot_split * trot_pattern
            joints = jp.clip(
                qpos[self.controller_qpos_indices] + joint_noise,
                self.joint_low,
                self.joint_high,
            )
            qpos = qpos.at[self.controller_qpos_indices].set(joints)
            qvel = jax.random.uniform(
                velocity_key,
                (self.mj_model.nv,),
                minval=-config.reset_velocity_noise_rad_s,
                maxval=config.reset_velocity_noise_rad_s,
            )
            if (
                config.reset_forward_velocity_min_m_s != 0.0
                or config.reset_forward_velocity_max_m_s != 0.0
            ):
                vx_extra = alpha * jax.random.uniform(
                    vx_key,
                    (),
                    minval=config.reset_forward_velocity_min_m_s,
                    maxval=config.reset_forward_velocity_max_m_s,
                )
                qvel = qvel.at[0].add(vx_extra)
            snapshot = jp.asarray(False)
            zero_action = jp.zeros((12,), dtype=jp.float32)
            saved_history = initial_rolling_deploy_history_3d(jp)
            if self.snapshot_history is not None:
                index = jax.random.randint(bank_key, (), 0, self.snapshot_history.shape[0])
                snapshot = jax.random.uniform(mix_key) < config.snapshot_reset_probability
                qpos = jp.where(snapshot, self.snapshot_qpos[index], qpos)
                qvel = jp.where(snapshot, self.snapshot_qvel[index], qvel)
                saved_history = self.snapshot_history[index]
                zero_action = jp.where(snapshot, saved_history[24:36], zero_action)
            joints = qpos[self.controller_qpos_indices]
            ctrl = self.base_data.ctrl.at[self.controller_actuator_indices].set(joints)
            ctrl = jp.where(snapshot, self.base_data.ctrl.at[self.controller_actuator_indices].set(
                self.action_center + self.action_scale * zero_action), ctrl)
            data = self.base_data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
            data = mjx.forward(self.mjx_model, data)
            z_correction = jp.where(snapshot, 0.0,
                config.reset_ground_clearance_m - self.floor_clearance(data))
            data = data.replace(qpos=data.qpos.at[2].add(z_correction))
            data = mjx.forward(self.mjx_model, data)
            history = initial_rolling_deploy_history_3d(jp)
            history = push_rolling_deploy_frame_3d(
                jp, history, self._frame(data, zero_action, obs_key)
            )
            if self.snapshot_history is not None:
                if config.observation_noise_enabled:
                    saved_history = saved_history + jp.tile(self.frame_sigma, 20) * jax.random.normal(
                        bank_key, saved_history.shape)
                history = jp.where(snapshot, saved_history, history)
            _, distance = self._match(data)
            compact_distance = jp.sqrt(
                jp.mean(jp.square(joints - self.compact_joint_position))
            )
            info = {
                "rng": next_rng,
                "snapshot": snapshot,
                "reset_z_correction": z_correction,
                "reset_floor_gap": self.floor_clearance(data),
                "rolling_sustain_count": jp.zeros((), dtype=jp.int32),
                "alpha": alpha,
                "history": history,
                "last_action": zero_action,
                "initial_root_x": data.qpos[0],
                "initial_heading": self._rolling_axis_heading(data),
                "previous_roll_potential": jp.zeros(()),
                "cumulative_rotation": jp.zeros(()),
                "previous_cem_distance": distance,
                "previous_compact_distance": compact_distance,
                "capture_sustain_count": jp.zeros((), dtype=jp.int32),
                "captured": jp.asarray(False),
                "capture_rotation": jp.zeros(()),
                "torque_peak": jp.zeros((12,)),
                "contact_peak": jp.zeros(()),
                "contact_total_peak": jp.zeros(()),
                "capture_root_x": data.qpos[0],
                "capture_bonus_given": jp.asarray(False),
                "step_count": jp.zeros((), dtype=jp.int32),
                "time_out": jp.zeros((), dtype=jp.float32),
            }
            zero = jp.zeros((), dtype=jp.float32)
            return State(
                data,
                history,
                zero,
                zero,
                metrics=self._zero_metrics(distance, alpha, data.qpos[2]),
                info=info,
            )

        def step(self, state, action):
            obs_key, next_rng = jax.random.split(state.info["rng"])
            action = jp.nan_to_num(
                jp.clip(action, -1.0, 1.0), nan=0.0, posinf=1.0, neginf=-1.0
            )
            target = jp.clip(
                self.action_center + self.action_scale * action,
                self.joint_low,
                self.joint_high,
            )

            def physics_step(data, _):
                ctrl = data.ctrl.at[self.controller_actuator_indices].set(target)
                result = mjx.step(self.mjx_model, data.replace(ctrl=ctrl))
                torque = result.qfrc_actuator[self.controller_dof_indices]
                loads = {"torque": torque}
                if config.load_diagnostics:
                    impl = getattr(result, "_impl", result)
                    contact = impl.contact
                    address = jp.asarray(contact.efc_address)
                    dim = jp.asarray(contact.dim)
                    pyramidal = self.mj_model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
                    width = jp.where(dim == 1, 1, 2 * (dim - 1)) if pyramidal else jp.ones_like(dim)
                    offsets = jp.arange(10)
                    indices = address[:, None] + offsets[None, :]
                    if impl.efc_force.shape[0]:
                        force = impl.efc_force[jp.clip(indices, 0, impl.efc_force.shape[0] - 1)]
                        normal = jp.sum(jp.where((offsets[None, :] < width[:, None])
                            & (indices >= 0) & (indices < impl.efc_force.shape[0]), force, 0.0), axis=1)
                        ground = jp.any(contact.geom == self.floor_geom_id, axis=1) & (address >= 0)
                        normal = jp.where(ground, jp.maximum(normal, 0.0), 0.0)
                        loads["contact_peak"] = jp.max(normal, initial=0.0)
                        loads["contact_total"] = jp.sum(normal)
                    else:
                        loads["contact_peak"] = jp.zeros(())
                        loads["contact_total"] = jp.zeros(())
                return result, loads

            candidate, loads = jax.lax.scan(
                physics_step, state.pipeline_state, (), length=self.action_repeat
            )
            finite = (
                jp.all(jp.isfinite(candidate.qpos))
                & jp.all(jp.isfinite(candidate.qvel))
            )
            data = jax.lax.cond(
                finite, lambda _: candidate, lambda _: state.pipeline_state, None
            )
            loads = jax.tree_util.tree_map(
                lambda value: jp.where(
                    finite,
                    jp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0),
                    0.0,
                ),
                loads,
            )

            _, distance = self._match(data)
            joints = data.qpos[self.controller_qpos_indices]
            compact_distance = jp.sqrt(
                jp.mean(jp.square(joints - self.compact_joint_position))
            )
            cumulative_rotation = (
                state.info["cumulative_rotation"]
                + data.qvel[4] * config.control_timestep
            )
            translation = (
                data.qpos[0] - state.info["initial_root_x"]
            ) / self.rolling_radius
            roll_potential = jp.minimum(cumulative_rotation, translation)
            roll_progress = roll_potential - state.info["previous_roll_potential"]
            cem_progress = state.info["previous_cem_distance"] - distance
            if config.post_capture_turns > 0:
                # Bounded approach shaping cannot dwarf the capture milestone
                # when an initial standing state is far from the CEM orbit.
                cem_progress = (jp.exp(-distance)
                                - jp.exp(-state.info["previous_cem_distance"]))
            compact_progress = (
                state.info["previous_compact_distance"] - compact_distance
            )
            if config.physical_roll_capture_enabled:
                compact_progress = jp.where(
                    state.info["captured"], 0.0, compact_progress
                )

            body_rot = self._body_rotation(data)
            axle_elev = jp.arcsin(jp.clip(jp.abs(body_rot[2, 1]), 0.0, 1.0))
            body_wy = (body_rot.T @ data.cvel[self.torso_body_id, :3])[1]
            axis_tilt = axle_elev if config.bounded_v6_penalties else self._axis_tilt(data)
            failed = ((~finite) | self._forbidden_contact(data)
                      | (data.qpos[2] > config.terminate_root_z_max_m)
                      | (jp.abs(data.qpos[1]) > config.terminate_lateral_m)
                      | (axis_tilt > config.terminate_axis_tilt_rad))

            near = distance < config.capture_d_threshold
            if config.physical_roll_capture_enabled:
                phys_near = (
                    (roll_potential >= 0.85 * jp.pi)
                    & (body_wy >= 3.5)
                    & (axle_elev <= 0.28)
                    & (compact_distance <= 0.55)
                )
                near = near | phys_near
                forward = body_wy > config.capture_omega_min_rad_s
            else:
                forward = data.qvel[4] > config.capture_omega_min_rad_s
            sustain_count = jp.where(
                near & forward & (~failed),
                state.info["capture_sustain_count"] + 1,
                jp.zeros((), dtype=jp.int32),
            )
            newly_captured = (
                (~state.info["captured"])
                & (sustain_count >= self.capture_sustain_steps)
            )
            captured = state.info["captured"] | newly_captured
            capture_rotation = jp.where(newly_captured, cumulative_rotation,
                                        state.info["capture_rotation"])
            capture_root_x = jp.where(newly_captured, data.qpos[0],
                                      state.info["capture_root_x"])
            post_capture_turns = jp.where(captured, jp.maximum(0.0, jp.minimum(
                cumulative_rotation - capture_rotation,
                (data.qpos[0] - capture_root_x) / self.rolling_radius)) / (2.0 * jp.pi), 0.0)
            insurance_success = ((config.post_capture_turns > 0) & captured & (~failed)
                                 & forward & (post_capture_turns >= config.post_capture_turns))
            capture_bonus = jp.where(
                newly_captured & (~state.info["capture_bonus_given"]),
                config.reward_capture_bonus,
                0.0,
            )

            forbidden = self._forbidden_contact(data)
            action_rate = jp.mean(jp.square(action - state.info["last_action"]))
            torque_cost = jp.mean(
                jp.square(data.actuator_force / self.force_limits)
            )
            span = jp.maximum(self.joint_high - self.joint_low, 1e-6)
            joint_center = 0.5 * (self.joint_high + self.joint_low)
            normalized_joint = 2.0e0 * (joints - joint_center) / span
            joint_limit_cost = jp.mean(
                jp.square(jp.maximum(jp.abs(normalized_joint) - 0.95, 0.0))
            )
            cem_orbit = jp.exp(-distance)
            reward = (
                config.reward_roll_progress * roll_progress
                + config.reward_cem_progress * cem_progress
                + config.reward_cem_orbit * cem_orbit
                + config.reward_compact_progress * compact_progress
                + capture_bonus
                - config.reward_action_rate * action_rate
                - config.reward_torque * torque_cost
                - config.reward_joint_limit * joint_limit_cost
                - config.reward_forbidden_collision * forbidden.astype(jp.float32)
            )

            step_count = state.info["step_count"] + 1
            timeout = (
                (step_count >= config.episode_length)
                & (~insurance_success)
                & (~failed)
            )
            done = (failed | timeout | insurance_success).astype(jp.float32)
            lateral_cost = jp.square(data.qpos[1] / config.terminate_lateral_m)
            forward_speed = (data.qpos[0] - state.pipeline_state.qpos[0]) / config.control_timestep
            rolling_now = (captured & forward & (forward_speed > config.sustain_forward_speed_min_m_s)
                           & (~failed))
            rolling_sustain_count = jp.where(rolling_now,
                state.info["rolling_sustain_count"] + 1, 0)
            sustain_seconds = jp.where(rolling_sustain_count >= self.capture_sustain_steps,
                                       config.control_timestep, 0.0)
            lateral_penalty = config.reward_lateral * lateral_cost * config.control_timestep
            lateral_penalty = lateral_penalty + (config.reward_lateral_before_capture
                * (~state.info["captured"]).astype(jp.float32)
                * lateral_cost * config.control_timestep)
            sustain_reward = config.reward_sustain * sustain_seconds
            current_heading = self._rolling_axis_heading(data)
            heading_delta = current_heading - state.info["initial_heading"]
            heading_error = jp.arctan2(
                jp.sin(heading_delta), jp.cos(heading_delta)
            )
            world_yaw_rate = self._world_yaw_rate(data)
            handoff_dt = (~state.info["captured"]).astype(jp.float32) * config.control_timestep
            if config.bounded_v6_penalties:
                heading_cost = 1.0 - jp.exp(
                    -jp.square(heading_error / config.heading_drift_scale_rad)
                )
                yaw_rate_cost = 1.0 - jp.exp(
                    -jp.square(world_yaw_rate / config.yaw_rate_scale_rad_s)
                )
                handoff_y_penalty = (
                    handoff_dt
                    * config.reward_handoff_y
                    * (1.0 - jp.exp(-jp.square(data.qpos[1] / config.handoff_y_scale_m)))
                )
                handoff_vy_penalty = (
                    handoff_dt
                    * config.reward_handoff_vy
                    * (1.0 - jp.exp(-jp.square(data.qvel[1] / config.handoff_vy_scale_m_s)))
                )
                handoff_axis_penalty = (
                    handoff_dt
                    * config.reward_handoff_axis
                    * (1.0 - jp.exp(-jp.square(axle_elev / config.handoff_axis_scale_rad)))
                )
                handoff_error = (
                    jp.square(heading_error / config.heading_drift_scale_rad)
                    + jp.square(data.qpos[1] / config.handoff_y_scale_m)
                    + jp.square(axle_elev / config.handoff_axis_scale_rad)
                ) / 3.0
            else:
                heading_cost = 2.0 * (
                    jp.sqrt(
                        1.0
                        + jp.square(
                            heading_error / config.heading_drift_scale_rad
                        )
                    )
                    - 1.0
                )
                yaw_rate_cost = 2.0 * (
                    jp.sqrt(
                        1.0
                        + jp.square(
                            world_yaw_rate / config.yaw_rate_scale_rad_s
                        )
                    )
                    - 1.0
                )
                handoff_y_penalty = handoff_dt * config.reward_handoff_y * jp.square(
                    data.qpos[1] / config.handoff_y_scale_m)
                handoff_vy_penalty = handoff_dt * config.reward_handoff_vy * jp.square(
                    data.qvel[1] / config.handoff_vy_scale_m_s)
                handoff_axis_penalty = handoff_dt * config.reward_handoff_axis * jp.square(
                    axis_tilt / config.handoff_axis_scale_rad)
                handoff_error = (jp.square(data.qpos[1] / config.handoff_y_scale_m)
                                 + jp.square(data.qvel[1] / config.handoff_vy_scale_m_s)
                                 + jp.square(axis_tilt / config.handoff_axis_scale_rad)) / 3.0
            heading_drift_penalty = (
                config.reward_heading_drift
                * (~failed).astype(jp.float32)
                * heading_cost
                * config.control_timestep
            )
            yaw_rate_penalty = (
                config.reward_yaw_rate
                * (~failed).astype(jp.float32)
                * yaw_rate_cost
                * config.control_timestep
            )
            reward = reward - heading_drift_penalty - yaw_rate_penalty
            reward = reward - handoff_y_penalty - handoff_vy_penalty - handoff_axis_penalty
            handoff_bonus = jp.where(newly_captured,
                config.reward_handoff_bonus * jp.exp(-handoff_error), 0.0)
            reward = reward + handoff_bonus
            # Reward actual target-angle agreement; do not project or tie actions.
            # The model's corresponding left/right joint coordinates have equal signs.
            left = jp.asarray([0, 1, 2, 6, 7, 8])
            right = jp.asarray([3, 4, 5, 9, 10, 11])
            asymmetry_squared = jp.mean(jp.square(target[left] - target[right]))
            # Every pair must align for a near-full reward; keep the mean
            # squared difference separately for the existing RMS diagnostic.
            worst_asymmetry_squared = jp.max(jp.square(target[left] - target[right]))
            symmetry_dt = jp.where((~state.info["captured"]) & (~failed), config.control_timestep, 0.0)
            symmetry_reward = (config.reward_action_symmetry * symmetry_dt
                * jp.exp(-worst_asymmetry_squared / config.action_symmetry_scale_rad**2))
            reward = reward + symmetry_reward
            reward = reward - lateral_penalty + sustain_reward
            reward = (reward + config.reward_insurance_bonus * insurance_success.astype(jp.float32)
                      - config.reward_wait_capture * (~state.info["captured"]).astype(jp.float32)
                      * config.control_timestep)
            torque_abs = jp.abs(loads["torque"])
            torque_peak = jp.maximum(state.info["torque_peak"], jp.max(torque_abs, axis=0))
            contact_peak = state.info["contact_peak"]
            contact_total_peak = state.info["contact_total_peak"]
            if config.load_diagnostics:
                contact_peak = jp.maximum(contact_peak, jp.max(loads["contact_peak"]))
                contact_total_peak = jp.maximum(contact_total_peak, jp.max(loads["contact_total"]))
            excess_cost = jp.mean(jp.sum(jp.square(jp.maximum(
                torque_abs / config.torque_soft_limit_nm - 1.0, 0.0)), axis=1))
            reward = reward - config.reward_torque_excess * excess_cost * config.control_timestep
            overspeed = jp.maximum(forward_speed - config.post_capture_speed_limit_m_s, 0.0)
            overspeed_penalty = (
                config.reward_post_capture_overspeed
                * captured.astype(jp.float32)
                * (~failed).astype(jp.float32)
                * jp.square(overspeed)
                * config.control_timestep
            )
            reward = reward - overspeed_penalty
            history = push_rolling_deploy_frame_3d(
                jp, state.info["history"], self._frame(data, action, obs_key)
            )
            info = {
                **state.info,
                "rng": next_rng,
                "history": history,
                "last_action": action,
                "previous_roll_potential": roll_potential,
                "cumulative_rotation": cumulative_rotation,
                "previous_cem_distance": distance,
                "previous_compact_distance": compact_distance,
                "capture_sustain_count": sustain_count,
                "captured": captured,
                "capture_rotation": capture_rotation,
                "torque_peak": torque_peak,
                "contact_peak": contact_peak,
                "contact_total_peak": contact_total_peak,
                "capture_root_x": capture_root_x,
                "capture_bonus_given": state.info["capture_bonus_given"]
                | newly_captured,
                "step_count": step_count,
                "rolling_sustain_count": rolling_sustain_count,
                "time_out": timeout.astype(jp.float32),
            }
            metrics = {
                "reward": reward,
                "load_duration_s": jp.asarray(config.control_timestep),
                # Peak increments sum to the episode maximum in Brax evaluation.
                "contact_peak_n": contact_peak - state.info["contact_peak"],
                "contact_total_peak_n": contact_total_peak - state.info["contact_total_peak"],
                "contact_normal_impulse_ns": (jp.sum(loads["contact_total"]) * self.physics_timestep
                                              if config.load_diagnostics else jp.zeros(())),
                **{f"torque_{i}_peak_nm": torque_peak[i] - state.info["torque_peak"][i] for i in range(12)},
                **{f"torque_{i}_square_integral": jp.sum(jp.square(loads["torque"][:, i])) * self.physics_timestep for i in range(12)},
                **{f"torque_{i}_over2_s": jp.sum(torque_abs[:, i] > 2.0) * self.physics_timestep for i in range(12)},
                **{f"torque_{i}_at3_s": jp.sum(torque_abs[:, i] >= 2.99) * self.physics_timestep for i in range(12)},
                "lateral_cost": lateral_cost,
                "sustain_seconds": sustain_seconds,
                "reward_lateral": -lateral_penalty,
                "reward_handoff_y": -handoff_y_penalty,
                "reward_handoff_vy": -handoff_vy_penalty,
                "reward_handoff_axis": -handoff_axis_penalty,
                "reward_handoff_bonus": handoff_bonus,
                "reward_heading_drift": -heading_drift_penalty,
                "reward_yaw_rate": -yaw_rate_penalty,
                "reward_action_symmetry": symmetry_reward,
                "pre_capture_duration_s": symmetry_dt,
                "action_asymmetry_square_integral": asymmetry_squared * symmetry_dt,
                "reward_sustain": sustain_reward,
                "reset_z_correction_m": jp.where(step_count == 1, state.info["reset_z_correction"], 0.0),
                "reset_floor_gap_m": jp.where(step_count == 1, state.info["reset_floor_gap"], 0.0),
                "roll_progress": roll_progress,
                "cem_progress": cem_progress,
                "cem_orbit": cem_orbit,
                "compact_progress": compact_progress,
                "capture_bonus": capture_bonus,
                "capture_abs_y_m": jp.where(newly_captured, jp.abs(data.qpos[1]), 0.0),
                "capture_abs_vy_m_s": jp.where(newly_captured, jp.abs(data.qvel[1]), 0.0),
                "capture_axis_error_rad": jp.where(newly_captured, axis_tilt, 0.0),
                "capture_heading_error_rad": jp.where(newly_captured, jp.abs(heading_error), 0.0),
                "final_heading_error_rad": jp.where(done > 0, jp.abs(heading_error), 0.0),
                "capture_forward_speed_m_s": jp.where(newly_captured, forward_speed, 0.0),
                "reward_post_capture_overspeed": -overspeed_penalty,
                "reward_torque_base": -config.reward_torque * torque_cost,
                "reward_torque_excess": -config.reward_torque_excess * excess_cost * config.control_timestep,
                "captured": newly_captured.astype(jp.float32),
                "capture_time_s": newly_captured.astype(jp.float32)
                * step_count.astype(jp.float32)
                * config.control_timestep,
                "cem_distance": distance,
                "reset_alpha": state.info["alpha"],
                "root_z_m": data.qpos[2],
                "axis_tilt_rad": axis_tilt,
                "forbidden_contact": forbidden.astype(jp.float32),
                "failed": failed.astype(jp.float32),
                "timeout": timeout.astype(jp.float32),
                "failure_nonfinite": (~finite).astype(jp.float32),
                "failure_height": (data.qpos[2] > config.terminate_root_z_max_m).astype(jp.float32),
                "failure_lateral": (jp.abs(data.qpos[1]) > config.terminate_lateral_m).astype(jp.float32),
                "failure_axis_tilt": (axis_tilt > config.terminate_axis_tilt_rad).astype(jp.float32),
                "snapshot_episode": (state.info["snapshot"] & (step_count == 1)).astype(jp.float32),
                "sustained_success": jp.where(config.post_capture_turns > 0, insurance_success,
                    timeout & (~failed) & captured & (roll_potential >= 2.0 * jp.pi)).astype(jp.float32),
                "insurance_success": insurance_success.astype(jp.float32),
                "post_capture_turns": jp.where(done > 0, post_capture_turns, 0.0),
                "action_saturation": jp.mean((jp.abs(action) > 0.98).astype(jp.float32)),
            }
            return State(data, history, reward, done, metrics=metrics, info=info)

    return StandToRollEnv()
