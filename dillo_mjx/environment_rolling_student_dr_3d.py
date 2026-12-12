"""Asymmetric rolling environment for reward-driven Student DR PPO."""

from __future__ import annotations

from dillo_mjx.deployment_rolling_3d import (
    CONTROLLER_JOINT_NAMES_3D,
    ROLLING_CONTROLLER_ACTION_SIZE_3D,
    ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
    controller_action_to_effective_action_3d,
    effective_action_to_controller_action_3d,
    initial_rolling_deploy_history_3d,
    push_rolling_deploy_frame_3d,
    rolling_deploy_frame_3d,
)
from dillo_mjx.rolling_student_dr_ppo_3d import (
    ROLLING_STUDENT_PPO_ACTION_SIZE_3D,
    ROLLING_STUDENT_PPO_CRITIC_OBSERVATION_SIZE_3D,
)


def make_rolling_student_dr_env_3d(
    base_env,
    deploy_settings,
    *,
    student_anchor_policy,
    student_anchor_weight: float,
    observation_noise_scale: float,
    minimum_success_turns: float = 5.0,
    command_conditioned: bool = False,
    snapshot_pool=None,
    snapshot_sampling_cdf=None,
    resample_commands_on_reset: bool = False,
    deceleration_command_probability: float = 0.0,
    abduction_action_scale: float = 0.0,
):
    """Wrap the direct rolling task with real observations and deploy effects."""

    import jax
    import jax.numpy as jp
    import mujoco
    from brax.envs.base import Env
    from mujoco import mjx

    if student_anchor_weight < 0.0:
        raise ValueError("student_anchor_weight must be nonnegative")
    if observation_noise_scale < 0.0:
        raise ValueError("observation_noise_scale must be nonnegative")
    if minimum_success_turns < 0.0:
        raise ValueError("minimum_success_turns must be nonnegative")
    if not 0.0 <= deceleration_command_probability <= 1.0:
        raise ValueError("deceleration_command_probability must be in [0, 1]")
    if not 0.0 <= abduction_action_scale <= 0.15:
        raise ValueError("abduction_action_scale must be in [0.0, 0.15] rad")
    use_abduction = abduction_action_scale > 0.0
    ppo_action_size = (
        ROLLING_CONTROLLER_ACTION_SIZE_3D
        if use_abduction
        else ROLLING_STUDENT_PPO_ACTION_SIZE_3D
    )
    abduction_indices = jp.asarray((0, 3, 6, 9))
    if snapshot_sampling_cdf is not None:
        if snapshot_pool is None or snapshot_sampling_cdf.shape != (snapshot_pool[1].shape[0],):
            raise ValueError("snapshot sampling CDF must match the reset pool")
        snapshot_sampling_cdf = jp.asarray(snapshot_sampling_cdf)

    controller_qpos_indices = []
    for name in CONTROLLER_JOINT_NAMES_3D:
        joint_id = mujoco.mj_name2id(
            base_env.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        if joint_id < 0:
            raise ValueError(f"missing deployment joint: {name}")
        controller_qpos_indices.append(
            int(base_env.mj_model.jnt_qposadr[joint_id])
        )
    compact_key_id = mujoco.mj_name2id(
        base_env.mj_model, mujoco.mjtObj.mjOBJ_KEY, "compact"
    )
    if compact_key_id < 0:
        raise ValueError("missing required compact keyframe")
    compact_position = jp.asarray(
        base_env.mj_model.key_qpos[compact_key_id][controller_qpos_indices]
    )
    controller_qpos_indices = jp.asarray(controller_qpos_indices)
    frame_sigma = jp.concatenate(
        (
            jp.full((3,), 0.20),
            jp.full((3,), 0.05),
            jp.zeros((6,)),
            jp.full((12,), 0.01),
            jp.zeros((12,)),
        )
    )
    latency_probabilities = jp.asarray(
        deploy_settings.action_latency_probabilities
    )

    class RollingStudentDREnv(Env):
        def __init__(self):
            self.base_env = base_env
            self.config = base_env.config
            self.mj_model = base_env.mj_model
            self.torso_body_id = base_env.torso_body_id
            self.floor_geom_id = base_env.floor_geom_id

        @property
        def sys(self):
            return self.base_env.sys

        @sys.setter
        def sys(self, value):
            self.base_env.sys = value

        @property
        def observation_size(self):
            return {
                "state": ROLLING_DEPLOY_OBSERVATION_SIZE_3D,
                "privileged_state": (
                    ROLLING_STUDENT_PPO_CRITIC_OBSERVATION_SIZE_3D + (3 if command_conditioned else 0)
                ),
            }

        @property
        def action_size(self):
            return ppo_action_size

        @property
        def backend(self):
            return "mjx"

        def _command(self, state):
            return jp.stack((state.info["forward_velocity_command"],
                             state.info["lateral_velocity_command"],
                             state.info["yaw_rate_command"]))

        def _critic_observation(self, state):
            return (jp.concatenate((state.obs, self._command(state)))
                    if command_conditioned else state.obs)

        def _actor_observation(
            self,
            state,
            history,
            previous_controller_action,
            encoder_bias,
            noise_key,
        ):
            data = state.pipeline_state
            rotation = jp.reshape(
                data.xmat[self.torso_body_id], (3, 3)
            )
            angular_world = data.cvel[self.torso_body_id, :3]
            angular_body = rotation.T @ angular_world
            g_vec = self.sys.opt.gravity
            g_unit = g_vec / jp.maximum(jp.linalg.norm(g_vec), 1.0e-6)
            projected_gravity = rotation.T @ g_unit
            joint_offset = (
                data.qpos[controller_qpos_indices]
                - compact_position
                + encoder_bias
            )
            frame = rolling_deploy_frame_3d(
                jp,
                angular_velocity_body=angular_body,
                projected_gravity=projected_gravity,
                joint_position_offset=joint_offset,
                last_action=previous_controller_action,
                command=self._command(state) if command_conditioned else None,
            )
            if observation_noise_scale > 0.0:
                frame = frame + (
                    observation_noise_scale
                    * frame_sigma
                    * jax.random.normal(noise_key, frame.shape)
                )
            return push_rolling_deploy_frame_3d(
                jp, history, jp.nan_to_num(frame)
            )

        def reset(self, rng):
            (
                base_key,
                latency_key,
                motor_key,
                encoder_key,
                observation_key,
                next_rng,
            ) = jax.random.split(rng, 6)
            if snapshot_pool is None:
                base_state = self.base_env.reset(base_key)
                reset_history = initial_rolling_deploy_history_3d(jp)
                previous_controller_action = jp.zeros((ROLLING_CONTROLLER_ACTION_SIZE_3D,))
                reset_applied_action = jp.zeros((ppo_action_size,))
            else:
                if snapshot_sampling_cdf is None:
                    index = jax.random.randint(base_key, (), 0, snapshot_pool[1].shape[0])
                else:
                    # Binary search avoids materializing pool-size categorical
                    # logits for every lane at every automatic reset.
                    index = jp.searchsorted(snapshot_sampling_cdf, jax.random.uniform(base_key), side="right")
                    index = jp.minimum(index, snapshot_pool[1].shape[0] - 1)
                base_state, reset_history, previous_controller_action = jax.tree_util.tree_map(
                    lambda value: jp.take(value, index, axis=0), snapshot_pool
                )
                reset_applied_action = (
                    previous_controller_action
                    if use_abduction
                    else base_state.info["last_action"]
                )
                reset_action_ramp = jp.where(base_state.info["handoff_snapshot"] > .5,
                                            1., base_state.metrics["startup_action_ramp"])
                # Preserve physical time, phases, contacts and progress
                # potentials. Only the student's episode timer starts anew.
                base_state = base_state.replace(
                    info={**base_state.info, "step_count": jp.zeros_like(base_state.info["step_count"])},
                    reward=jp.zeros_like(base_state.reward),
                    done=jp.zeros_like(base_state.done),
                    metrics=jax.tree_util.tree_map(jp.zeros_like, base_state.metrics),
                )
                # Snapshot pipeline states were generated once with the
                # nominal CEM model.  DomainRandomizationVmapWrapper installs
                # a lane-specific randomized ``sys`` before calling reset;
                # refresh contacts, kinematics and accelerations against that
                # model while preserving qpos/qvel/ctrl/time from the rolling
                # snapshot.  Reusing nominal derived state here would make a
                # clean nominal reset inconsistent under deploy DR.
                base_state = base_state.replace(
                    pipeline_state=mjx.forward(
                        self.sys, base_state.pipeline_state.replace(
                            qacc_warmstart=jp.zeros_like(base_state.pipeline_state.qacc_warmstart)
                        )
                    )
                )
                n_seg = self.base_env.num_command_segments
                if resample_commands_on_reset:
                    from dillo_mjx.environment_3d import (
                        forward_command_to_target_scale_3d,
                        steering_prior_3d,
                    )

                    (
                        cmd_fwd_key,
                        decel_flag_key,
                        decel_val_key,
                        turn_uni_key,
                        turn_mag_key,
                        base_key,
                    ) = jax.random.split(base_key, 6)
                    v_min = float(self.config.forward_command_min_m_s)
                    v_max = float(self.config.forward_command_max_m_s)
                    if self.config.forward_command_fixed_m_s is not None:
                        v_cmd_sequence = jp.full(
                            (n_seg,),
                            self.config.forward_command_fixed_m_s,
                            dtype=jp.float32,
                        )
                    elif self.config.forward_command_enabled:
                        v_cmd_sequence = jax.random.uniform(
                            cmd_fwd_key,
                            shape=(n_seg,),
                            minval=v_min,
                            maxval=v_max,
                        )
                        if deceleration_command_probability > 0.0:
                            data_snap = base_state.pipeline_state
                            if self.config.forward_velocity_frame == "heading":
                                psi0 = base_state.info[
                                    "initial_rolling_axis_heading"
                                ]
                                v0 = data_snap.qvel[0] * jp.cos(
                                    psi0
                                ) + data_snap.qvel[1] * jp.sin(psi0)
                            else:
                                v0 = data_snap.qvel[0]
                            decel_active = (
                                jax.random.uniform(decel_flag_key)
                                < deceleration_command_probability
                            )
                            decel_hi = jp.maximum(
                                v_min, jp.minimum(v0 - 0.15, v_max)
                            )
                            v_decel = jax.random.uniform(
                                decel_val_key,
                                shape=(),
                                minval=v_min,
                                maxval=decel_hi,
                            )
                            v_cmd_sequence = v_cmd_sequence.at[0].set(
                                jp.where(
                                    decel_active,
                                    v_decel,
                                    v_cmd_sequence[0],
                                )
                            )
                    else:
                        v_cmd_sequence = jp.zeros((n_seg,), dtype=jp.float32)

                    if self.config.turn_command_fixed_rad_s is not None:
                        yaw_cmd_sequence = jp.full(
                            (n_seg,),
                            self.config.turn_command_fixed_rad_s,
                            dtype=jp.float32,
                        )
                    elif self.config.turn_command_enabled:
                        turn_uniform = jax.random.uniform(
                            turn_uni_key, shape=(n_seg,)
                        )
                        turn_magnitude = jax.random.uniform(
                            turn_mag_key,
                            shape=(n_seg,),
                            minval=self.config.turn_command_min_rad_s,
                            maxval=self.config.turn_command_max_rad_s,
                        )
                        straight_limit = self.config.turn_command_straight_fraction
                        left_limit = (
                            self.config.turn_command_straight_fraction
                            + self.config.turn_command_left_fraction
                        )
                        yaw_cmd_sequence = jp.where(
                            turn_uniform < straight_limit,
                            0.0,
                            jp.where(
                                turn_uniform < left_limit,
                                turn_magnitude,
                                -turn_magnitude,
                            ),
                        )
                    else:
                        yaw_cmd_sequence = jp.zeros((n_seg,), dtype=jp.float32)

                    scale_sequence = (
                        forward_command_to_target_scale_3d(jp, v_cmd_sequence)
                        if (
                            self.config.forward_command_enabled
                            or self.config.forward_command_fixed_m_s is not None
                        )
                        else jp.full(
                            (n_seg,),
                            self.config.reference_action_scale,
                            dtype=jp.float32,
                        )
                    )
                    steering_table = getattr(self.base_env, "steering_table", None)
                    if steering_table is not None:
                        from dillo_mjx.steering_calibration import calibrated_steering_prior

                        prior_sequence = calibrated_steering_prior(
                            jp, steering_table, v_cmd_sequence, yaw_cmd_sequence
                        )
                    else:
                        prior_sequence = steering_prior_3d(
                            jp,
                            yaw_cmd_sequence,
                            self.config.turn_command_k_turn,
                            self.config.turn_command_prior_clip,
                        )
                    base_state = base_state.replace(
                        info={
                            **base_state.info,
                            "v_cmd_sequence": v_cmd_sequence,
                            "scale_sequence": scale_sequence,
                            "yaw_cmd_sequence": yaw_cmd_sequence,
                            "prior_sequence": prior_sequence,
                            "forward_velocity_command": v_cmd_sequence[0],
                            "yaw_rate_command": yaw_cmd_sequence[0],
                        }
                    )
                elif base_state.info["v_cmd_sequence"].shape[0] != n_seg:
                    seq_info = dict(base_state.info)
                    for key in (
                        "v_cmd_sequence",
                        "scale_sequence",
                        "yaw_cmd_sequence",
                        "prior_sequence",
                    ):
                        arr = seq_info[key]
                        seq_info[key] = jp.repeat(arr[:1], n_seg, axis=0)
                    base_state = base_state.replace(info=seq_info)
            if self.config.handoff_speed_slew_m_s2 > 0:
                handoff = base_state.info["handoff_snapshot"] > 0.5
                speed = jp.where(handoff, base_state.info["handoff_start_speed"],
                                 base_state.info["forward_velocity_command"])
                yaw = jp.where(handoff, 0., base_state.info["yaw_rate_command"])
                base_state = base_state.replace(info={**base_state.info,
                    "forward_velocity_command":speed, "yaw_rate_command":yaw})
            if snapshot_pool is not None:
                # Rebuild privileged features too: imported nominal contacts
                # and command slots are stale after DR and the handoff ramp.
                data, info = base_state.pipeline_state, base_state.info
                contacts = self.base_env._contact_metrics(data)
                psi0 = info["initial_rolling_axis_heading"]
                snapshot_lateral_drift = (
                    -(data.qpos[0] - info["initial_root_x"]) * jp.sin(psi0)
                    + (data.qpos[1] - info["initial_root_y"]) * jp.cos(psi0)
                    if self.config.forward_velocity_frame == "heading"
                    else data.qpos[1] - info["initial_root_y"]
                )
                observation = self.base_env._observation(
                    data, info["last_action"], contacts,
                    axis_tilt=self.base_env._rolling_axis_tilt(data, info["yaw_rate_command"]),
                    reference_action_value=info["last_reference_action"],
                    oscillator_phase=info["oscillator_phase"], rolling_phase=info["rolling_phase"],
                    action_ramp=reset_action_ramp,
                    lateral_drift=snapshot_lateral_drift,
                    lateral_velocity_command=info["lateral_velocity_command"],
                    forward_velocity_command=info["forward_velocity_command"],
                    yaw_rate_command=info["yaw_rate_command"],
                    rolling_axis_heading_rate=info["rolling_axis_heading_rate"])
                base_state = base_state.replace(obs=jp.nan_to_num(observation), info={**info,
                    "previous_same_side_foot_contact": contacts["same_side_foot_count"] > 0})
            motor_zero_bias = jax.random.uniform(
                motor_key,
                (ROLLING_CONTROLLER_ACTION_SIZE_3D,),
                minval=-deploy_settings.motor_zero_bias_rad,
                maxval=deploy_settings.motor_zero_bias_rad,
            )
            encoder_bias = jax.random.uniform(
                encoder_key,
                (ROLLING_CONTROLLER_ACTION_SIZE_3D,),
                minval=-deploy_settings.encoder_fixed_bias_rad,
                maxval=deploy_settings.encoder_fixed_bias_rad,
            )
            if snapshot_pool is not None:
                # A fixed encoder offset applies to every pre-takeover frame too.
                history_frames = reset_history.reshape((-1, 36))
                reset_history = history_frames.at[:, 12:24].add(encoder_bias).reshape((-1,))
            actor_history = self._actor_observation(
                base_state,
                reset_history,
                previous_controller_action,
                encoder_bias,
                observation_key,
            )
            info = {
                **base_state.info,
                "deploy_rng": next_rng,
                "deploy_action_queue": jp.broadcast_to(reset_applied_action, (3, ppo_action_size)),
                "deploy_applied_action": reset_applied_action,
                **({"abduction_action_ctrl": jp.zeros((ROLLING_CONTROLLER_ACTION_SIZE_3D,), dtype=jp.float32)} if use_abduction else {}),
                "student_initial_roll_potential": base_state.info["previous_roll_potential"],
                "deploy_latency_steps": jax.random.choice(
                    latency_key, 3, p=latency_probabilities
                ),
                "motor_zero_bias_ctrl": motor_zero_bias,
                "encoder_bias": encoder_bias,
                "actor_history": actor_history,
                "previous_controller_action": previous_controller_action,
                "time_out": jp.zeros((), dtype=jp.float32),
            }
            metrics = {
                **base_state.metrics,
                "reward_student_anchor": jp.zeros((), dtype=jp.float32),
                "student_anchor_action_rmse": jp.zeros((), dtype=jp.float32),
                "deadline_missed": jp.zeros((), dtype=jp.float32),
                "latency_steps": info["deploy_latency_steps"].astype(jp.float32),
                "movement_success": jp.zeros((), dtype=jp.float32),
                "movement_success_non_lateral": jp.zeros((), dtype=jp.float32),
            }
            return base_state.replace(
                obs={
                    "state": actor_history,
                    "privileged_state": self._critic_observation(base_state),
                },
                metrics=metrics,
                info=info,
            )

        def step(self, state, action):
            deadline_key, observation_key, next_rng = jax.random.split(
                state.info["deploy_rng"], 3
            )
            raw_action = jp.nan_to_num(
                jp.clip(action, -1.0, 1.0),
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
            action_queue = jp.concatenate(
                (raw_action[None, :], state.info["deploy_action_queue"][:-1]),
                axis=0,
            )
            delayed_action = action_queue[state.info["deploy_latency_steps"]]
            deadline_missed = (
                jax.random.uniform(deadline_key)
                < deploy_settings.control_deadline_miss_probability
            )
            applied_action = jp.where(
                deadline_missed,
                state.info["deploy_applied_action"],
                delayed_action,
            )
            anchor_mse = jp.asarray(0.0)
            if student_anchor_weight > 0.0:
                anchor_action = student_anchor_policy(state.obs["state"])
                anchor_mse = jp.mean(jp.square(raw_action - anchor_action))
            anchor_reward = -student_anchor_weight * anchor_mse
            base_info = {
                **state.info,
                "deploy_rng": next_rng,
                "deploy_action_queue": action_queue,
                "deploy_applied_action": applied_action,
            }
            if use_abduction:
                base_info["abduction_action_ctrl"] = jp.zeros(
                    (ROLLING_CONTROLLER_ACTION_SIZE_3D,), dtype=jp.float32
                ).at[abduction_indices].set(
                    applied_action[abduction_indices] * abduction_action_scale
                )
                applied_hip_knee = controller_action_to_effective_action_3d(
                    jp, applied_action
                )
                controller_action = raw_action
            else:
                applied_hip_knee = applied_action
                controller_action = effective_action_to_controller_action_3d(
                    jp, raw_action
                )
            base_input = state.replace(info=base_info)
            base_state = self.base_env.step(base_input, applied_hip_knee)
            actor_history = self._actor_observation(
                base_state,
                state.info["actor_history"],
                controller_action,
                state.info["encoder_bias"],
                observation_key,
            )
            reward = base_state.reward + anchor_reward
            movement_success = (
                (base_state.done > 0.0)
                & (base_state.metrics["failed"] <= 0.0)
                & (
                    base_state.info["previous_roll_potential"] - state.info["student_initial_roll_potential"]
                    >= minimum_success_turns * (2.0 * jp.pi)
                )
            )
            movement_success_non_lateral = (
                (base_state.done > 0.0)
                & (base_state.metrics["failed_non_lateral"] <= 0.0)
                & (
                    base_state.info["previous_roll_potential"] - state.info["student_initial_roll_potential"]
                    >= minimum_success_turns * (2.0 * jp.pi)
                )
            )
            metrics = {
                **base_state.metrics,
                "reward": reward,
                "reward_total": base_state.metrics["reward_total"] + anchor_reward,
                "reward_student_anchor": anchor_reward,
                "student_anchor_action_rmse": jp.sqrt(anchor_mse),
                "deadline_missed": deadline_missed.astype(jp.float32),
                "latency_steps": state.info["deploy_latency_steps"].astype(
                    jp.float32
                ),
                "movement_success": movement_success.astype(jp.float32),
                "movement_success_non_lateral": (
                    movement_success_non_lateral.astype(jp.float32)
                ),
            }
            info = {
                **base_state.info,
                "actor_history": actor_history,
                "previous_controller_action": controller_action,
                "time_out": base_state.metrics["timeout"],
            }
            return base_state.replace(
                obs={
                    "state": actor_history,
                    "privileged_state": self._critic_observation(base_state),
                },
                reward=reward,
                metrics=metrics,
                info=info,
            )

    return RollingStudentDREnv()
