"""Dependency-light helpers for the deploy-interface walking V2 policy."""

from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET


DEPLOY_SINGLE_OBSERVATION_SIZE = 36
DEPLOY_OBSERVATION_HISTORY = 20
DEPLOY_OBSERVATION_SIZE = (
    DEPLOY_SINGLE_OBSERVATION_SIZE * DEPLOY_OBSERVATION_HISTORY
)
DEPLOY_ACTION_SIZE = 12
LEFT_RIGHT_LEG_PERMUTATION = (1, 0, 3, 2)


def ground_only_collision_xml(xml):
    """Disable robot self-contact while preserving every ground contact geom."""

    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("MJCF has no <worldbody>")
    for body in worldbody.iter("body"):
        for geom in body.iter("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "1")

    contact = root.find("contact")
    if contact is not None:
        for pair in list(contact.findall("pair")):
            contact.remove(pair)
    return ET.tostring(root, encoding="unicode")


def straight_speed_terms(
    xp,
    command_speed,
    forward_speed,
    *,
    error_weight,
    progress_weight,
    minimum_scale=0.10,
):
    """Bounded shaping that makes standing worse than tracking a slow command."""

    scale = xp.maximum(xp.abs(command_speed), minimum_scale)
    normalized_error = (forward_speed - command_speed) / scale
    error_penalty = error_weight * xp.clip(
        xp.square(normalized_error), 0.0, 4.0
    )
    direction = xp.where(command_speed < 0.0, -1.0, 1.0)
    progress_reward = progress_weight * xp.clip(
        (direction * forward_speed) / scale, -1.0, 1.0
    )
    return error_penalty, progress_reward


def bounded_normalized_square(xp, value, scale, maximum=4.0):
    """Dimensionless squared error with an explicit physical tolerance."""

    return xp.clip(xp.square(value / scale), 0.0, maximum)


def smooth_normalized_square(xp, value, scale):
    """Pseudo-Huber error that stays quadratic near zero without a flat cap."""

    normalized = value / scale
    return 2.0 * (xp.sqrt(1.0 + xp.square(normalized)) - 1.0)


def quaternion_yaw(xp, quaternion):
    """Return planar yaw for a MuJoCo wxyz quaternion."""

    w, x, y, z = (quaternion[index] for index in range(4))
    return xp.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def signed_cross_track_error(xp, position_xy, origin_xy, heading):
    """Return signed world displacement normal to the reference heading."""

    displacement = position_xy - origin_xy
    return (
        -xp.sin(heading) * displacement[0]
        + xp.cos(heading) * displacement[1]
    )


def mirror_deploy_action(xp, action):
    """Swap left/right legs in canonical FL, FR, RL, RR action order."""

    action = xp.asarray(action)
    legs = xp.reshape(action, action.shape[:-1] + (4, 3))
    mirrored = legs[..., xp.asarray(LEFT_RIGHT_LEG_PERMUTATION), :]
    return xp.reshape(mirrored, action.shape)


def mirror_deploy_observation(xp, observation):
    """Reflect every 36-value frame in a 20-frame deploy observation."""

    observation = xp.asarray(observation)
    if observation.shape[-1] != DEPLOY_OBSERVATION_SIZE:
        raise ValueError(
            "deploy observation must contain "
            f"{DEPLOY_OBSERVATION_SIZE} values"
        )
    frames = xp.reshape(
        observation,
        observation.shape[:-1]
        + (DEPLOY_OBSERVATION_HISTORY, DEPLOY_SINGLE_OBSERVATION_SIZE),
    )
    mirrored = xp.concatenate(
        (
            frames[..., 0:3] * xp.asarray((-1.0, 1.0, -1.0)),
            frames[..., 3:6] * xp.asarray((1.0, -1.0, 1.0)),
            frames[..., 6:9] * xp.asarray((1.0, -1.0, -1.0)),
            frames[..., 9:12] * xp.asarray((1.0, -1.0, 1.0)),
            mirror_deploy_action(xp, frames[..., 12:24]),
            mirror_deploy_action(xp, frames[..., 24:36]),
        ),
        axis=-1,
    )
    return xp.reshape(mirrored, observation.shape)


@dataclass(frozen=True)
class DeployEvaluation:
    """Fixed-command physical metrics used to select checkpoints."""

    survived_fraction: float
    command_speed_m_s: float
    forward_speed_m_s: float
    lateral_speed_m_s: float
    yaw_rate_rad_s: float
    heading_change_rad: float
    front_hip_amplitude_ratio: float
    front_hip_measured_amplitude_ratio: float = 1.0
    front_rear_pose_rms_rad: float = 0.0
    stand_action_delta_rms: float = 0.0
    stand_joint_velocity_rms_rad_s: float = 0.0
    stand_body_angular_velocity_rms_rad_s: float = 0.0
    stand_action_rms: float = 0.0
    front_rear_leg_length_error_m: float = 0.0
    stand_body_linear_velocity_rms_m_s: float = 0.0
    stand_height_std_m: float = 0.0
    lateral_drift_m: float = 0.0
    moving_action_accel_rms_rad: float = 0.0
    moving_hf_energy_fraction: float = 0.0
    lr_joint_mean_rms_rad: float = 0.0
    lr_joint_amp_rms_rad: float = 0.0
    rear_hip_amp_rad: float = 0.0
    ik_orbit_score: float = 0.0
    moving_vz_rms_m_s: float = 0.0
    moving_roll_pitch_rate_rms_rad_s: float = 0.0
    moving_com_accel_rms_m_s2: float = 0.0


def homologous_lr_joint_metrics(joint_positions) -> tuple[float, float]:
    """Return (mean_rms_rad, amp_rms_rad) between homologous left/right legs (FL vs FR, RL vs RR) across all 3 joints."""
    import numpy as np

    arr = np.asarray(joint_positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] != 12:
        return float("nan"), float("nan")
    legs = arr.reshape((arr.shape[0], 4, 3))
    means = np.mean(legs, axis=0)  # (4, 3): FL, FR, RL, RR
    amps = np.percentile(legs, 95, axis=0) - np.percentile(legs, 5, axis=0)
    mean_diff = np.concatenate([means[0] - means[1], means[2] - means[3]])
    amp_diff = np.concatenate([amps[0] - amps[1], amps[2] - amps[3]])
    return (
        float(np.sqrt(np.mean(np.square(mean_diff)))),
        float(np.sqrt(np.mean(np.square(amp_diff)))),
    )


def joint_hf_energy_fraction(
    joint_positions,
    dt_s: float,
    *,
    gait_low_hz: float = 0.8,
    hf_cutoff_hz: float = 4.5,
) -> float:
    """Fraction of moving joint spectral power above ``hf_cutoff_hz``."""
    import numpy as np

    arr = np.asarray(joint_positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 16 or dt_s <= 0.0:
        return 0.0
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(arr.shape[0], d=float(dt_s))
    power = np.sum(np.abs(np.fft.rfft(centered, axis=0)) ** 2, axis=1)
    gait_power = float(np.sum(power[(freqs >= gait_low_hz) & (freqs < hf_cutoff_hz)]))
    hf_power = float(np.sum(power[freqs >= hf_cutoff_hz]))
    total = gait_power + hf_power
    if total <= 1.0e-12:
        return 0.0
    return float(hf_power / total)


def deploy_checkpoint_rank(report: DeployEvaluation) -> tuple[float, ...]:
    """Lexicographic rank that prioritizes survival and straight tracking."""

    values = (
        report.survived_fraction,
        report.command_speed_m_s,
        report.forward_speed_m_s,
        report.lateral_speed_m_s,
        report.yaw_rate_rad_s,
        report.heading_change_rad,
        report.front_hip_amplitude_ratio,
        report.front_hip_measured_amplitude_ratio,
    )
    if not all(math.isfinite(value) for value in values):
        return (float("-inf"),) * 10
    speed_error = abs(report.forward_speed_m_s - report.command_speed_m_s)
    action_amplitude_error = abs(report.front_hip_amplitude_ratio - 1.0)
    measured_amplitude_error = abs(
        report.front_hip_measured_amplitude_ratio - 1.0
    )
    completed = float(report.survived_fraction >= 0.999)
    direction_ok = float(
        abs(report.heading_change_rad) <= 0.20
        and abs(report.yaw_rate_rad_s) <= 0.08
    )
    amplitude_ok = float(measured_amplitude_error <= 0.20)
    speed_ok = float(speed_error <= 0.05)
    return (
        completed,
        direction_ok,
        amplitude_ok,
        speed_ok,
        report.survived_fraction,
        -abs(report.heading_change_rad),
        -abs(report.yaw_rate_rad_s),
        -speed_error,
        -measured_amplitude_error,
        -action_amplitude_error,
    )


def deploy_checkpoint_rank_v3(report: DeployEvaluation) -> tuple[float, ...]:
    """Rank V3 checkpoints with posture and stand smoothness gates."""

    base_rank = deploy_checkpoint_rank(report)
    extra_values = (
        report.front_rear_pose_rms_rad,
        report.stand_action_delta_rms,
        report.stand_joint_velocity_rms_rad_s,
        report.stand_body_angular_velocity_rms_rad_s,
        report.stand_action_rms,
    )
    if not all(math.isfinite(value) for value in extra_values):
        return (float("-inf"),) * 17

    posture_ok = float(report.front_rear_pose_rms_rad <= 0.10)
    stand_smooth_ok = float(
        report.stand_action_delta_rms <= 0.05
        and report.stand_joint_velocity_rms_rad_s <= 0.20
        and report.stand_body_angular_velocity_rms_rad_s <= 0.10
    )
    return (
        *base_rank[:4],
        posture_ok,
        stand_smooth_ok,
        base_rank[4],
        -report.front_rear_pose_rms_rad,
        -report.stand_body_angular_velocity_rms_rad_s,
        -report.stand_joint_velocity_rms_rad_s,
        -report.stand_action_delta_rms,
        -report.stand_action_rms,
        *base_rank[5:],
    )


def deploy_checkpoint_rank_v4(
    reports: tuple[DeployEvaluation, ...] | list[DeployEvaluation],
) -> tuple[float, ...]:
    """Rank a multi-speed V4 suite by its worst physical failure mode."""

    reports = tuple(reports)
    if not reports:
        return (float("-inf"),) * 22
    values = tuple(
        value
        for report in reports
        for value in (
            report.survived_fraction,
            report.command_speed_m_s,
            report.forward_speed_m_s,
            report.lateral_speed_m_s,
            report.yaw_rate_rad_s,
            report.heading_change_rad,
            report.lateral_drift_m,
            report.front_hip_amplitude_ratio,
            report.front_hip_measured_amplitude_ratio,
            report.front_rear_pose_rms_rad,
            report.front_rear_leg_length_error_m,
            report.stand_action_delta_rms,
            report.stand_joint_velocity_rms_rad_s,
            report.stand_body_angular_velocity_rms_rad_s,
            report.stand_body_linear_velocity_rms_m_s,
            report.stand_action_rms,
            report.stand_height_std_m,
        )
    )
    if not all(math.isfinite(value) for value in values):
        return (float("-inf"),) * 22

    speed_errors = tuple(
        abs(report.forward_speed_m_s - report.command_speed_m_s)
        for report in reports
    )
    measured_amplitude_errors = tuple(
        abs(report.front_hip_measured_amplitude_ratio - 1.0)
        for report in reports
    )
    action_amplitude_errors = tuple(
        abs(report.front_hip_amplitude_ratio - 1.0)
        for report in reports
    )
    completed = float(
        all(report.survived_fraction >= 0.999 for report in reports)
    )
    direction_ok = float(
        all(
            abs(report.heading_change_rad) <= 0.20
            and abs(report.yaw_rate_rad_s) <= 0.08
            for report in reports
        )
    )
    lateral_drift_ok = float(
        all(abs(report.lateral_drift_m) <= 0.12 for report in reports)
    )
    speed_ok = float(all(error <= 0.06 for error in speed_errors))
    amplitude_ok = float(
        all(error <= 0.25 for error in measured_amplitude_errors)
    )
    leg_length_ok = float(
        max(report.front_rear_leg_length_error_m for report in reports)
        <= 0.012
    )
    posture_ok = float(
        max(report.front_rear_pose_rms_rad for report in reports) <= 0.12
    )
    stand_smooth_ok = float(
        max(report.stand_action_delta_rms for report in reports) <= 0.03
        and max(
            report.stand_joint_velocity_rms_rad_s for report in reports
        )
        <= 0.20
        and max(
            report.stand_body_angular_velocity_rms_rad_s
            for report in reports
        )
        <= 0.10
        and max(
            report.stand_body_linear_velocity_rms_m_s
            for report in reports
        )
        <= 0.03
        and max(report.stand_height_std_m for report in reports) <= 0.008
    )
    return (
        completed,
        direction_ok,
        lateral_drift_ok,
        speed_ok,
        amplitude_ok,
        leg_length_ok,
        posture_ok,
        stand_smooth_ok,
        min(report.survived_fraction for report in reports),
        -max(abs(report.lateral_drift_m) for report in reports),
        -max(abs(report.heading_change_rad) for report in reports),
        -max(abs(report.yaw_rate_rad_s) for report in reports),
        -max(abs(report.lateral_speed_m_s) for report in reports),
        -max(speed_errors),
        -sum(speed_errors) / len(speed_errors),
        -max(
            report.front_rear_leg_length_error_m for report in reports
        ),
        -max(report.front_rear_pose_rms_rad for report in reports),
        -max(
            report.stand_body_angular_velocity_rms_rad_s
            for report in reports
        ),
        -max(
            report.stand_body_linear_velocity_rms_m_s
            for report in reports
        ),
        -max(
            report.stand_joint_velocity_rms_rad_s for report in reports
        ),
        -max(report.stand_action_delta_rms for report in reports),
        -max(
            max(measured_amplitude_errors),
            max(action_amplitude_errors),
        ),
    )


def deploy_checkpoint_rank_v5(
    reports: tuple[DeployEvaluation, ...] | list[DeployEvaluation],
) -> tuple[float, ...]:
    """Rank V5 checkpoints with explicit natural-cadence & anti-chatter gates."""

    v4_rank = deploy_checkpoint_rank_v4(reports)
    reports = tuple(reports)
    if not reports or v4_rank[0] == float("-inf"):
        return (float("-inf"),) * 26
    extra = tuple(
        v
        for r in reports
        for v in (r.moving_action_accel_rms_rad, r.moving_hf_energy_fraction)
    )
    if not all(math.isfinite(v) for v in extra):
        return (float("-inf"),) * 26

    max_hf = max(r.moving_hf_energy_fraction for r in reports)
    max_accel = max(r.moving_action_accel_rms_rad for r in reports)
    cadence_clean = float(max_hf <= 0.22)
    jerk_clean = float(max_accel <= 0.08)
    return (
        v4_rank[0],       # completed
        cadence_clean,    # reject >= 4.5 Hz vibration gaits
        jerk_clean,       # reject bang-bang action chattering
        *v4_rank[1:9],    # direction, drift, speed, amplitude, balance, stand gates, min survival
        -max_hf,
        -max_accel,
        *v4_rank[9:],
    )


def deploy_checkpoint_rank_v6(
    reports: tuple[DeployEvaluation, ...] | list[DeployEvaluation],
) -> tuple[float, ...]:
    """Rank V6 checkpoints enforcing left/right homologous waveform symmetry AND strict straight tracking before FFT tie-breaking."""

    v4_rank = deploy_checkpoint_rank_v4(reports)
    reports = tuple(reports)
    if not reports or v4_rank[0] == float("-inf"):
        return (float("-inf"),) * 31
    extra = tuple(
        v
        for r in reports
        for v in (
            r.moving_action_accel_rms_rad,
            r.moving_hf_energy_fraction,
            r.lr_joint_mean_rms_rad,
            r.lr_joint_amp_rms_rad,
        )
    )
    if not all(math.isfinite(v) for v in extra):
        return (float("-inf"),) * 31

    max_hf = max(r.moving_hf_energy_fraction for r in reports)
    max_accel = max(r.moving_action_accel_rms_rad for r in reports)
    max_lr_mean = max(r.lr_joint_mean_rms_rad for r in reports)
    max_lr_amp = max(r.lr_joint_amp_rms_rad for r in reports)
    max_hdg = max(abs(r.heading_change_rad) for r in reports)
    max_wz = max(abs(r.yaw_rate_rad_s) for r in reports)
    max_drift = max(abs(r.lateral_drift_m) for r in reports)

    cadence_clean = float(max_hf <= 0.22)
    jerk_clean = float(max_accel <= 0.08)
    lr_symmetry_ok = float(max_lr_mean <= 0.08 and max_lr_amp <= 0.12)
    strict_straight_ok = float(max_hdg <= 0.14 and max_wz <= 0.04 and max_drift <= 0.10)

    return (
        v4_rank[0],          # 1. 100% survival across stand, multi-speed flat, and rough terrain
        cadence_clean,       # 2. natural cadence (< 4.5 Hz)
        jerk_clean,          # 3. smooth action acceleration
        lr_symmetry_ok,      # 4. homologous FL==FR & RL==RR 3-joint mean & swing amplitude symmetry!
        strict_straight_ok,  # 5. strict straight tracking (|dpsi| <= 8 deg over 10 s, |drift| <= 10 cm)
        *v4_rank[1:9],       # 6. remaining V4 gates (speed, leg length, posture, stand quietness)
        -max_lr_mean,        # tie-break 1: homologous posture symmetry (blocks diagonal-stilt bifurcation!)
        -max_hdg,            # tie-break 2: straight-line heading accuracy
        -max_drift,          # tie-break 3: cross-track drift accuracy
        -max_lr_amp,         # tie-break 4: homologous swing amplitude match
        -max_hf,
        -max_accel,
        *v4_rank[9:],
    )


def deploy_checkpoint_rank_v7(
    reports: tuple[DeployEvaluation, ...] | list[DeployEvaluation],
) -> tuple[float, ...]:
    """Rank V7 checkpoints enforcing 4-leg IK orbit imitation (active rear hips, zero skating) + L/R symmetry + strict straightness."""

    v6_rank = deploy_checkpoint_rank_v6(reports)
    reports = tuple(reports)
    if not reports or v6_rank[0] == float("-inf"):
        return (float("-inf"),) * 35
    extra = tuple(
        v
        for r in reports
        for v in (r.rear_hip_amp_rad, r.ik_orbit_score)
    )
    if not all(math.isfinite(v) for v in extra):
        return (float("-inf"),) * 35

    # Require rear hips to actively swing (at >=0.30 m/s speeds, >=0.20 rad; across all speeds min >=0.12 rad)
    cruise_reports = [r for r in reports if r.command_speed_m_s >= 0.30] or list(reports)
    min_cruise_rear_hip = min(r.rear_hip_amp_rad for r in cruise_reports)
    mean_ik_orbit = sum(r.ik_orbit_score for r in reports) / len(reports)
    rear_hip_active_ok = float(min_cruise_rear_hip >= 0.22)
    ik_shape_ok = float(mean_ik_orbit >= 0.48)

    return (
        v6_rank[0],          # 1. 100% survival across stand, flat speeds, and rough terrain
        v6_rank[1],          # 2. natural cadence (< 4.5 Hz)
        v6_rank[2],          # 3. smooth action jerk
        v6_rank[3],          # 4. homologous L/R 3-joint mean & amplitude symmetry
        rear_hip_active_ok,  # 5. active rear-thigh swing (blocks rear-hip lock / calf-only paddling!)
        ik_shape_ok,         # 6. faithful 3-D IK D-curve orbit tracking
        v6_rank[4],          # 7. strict open-loop straight tracking
        *v6_rank[5:13],      # 8. remaining V4/V6 gates
        mean_ik_orbit,       # tie-break 0: best 3-D IK orbit fidelity
        min_cruise_rear_hip, # tie-break 1: strong balanced rear thigh swing
        *v6_rank[13:],
    )


def deploy_checkpoint_rank_v8(
    reports: tuple[DeployEvaluation, ...] | list[DeployEvaluation],
) -> tuple[float, ...]:
    """Rank V8 checkpoints prioritizing active multi-speed locomotion + low CoM & torso oscillation alongside V7 gait quality."""

    v7_rank = deploy_checkpoint_rank_v7(reports)
    reports = tuple(reports)
    if not reports or v7_rank[0] == float("-inf"):
        return (float("-inf"),) * 41
    extra = tuple(
        v
        for r in reports
        for v in (
            r.moving_vz_rms_m_s,
            r.moving_roll_pitch_rate_rms_rad_s,
            r.moving_com_accel_rms_m_s2,
        )
    )
    if not all(math.isfinite(v) for v in extra):
        return (float("-inf"),) * 41

    locomotion_active_ok = float(
        all(
            r.forward_speed_m_s >= 0.55 * r.command_speed_m_s
            for r in reports
        )
    )
    mean_vz = sum(r.moving_vz_rms_m_s for r in reports) / len(reports)
    mean_wxy = sum(r.moving_roll_pitch_rate_rms_rad_s for r in reports) / len(reports)
    mean_acom = sum(r.moving_com_accel_rms_m_s2 for r in reports) / len(reports)
    torso_calm_ok = float(locomotion_active_ok > 0.5 and mean_vz <= 0.11 and mean_wxy <= 0.65)

    return (
        v7_rank[0],           # 1. 100% survival across stand, flat speeds, and rough terrain
        locomotion_active_ok, # 2. MUST actually walk at all commanded speeds (blocks frozen vx=0 false calm!)
        *v7_rank[1:7],        # 3-8. cadence<4.5Hz, jerk, L/R sym, active rear hip, IK shape, strict straight
        torso_calm_ok,        # 9. smooth gliding torso & CoM (low vz bounce & roll/pitch wobble)
        *v7_rank[7:15],       # remaining V4/V6 gates
        -mean_wxy,            # tie-break 0: lowest torso roll/pitch angular velocity wobble
        -mean_acom,           # tie-break 1: lowest 3-D CoM linear acceleration jitter
        -mean_vz,             # tie-break 2: lowest vertical CoM bounce
        *v7_rank[15:],
    )
