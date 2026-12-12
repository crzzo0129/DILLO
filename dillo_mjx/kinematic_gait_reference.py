"""Exact 3-D omnidirectional trot reference & 3-DOF leg IK for DILLO (rollingquad_2).

All functions accept an ``xp`` array module (``numpy`` or ``jax.numpy``) so the
exact same kinematic reference runs in local MuJoCo visualizations, unit tests,
and JIT-compiled MJX PPO training on multi-GPU clusters without code drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


# Canonical leg signs mapping torso-frame target p_i -> canonical FL frame S_i * p_i.
# Verified against rollingquad.xml mj_kinematics:
#   FL site at stand (0, 0.90, 1.15) = (+0.1204, -0.1135, -0.1373) m
#   FR site at stand (0, 0.90, 1.15) = (+0.1204, +0.1135, -0.1373) m  -> y -> -y
#   RL site at stand (0, 0.90, 1.15) = (-0.1204, -0.1135, -0.1373) m  -> x -> -x
#   RR site at stand (0, 0.90, 1.15) = (-0.1204, +0.1135, -0.1373) m  -> x -> -x, y -> -y
LEG_MIRROR_SIGNS = (
    (1.0, 1.0, 1.0),   # FL
    (1.0, -1.0, 1.0),  # FR
    (-1.0, 1.0, 1.0),  # RL
    (-1.0, -1.0, 1.0), # RR
)

# Symmetrized CAD link parameters extracted from rollingquad.xml (front_left / front_right average)
_FL_HIP_POS = (0.0752000, 0.0650010, 0.0)
_FL_THIGH_POS = (0.0146072, -0.00819716, 0.1620010)
_FL_SHANK_POS = (-0.0138631, -0.07671885, -0.0102500)
_FL_SITE_POS = (0.00002026, -0.08779460, 0.02670934)
_FL_ABD_AXIS = (-0.87206940, 0.48938222, 0.0)

DEFAULT_JOINT_POSE = (0.0, 0.90, 1.15) * 4
JOINT_LOWER_LIMITS = (-0.48, -1.65, 0.24)
JOINT_UPPER_LIMITS = (1.20, 1.85, 2.04)

# Diagonal trot phase offsets: (FL, FR, RL, RR) -> pair A = (FL, RR), pair B = (FR, RL)
TROT_PHASE_OFFSETS = (0.0, 0.5, 0.5, 0.0)


@dataclass(frozen=True)
class GaitStyleConfig:
    """Intuitive physical parameters defining an omnidirectional trot template."""

    name: str = "balanced"
    cadence_hz: float = 1.80
    min_cadence_hz: float = 0.0          # if > 0, linearly adapts from min_cadence_hz -> cadence_hz with |cmd|
    duty_factor: float = 0.52
    foot_clearance_m: float = 0.028
    stand_z_offset_m: float = 0.0        # + raises torso (lowers foot z), - crouches torso
    stance_x_inward_m: float = 0.018     # centers walking stride under hip/thigh to prevent straight-knee singularity
    stance_y_outward_m: float = 0.0      # + widens stance width
    stride_gain: float = 1.0             # 1.0 = exact zero-slip kinematics
    max_planar_stride_m: float = 0.124   # hard safety cap on peak-to-peak foot excursion
    cmd_full_speed_m_s: float = 0.08     # command norm where swing lift reaches 100%


GAIT_STYLE_PRESETS: dict[str, GaitStyleConfig] = {
    "style_ab_glide": GaitStyleConfig(
        name="风格 1+2 稳质心巡航：低冲击平顺小跑 (1.50–1.75 Hz)",
        cadence_hz=1.75,
        min_cadence_hz=1.50,
        duty_factor=0.54,
        foot_clearance_m=0.023,
        stand_z_offset_m=0.000,
        stance_x_inward_m=0.019,
        stride_gain=1.00,
    ),
    "style_ab_adaptive": GaitStyleConfig(
        name="风格 1+2 融合：自适应步频舒展小跑 (1.55–1.80 Hz)",
        cadence_hz=1.80,
        min_cadence_hz=1.55,
        duty_factor=0.52,
        foot_clearance_m=0.028,
        stand_z_offset_m=0.001,
        stance_x_inward_m=0.019,
        stride_gain=1.00,
    ),
    "style_a_balanced": GaitStyleConfig(
        name="风格 A：均衡自然小跑 (推荐)",
        cadence_hz=1.85,
        duty_factor=0.52,
        foot_clearance_m=0.028,
        stand_z_offset_m=0.000,
        stance_x_inward_m=0.018,
        stride_gain=1.00,
    ),
    "style_b_long_stride": GaitStyleConfig(
        name="风格 B：低频舒展大步",
        cadence_hz=1.55,
        duty_factor=0.52,
        foot_clearance_m=0.026,
        stand_z_offset_m=0.002,
        stance_x_inward_m=0.022,
        stride_gain=1.00,
    ),
    "style_c_agile_high_lift": GaitStyleConfig(
        name="风格 C：微蹲高抬越野步",
        cadence_hz=2.05,
        duty_factor=0.52,
        foot_clearance_m=0.036,
        stand_z_offset_m=-0.008,
        stance_x_inward_m=0.016,
        stride_gain=1.00,
    ),
}


def _rodrigues_matrix(xp, axis, angle):
    """Build (..., 3, 3) rotation matrix around unit 3-vector ``axis`` by ``angle`` (rad)."""
    ax, ay, az = axis[0], axis[1], axis[2]
    c = xp.cos(angle)
    s = xp.sin(angle)
    omc = 1.0 - c
    r00 = c + ax * ax * omc
    r01 = ax * ay * omc - az * s
    r02 = ax * az * omc + ay * s
    r10 = ay * ax * omc + az * s
    r11 = c + ay * ay * omc
    r12 = ay * az * omc - ax * s
    r20 = az * ax * omc - ay * s
    r21 = az * ay * omc + ax * s
    r22 = c + az * az * omc
    row0 = xp.stack((r00, r01, r02), axis=-1)
    row1 = xp.stack((r10, r11, r12), axis=-1)
    row2 = xp.stack((r20, r21, r22), axis=-1)
    return xp.stack((row0, row1, row2), axis=-2)


def _matvec(xp, mat, vec):
    return xp.sum(mat * vec[..., None, :], axis=-1)


def _matmul(xp, a, b):
    return xp.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)


def fk_canonical_fl_with_jacobian(xp, q_leg):
    """Exact FK and 3x3 analytic Jacobian for canonical FL leg.

    Parameters
    ----------
    q_leg : array (..., 3)
        ``(q_abd, q_hip, q_knee)`` in radians.

    Returns
    -------
    p_foot : array (..., 3)
        Foot-site position in torso frame (meters).
    jac : array (..., 3, 3)
        ``dp_foot / d(q_abd, q_hip, q_knee)``.
    """
    q_leg = xp.asarray(q_leg, dtype=xp.float32)
    q_abd = q_leg[..., 0]
    q_hip = q_leg[..., 1]
    q_knee = q_leg[..., 2]

    # Base mount rotation: +90 deg around +x -> [[1,0,0],[0,0,-1],[0,1,0]]
    r0 = xp.asarray(
        ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        dtype=xp.float32,
    )
    z_pos = xp.asarray((0.0, 0.0, 1.0), dtype=xp.float32)
    z_neg = xp.asarray((0.0, 0.0, -1.0), dtype=xp.float32)
    u_abd = xp.asarray(_FL_ABD_AXIS, dtype=xp.float32)

    p_hip = xp.broadcast_to(
        xp.asarray(_FL_HIP_POS, dtype=xp.float32), q_leg.shape
    )
    r_hip = _matmul(xp, r0, _rodrigues_matrix(xp, z_pos, q_hip))
    w_hip = _matvec(xp, r0, z_pos)  # world/torso axis of hip pitch = [0, -1, 0]

    p_thigh = p_hip + _matvec(
        xp, r_hip, xp.asarray(_FL_THIGH_POS, dtype=xp.float32)
    )
    w_abd = _matvec(xp, r_hip, u_abd)
    r_thigh = _matmul(xp, r_hip, _rodrigues_matrix(xp, u_abd, q_abd))

    p_shank = p_thigh + _matvec(
        xp, r_thigh, xp.asarray(_FL_SHANK_POS, dtype=xp.float32)
    )
    w_knee = _matvec(xp, r_thigh, z_neg)
    r_shank = _matmul(xp, r_thigh, _rodrigues_matrix(xp, z_neg, q_knee))

    p_foot = p_shank + _matvec(
        xp, r_shank, xp.asarray(_FL_SITE_POS, dtype=xp.float32)
    )

    j_abd = xp.cross(w_abd, p_foot - p_thigh)
    j_hip = xp.cross(w_hip, p_foot - p_hip)
    j_knee = xp.cross(w_knee, p_foot - p_shank)
    jac = xp.stack((j_abd, j_hip, j_knee), axis=-1)
    return p_foot, jac


def fk_four_legs(xp, q12):
    """Return (..., 4, 3) torso-frame foot-site positions for 12 canonical joints."""
    q12 = xp.asarray(q12, dtype=xp.float32)
    q43 = xp.reshape(q12, q12.shape[:-1] + (4, 3))
    p_fl, _ = fk_canonical_fl_with_jacobian(xp, q43)
    signs = xp.asarray(LEG_MIRROR_SIGNS, dtype=xp.float32)
    return p_fl * signs


def _solve_3x3(xp, mat, rhs):
    """Analytic 3x3 linear system solver via Cramer's rule / cofactor adjugate (JIT/vmap safe)."""
    a00, a01, a02 = mat[..., 0, 0], mat[..., 0, 1], mat[..., 0, 2]
    a10, a11, a12 = mat[..., 1, 0], mat[..., 1, 1], mat[..., 1, 2]
    a20, a21, a22 = mat[..., 2, 0], mat[..., 2, 1], mat[..., 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20

    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)

    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / xp.where(xp.abs(det) < 1.0e-12, 1.0e-12, det)

    b0, b1, b2 = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    x0 = (c00 * b0 + c10 * b1 + c20 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c21 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return xp.stack((x0, x1, x2), axis=-1)


def ik_four_legs(xp, p_targets_torso, *, q_init=None, iterations: int = 6, damping: float = 2.0e-5):
    """Exact branch-free 4-leg 3-DOF damped Gauss-Newton IK in torso frame.

    Maps ``(..., 4, 3)`` foot targets to ``(..., 12)`` canonical joint angles with
    exact machine-precision Left/Right and Front/Back equivariance.
    """
    p_targets = xp.asarray(p_targets_torso, dtype=xp.float32)
    signs = xp.asarray(LEG_MIRROR_SIGNS, dtype=xp.float32)
    p_fl_target = p_targets * signs

    if q_init is None:
        q = xp.broadcast_to(
            xp.asarray((0.0, 0.90, 1.15), dtype=xp.float32),
            p_fl_target.shape,
        )
    else:
        q = xp.reshape(
            xp.asarray(q_init, dtype=xp.float32), p_fl_target.shape
        )

    q_lo = xp.asarray(JOINT_LOWER_LIMITS, dtype=xp.float32)
    q_hi = xp.asarray(JOINT_UPPER_LIMITS, dtype=xp.float32)
    eye3 = xp.asarray(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=xp.float32,
    )

    for _ in range(iterations):
        p_curr, jac = fk_canonical_fl_with_jacobian(xp, q)
        err = p_fl_target - p_curr
        jt = xp.swapaxes(jac, -1, -2)
        hess = _matmul(xp, jt, jac) + float(damping) * eye3
        grad = _matvec(xp, jt, err)
        dq = _solve_3x3(xp, hess, grad)
        dq = xp.clip(dq, -0.45, 0.45)
        q = xp.clip(q + dq, q_lo, q_hi)

    return xp.reshape(q, p_targets.shape[:-2] + (12,))


def _se2_displacement(xp, vx, vy, wz, dt_s):
    """Exact planar rigid-body displacement over ``dt_s`` under constant body twist."""
    theta = wz * dt_s
    small = xp.abs(theta) < 1.0e-4
    sin_t = xp.sin(theta)
    cos_t = xp.cos(theta)
    s_over_t = xp.where(small, 1.0 - theta * theta / 6.0, sin_t / xp.where(small, 1.0, theta))
    omc_over_t = xp.where(small, 0.5 * theta, (1.0 - cos_t) / xp.where(small, 1.0, theta))
    dx = (s_over_t * vx - omc_over_t * vy) * dt_s
    dy = (omc_over_t * vx + s_over_t * vy) * dt_s
    return dx, dy, theta


def effective_cadence_hz(xp, command, style: GaitStyleConfig):
    """Return speed-adaptive cadence (Hz) blending low-speed Style B and cruise Style A."""
    if style.min_cadence_hz <= 0.0:
        return xp.asarray(float(style.cadence_hz), dtype=xp.float32)
    cmd = xp.asarray(command, dtype=xp.float32)
    eff_v = xp.sqrt(
        cmd[..., 0] ** 2 + cmd[..., 1] ** 2 + (0.18 * cmd[..., 2]) ** 2 + 1.0e-10
    )
    alpha = xp.clip((eff_v - 0.15) / 0.30, 0.0, 1.0)
    return xp.asarray(float(style.min_cadence_hz), dtype=xp.float32) + alpha * float(
        style.cadence_hz - style.min_cadence_hz
    )


def omnidirectional_trot_reference(
    xp,
    phase,
    command,
    style: GaitStyleConfig = GAIT_STYLE_PRESETS["style_a_balanced"],
):
    """Generate exact 3-D torso-frame foot targets, 12 IK joint angles, and stance flags.

    Parameters
    ----------
    phase : float or array (...)
        Normalized gait cycle phase in ``[0, 1)``.
    command : array (..., 3)
        ``(vx_m_s, vy_m_s, wz_rad_s)`` in torso frame.
    style : GaitStyleConfig
        Gait geometry parameters.

    Returns
    -------
    dict with keys:
        ``foot_pos_body`` : (..., 4, 3) target foot-site positions in torso frame (m)
        ``joint_pos``     : (..., 12) exact IK joint angles (rad)
        ``stance_mask``   : (..., 4) 1.0 in stance, 0.0 in swing
        ``swing_progress``: (..., 4) [0, 1] during swing, 0.0 in stance
    """
    cmd = xp.asarray(command, dtype=xp.float32)
    phase = xp.asarray(phase, dtype=xp.float32)
    vx = cmd[..., 0]
    vy = cmd[..., 1]
    wz = cmd[..., 2]

    # Nominal stand foot positions at DEFAULT_JOINT_POSE = (0, 0.90, 1.15)
    q_stand = xp.asarray(DEFAULT_JOINT_POSE, dtype=xp.float32)
    p_stand = fk_four_legs(xp, q_stand)  # (4, 3)

    # Smooth activity gate: 0 at cmd=0 (exact DEFAULT_JOINT_POSE stand), 1 above cmd_full_speed
    effective_speed = xp.sqrt(
        vx * vx + vy * vy + (0.16 * wz) * (0.16 * wz) + 1.0e-10
    ) - 1.0e-5
    u_raw = xp.clip(effective_speed / float(style.cmd_full_speed_m_s), 0.0, 1.0)
    gate = u_raw * u_raw * (3.0 - 2.0 * u_raw)  # C1 smoothstep

    # Shift walking anchor slightly inward toward hip along x (prevents front/rear straight-knee lock)
    signs = xp.asarray(LEG_MIRROR_SIGNS, dtype=xp.float32)  # (4, 3)
    anchor_shift = xp.stack(
        (
            -float(style.stance_x_inward_m) * signs[:, 0],
            -float(style.stance_y_outward_m) * signs[:, 1],
            xp.full((4,), -float(style.stand_z_offset_m), dtype=xp.float32),
        ),
        axis=-1,
    )  # (4, 3)
    p_anchor = p_stand + gate[..., None, None] * anchor_shift

    # Per-leg phase in [0, 1)
    offsets = xp.asarray(TROT_PHASE_OFFSETS, dtype=xp.float32)
    leg_phase = xp.remainder(phase[..., None] + offsets, 1.0)
    duty = float(style.duty_factor)
    in_stance = leg_phase < duty
    stance_mask = xp.where(gate[..., None] > 0.02, in_stance.astype(xp.float32), xp.ones_like(leg_phase))

    stance_u = xp.clip(leg_phase / duty, 0.0, 1.0)
    swing_u = xp.where(
        in_stance,
        0.0,
        xp.clip((leg_phase - duty) / max(1.0 - duty, 1.0e-4), 0.0, 1.0),
    )

    cadence = effective_cadence_hz(xp, cmd, style)
    t_stance = (duty / cadence) * float(style.stride_gain)

    # Time from mid-stance: s in [-T_stance/2, +T_stance/2] during stance,
    # and sweeps smoothly back from +T_stance/2 -> -T_stance/2 via cycloid during swing!
    cycloid_u = swing_u - xp.sin(2.0 * math.pi * swing_u) / (2.0 * math.pi)
    s_equiv = xp.where(
        in_stance,
        (stance_u - 0.5) * t_stance[..., None],
        (0.5 - cycloid_u) * t_stance[..., None],
    ) * gate[..., None]

    # Exact inverse SE(2) planted-foot position at body-twist time s_equiv:
    # A foot planted at p_anchor at s=0 sits at R_z(-wz * s) @ (p_anchor - se2_disp(vx, vy, wz, s)) in torso frame!
    dx_b, dy_b, theta_b = _se2_displacement(
        xp, vx[..., None], vy[..., None], wz[..., None], s_equiv
    )
    rel_x = p_anchor[..., 0] - dx_b
    rel_y = p_anchor[..., 1] - dy_b
    cos_m = xp.cos(-theta_b)
    sin_m = xp.sin(-theta_b)
    px = cos_m * rel_x - sin_m * rel_y
    py = sin_m * rel_x + cos_m * rel_y

    # Clamp planar displacement around anchor within safe workspace radius
    half_cap = 0.5 * float(style.max_planar_stride_m)
    dpx = px - p_anchor[..., 0]
    dpy = py - p_anchor[..., 1]
    planar_norm = xp.sqrt(dpx * dpx + dpy * dpy + 1.0e-10)
    cap_scale = xp.minimum(1.0, half_cap / planar_norm)
    px = p_anchor[..., 0] + dpx * cap_scale
    py = p_anchor[..., 1] + dpy * cap_scale

    # Smooth C1 raised-cosine vertical swing arc (zero vertical impact velocity at liftoff & touchdown!)
    lift = (
        float(style.foot_clearance_m)
        * gate[..., None]
        * xp.where(in_stance, 0.0, 0.5 * (1.0 - xp.cos(2.0 * math.pi * swing_u)))
    )
    pz = p_anchor[..., 2] + lift

    foot_pos_body = xp.stack((px, py, pz), axis=-1)
    joint_pos = ik_four_legs(xp, foot_pos_body)
    return {
        "foot_pos_body": foot_pos_body,
        "joint_pos": joint_pos,
        "stance_mask": stance_mask,
        "swing_progress": swing_u * gate[..., None],
    }


def causal_phase_matched_gait_terms(
    xp,
    *,
    q_prev,
    qd_prev,
    q_next,
    feet_body_next,
    contact_next,
    command,
    dt_s: float,
    style: GaitStyleConfig = GAIT_STYLE_PRESETS["style_ab_adaptive"],
    num_phases: int = 24,
    joint_sigma_rad: float = 0.22,
    foot_sigma_m: float = 0.026,
    prev_phase=None,
    pll_bandwidth: float = 0.35,
):
    """Phase-invariant 1-step causal orbit tracking for a phase-free deploy policy.

    Infers the robot's current orbit phase ``phi_t`` from ``(q_prev, qd_prev)`` across
    an even ``num_phases`` grid (guaranteeing exact Z2 left/right mirror invariance),
    advances 1 step to ``phi_{t+1} = (phi_t + f_cadence * dt_s) mod 1``, and computes
    bounded [0, 1] Gaussian similarity scores on measured 12-joint angles, 3-D torso
    foot positions, and diagonal contact agreement.
    """
    if num_phases % 2 != 0:
        raise ValueError("num_phases must be even to preserve exact Z2 phase mirror symmetry")

    q_prev = xp.asarray(q_prev, dtype=xp.float32)
    qd_prev = xp.asarray(qd_prev, dtype=xp.float32)
    q_next = xp.asarray(q_next, dtype=xp.float32)
    feet_body_next = xp.asarray(feet_body_next, dtype=xp.float32)
    contact_next = xp.asarray(contact_next, dtype=xp.float32)
    cmd = xp.asarray(command, dtype=xp.float32)

    phi_grid = xp.arange(num_phases, dtype=xp.float32) / float(num_phases)
    ref_grid = omnidirectional_trot_reference(xp, phi_grid, cmd, style)
    q_grid = ref_grid["joint_pos"]  # (K, 12)
    cadence = effective_cadence_hz(xp, cmd, style)
    dq_dphi = (
        0.5
        * float(num_phases)
        * (xp.roll(q_grid, -1, axis=0) - xp.roll(q_grid, 1, axis=0))
    )
    qd_grid = dq_dphi * cadence  # (K, 12)

    w_q = xp.asarray((1.2, 1.0, 0.9) * 4, dtype=xp.float32)
    pos_cost = xp.mean(
        xp.square((q_grid - q_prev[None, :]) * w_q[None, :]), axis=-1
    )
    vel_cost = xp.mean(
        xp.square((qd_grid - qd_prev[None, :]) * w_q[None, :]), axis=-1
    )
    k_best = xp.argmin(pos_cost + (0.075 * 0.075) * vel_cost)
    phi_global = phi_grid[k_best]
    dt_arr = xp.asarray(dt_s, dtype=xp.float32)
    dphi_nom = cadence * dt_arr
    if prev_phase is None:
        phi_curr = phi_global
    else:
        prev_ph = xp.asarray(prev_phase, dtype=xp.float32)
        raw_diff = phi_global - prev_ph
        wrapped_diff = raw_diff - xp.floor(raw_diff + 0.5)
        max_corr = float(pll_bandwidth) * dphi_nom
        corr = xp.clip(float(pll_bandwidth) * wrapped_diff, -max_corr, max_corr)
        phi_locked = xp.remainder(prev_ph + corr, 1.0)
        phi_curr = xp.where(prev_ph < 0.0, phi_global, phi_locked)
    phi_next = xp.remainder(phi_curr + dphi_nom, 1.0)
    ref_next = omnidirectional_trot_reference(xp, phi_next, cmd, style)

    joint_mse = xp.mean(
        xp.square((q_next - ref_next["joint_pos"]) * w_q)
    )
    foot_mse = xp.mean(
        xp.sum(
            xp.square(feet_body_next - ref_next["foot_pos_body"]),
            axis=-1,
        )
    )
    joint_score = xp.exp(-joint_mse / (float(joint_sigma_rad) ** 2))
    foot_score = xp.exp(-foot_mse / (float(foot_sigma_m) ** 2))
    contact_score = xp.mean(
        1.0 - xp.abs(contact_next - ref_next["stance_mask"])
    )
    return {
        "matched_phase": phi_curr,
        "target_phase": phi_next,
        "joint_rmse_rad": xp.sqrt(joint_mse + 1.0e-8),
        "foot_rmse_m": xp.sqrt(foot_mse + 1.0e-8),
        "joint_score": joint_score,
        "foot_score": foot_score,
        "contact_score": contact_score,
    }
