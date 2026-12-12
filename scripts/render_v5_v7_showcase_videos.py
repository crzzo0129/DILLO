#!/usr/bin/env python3
"""Render 4 HD 1280x720 30fps closed-loop MuJoCo showcase videos for DILLO V5-V7."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
from dillo_mjx.terrain_detector_3d import LearnedTerrainEstimator, ModeSwitchStateMachine
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_ROLL_XML,
    DEFAULT_WALK_XML,
    PHYSICS_PROFILE,
    resolve_mesh_paths,
    robot_lowest_z,
    smooth_2d_binomial,
)
from scripts.rolling_handoff import effective_action
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, torso_gyro, wrap


POLICY_DIR = REPO_ROOT / "results" / "deploy_policies_v5_v7"
OUT_DIR = REPO_ROOT / "results" / "videos_v5_v7"

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold
        else ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/arial.ttf")
    )
    for c in candidates:
        if Path(c).is_file():
            f = ImageFont.truetype(c, size=size)
            _FONT_CACHE[key] = f
            return f
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def c1_rise(xx: np.ndarray, x0: float, x1: float, slope_deg: float, ramp: float = 0.40) -> np.ndarray:
    tan_t = math.tan(math.radians(abs(float(slope_deg))))
    r = min(float(ramp), 0.45 * (x1 - x0))
    s_up = np.clip((xx - x0) / r, 0.0, 1.0)
    h_up = r * (s_up**3 - 0.5 * s_up**4)
    h_mid = np.clip(xx - (x0 + r), 0.0, max(0.0, (x1 - r) - (x0 + r)))
    s_dn = np.clip((xx - (x1 - r)) / r, 0.0, 1.0)
    h_dn = r * (s_dn - s_dn**3 + 0.5 * s_dn**4)
    return tan_t * (h_up + h_mid + h_dn)


def band_1d(xx: np.ndarray, x0: float, x1: float, ramp: float = 0.30) -> np.ndarray:
    up = np.clip((xx - x0) / ramp, 0.0, 1.0)
    dn = np.clip((x1 - xx) / ramp, 0.0, 1.0)
    up = up * up * (3.0 - 2.0 * up)
    dn = dn * dn * (3.0 - 2.0 * dn)
    return up * dn


def add_visual_runway_markers(
    xml_str: str,
    samples: np.ndarray,
    cfg: RoughTerrainConfig,
    *,
    x_min: float,
    x_max: float,
    lane_half_width: float = 0.65,
    zone_gates: list[tuple[float, tuple[float, float, float, float]]] | None = None,
    centerline: bool = True,
) -> str:
    """Add zero-collision (contype=0, conaffinity=0) visual distance & centerline markers."""
    root = ET.fromstring(xml_str)
    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Brighten skybox & key light slightly for crisp HD video contrast
    sky = root.find("./asset/texture[@type='skybox']")
    if sky is not None:
        sky.set("rgb1", "0.22 0.29 0.38")
        sky.set("rgb2", "0.06 0.08 0.12")
    headlight = root.find("./visual/headlight")
    if headlight is not None:
        headlight.set("ambient", "0.28 0.28 0.30")
        headlight.set("diffuse", "0.35 0.35 0.35")

    # Colorize robot torso slightly distinct from legs for easier 3D orientation reading
    for g in root.findall(".//geom"):
        gname = g.get("name", "")
        if gname == "torso_mesh_visual":
            g.set("rgba", "0.20 0.52 0.86 1")
        elif gname.endswith("_hip_link_geom"):
            g.set("rgba", "0.92 0.58 0.16 1")
        elif gname.endswith("_visual"):
            g.set("rgba", "0.84 0.86 0.89 1")

    def hz(xv: float, yv: float) -> float:
        return float(surface_height(np, np.array([xv, yv], dtype=np.float32), samples, cfg))

    # Centerline dashed segments every 0.40 m so slope curvature is followed cleanly
    if centerline:
        xs = np.arange(x_min, x_max + 1e-6, 0.40)
        for idx, xm in enumerate(xs):
            z0 = hz(float(xm - 0.10), 0.0)
            z1 = hz(float(xm + 0.10), 0.0)
            zc = 0.5 * (z0 + z1) + 0.0025
            pitch_seg = -math.atan2(z1 - z0, 0.20)
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"vis_cl_{idx}",
                    "type": "box",
                    "pos": f"{xm:.3f} 0 {zc:.4f}",
                    "euler": f"0 {pitch_seg:.4f} 0",
                    "size": "0.11 0.012 0.0012",
                    "rgba": "0.95 0.32 0.28 0.82",
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "2",
                },
            )

    # 1-meter lateral tick markers & side rails
    m_ticks = np.arange(math.ceil(x_min), math.floor(x_max) + 1e-6, 1.0)
    for idx, xm in enumerate(m_ticks):
        for side_i, sy in enumerate((-lane_half_width, lane_half_width)):
            zm = hz(float(xm), float(sy))
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"vis_tick_{idx}_{side_i}",
                    "type": "box",
                    "pos": f"{xm:.3f} {sy:.3f} {zm + 0.003:.4f}",
                    "size": "0.018 0.08 0.002",
                    "rgba": "0.92 0.95 0.98 0.78",
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "2",
                },
            )
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"vis_post_{idx}_{side_i}",
                    "type": "cylinder",
                    "pos": f"{xm:.3f} {sy * 1.15:.3f} {zm + 0.045:.4f}",
                    "size": "0.010 0.045",
                    "rgba": "0.85 0.90 0.96 0.72",
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "2",
                },
            )

    if zone_gates:
        for g_idx, (xg, rgba) in enumerate(zone_gates):
            zg_l = hz(float(xg), -lane_half_width * 1.18)
            zg_r = hz(float(xg), lane_half_width * 1.18)
            zg_c = hz(float(xg), 0.0)
            rgba_s = f"{rgba[0]:.2f} {rgba[1]:.2f} {rgba[2]:.2f} {rgba[3]:.2f}"
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"vis_gate_line_{g_idx}",
                    "type": "box",
                    "pos": f"{xg:.3f} 0 {zg_c + 0.003:.4f}",
                    "size": f"0.022 {lane_half_width * 1.15:.3f} 0.002",
                    "rgba": rgba_s,
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "2",
                },
            )
            for s_idx, (yv, zv) in enumerate(((-lane_half_width * 1.22, zg_l), (lane_half_width * 1.22, zg_r))):
                ET.SubElement(
                    worldbody,
                    "geom",
                    {
                        "name": f"vis_gate_pillar_{g_idx}_{s_idx}",
                        "type": "cylinder",
                        "pos": f"{xg:.3f} {yv:.3f} {zv + 0.14:.4f}",
                        "size": "0.020 0.14",
                        "rgba": rgba_s,
                        "contype": "0",
                        "conaffinity": "0",
                        "group": "2",
                    },
                )
    return ET.tostring(root, encoding="unicode")


def step_policy(
    pol: Policy,
    history: np.ndarray,
    cmd: np.ndarray,
    R: np.ndarray,
    gyro: np.ndarray,
    q_joints: np.ndarray,
    last_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    history[0, 0:3] = gyro
    history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
    history[0, 6:9] = cmd
    history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    history[0, 12:24] = q_joints - pol.center
    history[0, 24:36] = effective_action(pol, last_target)
    raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
    target = pol.target(raw)
    if "target_rate_limits_rad_s" in pol.doc:
        cap = np.asarray(pol.doc["target_rate_limits_rad_s"], dtype=np.float32) * float(
            pol.doc["target_rate_limit_timestep_s"]
        )
        target = np.clip(target, last_target - cap, last_target + cap)
    return raw, target


def build_live_rolling_state(
    policies: dict[str, Policy],
    xml_path: Path,
    *,
    cruise_vx: float = 0.70,
) -> dict:
    """Physically launch from Stand -> Stand->Roll V6 -> Roll V7 on flat ground to obtain genuine rolling initial state."""
    base_xml = resolve_mesh_paths(xml_path.read_text(encoding="utf-8"), xml_path.parent)
    cfg = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=0.02, seed=101)
    samples = np.zeros(cfg.grid_size * cfg.grid_size, dtype=np.float32)
    model = mujoco.MjModel.from_xml_string(inject_heightfield(base_xml, cfg))
    model.hfield_data[:] = samples
    apply_physics_options_3d(
        model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex"))
    )
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    data = mujoco.MjData(model)
    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id

    def apply_pd(pol: Policy):
        model.actuator_gainprm[ai, 0] = pol.kps
        model.actuator_biasprm[ai, 1] = -pol.kps
        model.actuator_biasprm[ai, 2] = -pol.kds

    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[qi] = policies["walk"].center
    data.qvel[:] = 0.0
    data.ctrl[ai] = policies["walk"].center
    mujoco.mj_forward(model, data)
    data.qpos[2] += 0.0005 - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    apply_pd(policies["s2r"])
    history = cold_history()
    s2r_last_raw = np.zeros(12, dtype=np.float32)
    R0 = data.xmat[torso].reshape(3, 3)
    prev_pitch = math.atan2(float(R0[2, 0]), float(R0[2, 2]))
    rolled = 0.0
    mode = "S2R"
    last_target = policies["s2r"].center.copy()
    roll_ticks = 0

    for tick in range(180):  # up to 3.6 s warmup
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        pitch = math.atan2(float(R[2, 0]), float(R[2, 2]))
        if mode == "S2R":
            rolled += wrap(pitch - prev_pitch)
            prev_pitch = pitch
            history[0, 0:3] = gyro
            history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            history[0, 6:9] = 0.0
            history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            history[0, 12:24] = data.qpos[qi] - policies["s2r"].center
            history[0, 24:36] = s2r_last_raw
            raw = np.clip(policies["s2r"](history.reshape(-1)), -1.0, 1.0).astype(np.float32)
            s2r_last_raw = raw
            target = policies["s2r"].target(raw)
            if (
                tick >= 35
                and abs(rolled) >= 0.9 * math.pi
                and float(gyro[1]) >= 3.5
                and abs(float(R[2, 1])) <= math.sin(math.radians(18.0))
            ):
                cand_cmd = np.array([cruise_vx, 0.0, 0.0], dtype=np.float32)
                cand = history.copy()
                cand[0, 24:36] = raw
                cand[:, 6:9] = cand_cmd
                cand[:, 9:12] = [0.0, 0.0, 1.0]
                cand[:, 12:24] += policies["s2r"].center - policies["roll"].center
                targs = np.clip(
                    policies["s2r"].center + cand[:, 24:36] * policies["s2r"].scale,
                    policies["s2r"].low,
                    policies["s2r"].high,
                )
                targs[0] = target
                acts = np.zeros((20, 12), dtype=np.float32)
                mv = policies["roll"].scale != 0
                acts[:, mv] = (targs[:, mv] - policies["roll"].center[mv]) / policies["roll"].scale[mv]
                cand[:, 24:36] = np.clip(acts, -1.0, 1.0)
                history = cand
                mode = "ROLL"
                apply_pd(policies["roll"])
                pol = policies["roll"]
            else:
                pol = policies["s2r"]
        else:
            roll_ticks += 1
            pol = policies["roll"]
            axis = R[:, 1]
            axis_err = math.atan2(-float(axis[0]), float(axis[1]))
            yaw_corr = float(np.clip(-1.2 * axis_err, -0.25, 0.25))
            _, target = step_policy(
                pol,
                history,
                np.array([cruise_vx, 0.0, yaw_corr], dtype=np.float32),
                R,
                gyro,
                data.qpos[qi],
                last_target,
            )

        history = np.roll(history, 1, axis=0)
        history[0, 24:36] = effective_action(pol, target)
        last_target = target
        data.ctrl[ai] = target
        for _ in range(repeat):
            mujoco.mj_step(model, data)

        if mode == "ROLL" and roll_ticks >= 45:
            # Re-align yaw exactly to +x so straight-line drift measurement starts from exact 0 deg!
            R = data.xmat[torso].reshape(3, 3)
            psi = math.atan2(-float(R[0, 1]), float(R[1, 1]))
            c, s = math.cos(-psi), math.sin(-psi)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_aligned = Rz @ R
            quat_aligned = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat_aligned, R_aligned.reshape(-1))
            qpos_out = data.qpos.copy()
            qvel_out = data.qvel.copy()
            qpos_out[0] = 0.0
            qpos_out[1] = 0.0
            qpos_out[3:7] = quat_aligned
            qvel_out[:3] = Rz @ qvel_out[:3]
            return {
                "qpos": qpos_out,
                "qvel": qvel_out,
                "ctrl": data.ctrl.copy(),
                "history": history.copy(),
                "last_target": last_target.copy(),
            }
    raise RuntimeError("Failed to build live rolling handoff state")


MODE_BADGE_STYLES = {
    "WALK": ("行走模式  WALK V8", (34, 155, 96, 235)),
    "SETTLE_FOR_ROLL": ("对称驻留  SETTLE", (195, 138, 28, 235)),
    "STAND_TO_ROLL": ("团身起滚  STAND→ROLL V6", (224, 108, 32, 235)),
    "ROLL": ("高速滚动  ROLL V7", (32, 122, 224, 235)),
    "ROLL_BRAKE_DOWNHILL": ("下坡再生制动  ROLL V7 BRAKE", (20, 162, 184, 235)),
    "BRAKE_FOR_STAND": ("滚动减速  BRAKE→STAND", (168, 85, 224, 235)),
    "ROLL_TO_STAND": ("展开起立  ROLL→STAND V1", (214, 72, 132, 235)),
}


def draw_hud(
    pixels: np.ndarray,
    *,
    title: str,
    subtitle: str,
    mode_key: str,
    time_s: float,
    x_m: float,
    y_m: float,
    vx_m_s: float,
    cmd_vx: float,
    wz_rad_s: float,
    cmd_wz: float,
    heading_deg: float,
    extra_badge: str | None = None,
    det_info: dict | None = None,
    track_profile: tuple[np.ndarray, np.ndarray, float, float, list[tuple[float, float, str, tuple[int, int, int]]]] | None = None,
) -> np.ndarray:
    img = Image.fromarray(pixels)
    draw = ImageDraw.Draw(img, "RGBA")
    W, H = img.size

    # Top-left telemetry card with dynamic width so long titles/notes fit inside
    card_h = 188 if extra_badge else 160
    max_tw = max(
        int(draw.textlength(title, font=get_font(22, True))),
        int(draw.textlength(subtitle, font=get_font(14, False))),
        int(draw.textlength(extra_badge, font=get_font(14, True))) if extra_badge else 0,
    )
    max_card_r = (W - 330) if det_info is not None else (W - 24)
    card_r = min(max_card_r, max(540, 32 + max_tw + 22))
    draw.rounded_rectangle((18, 16, card_r, 16 + card_h), radius=12, fill=(11, 17, 28, 214), outline=(72, 98, 136, 150), width=1)
    draw.text((32, 25), title, font=get_font(22, True), fill=(248, 250, 252, 255))
    draw.text((32, 54), subtitle, font=get_font(14, False), fill=(176, 196, 222, 255))

    badge_text, badge_color = MODE_BADGE_STYLES.get(mode_key, (mode_key, (60, 90, 140, 230)))
    draw.rounded_rectangle((32, 79, 316, 109), radius=7, fill=badge_color)
    draw.text((42, 83), badge_text, font=get_font(15, True), fill=(255, 255, 255, 255))
    draw.text((330, 84), f"t = {time_s:5.2f} s", font=get_font(16, True), fill=(235, 241, 248, 255))

    draw.text(
        (32, 117),
        f"速度 vx: {vx_m_s:+5.2f} m/s (指令 {cmd_vx:+4.2f})   转向 wz: {wz_rad_s:+5.2f} (指令 {cmd_wz:+4.2f})",
        font=get_font(14, False),
        fill=(226, 234, 243, 255),
    )
    draw.text(
        (32, 141),
        f"位置 x: {x_m:+6.2f} m    横向偏移 y: {y_m:+5.2f} m    航向角 ψ: {heading_deg:+5.1f}°",
        font=get_font(14, False),
        fill=(206, 218, 232, 255),
    )
    if extra_badge:
        draw.text((32, 166), extra_badge, font=get_font(14, True), fill=(110, 236, 172, 255))

    # Top-right Stage 3B v3 discrete terrain & 3-class slope classifier panel
    if det_info is not None:
        px0, py0, px1, py1 = W - 382, 16, W - 18, 206
        draw.rounded_rectangle((px0, py0, px1, py1), radius=12, fill=(11, 17, 28, 218), outline=(72, 98, 136, 150), width=1)
        draw.text((px0 + 16, py0 + 11), "本体感觉地形与上下坡估计器 V4", font=get_font(16, True), fill=(246, 249, 252, 255))

        slope_cls = det_info.get("slope_class", "flat")
        p_rough = float(det_info.get("p_rough", 0.0))
        p_dn = float(det_info.get("p_downhill", 0.0))
        p_fl = float(det_info.get("p_flat_slope", 1.0))
        p_up = float(det_info.get("p_uphill", 0.0))

        if p_rough >= 0.76:
            cls_label, cls_col = "识别结果: 崎岖地形 ROUGH", (235, 110, 52, 240)
        elif slope_cls == "uphill":
            cls_label, cls_col = "识别结果: 上坡 UPHILL (切行走)", (230, 88, 64, 240)
        elif slope_cls == "downhill":
            cls_label, cls_col = "识别结果: 下坡 DOWNHILL (再生制动)", (24, 168, 204, 240)
        else:
            cls_label, cls_col = "识别结果: 平坦地形 FLAT (可高速滚)", (38, 166, 98, 240)
        draw.rounded_rectangle((px0 + 16, py0 + 38, px1 - 16, py0 + 64), radius=6, fill=cls_col)
        draw.text((px0 + 26, py0 + 41), cls_label, font=get_font(14, True), fill=(255, 255, 255, 255))

        bars = [
            ("P(崎岖 Rough)", p_rough, (238, 132, 54, 240)),
            ("P(上坡 Uphill)", p_up, (235, 82, 74, 240)),
            ("P(平地 Flat)", p_fl, (54, 196, 114, 240)),
            ("P(下坡 Down)", p_dn, (46, 184, 230, 240)),
        ]
        for idx, (label, prob, col) in enumerate(bars):
            by = py0 + 74 + idx * 27
            draw.text((px0 + 16, by), label, font=get_font(13, False), fill=(216, 226, 238, 255))
            bx0, bx1 = px0 + 128, px1 - 62
            draw.rounded_rectangle((bx0, by + 3, bx1, by + 17), radius=4, fill=(36, 48, 66, 220))
            fill_w = int(round((bx1 - bx0) * float(np.clip(prob, 0.0, 1.0))))
            if fill_w > 2:
                draw.rounded_rectangle((bx0, by + 3, bx0 + fill_w, by + 17), radius=4, fill=col)
            draw.text((bx1 + 8, by), f"{prob * 100:4.0f}%", font=get_font(13, True), fill=(235, 242, 250, 255))

    # Bottom elevation profile mini-map
    if track_profile is not None:
        xs_prof, zs_prof, x_min_p, x_max_p, zones = track_profile
        mx0, my0, mx1, my1 = 18, H - 96, W - 18, H - 14
        draw.rounded_rectangle((mx0, my0, mx1, my1), radius=10, fill=(11, 17, 28, 206), outline=(72, 98, 136, 140), width=1)
        px_l, px_r = mx0 + 20, mx1 - 20
        py_t, py_b = my0 + 26, my1 - 14
        z_max_p = max(float(np.max(zs_prof)), 0.12)
        z_min_p = min(float(np.min(zs_prof)), -0.02)
        z_span = max(z_max_p - z_min_p, 0.10)

        def map_pt(xv: float, zv: float) -> tuple[int, int]:
            u = (xv - x_min_p) / max(x_max_p - x_min_p, 1e-6)
            v = (zv - z_min_p) / z_span
            return int(round(px_l + u * (px_r - px_l))), int(round(py_b - v * (py_b - py_t)))

        for zx0, zx1, zlabel, zrgb in zones:
            ux0, _ = map_pt(zx0, 0.0)
            ux1, _ = map_pt(zx1, 0.0)
            draw.rectangle((ux0, my0 + 4, ux1, my1 - 4), fill=(zrgb[0], zrgb[1], zrgb[2], 34))
            draw.text(((ux0 + ux1) // 2 - 28, my0 + 5), zlabel, font=get_font(12, True), fill=(zrgb[0], zrgb[1], zrgb[2], 235))

        pts = [map_pt(float(xv), float(zv)) for xv, zv in zip(xs_prof, zs_prof)]
        if len(pts) >= 2:
            draw.line(pts, fill=(185, 212, 245, 230), width=3)

        # Current robot dot on profile
        z_here = float(np.interp(x_m, xs_prof, zs_prof))
        rx, ry = map_pt(float(np.clip(x_m, x_min_p, x_max_p)), z_here)
        _, dot_col = MODE_BADGE_STYLES.get(mode_key, ("", (80, 180, 255, 255)))
        draw.ellipse((rx - 7, ry - 7, rx + 7, ry + 7), fill=(dot_col[0], dot_col[1], dot_col[2], 255), outline=(255, 255, 255, 255), width=2)

    return np.asarray(img)


class VideoRecorder:
    def __init__(self, model: mujoco.MjModel, out_path: Path | None, *, width: int = 1280, height: int = 720, fps: int = 30):
        self.enabled = out_path is not None
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = fps
        self.frames_written = 0
        self.preview_frame: np.ndarray | None = None
        if self.enabled:
            assert out_path is not None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
            model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
            self.renderer = mujoco.Renderer(model, height=height, width=width)
            self.camera = mujoco.MjvCamera()
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.scene_option = mujoco.MjvOption()
            self.writer = imageio.get_writer(
                out_path,
                fps=fps,
                codec="libx264",
                quality=8,
                pixelformat="yuv420p",
                macro_block_size=16,
                ffmpeg_params=["-movflags", "+faststart"],
            )
            self.look = None
        else:
            self.renderer = None
            self.camera = None
            self.scene_option = None
            self.writer = None
            self.look = None

    def capture(
        self,
        data: mujoco.MjData,
        *,
        cam_dist: float,
        cam_azimuth: float,
        cam_elevation: float,
        look_target: np.ndarray,
        hud_kwargs: dict,
        preview_time_s: float = 5.0,
    ) -> None:
        if not self.enabled:
            return
        if self.look is None:
            self.look = look_target.astype(np.float64).copy()
        else:
            self.look = 0.86 * self.look + 0.14 * look_target.astype(np.float64)
        self.camera.lookat[:] = self.look
        self.camera.distance = cam_dist
        self.camera.azimuth = cam_azimuth
        self.camera.elevation = cam_elevation
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.scene_option)
        raw_px = self.renderer.render()
        framed = draw_hud(raw_px, **hud_kwargs)
        self.writer.append_data(framed)
        self.frames_written += 1
        if self.preview_frame is None and float(data.time) >= preview_time_s:
            self.preview_frame = framed.copy()

    def close(self) -> np.ndarray | None:
        if not self.enabled:
            return None
        self.writer.close()
        self.renderer.close()
        return self.preview_frame


def run_video_0_walk_v5_vs_v6_split(
    pol_v5: Policy,
    pol_v6: Policy,
    *,
    dry_run: bool = False,
) -> tuple[dict, np.ndarray | None]:
    """Video 0: Split-screen pure open-loop straight comparison (cmd=[0.40, 0, 0], wz_cmd=0) Walk V5 vs Walk V6."""
    base_xml = resolve_mesh_paths(DEFAULT_WALK_XML.read_text(encoding="utf-8"), DEFAULT_WALK_XML.parent)
    base_xml = limit_collision_hulls(base_xml, 256)
    cfg = RoughTerrainConfig(half_size_m=8.0, grid_size=161, max_height_m=0.02, seed=710)
    samples = np.zeros(cfg.grid_size * cfg.grid_size, dtype=np.float32)
    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(
        xml_h,
        samples,
        cfg,
        x_min=-1.0,
        x_max=6.5,
        lane_half_width=0.65,
        centerline=True,
    )

    def make_sim(pol: Policy):
        m = mujoco.MjModel.from_xml_string(xml_h)
        m.hfield_data[:] = samples
        apply_physics_options_3d(m, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2")))
        m.dof_damping[:6] = 0.0
        disable_rollingquad_self_collision_3d(m)
        d = mujoco.MjData(m)
        jnts = np.array([m.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
        q_idx = m.jnt_qposadr[jnts]
        a_idx = np.array([m.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
        t_id = m.body("torso").id
        m.actuator_gainprm[a_idx, 0] = pol.kps
        m.actuator_biasprm[a_idx, 1] = -pol.kps
        m.actuator_biasprm[a_idx, 2] = -pol.kds
        mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
        d.qpos[0] = 0.0
        d.qpos[1] = 0.0
        d.qpos[q_idx] = pol.center
        d.qvel[:] = 0.0
        d.ctrl[a_idx] = pol.center
        mujoco.mj_forward(m, d)
        d.qpos[2] += 0.0005 - robot_lowest_z(m, d)
        mujoco.mj_forward(m, d)
        return m, d, q_idx, a_idx, t_id

    m5, d5, q5, a5, t5 = make_sim(pol_v5)
    m6, d6, q6, a6, t6 = make_sim(pol_v6)

    out_path = None if dry_run else OUT_DIR / "00_walk_v5_vs_v6_openloop_straight.mp4"
    panel_w, panel_h = 640, 720
    if not dry_run:
        assert out_path is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for m in (m5, m6):
            m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), panel_w)
            m.vis.global_.offheight = max(int(m.vis.global_.offheight), panel_h)
        ren5 = mujoco.Renderer(m5, height=panel_h, width=panel_w)
        ren6 = mujoco.Renderer(m6, height=panel_h, width=panel_w)
        cam5 = mujoco.MjvCamera()
        cam6 = mujoco.MjvCamera()
        cam5.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam6.type = mujoco.mjtCamera.mjCAMERA_FREE
        opt = mujoco.MjvOption()
        writer = imageio.get_writer(
            out_path,
            fps=30,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=16,
            ffmpeg_params=["-movflags", "+faststart"],
        )
    else:
        ren5 = ren6 = cam5 = cam6 = opt = writer = None

    hist5 = cold_history()
    hist6 = cold_history()
    last5 = np.zeros(12, dtype=np.float32)
    last6 = np.zeros(12, dtype=np.float32)
    cmd = np.array([0.40, 0.0, 0.0], dtype=np.float32)
    duration_s = 9.2
    repeat = max(1, round(CONTROL_DT_S / float(m6.opt.timestep)))
    next_frame_t = 0.0
    frame_dt = 1.0 / 30.0
    frames_written = 0
    preview_frame: np.ndarray | None = None
    look5 = None
    look6 = None

    f_title = get_font(20, bold=True)
    f_sub = get_font(13, bold=False)
    f_tag = get_font(15, bold=True)
    f_val = get_font(15, bold=True)
    f_small = get_font(12, bold=False)

    for _ in range(int(round(duration_s / CONTROL_DT_S))):
        for pol, m, d, qi, ai, tid, hist, last in (
            (pol_v5, m5, d5, q5, a5, t5, hist5, last5),
            (pol_v6, m6, d6, q6, a6, t6, hist6, last6),
        ):
            R = d.xmat[tid].reshape(3, 3)
            gyro = torso_gyro(m, d, tid)
            frame = np.zeros(36, dtype=np.float32)
            frame[0:3] = gyro
            frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            frame[6:9] = cmd
            frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            frame[12:24] = d.qpos[qi] - pol.center
            frame[24:36] = last
            hist[:] = np.roll(hist, 1, axis=0)
            hist[0] = frame
            raw = np.clip(pol(hist.reshape(-1)), -1.0, 1.0).astype(np.float32)
            d.ctrl[ai] = pol.target(raw)
            last[:] = raw

        for _ in range(repeat):
            mujoco.mj_step(m5, d5)
            mujoco.mj_step(m6, d6)
            while d6.time + 1e-9 >= next_frame_t and next_frame_t <= duration_s + 1e-6:
                if not dry_run:
                    t_cur = float(d6.time)
                    # Gentle azimuth sweep from rear-3/4 (154 deg) to side-3/4 (132 deg) so both L/R legs & red y=0 line are clear
                    az = 154.0 - 20.0 * min(1.0, t_cur / 7.5)
                    tgt5 = np.array([float(d5.qpos[0]) + 0.10, float(d5.qpos[1]) * 0.55, float(d5.qpos[2]) + 0.02])
                    tgt6 = np.array([float(d6.qpos[0]) + 0.10, float(d6.qpos[1]) * 0.55, float(d6.qpos[2]) + 0.02])
                    look5 = tgt5.copy() if look5 is None else (0.86 * look5 + 0.14 * tgt5)
                    look6 = tgt6.copy() if look6 is None else (0.86 * look6 + 0.14 * tgt6)
                    for cam, ren, d_i, lk in ((cam5, ren5, d5, look5), (cam6, ren6, d6, look6)):
                        cam.lookat[:] = lk
                        cam.distance = 1.16
                        cam.azimuth = az
                        cam.elevation = -21.0
                        ren.update_scene(d_i, camera=cam, scene_option=opt)
                    px5 = ren5.render()
                    px6 = ren6.render()
                    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
                    canvas[:, :640] = px5
                    canvas[:, 640:] = px6

                    img = Image.fromarray(canvas).convert("RGBA")
                    ov = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
                    dr = ImageDraw.Draw(ov)

                    # Top header bar
                    dr.rounded_rectangle((14, 10, 1266, 74), radius=12, fill=(10, 16, 26, 214), outline=(72, 104, 148, 170), width=1)
                    dr.text(
                        (28, 16),
                        "纯开环平地直行步态对比 (cmd = [0.40, 0.0, 0.0] m/s，wz_cmd = 0 零方向修正)",
                        font=f_title,
                        fill=(244, 248, 255, 255),
                    )
                    dr.text(
                        (28, 46),
                        f"同一完整 CAD 模型 (rollingquad.xml) · 红色虚线为 y = 0 跑道中心线 · t = {t_cur:4.1f} s",
                        font=f_sub,
                        fill=(172, 194, 224, 240),
                    )
                    # Center divider
                    dr.line((640, 78, 640, 720), fill=(220, 232, 248, 160), width=2)

                    for side_x, label, badge_rgb, d_i, t_i, q_i, note_str in (
                        (
                            18,
                            "旧 Walk V5 — Z2对称破缺 (高低腿 + 严重偏航)",
                            (224, 78, 72),
                            d5,
                            t5,
                            q5,
                            "FL/RR直膝(0.67) vs FR/RL屈膝(1.57)，单侧斜倾持续右偏",
                        ),
                        (
                            656,
                            "新 Walk V6 — 左右半周期同源对称 (自然直行)",
                            (52, 196, 124),
                            d6,
                            t6,
                            q6,
                            "四腿均值差 2.2°，半周期相关 r=+0.98，紧贴 y=0",
                        ),
                    ):
                        R_i = d_i.xmat[t_i].reshape(3, 3)
                        vb_i = float((R_i.T @ d_i.qvel[:3])[0])
                        hdg_i = math.degrees(math.atan2(float(R_i[1, 0]), float(R_i[0, 0])))
                        x_i = float(d_i.qpos[0])
                        y_i = float(d_i.qpos[1])
                        qv = d_i.qpos[q_i]

                        # Panel badge top
                        dr.rounded_rectangle(
                            (side_x, 84, side_x + 606, 120),
                            radius=9,
                            fill=(badge_rgb[0], badge_rgb[1], badge_rgb[2], 215),
                        )
                        dr.text((side_x + 14, 91), label, font=f_tag, fill=(255, 255, 255, 255))

                        # Bottom telemetry card
                        dr.rounded_rectangle(
                            (side_x, 594, side_x + 606, 706),
                            radius=11,
                            fill=(10, 16, 26, 216),
                            outline=(badge_rgb[0], badge_rgb[1], badge_rgb[2], 185),
                            width=2,
                        )
                        dr.text(
                            (side_x + 14, 604),
                            f"速度 vx = {vb_i:+4.2f} m/s   |   航向偏角 ψ = {hdg_i:+5.1f}°   |   横向偏离 y = {y_i:+5.2f} m (x={x_i:4.2f}m)",
                            font=f_val,
                            fill=(244, 248, 255, 255),
                        )
                        dr.text(
                            (side_x + 14, 634),
                            f"实时膝关节角(rad):  FL={qv[2]:4.2f}  FR={qv[5]:4.2f}   |   RL={qv[8]:4.2f}  RR={qv[11]:4.2f}",
                            font=f_sub,
                            fill=(196, 218, 246, 245),
                        )
                        dr.text(
                            (side_x + 14, 660),
                            f"实时外展角(rad):    FL={qv[0]:+5.2f}  FR={qv[3]:+5.2f}   |   {note_str}",
                            font=f_small,
                            fill=(172, 232, 198, 245) if side_x > 400 else (252, 186, 180, 245),
                        )

                    framed = np.asarray(Image.alpha_composite(img, ov).convert("RGB"), dtype=np.uint8)
                    writer.append_data(framed)
                    frames_written += 1
                    if preview_frame is None and t_cur >= 6.4:
                        preview_frame = framed.copy()
                next_frame_t += frame_dt

    if not dry_run:
        writer.close()
        ren5.close()
        ren6.close()

    R5_end = d5.xmat[t5].reshape(3, 3)
    R6_end = d6.xmat[t6].reshape(3, 3)
    summary = {
        "video": str(out_path) if out_path else "dry_run",
        "v5_end_x_m": round(float(d5.qpos[0]), 3),
        "v5_end_y_m": round(float(d5.qpos[1]), 3),
        "v5_end_heading_deg": round(math.degrees(math.atan2(float(R5_end[1, 0]), float(R5_end[0, 0]))), 2),
        "v6_end_x_m": round(float(d6.qpos[0]), 3),
        "v6_end_y_m": round(float(d6.qpos[1]), 3),
        "v6_end_heading_deg": round(math.degrees(math.atan2(float(R6_end[1, 0]), float(R6_end[0, 0]))), 2),
        "frames": frames_written,
    }
    return summary, preview_frame


def run_video_1_walk(policies: dict[str, Policy], *, dry_run: bool = False) -> tuple[dict, np.ndarray | None]:
    """Video 1: Walk V6 pure open-loop flat straight, symmetric S-turn steering, 35mm rough & +8deg uphill."""
    pol = policies["walk"]
    base_xml = resolve_mesh_paths(DEFAULT_WALK_XML.read_text(encoding="utf-8"), DEFAULT_WALK_XML.parent)
    base_xml = limit_collision_hulls(base_xml, 256)

    cfg_base = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=0.05, seed=711)
    axis = np.linspace(-cfg_base.half_size_m, cfg_base.half_size_m, cfg_base.grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    rng = np.random.default_rng(711)
    noise = smooth_2d_binomial(rng.uniform(0.0, 1.0, size=(cfg_base.grid_size, cfg_base.grid_size)).astype(np.float32), passes=1)
    norm = (noise - float(np.min(noise))) / max(float(np.max(noise) - np.min(noise)), 1e-6)
    edge = np.clip((cfg_base.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / 0.50, 0.0, 1.0)
    edge = edge * edge * (3.0 - 2.0 * edge)

    # Extended Flat [-6.6, -1.0] -> 35mm Rough [-1.0, +0.7] -> +8deg Uphill [+0.8, +3.0] -> Summit Plateau [+3.0, +4.8]
    z_m = (norm * band_1d(xx, -1.0, 0.7, ramp=0.22) * 0.035 + c1_rise(xx, 0.8, 3.0, 8.0, ramp=0.30)) * edge
    max_z = max(float(np.max(z_m)), 0.02)
    samples = np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1)
    cfg = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=max_z, seed=711)

    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(
        xml_h,
        samples,
        cfg,
        x_min=-6.8,
        x_max=4.8,
        zone_gates=[
            (-1.0, (0.95, 0.55, 0.20, 0.85)),
            (0.8, (0.92, 0.32, 0.28, 0.85)),
            (3.0, (0.28, 0.85, 0.52, 0.85)),
        ],
    )
    model = mujoco.MjModel.from_xml_string(xml_h)
    model.hfield_data[:] = samples
    apply_physics_options_3d(model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2")))
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    data = mujoco.MjData(model)

    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id
    model.actuator_gainprm[ai, 0] = pol.kps
    model.actuator_biasprm[ai, 1] = -pol.kps
    model.actuator_biasprm[ai, 2] = -pol.kds

    start_x = -6.2
    spawn_h = float(surface_height(np, np.array([start_x, 0.0], dtype=np.float32), samples, cfg))
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[0] = start_x
    data.qpos[1] = 0.0
    data.qpos[qi] = pol.center
    data.qvel[:] = 0.0
    data.ctrl[ai] = pol.center
    mujoco.mj_forward(model, data)
    data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    xs_prof = np.linspace(-6.5, 4.6, 180)
    zs_prof = np.array([float(surface_height(np, np.array([xv, 0.0], dtype=np.float32), samples, cfg)) for xv in xs_prof])
    zones = [
        (-6.5, -3.4, "纯开环平地直行 (wz=0)", (62, 198, 128)),
        (-3.4, -1.0, "全向 S 弯转向", (162, 124, 246)),
        (-1.0, 0.8, "35mm 崎岖地形", (238, 146, 62)),
        (0.8, 3.0, "+8° 陡坡攀爬", (235, 92, 84)),
        (3.0, 4.6, "坡顶静止稳立", (96, 186, 245)),
    ]

    out_path = None if dry_run else OUT_DIR / "01_walk_v6_gait_and_rough_slope.mp4"
    rec = VideoRecorder(model, out_path)

    history = cold_history()
    last_action = np.zeros(12, dtype=np.float32)
    duration_s = 25.0
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    next_frame_t = 0.0
    frame_dt = 1.0 / 30.0
    survived = True
    vx_hist = []
    openloop_end_hdg_deg = 0.0
    openloop_end_y_m = 0.0
    sturn_t0: float | None = None

    for tick in range(int(round(duration_s / CONTROL_DT_S))):
        t_now = float(data.time)
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        x = float(data.qpos[0])
        y = float(data.qpos[1])
        hdg = math.atan2(float(R[1, 0]), float(R[0, 0]))

        if sturn_t0 is None and x >= -3.4:
            sturn_t0 = t_now

        if sturn_t0 is None:
            # 100% PURE OPEN-LOOP straight command (wz_cmd = 0.0)! Zero yaw steering feedback!
            cmd = np.array([0.40, 0.0, 0.0], dtype=np.float32)
            openloop_end_hdg_deg = math.degrees(hdg)
            openloop_end_y_m = y
            stage_note = f"阶段 1/4: 纯开环平地直行 (cmd=[0.40, 0, 0]，wz_cmd=0，航向 {math.degrees(hdg):+4.1f}°)"
        elif (t_now - sturn_t0) < 1.35 and x < -1.3:
            cmd = np.array([0.38, 0.0, 0.60], dtype=np.float32)
            stage_note = "阶段 2/4: 全向对称机动 — 左转 (+0.60 rad/s)"
        elif (t_now - sturn_t0) < 2.80 and x < -1.1:
            cmd = np.array([0.38, 0.0, -0.60], dtype=np.float32)
            stage_note = "阶段 2/4: 全向对称机动 — 右转 (-0.60 rad/s)"
        elif x < 3.10 and t_now < 23.2:
            des_hdg = float(np.clip(-0.45 * y, -0.45, 0.45))
            wz_c = float(np.clip(-1.0 * wrap(hdg - des_hdg), -0.40, 0.40))
            vx_c = 0.40 if x < 0.75 else 0.38
            cmd = np.array([vx_c, 0.0, wz_c], dtype=np.float32)
            stage_note = "阶段 3/4: 跨越 35mm 崎岖凹凸带 (1.9Hz 对称小跑)" if x < 0.78 else "阶段 4/4: +8° 连续陡坡对称攀爬"
        else:
            cmd = np.zeros(3, dtype=np.float32)
            stage_note = "登上坡顶: 四足对称静止稳立驻留 (cmd = 0.0 m/s, 零抖动)"

        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = cmd
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - pol.center
        frame[24:36] = last_action
        history = np.roll(history, 1, axis=0)
        history[0] = frame
        raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
        data.ctrl[ai] = pol.target(raw)
        last_action = raw

        for _ in range(repeat):
            mujoco.mj_step(model, data)
            while data.time + 1e-9 >= next_frame_t and next_frame_t <= duration_s + 1e-6:
                R_f = data.xmat[torso].reshape(3, 3)
                gyro_f = torso_gyro(model, data, torso)
                v_b = R_f.T @ data.qvel[:3]
                w_w = R_f @ gyro_f
                hdg_f = math.degrees(math.atan2(float(R_f[1, 0]), float(R_f[0, 0])))
                rec.capture(
                    data,
                    cam_dist=1.16,
                    cam_azimuth=136.0 if float(data.qpos[0]) < -3.3 else 128.0,
                    cam_elevation=-18.0,
                    look_target=np.array([float(data.qpos[0]) + 0.12, float(data.qpos[1]) * 0.75, float(data.qpos[2]) + 0.02]),
                    hud_kwargs={
                        "title": "Walk V6 四足行走策略 — 纯开环直行 / 全向对称转向 / 崎岖与+8°爬坡",
                        "subtitle": "恢复四腿左右半周期同源相似性 (膝波形相关 r=+0.98，均值差 2.2°)，消除 Z2 对称破缺偏航",
                        "mode_key": "WALK",
                        "time_s": float(data.time),
                        "x_m": float(data.qpos[0]),
                        "y_m": float(data.qpos[1]),
                        "vx_m_s": float(v_b[0]),
                        "cmd_vx": float(cmd[0]),
                        "wz_rad_s": float(w_w[2]),
                        "cmd_wz": float(cmd[2]),
                        "heading_deg": hdg_f,
                        "extra_badge": stage_note,
                        "track_profile": (xs_prof, zs_prof, -6.5, 4.6, zones),
                    },
                    preview_time_s=4.2,
                )
                next_frame_t += frame_dt

        R = data.xmat[torso].reshape(3, 3)
        z_g = float(surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg))
        if float(data.qpos[2]) - z_g < 0.08 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.05:
            survived = False
            break
        vx_hist.append(float((R.T @ data.qvel[:3])[0]))

    preview = rec.close()
    summary = {
        "video": str(out_path) if out_path else "dry_run",
        "survived": survived,
        "openloop_2p8m_heading_deg": round(openloop_end_hdg_deg, 2),
        "openloop_2p8m_y_m": round(openloop_end_y_m, 3),
        "final_x_m": round(float(data.qpos[0]), 3),
        "final_y_m": round(float(data.qpos[1]), 3),
        "final_z_m": round(float(data.qpos[2]), 3),
        "peak_vx_m_s": round(float(np.max(vx_hist)), 3) if vx_hist else 0.0,
        "frames": rec.frames_written,
    }
    return summary, preview


def run_video_2_roll(policies: dict[str, Policy], live_roll: dict, *, dry_run: bool = False) -> tuple[dict, np.ndarray | None]:
    """Video 2: Roll V7 1.20 m/s open-loop high-speed straight, +-0.35 rad/s S-curve steering, and -6deg downhill braking."""
    pol = policies["roll"]
    base_xml = resolve_mesh_paths(DEFAULT_ROLL_XML.read_text(encoding="utf-8"), DEFAULT_ROLL_XML.parent)

    cfg_base = RoughTerrainConfig(half_size_m=14.0, grid_size=281, max_height_m=0.05, seed=802)
    axis = np.linspace(-cfg_base.half_size_m, cfg_base.half_size_m, cfg_base.grid_size, dtype=np.float32)
    xx, _ = np.meshgrid(axis, axis, indexing="xy")
    # Elevated flat runway (z = 0.65m) for x < 3.5m -> -6deg downhill ramp [3.5, 9.5m] -> flat bottom [9.5, 13.5m]
    drop = c1_rise(xx, 3.5, 9.5, 6.0, ramp=0.45)
    max_drop = float(np.max(drop))
    z_m = np.clip(max_drop - drop, 0.0, max_drop)
    max_z = max(float(np.max(z_m)), 0.05)
    samples = np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1)
    cfg = RoughTerrainConfig(half_size_m=14.0, grid_size=281, max_height_m=max_z, seed=802)

    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(
        xml_h,
        samples,
        cfg,
        x_min=-11.5,
        x_max=12.5,
        lane_half_width=0.85,
        zone_gates=[
            (-4.2, (0.28, 0.72, 0.96, 0.85)),
            (3.5, (0.15, 0.82, 0.88, 0.88)),
        ],
    )
    model = mujoco.MjModel.from_xml_string(xml_h)
    model.hfield_data[:] = samples
    apply_physics_options_3d(
        model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex"))
    )
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    data = mujoco.MjData(model)

    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id
    model.actuator_gainprm[ai, 0] = pol.kps
    model.actuator_biasprm[ai, 1] = -pol.kps
    model.actuator_biasprm[ai, 2] = -pol.kds

    start_x = -9.6
    data.qpos[:] = live_roll["qpos"]
    data.qvel[:] = live_roll["qvel"]
    data.ctrl[:] = live_roll["ctrl"]
    history = live_roll["history"].copy()
    last_target = live_roll["last_target"].copy()
    data.qpos[0] = start_x
    data.qpos[1] = 0.0
    spawn_h = float(surface_height(np, np.array([start_x, 0.0], dtype=np.float32), samples, cfg))
    mujoco.mj_forward(model, data)
    data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    xs_prof = np.linspace(-10.0, 12.0, 180)
    zs_prof = np.array([float(surface_height(np, np.array([xv, 0.0], dtype=np.float32), samples, cfg)) for xv in xs_prof])
    zones = [
        (-10.0, -4.2, "1.20m/s 极速直行 (零方向修正)", (64, 168, 255)),
        (-4.2, 3.5, "±0.35 rad/s 对称 S 弯转向", (176, 122, 248)),
        (3.5, 12.0, "-6° 长下坡再生制动 (0.45m/s)", (42, 208, 224)),
    ]

    out_path = None if dry_run else OUT_DIR / "02_roll_v7_highspeed_steer_and_downhill.mp4"
    rec = VideoRecorder(model, out_path)

    duration_s = 23.5
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    next_frame_t = 0.0
    frame_dt = 1.0 / 30.0
    survived = True
    prev_xy = np.array([float(data.qpos[0]), float(data.qpos[1])], dtype=np.float64)
    highspeed_vx = []
    highspeed_end_hdg = 0.0
    downhill_vx = []
    left_wz = []
    right_wz = []
    R_prev = data.xmat[torso].reshape(3, 3)
    psi_prev = math.atan2(-float(R_prev[0, 1]), float(R_prev[1, 1]))
    sturn_t0: float | None = None

    for tick in range(int(round(duration_s / CONTROL_DT_S))):
        t_now = float(data.time)
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        x = float(data.qpos[0])
        y = float(data.qpos[1])
        psi = math.atan2(-float(R[0, 1]), float(R[1, 1]))
        mode_key = "ROLL"

        if sturn_t0 is None and x >= -4.2:
            sturn_t0 = t_now

        if sturn_t0 is None:
            # Pure open-loop wz_cmd = 0.0 at 1.20 m/s! Demonstrates true zero-drift straight rolling!
            cmd = np.array([1.20, 0.0, 0.0], dtype=np.float32)
            stage_note = f"阶段 1/3: 1.20 m/s 开环极速直行 (wz_cmd=0，实测航向仅 {math.degrees(psi):+4.1f}°)"
        elif (t_now - sturn_t0) < 1.8 and x < 3.2:
            cmd = np.array([0.68, 0.0, 0.35], dtype=np.float32)
            stage_note = "阶段 2/3: 对称 S 弯 — 左满舵转向 (+0.35 rad/s)"
        elif (t_now - sturn_t0) < 3.8 and x < 3.2:
            cmd = np.array([0.68, 0.0, -0.35], dtype=np.float32)
            stage_note = "阶段 2/3: 对称 S 弯 — 右满舵转向 (-0.35 rad/s，不掉速)"
        elif x < 3.5:
            des_psi = float(np.clip(-0.35 * y, -0.35, 0.35))
            wz_align = float(np.clip(-1.3 * wrap(psi - des_psi), -0.35, 0.35))
            cmd = np.array([0.78, 0.0, wz_align], dtype=np.float32)
            stage_note = "阶段 2/3: 回正对准中心线，准备驶入 -6° 长下坡"
        elif x < 9.5:
            mode_key = "ROLL_BRAKE_DOWNHILL"
            des_psi = float(np.clip(-0.25 * y, -0.30, 0.30))
            wz_align = float(np.clip(-1.0 * wrap(psi - des_psi), -0.30, 0.30))
            cmd = np.array([0.45, 0.0, wz_align], dtype=np.float32)
            stage_note = "阶段 3/3: -6° 长下坡再生制动 (指令 0.45 m/s，受控不飞车)"
        else:
            des_psi = float(np.clip(-0.25 * y, -0.30, 0.30))
            wz_align = float(np.clip(-1.0 * wrap(psi - des_psi), -0.30, 0.30))
            cmd = np.array([1.08, 0.0, wz_align], dtype=np.float32)
            stage_note = "驶出坡底: 恢复 1.08 m/s 高速巡航冲线"

        _, target = step_policy(pol, history, cmd, R, gyro, data.qpos[qi], last_target)
        history = np.roll(history, 1, axis=0)
        history[0, 24:36] = effective_action(pol, target)
        last_target = target
        data.ctrl[ai] = target

        for _ in range(repeat):
            mujoco.mj_step(model, data)
            while data.time + 1e-9 >= next_frame_t and next_frame_t <= duration_s + 1e-6:
                R_f = data.xmat[torso].reshape(3, 3)
                psi_f = math.atan2(-float(R_f[0, 1]), float(R_f[1, 1]))
                v_planar = float(np.linalg.norm(data.qvel[:2]))
                gyro_f = torso_gyro(model, data, torso)
                w_w = R_f @ gyro_f
                rec.capture(
                    data,
                    cam_dist=1.35,
                    cam_azimuth=140.0 if float(data.qpos[0]) < 3.2 else 124.0,
                    cam_elevation=-18.0,
                    look_target=np.array([float(data.qpos[0]) + 0.18, float(data.qpos[1]) * 0.80, float(data.qpos[2]) + 0.04]),
                    hud_kwargs={
                        "title": "Roll V7 全速域滚动策略 — 1.20m/s极速直行 / S弯对称转向 / -6°下坡制动",
                        "subtitle": "12自由度全速域 (0.38–1.20 m/s)，直行漂移降低 15倍，左右对称外展转向",
                        "mode_key": mode_key,
                        "time_s": float(data.time),
                        "x_m": float(data.qpos[0]),
                        "y_m": float(data.qpos[1]),
                        "vx_m_s": v_planar,
                        "cmd_vx": float(cmd[0]),
                        "wz_rad_s": float(w_w[2]),
                        "cmd_wz": float(cmd[2]),
                        "heading_deg": math.degrees(psi_f),
                        "extra_badge": stage_note,
                        "track_profile": (xs_prof, zs_prof, -10.0, 12.0, zones),
                    },
                    preview_time_s=3.5,
                )
                next_frame_t += frame_dt

        R = data.xmat[torso].reshape(3, 3)
        psi_now = math.atan2(-float(R[0, 1]), float(R[1, 1]))
        wz_step = wrap(psi_now - psi_prev) / CONTROL_DT_S
        psi_prev = psi_now
        xy_now = np.array([float(data.qpos[0]), float(data.qpos[1])], dtype=np.float64)
        spd = float(np.linalg.norm(xy_now - prev_xy) / CONTROL_DT_S)
        prev_xy = xy_now

        if sturn_t0 is None and float(data.qpos[0]) > -9.5:
            highspeed_vx.append(spd)
            highspeed_end_hdg = math.degrees(psi_now)
        elif sturn_t0 is not None and 0.2 < (t_now - sturn_t0) < 1.7:
            left_wz.append(wz_step)
        elif sturn_t0 is not None and 2.1 < (t_now - sturn_t0) < 3.7:
            right_wz.append(wz_step)
        elif 4.5 < float(data.qpos[0]) < 9.0:
            downhill_vx.append(spd)

        z_g = float(surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg))
        axis_tilt = math.asin(float(np.clip(abs(R[2, 1]), 0.0, 1.0)))
        if float(data.qpos[2]) - z_g < 0.05 or axis_tilt > 0.70:
            survived = False
            break
        if float(data.qpos[0]) >= 11.8:
            break

    preview = rec.close()
    summary = {
        "video": str(out_path) if out_path else "dry_run",
        "survived": survived,
        "final_x_m": round(float(data.qpos[0]), 3),
        "highspeed_mean_vx_m_s": round(float(np.mean(highspeed_vx)), 3) if highspeed_vx else 0.0,
        "highspeed_peak_vx_m_s": round(float(np.max(highspeed_vx)), 3) if highspeed_vx else 0.0,
        "highspeed_openloop_end_heading_deg": round(highspeed_end_hdg, 2),
        "left_turn_mean_wz_rad_s": round(float(np.mean(left_wz)), 3) if left_wz else 0.0,
        "right_turn_mean_wz_rad_s": round(float(np.mean(right_wz)), 3) if right_wz else 0.0,
        "downhill_brake_mean_vx_m_s": round(float(np.mean(downhill_vx)), 3) if downhill_vx else 0.0,
        "frames": rec.frames_written,
    }
    return summary, preview


def run_video_3_transitions(policies: dict[str, Policy], *, dry_run: bool = False) -> tuple[dict, np.ndarray | None]:
    """Video 3: Walk V5 -> Settle -> Stand->Roll V6 (zero heading shift!) -> Roll V7 -> Roll->Stand V1 -> Walk V5."""
    base_xml = resolve_mesh_paths(DEFAULT_ROLL_XML.read_text(encoding="utf-8"), DEFAULT_ROLL_XML.parent)
    cfg = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=0.02, seed=903)
    samples = np.zeros(cfg.grid_size * cfg.grid_size, dtype=np.float32)
    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(xml_h, samples, cfg, x_min=-5.5, x_max=6.5, lane_half_width=0.55)

    model = mujoco.MjModel.from_xml_string(xml_h)
    model.hfield_data[:] = samples
    apply_physics_options_3d(
        model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex"))
    )
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    data = mujoco.MjData(model)

    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    vi = model.jnt_dofadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id

    def apply_pd(pol: Policy):
        model.actuator_gainprm[ai, 0] = pol.kps
        model.actuator_biasprm[ai, 1] = -pol.kps
        model.actuator_biasprm[ai, 2] = -pol.kds

    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[0] = -4.5
    data.qpos[1] = 0.0
    data.qpos[qi] = policies["walk"].center
    data.qvel[:] = 0.0
    data.ctrl[ai] = policies["walk"].center
    mujoco.mj_forward(model, data)
    data.qpos[2] += 0.0005 - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    apply_pd(policies["walk"])
    history = cold_history()
    last_target = policies["walk"].center.copy()
    mode = "WALK"
    events = []
    s2r_ticks = 0
    s2r_last_raw = np.zeros(12, dtype=np.float32)
    rolled = 0.0
    prev_pitch = 0.0
    hdg_before_s2r_deg = 0.0
    s2r_delta_psi_deg: float | None = None
    r2s_active = False
    r2s_stable_s = 0.0
    r2s_active_s = 0.0
    cycle_phase = 0  # 0: initial walk, 1: settle, 2: s2r, 3: roll, 4: brake, 5: r2s, 6: post-walk

    out_path = None if dry_run else OUT_DIR / "03_bimodal_transitions_walk_v8_s2r_v6_roll_v7_r2s_v1.mp4"
    rec = VideoRecorder(model, out_path)

    duration_s = 13.0
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    next_frame_t = 0.0
    frame_dt = 1.0 / 30.0
    survived = True

    for tick in range(int(round(duration_s / CONTROL_DT_S))):
        t_now = float(data.time)
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        pitch = math.atan2(float(R[2, 0]), float(R[2, 2]))
        x = float(data.qpos[0])
        y = float(data.qpos[1])

        if cycle_phase == 0 and t_now >= 2.8:
            cycle_phase = 1
            mode = "SETTLE_FOR_ROLL"
            settle_start_t = t_now
            events.append({"t": round(t_now, 2), "x": round(x, 2), "event": "WALK->SETTLE"})
        elif cycle_phase == 1:
            q_curr = np.asarray(data.qpos[qi], dtype=np.float32)
            lr_asym = float(np.max(np.abs(q_curr[[0, 1, 2, 6, 7, 8]] - q_curr[[3, 4, 5, 9, 10, 11]])))
            v_b = float(R[0, 0] * data.qvel[0] + R[1, 0] * data.qvel[1])
            if (t_now - settle_start_t >= 0.30 and abs(v_b) <= 0.10 and lr_asym <= 0.14) or (t_now - settle_start_t >= 0.65):
                cycle_phase = 2
                mode = "STAND_TO_ROLL"
                hdg_before_s2r_deg = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
                s2r_ticks = 0
                rolled = 0.0
                prev_pitch = pitch
                history = cold_history()
                s2r_last_raw = np.zeros(12, dtype=np.float32)
                apply_pd(policies["s2r"])
                events.append({"t": round(t_now, 2), "x": round(x, 2), "event": "SETTLE->STAND_TO_ROLL_V6"})
        elif cycle_phase == 3 and t_now >= 7.8:
            cycle_phase = 4
            mode = "BRAKE_FOR_STAND"
            brake_start_t = t_now
            events.append({"t": round(t_now, 2), "x": round(x, 2), "event": "ROLL->BRAKE"})
        elif cycle_phase == 4:
            vx_est = float(abs(gyro[1]) * 0.1275)
            if vx_est <= 0.48 or (t_now - brake_start_t >= 0.65):
                cycle_phase = 5
                mode = "ROLL_TO_STAND"
                r2s_active = False
                r2s_active_s = 0.0
                r2s_stable_s = 0.0
                events.append({"t": round(t_now, 2), "x": round(x, 2), "event": "BRAKE->ROLL_TO_STAND_ARMED"})

        applied_cmd = np.zeros(3, dtype=np.float32)
        if mode in ("WALK", "SETTLE_FOR_ROLL"):
            pol = policies["walk"]
            hdg = math.atan2(float(R[1, 0]), float(R[0, 0]))
            if mode == "SETTLE_FOR_ROLL":
                applied_cmd = np.zeros(3, dtype=np.float32)
            elif cycle_phase == 0:
                # Pure open-loop straight walk before S2R!
                applied_cmd = np.array([0.40, 0.0, 0.0], dtype=np.float32)
            else:
                des_hdg = float(np.clip(-0.35 * y, -0.35, 0.35))
                wz_c = float(np.clip(-0.9 * wrap(hdg - des_hdg), -0.30, 0.30))
                applied_cmd = np.array([0.40, 0.0, wz_c], dtype=np.float32)
            _, target = step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
        elif mode == "STAND_TO_ROLL":
            pol = policies["s2r"]
            rolled += wrap(pitch - prev_pitch)
            prev_pitch = pitch
            s2r_ticks += 1
            history[0, 0:3] = gyro
            history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            history[0, 6:9] = 0.0
            history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            history[0, 12:24] = data.qpos[qi] - pol.center
            history[0, 24:36] = s2r_last_raw
            raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
            s2r_last_raw = raw
            target = pol.target(raw)
            if (
                s2r_ticks >= 35
                and abs(rolled) >= 0.9 * math.pi
                and float(gyro[1]) >= 3.5
                and abs(float(R[2, 1])) <= math.sin(math.radians(18.0))
            ):
                psi_roll = math.degrees(math.atan2(-float(R[0, 1]), float(R[1, 1])))
                s2r_delta_psi_deg = math.degrees(wrap(math.radians(psi_roll - hdg_before_s2r_deg)))
                cand_cmd = np.array([0.95, 0.0, 0.0], dtype=np.float32)
                cand = history.copy()
                cand[0, 24:36] = raw
                cand[:, 6:9] = cand_cmd
                cand[:, 9:12] = [0.0, 0.0, 1.0]
                cand[:, 12:24] += pol.center - policies["roll"].center
                targs = np.clip(pol.center + cand[:, 24:36] * pol.scale, pol.low, pol.high)
                targs[0] = target
                acts = np.zeros((20, 12), dtype=np.float32)
                mv = policies["roll"].scale != 0
                acts[:, mv] = (targs[:, mv] - policies["roll"].center[mv]) / policies["roll"].scale[mv]
                cand[:, 24:36] = np.clip(acts, -1.0, 1.0)
                history = cand
                pol = policies["roll"]
                mode = "ROLL"
                cycle_phase = 3
                apply_pd(policies["roll"])
                events.append(
                    {
                        "t": round(t_now, 2),
                        "x": round(x, 2),
                        "event": "STAND_TO_ROLL_V6->ROLL_V7",
                        "s2r_heading_shift_deg": round(s2r_delta_psi_deg, 2),
                    }
                )
        elif mode in ("ROLL", "BRAKE_FOR_STAND"):
            pol = policies["roll"]
            req_vx = 0.95 if mode == "ROLL" else 0.38
            # Pure wz_cmd = 0.0 after S2R takeover so viewer sees authentic post-S2R straight heading!
            applied_cmd = np.array([req_vx, 0.0, 0.0], dtype=np.float32)
            _, target = step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
        elif mode == "ROLL_TO_STAND":
            if not r2s_active:
                in_pitch_window = abs(wrap(pitch - math.pi / 2.0)) <= math.radians(10.0) and float(gyro[1]) >= 2.6
                near_upright = abs(pitch) <= math.radians(45.0) and abs(float(gyro[1])) <= 3.0
                if in_pitch_window or near_upright:
                    r2s_active = True
                    history = cold_history()
                    history[0, 24:36] = effective_action(policies["r2s"], last_target)
                    apply_pd(policies["r2s"])
                    events.append({"t": round(t_now, 2), "x": round(x, 2), "event": "ROLL_TO_STAND_V1_TRIGGERED"})
            if not r2s_active:
                pol = policies["roll"]
                applied_cmd = np.array([0.50, 0.0, 0.0], dtype=np.float32)
                _, target = step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
            else:
                pol = policies["r2s"]
                r2s_active_s += CONTROL_DT_S
                _, target = step_policy(pol, history, np.zeros(3, dtype=np.float32), R, gyro, data.qpos[qi], last_target)
                tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
                stable = tilt < 0.35 and float(np.max(np.abs(data.qvel[vi]))) <= 0.80 and float(np.max(np.abs(gyro))) <= 0.80
                r2s_stable_s = r2s_stable_s + CONTROL_DT_S if stable else 0.0
                if (r2s_stable_s >= 0.25 and tilt < 0.40) or (r2s_active_s >= 2.2 and tilt < 0.55):
                    mode = "WALK"
                    cycle_phase = 6
                    history = cold_history()
                    history[:, 24:36] = effective_action(policies["walk"], last_target)
                    apply_pd(policies["walk"])
                    events.append({"t": round(t_now, 2), "x": round(x, 2), "event": "ROLL_TO_STAND_V1->WALK_V8"})

        history = np.roll(history, 1, axis=0)
        history[0, 24:36] = effective_action(pol, target)
        last_target = target
        data.ctrl[ai] = target

        for _ in range(repeat):
            mujoco.mj_step(model, data)
            while data.time + 1e-9 >= next_frame_t and next_frame_t <= duration_s + 1e-6:
                R_f = data.xmat[torso].reshape(3, 3)
                gyro_f = torso_gyro(model, data, torso)
                w_w = R_f @ gyro_f
                if mode in ("ROLL", "BRAKE_FOR_STAND", "STAND_TO_ROLL"):
                    hdg_f = math.degrees(math.atan2(-float(R_f[0, 1]), float(R_f[1, 1])))
                    spd_f = float(np.linalg.norm(data.qvel[:2]))
                else:
                    hdg_f = math.degrees(math.atan2(float(R_f[1, 0]), float(R_f[0, 0])))
                    spd_f = float((R_f.T @ data.qvel[:3])[0])
                note = (
                    f"起滚航向偏移 |Δψ| = {abs(s2r_delta_psi_deg):.2f}° (零偏航直滚，wz_cmd = 0.0)"
                    if s2r_delta_psi_deg is not None
                    else "纯开环直行 (wz_cmd=0) 沿 y=0 红色中心线行走，准备触发对称起滚 Stand→Roll V6"
                )
                rec.capture(
                    data,
                    cam_dist=1.18,
                    cam_azimuth=144.0,
                    cam_elevation=-18.0,
                    look_target=np.array([float(data.qpos[0]) + 0.14, float(data.qpos[1]) * 0.70, max(float(data.qpos[2]), 0.14)]),
                    hud_kwargs={
                        "title": "双模态无偏转切换特写 — Walk V8 → Stand→Roll V6 → Roll V7 → Roll→Stand V1 → Walk V8",
                        "subtitle": "Walk V8 稳滑直行 + Stand→Roll V6 对称零偏航起滚 + Roll V7 高速直滚 + Roll→Stand V1 原地立起",
                        "mode_key": mode,
                        "time_s": float(data.time),
                        "x_m": float(data.qpos[0]),
                        "y_m": float(data.qpos[1]),
                        "vx_m_s": spd_f,
                        "cmd_vx": float(applied_cmd[0]),
                        "wz_rad_s": float(w_w[2]),
                        "cmd_wz": float(applied_cmd[2]),
                        "heading_deg": hdg_f,
                        "extra_badge": note,
                    },
                    preview_time_s=3.8,
                )
                next_frame_t += frame_dt

    preview = rec.close()
    summary = {
        "video": str(out_path) if out_path else "dry_run",
        "survived": survived,
        "final_mode": mode,
        "final_x_m": round(float(data.qpos[0]), 3),
        "final_y_m": round(float(data.qpos[1]), 3),
        "s2r_heading_shift_deg": round(s2r_delta_psi_deg, 2) if s2r_delta_psi_deg is not None else None,
        "events": events,
        "frames": rec.frames_written,
    }
    return summary, preview


def run_stage4_autonomous_video(
    policies: dict[str, Policy],
    live_roll: dict,
    estimator_path: Path,
    *,
    track_kind: str = "slope",
    dry_run: bool = False,
) -> tuple[dict, np.ndarray | None]:
    """Stage 4 14.5m composite track + Stage 3B v3 discrete roughness & 3-class slope autonomous switching."""
    base_xml = resolve_mesh_paths(DEFAULT_ROLL_XML.read_text(encoding="utf-8"), DEFAULT_ROLL_XML.parent)

    track_cfg = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=0.05, seed=402)
    axis = np.linspace(-track_cfg.half_size_m, track_cfg.half_size_m, track_cfg.grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    edge = np.clip((track_cfg.half_size_m - np.maximum(np.abs(xx), np.abs(yy))) / 0.50, 0.0, 1.0)
    edge = edge * edge * (3.0 - 2.0 * edge)

    if track_kind == "slope":
        # Flat [-7.5,-4.6] -> +6deg uphill [-4.6,-1.8] -> summit plateau [-1.8,+1.4] -> -6deg downhill [+1.4,+4.2] -> flat [+4.2,+7.5]
        z_m = np.maximum((c1_rise(xx, -4.6, -1.8, 6.0) - c1_rise(xx, 1.4, 4.2, 6.0)) * edge, 0.0)
        gates = [
            (-4.6, (0.94, 0.36, 0.30, 0.86)),
            (-1.8, (0.25, 0.82, 0.48, 0.86)),
            (1.4, (0.16, 0.78, 0.92, 0.86)),
            (4.2, (0.25, 0.82, 0.48, 0.86)),
            (7.0, (0.98, 0.84, 0.22, 0.92)),
        ]
        zones = [
            (-7.6, -4.6, "平地滚动", (64, 178, 112)),
            (-4.6, -1.8, "+6° 上坡 (自主切行走)", (235, 92, 82)),
            (-1.8, 1.4, "坡顶平地 (切回滚动)", (64, 178, 112)),
            (1.4, 4.2, "-6° 下坡 (再生制动)", (42, 196, 228)),
            (4.2, 7.3, "平地冲线 +7.0m", (245, 202, 64)),
        ]
        vid_name = "04_stage4_slope_estimator_autonomous_switching.mp4"
        vid_title = "Stage 4 复合坡道全自主切换 — Walk V8 + Roll V7 + 本体感觉上下坡分类 V4"
        vid_sub = "14.5m 赛道: 平地巡航 → +6°上坡(切 Walk V8 爬坡) → 坡顶平地(S2R V6 切回滚动) → -6°下坡(自动降速制动) → 冲线"
        preview_t = 18.0
        max_seconds = 36.0
    elif track_kind == "composite":
        rng = np.random.default_rng(402)
        noise = smooth_2d_binomial(rng.uniform(0.0, 1.0, size=(track_cfg.grid_size, track_cfg.grid_size)).astype(np.float32), passes=1)
        norm = (noise - float(np.min(noise))) / max(float(np.max(noise) - np.min(noise)), 1e-6)
        slope_z = np.maximum(c1_rise(xx, -5.0, -2.5, 5.0) - c1_rise(xx, -0.5, 2.0, 5.0), 0.0)
        rough_z = norm * band_1d(xx, 2.0, 5.0, ramp=0.30) * 0.035
        z_m = (slope_z + rough_z) * edge
        gates = [
            (-5.0, (0.94, 0.36, 0.30, 0.86)),
            (-2.5, (0.25, 0.82, 0.48, 0.86)),
            (-0.5, (0.16, 0.78, 0.92, 0.86)),
            (2.0, (0.95, 0.52, 0.20, 0.88)),
            (5.0, (0.25, 0.82, 0.48, 0.88)),
            (7.0, (0.98, 0.84, 0.22, 0.92)),
        ]
        zones = [
            (-7.6, -5.0, "平地滚动", (64, 178, 112)),
            (-5.0, -2.5, "+5°上坡(切行走)", (235, 92, 82)),
            (-2.5, -0.5, "坡顶(切滚动)", (64, 178, 112)),
            (-0.5, 2.0, "-5°下坡(制动)", (42, 196, 228)),
            (2.0, 5.0, "35mm崎岖(切行走)", (238, 136, 56)),
            (5.0, 7.3, "平地冲线", (245, 202, 64)),
        ]
        vid_name = "06_stage4_composite_slope_rough_autonomous_switching.mp4"
        vid_title = "Stage 4 全地形终验 (上下坡 + 崎岖乱石) — 纯本体感觉估计器 V4 + 四策略全闭环"
        vid_sub = "14.5m 复合赛道: 平地滚动 → +5°上坡(切行走) → 坡顶(切回滚动) → -5°下坡(降速制动) → 35mm崎岖(再切行走) → 冲线"
        preview_t = 16.0
        max_seconds = 40.0
    else:
        rng = np.random.default_rng(402)
        noise = smooth_2d_binomial(rng.uniform(0.0, 1.0, size=(track_cfg.grid_size, track_cfg.grid_size)).astype(np.float32), passes=1)
        norm = (noise - float(np.min(noise))) / max(float(np.max(noise) - np.min(noise)), 1e-6)
        z_m = norm * band_1d(xx, -2.5, 1.5, ramp=0.30) * edge * 0.038
        gates = [
            (-2.5, (0.95, 0.52, 0.20, 0.88)),
            (1.5, (0.25, 0.82, 0.48, 0.88)),
            (7.0, (0.98, 0.84, 0.22, 0.92)),
        ]
        zones = [
            (-7.6, -2.5, "平地高速滚动", (64, 178, 112)),
            (-2.5, 1.5, "38mm 崎岖乱石区 (自主切行走)", (238, 136, 56)),
            (1.5, 7.3, "恢复平地 (切回滚动冲线)", (64, 178, 112)),
        ]
        vid_name = "05_stage4_rough_terrain_autonomous_switching.mp4"
        vid_title = "Stage 4 复合崎岖障碍全自主切换 — Walk V8 + Roll V7 + 本体感觉粗糙度分类 V4"
        vid_sub = "14.5m 赛道: 平地高速滚动 → 38mm 崎岖乱石带(自动减速起立 Walk V8 跨越) → 出崎岖区(S2R V6 起滚冲线)"
        preview_t = 12.0
        max_seconds = 36.0

    max_z = max(float(np.max(z_m)), 0.02)
    samples = np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1)
    cfg = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=max_z, seed=402)

    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(
        xml_h,
        samples,
        cfg,
        x_min=-7.8,
        x_max=7.5,
        lane_half_width=0.75,
        zone_gates=gates,
    )
    model = mujoco.MjModel.from_xml_string(xml_h)
    model.hfield_data[:] = samples
    apply_physics_options_3d(
        model, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2_abd10_convex"))
    )
    model.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(model)
    data = mujoco.MjData(model)

    joints = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[joints]
    vi = model.jnt_dofadr[joints]
    ai = np.array([model.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    torso = model.body("torso").id

    def apply_pd(pol: Policy):
        model.actuator_gainprm[ai, 0] = pol.kps
        model.actuator_biasprm[ai, 1] = -pol.kps
        model.actuator_biasprm[ai, 2] = -pol.kds

    start_x = -7.50
    goal_x = 7.00
    data.qpos[:] = live_roll["qpos"]
    data.qvel[:] = live_roll["qvel"]
    data.ctrl[:] = live_roll["ctrl"]
    history = live_roll["history"].copy()
    last_target = live_roll["last_target"].copy()
    data.qpos[0] = start_x
    data.qpos[1] = 0.0
    mujoco.mj_forward(model, data)
    data.qpos[2] += 0.0005 - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)
    apply_pd(policies["roll"])

    estimator = LearnedTerrainEstimator(estimator_path)
    fsm = ModeSwitchStateMachine(
        initial_state="ROLL",
        dwell_s=2.5,
        brake_vx_m_s=0.55,
        safe_stand_speed_m_s=0.68,
        brake_timeout_s=0.60,
        settle_before_roll=True,
    )
    roll_cruise_vx = 0.85
    roll_downhill_vx = 0.45
    walk_cruise_vx = 0.45
    roll_max_yaw_cmd = 0.35

    xs_prof = np.linspace(-7.6, 7.3, 200)
    zs_prof = np.array([float(surface_height(np, np.array([xv, 0.0], dtype=np.float32), samples, cfg)) for xv in xs_prof])

    out_path = None if dry_run else OUT_DIR / vid_name
    rec = VideoRecorder(model, out_path)

    mode = "ROLL"
    det: dict = {"slope_class": "flat", "p_rough": 0.0, "p_downhill": 0.0, "p_flat_slope": 1.0, "p_uphill": 0.0}
    switches = []
    s2r_ticks = 0
    s2r_last_raw = np.zeros(12, dtype=np.float32)
    rolled = 0.0
    prev_pitch = 0.0
    r2s_active = False
    r2s_wait_s = 0.0
    r2s_stable_s = 0.0
    r2s_active_s = 0.0
    r2s_retries = 0
    downhill_brake_ticks = 0
    post_s2r_ticks = 9999
    current_roll_vx = float(roll_cruise_vx)

    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    next_frame_t = 0.0
    frame_dt = 1.0 / 30.0
    goal_reached = False
    goal_time_s = None
    survived = True

    for tick in range(int(round(max_seconds / CONTROL_DT_S))):
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        pitch = math.atan2(float(R[2, 0]), float(R[2, 2]))
        x = float(data.qpos[0])
        y = float(data.qpos[1])

        if x >= goal_x and not goal_reached:
            goal_reached = True
            goal_time_s = round(float(data.time), 2)
            break

        # 1. Online Stage 3B v3 proprioceptive terrain & 3-class slope classification + FSM
        if mode in ("WALK", "SETTLE_FOR_ROLL"):
            hdg_d = math.atan2(float(R[1, 0]), float(R[0, 0]))
            des_hdg_d = float(np.clip(-0.25 * y, -0.45, 0.45))
            yaw_d = float(np.clip(-0.50 * wrap(hdg_d - des_hdg_d), -0.30, 0.30))
            det_cmd = np.zeros(3, dtype=np.float32) if mode == "SETTLE_FOR_ROLL" else np.array([walk_cruise_vx, 0.0, yaw_d], dtype=np.float32)
            history[0, 0:3] = gyro
            history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            history[0, 6:9] = det_cmd
            history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            history[0, 12:24] = data.qpos[qi] - policies["walk"].center
            history[0, 24:36] = effective_action(policies["walk"], last_target)
            det = estimator.update(history, policies["walk"].scale, mode="walk", cmd_vx=walk_cruise_vx if mode == "WALK" else 0.0)
            q_curr = np.asarray(data.qpos[qi], dtype=np.float32)
            lr_asym = float(np.max(np.abs(q_curr[[0, 1, 2, 6, 7, 8]] - q_curr[[3, 4, 5, 9, 10, 11]])))
            vx_b = float(R[0, 0] * data.qvel[0] + R[1, 0] * data.qvel[1])
            wz_w = float((R @ gyro)[2])
            fsm_out = fsm.step(det, cmd_vx=walk_cruise_vx, dt_s=CONTROL_DT_S, est_speed_m_s=vx_b, est_wz_rad_s=wz_w, lr_joint_asym_rad=lr_asym)
            if fsm_out["transition_event"] == "WALK->SETTLE_FOR_ROLL":
                mode = "SETTLE_FOR_ROLL"
                switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "WALK->SETTLE_FOR_ROLL"})
            elif fsm_out["transition_event"] == "SETTLE_FOR_ROLL->WALK":
                mode = "WALK"
                switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "SETTLE_FOR_ROLL->WALK"})
            elif fsm_out["transition_event"] in ("WALK->STAND_TO_ROLL", "SETTLE_FOR_ROLL->STAND_TO_ROLL"):
                mode = "STAND_TO_ROLL"
                s2r_ticks = 0
                rolled = 0.0
                prev_pitch = pitch
                history = cold_history()
                s2r_last_raw = np.zeros(12, dtype=np.float32)
                apply_pd(policies["s2r"])
                switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": fsm_out["transition_event"]})
        elif mode in ("ROLL", "BRAKE_FOR_STAND"):
            post_s2r_ticks += 1
            ramp_u = min(1.0, post_s2r_ticks / 45.0)
            ramped_cruise_vx = 0.55 + ramp_u * (roll_cruise_vx - 0.55)
            is_downhill = bool(det.get("downhill_confirmed")) or (det.get("slope_class") == "downhill")
            desired_vx = roll_downhill_vx if is_downhill else ramped_cruise_vx
            current_roll_vx = float(np.clip(desired_vx, current_roll_vx - 0.025, current_roll_vx + 0.012))
            active_vx = current_roll_vx
            cmd_vx_det = active_vx if mode == "ROLL" else 0.55
            axis_d = R[:, 1]
            axis_err_d = math.atan2(-float(axis_d[0]), float(axis_d[1]))
            des_r_hdg = float(np.clip(-0.20 * y, -0.35, 0.35))
            req_yaw_d = float(np.clip(-1.0 * wrap(axis_err_d - des_r_hdg), -roll_max_yaw_cmd, roll_max_yaw_cmd))
            history[0, 0:3] = gyro
            history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            history[0, 6:9] = np.array([cmd_vx_det, 0.0, req_yaw_d], dtype=np.float32)
            history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            history[0, 12:24] = data.qpos[qi] - policies["roll"].center
            history[0, 24:36] = effective_action(policies["roll"], last_target)
            det = estimator.update(history, policies["roll"].scale, mode="roll", cmd_vx=cmd_vx_det)
            vx_est = float(abs(gyro[1]) * 0.1275)
            fsm_out = fsm.step(det, cmd_vx=cmd_vx_det, dt_s=CONTROL_DT_S, est_speed_m_s=vx_est)
            if fsm_out["transition_event"] == "ROLL->BRAKE_FOR_STAND":
                mode = "BRAKE_FOR_STAND"
                switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": f"ROLL->BRAKE({det.get('trigger_source')})"})
            elif fsm_out["transition_event"] == "BRAKE_FOR_STAND->ROLL_TO_STAND":
                mode = "ROLL_TO_STAND"
                r2s_active = False
                r2s_wait_s = 0.0
                r2s_stable_s = 0.0
                r2s_active_s = 0.0
                r2s_retries = 0
                switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "BRAKE->ROLL_TO_STAND_ARMED"})

        # 2. Active primitive control
        applied_cmd = np.zeros(3, dtype=np.float32)
        hud_mode_key = mode
        if mode in ("WALK", "SETTLE_FOR_ROLL"):
            pol = policies["walk"]
            hdg = math.atan2(float(R[1, 0]), float(R[0, 0]))
            des_hdg = float(np.clip(-0.25 * y, -0.45, 0.45))
            yaw_c = float(np.clip(-0.50 * wrap(hdg - des_hdg), -0.30, 0.30))
            applied_cmd = np.zeros(3, dtype=np.float32) if mode == "SETTLE_FOR_ROLL" else np.array([walk_cruise_vx, 0.0, yaw_c], dtype=np.float32)
            _, target = step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
        elif mode == "STAND_TO_ROLL":
            pol = policies["s2r"]
            rolled += wrap(pitch - prev_pitch)
            prev_pitch = pitch
            s2r_ticks += 1
            history[0, 0:3] = gyro
            history[0, 3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            history[0, 6:9] = 0.0
            history[0, 9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            history[0, 12:24] = data.qpos[qi] - pol.center
            history[0, 24:36] = s2r_last_raw
            raw = np.clip(pol(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
            s2r_last_raw = raw
            target = pol.target(raw)
            if (
                s2r_ticks >= 35
                and abs(rolled) >= 0.9 * math.pi
                and float(gyro[1]) >= 3.5
                and abs(float(R[2, 1])) <= math.sin(math.radians(18.0))
            ):
                cand_cmd = np.array([roll_cruise_vx, 0.0, 0.0], dtype=np.float32)
                cand = history.copy()
                cand[0, 24:36] = raw
                cand[:, 6:9] = cand_cmd
                cand[:, 9:12] = [0.0, 0.0, 1.0]
                cand[:, 12:24] += pol.center - policies["roll"].center
                targs = np.clip(pol.center + cand[:, 24:36] * pol.scale, pol.low, pol.high)
                targs[0] = target
                acts = np.zeros((20, 12), dtype=np.float32)
                mv = policies["roll"].scale != 0
                acts[:, mv] = (targs[:, mv] - policies["roll"].center[mv]) / policies["roll"].scale[mv]
                cand[:, 24:36] = np.clip(acts, -1.0, 1.0)
                history = cand
                pol = policies["roll"]
                mode = "ROLL"
                post_s2r_ticks = 0
                current_roll_vx = 0.55
                fsm.complete_stand_to_roll()
                estimator.reset()
                apply_pd(policies["roll"])
                switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "STAND_TO_ROLL->ROLL"})
        elif mode in ("ROLL", "BRAKE_FOR_STAND"):
            pol = policies["roll"]
            is_downhill = bool(det.get("downhill_confirmed")) or (det.get("slope_class") == "downhill")
            if mode == "ROLL" and is_downhill:
                hud_mode_key = "ROLL_BRAKE_DOWNHILL"
                downhill_brake_ticks += 1
            req_vx = current_roll_vx if mode == "ROLL" else 0.55
            axis_v = R[:, 1]
            axis_err = math.atan2(-float(axis_v[0]), float(axis_v[1]))
            des_r_hdg = float(np.clip(-0.20 * y, -0.35, 0.35))
            req_yaw = float(np.clip(-1.0 * wrap(axis_err - des_r_hdg), -roll_max_yaw_cmd, roll_max_yaw_cmd))
            applied_cmd = np.array([req_vx, 0.0, req_yaw], dtype=np.float32)
            _, target = step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
        elif mode == "ROLL_TO_STAND":
            if not r2s_active:
                r2s_wait_s += CONTROL_DT_S
                in_pitch_window = abs(wrap(pitch - math.pi / 2.0)) <= math.radians(12.0) and float(gyro[1]) >= 2.3
                near_upright = math.radians(-58.0) <= pitch <= math.radians(42.0) and abs(float(gyro[1])) <= 3.6
                if in_pitch_window or near_upright:
                    r2s_active = True
                    r2s_active_s = 0.0
                    r2s_stable_s = 0.0
                    history = cold_history()
                    history[0, 24:36] = effective_action(policies["r2s"], last_target)
                    apply_pd(policies["r2s"])
                    switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "ROLL_TO_STAND_TRIGGERED"})
            if not r2s_active:
                pol = policies["roll"]
                axis_v = R[:, 1]
                axis_err = math.atan2(-float(axis_v[0]), float(axis_v[1]))
                adv_vx = 0.0 if float(gyro[1]) < -0.3 else (1.30 if float(gyro[1]) < 3.4 else 0.58)
                applied_cmd = np.array([adv_vx, 0.0, float(np.clip(-0.6 * axis_err, -0.10, 0.10))], dtype=np.float32)
                _, target = step_policy(pol, history, applied_cmd, R, gyro, data.qpos[qi], last_target)
            else:
                pol = policies["r2s"]
                r2s_active_s += CONTROL_DT_S
                _, target = step_policy(pol, history, np.zeros(3, dtype=np.float32), R, gyro, data.qpos[qi], last_target)
                tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
                stable = tilt < 0.35 and float(np.max(np.abs(data.qvel[vi]))) <= 0.80 and float(np.max(np.abs(gyro))) <= 0.80
                r2s_stable_s = r2s_stable_s + CONTROL_DT_S if stable else 0.0
                if (r2s_stable_s >= 0.25 and tilt < 0.40) or (r2s_active_s >= 2.5 and tilt < 0.60):
                    mode = "WALK"
                    history = cold_history()
                    history[:, 24:36] = effective_action(policies["walk"], last_target)
                    fsm.complete_roll_to_stand()
                    estimator.reset()
                    apply_pd(policies["walk"])
                    switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "ROLL_TO_STAND->WALK"})
                elif r2s_active_s >= 1.4 and tilt > math.radians(95.0) and r2s_retries < 2:
                    r2s_retries += 1
                    r2s_active = False
                    r2s_wait_s = 0.0
                    r2s_active_s = 0.0
                    r2s_stable_s = 0.0
                    history = cold_history()
                    history[0, 24:36] = effective_action(policies["roll"], last_target)
                    apply_pd(policies["roll"])
                    switches.append({"t": round(float(data.time), 2), "x": round(x, 2), "event": "ROLL_TO_STAND->SELF_RIGHT_RETRY"})

        history = np.roll(history, 1, axis=0)
        history[0, 24:36] = effective_action(pol, target)
        last_target = target
        data.ctrl[ai] = target

        last_ev = switches[-1]["event"] if switches else "起点平地高速巡航出发"
        if hud_mode_key == "ROLL_BRAKE_DOWNHILL":
            last_ev = "识别下坡 DOWNHILL → 自动降速 0.45m/s 再生制动"
        for _ in range(repeat):
            mujoco.mj_step(model, data)
            while data.time + 1e-9 >= next_frame_t and next_frame_t <= max_seconds + 1e-6:
                R_f = data.xmat[torso].reshape(3, 3)
                gyro_f = torso_gyro(model, data, torso)
                w_w = R_f @ gyro_f
                if mode in ("ROLL", "BRAKE_FOR_STAND", "STAND_TO_ROLL"):
                    hdg_f = math.degrees(math.atan2(-float(R_f[0, 1]), float(R_f[1, 1])))
                    spd_f = float(np.linalg.norm(data.qvel[:2]))
                else:
                    hdg_f = math.degrees(math.atan2(float(R_f[1, 0]), float(R_f[0, 0])))
                    spd_f = float((R_f.T @ data.qvel[:3])[0])
                rec.capture(
                    data,
                    cam_dist=1.42,
                    cam_azimuth=126.0,
                    cam_elevation=-18.0,
                    look_target=np.array([float(data.qpos[0]) + 0.16, float(data.qpos[1]) * 0.70, float(data.qpos[2]) + 0.04]),
                    hud_kwargs={
                        "title": vid_title,
                        "subtitle": vid_sub,
                        "mode_key": hud_mode_key,
                        "time_s": float(data.time),
                        "x_m": float(data.qpos[0]),
                        "y_m": float(data.qpos[1]),
                        "vx_m_s": spd_f,
                        "cmd_vx": float(applied_cmd[0]),
                        "wz_rad_s": float(w_w[2]),
                        "cmd_wz": float(applied_cmd[2]),
                        "heading_deg": hdg_f,
                        "extra_badge": f"实时自主状态: {last_ev}",
                        "det_info": det,
                        "track_profile": (xs_prof, zs_prof, -7.6, 7.3, zones),
                    },
                    preview_time_s=preview_t,
                )
                next_frame_t += frame_dt

        R = data.xmat[torso].reshape(3, 3)
        z_g = float(surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg))
        z_agl = float(data.qpos[2]) - z_g
        if mode in ("WALK", "SETTLE_FOR_ROLL"):
            if z_agl < 0.08 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.1:
                survived = False
                break
        elif mode in ("ROLL", "BRAKE_FOR_STAND"):
            if z_agl < 0.05 or math.asin(float(np.clip(abs(R[2, 1]), 0.0, 1.0))) > 0.70:
                survived = False
                break

    preview = rec.close()
    summary = {
        "video": str(out_path) if out_path else "dry_run",
        "track_kind": track_kind,
        "survived": survived,
        "goal_reached": goal_reached,
        "goal_time_s": goal_time_s,
        "final_x_m": round(float(data.qpos[0]), 3),
        "final_y_m": round(float(data.qpos[1]), 3),
        "downhill_brake_duration_s": round(downhill_brake_ticks * CONTROL_DT_S, 2),
        "switches": switches,
        "frames": rec.frames_written,
    }
    return summary, preview


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only",
        type=str,
        default="v0,v1,v2,v3,v4,v5,v6",
        help="Comma-separated video keys to run (v0,v1,v2,v3,v4,v5,v6)",
    )
    args = parser.parse_args()
    selected = {tok.strip().lower() for tok in args.only.split(",") if tok.strip()}

    walk_v8_path = POLICY_DIR / "walk_v8_rtneural.json"
    walk_v6_path = POLICY_DIR / "walk_v6_rtneural.json"
    walk_v5_path = POLICY_DIR / "walk_v5_rtneural.json"
    active_walk_path = walk_v8_path if walk_v8_path.is_file() else (walk_v6_path if walk_v6_path.is_file() else walk_v5_path)
    policies = {
        "walk": Policy(active_walk_path),
        "s2r": Policy(POLICY_DIR / "stand_to_roll_v6_rtneural.json"),
        "roll": Policy(POLICY_DIR / "roll_v7_rtneural.json"),
        "r2s": Policy(POLICY_DIR / "roll_to_stand_v1_rtneural.json"),
    }
    est_v4 = POLICY_DIR / "terrain_estimator_v4.json"
    estimator_path = est_v4 if est_v4.is_file() else (POLICY_DIR / "terrain_estimator_v3.json")
    need_roll_seed = bool(selected & {"v2", "v4", "v5", "v6"})
    live_roll = build_live_rolling_state(policies, DEFAULT_ROLL_XML, cruise_vx=0.85) if need_roll_seed else {}

    report: dict[str, dict] = {}
    previews: list[np.ndarray] = []

    if "v0" in selected and walk_v5_path.is_file() and walk_v6_path.is_file():
        s0, p0 = run_video_0_walk_v5_vs_v6_split(Policy(walk_v5_path), policies["walk"], dry_run=args.dry_run)
        print("V0:", json.dumps(s0, ensure_ascii=False))
        report["video_0_walk_v5_vs_v6"] = s0
        if p0 is not None:
            previews.append(p0)
            if not args.dry_run:
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                Image.fromarray(p0).save(OUT_DIR / "preview_v0_walk_v5_vs_v6.png")
    if "v1" in selected:
        s1, p1 = run_video_1_walk(policies, dry_run=args.dry_run)
        print("V1:", json.dumps(s1, ensure_ascii=False))
        report["video_1_walk"] = s1
        if p1 is not None:
            previews.append(p1)
            if not args.dry_run:
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                Image.fromarray(p1).save(OUT_DIR / "preview_v1_walk_v6.png")
    if "v2" in selected:
        s2, p2 = run_video_2_roll(policies, live_roll, dry_run=args.dry_run)
        print("V2:", json.dumps(s2, ensure_ascii=False))
        report["video_2_roll"] = s2
        if p2 is not None:
            previews.append(p2)
    if "v3" in selected:
        s3, p3 = run_video_3_transitions(policies, dry_run=args.dry_run)
        print("V3:", json.dumps(s3, ensure_ascii=False))
        report["video_3_transitions"] = s3
        if p3 is not None:
            previews.append(p3)
    if "v4" in selected:
        s4, p4 = run_stage4_autonomous_video(policies, live_roll, estimator_path, track_kind="slope", dry_run=args.dry_run)
        print("V4:", json.dumps(s4, ensure_ascii=False))
        report["video_4_stage4_slope"] = s4
        if p4 is not None:
            previews.append(p4)
    if "v5" in selected:
        s5, p5 = run_stage4_autonomous_video(policies, live_roll, estimator_path, track_kind="rough", dry_run=args.dry_run)
        print("V5:", json.dumps(s5, ensure_ascii=False))
        report["video_5_stage4_rough"] = s5
        if p5 is not None:
            previews.append(p5)
    if "v6" in selected:
        s6, p6 = run_stage4_autonomous_video(policies, live_roll, estimator_path, track_kind="composite", dry_run=args.dry_run)
        print("V6:", json.dumps(s6, ensure_ascii=False))
        report["video_6_stage4_composite"] = s6
        if p6 is not None:
            previews.append(p6)

    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        telem_path = OUT_DIR / "showcase_telemetry.json"
        existing = json.loads(telem_path.read_text(encoding="utf-8")) if telem_path.is_file() else {}
        existing.update(report)
        telem_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        if previews:
            cols = min(3, len(previews))
            rows = (len(previews) + cols - 1) // cols
            grid = Image.new("RGB", (cols * 640, rows * 360), color=(11, 17, 28))
            for idx, arr in enumerate(previews):
                thumb = Image.fromarray(arr).resize((640, 360), Image.Resampling.LANCZOS)
                grid.paste(thumb, ((idx % cols) * 640, (idx // cols) * 360))
            grid.save(OUT_DIR / "preview_grid.png")


if __name__ == "__main__":
    main()
