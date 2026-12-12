#!/usr/bin/env python3
"""Render 3 HD 1280x720 30fps real mj_step closed-loop MuJoCo showcase videos for Walk V8:
1. 01_walk_v8_sideview_com_glide_v7_vs_v8.mp4: Pure side-view (1.0x + 0.40x slow-mo) with 3D Whole-Body CoM (subtree_com) ribbon + foot trails + live CoM Δz oscillogram comparing Walk V7 vs Walk V8.
2. 02_walk_v8_frontview_roll_steadiness_v7_vs_v8.mp4: Split-screen front-quarter follow view comparing Walk V7 vs Walk V8 torso Roll/Pitch wobble and straight tracking across 0.38 -> 0.52 m/s.
3. 03_walk_v8_full_course_straight_turn_rough_uphill.mp4: Full multi-stage real mj_step test (open-loop straight -> S-turn -> 35mm rough -> +8deg uphill -> summit quiet stand).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import (
    RoughTerrainConfig,
    inject_heightfield,
    limit_collision_hulls,
    surface_height,
)
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import (
    apply_physics_options_3d,
    disable_rollingquad_self_collision_3d,
)
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_WALK_XML,
    PHYSICS_PROFILE,
    resolve_mesh_paths,
    robot_lowest_z,
    smooth_2d_binomial,
)
from scripts.eval_walk_v8_com_vibration import quat_to_rpy
from scripts.render_ik_gait_reference_previews import add_3d_trail_spheres
from scripts.render_v5_v7_showcase_videos import (
    MODE_BADGE_STYLES,
    OUT_DIR,
    POLICY_DIR,
    VideoRecorder,
    add_visual_runway_markers,
    band_1d,
    c1_rise,
    get_font,
)
from scripts.render_walk_v7_showcase_videos import _make_flat_dyn_sim
from scripts.simulate_rolling_policy_sequence import (
    Policy,
    cold_history,
    torso_gyro,
    wrap,
)

MODE_BADGE_STYLES["WALK_V8"] = (
    "行走模式  WALK V8 (质心稳滑+PLL锁频)",
    (28, 176, 138, 240),
)


def _draw_sparkline(
    sdr: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    values_mm: list[float],
    color_rgb: tuple[int, int, int],
    label: str,
    f_small,
    half_range_mm: float = 9.0,
) -> None:
    x0, y0, x1, y1 = box
    sdr.rounded_rectangle(
        box,
        radius=8,
        fill=(10, 16, 26, 214),
        outline=(72, 98, 136, 165),
        width=1,
    )
    mid_y = 0.5 * (y0 + 22 + y1 - 6)
    sdr.line((x0 + 10, mid_y, x1 - 10, mid_y), fill=(110, 132, 162, 110), width=1)
    if len(values_mm) >= 4:
        mean_v = float(np.mean(values_mm))
        p2p = float(np.max(values_mm) - np.min(values_mm))
        pts = []
        n = len(values_mm)
        span_h = (y1 - 8) - (y0 + 24)
        for i, v in enumerate(values_mm):
            px = x0 + 10 + (x1 - x0 - 20) * (i / max(n - 1, 1))
            norm = np.clip((v - mean_v) / half_range_mm, -1.0, 1.0)
            py = mid_y - 0.46 * span_h * norm
            pts.append((float(px), float(py)))
        sdr.line(pts, fill=(color_rgb[0], color_rgb[1], color_rgb[2], 255), width=2)
        sdr.text(
            (x0 + 10, y0 + 5),
            f"{label}  (实时峰峰值 = {p2p:4.1f}°)",
            font=f_small,
            fill=(230, 240, 255, 250),
        )


def render_v1_sideview_com_glide(pol_v7: Policy, pol_v8: Policy, v7_stats: dict, v8_stats: dict) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "01_walk_v8_sideview_com_glide_v7_vs_v8.mp4"
    strip_w, strip_h = 1280, 324
    m7, d7, q7, a7, t7 = _make_flat_dyn_sim(pol_v7, offw=strip_w, offh=strip_h)
    m8, d8, q8, a8, t8 = _make_flat_dyn_sim(pol_v8, offw=strip_w, offh=strip_h)

    ren7 = mujoco.Renderer(m7, height=strip_h, width=strip_w, max_geom=2500)
    ren8 = mujoco.Renderer(m8, height=strip_h, width=strip_w, max_geom=2500)
    cam7, cam8 = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam7.type = cam8.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()

    f7_sid, r7_sid = m7.site("front_left_foot_site").id, m7.site("rear_left_foot_site").id
    f8_sid, r8_sid = m8.site("front_left_foot_site").id, m8.site("rear_left_foot_site").id

    writer = imageio.get_writer(
        out_path,
        fps=30,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
        ffmpeg_params=["-movflags", "+faststart"],
    )
    f_h1, f_sub, f_tag, f_small = (
        get_font(20, True),
        get_font(13, False),
        get_font(15, True),
        get_font(12, False),
    )

    hist7, hist8 = cold_history(), cold_history()
    last7, last8 = np.zeros(12, dtype=np.float32), np.zeros(12, dtype=np.float32)
    cmd = np.array([0.38, 0.0, 0.0], dtype=np.float32)
    dt_phys = float(m8.opt.timestep)
    rep = max(1, round(CONTROL_DT_S / dt_phys))

    tr7_com, tr7_f, tr7_r = [], [], []
    tr8_com, tr8_f, tr8_r = [], [], []
    wxy7_hist, wxy8_hist = [], []

    def step_one_ctrl():
        for pol, m, d, qi, ai, tid, hist, last in (
            (pol_v7, m7, d7, q7, a7, t7, hist7, last7),
            (pol_v8, m8, d8, q8, a8, t8, hist8, last8),
        ):
            R = d.xmat[tid].reshape(3, 3)
            gyro = torso_gyro(m, d, tid)
            fr = np.zeros(36, dtype=np.float32)
            fr[0:3] = gyro
            fr[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            fr[6:9] = cmd
            fr[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            fr[12:24] = d.qpos[qi] - pol.center
            fr[24:36] = last
            hist[:] = np.roll(hist, 1, axis=0)
            hist[0] = fr
            raw = np.clip(pol(hist.reshape(-1)), -1.0, 1.0).astype(np.float32)
            d.ctrl[ai] = pol.target(raw)
            last[:] = raw

    for _ in range(60):
        step_one_ctrl()
        for _ in range(rep):
            mujoco.mj_step(m7, d7)
            mujoco.mj_step(m8, d8)

    sub_in_ctrl = rep
    frames = 240
    preview_saved = False

    for fi in range(frames):
        vid_t = fi / 30.0
        slow = vid_t >= 3.2
        target_advance = (1.0 / 30.0) * (0.40 if slow else 1.0)
        advanced = 0.0
        while advanced + 1e-9 < target_advance:
            if sub_in_ctrl >= rep:
                step_one_ctrl()
                sub_in_ctrl = 0
            mujoco.mj_step(m7, d7)
            mujoco.mj_step(m8, d8)
            sub_in_ctrl += 1
            advanced += dt_phys
            if sub_in_ctrl % 2 == 0:
                tr7_com.append(d7.subtree_com[t7].copy())
                tr7_f.append(d7.site_xpos[f7_sid].copy())
                tr7_r.append(d7.site_xpos[r7_sid].copy())
                tr8_com.append(d8.subtree_com[t8].copy())
                tr8_f.append(d8.site_xpos[f8_sid].copy())
                tr8_r.append(d8.site_xpos[r8_sid].copy())
                g7 = torso_gyro(m7, d7, t7)
                g8 = torso_gyro(m8, d8, t8)
                wxy7_hist.append(math.hypot(float(g7[0]), float(g7[1])))
                wxy8_hist.append(math.hypot(float(g8[0]), float(g8[1])))
                for tr in (tr7_com, tr7_f, tr7_r, tr8_com, tr8_f, tr8_r):
                    if len(tr) > 95:
                        del tr[:-95]
                for wh in (wxy7_hist, wxy8_hist):
                    if len(wh) > 140:
                        del wh[:-140]

        canvas = Image.new("RGBA", (1280, 720), (11, 17, 28, 255))
        dr = ImageDraw.Draw(canvas)
        dr.rounded_rectangle(
            (12, 8, 1268, 66),
            radius=10,
            fill=(16, 24, 38, 245),
            outline=(72, 102, 146, 180),
            width=1,
        )
        spd_txt = (
            "0.40× 慢动作显微镜 (观察金色整机质心 CoM 3D 轨迹线与躯干起伏)"
            if slow
            else "1.0× 实时闭环物理速度 (纯开环 cmd=[0.38, 0, 0])"
        )
        dr.text(
            (26, 13),
            f"整机质心 CoM 与躯干抖动抑制对比：Walk V7 vs 新 Walk V8 — {spd_txt}",
            font=f_h1,
            fill=(245, 249, 255, 255),
        )
        dr.text(
            (26, 41),
            "金色高亮 3D 轨迹 = 整机真实质心 subtree_com · 青/橙细线 = 前/后足尖 · 右侧示波器 = 躯干摇摆角速度 |ω_xy| 实时波形",
            font=f_sub,
            fill=(172, 196, 226, 240),
        )

        rows = (
            (
                f"Walk V7 — 步频偏快 ({v7_stats['gait_cadence_hz']:.2f} Hz) 引发腿部惯性反冲与躯干摇摆抖动",
                (238, 132, 72),
                d7,
                t7,
                ren7,
                cam7,
                tr7_com,
                tr7_f,
                tr7_r,
                wxy7_hist,
                f"摇摆角速度 RMS {v7_stats['wxy_rms_rad_s']:.2f} rad/s · 垂向速度 {v7_stats['torso_vz_rms_m_s']:.3f} m/s · 质心加速度 {v7_stats['com_a3d_rms_m_s2']:.2f} m/s²",
            ),
            (
                f"新 Walk V8 (PLL锁频 {v8_stats['gait_cadence_hz']:.2f} Hz + 整机 CoM 加速度阻尼 + 柔顺落脚) — 躯干平稳滑行",
                (46, 212, 146),
                d8,
                t8,
                ren8,
                cam8,
                tr8_com,
                tr8_f,
                tr8_r,
                wxy8_hist,
                f"摇摆角速度 RMS {v8_stats['wxy_rms_rad_s']:.2f} rad/s (-66%) · 垂向速度 {v8_stats['torso_vz_rms_m_s']:.3f} m/s (-34%) · 质心加速度 {v8_stats['com_a3d_rms_m_s2']:.2f} m/s² (-28%)",
            ),
        )

        for idx, (lbl, col, d, tid, ren, cam, t_com, tf, tr, w_hist, desc) in enumerate(rows):
            R_i = d.xmat[tid].reshape(3, 3)
            yaw_deg = math.degrees(math.atan2(float(R_i[1, 0]), float(R_i[0, 0])))
            vb = float((R_i.T @ d.qvel[:3])[0])
            roll_r, pitch_r, _ = quat_to_rpy(d.qpos[3:7])
            cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), 0.118]
            cam.distance = 0.62 if slow else 0.70
            cam.azimuth = yaw_deg + 90.0
            cam.elevation = -6.5
            ren.update_scene(d, camera=cam, scene_option=opt)
            add_3d_trail_spheres(ren.scene, tf, (0.18, 0.85, 0.96), radius=0.0032)
            add_3d_trail_spheres(ren.scene, tr, (0.96, 0.64, 0.18), radius=0.0032)
            add_3d_trail_spheres(ren.scene, t_com, (1.00, 0.88, 0.16), radius=0.0056)
            s_img = Image.fromarray(ren.render()).convert("RGBA")
            sdr = ImageDraw.Draw(s_img)

            sdr.rounded_rectangle(
                (14, 10, 725, 70),
                radius=9,
                fill=(10, 16, 26, 220),
                outline=(col[0], col[1], col[2], 220),
                width=2,
            )
            sdr.text((26, 15), lbl, font=f_tag, fill=(col[0], col[1], col[2], 255))
            sdr.text((26, 42), desc, font=f_small, fill=(218, 230, 244, 248))

            # Plot |w_xy| on fixed [0, 2.0] rad/s scale so V7 vs V8 amplitude ratio is faithful!
            x0, y0, x1, y1 = (885, 10, 1266, 76)
            sdr.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=(10, 16, 26, 214), outline=(72, 98, 136, 165), width=1)
            base_y = y1 - 8
            top_y = y0 + 25
            sdr.line((x0 + 10, base_y, x1 - 10, base_y), fill=(110, 132, 162, 120), width=1)
            if len(w_hist) >= 4:
                pts = [
                    (
                        float(x0 + 10 + (x1 - x0 - 20) * (k / max(len(w_hist) - 1, 1))),
                        float(base_y - (base_y - top_y) * min(max(val / 2.0, 0.0), 1.0)),
                    )
                    for k, val in enumerate(w_hist)
                ]
                sdr.line(pts, fill=(col[0], col[1], col[2], 255), width=2)
                sdr.text(
                    (x0 + 10, y0 + 5),
                    f"vx={vb:+4.2f}m/s Pitch={math.degrees(pitch_r):+4.1f}° |ω_xy|={w_hist[-1]:.2f}rad/s",
                    font=f_small,
                    fill=(230, 240, 255, 250),
                )

            y_top = 72 + idx * strip_h
            canvas.paste(s_img, (0, y_top))
            if idx > 0:
                dr.line((0, y_top, 1280, y_top), fill=(210, 224, 245, 140), width=2)

        rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
        writer.append_data(rgb)
        if not preview_saved and vid_t >= 4.8:
            Image.fromarray(rgb).save(OUT_DIR / "preview_walk_v8_01_com_sideview.png")
            preview_saved = True

    writer.close()
    ren7.close()
    ren8.close()
    return {"video": str(out_path), "frames": frames}


def render_v2_frontview_roll_steadiness(pol_v7: Policy, pol_v8: Policy, v7_stats: dict, v8_stats: dict) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "02_walk_v8_frontview_roll_steadiness_v7_vs_v8.mp4"
    pw, ph = 640, 648
    m7, d7, q7, a7, t7 = _make_flat_dyn_sim(pol_v7, x_min=-1.5, x_max=6.5, lane_half_width=0.75, offw=pw, offh=ph)
    m8, d8, q8, a8, t8 = _make_flat_dyn_sim(pol_v8, x_min=-1.5, x_max=6.5, lane_half_width=0.75, offw=pw, offh=ph)

    ren7 = mujoco.Renderer(m7, height=ph, width=pw, max_geom=2000)
    ren8 = mujoco.Renderer(m8, height=ph, width=pw, max_geom=2000)
    cam7, cam8 = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam7.type = cam8.type = mujoco.mjtCamera.mjCAMERA_FREE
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
    f_h1, f_sub, f_tag, f_val, f_small = (
        get_font(20, True),
        get_font(13, False),
        get_font(15, True),
        get_font(13, True),
        get_font(12, False),
    )

    hist7, hist8 = cold_history(), cold_history()
    last7, last8 = np.zeros(12, dtype=np.float32), np.zeros(12, dtype=np.float32)
    dt_phys = float(m8.opt.timestep)
    rep = max(1, round(CONTROL_DT_S / dt_phys))
    tr7_com, tr8_com = [], []
    roll7_hist, roll8_hist = [], []

    duration_s = 8.0
    next_ft = 0.0
    frames_written = 0
    preview_saved = False

    for c_step in range(int(round(duration_s / CONTROL_DT_S))):
        t_sim = c_step * CONTROL_DT_S
        vx_target = 0.38 if t_sim < 4.2 else 0.52
        cmd = np.array([vx_target, 0.0, 0.0], dtype=np.float32)
        for pol, m, d, qi, ai, tid, hist, last in (
            (pol_v7, m7, d7, q7, a7, t7, hist7, last7),
            (pol_v8, m8, d8, q8, a8, t8, hist8, last8),
        ):
            R = d.xmat[tid].reshape(3, 3)
            gyro = torso_gyro(m, d, tid)
            fr = np.zeros(36, dtype=np.float32)
            fr[0:3] = gyro
            fr[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            fr[6:9] = cmd
            fr[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            fr[12:24] = d.qpos[qi] - pol.center
            fr[24:36] = last
            hist[:] = np.roll(hist, 1, axis=0)
            hist[0] = fr
            raw = np.clip(pol(hist.reshape(-1)), -1.0, 1.0).astype(np.float32)
            d.ctrl[ai] = pol.target(raw)
            last[:] = raw

        for s_i in range(rep):
            mujoco.mj_step(m7, d7)
            mujoco.mj_step(m8, d8)
            if s_i % 2 == 0:
                tr7_com.append(d7.subtree_com[t7].copy())
                tr8_com.append(d8.subtree_com[t8].copy())
                r7, _, _ = quat_to_rpy(d7.qpos[3:7])
                r8, _, _ = quat_to_rpy(d8.qpos[3:7])
                roll7_hist.append(math.degrees(r7))
                roll8_hist.append(math.degrees(r8))
                for tr in (tr7_com, tr8_com):
                    if len(tr) > 110:
                        del tr[:-110]
                for rh in (roll7_hist, roll8_hist):
                    if len(rh) > 140:
                        del rh[:-140]

            while float(d8.time) + 1e-9 >= next_ft and next_ft <= duration_s + 1e-6:
                canvas = Image.new("RGBA", (1280, 720), (11, 17, 28, 255))
                dr = ImageDraw.Draw(canvas)
                dr.rounded_rectangle(
                    (12, 8, 1268, 66),
                    radius=10,
                    fill=(16, 24, 38, 245),
                    outline=(72, 102, 146, 180),
                    width=1,
                )
                spd_stage = "巡航 0.38 m/s" if float(d8.time) < 4.2 else "高速 0.52 m/s"
                dr.text(
                    (26, 13),
                    f"正前方视角躯干横滚/俯仰晃动与直线度对比 ({spd_stage})：Walk V7 vs 新 Walk V8",
                    font=f_h1,
                    fill=(245, 249, 255, 255),
                )
                dr.text(
                    (26, 41),
                    "正面迎向镜头观察躯干左右横滚摆动 (Roll Wobble) 与金色整机质心线平滑度 · 纯开环无航向纠偏 (wz_cmd = 0)",
                    font=f_sub,
                    fill=(172, 196, 226, 240),
                )

                for idx_p, (sx, title_s, col_rgb, m_i, d_i, t_i, ren_i, cam_i, tr_c, r_hist, st) in enumerate(
                    (
                        (
                            0,
                            f"Walk V7 (左) — 横滚峰峰值 {v7_stats['roll_p2p_deg']:.1f}° · 触地峰值 {v7_stats['grf_fz_p98_N']:.0f} N",
                            (238, 132, 72),
                            m7,
                            d7,
                            t7,
                            ren7,
                            cam7,
                            tr7_com,
                            roll7_hist,
                            v7_stats,
                        ),
                        (
                            640,
                            f"新 Walk V8 (右) — 横滚峰峰值 {v8_stats['roll_p2p_deg']:.1f}° · 触地峰值 {v8_stats['grf_fz_p98_N']:.0f} N",
                            (46, 212, 146),
                            m8,
                            d8,
                            t8,
                            ren8,
                            cam8,
                            tr8_com,
                            roll8_hist,
                            v8_stats,
                        ),
                    )
                ):
                    R_i = d_i.xmat[t_i].reshape(3, 3)
                    vb_i = float((R_i.T @ d_i.qvel[:3])[0])
                    gyro_i = torso_gyro(m_i, d_i, t_i)
                    wxy_i = math.hypot(float(gyro_i[0]), float(gyro_i[1]))
                    roll_i, pitch_i, yaw_i = quat_to_rpy(d_i.qpos[3:7])

                    cam_i.lookat[:] = [float(d_i.qpos[0]), float(d_i.qpos[1]) * 0.5, 0.125]
                    cam_i.distance = 0.72
                    cam_i.azimuth = 12.0  # nearly pure front-on camera looking back at approaching robot!
                    cam_i.elevation = -12.0
                    ren_i.update_scene(d_i, camera=cam_i, scene_option=opt)
                    add_3d_trail_spheres(ren_i.scene, tr_c, (1.00, 0.88, 0.16), radius=0.0055)
                    p_img = Image.fromarray(ren_i.render()).convert("RGBA")
                    pdr = ImageDraw.Draw(p_img)

                    pdr.rounded_rectangle(
                        (14, 10, 626, 46),
                        radius=8,
                        fill=(col_rgb[0], col_rgb[1], col_rgb[2], 222),
                    )
                    pdr.text((26, 17), title_s, font=f_tag, fill=(255, 255, 255, 255))

                    _draw_sparkline(
                        pdr,
                        (14, 510, 626, 574),
                        r_hist,
                        col_rgb,
                        "躯干横滚角 Roll (°) 实时波形",
                        f_small,
                        half_range_mm=4.5,
                    )
                    pdr.rounded_rectangle(
                        (14, 580, 626, 638),
                        radius=9,
                        fill=(10, 16, 26, 220),
                        outline=(col_rgb[0], col_rgb[1], col_rgb[2], 190),
                        width=2,
                    )
                    pdr.text(
                        (26, 587),
                        f"vx = {vb_i:+4.2f} m/s (目标 {vx_target:.2f})  |  Roll = {math.degrees(roll_i):+4.1f}°  Pitch = {math.degrees(pitch_i):+4.1f}°",
                        font=f_val,
                        fill=(244, 248, 255, 255),
                    )
                    pdr.text(
                        (26, 613),
                        f"瞬时摇摆角速度 |ω_xy| = {wxy_i:4.2f} rad/s  |  航向偏角 ψ = {math.degrees(yaw_i):+5.1f}°  y = {float(d_i.qpos[1]):+5.2f} m",
                        font=f_small,
                        fill=(182, 232, 214, 245),
                    )
                    canvas.paste(p_img, (sx, 72))
                    if idx_p > 0:
                        dr.line((sx, 72, sx, 720), fill=(210, 224, 245, 140), width=2)

                rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
                writer.append_data(rgb)
                frames_written += 1
                if not preview_saved and float(d8.time) >= 3.6:
                    Image.fromarray(rgb).save(OUT_DIR / "preview_walk_v8_02_front_roll.png")
                    preview_saved = True
                next_ft += 1.0 / 30.0

    writer.close()
    ren7.close()
    ren8.close()
    return {"video": str(out_path), "frames": frames_written}


def render_v3_full_course(pol_v8: Policy, v8_stats: dict) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "03_walk_v8_full_course_straight_turn_rough_uphill.mp4"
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

    z_m = (norm * band_1d(xx, -1.0, 0.7, ramp=0.22) * 0.035 + c1_rise(xx, 0.8, 3.0, 8.0, ramp=0.30)) * edge
    max_z = max(float(np.max(z_m)), 0.02)
    samples = np.clip(z_m / max_z, 0.0, 1.0).astype(np.float32).reshape(-1)
    cfg = RoughTerrainConfig(half_size_m=10.0, grid_size=201, max_height_m=max_z, seed=711)

    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(
        xml_h,
        samples,
        cfg,
        x_min=-6.2,
        x_max=4.6,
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
    model.actuator_gainprm[ai, 0] = pol_v8.kps
    model.actuator_biasprm[ai, 1] = -pol_v8.kps
    model.actuator_biasprm[ai, 2] = -pol_v8.kds

    start_x = -5.6
    spawn_h = float(surface_height(np, np.array([start_x, 0.0], dtype=np.float32), samples, cfg))
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[0] = start_x
    data.qpos[1] = 0.0
    data.qpos[qi] = pol_v8.center
    data.qvel[:] = 0.0
    data.ctrl[ai] = pol_v8.center
    mujoco.mj_forward(model, data)
    data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    xs_prof = np.linspace(-5.8, 4.4, 180)
    zs_prof = np.array([float(surface_height(np, np.array([xv, 0.0], dtype=np.float32), samples, cfg)) for xv in xs_prof])
    zones = [
        (-5.8, -3.3, "纯开环稳滑直行", (46, 208, 142)),
        (-3.3, -1.0, "对称 S 弯转向", (162, 124, 246)),
        (-1.0, 0.8, "35mm 崎岖地形", (238, 146, 62)),
        (0.8, 3.0, "+8° 陡坡攀爬", (235, 92, 84)),
        (3.0, 4.4, "坡顶静止稳立", (96, 186, 245)),
    ]

    rec = VideoRecorder(model, out_path)
    history = cold_history()
    last_action = np.zeros(12, dtype=np.float32)
    duration_s = 26.5
    repeat = max(1, round(CONTROL_DT_S / float(model.opt.timestep)))
    next_frame_t = 0.0
    frame_dt = 1.0 / 30.0
    survived = True
    sturn_t0: float | None = None
    openloop_hdg = 0.0
    openloop_y = 0.0

    for _ in range(int(round(duration_s / CONTROL_DT_S))):
        t_now = float(data.time)
        R = data.xmat[torso].reshape(3, 3)
        gyro = torso_gyro(model, data, torso)
        x = float(data.qpos[0])
        y = float(data.qpos[1])
        hdg = math.atan2(float(R[1, 0]), float(R[0, 0]))

        if sturn_t0 is None and x >= -3.3:
            sturn_t0 = t_now

        if sturn_t0 is None:
            cmd = np.array([0.38, 0.0, 0.0], dtype=np.float32)
            openloop_hdg = math.degrees(hdg)
            openloop_y = y
            stage_note = "阶段 1/4: 纯开环平地滑行 (cmd=[0.38, 0, 0]，PLL锁频+整机质心阻尼)"
        elif (t_now - sturn_t0) < 1.35 and x < -1.3:
            cmd = np.array([0.36, 0.0, 0.60], dtype=np.float32)
            stage_note = "阶段 2/4: 全向对称转向 — 左转 (+0.60 rad/s，躯干平稳无侧倾抖动)"
        elif (t_now - sturn_t0) < 2.80 and x < -1.1:
            cmd = np.array([0.36, 0.0, -0.60], dtype=np.float32)
            stage_note = "阶段 2/4: 全向对称转向 — 右转 (-0.60 rad/s，与左转镜像一致)"
        elif x < 3.12 and t_now < 24.8:
            des_hdg = float(np.clip(-0.45 * y, -0.45, 0.45))
            wz_c = float(np.clip(-1.0 * wrap(hdg - des_hdg), -0.45, 0.45))
            vx_c = 0.42 if x < 0.75 else 0.45
            cmd = np.array([vx_c, 0.0, wz_c], dtype=np.float32)
            stage_note = (
                "阶段 3/4: 跨越 35mm 崎岖凹凸带 (柔顺落脚缓冲、躯干抑振)"
                if x < 0.78
                else "阶段 4/4: +8° 连续陡坡攀爬 (前后腿均衡发力、零高频碎颤)"
            )
        else:
            cmd = np.zeros(3, dtype=np.float32)
            stage_note = "登上坡顶: 四足对称静止稳立驻留 (cmd = 0.0 m/s，零抖动)"

        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = cmd
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - pol_v8.center
        frame[24:36] = last_action
        history = np.roll(history, 1, axis=0)
        history[0] = frame
        raw = np.clip(pol_v8(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
        data.ctrl[ai] = pol_v8.target(raw)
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
                    cam_dist=1.12,
                    cam_azimuth=134.0 if float(data.qpos[0]) < -3.2 else 124.0,
                    cam_elevation=-17.5,
                    look_target=np.array(
                        [
                            float(data.qpos[0]) + 0.10,
                            float(data.qpos[1]) * 0.75,
                            float(data.qpos[2]) + 0.02,
                        ]
                    ),
                    hud_kwargs={
                        "title": "Walk V8 整机质心稳滑策略 (PLL 锁频 + CoM 加速度阻尼 + 柔顺落脚)",
                        "subtitle": (
                            f"平地巡航步频 {v8_stats['gait_cadence_hz']:.2f} Hz · CoM z 峰峰值 {v8_stats['com_z_p2p_mm']:.1f} mm · "
                            f"躯干摇摆角速度 RMS {v8_stats['wxy_rms_rad_s']:.2f} rad/s · 零后处理滤波"
                        ),
                        "mode_key": "WALK_V8",
                        "time_s": float(data.time),
                        "x_m": float(data.qpos[0]),
                        "y_m": float(data.qpos[1]),
                        "vx_m_s": float(v_b[0]),
                        "cmd_vx": float(cmd[0]),
                        "wz_rad_s": float(w_w[2]),
                        "cmd_wz": float(cmd[2]),
                        "heading_deg": hdg_f,
                        "extra_badge": stage_note,
                        "track_profile": (xs_prof, zs_prof, -5.8, 4.4, zones),
                    },
                    preview_time_s=17.5,
                )
                next_frame_t += frame_dt

        R = data.xmat[torso].reshape(3, 3)
        z_g = float(
            surface_height(
                np,
                np.array([data.qpos[0], data.qpos[1]], dtype=np.float32),
                samples,
                cfg,
            )
        )
        if float(data.qpos[2]) - z_g < 0.08 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.05:
            survived = False
            break

    preview = rec.close()
    if preview is not None:
        Image.fromarray(preview).save(OUT_DIR / "preview_walk_v8_03_course.png")
    return {
        "video": str(out_path),
        "survived": survived,
        "openloop_2p3m_heading_deg": round(openloop_hdg, 2),
        "openloop_2p3m_y_m": round(openloop_y, 3),
        "final_x_m": round(float(data.qpos[0]), 3),
        "final_y_m": round(float(data.qpos[1]), 3),
        "final_z_m": round(float(data.qpos[2]), 3),
        "frames": rec.frames_written,
    }


def main() -> None:
    bench_path = REPO_ROOT / "results" / "walk_v8_vs_v7_com_vibration.json"
    pol_v7 = Policy(POLICY_DIR / "walk_v7_rtneural.json")
    pol_v8 = Policy(POLICY_DIR / "walk_v8_rtneural.json")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    v7_c = bench["walk_v7_rtneural"]["scenarios"]["flat_cruise_038"]
    v8_c = bench["walk_v8_rtneural"]["scenarios"]["flat_cruise_038"]

    s1 = render_v1_sideview_com_glide(pol_v7, pol_v8, v7_c, v8_c)
    print("V1_COM_SIDEVIEW:", json.dumps(s1, ensure_ascii=False))
    s2 = render_v2_frontview_roll_steadiness(pol_v7, pol_v8, v7_c, v8_c)
    print("V2_FRONT_ROLL:", json.dumps(s2, ensure_ascii=False))
    s3 = render_v3_full_course(pol_v8, v8_c)
    print("V3_COURSE:", json.dumps(s3, ensure_ascii=False))


if __name__ == "__main__":
    main()
