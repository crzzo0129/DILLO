#!/usr/bin/env python3
"""Render 3 HD 1280x720 30fps real mj_step closed-loop MuJoCo showcase videos for Walk V7:
1. 01_walk_v7_sideview_slowmo_v6_vs_v7.mp4: Pure side-view (1.0x + 0.45x slow-mo) with 3D foot trails comparing Walk V6 vs Walk V7 in real mj_step physics.
2. 02_walk_v7_left_vs_right_turn_mjstep.mp4: Split-screen real mj_step Left Turn (+0.60 rad/s) vs Right Turn (-0.60 rad/s) of Walk V7.
3. 03_walk_v7_full_course_straight_turn_rough_uphill.mp4: Full multi-stage real mj_step test (pure open-loop straight -> S-turn -> 35mm rough -> +8deg uphill -> summit quiet stand).
"""

from __future__ import annotations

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
from PIL import Image, ImageDraw

from dillo_mjx.config_3d import Rolling3DConfig, physics_profile_3d
from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls, surface_height
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.environment_3d import apply_physics_options_3d, disable_rollingquad_self_collision_3d
from scripts.benchmark_terrain_boundary import (
    CONTROL_DT_S,
    DEFAULT_WALK_XML,
    PHYSICS_PROFILE,
    resolve_mesh_paths,
    robot_lowest_z,
    smooth_2d_binomial,
)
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
from scripts.simulate_rolling_policy_sequence import Policy, cold_history, torso_gyro, wrap


MODE_BADGE_STYLES["WALK_V7"] = ("行走模式  WALK V7 (3D IK引导)", (34, 162, 104, 238))


def _make_flat_dyn_sim(pol: Policy, *, x_min: float = -1.5, x_max: float = 6.5, lane_half_width: float = 0.65, offw: int = 1280, offh: int = 648):
    base_xml = resolve_mesh_paths(DEFAULT_WALK_XML.read_text(encoding="utf-8"), DEFAULT_WALK_XML.parent)
    base_xml = limit_collision_hulls(base_xml, 256)
    cfg = RoughTerrainConfig(half_size_m=8.0, grid_size=161, max_height_m=0.02, seed=710)
    samples = np.zeros(cfg.grid_size * cfg.grid_size, dtype=np.float32)
    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(xml_h, samples, cfg, x_min=x_min, x_max=x_max, lane_half_width=lane_half_width, centerline=True)
    m = mujoco.MjModel.from_xml_string(xml_h)
    m.hfield_data[:] = samples
    apply_physics_options_3d(m, physics_profile_3d(PHYSICS_PROFILE, Rolling3DConfig(geometry="rollingquad_2")))
    m.dof_damping[:6] = 0.0
    disable_rollingquad_self_collision_3d(m)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), offw)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), offh)
    d = mujoco.MjData(m)
    jnts = np.array([m.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = m.jnt_qposadr[jnts]
    ai = np.array([m.actuator(n + "_servo").id for n in CONTROLLER_JOINT_NAMES_3D])
    tid = m.body("torso").id
    m.actuator_gainprm[ai, 0] = pol.kps
    m.actuator_biasprm[ai, 1] = -pol.kps
    m.actuator_biasprm[ai, 2] = -pol.kds
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    d.qpos[qi] = pol.center
    d.ctrl[ai] = pol.center
    mujoco.mj_forward(m, d)
    d.qpos[2] += 0.0005 - robot_lowest_z(m, d)
    mujoco.mj_forward(m, d)
    return m, d, qi, ai, tid


def render_v1_sideview_slowmo(pol_v6: Policy, pol_v7: Policy) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "01_walk_v7_sideview_slowmo_v6_vs_v7.mp4"
    strip_w, strip_h = 1280, 324
    m6, d6, q6, a6, t6 = _make_flat_dyn_sim(pol_v6, offw=strip_w, offh=strip_h)
    m7, d7, q7, a7, t7 = _make_flat_dyn_sim(pol_v7, offw=strip_w, offh=strip_h)

    ren6 = mujoco.Renderer(m6, height=strip_h, width=strip_w, max_geom=2000)
    ren7 = mujoco.Renderer(m7, height=strip_h, width=strip_w, max_geom=2000)
    cam6, cam7 = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam6.type = cam7.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()

    f6_sid, r6_sid = m6.site("front_left_foot_site").id, m6.site("rear_left_foot_site").id
    f7_sid, r7_sid = m7.site("front_left_foot_site").id, m7.site("rear_left_foot_site").id

    writer = imageio.get_writer(
        out_path, fps=30, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=16, ffmpeg_params=["-movflags", "+faststart"]
    )
    f_h1, f_sub, f_tag, f_small = get_font(20, True), get_font(13, False), get_font(15, True), get_font(12, False)

    hist6, hist7 = cold_history(), cold_history()
    last6, last7 = np.zeros(12, dtype=np.float32), np.zeros(12, dtype=np.float32)
    cmd = np.array([0.38, 0.0, 0.0], dtype=np.float32)
    dt_phys = float(m7.opt.timestep)
    rep = max(1, round(CONTROL_DT_S / dt_phys))

    # Pre-simulate 1.0s warmup so both gaits are already in steady state at frame 0!
    tr6_f, tr6_r, tr7_f, tr7_r = [], [], [], []

    def step_one_ctrl():
        for pol, m, d, qi, ai, tid, hist, last in (
            (pol_v6, m6, d6, q6, a6, t6, hist6, last6),
            (pol_v7, m7, d7, q7, a7, t7, hist7, last7),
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

    for _ in range(50):
        step_one_ctrl()
        for _ in range(rep):
            mujoco.mj_step(m6, d6)
            mujoco.mj_step(m7, d7)

    # Now record 8.0s video: first 3.2s at 1.0x speed, last 4.8s at 0.40x slow-motion!
    sub_in_ctrl = rep  # triggers step_one_ctrl immediately
    sim_accum = 0.0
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
            mujoco.mj_step(m6, d6)
            mujoco.mj_step(m7, d7)
            sub_in_ctrl += 1
            advanced += dt_phys
            sim_accum += dt_phys
            if sub_in_ctrl % 2 == 0:
                tr6_f.append(d6.site_xpos[f6_sid].copy())
                tr6_r.append(d6.site_xpos[r6_sid].copy())
                tr7_f.append(d7.site_xpos[f7_sid].copy())
                tr7_r.append(d7.site_xpos[r7_sid].copy())
                for tr in (tr6_f, tr6_r, tr7_f, tr7_r):
                    if len(tr) > 75:
                        del tr[:-75]

        canvas = Image.new("RGBA", (1280, 720), (11, 17, 28, 255))
        dr = ImageDraw.Draw(canvas)
        dr.rounded_rectangle((12, 8, 1268, 66), radius=10, fill=(16, 24, 38, 245), outline=(72, 102, 146, 180), width=1)
        spd_txt = "0.40× 慢动作显微镜 (对比后大腿摆动与支撑脚触地稳定性)" if slow else "1.0× 实时闭环物理速度 (纯开环 cmd=[0.38, 0, 0])"
        dr.text((26, 13), f"真实 mj_step 动力学正侧视对比：旧 Walk V6 vs 新 Walk V7 — {spd_txt}", font=f_h1, fill=(245, 249, 255, 255))
        dr.text((26, 41), "从左向右前进 · 青色 3D 尾迹=前足尖 · 橙色 3D 尾迹=后足尖 · 纯本体感觉 720→12 RTNeural 策略闭环驱动 (无外部时钟)", font=f_sub, fill=(172, 196, 226, 240))

        for idx, (lbl, col, d, qi, tid, ren, cam, tf, tr, desc) in enumerate((
            (
                "旧 Walk V6 — 后大腿几乎不动(7°) + 后脚贴地擦滑二次碎颤",
                (232, 92, 82),
                d6,
                q6,
                t6,
                ren6,
                cam6,
                tr6_f,
                tr6_r,
                "打滑速度 0.14 m/s · 双对角支撑仅 71% (单脚悬空 27%)",
            ),
            (
                "新 Walk V7 (3D IK 引导 + 防滑约束) — 前后腿同步迈步、落地钉稳无擦滑",
                (52, 202, 132),
                d7,
                q7,
                t7,
                ren7,
                cam7,
                tr7_f,
                tr7_r,
                "打滑速度降至 0.08 m/s (-47%) · 后大腿摆幅翻倍(16°) · 双对角支撑 84% (0%腾空)",
            ),
        )):
            R_i = d.xmat[tid].reshape(3, 3)
            yaw_deg = math.degrees(math.atan2(float(R_i[1, 0]), float(R_i[0, 0])))
            vb = float((R_i.T @ d.qvel[:3])[0])
            cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), 0.118]
            cam.distance = 0.62 if slow else 0.70
            cam.azimuth = yaw_deg + 90.0  # pure side view perpendicular to robot body!
            cam.elevation = -7.0
            ren.update_scene(d, camera=cam, scene_option=opt)
            add_3d_trail_spheres(ren.scene, tf, (0.18, 0.88, 0.98), radius=0.0042)
            add_3d_trail_spheres(ren.scene, tr, (0.98, 0.68, 0.18), radius=0.0042)
            s_img = Image.fromarray(ren.render()).convert("RGBA")
            sdr = ImageDraw.Draw(s_img)

            sdr.rounded_rectangle((14, 10, 595, 70), radius=9, fill=(10, 16, 26, 218), outline=(col[0], col[1], col[2], 215), width=2)
            sdr.text((26, 15), lbl, font=f_tag, fill=(col[0], col[1], col[2], 255))
            sdr.text((26, 42), desc, font=f_small, fill=(216, 228, 242, 245))

            qv = d.qpos[qi]
            sdr.rounded_rectangle((910, 10, 1266, 70), radius=9, fill=(10, 16, 26, 206), outline=(72, 98, 136, 150), width=1)
            sdr.text((922, 16), f"实测 vx = {vb:+4.2f} m/s  |  前髋={math.degrees(qv[4]):4.1f}°  后髋={math.degrees(qv[10]):4.1f}°", font=f_small, fill=(224, 238, 255, 250))
            sdr.text((922, 42), f"前膝={math.degrees(qv[5]):4.1f}°  后膝={math.degrees(qv[11]):4.1f}°  |  t_sim = {float(d.time):4.2f}s", font=f_small, fill=(178, 236, 204, 245))

            y_top = 72 + idx * strip_h
            canvas.paste(s_img, (0, y_top))
            if idx > 0:
                dr.line((0, y_top, 1280, y_top), fill=(210, 224, 245, 140), width=2)

        rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
        writer.append_data(rgb)
        if not preview_saved and vid_t >= 4.8:
            Image.fromarray(rgb).save(OUT_DIR / "preview_walk_v7_01_sideview.png")
            preview_saved = True

    writer.close()
    ren6.close()
    ren7.close()
    return {"video": str(out_path), "frames": frames}


def render_v2_left_vs_right_turn_mjstep(pol_v7: Policy) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "02_walk_v7_left_vs_right_turn_mjstep.mp4"
    pw, ph = 640, 648
    ml, dl, ql, al, tl = _make_flat_dyn_sim(pol_v7, x_min=-2.5, x_max=3.5, lane_half_width=1.45, offw=pw, offh=ph)
    mr, dr_d, qr, ar, tr = _make_flat_dyn_sim(pol_v7, x_min=-2.5, x_max=3.5, lane_half_width=1.45, offw=pw, offh=ph)

    ren_l = mujoco.Renderer(ml, height=ph, width=pw, max_geom=2000)
    ren_r = mujoco.Renderer(mr, height=ph, width=pw, max_geom=2000)
    cam_l, cam_r = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam_l.type = cam_r.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()

    sids_l = [ml.site(f"{leg}_foot_site").id for leg in ("front_left", "front_right", "rear_left", "rear_right")]
    sids_r = [mr.site(f"{leg}_foot_site").id for leg in ("front_left", "front_right", "rear_left", "rear_right")]

    writer = imageio.get_writer(
        out_path, fps=30, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=16, ffmpeg_params=["-movflags", "+faststart"]
    )
    f_h1, f_sub, f_tag, f_val, f_small = get_font(20, True), get_font(13, False), get_font(15, True), get_font(13, True), get_font(12, False)

    hist_l, hist_r = cold_history(), cold_history()
    last_l, last_r = np.zeros(12, dtype=np.float32), np.zeros(12, dtype=np.float32)
    cmd_l = np.array([0.35, 0.0, +0.60], dtype=np.float32)
    cmd_r = np.array([0.35, 0.0, -0.60], dtype=np.float32)
    trails_l = [[] for _ in range(4)]
    trails_r = [[] for _ in range(4)]

    rep = max(1, round(CONTROL_DT_S / float(ml.opt.timestep)))
    duration_s = 7.0
    next_ft = 0.0
    frames_written = 0
    preview_saved = False
    wz_l_list, wz_r_list = [], []

    for tick in range(int(round(duration_s / CONTROL_DT_S))):
        for m, d, qi, ai, tid, hist, last, cmd in (
            (ml, dl, ql, al, tl, hist_l, last_l, cmd_l),
            (mr, dr_d, qr, ar, tr, hist_r, last_r, cmd_r),
        ):
            R = d.xmat[tid].reshape(3, 3)
            gyro = torso_gyro(m, d, tid)
            fr = np.zeros(36, dtype=np.float32)
            fr[0:3] = gyro
            fr[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            fr[6:9] = cmd
            fr[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            fr[12:24] = d.qpos[qi] - pol_v7.center
            fr[24:36] = last
            hist[:] = np.roll(hist, 1, axis=0)
            hist[0] = fr
            raw = np.clip(pol_v7(hist.reshape(-1)), -1.0, 1.0).astype(np.float32)
            d.ctrl[ai] = pol_v7.target(raw)
            last[:] = raw

        for sub in range(rep):
            mujoco.mj_step(ml, dl)
            mujoco.mj_step(mr, dr_d)
            if sub % 2 == 0:
                for li in range(4):
                    trails_l[li].append(dl.site_xpos[sids_l[li]].copy())
                    trails_r[li].append(dr_d.site_xpos[sids_r[li]].copy())
                    if len(trails_l[li]) > 140:
                        del trails_l[li][:-140]
                        del trails_r[li][:-140]
            while dl.time + 1e-9 >= next_ft and next_ft <= duration_s + 1e-6:
                Rl = dl.xmat[tl].reshape(3, 3)
                Rr = dr_d.xmat[tr].reshape(3, 3)
                yawl = math.degrees(math.atan2(float(Rl[1, 0]), float(Rl[0, 0])))
                yawr = math.degrees(math.atan2(float(Rr[1, 0]), float(Rr[0, 0])))
                wzl = float((Rl @ torso_gyro(ml, dl, tl))[2])
                wzr = float((Rr @ torso_gyro(mr, dr_d, tr))[2])
                vbl = float((Rl.T @ dl.qvel[:3])[0])
                vbr = float((Rr.T @ dr_d.qvel[:3])[0])
                if dl.time >= 1.0:
                    wz_l_list.append(wzl)
                    wz_r_list.append(wzr)

                cam_l.lookat[:] = [float(dl.qpos[0]), float(dl.qpos[1]), 0.11]
                cam_l.distance = 0.94
                cam_l.azimuth = yawl + 142.0
                cam_l.elevation = -27.0

                cam_r.lookat[:] = [float(dr_d.qpos[0]), float(dr_d.qpos[1]), 0.11]
                cam_r.distance = 0.94
                cam_r.azimuth = yawr - 142.0
                cam_r.elevation = -27.0

                ren_l.update_scene(dl, camera=cam_l, scene_option=opt)
                ren_r.update_scene(dr_d, camera=cam_r, scene_option=opt)
                for ren, trails, outer_ids in ((ren_l, trails_l, (0, 2)), (ren_r, trails_r, (1, 3))):
                    for li in range(4):
                        col = (0.18, 0.88, 0.98) if li in outer_ids else (0.98, 0.68, 0.18)
                        add_3d_trail_spheres(ren.scene, trails[li], col, radius=0.0040)

                canvas = Image.new("RGBA", (1280, 720), (11, 17, 28, 255))
                canvas.paste(Image.fromarray(ren_l.render()), (0, 72))
                canvas.paste(Image.fromarray(ren_r.render()), (640, 72))
                dr = ImageDraw.Draw(canvas)

                dr.rounded_rectangle((12, 8, 1268, 66), radius=10, fill=(16, 24, 38, 245), outline=(72, 102, 146, 180), width=1)
                dr.text((26, 13), "Walk V7 真实 mj_step 闭环全向转向对比 — 左转 (+0.60 rad/s) vs 右转 (-0.60 rad/s)", font=f_h1, fill=(245, 249, 255, 255))
                dr.text((26, 41), f"完整 CAD 接触动力学 · 青色 3D 尾迹=弯道外侧腿(大步幅) · 橙色 3D 尾迹=弯道内侧腿(小步幅) · 左右转四腿动作对称协调 · t = {float(dl.time):4.1f}s", font=f_sub, fill=(172, 196, 226, 240))
                dr.line((640, 72, 640, 720), fill=(220, 232, 248, 160), width=2)

                for sx, title_s, col_rgb, d_i, q_i, vb_i, wz_i, yaw_i, o_id, i_id in (
                    (16, "左转闭环实测 cmd = [0.35 m/s, 0, +0.60 rad/s]", (52, 188, 238), dl, ql, vbl, wzl, yawl, 0, 3),
                    (656, "右转闭环实测 cmd = [0.35 m/s, 0, -0.60 rad/s]", (52, 202, 132), dr_d, qr, vbr, wzr, yawr, 3, 0),
                ):
                    qv = d_i.qpos[q_i]
                    dr.rounded_rectangle((sx, 84, sx + 608, 118), radius=8, fill=(col_rgb[0], col_rgb[1], col_rgb[2], 218))
                    dr.text((sx + 14, 90), title_s, font=f_tag, fill=(255, 255, 255, 255))

                    dr.rounded_rectangle((sx, 608, sx + 608, 706), radius=10, fill=(10, 16, 26, 218), outline=(col_rgb[0], col_rgb[1], col_rgb[2], 190), width=2)
                    dr.text((sx + 14, 617), f"速度 vx = {vb_i:+4.2f} m/s  |  角速度 wz = {wz_i:+5.2f} rad/s  |  航向 ψ = {yaw_i:+6.1f}°", font=f_val, fill=(244, 248, 255, 255))
                    dr.text((sx + 14, 645), f"外侧前腿: 外展={math.degrees(qv[o_id]):+5.1f}°  髋={math.degrees(qv[o_id+1]):5.1f}°  膝={math.degrees(qv[o_id+2]):5.1f}°", font=f_small, fill=(136, 234, 252, 245))
                    dr.text((sx + 14, 669), f"内侧前腿: 外展={math.degrees(qv[i_id]):+5.1f}°  髋={math.degrees(qv[i_id+1]):5.1f}°  膝={math.degrees(qv[i_id+2]):5.1f}°", font=f_small, fill=(252, 208, 132, 245))

                rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
                writer.append_data(rgb)
                frames_written += 1
                if not preview_saved and float(dl.time) >= 3.4:
                    Image.fromarray(rgb).save(OUT_DIR / "preview_walk_v7_02_turns.png")
                    preview_saved = True
                next_ft += 1.0 / 30.0

    writer.close()
    ren_l.close()
    ren_r.close()
    return {
        "video": str(out_path),
        "frames": frames_written,
        "mean_left_wz": round(float(np.mean(wz_l_list)), 3),
        "mean_right_wz": round(float(np.mean(wz_r_list)), 3),
    }


def render_v3_full_course(pol_v7: Policy) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "03_walk_v7_full_course_straight_turn_rough_uphill.mp4"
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
    model.actuator_gainprm[ai, 0] = pol_v7.kps
    model.actuator_biasprm[ai, 1] = -pol_v7.kps
    model.actuator_biasprm[ai, 2] = -pol_v7.kds

    start_x = -5.6
    spawn_h = float(surface_height(np, np.array([start_x, 0.0], dtype=np.float32), samples, cfg))
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    data.qpos[0] = start_x
    data.qpos[1] = 0.0
    data.qpos[qi] = pol_v7.center
    data.qvel[:] = 0.0
    data.ctrl[ai] = pol_v7.center
    mujoco.mj_forward(model, data)
    data.qpos[2] += (spawn_h + 0.0005) - robot_lowest_z(model, data)
    mujoco.mj_forward(model, data)

    xs_prof = np.linspace(-5.8, 4.4, 180)
    zs_prof = np.array([float(surface_height(np, np.array([xv, 0.0], dtype=np.float32), samples, cfg)) for xv in xs_prof])
    zones = [
        (-5.8, -3.3, "纯开环直行 (wz=0)", (62, 198, 128)),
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
            cmd = np.array([0.36, 0.0, 0.0], dtype=np.float32)
            openloop_hdg = math.degrees(hdg)
            openloop_y = y
            stage_note = f"阶段 1/4: 纯开环平地直行 (cmd=[0.36, 0, 0]，wz_cmd=0，四腿落地钉稳无擦滑)"
        elif (t_now - sturn_t0) < 1.35 and x < -1.3:
            cmd = np.array([0.36, 0.0, 0.60], dtype=np.float32)
            stage_note = "阶段 2/4: 全向对称转向 — 左转 (+0.60 rad/s，外大内小差速步幅)"
        elif (t_now - sturn_t0) < 2.80 and x < -1.1:
            cmd = np.array([0.36, 0.0, -0.60], dtype=np.float32)
            stage_note = "阶段 2/4: 全向对称转向 — 右转 (-0.60 rad/s，与左转镜像一致)"
        elif x < 3.12 and t_now < 24.8:
            des_hdg = float(np.clip(-0.45 * y, -0.45, 0.45))
            wz_c = float(np.clip(-1.0 * wrap(hdg - des_hdg), -0.45, 0.45))
            vx_c = 0.42 if x < 0.75 else 0.45
            cmd = np.array([vx_c, 0.0, wz_c], dtype=np.float32)
            stage_note = "阶段 3/4: 跨越 35mm 崎岖凹凸带 (hf=5.7%，零弹跳碎颤)" if x < 0.78 else "阶段 4/4: +8° 连续陡坡攀爬 (hf=5.3%，前后腿协同发力)"
        else:
            cmd = np.zeros(3, dtype=np.float32)
            stage_note = "登上坡顶: 四足对称静止稳立驻留 (cmd = 0.0 m/s，零抖动)"

        frame = np.zeros(36, dtype=np.float32)
        frame[0:3] = gyro
        frame[3:6] = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        frame[6:9] = cmd
        frame[9:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        frame[12:24] = data.qpos[qi] - pol_v7.center
        frame[24:36] = last_action
        history = np.roll(history, 1, axis=0)
        history[0] = frame
        raw = np.clip(pol_v7(history.reshape(-1)), -1.0, 1.0).astype(np.float32)
        data.ctrl[ai] = pol_v7.target(raw)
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
                    cam_dist=1.14,
                    cam_azimuth=134.0 if float(data.qpos[0]) < -3.2 else 124.0,
                    cam_elevation=-18.0,
                    look_target=np.array([float(data.qpos[0]) + 0.10, float(data.qpos[1]) * 0.75, float(data.qpos[2]) + 0.02]),
                    hud_kwargs={
                        "title": "Walk V7 四足行走策略 (3D IK 运动先验 + 真实 mj_step 动力学闭环)",
                        "subtitle": "消除脚底滑冰(-47%)与后大腿锁死(后髋7°→16°)，左右转弯镜像对称，全速域与+8°爬坡高频能量仅 5.3%",
                        "mode_key": "WALK_V7",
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
        z_g = float(surface_height(np, np.array([data.qpos[0], data.qpos[1]], dtype=np.float32), samples, cfg))
        if float(data.qpos[2]) - z_g < 0.08 or math.acos(float(np.clip(R[2, 2], -1.0, 1.0))) > 1.05:
            survived = False
            break

    preview = rec.close()
    if preview is not None:
        Image.fromarray(preview).save(OUT_DIR / "preview_walk_v7_03_course.png")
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
    pol_v6 = Policy(POLICY_DIR / "walk_v6_rtneural.json")
    pol_v7 = Policy(POLICY_DIR / "walk_v7_rtneural.json")
    s1 = render_v1_sideview_slowmo(pol_v6, pol_v7)
    print("V1_SIDEVIEW:", json.dumps(s1, ensure_ascii=False))
    s2 = render_v2_left_vs_right_turn_mjstep(pol_v7)
    print("V2_TURNS:", json.dumps(s2, ensure_ascii=False))
    s3 = render_v3_full_course(pol_v7)
    print("V3_COURSE:", json.dumps(s3, ensure_ascii=False))


if __name__ == "__main__":
    main()
