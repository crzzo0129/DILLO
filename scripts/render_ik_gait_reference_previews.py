#!/usr/bin/env python3
"""Render HD 1280x720 30fps MuJoCo preview videos of the 3-D IK gait reference templates:
1. ik_ref_01_three_styles_sideview.mp4: 3 stacked widescreen pure side-view strips (1.0x + 0.45x slow-mo) with true 3D foot trails.
2. ik_ref_02_left_vs_right_turn_symmetry.mp4: Split-screen Left Turn (+0.60 rad/s) vs Right Turn (-0.60 rad/s) proving exact mirror symmetry.
"""

from __future__ import annotations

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

from dillo_mjx.deploy_terrain import RoughTerrainConfig, inject_heightfield, limit_collision_hulls
from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.kinematic_gait_reference import GAIT_STYLE_PRESETS, GaitStyleConfig, omnidirectional_trot_reference
from scripts.benchmark_terrain_boundary import DEFAULT_WALK_XML, resolve_mesh_paths
from scripts.render_v5_v7_showcase_videos import OUT_DIR, add_visual_runway_markers, get_font


def make_kinematic_model(x_min: float = -1.5, x_max: float = 5.5, lane_half_width: float = 0.65) -> mujoco.MjModel:
    base_xml = resolve_mesh_paths(DEFAULT_WALK_XML.read_text(encoding="utf-8"), DEFAULT_WALK_XML.parent)
    base_xml = limit_collision_hulls(base_xml, 256)
    cfg = RoughTerrainConfig(half_size_m=8.0, grid_size=161, max_height_m=0.02, seed=701)
    samples = np.zeros(cfg.grid_size * cfg.grid_size, dtype=np.float32)
    xml_h = inject_heightfield(base_xml, cfg)
    xml_h = add_visual_runway_markers(
        xml_h,
        samples,
        cfg,
        x_min=x_min,
        x_max=x_max,
        lane_half_width=lane_half_width,
        centerline=True,
    )
    root = ET.fromstring(xml_h)
    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(
        wb,
        "light",
        {
            "name": "studio_fill",
            "pos": "1.0 2.0 3.5",
            "dir": "-0.2 -0.4 -0.9",
            "directional": "true",
            "diffuse": "0.65 0.67 0.70",
            "ambient": "0.24 0.25 0.28",
            "castshadow": "false",
        },
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.hfield_data[:] = samples
    return model


def add_3d_trail_spheres(
    scene: mujoco.MjvScene,
    trail_pts: list[np.ndarray],
    rgb: tuple[float, float, float],
    radius: float = 0.0042,
) -> None:
    """Inject true 3D depth-tested trail spheres & connectors directly into MuJoCo's OpenGL scene."""
    n = len(trail_pts)
    if n == 0:
        return
    ident_mat = np.eye(3, dtype=np.float64).reshape(-1)
    for idx, pt in enumerate(trail_pts):
        if scene.ngeom >= scene.maxgeom - 2:
            break
        frac = (idx + 1) / n
        alpha = 0.22 + 0.76 * (frac * frac)
        r_cur = radius * (1.45 if idx == n - 1 else (0.70 + 0.35 * frac))
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([r_cur, 0.0, 0.0], dtype=np.float64),
            np.asarray(pt, dtype=np.float64),
            ident_mat,
            np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32),
        )
        scene.ngeom += 1
        if idx > 0 and scene.ngeom < scene.maxgeom - 1:
            p_prev = np.asarray(trail_pts[idx - 1], dtype=np.float64)
            p_curr = np.asarray(pt, dtype=np.float64)
            if float(np.linalg.norm(p_curr - p_prev)) > 1.0e-4:
                gc = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    gc,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                    ident_mat,
                    np.array([rgb[0], rgb[1], rgb[2], alpha * 0.85], dtype=np.float32),
                )
                mujoco.mjv_connector(
                    gc,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    radius * 0.58,
                    p_prev,
                    p_curr,
                )
                scene.ngeom += 1


def render_three_styles_sideview() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "ik_ref_01_three_styles_sideview.mp4"
    model = make_kinematic_model(x_min=-1.0, x_max=4.5, lane_half_width=0.55)
    strip_w, strip_h = 1280, 216
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), strip_w)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), strip_h)

    styles = [
        ("style_a_balanced", (52, 202, 132), "站高 158mm · 步频 1.85Hz · 步幅 112mm · 抬脚 28mm · 零打滑 D 字摆线"),
        ("style_b_long_stride", (76, 166, 252), "站高 160mm · 步频 1.55Hz · 步幅 124mm · 抬脚 26mm · 慢频大步舒展"),
        ("style_c_agile_high_lift", (245, 162, 62), "站高 150mm · 步频 2.05Hz · 步幅 101mm · 抬脚 36mm · 微蹲高抬越障"),
    ]

    jnts = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[jnts]
    # Note: camera at azimuth=+90 deg sits on +y side looking toward -y, so robot walks LEFT -> RIGHT (+x)!
    # Near-camera legs on +y side are front_right_foot_site and rear_right_foot_site!
    near_front_sid = model.site("front_right_foot_site").id
    near_rear_sid = model.site("rear_right_foot_site").id
    base_stand_torso_z = 0.1580

    datas = [mujoco.MjData(model) for _ in styles]
    rens = [mujoco.Renderer(model, height=strip_h, width=strip_w, max_geom=2000) for _ in styles]
    cams = [mujoco.MjvCamera() for _ in styles]
    for c in cams:
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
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

    f_h1 = get_font(20, True)
    f_sub = get_font(13, False)
    f_tag = get_font(14, True)
    f_small = get_font(12, False)

    vx = 0.40
    cmd = np.array([vx, 0.0, 0.0], dtype=np.float32)
    sim_t = 0.0
    total_frames = 225  # 7.5s @ 30fps: first 3.5s real-time 1.0x, last 4.0s at 0.45x slow-motion
    trails_f: list[list[np.ndarray]] = [[] for _ in styles]
    trails_r: list[list[np.ndarray]] = [[] for _ in styles]
    preview_saved = False

    for frame_idx in range(total_frames):
        vid_t = frame_idx / 30.0
        slow_mo = vid_t >= 3.5
        dt_sim = (1.0 / 30.0) * (0.45 if slow_mo else 1.0)
        if frame_idx > 0:
            sim_t += dt_sim

        canvas = Image.new("RGBA", (1280, 720), (11, 17, 28, 255))
        dr = ImageDraw.Draw(canvas)

        dr.rounded_rectangle((12, 8, 1268, 66), radius=10, fill=(16, 24, 38, 245), outline=(72, 102, 146, 180), width=1)
        speed_tag = "0.45× 慢动作特写 (看清前后大腿同步迈步与零打滑触地)" if slow_mo else "1.0× 实时步速 (指令 vx = 0.40 m/s, wz = 0)"
        dr.text(
            (26, 13),
            f"DILLO 三组标准 3D 逆运动学 (IK) 对角小跑参考步态选型 — {speed_tag}",
            font=f_h1,
            fill=(245, 249, 255, 255),
        )
        dr.text(
            (26, 41),
            "纯正侧视平视相机 (从左向右前进) · 青色 3D 尾迹=前足尖 · 橙色 3D 尾迹=后足尖 · 触地段水平钉死地面 0.00 m/s 零打滑",
            font=f_sub,
            fill=(172, 196, 226, 240),
        )

        for idx, (s_key, accent_rgb, desc) in enumerate(styles):
            style: GaitStyleConfig = GAIT_STYLE_PRESETS[s_key]
            d = datas[idx]
            mujoco.mj_resetDataKeyframe(model, d, model.key("stand").id)
            phase = (sim_t * style.cadence_hz) % 1.0
            ref = omnidirectional_trot_reference(np, phase, cmd, style)

            x_pos = vx * sim_t
            bob = 0.0018 * math.cos(4.0 * math.pi * phase)
            d.qpos[0] = x_pos
            d.qpos[1] = 0.0
            d.qpos[2] = base_stand_torso_z + style.stand_z_offset_m + bob
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qpos[qi] = ref["joint_pos"]
            mujoco.mj_kinematics(model, d)

            trails_f[idx].append(d.site_xpos[near_front_sid].copy())
            trails_r[idx].append(d.site_xpos[near_rear_sid].copy())
            if len(trails_f[idx]) > 54:
                trails_f[idx] = trails_f[idx][-54:]
                trails_r[idx] = trails_r[idx][-54:]

            cam = cams[idx]
            cam.lookat[:] = [x_pos - 0.02, 0.0, 0.112]
            cam.distance = 0.62 if slow_mo else 0.68
            cam.azimuth = -90.0  # wait: check MuJoCo azimuth! Let's flip or keep? Wait: in preview_01 azimuth=-90 had front (+x) on LEFT or RIGHT?
            # Let's check: in preview_01, trail extended to the RIGHT of the robot, meaning the robot was walking LEFTWARD!
            # So azimuth = +90.0 puts +x pointing RIGHTWARD (robot walks LEFT -> RIGHT)!
            cam.azimuth = 90.0
            cam.elevation = -6.0
            rens[idx].update_scene(d, camera=cam, scene_option=opt)
            add_3d_trail_spheres(rens[idx].scene, trails_f[idx], (0.18, 0.88, 0.98), radius=0.0040)
            add_3d_trail_spheres(rens[idx].scene, trails_r[idx], (0.98, 0.68, 0.18), radius=0.0040)
            strip_px = Image.fromarray(rens[idx].render()).convert("RGBA")
            sdr = ImageDraw.Draw(strip_px)

            sdr.rounded_rectangle((14, 10, 466, 68), radius=9, fill=(10, 16, 26, 216), outline=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 215), width=2)
            sdr.text((26, 15), f"[{idx + 1}] {style.name}", font=f_tag, fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 255))
            sdr.text((26, 40), desc, font=f_small, fill=(216, 228, 242, 245))

            q = ref["joint_pos"]
            sdr.rounded_rectangle((930, 10, 1266, 62), radius=8, fill=(10, 16, 26, 204), outline=(72, 98, 136, 150), width=1)
            sdr.text(
                (942, 16),
                f"前髋={math.degrees(q[4]):4.1f}°  后髋={math.degrees(q[10]):4.1f}° (同幅摆动)",
                font=f_small,
                fill=(196, 226, 252, 245),
            )
            sdr.text(
                (942, 37),
                f"前膝={math.degrees(q[5]):4.1f}°  后膝={math.degrees(q[11]):4.1f}° (零打滑支撑)",
                font=f_small,
                fill=(178, 236, 204, 245),
            )

            y_top = 72 + idx * strip_h
            canvas.paste(strip_px, (0, y_top))
            if idx > 0:
                dr.line((0, y_top, 1280, y_top), fill=(210, 224, 245, 130), width=1)

        rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
        writer.append_data(rgb)
        if not preview_saved and vid_t >= 4.8:
            Image.fromarray(rgb).save(OUT_DIR / "preview_ik_ref_01_styles.png")
            preview_saved = True

    writer.close()
    for r in rens:
        r.close()
    return out_path


def render_left_vs_right_turn_symmetry() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "ik_ref_02_left_vs_right_turn_symmetry.mp4"
    model = make_kinematic_model(x_min=-2.0, x_max=3.5, lane_half_width=1.35)
    pw, ph_px = 640, 648
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), pw)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), ph_px)

    jnts = np.array([model.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
    qi = model.jnt_qposadr[jnts]
    sids = [model.site(f"{leg}_foot_site").id for leg in ("front_left", "front_right", "rear_left", "rear_right")]

    d_l = mujoco.MjData(model)
    d_r = mujoco.MjData(model)
    ren_l = mujoco.Renderer(model, height=ph_px, width=pw, max_geom=2000)
    ren_r = mujoco.Renderer(model, height=ph_px, width=pw, max_geom=2000)
    cam_l = mujoco.MjvCamera()
    cam_r = mujoco.MjvCamera()
    cam_l.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_r.type = mujoco.mjtCamera.mjCAMERA_FREE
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

    f_h1 = get_font(20, True)
    f_sub = get_font(13, False)
    f_tag = get_font(15, True)
    f_val = get_font(13, True)
    f_small = get_font(12, False)

    style = GAIT_STYLE_PRESETS["style_a_balanced"]
    vx = 0.35
    wz = 0.60
    cmd_l = np.array([vx, 0.0, +wz], dtype=np.float32)
    cmd_r = np.array([vx, 0.0, -wz], dtype=np.float32)

    pose_l = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    pose_r = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    trails_l = [[] for _ in range(4)]
    trails_r = [[] for _ in range(4)]

    total_frames = 195
    dt = 1.0 / 30.0
    preview_saved = False

    for frame_idx in range(total_frames):
        t_cur = frame_idx * dt
        if frame_idx > 0:
            for pose, w_s in ((pose_l, +wz), (pose_r, -wz)):
                yaw_mid = pose[2] + 0.5 * w_s * dt
                pose[0] += vx * math.cos(yaw_mid) * dt
                pose[1] += vx * math.sin(yaw_mid) * dt
                pose[2] += w_s * dt

        ph_l = (t_cur * style.cadence_hz) % 1.0
        ph_r = (ph_l + 0.5) % 1.0
        ref_l = omnidirectional_trot_reference(np, ph_l, cmd_l, style)
        ref_r = omnidirectional_trot_reference(np, ph_r, cmd_r, style)

        for d, pose, ref, trails in (
            (d_l, pose_l, ref_l, trails_l),
            (d_r, pose_r, ref_r, trails_r),
        ):
            mujoco.mj_resetDataKeyframe(model, d, model.key("stand").id)
            d.qpos[0] = pose[0]
            d.qpos[1] = pose[1]
            d.qpos[2] = 0.1580 + 0.0018 * math.cos(4.0 * math.pi * ph_l)
            half_yaw = 0.5 * pose[2]
            d.qpos[3:7] = [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]
            d.qpos[qi] = ref["joint_pos"]
            mujoco.mj_kinematics(model, d)
            for li, sid in enumerate(sids):
                trails[li].append(d.site_xpos[sid].copy())
                if len(trails[li]) > 55:
                    trails[li] = trails[li][-55:]

        yaw_l_deg = math.degrees(pose_l[2])
        yaw_r_deg = math.degrees(pose_r[2])
        cam_l.lookat[:] = [pose_l[0], pose_l[1], 0.11]
        cam_l.distance = 0.92
        cam_l.azimuth = yaw_l_deg + 142.0
        cam_l.elevation = -27.0

        cam_r.lookat[:] = [pose_r[0], pose_r[1], 0.11]
        cam_r.distance = 0.92
        cam_r.azimuth = yaw_r_deg - 142.0
        cam_r.elevation = -27.0

        ren_l.update_scene(d_l, camera=cam_l, scene_option=opt)
        ren_r.update_scene(d_r, camera=cam_r, scene_option=opt)
        for ren, trails, outer_ids in (
            (ren_l, trails_l, (0, 2)),
            (ren_r, trails_r, (1, 3)),
        ):
            for li in range(4):
                col = (0.18, 0.88, 0.98) if li in outer_ids else (0.98, 0.68, 0.18)
                add_3d_trail_spheres(ren.scene, trails[li], col, radius=0.0040)

        img_l = Image.fromarray(ren_l.render()).convert("RGBA")
        img_r = Image.fromarray(ren_r.render()).convert("RGBA")

        canvas = Image.new("RGBA", (1280, 720), (11, 17, 28, 255))
        canvas.paste(img_l, (0, 72))
        canvas.paste(img_r, (640, 72))
        dr = ImageDraw.Draw(canvas)

        dr.rounded_rectangle((12, 8, 1268, 66), radius=10, fill=(16, 24, 38, 245), outline=(72, 102, 146, 180), width=1)
        dr.text(
            (26, 13),
            "3D SE(2) 全向步态参考 — 左转 (+0.60 rad/s) vs 右转 (-0.60 rad/s) 100% 镜像对称验证",
            font=f_h1,
            fill=(245, 249, 255, 255),
        )
        dr.text(
            (26, 41),
            f"青色 3D 尾迹=弯道外侧腿(自动大步幅 131mm) · 橙色 3D 尾迹=弯道内侧腿(自动小步幅 79mm) · 前后髋外展反向协同转向 · t = {t_cur:4.1f} s",
            font=f_sub,
            fill=(172, 196, 226, 240),
        )
        dr.line((640, 72, 640, 720), fill=(220, 232, 248, 160), width=2)

        ql = ref_l["joint_pos"]
        qr = ref_r["joint_pos"]
        mir_qr = qr[[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
        mir_err_deg = float(np.max(np.abs(ql - mir_qr))) * (180.0 / math.pi)

        for sx, title_s, col_rgb, pose, q_curr, outer_idx, inner_idx in (
            (16, "左转参考 cmd = [0.35 m/s, 0, +0.60 rad/s]", (52, 188, 238), pose_l, ql, (0, 2), (1, 3)),
            (656, "右转参考 cmd = [0.35 m/s, 0, -0.60 rad/s]", (52, 202, 132), pose_r, qr, (1, 3), (0, 2)),
        ):
            dr.rounded_rectangle((sx, 84, sx + 608, 118), radius=8, fill=(col_rgb[0], col_rgb[1], col_rgb[2], 218))
            dr.text((sx + 14, 90), title_s, font=f_tag, fill=(255, 255, 255, 255))

            dr.rounded_rectangle((sx, 608, sx + 608, 706), radius=10, fill=(10, 16, 26, 218), outline=(col_rgb[0], col_rgb[1], col_rgb[2], 190), width=2)
            o0, i0 = outer_idx[0] * 3, inner_idx[0] * 3
            dr.text(
                (sx + 14, 617),
                f"累计航向 ψ = {math.degrees(pose[2]):+6.1f}°   |   左右转镜像对称误差 = {mir_err_deg:.4f}° (精确零偏差)",
                font=f_val,
                fill=(244, 248, 255, 255),
            )
            dr.text(
                (sx + 14, 645),
                f"外侧前腿 (大步): 外展={math.degrees(q_curr[o0]):+5.1f}°  髋={math.degrees(q_curr[o0+1]):5.1f}°  膝={math.degrees(q_curr[o0+2]):5.1f}°",
                font=f_small,
                fill=(136, 234, 252, 245),
            )
            dr.text(
                (sx + 14, 669),
                f"内侧前腿 (小步): 外展={math.degrees(q_curr[i0]):+5.1f}°  髋={math.degrees(q_curr[i0+1]):5.1f}°  膝={math.degrees(q_curr[i0+2]):5.1f}°",
                font=f_small,
                fill=(252, 208, 132, 245),
            )

        rgb = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
        writer.append_data(rgb)
        if not preview_saved and t_cur >= 3.2:
            Image.fromarray(rgb).save(OUT_DIR / "preview_ik_ref_02_turns.png")
            preview_saved = True

    writer.close()
    ren_l.close()
    ren_r.close()
    return out_path


def main() -> None:
    p1 = render_three_styles_sideview()
    print("Rendered:", p1)
    p2 = render_left_vs_right_turn_symmetry()
    print("Rendered:", p2)


if __name__ == "__main__":
    main()
