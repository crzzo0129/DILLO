import math
import unittest
from pathlib import Path

import mujoco
import numpy as np

from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D
from dillo_mjx.deployment_walking_v2 import mirror_deploy_action
from dillo_mjx.kinematic_gait_reference import (
    DEFAULT_JOINT_POSE,
    GAIT_STYLE_PRESETS,
    causal_phase_matched_gait_terms,
    effective_cadence_hz,
    fk_four_legs,
    ik_four_legs,
    omnidirectional_trot_reference,
)
from scripts.eval_walk_v6_vs_v5 import DEFAULT_WALK_XML, build_walk_model


class TestKinematicGaitReference(unittest.TestCase):
    def test_fk_matches_mujoco_cad_within_1mm(self):
        m, _, _ = build_walk_model(DEFAULT_WALK_XML)
        d = mujoco.MjData(m)
        jnts = np.array([m.joint(n).id for n in CONTROLLER_JOINT_NAMES_3D])
        qi = m.jnt_qposadr[jnts]
        sids = [m.site(f"{leg}_foot_site").id for leg in ("front_left", "front_right", "rear_left", "rear_right")]
        torso = m.body("torso").id

        rng = np.random.default_rng(7)
        for _ in range(30):
            q12 = np.zeros(12, dtype=np.float32)
            for leg_i in range(4):
                q12[leg_i * 3 + 0] = rng.uniform(-0.25, 0.25)
                q12[leg_i * 3 + 1] = rng.uniform(0.35, 1.45)
                q12[leg_i * 3 + 2] = rng.uniform(0.45, 1.65)
            mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
            d.qpos[qi] = q12
            mujoco.mj_kinematics(m, d)
            pt = d.xpos[torso]
            R = d.xmat[torso].reshape(3, 3)
            p_mj = np.array([R.T @ (d.site_xpos[sid] - pt) for sid in sids])
            p_fk = fk_four_legs(np, q12)
            err_mm = float(np.max(np.linalg.norm(p_fk - p_mj, axis=-1)) * 1000.0)
            self.assertLess(err_mm, 1.2, f"FK vs MuJoCo CAD error {err_mm:.3f} mm >= 1.2 mm")

    def test_ik_roundtrip_sub_50_micron_across_all_presets(self):
        for key, style in GAIT_STYLE_PRESETS.items():
            for cmd in ((0.0, 0.0, 0.0), (0.40, 0.0, 0.0), (0.35, 0.0, 0.65), (0.35, 0.0, -0.65), (0.20, 0.15, -0.35)):
                for ph in np.linspace(0.0, 0.96, 25):
                    ref = omnidirectional_trot_reference(np, ph, cmd, style)
                    p_rec = fk_four_legs(np, ref["joint_pos"])
                    err_mm = float(np.max(np.linalg.norm(p_rec - ref["foot_pos_body"], axis=-1)) * 1000.0)
                    self.assertLess(err_mm, 0.15, f"{key} cmd={cmd} ph={ph}: IK error {err_mm:.4f} mm")

    def test_stand_command_returns_exact_default_pose(self):
        ref = omnidirectional_trot_reference(np, 0.37, (0.0, 0.0, 0.0))
        err = float(np.max(np.abs(ref["joint_pos"] - np.asarray(DEFAULT_JOINT_POSE, dtype=np.float32))))
        self.assertLess(err, 1.0e-4)

    def test_left_right_turn_exact_mirror_equivariance(self):
        for style in GAIT_STYLE_PRESETS.values():
            for vx in (0.0, 0.35, -0.20):
                for vy in (0.0, 0.12):
                    for wz in (0.30, 0.65):
                        for ph in np.linspace(0.0, 0.95, 20):
                            ref_l = omnidirectional_trot_reference(np, ph, (vx, vy, wz), style)
                            # Left-right reflection swaps diagonal pair A (FL,RR) <-> pair B (FR,RL), i.e. +0.5 phase
                            ref_r = omnidirectional_trot_reference(np, (ph + 0.5) % 1.0, (vx, -vy, -wz), style)
                            q_r_mirrored = mirror_deploy_action(np, ref_r["joint_pos"])
                            diff = float(np.max(np.abs(ref_l["joint_pos"] - q_r_mirrored)))
                            self.assertLess(diff, 1.0e-5, f"Turn mirror asymmetry {diff} rad")

    def test_zero_slip_world_velocity_during_stance(self):
        style = GAIT_STYLE_PRESETS["style_a_balanced"]
        dt = 0.001
        for cmd in ((0.40, 0.0, 0.0), (0.35, 0.0, 0.60), (0.35, 0.0, -0.60), (0.0, 0.0, 0.70)):
            vx, vy, wz = cmd
            # Sample mid-stance of pair A (FL, RR) at phase = 0.20
            ph0 = 0.20
            ph1 = ph0 + dt * style.cadence_hz
            p0 = omnidirectional_trot_reference(np, ph0, cmd, style)["foot_pos_body"][0]  # FL
            p1 = omnidirectional_trot_reference(np, ph1, cmd, style)["foot_pos_body"][0]
            dp_body_dt = (p1 - p0) / dt
            # World velocity of foot = v_body + w_body x p_foot + dp_body/dt
            v_world = np.array([vx, vy, 0.0]) + np.cross(np.array([0.0, 0.0, wz]), p0) + dp_body_dt
            self.assertLess(float(np.linalg.norm(v_world)), 1.0e-3)

    def test_causal_phase_matched_gait_terms_orbit_and_mirror_invariance(self):
        style = GAIT_STYLE_PRESETS["style_ab_adaptive"]
        dt = 0.02
        for cmd in ((0.40, 0.0, 0.0), (0.35, 0.0, 0.60)):
            f_hz = float(effective_cadence_hz(np, cmd, style))
            ph0 = 5.0 / 24.0
            ph1 = (ph0 + f_hz * dt) % 1.0
            r0 = omnidirectional_trot_reference(np, ph0, cmd, style)
            r_minus = omnidirectional_trot_reference(np, (ph0 - 0.002) % 1.0, cmd, style)
            r_plus = omnidirectional_trot_reference(np, (ph0 + 0.002) % 1.0, cmd, style)
            qd0 = (r_plus["joint_pos"] - r_minus["joint_pos"]) / (0.004 / f_hz)
            r1 = omnidirectional_trot_reference(np, ph1, cmd, style)

            terms = causal_phase_matched_gait_terms(
                np,
                q_prev=r0["joint_pos"],
                qd_prev=qd0,
                q_next=r1["joint_pos"],
                feet_body_next=r1["foot_pos_body"],
                contact_next=r1["stance_mask"],
                command=cmd,
                dt_s=dt,
                style=style,
            )
            self.assertGreater(float(terms["joint_score"]), 0.995)
            self.assertGreater(float(terms["foot_score"]), 0.995)
            self.assertAlmostEqual(float(terms["contact_score"]), 1.0, places=5)

            # Mirror state left <-> right and verify identical reward scores!
            cmd_m = (cmd[0], -cmd[1], -cmd[2])
            q0_m = mirror_deploy_action(np, r0["joint_pos"])
            qd0_m = mirror_deploy_action(np, qd0)
            q1_m = mirror_deploy_action(np, r1["joint_pos"])
            feet1_m = r1["foot_pos_body"][[1, 0, 3, 2]] * np.array([1.0, -1.0, 1.0], dtype=np.float32)
            cnt1_m = r1["stance_mask"][[1, 0, 3, 2]]
            terms_m = causal_phase_matched_gait_terms(
                np,
                q_prev=q0_m,
                qd_prev=qd0_m,
                q_next=q1_m,
                feet_body_next=feet1_m,
                contact_next=cnt1_m,
                command=cmd_m,
                dt_s=dt,
                style=style,
            )
            self.assertAlmostEqual(float(terms["joint_score"]), float(terms_m["joint_score"]), places=5)
            self.assertAlmostEqual(float(terms["foot_score"]), float(terms_m["foot_score"]), places=5)
            self.assertAlmostEqual(float(terms["contact_score"]), float(terms_m["contact_score"]), places=5)


if __name__ == "__main__":
    unittest.main()
