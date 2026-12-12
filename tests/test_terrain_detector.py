"""Unit tests for Stage 3A proprioceptive terrain detector and mode-switch FSM."""

from __future__ import annotations

import numpy as np

from dillo_mjx.terrain_detector_3d import (
    LearnedTerrainEstimator,
    ModeSwitchStateMachine,
    ProprioceptiveTerrainDetector,
    TerrainDetectorConfig,
)


def _make_history(
    *,
    gyro_noise: float = 0.0,
    grav_y_amp: float = 0.0,
    grav_xy_amp: float = 0.0,
    roll_rate: float = 4.2,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hist = np.zeros((20, 36), dtype=np.float32)
    t = np.arange(20, dtype=np.float32)
    hist[:, 1] = -roll_rate
    if gyro_noise > 0.0:
        hist[:, 0:3] += rng.normal(0.0, gyro_noise, size=(20, 3)).astype(np.float32)
    hist[:, 3] = grav_xy_amp * np.sin(0.8 * t)
    hist[:, 4] = grav_y_amp * np.sin(0.9 * t)
    hist[:, 5] = -1.0
    hist[:, 11] = 1.0
    return hist


def test_walk_detector_separates_flat_and_rough():
    det = ProprioceptiveTerrainDetector(TerrainDetectorConfig(rough_confirm_steps=4, flat_confirm_steps=5))
    scale = np.full(12, 0.5, dtype=np.float32)

    flat_hist = _make_history(gyro_noise=0.05, grav_xy_amp=0.002, roll_rate=0.1)
    for _ in range(8):
        out = det.update(flat_hist, scale, mode="walk", cmd_vx=0.40)
    assert out["flat_confirmed"]
    assert not out["rough_confirmed"]

    rough_hist = _make_history(gyro_noise=0.35, grav_xy_amp=0.025, roll_rate=0.1)
    for _ in range(15):
        out = det.update(rough_hist, scale, mode="walk", cmd_vx=0.40)
    assert out["rough_confirmed"]
    assert out["trigger_source"] == "walk_rough"


def test_roll_dual_signal_detects_bump_and_zero_motion_stall():
    scale = np.full(12, 0.8, dtype=np.float32)

    # 1. Lateral bump trigger while still rolling
    det_bump = ProprioceptiveTerrainDetector(TerrainDetectorConfig(rough_confirm_steps=4, flat_confirm_steps=5))
    bump_hist = _make_history(grav_y_amp=0.045, roll_rate=4.0)
    for _ in range(12):
        out = det_bump.update(bump_hist, scale, mode="roll", cmd_vx=0.55)
    assert out["rough_confirmed"]
    assert out["trigger_source"] == "roll_bump"

    # 2. Stall trigger even when gyro_hf drops to 0 (blocked by 30-40mm bump / slope)
    det_stall = ProprioceptiveTerrainDetector(TerrainDetectorConfig(rough_confirm_steps=4, flat_confirm_steps=5))
    stall_hist = _make_history(gyro_noise=0.0, grav_y_amp=0.001, roll_rate=0.3)
    for _ in range(12):
        out = det_stall.update(stall_hist, scale, mode="roll", cmd_vx=0.55)
    assert out["rough_confirmed"]
    assert out["trigger_source"] == "roll_stall"


def test_mode_switch_fsm_dwell_and_brake_interlock():
    fsm = ModeSwitchStateMachine(initial_state="ROLL", dwell_s=0.10, brake_timeout_s=0.10)
    rough = {"rough_confirmed": True, "flat_confirmed": False, "stall_score": 0.2}

    # Dwell lock blocks immediate switch at t=0.02..0.08
    for _ in range(4):
        out = fsm.step(rough, cmd_vx=0.55, dt_s=0.02, est_speed_m_s=0.55)
        assert out["state"] == "ROLL"

    # Dwell expired -> BRAKE_FOR_STAND
    out = fsm.step(rough, cmd_vx=0.55, dt_s=0.02, est_speed_m_s=0.55)
    assert out["state"] == "BRAKE_FOR_STAND"
    assert abs(out["applied_vx"] - 0.38) < 1e-6

    # Once decelerated below safe_stand_speed -> ROLL_TO_STAND
    out = fsm.step(rough, cmd_vx=0.55, dt_s=0.02, est_speed_m_s=0.40)
    assert out["state"] == "ROLL_TO_STAND"
    assert out["applied_vx"] == 0.0


def test_learned_terrain_estimator_json_roundtrip(tmp_path):
    import json

    w0 = np.zeros((723, 128), dtype=np.float32)
    b0 = np.zeros((128,), dtype=np.float32)
    w1 = np.zeros((128, 64), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    w2 = np.zeros((64, 2), dtype=np.float32)
    # Positive weight on mode_walk (index 720) -> rough logit positive in walk, negative in roll
    w0[720, 0] = 1.0
    w1[0, 0] = 1.0
    w2[0, 0] = 5.0
    b2 = np.array([-2.0, 0.5], dtype=np.float32)
    doc = {
        "schema": "terrain_estimator_mlp_v1",
        "input_dim": 723,
        "mean": np.zeros(723, dtype=np.float32).tolist(),
        "std": np.ones(723, dtype=np.float32).tolist(),
        "clip": 10.0,
        "layers": [
            {"name": "hidden_0", "activation": "elu", "kernel": w0.tolist(), "bias": b0.tolist()},
            {"name": "hidden_1", "activation": "elu", "kernel": w1.tolist(), "bias": b1.tolist()},
            {"name": "head", "activation": "linear", "kernel": w2.tolist(), "bias": b2.tolist()},
        ],
    }
    json_path = tmp_path / "est.json"
    json_path.write_text(json.dumps(doc), encoding="utf-8")

    est = LearnedTerrainEstimator(json_path, rough_confirm_steps=3, flat_confirm_steps=3)
    hist = _make_history(roll_rate=4.0)
    scale = np.full(12, 0.5, dtype=np.float32)
    for _ in range(5):
        out = est.update(hist, scale, mode="walk", cmd_vx=0.40)
    assert out["rough_confirmed"]
    for _ in range(5):
        out = est.update(hist, scale, mode="roll", cmd_vx=0.55)
    assert out["flat_confirmed"]


def test_local_terrain_stats_detrends_signed_slopes():
    from dillo_mjx.deploy_terrain import RoughTerrainConfig
    from scripts.benchmark_terrain_boundary import build_heightfield_samples
    from scripts.collect_terrain_estimator_data import local_terrain_stats

    cfg = RoughTerrainConfig(max_height_m=0.5, seed=1)
    for target_deg in (-6.0, 6.0):
        samples, max_z = build_heightfield_samples(
            terrain_type="slope", level=target_deg, seed=1, mode="walk", config=cfg, smooth_passes=0
        )
        ptv_mm, signed_deg = local_terrain_stats(3.0, 0.0, samples, max_z, cfg, window_m=0.35)
        assert ptv_mm < 1.0
        assert abs(signed_deg - target_deg) < 0.3


def test_learned_terrain_estimator_v2_signed_slope_roundtrip(tmp_path):
    import json

    w0 = np.zeros((723, 128), dtype=np.float32)
    b0 = np.zeros((128,), dtype=np.float32)
    w1 = np.zeros((128, 64), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    w2 = np.zeros((64, 3), dtype=np.float32)
    b2 = np.array([-3.0, 0.1, -0.6], dtype=np.float32)
    doc = {
        "schema": "terrain_estimator_mlp_v2",
        "input_dim": 723,
        "mean": np.zeros(723, dtype=np.float32).tolist(),
        "std": np.ones(723, dtype=np.float32).tolist(),
        "clip": 10.0,
        "layers": [
            {"name": "hidden_0", "activation": "elu", "kernel": w0.tolist(), "bias": b0.tolist()},
            {"name": "hidden_1", "activation": "elu", "kernel": w1.tolist(), "bias": b1.tolist()},
            {"name": "head", "activation": "linear", "kernel": w2.tolist(), "bias": b2.tolist()},
        ],
    }
    p = tmp_path / "est_v2.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    est = LearnedTerrainEstimator(p, rough_confirm_steps=2, flat_confirm_steps=2)
    hist = _make_history(roll_rate=4.2)
    scale = np.full(12, 0.8, dtype=np.float32)
    for _ in range(3):
        out = est.update(hist, scale, mode="roll", cmd_vx=0.55)
    assert out["flat_confirmed"]
    assert abs(out["pred_signed_slope_deg"] - (-6.0)) < 0.1


def test_learned_terrain_estimator_v3_dual_head_discrete_slope_and_rough(tmp_path):
    import json
    from scripts.train_terrain_estimator import derive_discrete_labels

    r_lbl, s_lbl = derive_discrete_labels(
        np.array([2.0, 12.0, 28.0], dtype=np.float32),
        np.array([-5.5, 0.2, 6.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(r_lbl, [0, -1, 1])
    np.testing.assert_array_equal(s_lbl, [0, 1, 2])

    w0 = np.zeros((723, 128), dtype=np.float32)
    b0 = np.zeros((128,), dtype=np.float32)
    w1 = np.zeros((128, 64), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    w2 = np.zeros((64, 4), dtype=np.float32)

    # Smooth downhill: logit_rough=-4 (smooth), slope logits=[+4, -2, -2] (downhill)
    b2_down = np.array([-4.0, 4.0, -2.0, -2.0], dtype=np.float32)
    doc = {
        "schema": "terrain_estimator_mlp_v3",
        "input_dim": 723,
        "mean": np.zeros(723, dtype=np.float32).tolist(),
        "std": np.ones(723, dtype=np.float32).tolist(),
        "clip": 10.0,
        "layers": [
            {"name": "hidden_0", "activation": "elu", "kernel": w0.tolist(), "bias": b0.tolist()},
            {"name": "hidden_1", "activation": "elu", "kernel": w1.tolist(), "bias": b1.tolist()},
            {"name": "head", "activation": "linear", "kernel": w2.tolist(), "bias": b2_down.tolist()},
        ],
    }
    p_down = tmp_path / "est_v3_down.json"
    p_down.write_text(json.dumps(doc), encoding="utf-8")
    est_down = LearnedTerrainEstimator(p_down, rough_confirm_steps=2, flat_confirm_steps=2, slope_confirm_steps=2)
    hist = _make_history(roll_rate=4.2)
    scale = np.full(12, 0.8, dtype=np.float32)
    for _ in range(3):
        out = est_down.update(hist, scale, mode="roll", cmd_vx=0.55)
    assert out["slope_class"] == "downhill"
    assert out["downhill_confirmed"]
    assert not out["uphill_confirmed"]
    assert out["flat_confirmed"]
    assert not out["rough_confirmed"]

    # Smooth uphill: logit_rough=-4 (smooth), slope logits=[-2, -2, +4] (uphill -> triggers walk!)
    doc["layers"][2]["bias"] = [-4.0, -2.0, -2.0, 4.0]
    p_up = tmp_path / "est_v3_up.json"
    p_up.write_text(json.dumps(doc), encoding="utf-8")
    est_up = LearnedTerrainEstimator(p_up, rough_confirm_steps=2, flat_confirm_steps=2, slope_confirm_steps=2)
    for _ in range(3):
        out_up = est_up.update(hist, scale, mode="roll", cmd_vx=0.55)
    assert out_up["slope_class"] == "uphill"
    assert out_up["uphill_confirmed"]
    assert out_up["rough_confirmed"]
    assert out_up["trigger_source"] == "roll_uphill"


def test_mode_switch_fsm_symmetric_settle_before_roll():
    fsm = ModeSwitchStateMachine(
        initial_state="WALK",
        dwell_s=0.04,
        settle_before_roll=True,
        settle_min_s=0.06,
        settle_timeout_s=0.40,
    )
    flat = {"flat_confirmed": True, "rough_confirmed": False}
    out = fsm.step(flat, cmd_vx=0.45, dt_s=0.02)
    assert out["state"] == "WALK"
    out = fsm.step(flat, cmd_vx=0.45, dt_s=0.02)
    assert out["state"] == "SETTLE_FOR_ROLL"
    assert out["applied_vx"] == 0.0

    # Still moving fast / asymmetric trot stance -> stays in SETTLE_FOR_ROLL
    for _ in range(4):
        out = fsm.step(
            flat,
            cmd_vx=0.45,
            dt_s=0.02,
            est_speed_m_s=0.32,
            est_wz_rad_s=0.05,
            lr_joint_asym_rad=0.28,
        )
        assert out["state"] == "SETTLE_FOR_ROLL"

    # Symmetric 4-foot settled stance -> transitions cleanly to STAND_TO_ROLL
    out = fsm.step(
        flat,
        cmd_vx=0.45,
        dt_s=0.02,
        est_speed_m_s=0.04,
        est_wz_rad_s=0.03,
        lr_joint_asym_rad=0.05,
    )
    assert out["state"] == "STAND_TO_ROLL"
    assert out["transition_event"] == "SETTLE_FOR_ROLL->STAND_TO_ROLL"
