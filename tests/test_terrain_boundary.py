"""Unit tests for Stage 1 terrain boundary benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.benchmark_terrain_boundary import (
    DEFAULT_ROLL_XML,
    DEFAULT_WALK_XML,
    build_terrain_model,
    extract_proprioceptive_features,
    roc_auc,
    run_single_trial,
)


def _write_mock_policy(path: Path, *, center):
    doc = {
        "in_shape": [1, 720],
        "out_shape": [1, 12],
        "kp": 5.0,
        "kd": 0.1,
        "default_joint_pos": list(center),
        "action_scale": [0.17, 0.5, 0.5] * 4,
        "joint_lower_limits": [-0.52, -1.74, 0.17] * 4,
        "joint_upper_limits": [3.66, 1.90, 2.09] * 4,
        "layers": [
            {
                "type": "dense",
                "activation": "tanh",
                "weights": [
                    np.zeros((720, 12), dtype=float).tolist(),
                    np.zeros((12,), dtype=float).tolist(),
                ],
            }
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_roc_auc_exact():
    labels = np.array([False, False, True, True])
    assert roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert roc_auc(np.array([True, True]), np.array([0.1, 0.2])) is None


def test_terrain_models_build_and_features():
    for mode, xml_path, ttype, lvl in (
        ("walk", DEFAULT_WALK_XML, "rough", 0.02),
        ("roll", DEFAULT_ROLL_XML, "slope", 6.0),
    ):
        model = build_terrain_model(xml_path, terrain_type=ttype, level=lvl, seed=7, mode=mode)
        assert model.nhfield == 1
        assert model.hfield_data.shape == (161 * 161,)
        assert np.all(np.isfinite(model.hfield_data))

    hist = np.random.default_rng(0).normal(size=(20, 36)).astype(np.float32)
    feats = extract_proprioceptive_features(hist, np.full(12, 0.5, dtype=np.float32), "walk")
    assert set(feats) == {
        "gyro_hf_rms",
        "non_primary_gyro_std",
        "gravity_jitter",
        "joint_track_res",
        "joint_diff_std",
        "roll_rate_std",
    }
    assert all(np.isfinite(v) for v in feats.values())


def test_walk_smoke_rollout_5_steps(tmp_path):
    pol_path = tmp_path / "mock_walk.json"
    _write_mock_policy(pol_path, center=[0.0, 0.9, 1.15] * 4)
    row = run_single_trial({
        "mode": "walk",
        "terrain_type": "rough",
        "level": 0.015,
        "smooth_passes": 1,
        "seed": 11,
        "steps": 5,
        "policy_path": str(pol_path),
        "xml_path": str(DEFAULT_WALK_XML),
        "handoff_bank": "",
    })
    assert row["mode"] == "walk"
    assert row["fail_reason"] != "nonfinite"
