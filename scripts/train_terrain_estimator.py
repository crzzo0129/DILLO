#!/usr/bin/env python3
"""Train Stage 3B v3 dual-head pure-classification terrain estimator (723->128->64->4).

Outputs pure JSON (`terrain_estimator_mlp_v3`) with TWO decoupled discrete classification heads:
- Head 1 (`out[:, 0]`): Binary roughness logit (`1 = rough >= 17 mm`, `0 = smooth <= 9 mm`)
- Head 2 (`out[:, 1:4]`): 3-class slope logits `[downhill (<= -2.2 deg), flat (-1.2..+1.2 deg), uphill (>= +2.2 deg)]`
No exact continuous slope-angle or roughness-height regression is required or used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from dillo_mjx.terrain_detector_3d import SLOPE_CLASS_NAMES
from scripts.benchmark_terrain_boundary import roc_auc


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -30.0, 30.0))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def derive_discrete_labels(
    rough_mm: np.ndarray,
    slope_deg: np.ndarray,
    *,
    rough_pos_mm: float = 17.0,
    rough_neg_mm: float = 9.0,
    slope_thresh_deg: float = 2.2,
    flat_thresh_deg: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive masked discrete classification labels from ground-truth terrain stats."""
    rough_labels = np.full(len(rough_mm), -1, dtype=np.int32)
    rough_labels[rough_mm <= rough_neg_mm] = 0
    rough_labels[rough_mm >= rough_pos_mm] = 1

    slope_labels = np.full(len(slope_deg), -1, dtype=np.int32)
    slope_labels[slope_deg <= -slope_thresh_deg] = 0       # downhill
    slope_labels[np.abs(slope_deg) <= flat_thresh_deg] = 1  # flat
    slope_labels[slope_deg >= slope_thresh_deg] = 2        # uphill
    return rough_labels, slope_labels


def _init_numpy_mlp(rng: np.random.Generator, in_dim: int) -> dict[str, dict[str, np.ndarray]]:
    dims = [("hidden_0", in_dim, 256), ("hidden_1", 256, 128), ("head", 128, 4)]
    p: dict[str, dict[str, np.ndarray]] = {}
    for name, d_in, d_out in dims:
        scale = 1.0 / math.sqrt(float(d_in))
        p[name] = {
            "kernel": rng.normal(0.0, scale, size=(d_in, d_out)).astype(np.float64),
            "bias": np.zeros(d_out, dtype=np.float64),
        }
    return p


def _predict_numpy_mlp(p: dict[str, dict[str, np.ndarray]], xb: np.ndarray) -> np.ndarray:
    x = np.asarray(xb, dtype=np.float64)
    z0 = x @ p["hidden_0"]["kernel"] + p["hidden_0"]["bias"]
    h0 = np.where(z0 >= 0.0, z0, np.expm1(np.clip(z0, -40.0, 0.0)))
    z1 = h0 @ p["hidden_1"]["kernel"] + p["hidden_1"]["bias"]
    h1 = np.where(z1 >= 0.0, z1, np.expm1(np.clip(z1, -40.0, 0.0)))
    return (h1 @ p["head"]["kernel"] + p["head"]["bias"]).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--slope-loss-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        import flax.linen as nn
        import jax
        import jax.numpy as jp
        import optax
        has_jax = True
    except ImportError:
        has_jax = False

    with np.load(args.dataset, allow_pickle=False) as archive:
        features = np.asarray(archive["features"], dtype=np.float32)
        rough_mm = np.asarray(archive["rough_mm"], dtype=np.float32)
        slope_deg = np.asarray(archive["slope_deg"], dtype=np.float32)
        mode_id = np.asarray(archive["mode_id"], dtype=np.int32)
        episode_id = np.asarray(archive["episode_id"], dtype=np.int32)
        if "rough_labels" in archive and "slope_labels" in archive:
            rough_labels = np.asarray(archive["rough_labels"], dtype=np.int32)
            slope_labels = np.asarray(archive["slope_labels"], dtype=np.int32)
        else:
            rough_labels, slope_labels = derive_discrete_labels(rough_mm, slope_deg)

    unique_eps = np.unique(episode_id)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_eps)
    n_val_ep = max(2, int(round(0.2 * len(unique_eps))))
    val_eps = set(unique_eps[:n_val_ep].tolist())
    val_mask = np.isin(episode_id, list(val_eps))
    train_mask = ~val_mask

    mean = features[train_mask].mean(axis=0).astype(np.float32)
    std = np.maximum(features[train_mask].std(axis=0), 1e-3).astype(np.float32)
    # Mask non-proprioceptive steering/orientation command slots (cols 7..11 in each 36-value frame)
    # so terrain roughness & slope classification is strictly invariant to closed-loop yaw commands.
    cmd_mask_idx = [f * 36 + c for f in range(20) for c in (7, 8, 9, 10, 11)]
    if features.shape[1] >= 720:
        mean[cmd_mask_idx] = 0.0
        std[cmd_mask_idx] = 1.0e6
        # Floor cmd_vx std so continuous speed commands never saturate hidden_0
        vx_idx = [f * 36 + 6 for f in range(20)] + ([722] if features.shape[1] > 722 else [])
        std[vx_idx] = np.maximum(std[vx_idx], 0.25)

    x_train = np.clip((features[train_mask] - mean) / std, -10.0, 10.0)
    x_val = np.clip((features[val_mask] - mean) / std, -10.0, 10.0)

    yr_train = rough_labels[train_mask]
    yr_val = rough_labels[val_mask]
    ys_train = slope_labels[train_mask]
    ys_val = slope_labels[val_mask]
    m_val = mode_id[val_mask]

    # Inverse-frequency class weights for balanced binary roughness & 3-class slope classification
    valid_train_rough = yr_train[yr_train >= 0]
    r_counts = np.maximum(np.bincount(valid_train_rough, minlength=2).astype(np.float32), 1.0)
    rough_class_weights = (np.sum(r_counts) / (2.0 * r_counts)).astype(np.float32)

    valid_train_slopes = ys_train[ys_train >= 0]
    counts = np.maximum(np.bincount(valid_train_slopes, minlength=3).astype(np.float32), 1.0)
    slope_class_weights = (np.sum(counts) / (3.0 * counts)).astype(np.float32)

    steps_per_epoch = max(1, int(math.ceil(len(x_train) / args.batch_size)))
    total_steps = args.epochs * steps_per_epoch

    if has_jax:
        rough_weights_jp = jp.asarray(rough_class_weights)
        slope_weights_jp = jp.asarray(slope_class_weights)

        class DualClassifierMLP(nn.Module):
            @nn.compact
            def __call__(self, x):
                h = nn.elu(nn.Dense(256, name="hidden_0")(x))
                h = nn.elu(nn.Dense(128, name="hidden_1")(h))
                return nn.Dense(4, name="head")(h)

        model = DualClassifierMLP()
        key = jax.random.PRNGKey(args.seed)
        params = model.init(key, jp.zeros((1, features.shape[1]), dtype=jp.float32))
        schedule = optax.cosine_decay_schedule(args.lr, decay_steps=total_steps, alpha=0.05)
        tx = optax.adamw(learning_rate=schedule, weight_decay=1e-4)
        opt_state = tx.init(params)

        @jax.jit
        def train_step_jax(p, o_state, xb, yrb, ysb):
            def loss_fn(p_in):
                out = model.apply(p_in, xb)
                rough_logit = out[:, 0]
                slope_logits = out[:, 1:4]

                valid_r = yrb >= 0
                yr_safe = jp.where(valid_r, yrb, 0)
                yr_float = yr_safe.astype(jp.float32)
                bce = optax.sigmoid_binary_cross_entropy(rough_logit, yr_float)
                rough_w = jp.where(valid_r, rough_weights_jp[yr_safe], 0.0)
                rough_loss = jp.sum(bce * rough_w) / jp.maximum(jp.sum(rough_w), 1.0)

                valid_s = ysb >= 0
                ys_safe = jp.where(valid_s, ysb, 0)
                ce = optax.softmax_cross_entropy_with_integer_labels(slope_logits, ys_safe)
                sample_w = jp.where(valid_s, slope_weights_jp[ys_safe], 0.0)
                slope_loss = jp.sum(ce * sample_w) / jp.maximum(jp.sum(sample_w), 1.0)

                return rough_loss + float(args.slope_loss_weight) * slope_loss

            loss_v, grads = jax.value_and_grad(loss_fn)(p)
            updates, o_state = tx.update(grads, o_state, p)
            p = optax.apply_updates(p, updates)
            return p, o_state, loss_v

        @jax.jit
        def predict_jax(p, xb):
            return model.apply(p, xb)
    else:
        print("[Stage 3B v3 train] JAX not installed; using analytical NumPy AdamW trainer.", flush=True)
        np_params = _init_numpy_mlp(np.random.default_rng(args.seed), int(features.shape[1]))
        np_m = {k: { sub: np.zeros_like(arr) for sub, arr in v.items() } for k, v in np_params.items()}
        np_v = {k: { sub: np.zeros_like(arr) for sub, arr in v.items() } for k, v in np_params.items()}
        np_step = 0
        rw_f64 = rough_class_weights.astype(np.float64)
        sw_f64 = slope_class_weights.astype(np.float64)
        eye3 = np.eye(3, dtype=np.float64)

        def train_step_numpy(xb_f32: np.ndarray, yrb: np.ndarray, ysb: np.ndarray) -> float:
            nonlocal np_step
            np_step += 1
            xb = xb_f32.astype(np.float64)
            z0 = xb @ np_params["hidden_0"]["kernel"] + np_params["hidden_0"]["bias"]
            h0 = np.where(z0 >= 0.0, z0, np.expm1(np.clip(z0, -40.0, 0.0)))
            z1 = h0 @ np_params["hidden_1"]["kernel"] + np_params["hidden_1"]["bias"]
            h1 = np.where(z1 >= 0.0, z1, np.expm1(np.clip(z1, -40.0, 0.0)))
            out = h1 @ np_params["head"]["kernel"] + np_params["head"]["bias"]

            rough_logit = out[:, 0]
            slope_logits = out[:, 1:4]

            valid_r = yrb >= 0
            yr_safe = np.where(valid_r, yrb, 0)
            yr_float = yr_safe.astype(np.float64)
            rough_w = np.where(valid_r, rw_f64[yr_safe], 0.0)
            denom_r = max(float(np.sum(rough_w)), 1.0)
            rl_clip = np.clip(rough_logit, -30.0, 30.0)
            p_r = 1.0 / (1.0 + np.exp(-rl_clip))
            bce = np.maximum(rl_clip, 0.0) - rl_clip * yr_float + np.log1p(np.exp(-np.abs(rl_clip)))
            rough_loss = float(np.sum(bce * rough_w) / denom_r)
            d_rough = (p_r - yr_float) * (rough_w / denom_r)

            valid_s = ysb >= 0
            ys_safe = np.where(valid_s, ysb, 0)
            sample_w = np.where(valid_s, sw_f64[ys_safe], 0.0)
            denom_s = max(float(np.sum(sample_w)), 1.0)
            shifted_s = np.clip(slope_logits - np.max(slope_logits, axis=1, keepdims=True), -30.0, 30.0)
            exp_s = np.exp(shifted_s)
            sum_exp_s = np.sum(exp_s, axis=1, keepdims=True)
            probs_s = exp_s / sum_exp_s
            log_probs_s = shifted_s - np.log(sum_exp_s)
            one_hot_s = eye3[ys_safe]
            ce = -np.sum(one_hot_s * log_probs_s, axis=1)
            slope_loss = float(np.sum(ce * sample_w) / denom_s)
            d_slope = float(args.slope_loss_weight) * (probs_s - one_hot_s) * (sample_w[:, None] / denom_s)

            d_out = np.column_stack([d_rough, d_slope])
            grads = {
                "head": {
                    "kernel": h1.T @ d_out,
                    "bias": np.sum(d_out, axis=0),
                }
            }
            d_h1 = d_out @ np_params["head"]["kernel"].T
            d_z1 = d_h1 * np.where(z1 >= 0.0, 1.0, h1 + 1.0)
            grads["hidden_1"] = {
                "kernel": h0.T @ d_z1,
                "bias": np.sum(d_z1, axis=0),
            }
            d_h0 = d_z1 @ np_params["hidden_1"]["kernel"].T
            d_z0 = d_h0 * np.where(z0 >= 0.0, 1.0, h0 + 1.0)
            grads["hidden_0"] = {
                "kernel": xb.T @ d_z0,
                "bias": np.sum(d_z0, axis=0),
            }

            prog = min(float(np_step) / max(float(total_steps), 1.0), 1.0)
            lr_t = float(args.lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bc1 = 1.0 - (0.9 ** np_step)
            bc2 = 1.0 - (0.999 ** np_step)
            for layer_name in ("hidden_0", "hidden_1", "head"):
                for sub_name in ("kernel", "bias"):
                    g = grads[layer_name][sub_name]
                    m_arr = 0.9 * np_m[layer_name][sub_name] + 0.1 * g
                    v_arr = 0.999 * np_v[layer_name][sub_name] + 0.001 * (g * g)
                    np_m[layer_name][sub_name] = m_arr
                    np_v[layer_name][sub_name] = v_arr
                    m_hat = m_arr / bc1
                    v_hat = v_arr / bc2
                    wd = 1e-4 * np_params[layer_name][sub_name]
                    np_params[layer_name][sub_name] -= lr_t * (m_hat / (np.sqrt(v_hat) + 1e-8) + wd)

            return rough_loss + float(args.slope_loss_weight) * slope_loss

    n_train = len(x_train)
    best_score = -1.0
    best_p_dict: dict[str, dict[str, np.ndarray]] | None = None
    best_metrics = {}

    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(n_train)
        losses = []
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            if has_jax:
                params, opt_state, loss = train_step_jax(
                    params,
                    opt_state,
                    jp.asarray(x_train[idx]),
                    jp.asarray(yr_train[idx]),
                    jp.asarray(ys_train[idx]),
                )
                losses.append(float(loss))
            else:
                losses.append(train_step_numpy(x_train[idx], yr_train[idx], ys_train[idx]))

        if has_jax:
            val_out = np.asarray(predict_jax(params, jp.asarray(x_val)))
        else:
            val_out = _predict_numpy_mlp(np_params, x_val)
        val_rough_prob = _sigmoid(val_out[:, 0])
        val_slope_probs = _softmax(val_out[:, 1:4])
        val_slope_pred = np.argmax(val_slope_probs, axis=1)

        val_r_valid = yr_val >= 0
        overall_rough_auc = roc_auc(yr_val[val_r_valid] == 1, val_rough_prob[val_r_valid]) or 0.0
        walk_r = val_r_valid & (m_val == 0)
        roll_r = val_r_valid & (m_val == 1)
        walk_rough_auc = roc_auc(yr_val[walk_r] == 1, val_rough_prob[walk_r]) or 0.0
        roll_rough_auc = roc_auc(yr_val[roll_r] == 1, val_rough_prob[roll_r]) or 0.0
        smooth_fpr = float(np.mean(val_rough_prob[val_r_valid & (yr_val == 0)] >= 0.65))
        rough_tpr = float(np.mean(val_rough_prob[val_r_valid & (yr_val == 1)] >= 0.65))

        val_s_valid = ys_val >= 0
        if np.any(val_s_valid):
            ys_true = ys_val[val_s_valid]
            ys_hat = val_slope_pred[val_s_valid]
            slope_acc = float(np.mean(ys_true == ys_hat))
            walk_s = val_s_valid & (m_val == 0)
            roll_s = val_s_valid & (m_val == 1)
            walk_slope_acc = float(np.mean(ys_val[walk_s] == val_slope_pred[walk_s])) if np.any(walk_s) else 0.0
            roll_slope_acc = float(np.mean(ys_val[roll_s] == val_slope_pred[roll_s])) if np.any(roll_s) else 0.0
            confusion = [[int(np.sum((ys_true == r) & (ys_hat == c))) for c in range(3)] for r in range(3)]
            recalls = {
                SLOPE_CLASS_NAMES[c]: (
                    float(np.mean(ys_hat[ys_true == c] == c)) if np.any(ys_true == c) else 0.0
                )
                for c in range(3)
            }
            macro_recall = float(np.mean(list(recalls.values())))
        else:
            slope_acc = walk_slope_acc = roll_slope_acc = macro_recall = 0.0
            confusion = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            recalls = {name: 0.0 for name in SLOPE_CLASS_NAMES}

        combined_score = 0.5 * overall_rough_auc + 0.5 * macro_recall
        if combined_score > best_score:
            best_score = combined_score
            if has_jax:
                best_p_dict = jax.tree_util.tree_map(np.asarray, params)["params"]
            else:
                best_p_dict = {
                    k: {sub: arr.astype(np.float32).copy() for sub, arr in v.items()}
                    for k, v in np_params.items()
                }
            best_metrics = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "combined_score": combined_score,
                "rough_overall_auc": overall_rough_auc,
                "rough_walk_auc": walk_rough_auc,
                "rough_roll_auc": roll_rough_auc,
                "smooth_fpr_at_0.65": smooth_fpr,
                "rough_tpr_at_0.65": rough_tpr,
                "slope_3class_accuracy": slope_acc,
                "slope_macro_recall": macro_recall,
                "slope_walk_accuracy": walk_slope_acc,
                "slope_roll_accuracy": roll_slope_acc,
                "slope_class_recall": recalls,
                "slope_confusion_matrix_rows_true_cols_pred": confusion,
                "slope_class_names": list(SLOPE_CLASS_NAMES),
            }
        if epoch in (1, 10, 20, 30, args.epochs):
            print(
                f"[epoch {epoch:02d}] loss={np.mean(losses):.4f} "
                f"rough_auc={overall_rough_auc:.4f} (walk={walk_rough_auc:.4f}, roll={roll_rough_auc:.4f}) "
                f"slope_acc={slope_acc:.4f} macro_rec={macro_recall:.4f} "
                f"rec(down/flat/up)=({recalls['downhill']:.3f}/{recalls['flat']:.3f}/{recalls['uphill']:.3f})",
                flush=True,
            )

    assert best_p_dict is not None
    p_dict = best_p_dict
    export_doc = {
        "schema": "terrain_estimator_mlp_v3",
        "input_dim": int(features.shape[1]),
        "input_layout": "history_20x36_flat + [mode_walk, mode_roll, cmd_vx]",
        "output_layout": "[logit_rough, logit_downhill, logit_flat, logit_uphill]",
        "slope_classes": list(SLOPE_CLASS_NAMES),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "clip": 10.0,
        "layers": [
            {
                "name": name,
                "activation": "linear" if name == "head" else "elu",
                "kernel": np.asarray(p_dict[name]["kernel"], dtype=np.float32).tolist(),
                "bias": np.asarray(p_dict[name]["bias"], dtype=np.float32).tolist(),
            }
            for name in ("hidden_0", "hidden_1", "head")
        ],
        "metrics": best_metrics,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "terrain_estimator.json").write_text(json.dumps(export_doc), encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3B v3 train] Saved {args.out / 'terrain_estimator.json'}; best={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
