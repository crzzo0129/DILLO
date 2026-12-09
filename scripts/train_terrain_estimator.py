#!/usr/bin/env python3
"""Train Stage 3B lightweight 723->128->64->2 terrain estimator and export pure JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.benchmark_terrain_boundary import roc_auc


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    import flax.linen as nn
    import jax
    import jax.numpy as jp
    import optax

    with np.load(args.dataset, allow_pickle=False) as archive:
        features = np.asarray(archive["features"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int32)
        rough_mm = np.asarray(archive["rough_mm"], dtype=np.float32)
        slope_deg = np.asarray(archive["slope_deg"], dtype=np.float32)
        mode_id = np.asarray(archive["mode_id"], dtype=np.int32)
        episode_id = np.asarray(archive["episode_id"], dtype=np.int32)

    unique_eps = np.unique(episode_id)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_eps)
    n_val_ep = max(2, int(round(0.2 * len(unique_eps))))
    val_eps = set(unique_eps[:n_val_ep].tolist())
    val_mask = np.isin(episode_id, list(val_eps))
    train_mask = ~val_mask

    mean = features[train_mask].mean(axis=0).astype(np.float32)
    std = np.maximum(features[train_mask].std(axis=0), 1e-3).astype(np.float32)

    x_train = np.clip((features[train_mask] - mean) / std, -10.0, 10.0)
    x_val = np.clip((features[val_mask] - mean) / std, -10.0, 10.0)

    y_train = labels[train_mask]
    y_val = labels[val_mask]
    r_train = rough_mm[train_mask] / 30.0
    r_val = rough_mm[val_mask] / 30.0
    s_train = slope_deg[train_mask] / 10.0
    s_val = slope_deg[val_mask] / 10.0
    m_val = mode_id[val_mask]

    class EstimatorMLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            h = nn.elu(nn.Dense(128, name="hidden_0")(x))
            h = nn.elu(nn.Dense(64, name="hidden_1")(h))
            return nn.Dense(3, name="head")(h)

    model = EstimatorMLP()
    key = jax.random.PRNGKey(args.seed)
    params = model.init(key, jp.zeros((1, features.shape[1]), dtype=jp.float32))

    steps_per_epoch = max(1, int(math.ceil(len(x_train) / args.batch_size)))
    total_steps = args.epochs * steps_per_epoch
    schedule = optax.cosine_decay_schedule(args.lr, decay_steps=total_steps, alpha=0.05)
    tx = optax.adamw(learning_rate=schedule, weight_decay=1e-4)
    opt_state = tx.init(params)

    @jax.jit
    def train_step(params, opt_state, xb, yb, rb, sb):
        def loss_fn(p):
            out = model.apply(p, xb)
            logits = out[:, 0]
            pred_r = out[:, 1]
            pred_s = out[:, 2]
            valid = yb >= 0
            y_float = jp.where(valid, yb.astype(jp.float32), 0.0)
            bce = optax.sigmoid_binary_cross_entropy(logits, y_float)
            bce_loss = jp.sum(jp.where(valid, bce, 0.0)) / jp.maximum(jp.sum(valid), 1.0)
            huber_r = jp.mean(optax.huber_loss(pred_r, rb, delta=0.5))
            huber_s = jp.mean(optax.huber_loss(pred_s, sb, delta=0.5))
            return bce_loss + 0.25 * huber_r + 0.25 * huber_s

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    @jax.jit
    def predict(params, xb):
        return model.apply(params, xb)

    n_train = len(x_train)
    best_auc = -1.0
    best_params = params
    best_metrics = {}

    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(n_train)
        losses = []
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            params, opt_state, loss = train_step(
                params,
                opt_state,
                jp.asarray(x_train[idx]),
                jp.asarray(y_train[idx]),
                jp.asarray(r_train[idx]),
                jp.asarray(s_train[idx]),
            )
            losses.append(float(loss))

        val_out = np.asarray(predict(params, jp.asarray(x_val)))
        val_prob = _sigmoid(val_out[:, 0])
        val_valid = y_val >= 0
        overall_auc = roc_auc(y_val[val_valid] == 1, val_prob[val_valid]) or 0.0
        walk_mask = val_valid & (m_val == 0)
        roll_mask = val_valid & (m_val == 1)
        walk_auc = roc_auc(y_val[walk_mask] == 1, val_prob[walk_mask]) or 0.0
        roll_auc = roc_auc(y_val[roll_mask] == 1, val_prob[roll_mask]) or 0.0
        flat_fpr = float(np.mean(val_prob[val_valid & (y_val == 0)] >= 0.65))
        rough_tpr = float(np.mean(val_prob[val_valid & (y_val == 1)] >= 0.65))
        rmse_mm = float(np.sqrt(np.mean((val_out[:, 1] * 30.0 - r_val * 30.0) ** 2)))
        slope_rmse_deg = float(np.sqrt(np.mean((val_out[:, 2] * 10.0 - s_val * 10.0) ** 2)))

        if overall_auc > best_auc:
            best_auc = overall_auc
            best_params = jax.tree_util.tree_map(np.asarray, params)
            best_metrics = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "overall_auc": overall_auc,
                "walk_auc": walk_auc,
                "roll_auc": roll_auc,
                "flat_fpr_at_0.65": flat_fpr,
                "rough_tpr_at_0.65": rough_tpr,
                "rough_mm_rmse": rmse_mm,
                "slope_deg_rmse": slope_rmse_deg,
            }
        if epoch in (1, 10, 20, 30, args.epochs):
            print(
                f"[epoch {epoch:02d}] loss={np.mean(losses):.4f} "
                f"val_auc={overall_auc:.4f} walk_auc={walk_auc:.4f} roll_auc={roll_auc:.4f} "
                f"flat_fpr={flat_fpr:.3f} rough_tpr={rough_tpr:.3f} rmse={rmse_mm:.1f}mm slope_rmse={slope_rmse_deg:.2f}deg",
                flush=True,
            )

    p_dict = best_params["params"]
    export_doc = {
        "schema": "terrain_estimator_mlp_v2",
        "input_dim": int(features.shape[1]),
        "input_layout": "history_20x36_flat + [mode_walk, mode_roll, cmd_vx]",
        "output_layout": "[logit_unrollable, rough_mm/30, signed_slope_deg/10]",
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
    print(f"[Stage 3B train] Saved {args.out / 'terrain_estimator.json'}; best={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
