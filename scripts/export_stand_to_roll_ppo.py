#!/usr/bin/env python3
"""Export any Stand-to-Roll PPO checkpoint directly to standalone RTNeural JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.export_rtneural import _array, _dense_layers, _load_checkpoint, _run_layers, _split_params, _write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="PPO params file or Orbax step directory")
    parser.add_argument("--bc-params", type=Path, required=True)
    parser.add_argument("--geometry", default="rollingquad_2_abd10_convex")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from dillo_mjx.config_stand_to_roll import StandToRollConfig
    from dillo_mjx.deployment_rolling_3d import CONTROLLER_JOINT_NAMES_3D, HARDWARE_CONTROLLER_JOINT_NAMES_3D
    from dillo_mjx.environment_3d import model_path_3d
    from dillo_mjx.stand_to_roll_training import BC_CONTRACT_VERSION, action_center_and_scale
    import mujoco

    if args.checkpoint.is_dir():
        from brax.training.agents.ppo import checkpoint as ppo_checkpoint

        loaded = ppo_checkpoint.load(str(args.checkpoint.resolve()))
    else:
        loaded = _load_checkpoint(str(args.checkpoint.resolve()))

    _, actor = _split_params(loaded)
    norm, _ = _load_checkpoint(str(args.bc_params.resolve()))
    if int(norm.get("contract_version", 0)) != BC_CONTRACT_VERSION:
        raise ValueError("Expected v2 BC normalizer")
    mean, std = _array(norm["mean"], "mean"), _array(norm["std"], "std")
    clip = float(norm["clip"])
    dense = _dense_layers(actor)
    if dense[0][1].shape[0] != 720 or dense[-1][1].shape[1] != 24:
        raise ValueError(f"Expected 720->24 actor, got {dense[0][1].shape[0]}->{dense[-1][1].shape[1]}")

    def layer(kernel, bias, activation):
        return {
            "type": "dense",
            "shape": [1, len(bias)],
            "weights": [kernel.tolist(), bias.tolist()],
            "activation": activation,
        }

    inv_std = np.diag(1.0 / std).astype(np.float32)
    layers = [
        layer(
            np.concatenate((inv_std, inv_std), axis=1),
            np.concatenate((-mean / std + clip, -mean / std - clip)),
            "relu",
        )
    ]
    for index, (_, kernel, bias) in enumerate(dense):
        kernel, bias = kernel.copy(), bias.copy()
        if index == 0:
            bias -= clip * np.sum(kernel, axis=0)
            kernel = np.concatenate((kernel, -kernel), axis=0)
        if index == len(dense) - 1:
            kernel, bias = kernel[:, :12], bias[:12]
        layers.append(layer(kernel, bias, "tanh" if index == len(dense) - 1 else "elu"))

    task = StandToRollConfig(geometry=args.geometry)
    center, scale = action_center_and_scale(task)
    model = mujoco.MjModel.from_xml_path(str(model_path_3d(task.geometry)))
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in CONTROLLER_JOINT_NAMES_3D]
    aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n + "_servo") for n in CONTROLLER_JOINT_NAMES_3D]
    kp, kd = model.actuator_gainprm[aids, 0], -model.actuator_biasprm[aids, 2]

    rng = np.random.default_rng(7)
    obs = (mean + std * rng.uniform(-2 * clip, 2 * clip, (64, 720))).astype(np.float32)
    value = np.clip((obs - mean) / std, -clip, clip)
    for index, (_, kernel, bias) in enumerate(dense):
        if index == len(dense) - 1:
            value = np.tanh(value @ kernel[:, :12] + bias[:12])
        else:
            value = value @ kernel + bias
            value = np.where(value > 0, value, np.expm1(np.minimum(value, 0)))
    exported = _run_layers(obs, layers)
    error = float(np.max(np.abs(exported - value)))
    if not np.isfinite(error) or error > 1e-4:
        raise RuntimeError(f"JSON conversion mismatch: {error}")

    document = {
        "in_shape": [1, 720],
        "out_shape": [1, 12],
        "layers": layers,
        "observation_history": 20,
        "default_joint_pos": center.tolist(),
        "action_scale": scale.tolist(),
        "joint_lower_limits": model.jnt_range[ids, 0].tolist(),
        "joint_upper_limits": model.jnt_range[ids, 1].tolist(),
        "kp": float(kp[0]),
        "kd": float(kd[0]),
        "use_imu": True,
        "control_orientation": False,
        "joint_names": list(HARDWARE_CONTROLLER_JOINT_NAMES_3D),
        "export_contract": "stand_to_roll_ppo_clipped_bc_norm_v1",
        "bc_sha256": hashlib.sha256(args.bc_params.resolve().read_bytes()).hexdigest(),
        "conversion_max_action_error": error,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(str(args.out.resolve()), document)
    print(f"Exported Stand-to-Roll PPO -> {args.out} (max_err={error:.3g})", flush=True)


if __name__ == "__main__":
    main()
