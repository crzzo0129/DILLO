"""Dependency-light contracts for rolling Student DR PPO."""

from __future__ import annotations

from collections.abc import Mapping
import math

from dillo_mjx.deployment_rolling_3d import (
    ROLLING_CONTROLLER_ACTION_SIZE_3D,
    ROLLING_EFFECTIVE_ACTION_INDICES_3D,
)


ROLLING_STUDENT_PPO_ACTION_SIZE_3D = 8
ROLLING_STUDENT_PPO_CRITIC_OBSERVATION_SIZE_3D = 65


def tanh_normal_scale_logit_3d(initial_std: float) -> float:
    """Inverse of softplus(scale_logit) + 0.001 used by Brax."""

    if not math.isfinite(initial_std) or initial_std <= 0.001:
        raise ValueError("initial policy std must be finite and greater than 0.001")
    adjusted = initial_std - 0.001
    return adjusted if adjusted > 20.0 else math.log(math.expm1(adjusted))


def _params_mapping(tree):
    if not isinstance(tree, Mapping) or "params" not in tree:
        raise ValueError("expected Flax parameters with a 'params' mapping")
    params = tree["params"]
    if not isinstance(params, Mapping):
        raise ValueError("Flax 'params' must be a mapping")
    return params


def controller_student_output_layer_name_3d(
    student_params,
    *,
    hidden_layers=(512, 256, 128),
):
    """Find the 12-output head in distillation or exported-PPO Students."""

    student = _params_mapping(student_params)
    exported_head_name = f"hidden_{len(hidden_layers)}"
    for name in ("location", exported_head_name):
        if name not in student:
            continue
        layer = student[name]
        if not isinstance(layer, Mapping):
            continue
        kernel = layer.get("kernel")
        bias = layer.get("bias")
        if (
            getattr(kernel, "ndim", None) == 2
            and kernel.shape[1] == ROLLING_CONTROLLER_ACTION_SIZE_3D
            and getattr(bias, "shape", None)
            == (ROLLING_CONTROLLER_ACTION_SIZE_3D,)
        ):
            return name
    raise ValueError(
        "Student must contain a 12-output 'location' layer or an exported "
        f"PPO output layer named '{exported_head_name}'"
    )


def initialize_ppo_actor_from_student_3d(
    xp,
    ppo_params,
    student_params,
    *,
    hidden_layers=(512, 256, 128),
    initial_std=0.05,
    action_size=ROLLING_STUDENT_PPO_ACTION_SIZE_3D,
):
    """Copy a deterministic 12-output Student into an 8- or 12-action PPO actor."""

    if action_size not in (
        ROLLING_STUDENT_PPO_ACTION_SIZE_3D,
        ROLLING_CONTROLLER_ACTION_SIZE_3D,
    ):
        raise ValueError(
            f"action_size must be {ROLLING_STUDENT_PPO_ACTION_SIZE_3D} or "
            f"{ROLLING_CONTROLLER_ACTION_SIZE_3D}, got {action_size}"
        )

    ppo = _params_mapping(ppo_params)
    student = _params_mapping(student_params)
    result = {name: dict(value) for name, value in ppo.items()}
    for index, width in enumerate(hidden_layers):
        name = f"hidden_{index}"
        if name not in student or name not in ppo:
            raise ValueError(f"missing compatible hidden layer: {name}")
        source = student[name]
        target = ppo[name]
        if (
            source["kernel"].shape != target["kernel"].shape
            or source["bias"].shape != target["bias"].shape
            or source["bias"].shape != (width,)
        ):
            raise ValueError(f"Student/PPO hidden layer mismatch: {name}")
        result[name] = {
            **target,
            "kernel": xp.asarray(source["kernel"]),
            "bias": xp.asarray(source["bias"]),
        }

    head_name = f"hidden_{len(hidden_layers)}"
    if head_name not in ppo:
        raise ValueError(f"PPO actor is missing its output layer: {head_name}")
    source_head_name = controller_student_output_layer_name_3d(
        student_params, hidden_layers=hidden_layers
    )
    source_head = student[source_head_name]
    target_head = ppo[head_name]
    if action_size == ROLLING_CONTROLLER_ACTION_SIZE_3D:
        source_kernel = xp.asarray(source_head["kernel"])
        source_bias = xp.asarray(source_head["bias"])
    else:
        indices = xp.asarray(ROLLING_EFFECTIVE_ACTION_INDICES_3D)
        source_kernel = xp.take(source_head["kernel"], indices, axis=1)
        source_bias = xp.take(source_head["bias"], indices, axis=0)
    if (
        target_head["kernel"].shape
        != (source_kernel.shape[0], 2 * action_size)
        or target_head["bias"].shape != (2 * action_size,)
    ):
        raise ValueError(
            f"PPO actor must have a {action_size}-location/{action_size}-scale tanh head"
        )
    scale_logit = tanh_normal_scale_logit_3d(initial_std)
    result[head_name] = {
        **target_head,
        "kernel": xp.concatenate(
            (source_kernel, xp.zeros_like(source_kernel)), axis=1
        ),
        "bias": xp.concatenate(
            (
                source_bias,
                xp.full((action_size,), scale_logit, dtype=source_bias.dtype),
            )
        ),
    }
    return {**ppo_params, "params": result}


def expand_ppo_actor_to_controller_3d(xp, ppo_params):
    """Convert an 8- or 12-action tanh-normal PPO actor to a 12-output actor tree."""

    params = _params_mapping(ppo_params)
    dense_names = sorted(
        (name for name in params if name.startswith("hidden_")),
        key=lambda name: int(name.split("_")[-1]),
    )
    if not dense_names:
        raise ValueError("PPO actor has no hidden layers")
    head_name = dense_names[-1]
    head = params[head_name]
    if head["bias"].shape == (2 * ROLLING_CONTROLLER_ACTION_SIZE_3D,):
        controller_kernel = xp.asarray(head["kernel"][:, :ROLLING_CONTROLLER_ACTION_SIZE_3D])
        controller_bias = xp.asarray(head["bias"][:ROLLING_CONTROLLER_ACTION_SIZE_3D])
    elif head["bias"].shape == (2 * ROLLING_STUDENT_PPO_ACTION_SIZE_3D,):
        action_size = ROLLING_STUDENT_PPO_ACTION_SIZE_3D
        location_kernel = head["kernel"][:, :action_size]
        location_bias = head["bias"][:action_size]
        controller_kernel = xp.zeros(
            (location_kernel.shape[0], 12), dtype=location_kernel.dtype
        )
        controller_bias = xp.zeros((12,), dtype=location_bias.dtype)
        indices = xp.asarray(ROLLING_EFFECTIVE_ACTION_INDICES_3D)
        if hasattr(controller_kernel, "at"):
            controller_kernel = controller_kernel.at[:, indices].set(location_kernel)
            controller_bias = controller_bias.at[indices].set(location_bias)
        else:
            controller_kernel[:, ROLLING_EFFECTIVE_ACTION_INDICES_3D] = location_kernel
            controller_bias[list(ROLLING_EFFECTIVE_ACTION_INDICES_3D)] = location_bias
    else:
        raise ValueError("expected an 8- or 12-action tanh-normal PPO output head")
    result = {name: dict(value) for name, value in params.items()}
    result[head_name] = {
        **head,
        "kernel": controller_kernel,
        "bias": controller_bias,
    }
    return {**ppo_params, "params": result}


def reset_ppo_actor_policy_std_3d(xp, ppo_params, *, initial_std: float):
    """Preserve PPO actor location weights while resetting exploration std."""

    params = _params_mapping(ppo_params)
    dense_names = sorted(
        (name for name in params if name.startswith("hidden_")),
        key=lambda name: int(name.split("_")[-1]),
    )
    if not dense_names:
        raise ValueError("PPO actor has no hidden layers")
    head_name = dense_names[-1]
    head = params[head_name]
    kernel = head.get("kernel")
    bias = head.get("bias")
    supported_sizes = (
        ROLLING_STUDENT_PPO_ACTION_SIZE_3D,
        ROLLING_CONTROLLER_ACTION_SIZE_3D,
    )
    bias_shape = getattr(bias, "shape", None)
    action_size = bias_shape[0] // 2 if bias_shape in ((16,), (24,)) else -1
    if (
        action_size not in supported_sizes
        or getattr(kernel, "ndim", None) != 2
        or kernel.shape[1] != 2 * action_size
    ):
        raise ValueError("expected an 8- or 12-action tanh-normal PPO output head")
    location_kernel = kernel[:, :action_size]
    location_bias = bias[:action_size]
    scale_logit = tanh_normal_scale_logit_3d(initial_std)
    scale_kernel = xp.zeros_like(location_kernel)
    scale_bias = xp.full((action_size,), scale_logit, dtype=location_bias.dtype)
    result = {name: dict(value) for name, value in params.items()}
    result[head_name] = {
        **head,
        "kernel": xp.concatenate((location_kernel, scale_kernel), axis=1),
        "bias": xp.concatenate((location_bias, scale_bias)),
    }
    return {**ppo_params, "params": result}
