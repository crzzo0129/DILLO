"""Shared PPO network factories for rolling policies."""

from __future__ import annotations

import math

import numpy as np

from dillo_mjx.environment_3d import mirror_rolling_observation_3d


TANH_NORMAL_MIN_STD = 1e-3


def _network_factory(hidden_layers, activation_name):
    import jax.nn as jnn
    from brax.training.agents.ppo import networks

    activation = {
        "elu": jnn.elu,
        "relu": jnn.relu,
        "swish": jnn.swish,
        "tanh": jnn.tanh,
    }[activation_name]

    def factory(*args, **kwargs):
        return networks.make_ppo_networks(
            *args,
            policy_hidden_layer_sizes=tuple(hidden_layers),
            activation=activation,
            **kwargs,
        )

    return factory


def _tanh_normal_scale_logit(
    initial_std: float,
    minimum_std: float = TANH_NORMAL_MIN_STD,
) -> float:
    """Invert Brax's softplus scale transform for a requested initial std."""

    adjusted_std = initial_std - minimum_std
    if adjusted_std <= 0.0:
        raise ValueError("initial_std must exceed minimum_std")
    if adjusted_std > 20.0:
        return adjusted_std
    return math.log(math.expm1(adjusted_std))


def _observation_width(observation_size) -> int:
    """Return the final state width from Brax's int or shape tuple."""

    if isinstance(observation_size, (int, np.integer)):
        width = int(observation_size)
    elif isinstance(observation_size, (tuple, list)) and observation_size:
        width = int(observation_size[-1])
    else:
        raise ValueError(
            f"Unsupported policy observation size: {observation_size!r}"
        )
    if width <= 0:
        raise ValueError("Policy observation width must be positive")
    return width


def _reflection_equivariant_policy_parameters_3d(
    xp,
    policy_parameters,
    mirrored_policy_parameters,
    action_size=8,
):
    """Project raw policy parameters onto the rolling reflection symmetry."""

    if action_size % 2:
        raise ValueError("rolling action_size must be even")
    common_size = action_size // 2
    location = policy_parameters[..., :action_size]
    mirrored_location = mirrored_policy_parameters[..., :action_size]
    common_location = 0.5 * (
        location[..., :common_size]
        + mirrored_location[..., :common_size]
    )
    differential_location = 0.5 * (
        location[..., common_size:]
        - mirrored_location[..., common_size:]
    )
    scale_parameters = 0.5 * (
        policy_parameters[..., action_size:]
        + mirrored_policy_parameters[..., action_size:]
    )
    return xp.concatenate(
        (common_location, differential_location, scale_parameters),
        axis=-1,
    )


def _zero_centered_residual_network_factory(
    hidden_layers,
    activation_name,
    initial_std,
    *,
    reflection_equivariant=False,
):
    """Build PPO networks whose initial residual policy is centered at zero."""

    import jax.numpy as jnp
    import jax.nn as jnn
    from brax.training import networks as training_networks
    from brax.training import types as training_types
    from brax.training.agents.ppo import networks as ppo_networks
    from flax import linen

    activation = {
        "elu": jnn.elu,
        "relu": jnn.relu,
        "swish": jnn.swish,
        "tanh": jnn.tanh,
    }[activation_name]
    hidden_layer_sizes = tuple(hidden_layers)
    scale_logit = _tanh_normal_scale_logit(initial_std)

    class ResidualPolicyModule(linen.Module):
        action_size: int

        @linen.compact
        def __call__(self, observation):
            hidden = observation
            for index, layer_size in enumerate(hidden_layer_sizes):
                hidden = linen.Dense(
                    layer_size,
                    kernel_init=jnn.initializers.lecun_uniform(),
                    name=f"hidden_{index}",
                )(hidden)
                hidden = activation(hidden)
            location = linen.Dense(
                self.action_size,
                kernel_init=jnn.initializers.zeros,
                bias_init=jnn.initializers.zeros,
                name="location",
            )(hidden)
            scale = linen.Dense(
                self.action_size,
                kernel_init=jnn.initializers.zeros,
                bias_init=jnn.initializers.constant(scale_logit),
                name="scale",
            )(hidden)
            return jnp.concatenate((location, scale), axis=-1)

    def factory(
        observation_size,
        action_size,
        preprocess_observations_fn=(
            training_types.identity_observation_preprocessor
        ),
    ):
        base_networks = ppo_networks.make_ppo_networks(
            observation_size,
            action_size,
            preprocess_observations_fn=preprocess_observations_fn,
            policy_hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
        )
        policy_module = ResidualPolicyModule(action_size=action_size)
        dummy_observation = jnp.zeros(
            (1, _observation_width(observation_size))
        )

        def apply(processor_params, policy_params, observation):
            processed_observation = preprocess_observations_fn(
                observation, processor_params
            )
            policy_parameters = policy_module.apply(
                policy_params, processed_observation
            )
            if not reflection_equivariant:
                return policy_parameters
            mirrored_observation = mirror_rolling_observation_3d(
                jnp, observation
            )
            processed_mirrored_observation = preprocess_observations_fn(
                mirrored_observation, processor_params
            )
            mirrored_policy_parameters = policy_module.apply(
                policy_params, processed_mirrored_observation
            )
            return _reflection_equivariant_policy_parameters_3d(
                jnp,
                policy_parameters,
                mirrored_policy_parameters,
                action_size,
            )

        policy_network = training_networks.FeedForwardNetwork(
            init=lambda key: policy_module.init(key, dummy_observation),
            apply=apply,
        )
        return ppo_networks.PPONetworks(
            policy_network=policy_network,
            value_network=base_networks.value_network,
            parametric_action_distribution=(
                base_networks.parametric_action_distribution
            ),
        )

    return factory
