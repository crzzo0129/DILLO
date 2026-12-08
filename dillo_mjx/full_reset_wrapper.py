"""Shared Brax full-reset wrapper that resets state.info and preserves timeout truncation."""


def select_reset_lanes_brax(xp, done, fresh, current):
    """Select entire per-environment leaves, including histories and RNG keys."""
    mask = done.reshape(done.shape + (1,) * (current.ndim - done.ndim))
    return xp.where(mask, fresh, current)


def propagate_timeout_truncation(xp, info, metrics):
    """Preserve env-reported time_out in EpisodeWrapper truncation unless failed."""
    if "time_out" not in info or "truncation" not in info:
        return info
    next_info = dict(info)
    truncation = xp.maximum(
        info["truncation"],
        info["time_out"].astype(info["truncation"].dtype),
    )
    if "failed" in metrics:
        truncation = xp.where(metrics["failed"] > 0.5, 0.0, truncation)
    next_info["truncation"] = truncation
    return next_info


def wrap_full_reset_brax_env(
    env,
    episode_length,
    action_repeat=1,
    randomization_fn=None,
):
    """Brax wrap_env_fn: vmap/DR + EpisodeWrapper + full state.info auto-reset.

    Preserves terminal reward/done/metrics/truncation for PPO while resetting
    pipeline_state, obs, and all task-owned info fields (histories, commands,
    step counters, bias/latency draws, etc.) with fresh RNG on ended lanes.
    """
    import jax
    import jax.numpy as jp
    from brax.envs.base import Wrapper
    from brax.envs.wrappers import training

    vector_env = (
        training.VmapWrapper(env)
        if randomization_fn is None
        else training.DomainRandomizationVmapWrapper(env, randomization_fn)
    )

    class FullResetWrapper(Wrapper):
        def reset(self, rng):
            state = self.env.reset(rng)
            return state.replace(
                info={
                    **state.info,
                    "full_reset_rng": rng,
                    "full_reset_needs_reset": jp.zeros_like(
                        state.done, dtype=bool
                    ),
                }
            )

        def step(self, state, action):
            info = dict(state.info)
            pending = info["full_reset_needs_reset"]

            def choose_pending(fresh, old):
                return select_reset_lanes_brax(jp, pending, fresh, old)

            for name in (
                "steps",
                "truncation",
                "episode_done",
                "episode_metrics",
                "time_out",
            ):
                if name in info:
                    info[name] = jax.tree_util.tree_map(
                        lambda old: choose_pending(jp.zeros_like(old), old),
                        info[name],
                    )
            state = state.replace(info=info, done=jp.zeros_like(state.done))
            terminal = self.env.step(state, action)
            terminal = terminal.replace(
                info=propagate_timeout_truncation(
                    jp, terminal.info, terminal.metrics
                )
            )
            done = terminal.done > 0.0

            def reset_ended(current):
                keys = jax.vmap(lambda key: jax.random.split(key, 2))(
                    current.info["full_reset_rng"]
                )
                fresh = self.env.reset(keys[:, 0])

                def choose(new, old):
                    return select_reset_lanes_brax(jp, done, new, old)

                terminal_fields = {
                    "steps",
                    "truncation",
                    "episode_done",
                    "episode_metrics",
                    "time_out",
                }
                next_info = dict(current.info)
                for name in fresh.info:
                    if name not in terminal_fields:
                        next_info[name] = jax.tree_util.tree_map(
                            choose, fresh.info[name], current.info[name]
                        )
                next_info["full_reset_rng"] = choose(
                    keys[:, 1], current.info["full_reset_rng"]
                )
                return current.replace(
                    pipeline_state=jax.tree_util.tree_map(
                        choose, fresh.pipeline_state, current.pipeline_state
                    ),
                    obs=jax.tree_util.tree_map(
                        choose, fresh.obs, current.obs
                    ),
                    info=next_info,
                )

            result = jax.lax.cond(
                jp.any(done), reset_ended, lambda current: current, terminal
            )
            return result.replace(
                info={**result.info, "full_reset_needs_reset": done}
            )

    return FullResetWrapper(
        training.EpisodeWrapper(
            vector_env, episode_length, action_repeat=action_repeat
        )
    )
