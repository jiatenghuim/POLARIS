# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Loader.py
@Author       : Yunchar
@Description  : Gymnasium-first continuous-control environment factory.
@Reference    : SORS delayed-reward protocol.
"""

from typing import Any, Optional

try:
    import gymnasium as gym
except ImportError:
    import gym

from Envs.Wrappers import DelayedRewardWrapper, FlatObservationWrapper


def make_env(
    env_id: str,
    seed: int,
    reward_mode: str = "dense",
    reward_delay_steps: int = 20,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """
    Create a seeded flat-observation continuous-control environment.
    Args:
        env_id: Registered Gymnasium or Gym environment identifier.
        seed: Reset and action-space seed.
        reward_mode: Benchmark reward mode, either dense or delayed.
        reward_delay_steps: Number of steps between delayed reward emissions.
        render_mode: Optional environment render mode.
    Returns:
        Wrapped continuous-control environment.
    """
    kwargs: dict[str, Any] = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    env = gym.make(env_id, **kwargs)
    if not isinstance(env.action_space, gym.spaces.Box):
        env.close()
        raise TypeError("POLARIS-SAC V1 supports only continuous Box action spaces.")
    normalized_reward_mode = str(reward_mode).lower()
    if normalized_reward_mode not in {"dense", "delayed"}:
        env.close()
        raise ValueError("reward_mode must be either 'dense' or 'delayed'.")
    if normalized_reward_mode == "delayed":
        env = DelayedRewardWrapper(env, reward_delay_steps)
    env = FlatObservationWrapper(env)
    try:
        env.reset(seed=seed)
    except TypeError:
        env.seed(seed)
        env.reset()
    env.action_space.seed(seed)
    return env
