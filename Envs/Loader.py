# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Loader.py
@Author       : Yunchar
@Description  : Gymnasium-first continuous-control environment factory.
@Reference    : None.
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
    delayed_reward_frequency: Optional[int] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """
    Create a seeded flat-observation continuous-control environment.
    Args:
        env_id: Registered Gymnasium or Gym environment identifier.
        seed: Reset and action-space seed.
        delayed_reward_frequency: Optional delayed reward interval.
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
    env = FlatObservationWrapper(env)
    if delayed_reward_frequency is not None and delayed_reward_frequency > 1:
        env = DelayedRewardWrapper(env, delayed_reward_frequency)
    try:
        env.reset(seed=seed)
    except TypeError:
        env.seed(seed)
        env.reset()
    env.action_space.seed(seed)
    return env

