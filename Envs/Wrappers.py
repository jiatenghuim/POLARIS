# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Wrappers.py
@Author       : Yunchar
@Description  : Delayed-reward and flat-observation environment wrappers.
@Reference    : None.
"""

from typing import Any

import numpy as np

try:
    import gymnasium as gym
except ImportError:
    import gym


class FlatObservationWrapper(gym.ObservationWrapper):
    """
    Flatten finite-dimensional Box observations for MLP agents.
    Methods:
        1. __init__: Initialization.
        2. observation: Flatten one observation.
    """

    def __init__(self, env: gym.Env) -> None:
        """
        Initialization.
        Args:
            env: Base environment with a Box observation space.
        """
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError("POLARIS V1 requires a continuous Box observation space.")
        low = np.asarray(env.observation_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.observation_space.high, dtype=np.float32).reshape(-1)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        """
        Flatten one observation.
        Args:
            observation: Base environment observation.
        Returns:
            Contiguous float32 observation vector.
        """
        return np.asarray(observation, dtype=np.float32).reshape(-1)


class DelayedRewardWrapper(gym.Wrapper):
    """
    Accumulate environment reward and release it periodically or at episode end.
    Methods:
        1. __init__: Initialization.
        2. reset: Reset the delayed reward accumulator.
        3. step: Apply delayed reward emission while preserving termination semantics.
    """

    def __init__(self, env: gym.Env, reward_frequency: int = 20) -> None:
        """
        Initialization.
        Args:
            env: Base environment.
            reward_frequency: Number of steps between accumulated reward emissions.
        """
        super().__init__(env)
        # Setups
        if reward_frequency <= 0:
            raise ValueError("reward_frequency must be positive.")
        self.reward_frequency = int(reward_frequency)

        # Parameters
        self._accumulated_reward = 0.0
        self._step_count = 0

    def reset(self, **kwargs: Any) -> Any:
        """
        Reset the delayed reward accumulator.
        Args:
            kwargs: Environment reset keyword arguments.
        Returns:
            Base environment reset result.
        """
        self._accumulated_reward = 0.0
        self._step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """
        Apply delayed reward emission while preserving termination semantics.
        Args:
            action: Environment action.
        Returns:
            Gymnasium observation, delayed reward, termination, truncation, and information.
        """
        observation, ground_truth_reward, terminated, truncated, info = self.env.step(action)
        ground_truth_reward = float(ground_truth_reward)
        self._step_count += 1
        self._accumulated_reward += ground_truth_reward
        reward_released = bool(
            self._step_count % self.reward_frequency == 0 or terminated or truncated
        )
        if reward_released:
            delayed_reward = self._accumulated_reward
            self._accumulated_reward = 0.0
        else:
            delayed_reward = 0.0
        updated_info = dict(info)
        updated_info["ground_truth_reward"] = ground_truth_reward
        updated_info["delayed_reward"] = float(delayed_reward)
        updated_info["reward_released"] = reward_released
        return observation, float(delayed_reward), terminated, truncated, updated_info
