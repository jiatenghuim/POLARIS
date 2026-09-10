# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Wrappers.py
@Author       : Yunchar
@Description  : Delayed-reward and flat-observation environment wrappers.
@Reference    : None.
"""

from typing import Any, Dict, Tuple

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
        4. _delay: Update the accumulator and emit a delayed reward when required.
    """

    def __init__(self, env: gym.Env, reward_frequency: int) -> None:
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
        self.accumulated_reward = 0.0
        self.elapsed_steps = 0

    def reset(self, **kwargs: Any) -> Any:
        """
        Reset the delayed reward accumulator.
        Args:
            kwargs: Environment reset keyword arguments.
        Returns:
            Base environment reset result.
        """
        self.accumulated_reward = 0.0
        self.elapsed_steps = 0
        return self.env.reset(**kwargs)

    def step(self, action: np.ndarray) -> Any:
        """
        Apply delayed reward emission while preserving termination semantics.
        Args:
            action: Environment action.
        Returns:
            Environment step tuple using the base API version.
        """
        result = self.env.step(action)
        if len(result) == 5:
            observation, reward, terminated, truncated, info = result
            done = bool(terminated or truncated)
            delayed_reward, info = self._delay(float(reward), done, info)
            return observation, delayed_reward, terminated, truncated, info
        observation, reward, done, info = result
        delayed_reward, info = self._delay(float(reward), bool(done), info)
        return observation, delayed_reward, done, info

    def _delay(self, reward: float, done: bool, info: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        Update the accumulator and emit a delayed reward when required.
        Args:
            reward: Immediate base environment reward.
            done: Whether the episode ended.
            info: Base environment information mapping.
        Returns:
            Emitted reward and augmented information mapping.
        """
        self.accumulated_reward += reward
        self.elapsed_steps += 1
        emitted_reward = 0.0
        if done or self.elapsed_steps >= self.reward_frequency:
            emitted_reward = self.accumulated_reward
            self.accumulated_reward = 0.0
            self.elapsed_steps = 0
        updated_info = dict(info)
        updated_info["reward_undelayed"] = reward
        return emitted_reward, updated_info
