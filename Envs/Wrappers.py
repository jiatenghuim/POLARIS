# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Wrappers.py
@Author       : Yunchar
@Description  : Compact image observations, Atari startup, and online frame histories.
@Reference    : MiniGrid ImgObsWrapper; Gymnasium AtariPreprocessing.
"""

from collections import deque

import gymnasium as gym
import numpy as np


class MiniGridImageWrapper(gym.ObservationWrapper):
    """
    Convert symbolic MiniGrid images from HWC to CHW without float replay storage.
    Methods:
        1. __init__: Initialization.
        2. observation: Return a contiguous uint8 grid image.
    """

    def __init__(self, env: gym.Env) -> None:
        """Initialize the CHW observation space after ImgObsWrapper."""
        super().__init__(env)
        height, width, channels = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (channels, height, width), np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        """Transpose only; the Q encoder performs division by 10."""
        return np.ascontiguousarray(observation.transpose(2, 0, 1), dtype=np.uint8)


class FireResetWrapper(gym.Wrapper):
    """
    Start Atari games that otherwise wait indefinitely for FIRE.
    Methods:
        1. reset: Press FIRE and the conventional second startup action.
    """

    def reset(self, **kwargs: object) -> tuple[np.ndarray, dict]:
        """Execute startup actions after no-op preprocessing, preserving reset seeds."""
        observation, info = self.env.reset(**kwargs)
        meanings = self.env.unwrapped.get_action_meanings()
        startup_actions = (meanings.index('FIRE'), 2) if len(meanings) >= 3 else (meanings.index('FIRE'),)
        for action in startup_actions:
            observation, _, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                observation, info = self.env.reset()
        return observation, info


class RawRewardWrapper(gym.Wrapper):
    """
    Clip training rewards while retaining raw game scores for reporting.
    Methods:
        1. step: Expose raw reward in info and optionally clip agent rewards.
    """

    def __init__(self, env: gym.Env, clip_reward: bool) -> None:
        """Store whether reward clipping is enabled for this environment."""
        super().__init__(env)
        self.clip_reward = clip_reward

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Return training reward and the unclipped game reward diagnostic."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info['raw_reward'] = float(reward)
        return observation, float(np.sign(reward) if self.clip_reward else reward), terminated, truncated, info


class FrameHistory(object):
    """
    Reconstruct interaction-time stacks using the same zero-padding as replay.
    Methods:
        1. __init__: Initialization.
        2. reset: Zero history at reset and append the initial frame.
        3. append: Append a new frame and return its stacked observation.
        4. observation: Return CHW input for Q inference.
    """

    def __init__(self, stack_size: int) -> None:
        """Initialize a bounded observation history."""
        self.stack_size = stack_size
        self.frames = deque(maxlen=stack_size)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        """Pad a new episode with zero frames rather than old episode history."""
        self.frames.clear()
        for _ in range(self.stack_size - 1):
            self.frames.append(np.zeros_like(frame))
        return self.append(frame)

    def append(self, frame: np.ndarray) -> np.ndarray:
        """Copy the new frame and return the full Q-network observation."""
        self.frames.append(frame.copy())
        return self.observation()

    def observation(self) -> np.ndarray:
        """MiniGrid already has channels; Atari stacks four individual frames."""
        if self.stack_size == 1:
            return self.frames[-1].copy()
        return np.stack(self.frames)
