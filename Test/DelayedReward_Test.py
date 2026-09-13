# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : DelayedReward_Test.py
@Author       : Yunchar
@Description  : Gymnasium delayed-reward benchmark tests.
@Reference    : SORS delayed-reward protocol.
"""

import unittest

import gymnasium as gym
import numpy as np

from Envs.Loader import make_env
from Envs.Wrappers import DelayedRewardWrapper


class DeterministicRewardEnv(gym.Env):
    """Small Gymnasium environment with deterministic rewards."""

    def __init__(self, episode_length: int = 5) -> None:
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.episode_length = episode_length
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.step_count += 1
        reward = float(self.step_count)
        terminated = self.step_count >= self.episode_length
        return np.zeros(1, dtype=np.float32), reward, terminated, False, {"source": "base"}


class DelayedRewardTest(unittest.TestCase):
    """Delayed reward semantics and environment-factory tests."""

    def test_accumulates_periodically_and_flushes_at_episode_end(self) -> None:
        env = DelayedRewardWrapper(DeterministicRewardEnv(), reward_frequency=3)
        env.reset()
        rewards = []
        infos = []
        for _ in range(5):
            _, reward, _, _, info = env.step(np.zeros(1, dtype=np.float32))
            rewards.append(reward)
            infos.append(info)
        self.assertEqual(rewards, [0.0, 0.0, 6.0, 0.0, 9.0])
        self.assertEqual([item["ground_truth_reward"] for item in infos], [1, 2, 3, 4, 5])
        self.assertEqual([item["reward_released"] for item in infos], [False, False, True, False, True])
        self.assertEqual([item["delayed_reward"] for item in infos], rewards)

    def test_flushes_accumulator_on_truncation(self) -> None:
        base_env = gym.wrappers.TimeLimit(DeterministicRewardEnv(), max_episode_steps=2)
        env = DelayedRewardWrapper(base_env, reward_frequency=3)
        env.reset()
        _, first_reward, _, first_truncated, _ = env.step(np.zeros(1, dtype=np.float32))
        _, second_reward, _, second_truncated, info = env.step(np.zeros(1, dtype=np.float32))
        self.assertEqual(first_reward, 0.0)
        self.assertFalse(first_truncated)
        self.assertEqual(second_reward, 3.0)
        self.assertTrue(second_truncated)
        self.assertTrue(info["reward_released"])

    def test_reset_clears_unreleased_reward(self) -> None:
        env = DelayedRewardWrapper(DeterministicRewardEnv(), reward_frequency=3)
        env.reset()
        env.step(np.zeros(1, dtype=np.float32))
        env.reset()
        _, reward, _, _, _ = env.step(np.zeros(1, dtype=np.float32))
        self.assertEqual(reward, 0.0)

    def test_factory_switches_between_dense_and_delayed_modes(self) -> None:
        dense_env = make_env("Pendulum-v1", seed=0, reward_mode="dense")
        delayed_env = make_env(
            "Pendulum-v1", seed=0, reward_mode="delayed", reward_delay_steps=20
        )
        try:
            dense_env.reset(seed=0)
            delayed_env.reset(seed=0)
            action = np.zeros(dense_env.action_space.shape, dtype=np.float32)
            _, dense_reward, _, _, dense_info = dense_env.step(action)
            _, delayed_reward, _, _, delayed_info = delayed_env.step(action)
            self.assertNotEqual(dense_reward, 0.0)
            self.assertEqual(delayed_reward, 0.0)
            self.assertNotIn("ground_truth_reward", dense_info)
            self.assertAlmostEqual(delayed_info["ground_truth_reward"], dense_reward)
        finally:
            dense_env.close()
            delayed_env.close()


if __name__ == "__main__":
    unittest.main()
