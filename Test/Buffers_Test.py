# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Buffers_Test.py
@Author       : Yunchar
@Description  : Replay and complete-trajectory window tests.
@Reference    : None.
"""

import unittest

import numpy as np
import torch

from Data.Buffers import AgentReplayBuffer, RecentTrajectoryWindow
from Data.Types import Transition
from Utils.Util import discounted_return


def make_transition(episode: int, step: int, reward: float, done: bool, env_step: int) -> Transition:
    """
    Build a deterministic scalar test transition.
    Args:
        episode: Episode identifier.
        step: Episode step identifier.
        reward: Raw reward.
        done: Whether this is a true terminal transition.
        env_step: Global environment step.
    Returns:
        Test transition.
    """
    return Transition(
        obs=np.array([episode, step], dtype=np.float32),
        action=np.array([0.25], dtype=np.float32),
        reward_raw=reward,
        next_obs=np.array([episode, step + 1], dtype=np.float32),
        terminated=done,
        truncated=False,
        episode_id=episode,
        step_id=step,
        behavior_log_prob=-0.5,
        policy_version=episode,
        env_step=env_step,
    )


class BuffersTest(unittest.TestCase):
    """
    Replay and complete-trajectory storage invariants.
    Methods:
        1. test_replay_preserves_raw_reward_and_metadata: Verify immutable raw replay data.
        2. test_window_evicts_whole_episodes: Verify capacity eviction never slices trajectories.
        3. test_discounted_return_numeric_case: Verify the specification numeric return case.
    """

    def test_replay_preserves_raw_reward_and_metadata(self) -> None:
        """
        Verify immutable raw replay data.
        """
        replay = AgentReplayBuffer(8, (2,), (1,), seed=0)
        replay.add(make_transition(0, 0, 3.0, False, 1))
        replay.add(
            Transition(
                **{
                    **make_transition(0, 1, 5.0, False, 2).__dict__,
                    "truncated": True,
                    "behavior_log_prob": -1.25,
                    "policy_version": 7,
                }
            )
        )
        before = replay.raw_reward_copy()
        batch = replay.sample(2, torch.device("cpu"))
        batch.rewards_raw.add_(100.0)
        np.testing.assert_array_equal(replay.raw_reward_copy(), before)
        self.assertEqual(float(replay.truncated[1, 0]), 1.0)
        self.assertEqual(float(replay.terminated[1, 0]), 0.0)
        self.assertEqual(float(replay.behavior_log_probs[1, 0]), -1.25)
        self.assertEqual(int(replay.policy_versions[1, 0]), 7)

    def test_window_evicts_whole_episodes(self) -> None:
        """
        Verify capacity eviction never slices trajectories.
        """
        window = RecentTrajectoryWindow(2, 4, 100, 100)
        for episode in range(3):
            window.add(make_transition(episode, 0, 1.0, False, episode * 2 + 1))
            window.add(make_transition(episode, 1, 2.0, True, episode * 2 + 2))
            window.finalize_episode()
        self.assertEqual(len(window), 2)
        self.assertEqual(window.transition_count, 4)
        self.assertEqual([trajectory.episode_id for trajectory in window.trajectories], [1, 2])
        self.assertTrue(all(len(trajectory) == 2 for trajectory in window.trajectories))

    def test_discounted_return_numeric_case(self) -> None:
        """
        Verify the specification numeric return case.
        """
        result = discounted_return(np.array([1.0, 2.0, 3.0]), gamma=0.9)
        np.testing.assert_allclose(result, np.array([5.23, 4.7, 3.0]), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

