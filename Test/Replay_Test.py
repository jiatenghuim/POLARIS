# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Replay_Test.py
@Author       : Yunchar
@Description  : Numerical replay alignment, wraparound, n-step, and timeout regression tests.
@Reference    : Off-Policy UGR-DQN implementation contract.
"""

import unittest

import numpy as np
import torch

from Data.Buffers import ReplayBuffer
from Envs.Wrappers import FrameHistory


class ReplayTest(unittest.TestCase):
    """Validate temporal and image memory invariants on deterministic synthetic data."""

    @staticmethod
    def _fill(buffer: ReplayBuffer, count: int, terminal: bool = False, timeout: bool = False) -> None:
        """Insert known frame values and rewards into one or more toy episodes."""
        for step in range(count):
            obs = np.full(buffer.frames.shape[1:], step, np.uint8)
            next_obs = np.full_like(obs, step + 1)
            buffer.add(obs, 0, float(step + 1), next_obs, terminal and step == count - 1,
                       timeout and step == count - 1, 1.0, step + 1)

    def test_l_plus_one_alignment_and_immutable_rewards(self) -> None:
        """Every sampled edge connects consecutive states from one physical chunk."""
        replay = ReplayBuffer(32, (3, 7, 7), 1, 0)
        self._fill(replay, 16)
        before = replay.rewards_raw.copy()
        batch = replay.sample_chunks(4, 3, 2, 0.9, torch.device('cpu'))
        self.assertEqual(batch.observations.shape[0], 16)
        self.assertEqual(batch.sources.numel(), 12)
        values = batch.observations[:, 0, 0, 0].int()
        torch.testing.assert_close(values[batch.targets] - values[batch.sources], torch.ones(12, dtype=torch.int32))
        torch.testing.assert_close(batch.rewards_raw, values[batch.sources].float() + 1)
        np.testing.assert_array_equal(before, replay.rewards_raw)

    def test_wraparound_rejects_overwritten_stack_history(self) -> None:
        """Lazy stacks cannot join newest and oldest retained frames."""
        replay = ReplayBuffer(8, (2, 2), 4, 0)
        self._fill(replay, 14)
        self.assertFalse(replay._valid_start(6, 1))
        self.assertFalse(replay._valid_start(8, 1))
        self.assertTrue(replay._valid_start(9, 4))
        batch = replay.sample_chunks(8, 3, 3, 0.9, torch.device('cpu'))
        self.assertEqual(batch.observations.dtype, torch.uint8)
        self.assertEqual(replay.frames.nbytes, 8 * 2 * 2)
        for source, target in zip(batch.sources, batch.targets):
            left = batch.observations[source, -1, 0, 0].int()
            right = batch.observations[target, -1, 0, 0].int()
            self.assertEqual((right - left).item(), 1)

    def test_reset_boundaries_and_live_stack_match(self) -> None:
        """Pad reset history with zeros and isolate resets inside episode-spanning chunks."""
        replay = ReplayBuffer(16, (2, 2), 4, 0)
        self._fill(replay, 3, terminal=True)
        frame = np.full((2, 2), 9, np.uint8)
        replay.add(frame, 0, 0, frame, False, False, 1, 4)
        expected = FrameHistory(4).reset(frame)
        np.testing.assert_array_equal(replay.observation(3), expected)
        self.assertTrue(replay._valid_start(1, 3))
        np.testing.assert_array_equal(replay._next_observation(2)[-1], np.full((2, 2), 3))
        batch = replay.sample_chunks(4, 3, 2, 0.9, torch.device('cpu'))
        for src, dst, term in zip(batch.sources.tolist(), batch.targets.tolist(), batch.terminated.tolist()):
            self.assertEqual(batch.episode_ids[src].item(), batch.episode_ids[dst].item())
            self.assertEqual(bool(batch.terminal_nodes[dst].item()), bool(term > 0.5))

    def test_n_step_reward_and_terminal_mask(self) -> None:
        """Known discounted rewards stop at a true terminal with no bootstrap."""
        replay = ReplayBuffer(16, (3, 7, 7), 1, 0)
        self._fill(replay, 3, terminal=True)
        reward, discount, _ = replay._return_target(0, 5, 0.9)
        self.assertAlmostEqual(reward, 1 + 0.9 * 2 + 0.9 ** 2 * 3)
        self.assertEqual(discount, 0.0)

    def test_timeout_uses_actual_final_observation_and_bootstraps(self) -> None:
        """A reset frame must never replace the timeout successor or future return."""
        replay = ReplayBuffer(16, (2, 2), 4, 0)
        self._fill(replay, 3, timeout=True)
        reset = np.full((2, 2), 99, np.uint8)
        replay.add(reset, 0, 100, reset, False, False, 1, 4)
        reward, discount, successor = replay._return_target(1, 5, 0.9)
        self.assertAlmostEqual(reward, 2 + 0.9 * 3)
        self.assertAlmostEqual(discount, 0.9 ** 2)
        np.testing.assert_array_equal(successor[-1], np.full((2, 2), 3))
        batch = replay.sample_chunks(4, 3, 3, 0.9, torch.device('cpu'))
        timeout_positions = torch.nonzero(batch.truncated > 0.5, as_tuple=False).flatten().tolist()
        self.assertGreater(len(timeout_positions), 0)
        for pos in timeout_positions:
            dst = batch.targets[pos].item()
            self.assertFalse(batch.label_mask[dst].item())
            self.assertFalse(batch.terminal_nodes[dst].item())
            self.assertEqual(batch.terminated[pos].item(), 0)
            np.testing.assert_array_equal(batch.observations[dst, -1].numpy(), np.full((2, 2), 3))

    def test_short_episodes_sampled_and_invalid_probabilities_rejected(self) -> None:
        """Short episodes shorter than chunk_len must remain sampleable without joining resets."""
        replay = ReplayBuffer(16, (2, 2), 4, 0)
        frame = np.zeros((2, 2), np.uint8)
        with self.assertRaises(ValueError):
            replay.add(frame, 0, 0, frame, False, False, 0, 0)
        for step in range(8):
            obs = np.full((2, 2), step, np.uint8)
            next_obs = np.full((2, 2), step + 10, np.uint8)
            replay.add(obs, 0, 1.0, next_obs, True, False, 1, step)
        batch = replay.sample_chunks(2, 3, 2, 0.9, torch.device('cpu'))
        self.assertEqual(batch.sources.numel(), 6)
        self.assertTrue((batch.terminated == 1.0).all().item())
        for src, dst in zip(batch.sources.tolist(), batch.targets.tolist()):
            self.assertEqual(batch.episode_ids[src].item(), batch.episode_ids[dst].item())
            self.assertEqual(batch.observations[dst, -1, 0, 0].item() - batch.observations[src, -1, 0, 0].item(), 10)
            self.assertTrue(batch.terminal_nodes[dst].item())
            self.assertFalse(batch.label_mask[dst].item())
        with self.assertRaises(ValueError):
            replay.sample_chunks(1, 9, 1, 0.9, torch.device('cpu'))

    def test_reward_collection_counts_survive_ring_overwrite(self) -> None:
        """Separate lifetime reward discovery from nonzero rewards still retained in replay."""
        replay = ReplayBuffer(4, (2, 2), 1, 0)
        frame = np.zeros((2, 2), np.uint8)
        for step in range(4):
            replay.add(frame, 0, float(step == 0), frame, False, False, 1, step)
        self.assertEqual(replay.total_nonzero_rewards, 1)
        self.assertEqual(replay.nonzero_rewards, 1)
        replay.add(frame, 0, 0, frame, False, False, 1, 4)
        self.assertEqual(replay.total_nonzero_rewards, 1)
        self.assertEqual(replay.nonzero_rewards, 0)


if __name__ == '__main__':
    unittest.main()
