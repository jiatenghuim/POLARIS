# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : RewardRelabeling_Test.py
@Author       : Yunchar
@Description  : Reward relabeling termination, truncation, determinism, and gradient-isolation tests.
@Reference    : None.
"""

import unittest

import torch

from Algos.SAC import relabel_rewards
from Data.Types import PotentialPrediction, ReplayBatch


class LinearPotential(object):
    """
    Deterministic test potential evaluator.
    Methods:
        1. __call__: Return a fixed differentiable-looking Beta prediction without parameters.
    """

    def __call__(self, obs: torch.Tensor) -> PotentialPrediction:
        """
        Return a fixed differentiable-looking Beta prediction without parameters.
        Args:
            obs: Scalar observation batch.
        Returns:
            Beta statistics whose mean equals the observation.
        """
        mean = obs[:, :1]
        concentration = torch.full_like(mean, 10.0)
        alpha = mean * concentration
        beta = (1.0 - mean) * concentration
        variance = alpha * beta / (concentration.pow(2) * (concentration + 1.0))
        return PotentialPrediction(alpha, beta, mean, variance, concentration, version=4)


class RewardRelabelingTest(unittest.TestCase):
    """
    Potential reward difference semantics.
    Methods:
        1. setUp: Build a two-transition replay batch.
        2. test_termination_and_truncation_are_distinct: Verify only termination suppresses bootstrap.
        3. test_relabeling_is_deterministic_and_detached: Verify fixed-version determinism and no gradient.
    """

    def setUp(self) -> None:
        """
        Build a two-transition replay batch.
        """
        self.batch = ReplayBatch(
            obs=torch.tensor([[0.2], [0.2]]),
            actions=torch.zeros((2, 1)),
            rewards_raw=torch.ones((2, 1)),
            next_obs=torch.tensor([[0.8], [0.8]]),
            terminated=torch.tensor([[1.0], [0.0]]),
            truncated=torch.tensor([[0.0], [1.0]]),
            behavior_log_probs=torch.zeros((2, 1)),
            policy_versions=torch.zeros((2, 1), dtype=torch.long),
            episode_ids=torch.zeros((2, 1), dtype=torch.long),
            step_ids=torch.zeros((2, 1), dtype=torch.long),
        )

    def test_termination_and_truncation_are_distinct(self) -> None:
        """
        Verify only termination suppresses bootstrap.
        """
        shaped, term, version = relabel_rewards(self.batch, 0.9, 0.1, LinearPotential())
        self.assertAlmostEqual(float(shaped[0]), 1.0 - 0.1 * 0.2, places=6)
        self.assertAlmostEqual(float(shaped[1]), 1.0 + 0.1 * (0.9 * 0.8 - 0.2), places=6)
        self.assertEqual(version, 4)
        self.assertEqual(term.shape, (2, 1))

    def test_relabeling_is_deterministic_and_detached(self) -> None:
        """
        Verify fixed-version determinism and no gradient.
        """
        first, _, _ = relabel_rewards(self.batch, 0.99, 0.25, LinearPotential())
        second, _, _ = relabel_rewards(self.batch, 0.99, 0.25, LinearPotential())
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(first.requires_grad)


if __name__ == "__main__":
    unittest.main()
