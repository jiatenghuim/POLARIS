# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Potential_Test.py
@Author       : Yunchar
@Description  : Beta network, loss, and frozen snapshot tests.
@Reference    : None.
"""

import unittest

import numpy as np
import torch

from Algos.Potential import PotentialManager, PotentialObsNormalizer, beta_nll, student_loss
from Mods.Potentials import BetaGraphTeacher, BetaPotentialStudent


class PotentialTest(unittest.TestCase):
    """
    Beta parameter validity, loss gradients, and snapshot determinism.
    Methods:
        1. test_beta_network_outputs_and_gradients: Verify positive finite Beta statistics and gradients.
        2. test_snapshot_is_frozen_and_deterministic: Verify hard snapshot version stability.
    """

    def test_beta_network_outputs_and_gradients(self) -> None:
        """
        Verify positive finite Beta statistics and gradients.
        """
        teacher = BetaGraphTeacher(obs_dim=3, encoder_dim=8, dropout=0.0)
        observations = torch.tensor([[1e6, -1e6, 0.0], [0.0, 1.0, -1.0], [2.0, 3.0, 4.0]])
        edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
        prediction = teacher(observations, edge_index, torch.ones(3))
        self.assertTrue((prediction.alpha > 0).all())
        self.assertTrue((prediction.beta > 0).all())
        self.assertTrue(((prediction.mean > 0) & (prediction.mean < 1)).all())
        self.assertTrue((prediction.variance >= 0).all())
        loss = beta_nll(prediction, torch.tensor([[0.1], [0.5], [0.9]]))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in teacher.parameters()))

        student = BetaPotentialStudent(3, [16, 8])
        student_prediction = student(observations)
        distillation_loss, _ = student_loss(student_prediction, prediction.mean.detach(), prediction, 1.0, 0.1, 0.5)
        distillation_loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in student.parameters()))

    def test_snapshot_is_frozen_and_deterministic(self) -> None:
        """
        Verify hard snapshot version stability.
        """
        student = BetaPotentialStudent(2, [8, 8])
        normalizer = PotentialObsNormalizer(2)
        normalizer.fit(np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32))
        manager = PotentialManager(student, 2, torch.device("cpu"), 1, 1, 1.0, -1.0, 0.0, 100.0)
        metrics = {"student/validation_mae": 0.1, "student/validation_spearman": 0.5}
        manager.publish(student, normalizer, metrics, env_step=1)
        observations = torch.tensor([[0.25, 0.75]])
        first = manager.evaluate(observations)
        with torch.no_grad():
            next(student.parameters()).add_(10.0)
        second = manager.evaluate(observations)
        self.assertEqual(first.version, second.version)
        self.assertTrue(torch.equal(first.mean, second.mean))
        self.assertTrue(all(parameter.grad is None for parameter in manager.target_student.parameters()))


if __name__ == "__main__":
    unittest.main()

