# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Algorithm_Test.py
@Author       : Yunchar
@Description  : Numerical targets, Beta scoring, graph structure, and gradient isolation tests.
@Reference    : Off-Policy UGR-DQN.
"""

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from Algos.DQN import DQN, bootstrap_values
from Algos.Graph import GraphBuilder
from Algos.UGRDQN import UGRDQN, ReturnNormalizer, beta_loss, shaping_rewards
from Data.Types import PotentialPrediction
from Mods.Potentials import beta_prediction
from Utils.Util import load_config, set_seed


class AlgorithmTest(unittest.TestCase):
    """Protect learning equations and the boundary between auxiliary and Q gradients."""

    def setUp(self) -> None:
        """Build a small configuration that follows the same production code paths."""
        self.args = load_config(str(Path(__file__).resolve().parents[1] / 'Cfgs/MiniGrid_Smoke.yaml'))
        self.args.mod_cfg.feature_dim = 16
        self.args.mod_cfg.graph_hidden_dims = [8, 4]
        self.args.alg_cfg.chunk_count = 2
        self.args.alg_cfg.chunk_len = 3
        self.args.alg_cfg.batch_size = 6
        self.args.alg_cfg.beta.update_interval = 1
        self.args.alg_cfg.return_normalizer.lower_quantile = 0.0
        self.args.alg_cfg.return_normalizer.upper_quantile = 1.0
        set_seed(3)
        torch.set_num_threads(1)

    def _agent(self, method: str = 'UGR-DQN', zero_rewards: bool = False) -> DQN:
        """Fill replay with bounded images and both terminal and timeout episodes."""
        self.args.alg_cfg.method_type = method
        agent_type = UGRDQN if method == 'UGR-DQN' else DQN
        agent = agent_type(self.args, (3, 7, 7), 3, torch.device('cpu'))
        for step in range(24):
            obs = np.full((3, 7, 7), step % 10, np.uint8)
            next_obs = np.full_like(obs, (step + 1) % 10)
            agent.replay_buffer.add(obs, step % 3, 0.0 if zero_rewards else float(step % 4 == 3), next_obs,
                                    step % 8 == 7, False, 1 / 3, step + 1)
        return agent

    def test_dqn_and_double_dqn_targets_differ(self) -> None:
        """Double DQN must select using online values, not the maximum target value."""
        online = torch.tensor([[5., 1.]])
        target = torch.tensor([[2., 10.]])
        self.assertEqual(bootstrap_values(online, target, False).item(), 10)
        self.assertEqual(bootstrap_values(online, target, True).item(), 2)

    def test_beta_nll_kl_matches_closed_form(self) -> None:
        """Check Beta log-normalizer, KL direction, and finite gradients."""
        left = torch.tensor([0.3, 0.7], requires_grad=True)
        right = torch.tensor([-0.2, 1.1], requires_grad=True)
        pred = beta_prediction(left, right)
        labels = torch.tensor([0.001, 0.999])
        loss, nll, divergence = beta_loss(pred, labels, torch.ones(2, dtype=torch.bool), 0.2)
        a, b = pred.alpha, pred.beta
        manual = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
        manual -= (a - 1) * labels.log() + (b - 1) * torch.log1p(-labels)
        torch.testing.assert_close(nll, manual.mean())
        expected_kl = kl_divergence(Beta(a, b), Beta(torch.ones(2), torch.ones(2))).mean()
        torch.testing.assert_close(divergence, expected_kl)
        loss.backward()
        self.assertTrue(torch.isfinite(left.grad).all())
        self.assertTrue((a > 1).all() and (b > 1).all())

    def test_zero_range_and_ema_normalization(self) -> None:
        """A zero reward range is skipped and later batches cannot reset the scale."""
        normalizer = ReturnNormalizer(self.args.alg_cfg.return_normalizer)
        mask = torch.ones(4, dtype=torch.bool)
        self.assertIsNone(normalizer.update(torch.zeros(4), mask))
        labels = normalizer.update(torch.tensor([0., 1., 2., 3.]), mask)
        self.assertTrue(torch.isfinite(labels).all())
        previous = normalizer.upper
        normalizer.update(torch.ones(4) * 100, mask)
        self.assertAlmostEqual(normalizer.upper, 0.99 * previous + 1.)

    def test_symmetric_normalized_graph_and_confidence(self) -> None:
        """Graph edges and normalization must be symmetric, positive, and detached."""
        agent = self._agent()
        batch = agent.replay_buffer.sample_chunks(2, 3, 3, 0.9, torch.device('cpu'))
        n = batch.observations.shape[0]
        features = torch.randn(n, 16, requires_grad=True)
        q = torch.randn(n, 3, requires_grad=True)
        self.args.alg_cfg.graph.weight_mode = 'both'
        encoded, adjacency, metrics = GraphBuilder(self.args.alg_cfg.graph).build(batch, features, q, 100, 24)
        torch.testing.assert_close(adjacency, adjacency.T)
        self.assertTrue((adjacency.diag() > 0).all())
        self.assertTrue(torch.isfinite(adjacency).all())
        self.assertFalse(encoded.requires_grad or adjacency.requires_grad)
        self.assertLess(metrics['graph/confidence_mean'], 1.)
        torch.testing.assert_close(encoded.norm(dim=-1), torch.ones(n))

    def test_terminal_shaping_zero_next_potential(self) -> None:
        """True terminal potentials vanish while timeout potentials remain bootstrapable."""
        agent = self._agent()
        batch = agent.replay_buffer.sample_chunks(4, 3, 1, 0.9, torch.device('cpu'))
        n = len(batch.observations)
        means = torch.linspace(0.1, 0.9, n, requires_grad=True)
        ones = torch.ones(n)
        pred = PotentialPrediction(ones, ones, means, ones * 0.01)
        shaped, terms = shaping_rewards(batch, pred, 0.9, 0.1, 'mean', 1.)
        expected = 0.9 * (1 - batch.terminated) * means[batch.targets] - means[batch.sources]
        torch.testing.assert_close(terms, expected.detach())
        self.assertFalse(shaped.requires_grad)
        torch.testing.assert_close(shaped, batch.rewards_raw + 0.1 * expected.detach())

    def test_full_update_isolation_targets_and_raw_replay(self) -> None:
        """Both Q heads and Beta learn, with frozen targets and unchanged raw rewards."""
        agent = self._agent()
        before = agent.replay_buffer.rewards_raw.copy()
        target_q = copy.deepcopy(agent.target_q_network.state_dict())
        raw_head = agent.q_network.original_head.weight.detach().clone()
        shaped_head = agent.q_network.shaped_head.weight.detach().clone()
        metrics = agent.update(24)
        self.assertEqual(agent.beta_updates, 1)
        self.assertEqual(agent.update_count, 1)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertFalse(torch.equal(raw_head, agent.q_network.original_head.weight))
        self.assertFalse(torch.equal(shaped_head, agent.q_network.shaped_head.weight))
        for key, value in target_q.items():
            torch.testing.assert_close(value, agent.target_q_network.state_dict()[key])
        self.assertTrue(all(p.grad is None for p in agent.target_q_network.parameters()))
        self.assertTrue(all(p.grad is None for p in agent.target_beta_network.parameters()))
        self.assertTrue(all(p.grad is None for p in agent.beta_network.parameters()))
        np.testing.assert_array_equal(before, agent.replay_buffer.rewards_raw)
        agent.sync_target(128)
        for source, target in zip(agent.q_network.parameters(), agent.target_q_network.parameters()):
            torch.testing.assert_close(source, target)

    def test_beta_target_polyak_matches_parameter_interpolation(self) -> None:
        """Update the Beta target only after a successful auxiliary optimizer step."""
        agent = self._agent()
        previous = [parameter.detach().clone() for parameter in agent.target_beta_network.parameters()]
        agent.update(24)
        tau = self.args.alg_cfg.beta.target_tau
        for before, online, target in zip(previous, agent.beta_network.parameters(), agent.target_beta_network.parameters()):
            torch.testing.assert_close(target, (1.0 - tau) * before + tau * online)

    def test_graph_kernel_matches_weighted_symmetric_knn_formula(self) -> None:
        """Compare production adjacency with an independent scalar reference construction."""
        agent = self._agent()
        batch = agent.replay_buffer.sample_chunks(2, 3, 1, 0.9, torch.device('cpu'))
        cfg = self.args.alg_cfg.graph
        cfg.weight_mode = 'freshness'
        cfg.knn_k = 1
        n = batch.observations.shape[0]
        features = torch.randn(n, 16)
        encoded, actual, _ = GraphBuilder(cfg).build(batch, features, None, 24, 24)
        values = encoded.numpy().astype(np.float64)
        distances = ((values[:, None] - values[None, :]) ** 2).sum(-1)
        group = batch.chunk_ids.numpy()
        active = (~batch.terminal_nodes).numpy()
        neighbors = {}
        for i in range(n):
            if not active[i]:
                continue
            candidates = [j for j in range(n) if active[j] and group[i] != group[j]]
            if candidates:
                neighbors[i] = min(candidates, key=lambda j: distances[i, j])
        confidence = np.exp(-cfg.freshness_kappa * np.maximum(0, 24 - batch.env_steps.numpy()) / 24)
        adjacency = np.eye(n)
        for source, target in zip(batch.sources.tolist(), batch.targets.tolist()):
            if active[target]:
                adjacency[source, target] = adjacency[target, source] = 1
        for i in range(n):
            for j in range(n):
                if neighbors.get(i) == j or neighbors.get(j) == i:
                    adjacency[i, j] += cfg.similarity_weight * np.sqrt(confidence[i] * confidence[j]) * np.exp(
                        -distances[i, j] / (2 * cfg.sigma ** 2))
        inverse = 1 / np.sqrt(adjacency.sum(-1))
        expected = inverse[:, None] * adjacency * inverse[None, :]
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-7)

    def test_terminal_absorbing_node_isolated_from_graph_and_beta_loss(self) -> None:
        """Terminal successor nodes must not receive Beta labels or leak into graph neighbors."""
        agent = self._agent()
        batch = agent.replay_buffer.sample_chunks(8, 4, 3, 0.99, torch.device('cpu'))
        self.assertTrue(batch.terminal_nodes.any().item())
        self.assertFalse(batch.label_mask[batch.terminal_nodes].any().item())
        n = batch.observations.shape[0]
        features = torch.randn(n, 16)
        _, adjacency, _ = GraphBuilder(self.args.alg_cfg.graph).build(batch, features, None, 24, 24)
        for idx in torch.nonzero(batch.terminal_nodes, as_tuple=False).flatten().tolist():
            row = adjacency[idx].clone()
            self.assertAlmostEqual(row[idx].item(), 1.0, places=6)
            row[idx] = 0.0
            self.assertEqual(torch.count_nonzero(row).item(), 0)

    def test_sparse_cold_start_keeps_uniform_prior(self) -> None:
        """Random bootstrap outputs must not trigger Beta learning without any raw reward."""
        agent = self._agent(zero_rewards=True)
        state = copy.deepcopy(agent.beta_network.state_dict())
        metrics = agent.update(24)
        self.assertEqual(metrics['beta/update_skipped'], 1.)
        self.assertEqual(metrics['beta/mean_concentration'], 2.)
        self.assertEqual(agent.beta_updates, 0)
        self.assertEqual(metrics['beta/waiting_for_reward'], 1.0)
        self.assertEqual(metrics['beta/skip_reason_code'], 2.0)
        for key, value in state.items():
            torch.testing.assert_close(value, agent.beta_network.state_dict()[key])

    def test_rare_reward_gate_uses_collection_not_only_current_chunk(self) -> None:
        """An all-zero sampled chunk must not hide rewards collected elsewhere in replay."""
        agent = self._agent()
        batch = agent.replay_buffer.sample_chunks(2, 3, 3, 0.99, torch.device('cpu'))
        batch = replace(batch, rewards_raw=torch.zeros_like(batch.rewards_raw))
        with patch.object(agent.replay_buffer, 'sample_chunks', return_value=batch):
            metrics = agent.update(24)
        self.assertEqual(metrics['beta/reward_observed'], 1.0)
        self.assertEqual(metrics['beta/waiting_for_reward'], 0.0)
        self.assertEqual(metrics['beta/skip_reason_code'], 0.0)
        self.assertEqual(agent.beta_updates, 1)

    def test_baselines_have_no_beta_or_shaped_network(self) -> None:
        """Baseline methods perform real updates without auxiliary graph machinery."""
        for method in ['DQN', 'DoubleDQN']:
            agent = self._agent(method)
            self.assertIsNone(agent.q_network.shaped_head)
            self.assertFalse(hasattr(agent, 'beta_network'))
            metrics = agent.update(24)
            self.assertEqual(metrics['train/shaped_loss'], 0)
            self.assertEqual(agent.update_count, 1)

    def test_checkpoint_roundtrip_and_exact_behavior_probability(self) -> None:
        """Reloaded greedy decisions agree and epsilon probabilities include the greedy mass."""
        agent = self._agent()
        agent.update(24)
        clone = self._agent()
        clone.load_checkpoint(copy.deepcopy(agent.checkpoint()))
        obs = np.zeros((3, 7, 7), np.uint8)
        action, _ = agent.take_action(obs, 0)
        self.assertEqual(clone.take_action(obs, 0)[0], action)
        state = copy.deepcopy(agent.rng.bit_generator.state)
        agent.take_action(obs, 0)
        self.assertEqual(agent.rng.bit_generator.state, state)
        for _ in range(20):
            sampled, probability = agent.take_action(obs, 0.3)
            self.assertAlmostEqual(probability, 0.1 + (0.7 if sampled == action else 0))

    def test_auxiliary_encoder_gradient_scaling(self) -> None:
        """Scale zero isolates the CNN from shaped-head gradients without freezing that head."""
        agent = self._agent()
        agent.q_network.shaped_gradient_scale = 0
        obs = torch.ones(2, 3, 7, 7, dtype=torch.uint8)
        _, shaped = agent.q_network(obs)
        agent.optimizer.zero_grad(set_to_none=True)
        shaped.sum().backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0
                            for p in agent.q_network.convolutions.parameters()))
        self.assertGreater(torch.count_nonzero(agent.q_network.shaped_head.weight.grad).item(), 0)


if __name__ == '__main__':
    unittest.main()
