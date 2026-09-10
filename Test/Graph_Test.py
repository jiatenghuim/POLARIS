# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Graph_Test.py
@Author       : Yunchar
@Description  : Dynamic graph construction tests.
@Reference    : None.
"""

import unittest

import numpy as np
import torch
import torch.nn as nn

from Algos.Graph import GraphBuilder, NeighborIndex
from Data.Types import Trajectory


def make_trajectory(episode_id: int, offset: float) -> Trajectory:
    """
    Build a labeled three-node trajectory.
    Args:
        episode_id: Episode identifier.
        offset: Observation offset.
    Returns:
        Complete labeled trajectory.
    """
    observations = np.array([[offset, 0.0], [offset, 1.0], [offset, 2.0]], dtype=np.float32)
    return Trajectory(
        episode_id=episode_id,
        observations=observations,
        actions=np.zeros((3, 1), dtype=np.float32),
        rewards_raw=np.array([0.0, 1.0, 2.0], dtype=np.float32),
        next_observations=observations + np.array([0.0, 1.0], dtype=np.float32),
        terminated=np.array([False, False, True]),
        truncated=np.zeros(3, dtype=np.bool_),
        behavior_log_probs=np.zeros(3, dtype=np.float32),
        policy_versions=np.zeros(3, dtype=np.int64),
        env_steps=np.arange(3, dtype=np.int64),
        normalized_returns=np.array([0.1, 0.5, 0.9], dtype=np.float32),
    )


class GraphTest(unittest.TestCase):
    """
    Dynamic graph structure and neighbor exclusion invariants.
    Methods:
        1. test_neighbor_index_respects_exclusions: Verify invalid pairs never become neighbors.
        2. test_graph_edges_are_finite_cross_episode_and_reproducible: Verify graph constraints.
    """

    def test_neighbor_index_respects_exclusions(self) -> None:
        """
        Verify invalid pairs never become neighbors.
        """
        embeddings = torch.tensor([[0.0], [1.0], [2.0]])
        index = NeighborIndex(chunk_size=2)
        index.build(embeddings)
        excluded = torch.eye(3, dtype=torch.bool)
        neighbors, distances = index.query(embeddings, 1, excluded)
        self.assertTrue(torch.all(neighbors.squeeze(-1) != torch.arange(3)))
        self.assertTrue(torch.isfinite(distances).all())

    def test_graph_edges_are_finite_cross_episode_and_reproducible(self) -> None:
        """
        Verify graph constraints.
        """
        trajectories = [make_trajectory(0, 0.0), make_trajectory(1, 0.1)]
        observations = torch.as_tensor(np.concatenate([item.observations for item in trajectories]))
        builder = GraphBuilder(2, 0.05, True, True, True, True, True, 0.25, 3, 16)
        first = builder.build(trajectories, observations, nn.Identity())
        second = builder.build(trajectories, observations, nn.Identity())
        self.assertTrue(torch.equal(first.edge_index, second.edge_index))
        self.assertTrue(torch.allclose(first.edge_weight, second.edge_weight))
        self.assertTrue(torch.isfinite(first.edge_weight).all())
        self.assertTrue((first.edge_weight >= 0).all())
        similarity = first.edge_type == 1
        source_episodes = first.episode_ids[first.edge_index[0, similarity]]
        target_episodes = first.episode_ids[first.edge_index[1, similarity]]
        self.assertTrue(torch.all(source_episodes != target_episodes))
        self.assertEqual(int((first.edge_type == 0).sum().item()), 8)


if __name__ == "__main__":
    unittest.main()

