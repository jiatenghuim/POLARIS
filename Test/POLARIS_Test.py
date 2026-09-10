# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : POLARIS_Test.py
@Author       : Yunchar
@Description  : End-to-end in-memory POLARIS integration tests.
@Reference    : None.
"""

import unittest
from pathlib import Path

import numpy as np
import torch

from Algos.POLARIS import POLARIS
from Data.Types import Transition
from Utils.Util import load_config, set_seed


class POLARISTest(unittest.TestCase):
    """
    In-memory data-flow, publication, reward shaping, and SAC update integration.
    Methods:
        1. setUp: Build a compact deterministic configuration.
        2. test_full_pipeline_publishes_and_isolates_target_gradients: Verify full A2 integration.
        3. test_a0_degenerates_to_raw_reward_sac: Verify the standard SAC ablation.
        4. test_ablation_switches_map_to_intended_components: Verify A1 and A3 through A6 switches.
        5. _build_algorithm: Build a compact algorithm for one ablation.
        6. _add_two_episodes: Add two complete episodes to both data systems.
    """

    def setUp(self) -> None:
        """
        Build a compact deterministic configuration.
        """
        config_path = Path(__file__).resolve().parents[1] / "Cfgs" / "POLARIS_SAC.yaml"
        self.args = load_config(str(config_path))
        self.args.exp_cfg.seed = 11
        self.args.alg_cfg.batch_size = 4
        self.args.alg_cfg.updates_per_env_step = 1
        self.args.alg_cfg.teacher.gradient_steps = 1
        self.args.alg_cfg.student.gradient_steps = 1
        self.args.alg_cfg.student.batch_size = 4
        self.args.alg_cfg.min_successful_graph_updates = 1
        self.args.alg_cfg.potential_publish_interval_env_steps = 1
        self.args.alg_cfg.potential_validation.max_mae = 10.0
        self.args.alg_cfg.potential_validation.min_spearman = -2.0
        self.args.alg_cfg.potential_validation.min_label_std = 0.0
        self.args.alg_cfg.potential_validation.max_mean_concentration = 1000.0
        self.args.alg_cfg.potential_validation.validation_fraction = 0.25
        self.args.alg_cfg.graph.knn_k = 1
        self.args.data_cfg.replay_capacity = 32
        self.args.data_cfg.recent_window.min_episodes_for_update = 2
        self.args.mod_cfg.actor_hidden_dims = [16, 16]
        self.args.mod_cfg.critic_hidden_dims = [16, 16]
        self.args.mod_cfg.teacher_encoder_dim = 8
        self.args.mod_cfg.student_hidden_dims = [16, 16]
        set_seed(self.args.exp_cfg.seed)

    def test_full_pipeline_publishes_and_isolates_target_gradients(self) -> None:
        """
        Verify full A2 integration.
        """
        algorithm = self._build_algorithm("A2")
        self._add_two_episodes(algorithm)
        before = algorithm.replay_buffer.raw_reward_copy()
        potential_metrics = algorithm.update_potential(env_step=8, policy_version=0)
        self.assertEqual(potential_metrics["potential/published"], 1.0)
        self.assertTrue(algorithm.potential_manager.has_valid_snapshot())
        train_metrics = algorithm.update_agent()
        np.testing.assert_array_equal(algorithm.replay_buffer.raw_reward_copy(), before)
        self.assertGreaterEqual(train_metrics["train/potential_version"], 1.0)
        self.assertTrue(
            all(parameter.grad is None for parameter in algorithm.potential_manager.target_student.parameters())
        )
        self.assertTrue(all(parameter.grad is None for parameter in algorithm.potential_trainer.teacher.parameters()))

    def test_a0_degenerates_to_raw_reward_sac(self) -> None:
        """
        Verify the standard SAC ablation.
        """
        algorithm = self._build_algorithm("A0")
        self._add_two_episodes(algorithm)
        metrics = algorithm.update_agent()
        self.assertAlmostEqual(metrics["train/raw_reward_mean"], metrics["train/shaped_reward_mean"], places=7)
        self.assertEqual(metrics["train/shaping_term_mean"], 0.0)
        self.assertEqual(algorithm.update_potential(8, 0)["potential/enabled"], 0.0)

    def test_ablation_switches_map_to_intended_components(self) -> None:
        """
        Verify A1 and A3 through A6 switches.
        """
        state_only = self._build_algorithm("A1")
        self.assertTrue(state_only.potential_trainer.state_only_ablation)
        online = self._build_algorithm("A3")
        self.assertTrue(online.online_student_ablation)
        no_similarity = self._build_algorithm("A4")
        self.assertFalse(no_similarity.graph_builder.include_similarity_edges)
        no_temporal = self._build_algorithm("A5")
        self.assertFalse(no_temporal.graph_builder.include_temporal_edges)
        mse_teacher = self._build_algorithm("A6")
        self.assertEqual(mse_teacher.potential_trainer.teacher_loss_type, "mse")

    def _build_algorithm(self, ablation: str) -> POLARIS:
        """
        Build a compact algorithm for one ablation.
        Args:
            ablation: A0 through A6 ablation identifier.
        Returns:
            Initialized compact POLARIS algorithm.
        """
        self.args.alg_cfg.ablation = ablation
        return POLARIS(
            self.args,
            obs_dim=2,
            action_dim=1,
            action_low=np.array([-1.0], dtype=np.float32),
            action_high=np.array([1.0], dtype=np.float32),
            device=torch.device("cpu"),
        )

    @staticmethod
    def _add_two_episodes(algorithm: POLARIS) -> None:
        """
        Add two complete episodes to both data systems.
        Args:
            algorithm: POLARIS algorithm under test.
        """
        env_step = 0
        for episode, terminal_reward in ((0, 1.0), (1, 3.0)):
            for step in range(4):
                env_step += 1
                algorithm.add_transition(
                    Transition(
                        obs=np.array([episode + step * 0.2, step * 0.1], dtype=np.float32),
                        action=np.array([0.1 * (step - 1)], dtype=np.float32),
                        reward_raw=terminal_reward if step == 3 else 0.1 * step,
                        next_obs=np.array([episode + (step + 1) * 0.2, (step + 1) * 0.1], dtype=np.float32),
                        terminated=step == 3,
                        truncated=False,
                        episode_id=episode,
                        step_id=step,
                        behavior_log_prob=-0.5,
                        policy_version=0,
                        env_step=env_step,
                    )
                )


if __name__ == "__main__":
    unittest.main()
