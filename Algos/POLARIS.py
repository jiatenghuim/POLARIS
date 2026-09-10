# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : POLARIS.py
@Author       : Yunchar
@Description  : POLARIS-SAC algorithm process and isolated data-flow coordination.
@Reference    : POLARIS-SAC V1 technical design.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from Algos.Graph import GraphBuilder
from Algos.Potential import PotentialManager, PotentialObsNormalizer, PotentialTrainer, ReturnNormalizer
from Algos.SAC import PotentialEvaluator, SAC
from Data.Buffers import AgentReplayBuffer, RecentTrajectoryWindow
from Data.Types import PotentialPrediction, Transition
from Mods.Potentials import BetaGraphTeacher, BetaPotentialStudent


class POLARIS(object):
    """
    Recent-graph teacher and inductive-potential student extension of SAC.
    Methods:
        1. __init__: Initialization.
        2. take_action: Select an action using the SAC actor.
        3. add_transition: Store one transition in both isolated data systems.
        4. update_agent: Run configured SAC replay updates.
        5. update_potential: Rebuild and train the recent-trajectory potential system.
        6. checkpoint: Return model and potential state for persistence.
        7. _potential_evaluator: Resolve the effective cold-start, online, or frozen evaluator.
        8. _publication_reason_code: Map publication decisions to stable scalar log codes.
    """

    SUPPORTED_ABLATIONS = {"A0", "A1", "A2", "A3", "A4", "A5", "A6"}

    def __init__(
        self,
        args: object,
        obs_dim: int,
        action_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        device: torch.device,
    ) -> None:
        """
        Initialization.
        Args:
            args: Nested YAML configuration namespace.
            obs_dim: Flattened observation dimension.
            action_dim: Flattened action dimension.
            action_low: Continuous action lower bounds.
            action_high: Continuous action upper bounds.
            device: Training device.
        """
        # Setups
        self.args = args
        self.device = device
        self.ablation = str(args.alg_cfg.ablation)
        if self.ablation not in self.SUPPORTED_ABLATIONS:
            raise ValueError(f"Unsupported ablation {self.ablation}; choose A0 through A6.")
        self.potential_enabled = bool(args.alg_cfg.potential_enabled) and self.ablation != "A0"
        self.state_only_ablation = self.ablation == "A1"
        self.online_student_ablation = self.ablation == "A3"

        # Parameters
        self.gamma = float(args.alg_cfg.gamma)
        self.batch_size = int(args.alg_cfg.batch_size)
        self.updates_per_env_step = int(args.alg_cfg.updates_per_env_step)
        self.shaping_scale = float(args.alg_cfg.shaping_scale)
        self.successful_graph_updates = 0
        self.online_potential_valid = False
        self.last_potential_metrics: Dict[str, float] = {}

        # Components
        self.sac = SAC(
            obs_dim=obs_dim,
            action_dim=action_dim,
            action_low=action_low,
            action_high=action_high,
            actor_hidden_dims=args.mod_cfg.actor_hidden_dims,
            critic_hidden_dims=args.mod_cfg.critic_hidden_dims,
            actor_lr=args.alg_cfg.actor_lr,
            critic_lr=args.alg_cfg.critic_lr,
            alpha_lr=args.alg_cfg.alpha_lr,
            gamma=args.alg_cfg.gamma,
            tau=args.alg_cfg.tau,
            automatic_entropy_tuning=args.alg_cfg.automatic_entropy_tuning,
            initial_alpha=args.alg_cfg.initial_alpha,
            target_entropy=args.alg_cfg.target_entropy,
            log_std_min=args.mod_cfg.actor_log_std_min,
            log_std_max=args.mod_cfg.actor_log_std_max,
            device=device,
        )
        self.replay_buffer = AgentReplayBuffer(
            args.data_cfg.replay_capacity, (obs_dim,), (action_dim,), args.exp_cfg.seed
        )
        self.recent_window = RecentTrajectoryWindow(
            max_episodes=args.data_cfg.recent_window.max_episodes,
            max_transitions=args.data_cfg.recent_window.max_transitions,
            max_env_step_age=args.data_cfg.recent_window.max_env_step_age,
            max_policy_version_lag=args.data_cfg.recent_window.max_policy_version_lag,
        )
        teacher = BetaGraphTeacher(
            obs_dim, encoder_dim=args.mod_cfg.teacher_encoder_dim, dropout=args.mod_cfg.teacher_dropout
        )
        student = BetaPotentialStudent(obs_dim, args.mod_cfg.student_hidden_dims)
        self.potential_normalizer = PotentialObsNormalizer(obs_dim)
        self.return_normalizer = ReturnNormalizer(
            gamma=args.alg_cfg.gamma,
            lower_quantile=args.alg_cfg.return_normalizer.lower_quantile,
            upper_quantile=args.alg_cfg.return_normalizer.upper_quantile,
            ema_decay=args.alg_cfg.return_normalizer.ema_decay,
            label_epsilon=args.alg_cfg.return_normalizer.label_epsilon,
            min_range=args.alg_cfg.return_normalizer.min_range,
        )
        self.potential_trainer = PotentialTrainer(
            teacher=teacher,
            student=student,
            device=device,
            teacher_lr=args.alg_cfg.teacher.lr,
            teacher_weight_decay=args.alg_cfg.teacher.weight_decay,
            teacher_gradient_steps=args.alg_cfg.teacher.gradient_steps,
            student_lr=args.alg_cfg.student.lr,
            student_weight_decay=args.alg_cfg.student.weight_decay,
            student_gradient_steps=args.alg_cfg.student.gradient_steps,
            student_batch_size=args.alg_cfg.student.batch_size,
            beta_nll_weight=args.alg_cfg.teacher_loss.beta_nll_weight,
            teacher_mean_weight=args.alg_cfg.teacher_loss.mean_weight,
            evidence_weight=args.alg_cfg.teacher_loss.evidence_weight,
            distill_mean_weight=args.alg_cfg.student_loss.teacher_mean_weight,
            distill_kl_weight=args.alg_cfg.student_loss.teacher_kl_weight,
            return_label_weight=args.alg_cfg.student_loss.return_label_weight,
            metric_ema_tau=args.alg_cfg.metric_encoder.ema_tau,
            teacher_loss_type="mse" if self.ablation == "A6" else args.alg_cfg.teacher_loss.loss_type,
            state_only_ablation=self.state_only_ablation,
        )
        self.graph_builder = GraphBuilder(
            knn_k=args.alg_cfg.graph.knn_k,
            similarity_weight=args.alg_cfg.graph.similarity_weight,
            cross_episode_only=args.alg_cfg.graph.cross_episode_only,
            bidirectional_temporal_edges=args.alg_cfg.graph.bidirectional_temporal_edges,
            self_loops=args.alg_cfg.graph.self_loops,
            include_temporal_edges=self.ablation != "A5",
            include_similarity_edges=self.ablation != "A4",
            validation_fraction=args.alg_cfg.potential_validation.validation_fraction,
            split_seed=args.exp_cfg.seed,
            neighbor_chunk_size=args.alg_cfg.graph.neighbor_chunk_size,
        )
        self.potential_manager = PotentialManager(
            online_student=self.potential_trainer.student,
            obs_dim=obs_dim,
            device=device,
            publish_interval_env_steps=args.alg_cfg.potential_publish_interval_env_steps,
            min_successful_graph_updates=args.alg_cfg.min_successful_graph_updates,
            max_mae=args.alg_cfg.potential_validation.max_mae,
            min_spearman=args.alg_cfg.potential_validation.min_spearman,
            min_label_std=args.alg_cfg.potential_validation.min_label_std,
            max_mean_concentration=args.alg_cfg.potential_validation.max_mean_concentration,
        )

    def take_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float]:
        """
        Select an action using the SAC actor.
        Args:
            obs: Flattened observation.
            deterministic: Whether to select the policy mean.
        Returns:
            Environment action and behavior log probability.
        """
        return self.sac.take_action(obs, deterministic)

    def add_transition(self, transition: Transition) -> None:
        """
        Store one transition in both isolated data systems.
        Args:
            transition: Immutable transition containing raw reward only.
        """
        self.replay_buffer.add(transition)
        self.recent_window.add(transition)
        if transition.terminated or transition.truncated:
            self.recent_window.finalize_episode()

    def update_agent(self) -> Dict[str, float]:
        """
        Run configured SAC replay updates.
        Returns:
            Latest SAC training metrics, or an empty dictionary before replay warmup.
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}
        metrics: Dict[str, float] = {}
        evaluator = self._potential_evaluator()
        effective_scale = self.shaping_scale if evaluator is not None else 0.0
        for _ in range(self.updates_per_env_step):
            batch = self.replay_buffer.sample(self.batch_size, self.device)
            metrics = self.sac.update(batch, effective_scale, evaluator)
        return metrics

    def update_potential(self, env_step: int, policy_version: int) -> Dict[str, float]:
        """
        Rebuild and train the recent-trajectory potential system.
        Args:
            env_step: Current global environment step.
            policy_version: Current behavior policy version.
        Returns:
            Potential-system metrics and publication decision.
        """
        if not self.potential_enabled:
            return {"potential/enabled": 0.0}
        trajectories = self.recent_window.get_valid_trajectories(env_step, policy_version)
        if len(trajectories) < int(self.args.data_cfg.recent_window.min_episodes_for_update):
            return {
                "potential/update_skipped": 1.0,
                "potential/skip_code": 1.0,
                "potential/recent_episode_count": float(len(trajectories)),
            }
        valid_signal, metrics = self.return_normalizer.normalize(trajectories)
        if not valid_signal:
            metrics.update({"potential/update_skipped": 1.0, "potential/skip_code": 2.0})
            self.last_potential_metrics = metrics
            return metrics
        observations = np.concatenate([trajectory.observations for trajectory in trajectories], axis=0)
        self.potential_normalizer.fit(observations)
        normalized_observations = self.potential_normalizer.normalize(observations).to(self.device)
        graph = self.graph_builder.build(
            trajectories,
            normalized_observations,
            self.potential_trainer.metric_encoder,
        )
        training_metrics = self.potential_trainer.train(graph)
        metrics.update(training_metrics)
        self.successful_graph_updates += 1
        self.online_potential_valid = True
        published = False
        reason = "online_student_ablation" if self.online_student_ablation else "not_checked"
        if not self.online_student_ablation:
            accepted, reason = self.potential_manager.can_publish(
                metrics, env_step, self.successful_graph_updates
            )
            if accepted:
                self.potential_manager.publish(
                    self.potential_trainer.student,
                    self.potential_normalizer,
                    metrics,
                    env_step,
                )
                published = True
        metrics.update(
            {
                "potential/update_skipped": 0.0,
                "potential/successful_graph_updates": float(self.successful_graph_updates),
                "potential/published": float(published),
                "potential/target_version": float(self.potential_manager.version),
                "potential/publish_reason_code": float(self._publication_reason_code(reason)),
            }
        )
        self.last_potential_metrics = metrics
        return metrics

    def checkpoint(self) -> Dict[str, object]:
        """
        Return model and potential state for persistence.
        Returns:
            Checkpoint dictionary without replay contents.
        """
        payload: Dict[str, object] = {
            "sac": self.sac.state_dict(),
            "teacher": self.potential_trainer.teacher.state_dict(),
            "student": self.potential_trainer.student.state_dict(),
            "metric_encoder": self.potential_trainer.metric_encoder.state_dict(),
            "successful_graph_updates": self.successful_graph_updates,
            "ablation": self.ablation,
        }
        if self.potential_manager.has_valid_snapshot():
            payload["target_potential"] = self.potential_manager.snapshot()
        return payload

    def _potential_evaluator(self) -> Optional[PotentialEvaluator]:
        """
        Resolve the effective cold-start, online, or frozen evaluator.
        Returns:
            State-only potential evaluator, or None during cold start.
        """
        if not self.potential_enabled:
            return None
        if self.online_student_ablation:
            if not self.online_potential_valid:
                return None

            @torch.no_grad()
            def evaluate_online(obs: torch.Tensor) -> PotentialPrediction:
                """
                Evaluate the step-stable online student ablation.
                Args:
                    obs: Raw replay observation batch.
                Returns:
                    Online state-only potential prediction.
                """
                normalized = self.potential_normalizer.normalize(obs)
                return self.potential_trainer.student(normalized, version=self.successful_graph_updates)

            return evaluate_online
        if not self.potential_manager.has_valid_snapshot():
            return None
        return self.potential_manager.evaluate

    @staticmethod
    def _publication_reason_code(reason: str) -> int:
        """
        Map publication decisions to stable scalar log codes.
        Args:
            reason: Publication decision reason string.
        Returns:
            Stable scalar reason code for experiment logs.
        """
        reasons = {
            "accepted": 0,
            "insufficient_successful_graph_updates": 1,
            "publish_interval_not_reached": 2,
            "nonfinite_student_output": 3,
            "validation_mae_too_high": 4,
            "validation_spearman_too_low": 5,
            "label_std_too_low": 6,
            "student_output_collapsed": 7,
            "student_concentration_too_high": 8,
            "online_student_ablation": 9,
            "not_checked": 10,
        }
        return reasons.get(reason, 99)
