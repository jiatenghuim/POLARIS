# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Potential.py
@Author       : Yunchar
@Description  : Potential normalization, losses, distillation, validation, and snapshot management.
@Reference    : POLARIS-SAC V1 technical design.
"""

import copy
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence

from Data.Types import GraphBatch, PotentialPrediction, PotentialSnapshot, Trajectory
from Mods.Potentials import BetaGraphTeacher, BetaPotentialStudent, StateEncoder
from Utils.Util import discounted_return, soft_update, spearman_correlation


class PotentialObsNormalizer(object):
    """
    Observation normalizer owned exclusively by the potential system.
    Methods:
        1. __init__: Initialization.
        2. fit: Fit exact recent-window observation moments.
        3. normalize: Normalize NumPy arrays or tensors with current moments.
        4. snapshot: Return immutable copies of current moments.
        5. load_snapshot: Restore moments from a frozen snapshot.
    """

    def __init__(self, obs_dim: int, epsilon: float = 1e-8) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened observation dimension.
            epsilon: Minimum numerical variance stabilizer.
        """
        # Setups
        self.epsilon = float(epsilon)

        # Parameters
        self.mean = np.zeros(obs_dim, dtype=np.float32)
        self.var = np.ones(obs_dim, dtype=np.float32)

        # Components
        self.fitted = False

    def fit(self, observations: np.ndarray) -> None:
        """
        Fit exact recent-window observation moments.
        Args:
            observations: Recent observation matrix.
        """
        observations = np.asarray(observations, dtype=np.float64)
        if observations.ndim != 2 or observations.shape[0] == 0:
            raise ValueError("Potential normalizer expects a nonempty two-dimensional observation matrix.")
        self.mean = observations.mean(axis=0).astype(np.float32)
        self.var = np.maximum(observations.var(axis=0), self.epsilon).astype(np.float32)
        self.fitted = True

    def normalize(self, observations: np.ndarray | torch.Tensor) -> torch.Tensor:
        """
        Normalize NumPy arrays or tensors with current moments.
        Args:
            observations: Observation batch.
        Returns:
            Float tensor on the input tensor device, or CPU for NumPy input.
        """
        if not self.fitted:
            raise RuntimeError("Potential observation normalizer has not been fitted.")
        if isinstance(observations, torch.Tensor):
            mean = torch.as_tensor(self.mean, dtype=observations.dtype, device=observations.device)
            var = torch.as_tensor(self.var, dtype=observations.dtype, device=observations.device)
            return (observations - mean) / torch.sqrt(var + self.epsilon)
        tensor = torch.as_tensor(observations, dtype=torch.float32)
        mean = torch.as_tensor(self.mean, dtype=torch.float32)
        var = torch.as_tensor(self.var, dtype=torch.float32)
        return (tensor - mean) / torch.sqrt(var + self.epsilon)

    def snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return immutable copies of current moments.
        Returns:
            Observation mean and variance copies.
        """
        if not self.fitted:
            raise RuntimeError("Cannot snapshot an unfitted normalizer.")
        return self.mean.copy(), self.var.copy()

    def load_snapshot(self, mean: np.ndarray, var: np.ndarray) -> None:
        """
        Restore moments from a frozen snapshot.
        Args:
            mean: Frozen observation mean.
            var: Frozen observation variance.
        """
        self.mean = np.asarray(mean, dtype=np.float32).copy()
        self.var = np.asarray(var, dtype=np.float32).copy()
        self.fitted = True


class ReturnNormalizer(object):
    """
    Robust EMA quantile normalizer for recent discounted returns.
    Methods:
        1. __init__: Initialization.
        2. normalize: Compute returns, update robust bounds, and assign trajectory labels.
    """

    def __init__(
        self,
        gamma: float,
        lower_quantile: float,
        upper_quantile: float,
        ema_decay: float,
        label_epsilon: float,
        min_range: float,
    ) -> None:
        """
        Initialization.
        Args:
            gamma: Discount factor used for trajectory labels.
            lower_quantile: Robust lower return quantile.
            upper_quantile: Robust upper return quantile.
            ema_decay: Quantile exponential moving average decay.
            label_epsilon: Open-interval Beta label clipping value.
            min_range: Minimum valid raw quantile range.
        """
        # Setups
        self.gamma = float(gamma)
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)

        # Parameters
        self.ema_decay = float(ema_decay)
        self.label_epsilon = float(label_epsilon)
        self.min_range = float(min_range)

        # Components
        self.ema_low: Optional[float] = None
        self.ema_high: Optional[float] = None

    def normalize(self, trajectories: Sequence[Trajectory]) -> Tuple[bool, Dict[str, float]]:
        """
        Compute returns, update robust bounds, and assign trajectory labels.
        Args:
            trajectories: Recent complete trajectories.
        Returns:
            Valid-signal flag and normalization metrics.
        """
        if not trajectories:
            return False, {"potential/return_signal_valid": 0.0}
        for trajectory in trajectories:
            trajectory.discounted_returns = discounted_return(trajectory.rewards_raw, self.gamma)
        all_returns = np.concatenate([trajectory.discounted_returns for trajectory in trajectories])
        raw_low = float(np.quantile(all_returns, self.lower_quantile))
        raw_high = float(np.quantile(all_returns, self.upper_quantile))
        raw_range = raw_high - raw_low
        metrics = {
            "potential/return_quantile_low_raw": raw_low,
            "potential/return_quantile_high_raw": raw_high,
            "potential/return_range_raw": raw_range,
        }
        if not np.isfinite(raw_range) or raw_range < self.min_range:
            metrics["potential/return_signal_valid"] = 0.0
            return False, metrics
        if self.ema_low is None or self.ema_high is None:
            self.ema_low, self.ema_high = raw_low, raw_high
        else:
            self.ema_low = self.ema_decay * self.ema_low + (1.0 - self.ema_decay) * raw_low
            self.ema_high = self.ema_decay * self.ema_high + (1.0 - self.ema_decay) * raw_high
        denominator = max(self.ema_high - self.ema_low, self.min_range)
        for trajectory in trajectories:
            normalized = (trajectory.discounted_returns - self.ema_low) / denominator
            trajectory.normalized_returns = np.clip(
                normalized, self.label_epsilon, 1.0 - self.label_epsilon
            ).astype(np.float32)
        metrics.update(
            {
                "potential/return_signal_valid": 1.0,
                "potential/return_quantile_low_ema": float(self.ema_low),
                "potential/return_quantile_high_ema": float(self.ema_high),
                "potential/label_std": float(
                    np.concatenate([trajectory.normalized_returns for trajectory in trajectories]).std()
                ),
            }
        )
        return True, metrics


def beta_nll(prediction: PotentialPrediction, labels: torch.Tensor) -> torch.Tensor:
    """
    Compute mean negative Beta log likelihood.
    Args:
        prediction: Predicted Beta parameters.
        labels: Targets strictly inside the unit interval.
    Returns:
        Scalar negative log likelihood.
    """
    labels = labels.clamp(1e-4, 1.0 - 1e-4)
    log_probability = (
        (prediction.alpha - 1.0) * torch.log(labels)
        + (prediction.beta - 1.0) * torch.log1p(-labels)
        - torch.lgamma(prediction.alpha)
        - torch.lgamma(prediction.beta)
        + torch.lgamma(prediction.alpha + prediction.beta)
    )
    return -log_probability.mean()


def teacher_loss(
    prediction: PotentialPrediction,
    labels: torch.Tensor,
    beta_nll_weight: float,
    mean_weight: float,
    evidence_weight: float,
    loss_type: str,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute the configured graph teacher objective.
    Args:
        prediction: Teacher Beta prediction on selected nodes.
        labels: Selected normalized return labels.
        beta_nll_weight: Beta negative log-likelihood weight.
        mean_weight: Mean auxiliary loss weight.
        evidence_weight: Evidence penalty weight.
        loss_type: beta or mse teacher ablation.
    Returns:
        Scalar total loss and detached loss metrics.
    """
    nll = beta_nll(prediction, labels)
    mean_huber = F.smooth_l1_loss(prediction.mean, labels)
    evidence = ((prediction.mean.detach() - labels).abs() * prediction.concentration).mean()
    if loss_type == "mse":
        total = F.mse_loss(prediction.mean, labels)
    elif loss_type == "beta":
        total = beta_nll_weight * nll + mean_weight * mean_huber + evidence_weight * evidence
    else:
        raise ValueError(f"Unknown teacher loss type: {loss_type}")
    return total, {
        "teacher/loss": float(total.detach().item()),
        "teacher/beta_nll": float(nll.detach().item()),
        "teacher/mean_huber": float(mean_huber.detach().item()),
        "teacher/evidence_loss": float(evidence.detach().item()),
    }


def student_loss(
    prediction: PotentialPrediction,
    labels: torch.Tensor,
    teacher_prediction: Optional[PotentialPrediction],
    teacher_mean_weight: float,
    teacher_kl_weight: float,
    return_label_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute state-only student supervision and optional distribution distillation.
    Args:
        prediction: Student Beta prediction.
        labels: Normalized return labels.
        teacher_prediction: Detached teacher Beta soft labels, or None for state-only ablation.
        teacher_mean_weight: Teacher mean distillation weight.
        teacher_kl_weight: Teacher-to-student Beta KL weight.
        return_label_weight: Direct return-label supervision weight.
    Returns:
        Scalar total loss and detached loss metrics.
    """
    label_loss = F.smooth_l1_loss(prediction.mean, labels)
    if teacher_prediction is None:
        return label_loss, {
            "student/loss": float(label_loss.detach().item()),
            "student/mean_distillation": 0.0,
            "student/beta_kl": 0.0,
            "student/label_huber": float(label_loss.detach().item()),
        }
    mean_distillation = F.smooth_l1_loss(prediction.mean, teacher_prediction.mean.detach())
    teacher_distribution = Beta(teacher_prediction.alpha.detach(), teacher_prediction.beta.detach())
    student_distribution = Beta(prediction.alpha, prediction.beta)
    beta_kl = kl_divergence(teacher_distribution, student_distribution).mean()
    total = (
        teacher_mean_weight * mean_distillation
        + teacher_kl_weight * beta_kl
        + return_label_weight * label_loss
    )
    return total, {
        "student/loss": float(total.detach().item()),
        "student/mean_distillation": float(mean_distillation.detach().item()),
        "student/beta_kl": float(beta_kl.detach().item()),
        "student/label_huber": float(label_loss.detach().item()),
    }


class PotentialTrainer(object):
    """
    Synchronous graph teacher and inductive potential student trainer.
    Methods:
        1. __init__: Initialization.
        2. train: Train teacher and student on one frozen graph.
        3. validate: Evaluate student publication metrics.
        4. update_metric_encoder: Update the frozen metric encoder after teacher training.
        5. _select_prediction: Select aligned rows from a Beta prediction.
    """

    def __init__(
        self,
        teacher: BetaGraphTeacher,
        student: BetaPotentialStudent,
        device: torch.device,
        teacher_lr: float,
        teacher_weight_decay: float,
        teacher_gradient_steps: int,
        student_lr: float,
        student_weight_decay: float,
        student_gradient_steps: int,
        student_batch_size: int,
        beta_nll_weight: float,
        teacher_mean_weight: float,
        evidence_weight: float,
        distill_mean_weight: float,
        distill_kl_weight: float,
        return_label_weight: float,
        metric_ema_tau: float,
        teacher_loss_type: str,
        state_only_ablation: bool,
    ) -> None:
        """
        Initialization.
        Args:
            teacher: Graph-conditioned Beta teacher.
            student: State-only Beta potential student.
            device: Training device.
            teacher_lr: Teacher optimizer learning rate.
            teacher_weight_decay: Teacher optimizer weight decay.
            teacher_gradient_steps: Teacher steps per graph update.
            student_lr: Student optimizer learning rate.
            student_weight_decay: Student optimizer weight decay.
            student_gradient_steps: Student steps per graph update.
            student_batch_size: Student node minibatch size.
            beta_nll_weight: Teacher Beta NLL weight.
            teacher_mean_weight: Teacher mean auxiliary loss weight.
            evidence_weight: Teacher evidence penalty weight.
            distill_mean_weight: Student teacher-mean weight.
            distill_kl_weight: Student Beta KL weight.
            return_label_weight: Student direct-label weight.
            metric_ema_tau: Teacher-to-metric-encoder EMA coefficient.
            teacher_loss_type: beta or mse.
            state_only_ablation: Whether to bypass the graph teacher.
        """
        # Setups
        self.device = device
        self.teacher_gradient_steps = int(teacher_gradient_steps)
        self.student_gradient_steps = int(student_gradient_steps)
        self.student_batch_size = int(student_batch_size)
        self.state_only_ablation = bool(state_only_ablation)

        # Parameters
        self.beta_nll_weight = float(beta_nll_weight)
        self.teacher_mean_weight = float(teacher_mean_weight)
        self.evidence_weight = float(evidence_weight)
        self.distill_mean_weight = float(distill_mean_weight)
        self.distill_kl_weight = float(distill_kl_weight)
        self.return_label_weight = float(return_label_weight)
        self.metric_ema_tau = float(metric_ema_tau)
        self.teacher_loss_type = teacher_loss_type

        # Components
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.metric_encoder: StateEncoder = copy.deepcopy(teacher.state_encoder).to(device)
        self.metric_encoder.eval()
        for parameter in self.metric_encoder.parameters():
            parameter.requires_grad_(False)
        self.teacher_optimizer = torch.optim.Adam(
            self.teacher.parameters(), lr=teacher_lr, weight_decay=teacher_weight_decay
        )
        self.student_optimizer = torch.optim.Adam(
            self.student.parameters(), lr=student_lr, weight_decay=student_weight_decay
        )

    def train(self, graph: GraphBatch) -> Dict[str, float]:
        """
        Train teacher and student on one frozen graph.
        Args:
            graph: Recent complete-trajectory graph.
        Returns:
            Latest teacher, student, and validation metrics.
        """
        graph = graph.to(self.device)
        metrics: Dict[str, float] = dict(graph.metrics)
        teacher_targets: Optional[PotentialPrediction] = None
        if not self.state_only_ablation:
            self.teacher.train()
            for _ in range(self.teacher_gradient_steps):
                prediction = self.teacher(graph.node_obs, graph.edge_index, graph.edge_weight)
                selected = self._select_prediction(prediction, graph.train_mask)
                loss, teacher_metrics = teacher_loss(
                    selected,
                    graph.labels[graph.train_mask],
                    self.beta_nll_weight,
                    self.teacher_mean_weight,
                    self.evidence_weight,
                    self.teacher_loss_type,
                )
                self.teacher_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.teacher.parameters(), max_norm=10.0)
                self.teacher_optimizer.step()
                metrics.update(teacher_metrics)
            self.teacher.eval()
            with torch.no_grad():
                teacher_targets = self.teacher(graph.node_obs, graph.edge_index, graph.edge_weight)
            self.update_metric_encoder()
            self.teacher_optimizer.zero_grad(set_to_none=True)

        self.student.train()
        train_indices = torch.where(graph.train_mask)[0]
        for _ in range(self.student_gradient_steps):
            permutation = train_indices[torch.randperm(train_indices.numel(), device=self.device)]
            for start in range(0, permutation.numel(), self.student_batch_size):
                indices = permutation[start : start + self.student_batch_size]
                prediction = self.student(graph.node_obs[indices])
                selected_teacher = None
                if teacher_targets is not None:
                    selected_teacher = self._select_prediction(teacher_targets, indices)
                loss, student_metrics = student_loss(
                    prediction,
                    graph.labels[indices],
                    selected_teacher,
                    self.distill_mean_weight,
                    self.distill_kl_weight,
                    self.return_label_weight,
                )
                self.student_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=10.0)
                self.student_optimizer.step()
                metrics.update(student_metrics)
        self.student_optimizer.zero_grad(set_to_none=True)
        metrics.update(self.validate(graph, teacher_targets))
        return metrics

    def validate(
        self,
        graph: GraphBatch,
        teacher_prediction: Optional[PotentialPrediction],
    ) -> Dict[str, float]:
        """
        Evaluate student publication metrics.
        Args:
            graph: Device-resident graph batch.
            teacher_prediction: Optional detached full-graph teacher prediction.
        Returns:
            Student and teacher validation metrics.
        """
        self.student.eval()
        with torch.no_grad():
            student_prediction = self.student(graph.node_obs)
        mask = graph.validation_mask
        student_mean = student_prediction.mean[mask].detach().cpu().numpy().reshape(-1)
        labels = graph.labels[mask].detach().cpu().numpy().reshape(-1)
        concentration = student_prediction.concentration[mask].detach().cpu().numpy().reshape(-1)
        finite = bool(np.isfinite(student_mean).all() and np.isfinite(concentration).all())
        metrics = {
            "student/validation_mae": float(np.mean(np.abs(student_mean - labels))),
            "student/validation_spearman": spearman_correlation(student_mean, labels),
            "student/label_std": float(labels.std()),
            "student/output_std": float(student_mean.std()),
            "student/output_min": float(student_mean.min()),
            "student/output_max": float(student_mean.max()),
            "student/mean_concentration": float(concentration.mean()),
            "student/finite": float(finite),
        }
        if teacher_prediction is not None:
            teacher_mean = teacher_prediction.mean[mask].detach().cpu().numpy().reshape(-1)
            teacher_variance = teacher_prediction.variance[mask].detach().cpu().numpy().reshape(-1)
            teacher_concentration = teacher_prediction.concentration[mask].detach().cpu().numpy().reshape(-1)
            metrics.update(
                {
                    "teacher/validation_mae": float(np.mean(np.abs(teacher_mean - labels))),
                    "teacher/validation_spearman": spearman_correlation(teacher_mean, labels),
                    "student/teacher_correlation": spearman_correlation(student_mean, teacher_mean),
                    "student/distillation_mae": float(np.mean(np.abs(student_mean - teacher_mean))),
                    "teacher/potential_mean": float(teacher_mean.mean()),
                    "teacher/potential_std": float(teacher_mean.std()),
                    "teacher/beta_variance_mean": float(teacher_variance.mean()),
                    "teacher/beta_concentration_mean": float(teacher_concentration.mean()),
                }
            )
        return metrics

    def update_metric_encoder(self) -> None:
        """
        Update the frozen metric encoder after teacher training.
        """
        soft_update(self.metric_encoder, self.teacher.state_encoder, self.metric_ema_tau)
        self.metric_encoder.eval()
        for parameter in self.metric_encoder.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _select_prediction(prediction: PotentialPrediction, indices: torch.Tensor) -> PotentialPrediction:
        """
        Select aligned rows from a Beta prediction.
        Args:
            prediction: Full Beta prediction.
            indices: Boolean mask or integer row indices.
        Returns:
            Row-selected Beta prediction.
        """
        return PotentialPrediction(
            alpha=prediction.alpha[indices],
            beta=prediction.beta[indices],
            mean=prediction.mean[indices],
            variance=prediction.variance[indices],
            concentration=prediction.concentration[indices],
            version=prediction.version,
        )


class PotentialManager(object):
    """
    Validate, publish, and evaluate frozen state-only potential snapshots.
    Methods:
        1. __init__: Initialization.
        2. has_valid_snapshot: Report whether reward shaping is available.
        3. can_publish: Check interval, warmup, numerical, and validation gates.
        4. publish: Hard-copy online student and observation normalizer.
        5. evaluate: Evaluate one frozen model-normalizer version without gradients.
        6. snapshot: Return serializable metadata and CPU parameters.
    """

    def __init__(
        self,
        online_student: BetaPotentialStudent,
        obs_dim: int,
        device: torch.device,
        publish_interval_env_steps: int,
        min_successful_graph_updates: int,
        max_mae: float,
        min_spearman: float,
        min_label_std: float,
        max_mean_concentration: float,
    ) -> None:
        """
        Initialization.
        Args:
            online_student: Online state-only student architecture and initial weights.
            obs_dim: Flattened observation dimension.
            device: Evaluation device.
            publish_interval_env_steps: Minimum interval between publications.
            min_successful_graph_updates: Minimum valid graph updates before first publication.
            max_mae: Maximum validation MAE.
            min_spearman: Minimum validation rank correlation.
            min_label_std: Minimum validation label standard deviation.
            max_mean_concentration: Maximum allowed mean Beta concentration.
        """
        # Setups
        self.device = device
        self.publish_interval_env_steps = int(publish_interval_env_steps)
        self.min_successful_graph_updates = int(min_successful_graph_updates)

        # Parameters
        self.max_mae = float(max_mae)
        self.min_spearman = float(min_spearman)
        self.min_label_std = float(min_label_std)
        self.max_mean_concentration = float(max_mean_concentration)
        self.version = 0
        self.last_publish_env_step = -self.publish_interval_env_steps

        # Components
        self.target_student = copy.deepcopy(online_student).to(device).eval()
        for parameter in self.target_student.parameters():
            parameter.requires_grad_(False)
        self.target_normalizer = PotentialObsNormalizer(obs_dim)
        self.metrics: Dict[str, float] = {}
        self.created_at_env_step = 0
        self.valid = False

    def has_valid_snapshot(self) -> bool:
        """
        Report whether reward shaping is available.
        Returns:
            True after the first successful publication.
        """
        return self.valid

    def can_publish(
        self,
        metrics: Dict[str, float],
        env_step: int,
        successful_graph_updates: int,
    ) -> Tuple[bool, str]:
        """
        Check interval, warmup, numerical, and validation gates.
        Args:
            metrics: Student validation metrics.
            env_step: Current environment step.
            successful_graph_updates: Number of valid potential training rounds.
        Returns:
            Publication decision and a stable reason string.
        """
        if successful_graph_updates < self.min_successful_graph_updates:
            return False, "insufficient_successful_graph_updates"
        if env_step - self.last_publish_env_step < self.publish_interval_env_steps:
            return False, "publish_interval_not_reached"
        required = [
            metrics.get("student/validation_mae", float("nan")),
            metrics.get("student/validation_spearman", float("nan")),
            metrics.get("student/label_std", float("nan")),
            metrics.get("student/output_std", float("nan")),
            metrics.get("student/mean_concentration", float("nan")),
        ]
        if metrics.get("student/finite", 0.0) < 1.0 or not np.isfinite(required).all():
            return False, "nonfinite_student_output"
        if required[0] >= self.max_mae:
            return False, "validation_mae_too_high"
        if required[1] <= self.min_spearman:
            return False, "validation_spearman_too_low"
        if required[2] < self.min_label_std:
            return False, "label_std_too_low"
        if required[3] < 1e-6:
            return False, "student_output_collapsed"
        if required[4] > self.max_mean_concentration:
            return False, "student_concentration_too_high"
        return True, "accepted"

    def publish(
        self,
        online_student: BetaPotentialStudent,
        obs_normalizer: PotentialObsNormalizer,
        metrics: Dict[str, float],
        env_step: int,
    ) -> None:
        """
        Hard-copy online student and observation normalizer.
        Args:
            online_student: Validated online student.
            obs_normalizer: Potential-only online observation normalizer.
            metrics: Validation metrics attached to the snapshot.
            env_step: Publication environment step.
        """
        self.target_student.load_state_dict(online_student.state_dict())
        self.target_student.eval()
        for parameter in self.target_student.parameters():
            parameter.requires_grad_(False)
        mean, var = obs_normalizer.snapshot()
        self.target_normalizer.load_snapshot(mean, var)
        self.version += 1
        self.last_publish_env_step = int(env_step)
        self.created_at_env_step = int(env_step)
        self.metrics = dict(metrics)
        self.valid = True

    @torch.no_grad()
    def evaluate(self, obs: torch.Tensor) -> PotentialPrediction:
        """
        Evaluate one frozen model-normalizer version without gradients.
        Args:
            obs: Raw flattened observation batch.
        Returns:
            Frozen target potential prediction.
        """
        if not self.valid:
            raise RuntimeError("No valid target potential snapshot has been published.")
        normalized = self.target_normalizer.normalize(obs)
        return self.target_student(normalized, version=self.version)

    def snapshot(self) -> PotentialSnapshot:
        """
        Return serializable metadata and CPU parameters.
        Returns:
            Frozen potential snapshot.
        """
        if not self.valid:
            raise RuntimeError("No valid target potential snapshot has been published.")
        mean, var = self.target_normalizer.snapshot()
        state = {key: value.detach().cpu().clone() for key, value in self.target_student.state_dict().items()}
        return PotentialSnapshot(
            version=self.version,
            model_state_dict=state,
            obs_mean=mean,
            obs_var=var,
            created_at_env_step=self.created_at_env_step,
            validation_mae=float(self.metrics["student/validation_mae"]),
            validation_rank_corr=float(self.metrics["student/validation_spearman"]),
        )
