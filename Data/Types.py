# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Types.py
@Author       : Yunchar
@Description  : Typed data containers shared by POLARIS components.
@Reference    : None.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class Transition(object):
    """
    Transition collected from environment interaction.

    reward_raw is the unshaped benchmark reward exposed to the agent. In delayed
    mode it is the delayed reward, never the dense ground-truth diagnostic reward.
    Methods:
        None.
    """

    obs: np.ndarray
    action: np.ndarray
    reward_raw: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool
    episode_id: int
    step_id: int
    behavior_log_prob: float
    policy_version: int
    env_step: int


@dataclass
class Trajectory(object):
    """
    Complete time-ordered episode used by the potential system.
    Methods:
        1. __len__: Return the number of transitions.
    """

    episode_id: int
    observations: np.ndarray
    actions: np.ndarray
    rewards_raw: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    behavior_log_probs: np.ndarray
    policy_versions: np.ndarray
    env_steps: np.ndarray
    discounted_returns: Optional[np.ndarray] = None
    normalized_returns: Optional[np.ndarray] = None

    def __len__(self) -> int:
        """
        Return the number of transitions.
        """
        return int(self.rewards_raw.shape[0])


@dataclass(frozen=True)
class ReplayBatch(object):
    """
    Tensor batch sampled from the long-term agent replay buffer.
    Methods:
        None.
    """

    obs: torch.Tensor
    actions: torch.Tensor
    rewards_raw: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    behavior_log_probs: torch.Tensor
    policy_versions: torch.Tensor
    episode_ids: torch.Tensor
    step_ids: torch.Tensor


@dataclass(frozen=True)
class PotentialPrediction(object):
    """
    Beta potential prediction and uncertainty statistics.

    raw_mean and support are populated only by the V2 support-aware shaping
    wrapper. Teacher and student networks leave them as None.
    Methods:
        None.
    """

    alpha: torch.Tensor
    beta: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
    concentration: torch.Tensor
    version: int = 0
    raw_mean: Optional[torch.Tensor] = None
    support: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class GraphBatch(object):
    """
    Complete recent-trajectory graph used by the GraphSAGE teacher.
    Methods:
        1. to: Move all graph tensors to a target device.
    """

    node_obs: torch.Tensor
    labels: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    edge_type: torch.Tensor
    episode_ids: torch.Tensor
    step_ids: torch.Tensor
    train_mask: torch.Tensor
    validation_mask: torch.Tensor
    metrics: Dict[str, float]

    def to(self, device: torch.device) -> "GraphBatch":
        """
        Move all graph tensors to a target device.
        Args:
            device: Target PyTorch device.
        Returns:
            Graph batch with tensors on the requested device.
        """
        return GraphBatch(
            node_obs=self.node_obs.to(device),
            labels=self.labels.to(device),
            edge_index=self.edge_index.to(device),
            edge_weight=self.edge_weight.to(device),
            edge_type=self.edge_type.to(device),
            episode_ids=self.episode_ids.to(device),
            step_ids=self.step_ids.to(device),
            train_mask=self.train_mask.to(device),
            validation_mask=self.validation_mask.to(device),
            metrics=dict(self.metrics),
        )


@dataclass(frozen=True)
class PotentialSnapshot(object):
    """
    Frozen state-only potential model snapshot.
    Methods:
        None.
    """

    version: int
    model_state_dict: Dict[str, torch.Tensor]
    obs_mean: np.ndarray
    obs_var: np.ndarray
    created_at_env_step: int
    validation_mae: float
    validation_rank_corr: float
