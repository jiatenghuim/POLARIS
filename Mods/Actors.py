# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Actors.py
@Author       : Yunchar
@Description  : Squashed Gaussian actor for continuous-control SAC.
@Reference    : Soft Actor-Critic Algorithms and Applications.
"""

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from Mods.Blocks import initialize_linear


class GaussianActor(nn.Module):
    """
    Tanh-squashed Gaussian policy with arbitrary finite action bounds.
    Methods:
        1. __init__: Initialization.
        2. forward: Predict Gaussian mean and bounded log standard deviation.
        3. sample: Draw or select an action and compute its corrected log probability.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        action_low: np.ndarray,
        action_high: np.ndarray,
        log_std_min: float,
        log_std_max: float,
    ) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened observation dimension.
            action_dim: Flattened action dimension.
            hidden_dims: Policy hidden dimensions.
            action_low: Per-dimension lower action bound.
            action_high: Per-dimension upper action bound.
            log_std_min: Minimum policy log standard deviation.
            log_std_max: Maximum policy log standard deviation.
        """
        super().__init__()
        # Setups
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        # Parameters
        layers = []
        previous_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(previous_dim, hidden_dim), nn.ReLU()])
            previous_dim = hidden_dim

        # Components
        self.backbone = initialize_linear(nn.Sequential(*layers))
        self.mean_head = initialize_linear(nn.Linear(previous_dim, action_dim), gain=0.01)
        self.log_std_head = initialize_linear(nn.Linear(previous_dim, action_dim), gain=0.01)
        low = torch.as_tensor(action_low, dtype=torch.float32).reshape(action_dim)
        high = torch.as_tensor(action_high, dtype=torch.float32).reshape(action_dim)
        if not torch.isfinite(low).all() or not torch.isfinite(high).all() or not torch.all(high > low):
            raise ValueError("SAC requires finite Box action bounds with high > low.")
        self.register_buffer("action_scale", 0.5 * (high - low))
        self.register_buffer("action_bias", 0.5 * (high + low))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict Gaussian mean and bounded log standard deviation.
        Args:
            obs: Flattened observation batch.
        Returns:
            Gaussian mean and log standard deviation.
        """
        hidden = self.backbone(obs)
        mean = self.mean_head(hidden)
        log_std = self.log_std_head(hidden).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Draw or select an action and compute its corrected log probability.
        Args:
            obs: Flattened observation batch.
            deterministic: Whether to use the Gaussian mean.
        Returns:
            Environment-scaled action and summed log probability.
        """
        mean, log_std = self.forward(obs)
        distribution = Normal(mean, log_std.exp())
        pre_tanh = mean if deterministic else distribution.rsample()
        squashed = torch.tanh(pre_tanh)
        action = squashed * self.action_scale + self.action_bias
        log_prob = distribution.log_prob(pre_tanh)
        log_prob -= torch.log(self.action_scale * (1.0 - squashed.pow(2)) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)

