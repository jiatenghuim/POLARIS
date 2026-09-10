# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Critics.py
@Author       : Yunchar
@Description  : Twin state-action critics for continuous-control SAC.
@Reference    : Soft Actor-Critic Algorithms and Applications.
"""

from typing import Sequence, Tuple

import torch
import torch.nn as nn

from Mods.Blocks import MLP


class TwinQCritic(nn.Module):
    """
    Independent twin Q-function ensemble.
    Methods:
        1. __init__: Initialization.
        2. forward: Evaluate both Q-functions.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int]) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened observation dimension.
            action_dim: Flattened action dimension.
            hidden_dims: Critic hidden dimensions.
        """
        super().__init__()
        # Setups
        input_dim = obs_dim + action_dim

        # Parameters
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Components
        self.q1 = MLP.build(input_dim, hidden_dims, 1, activation=nn.ReLU)
        self.q2 = MLP.build(input_dim, hidden_dims, 1, activation=nn.ReLU)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate both Q-functions.
        Args:
            obs: Flattened observation batch.
            action: Environment-scaled action batch.
        Returns:
            First and second Q-value tensors.
        """
        features = torch.cat((obs, action), dim=-1)
        return self.q1(features), self.q2(features)

