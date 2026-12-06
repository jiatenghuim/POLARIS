# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Potentials.py
@Author       : Yunchar
@Description  : Symmetric-normalized GCN with unimodal Beta distribution heads.
@Reference    : UGR, Section III-B; Off-Policy UGR-DQN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from Data.Types import PotentialPrediction
from Mods.Blocks import initialize_linear


def beta_prediction(alpha_logits: torch.Tensor, beta_logits: torch.Tensor) -> PotentialPrediction:
    """Compute unimodal Beta parameters and their closed-form mean and variance."""
    alpha = F.softplus(alpha_logits) + 1.0
    beta = F.softplus(beta_logits) + 1.0
    concentration = alpha + beta
    return PotentialPrediction(alpha, beta, alpha / concentration,
                               alpha * beta / (concentration.square() * (concentration + 1.0)))


class BetaUGR(nn.Module):
    """
    Two graph convolution layers with parallel alpha and beta linear heads.
    Methods:
        1. __init__: Initialization.
        2. forward: Predict node-conditional Beta distributions.
    """

    def __init__(self, feature_dim: int, hidden_dims: tuple[int, int] = (64, 32)) -> None:
        """
        Initialization.
        Args:
            feature_dim: Frozen target-Q feature dimension.
            hidden_dims: Two GCN layer widths.
        """
        super().__init__()
        # Components
        self.graph_layer1 = initialize_linear(nn.Linear(feature_dim, hidden_dims[0], bias=False))
        self.graph_layer2 = initialize_linear(nn.Linear(hidden_dims[0], hidden_dims[1], bias=False))
        self.alpha_head = initialize_linear(nn.Linear(hidden_dims[1], 1), gain=0.01)
        self.beta_head = initialize_linear(nn.Linear(hidden_dims[1], 1), gain=0.01)
        # Softplus + 1 approaches but cannot attain an exact uniform prior.
        nn.init.constant_(self.alpha_head.bias, -5.0)
        nn.init.constant_(self.beta_head.bias, -5.0)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> PotentialPrediction:
        """Apply D^-1/2 (A+I) D^-1/2 propagation and ReLU twice."""
        hidden = F.relu(self.graph_layer1(adjacency @ features))
        hidden = F.relu(self.graph_layer2(adjacency @ hidden))
        return beta_prediction(self.alpha_head(hidden).squeeze(-1), self.beta_head(hidden).squeeze(-1))
