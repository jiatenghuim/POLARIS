# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Potentials.py
@Author       : Yunchar
@Description  : Weighted GraphSAGE Beta teacher and inductive state-only Beta student.
@Reference    : POLARIS-SAC V1 technical design.
"""

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Data.Types import PotentialPrediction
from Mods.Blocks import initialize_linear


def beta_prediction(alpha_logits: torch.Tensor, beta_logits: torch.Tensor, version: int = 0) -> PotentialPrediction:
    """
    Convert unconstrained logits into stable Beta distribution statistics.
    Args:
        alpha_logits: Alpha head logits.
        beta_logits: Beta head logits.
        version: Potential model version.
    Returns:
        Positive Beta parameters and derived statistics.
    """
    alpha = F.softplus(alpha_logits) + 1e-4
    beta = F.softplus(beta_logits) + 1e-4
    concentration = alpha + beta
    mean = alpha / concentration
    variance = alpha * beta / (concentration.pow(2) * (concentration + 1.0))
    return PotentialPrediction(alpha, beta, mean, variance, concentration, version)


class StateEncoder(nn.Module):
    """
    State encoder shared in architecture, but not parameters, by graph components.
    Methods:
        1. __init__: Initialization.
        2. forward: Encode normalized states.
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 256, output_dim: int = 128) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened normalized observation dimension.
            hidden_dim: Hidden feature dimension.
            output_dim: Encoded state dimension.
        """
        super().__init__()
        # Setups
        self.output_dim = output_dim

        # Parameters
        self.obs_dim = obs_dim

        # Components
        self.network = initialize_linear(
            nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Encode normalized states.
        Args:
            obs: Normalized state batch.
        Returns:
            State embeddings.
        """
        return self.network(obs)


class WeightedGraphSAGELayer(nn.Module):
    """
    Edge-weight-aware mean aggregation layer.
    Methods:
        1. __init__: Initialization.
        2. forward: Aggregate weighted source messages at target nodes.
    """

    def __init__(self, input_dim: int, output_dim: int, residual: bool) -> None:
        """
        Initialization.
        Args:
            input_dim: Input node feature dimension.
            output_dim: Output node feature dimension.
            residual: Whether to add a residual projection.
        """
        super().__init__()
        # Setups
        self.use_residual = residual

        # Parameters
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Components
        self.self_linear = initialize_linear(nn.Linear(input_dim, output_dim))
        self.neighbor_linear = initialize_linear(nn.Linear(input_dim, output_dim))
        self.normalization = nn.LayerNorm(output_dim)
        self.residual = (
            nn.Identity() if input_dim == output_dim else initialize_linear(nn.Linear(input_dim, output_dim))
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Aggregate weighted source messages at target nodes.
        Args:
            node_features: Node feature matrix.
            edge_index: Source-target indices with shape [2, edge_count].
            edge_weight: Nonnegative edge weights.
        Returns:
            Updated node features.
        """
        source, target = edge_index[0], edge_index[1]
        weighted_messages = node_features[source] * edge_weight.unsqueeze(-1)
        aggregate = torch.zeros_like(node_features)
        aggregate.index_add_(0, target, weighted_messages)
        denominator = torch.zeros(node_features.shape[0], dtype=node_features.dtype, device=node_features.device)
        denominator.index_add_(0, target, edge_weight)
        aggregate = aggregate / denominator.clamp_min(1e-8).unsqueeze(-1)
        output = self.self_linear(node_features) + self.neighbor_linear(aggregate)
        output = F.silu(self.normalization(output))
        if self.use_residual:
            output = output + self.residual(node_features)
        return output


class BetaGraphTeacher(nn.Module):
    """
    Full-graph weighted GraphSAGE teacher with dual Beta heads.
    Methods:
        1. __init__: Initialization.
        2. forward: Predict graph-conditioned Beta potentials.
    """

    def __init__(self, obs_dim: int, encoder_dim: int = 128, dropout: float = 0.1) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened normalized observation dimension.
            encoder_dim: State encoder output dimension.
            dropout: Teacher dropout probability.
        """
        super().__init__()
        # Setups
        self.dropout = float(dropout)

        # Parameters
        self.encoder_dim = encoder_dim

        # Components
        self.state_encoder = StateEncoder(obs_dim, hidden_dim=256, output_dim=encoder_dim)
        self.graph_layer1 = WeightedGraphSAGELayer(encoder_dim, 128, residual=True)
        self.graph_layer2 = WeightedGraphSAGELayer(128, 64, residual=False)
        self.alpha_head = initialize_linear(nn.Linear(64, 1), gain=0.01)
        self.beta_head = initialize_linear(nn.Linear(64, 1), gain=0.01)

    def forward(
        self,
        node_obs: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> PotentialPrediction:
        """
        Predict graph-conditioned Beta potentials.
        Args:
            node_obs: Normalized node observations.
            edge_index: Source-target graph edges.
            edge_weight: Edge weights.
        Returns:
            Teacher Beta prediction.
        """
        hidden = self.state_encoder(node_obs)
        hidden = self.graph_layer1(hidden, edge_index, edge_weight)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = self.graph_layer2(hidden, edge_index, edge_weight)
        return beta_prediction(self.alpha_head(hidden), self.beta_head(hidden))


class BetaPotentialStudent(nn.Module):
    """
    State-only inductive Beta potential used for replay reward shaping.
    Methods:
        1. __init__: Initialization.
        2. forward: Predict state-only Beta potentials.
    """

    def __init__(self, obs_dim: int, hidden_dims: Sequence[int]) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened normalized observation dimension.
            hidden_dims: Student hidden dimensions.
        """
        super().__init__()
        # Setups
        if not hidden_dims:
            raise ValueError("Student hidden_dims cannot be empty.")

        # Parameters
        self.obs_dim = obs_dim

        # Components
        layers = []
        previous_dim = obs_dim
        for index, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(previous_dim, hidden_dim))
            if index < 2:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            previous_dim = hidden_dim
        self.backbone = initialize_linear(nn.Sequential(*layers))
        self.alpha_head = initialize_linear(nn.Linear(previous_dim, 1), gain=0.01)
        self.beta_head = initialize_linear(nn.Linear(previous_dim, 1), gain=0.01)

    def forward(self, obs: torch.Tensor, version: int = 0) -> PotentialPrediction:
        """
        Predict state-only Beta potentials.
        Args:
            obs: Normalized state batch.
            version: Potential snapshot version.
        Returns:
            Student Beta prediction.
        """
        hidden = self.backbone(obs)
        return beta_prediction(self.alpha_head(hidden), self.beta_head(hidden), version)
