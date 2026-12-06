# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : QNetworks.py
@Author       : Yunchar
@Description  : Image encoders and single/dual discrete-action value heads.
@Reference    : Nature DQN; Deep Reinforcement Learning with Double Q-learning.
"""

import torch
import torch.nn as nn

from Mods.Blocks import initialize_linear


class QNetwork(nn.Module):
    """
    Shared image encoder with an original head and optional shaped head.
    Methods:
        1. __init__: Initialization.
        2. encode: Normalize uint8 images and extract penultimate features.
        3. forward: Predict action values with controlled auxiliary encoder gradients.
    """

    def __init__(self, obs_shape: tuple[int, ...], action_count: int, family: str,
                 feature_dim: int, dual_head: bool, shaped_gradient_scale: float = 1.0) -> None:
        """
        Initialization.
        Args:
            obs_shape: CHW observation shape after lazy stacking.
            action_count: Number of discrete actions.
            family: minigrid or atari.
            feature_dim: Penultimate encoder output dimension.
            dual_head: Whether to construct the UGR shaped head.
            shaped_gradient_scale: Auxiliary gradient multiplier into the shared encoder.
        """
        super().__init__()
        # Setups
        self.family = family
        self.shaped_gradient_scale = float(shaped_gradient_scale)
        if not 0.0 <= self.shaped_gradient_scale <= 1.0:
            raise ValueError("shaped_gradient_scale must lie in [0, 1].")

        # Parameters
        self.feature_dim = int(feature_dim)

        # Components
        if family == "minigrid":
            layers = [nn.Conv2d(obs_shape[0], 16, 2), nn.ReLU(),
                      nn.Conv2d(16, 32, 2), nn.ReLU(), nn.Conv2d(32, 64, 2), nn.ReLU()]
        elif family == "atari":
            layers = [nn.Conv2d(obs_shape[0], 32, 8, stride=4), nn.ReLU(),
                      nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
                      nn.Conv2d(64, 64, 3), nn.ReLU()]
        else:
            raise ValueError(f"Unknown image encoder family: {family}")
        self.convolutions = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            flat_dim = self.convolutions(torch.zeros(1, *obs_shape)).shape[1]
        self.projection = initialize_linear(nn.Sequential(nn.Linear(flat_dim, feature_dim), nn.ReLU()))
        self.original_head = initialize_linear(nn.Linear(feature_dim, action_count), gain=0.01)
        self.shaped_head = initialize_linear(nn.Linear(feature_dim, action_count), gain=0.01) if dual_head else None

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        """Normalize inside the network, keeping replay and transfers in uint8."""
        scale = 10.0 if self.family == "minigrid" else 255.0
        return self.projection(self.convolutions(observations.float() / scale))

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict Q heads; forward values are unchanged by gradient scaling."""
        features = self.encode(observations)
        original = self.original_head(features)
        if self.shaped_head is None:
            return original, None
        shaped_features = features.detach() + self.shaped_gradient_scale * (features - features.detach())
        return original, self.shaped_head(shaped_features)
