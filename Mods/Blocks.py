# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Blocks.py
@Author       : Yunchar
@Description  : Reusable initialization and multilayer perceptron blocks.
@Reference    : None.
"""

from typing import List, Sequence, Type

import torch
import torch.nn as nn


def initialize_linear(module: nn.Module, gain: float = 1.0) -> nn.Module:
    """
    Orthogonally initialize every linear layer in a module.
    Args:
        module: Module containing linear layers.
        gain: Orthogonal initialization gain.
    Returns:
        Initialized module.
    """
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return module


class MLP(object):
    """
    Stateless multilayer perceptron factory.
    Methods:
        1. build: Build a sequential multilayer perceptron.
    """

    @staticmethod
    def build(
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
        activation: Type[nn.Module] = nn.SiLU,
        layer_norm: bool = False,
        output_activation: Type[nn.Module] | None = None,
    ) -> nn.Sequential:
        """
        Build a sequential multilayer perceptron.
        Args:
            input_dim: Input feature dimension.
            hidden_dims: Hidden feature dimensions.
            output_dim: Output feature dimension.
            activation: Hidden activation class.
            layer_norm: Whether to normalize every hidden layer.
            output_activation: Optional output activation class.
        Returns:
            Initialized sequential model.
        """
        layers: List[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(activation())
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, output_dim))
        if output_activation is not None:
            layers.append(output_activation())
        return initialize_linear(nn.Sequential(*layers))

