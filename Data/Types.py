# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Types.py
@Author       : Yunchar
@Description  : Aligned graph nodes, replay transitions, and online return targets.
@Reference    : Off-Policy UGR-DQN.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ChunkBatch(object):
    """
    K chunks of L transitions and L+1 nodes, with explicit endpoint indices.
    Methods:
        None.
    """

    observations: torch.Tensor
    sources: torch.Tensor
    targets: torch.Tensor
    actions: torch.Tensor
    rewards_raw: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    node_actions: torch.Tensor
    behavior_probs: torch.Tensor
    action_valid: torch.Tensor
    env_steps: torch.Tensor
    chunk_ids: torch.Tensor
    episode_ids: torch.Tensor
    returns_raw: torch.Tensor
    bootstrap_discounts: torch.Tensor
    bootstrap_observations: torch.Tensor
    label_mask: torch.Tensor
    terminal_nodes: torch.Tensor


@dataclass(frozen=True)
class PotentialPrediction(object):
    """
    Beta parameters and closed-form uncertainty statistics for each graph node.
    Methods:
        None.
    """

    alpha: torch.Tensor
    beta: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
