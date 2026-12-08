# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Graph.py
@Author       : Yunchar
@Description  : Symmetric chunk graphs with freshness/importance confidence and k-NN kernels.
@Reference    : UGR, Section III-A; Off-Policy UGR-DQN.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from Data.Types import ChunkBatch


class GraphBuilder(object):
    """
    Build a dense normalized adjacency for a small sampled replay graph.
    Methods:
        1. __init__: Initialization.
        2. build: Combine physical temporal edges and weighted symmetric k-NN bridges.
    """

    def __init__(self, config: SimpleNamespace) -> None:
        """Store kernel, confidence, and ablation settings."""
        self.config = config
        if config.sigma <= 0 or config.knn_k < 0 or config.freshness_kappa < 0 or config.similarity_weight < 0:
            raise ValueError("Graph bandwidth must be positive and edge settings nonnegative.")
        if config.weight_mode not in {"none", "freshness", "importance", "both"}:
            raise ValueError("Unknown graph weight_mode.")
        if config.temperature <= 0:
            raise ValueError("Importance temperature must be positive.")

    @torch.no_grad()
    def build(self, batch: ChunkBatch, features: torch.Tensor, original_q: torch.Tensor | None,
              env_step: int, replay_size: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Construct detached node features and a symmetric degree-normalized adjacency.
        Args:
            batch: K aligned subtrajectory chunks.
            features: Frozen target-Q penultimate embeddings.
            original_q: Online original Q values when importance weighting is active.
            env_step: Current collection step.
            replay_size: Current replay population, not capacity.
        Returns:
            L2-normalized features, normalized adjacency, and graph diagnostics.
        """
        cfg = self.config
        features = F.normalize(features.detach(), p=2, dim=-1, eps=1e-8)
        count = features.shape[0]
        adjacency = torch.zeros(count, count, device=features.device)
        if cfg.temporal_edges:
            non_terminal = ~batch.terminal_nodes[batch.targets]
            src = batch.sources[non_terminal]
            dst = batch.targets[non_terminal]
            adjacency[src, dst] = 1.0
            adjacency[dst, src] = 1.0
        confidence = torch.ones(count, device=features.device)
        if cfg.weight_mode in {"freshness", "both"}:
            age = (env_step - batch.env_steps).clamp_min(0).float()
            confidence *= torch.exp(-cfg.freshness_kappa * age / max(1, replay_size)).clamp_min(1e-8)
        if cfg.weight_mode in {"importance", "both"}:
            if original_q is None:
                raise ValueError("original_q is required when graph weight_mode uses importance.")
            current_probs = (original_q.detach() / cfg.temperature).softmax(-1)
            ratio = current_probs.gather(1, batch.node_actions[:, None]).squeeze(1)
            ratio = (ratio / batch.behavior_probs.clamp_min(1e-8)).clamp(min=1e-8, max=1.0)
            confidence *= torch.where(batch.action_valid, ratio, torch.ones_like(ratio))
        similarity = torch.zeros_like(adjacency)
        if cfg.similarity_edges and cfg.knn_k > 0 and count > 1:
            distances = torch.cdist(features, features).square()
            active = ~batch.terminal_nodes
            allowed = batch.chunk_ids[:, None].ne(batch.chunk_ids[None, :])
            allowed &= active[:, None] & active[None, :]
            if cfg.cross_episode_only:
                allowed &= batch.episode_ids[:, None].ne(batch.episode_ids[None, :])
            candidates = distances.masked_fill(~allowed, float('inf'))
            k = min(cfg.knn_k, count - 1)
            neighbor_distances, neighbors = candidates.topk(k, largest=False, dim=1)
            mask = torch.zeros_like(allowed)
            mask.scatter_(1, neighbors, torch.isfinite(neighbor_distances))
            mask = mask | mask.T
            similarity = cfg.similarity_weight * torch.sqrt(confidence[:, None] * confidence[None, :])
            similarity *= mask * torch.exp(-distances / (2.0 * cfg.sigma ** 2))
            adjacency += similarity
        adjacency += torch.eye(count, device=features.device)
        inverse_degree = adjacency.sum(-1).clamp_min(1e-8).rsqrt()
        normalized = inverse_degree[:, None] * adjacency * inverse_degree[None, :]
        return features, normalized.detach(), {
            'graph/node_count': float(count),
            'graph/similarity_edge_count': float(torch.count_nonzero(similarity).item()),
            'graph/confidence_mean': float(confidence.mean().item()),
            'graph/mean_degree': float(adjacency.sum(-1).mean().item()),
        }
