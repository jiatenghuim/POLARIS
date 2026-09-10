# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Graph.py
@Author       : Yunchar
@Description  : Dynamic recent-trajectory graph construction and exact neighbor search.
@Reference    : POLARIS-SAC V1 technical design.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from Data.Types import GraphBatch, Trajectory
from Utils.Util import make_split_masks


class NeighborIndex(object):
    """
    Exact chunked PyTorch neighbor index with exclusion-mask support.
    Methods:
        1. __init__: Initialization.
        2. build: Store frozen reference embeddings.
        3. query: Return nearest valid neighbor indices and squared distances.
    """

    def __init__(self, chunk_size: int = 2048) -> None:
        """
        Initialization.
        Args:
            chunk_size: Maximum query rows processed by each cdist call.
        """
        # Setups
        self.chunk_size = int(chunk_size)

        # Parameters
        self.embedding_count = 0

        # Components
        self.embeddings: Optional[torch.Tensor] = None

    def build(self, embeddings: torch.Tensor) -> None:
        """
        Store frozen reference embeddings.
        Args:
            embeddings: Reference embedding matrix.
        """
        if embeddings.ndim != 2:
            raise ValueError("Neighbor embeddings must be a two-dimensional tensor.")
        self.embeddings = embeddings.detach()
        self.embedding_count = int(embeddings.shape[0])

    def query(
        self,
        embeddings: torch.Tensor,
        k: int,
        excluded_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return nearest valid neighbor indices and squared distances.
        Args:
            embeddings: Query embedding matrix.
            k: Maximum number of neighbors per query.
            excluded_mask: Boolean matrix marking invalid query-reference pairs.
        Returns:
            Neighbor indices and squared distances; missing entries use -1 and infinity.
        """
        if self.embeddings is None:
            raise RuntimeError("NeighborIndex.build must be called before query.")
        if k <= 0:
            empty_indices = torch.empty((embeddings.shape[0], 0), dtype=torch.long, device=embeddings.device)
            empty_distances = torch.empty((embeddings.shape[0], 0), dtype=embeddings.dtype, device=embeddings.device)
            return empty_indices, empty_distances
        effective_k = min(k, self.embedding_count)
        all_indices: List[torch.Tensor] = []
        all_distances: List[torch.Tensor] = []
        for start in range(0, embeddings.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, embeddings.shape[0])
            squared_distances = torch.cdist(embeddings[start:end], self.embeddings, p=2).pow(2)
            if excluded_mask is not None:
                squared_distances = squared_distances.masked_fill(excluded_mask[start:end], float("inf"))
            distances, indices = torch.topk(squared_distances, effective_k, dim=1, largest=False, sorted=True)
            invalid = ~torch.isfinite(distances)
            indices = indices.masked_fill(invalid, -1)
            all_indices.append(indices)
            all_distances.append(distances)
        return torch.cat(all_indices, dim=0), torch.cat(all_distances, dim=0)


class GraphBuilder(object):
    """
    Rebuild a weighted graph from recent complete trajectories.
    Methods:
        1. __init__: Initialization.
        2. build: Construct a deterministic graph for one potential update.
        3. _connected_components: Count weakly connected graph components.
    """

    def __init__(
        self,
        knn_k: int,
        similarity_weight: float,
        cross_episode_only: bool,
        bidirectional_temporal_edges: bool,
        self_loops: bool,
        include_temporal_edges: bool,
        include_similarity_edges: bool,
        validation_fraction: float,
        split_seed: int,
        neighbor_chunk_size: int,
    ) -> None:
        """
        Initialization.
        Args:
            knn_k: Number of similarity neighbors per node.
            similarity_weight: Gaussian similarity edge scale.
            cross_episode_only: Whether similarity edges must cross episodes.
            bidirectional_temporal_edges: Whether temporal edges are bidirectional.
            self_loops: Whether to add unit self-loop edges.
            include_temporal_edges: Ablation switch for temporal edges.
            include_similarity_edges: Ablation switch for similarity edges.
            validation_fraction: Fraction of nodes used for validation.
            split_seed: Deterministic node split seed.
            neighbor_chunk_size: Maximum cdist query chunk size.
        """
        # Setups
        self.knn_k = int(knn_k)
        self.similarity_weight = float(similarity_weight)
        self.cross_episode_only = bool(cross_episode_only)

        # Parameters
        self.bidirectional_temporal_edges = bool(bidirectional_temporal_edges)
        self.self_loops = bool(self_loops)
        self.include_temporal_edges = bool(include_temporal_edges)
        self.include_similarity_edges = bool(include_similarity_edges)
        self.validation_fraction = float(validation_fraction)
        self.split_seed = int(split_seed)

        # Components
        self.neighbor_index = NeighborIndex(neighbor_chunk_size)

    def build(
        self,
        trajectories: Sequence[Trajectory],
        normalized_observations: torch.Tensor,
        metric_encoder: nn.Module,
    ) -> GraphBatch:
        """
        Construct a deterministic graph for one potential update.
        Args:
            trajectories: Complete trajectories with normalized return labels.
            normalized_observations: Concatenated normalized trajectory observations.
            metric_encoder: Frozen state encoder used for similarity search.
        Returns:
            Weighted graph batch and structural metrics.
        """
        if len(trajectories) == 0:
            raise ValueError("At least one complete trajectory is required to build a graph.")
        if any(trajectory.normalized_returns is None for trajectory in trajectories):
            raise ValueError("Every trajectory must have normalized return labels before graph construction.")
        node_count = sum(len(trajectory) for trajectory in trajectories)
        if normalized_observations.shape[0] != node_count:
            raise ValueError("Normalized observation count does not match trajectory nodes.")
        episode_ids = torch.cat(
            [torch.full((len(trajectory),), trajectory.episode_id, dtype=torch.long) for trajectory in trajectories]
        )
        step_ids = torch.cat([torch.arange(len(trajectory), dtype=torch.long) for trajectory in trajectories])
        labels = torch.as_tensor(
            np.concatenate([trajectory.normalized_returns for trajectory in trajectories]), dtype=torch.float32
        ).reshape(-1, 1)
        sources: List[int] = []
        targets: List[int] = []
        weights: List[float] = []
        edge_types: List[int] = []
        temporal_edge_count = 0
        similarity_edge_count = 0
        offset = 0
        if self.include_temporal_edges:
            for trajectory in trajectories:
                for step in range(len(trajectory) - 1):
                    sources.append(offset + step)
                    targets.append(offset + step + 1)
                    weights.append(1.0)
                    edge_types.append(0)
                    temporal_edge_count += 1
                    if self.bidirectional_temporal_edges:
                        sources.append(offset + step + 1)
                        targets.append(offset + step)
                        weights.append(1.0)
                        edge_types.append(0)
                        temporal_edge_count += 1
                offset += len(trajectory)

        bandwidth = 0.0
        mean_knn_distance = 0.0
        similarity_mean_weight = 0.0
        if self.include_similarity_edges and node_count > 1 and self.knn_k > 0:
            metric_encoder.eval()
            with torch.no_grad():
                embeddings = metric_encoder(normalized_observations)
            self.neighbor_index.build(embeddings)
            excluded = torch.eye(node_count, dtype=torch.bool, device=embeddings.device)
            if self.cross_episode_only:
                device_episode_ids = episode_ids.to(embeddings.device)
                excluded |= device_episode_ids[:, None].eq(device_episode_ids[None, :])
            neighbor_indices, squared_distances = self.neighbor_index.query(
                embeddings, self.knn_k, excluded_mask=excluded
            )
            valid = neighbor_indices.ge(0) & torch.isfinite(squared_distances)
            if valid.any():
                valid_distances = squared_distances[valid].sqrt()
                bandwidth_tensor = valid_distances.median().clamp_min(1e-6)
                bandwidth = float(bandwidth_tensor.item())
                mean_knn_distance = float(valid_distances.mean().item())
                similarity_weights = self.similarity_weight * torch.exp(
                    -squared_distances / (2.0 * bandwidth_tensor.pow(2))
                )
                for node_index in range(node_count):
                    for neighbor_slot in range(neighbor_indices.shape[1]):
                        neighbor = int(neighbor_indices[node_index, neighbor_slot].item())
                        if neighbor < 0:
                            continue
                        sources.append(neighbor)
                        targets.append(node_index)
                        weights.append(float(similarity_weights[node_index, neighbor_slot].item()))
                        edge_types.append(1)
                        similarity_edge_count += 1
                if similarity_edge_count:
                    similarity_mean_weight = float(np.mean(weights[-similarity_edge_count:]))

        if self.self_loops:
            for node_index in range(node_count):
                sources.append(node_index)
                targets.append(node_index)
                weights.append(1.0)
                edge_types.append(2)
        if not sources:
            raise ValueError("The graph has no edges; enable self-loops or at least one edge family.")
        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        edge_type = torch.tensor(edge_types, dtype=torch.long)
        train_mask, validation_mask = make_split_masks(node_count, self.validation_fraction, self.split_seed)
        degrees = torch.bincount(edge_index[1], minlength=node_count).to(torch.float32)
        components = self._connected_components(node_count, edge_index)
        cross_episode_edges = episode_ids[edge_index[0]].ne(episode_ids[edge_index[1]])
        metrics: Dict[str, float] = {
            "graph/node_count": float(node_count),
            "graph/temporal_edge_count": float(temporal_edge_count),
            "graph/similarity_edge_count": float(similarity_edge_count),
            "graph/mean_degree": float(degrees.mean().item()),
            "graph/max_degree": float(degrees.max().item()),
            "graph/mean_knn_distance": mean_knn_distance,
            "graph/gaussian_bandwidth": bandwidth,
            "graph/similarity_mean_weight": similarity_mean_weight,
            "graph/cross_episode_edge_fraction": float(cross_episode_edges.float().mean().item()),
            "graph/connected_components": float(components),
        }
        return GraphBatch(
            node_obs=normalized_observations.detach().cpu(),
            labels=labels,
            edge_index=edge_index,
            edge_weight=edge_weight,
            edge_type=edge_type,
            episode_ids=episode_ids,
            step_ids=step_ids,
            train_mask=train_mask,
            validation_mask=validation_mask,
            metrics=metrics,
        )

    @staticmethod
    def _connected_components(node_count: int, edge_index: torch.Tensor) -> int:
        """
        Count weakly connected graph components.
        Args:
            node_count: Number of graph nodes.
            edge_index: Directed graph edge indices.
        Returns:
            Number of weakly connected components.
        """
        parents = list(range(node_count))

        def find(node: int) -> int:
            """
            Find a union-find root with path compression.
            Args:
                node: Node identifier.
            Returns:
                Root node identifier.
            """
            while parents[node] != node:
                parents[node] = parents[parents[node]]
                node = parents[node]
            return node

        for source, target in edge_index.t().tolist():
            source_root = find(int(source))
            target_root = find(int(target))
            if source_root != target_root:
                parents[target_root] = source_root
        return len({find(node) for node in range(node_count)})
