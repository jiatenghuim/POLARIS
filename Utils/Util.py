# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Util.py
@Author       : Yunchar
@Description  : Configuration, reproducibility, statistics, and tensor helpers.
@Reference    : None.
"""

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml


def dictionary_to_namespace(value: Any) -> Any:
    """
    Recursively convert dictionaries to attribute namespaces.
    Args:
        value: Arbitrary nested configuration value.
    Returns:
        Namespace-converted value.
    """
    if isinstance(value, Mapping):
        return SimpleNamespace(**{key: dictionary_to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [dictionary_to_namespace(item) for item in value]
    return value


def load_config(config_path: str) -> SimpleNamespace:
    """
    Load a YAML experiment configuration.
    Args:
        config_path: YAML file path.
    Returns:
        Nested attribute namespace aligned with YAML fields.
    """
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError("The root YAML value must be a mapping.")
    config = dictionary_to_namespace(payload)
    config.config_path = str(path)
    return config


def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set Python, NumPy, and PyTorch random seeds.
    Args:
        seed: Random seed.
        deterministic: Whether to request deterministic PyTorch kernels.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(device_name: str) -> torch.device:
    """
    Resolve a configured device with safe CUDA fallback.
    Args:
        device_name: Device string such as auto, cuda, cuda:0, or cpu.
    Returns:
        Available PyTorch device.
    """
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def discounted_return(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """
    Compute discounted returns with float64 reverse accumulation.
    Args:
        rewards: Time-ordered raw rewards.
        gamma: Discount factor.
    Returns:
        Float32 discounted return for every time step.
    """
    returns = np.zeros_like(rewards, dtype=np.float64)
    running = 0.0
    for index in reversed(range(len(rewards))):
        running = float(rewards[index]) + gamma * running
        returns[index] = running
    return returns.astype(np.float32)


def hard_update(target: torch.nn.Module, source: torch.nn.Module) -> None:
    """
    Copy all source parameters and buffers into a target module.
    Args:
        target: Target module.
        source: Source module.
    """
    target.load_state_dict(source.state_dict())


def soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    """
    Apply a Polyak update to module parameters and copy buffers.
    Args:
        target: Target module.
        source: Source module.
        tau: Source interpolation coefficient.
    """
    with torch.no_grad():
        for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
            target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)
        for target_buffer, source_buffer in zip(target.buffers(), source.buffers()):
            target_buffer.copy_(source_buffer)


def rankdata(values: np.ndarray) -> np.ndarray:
    """
    Compute average ranks with deterministic tie handling.
    Args:
        values: One-dimensional values.
    Returns:
        Float64 average ranks.
    """
    values = np.asarray(values).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """
    Compute Spearman rank correlation without SciPy.
    Args:
        left: First one-dimensional sample.
        right: Second one-dimensional sample.
    Returns:
        Rank correlation, or zero for a constant or undersized sample.
    """
    if np.asarray(left).size < 2 or np.asarray(right).size < 2:
        return 0.0
    left_rank = rankdata(np.asarray(left))
    right_rank = rankdata(np.asarray(right))
    if left_rank.std() < 1e-12 or right_rank.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def make_split_masks(
    count: int,
    validation_fraction: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create deterministic complementary node train and validation masks.
    Args:
        count: Number of nodes.
        validation_fraction: Fraction assigned to validation.
        seed: Split seed.
    Returns:
        Boolean train and validation masks.
    """
    if count < 2:
        raise ValueError("At least two nodes are required for a train-validation split.")
    validation_count = min(count - 1, max(1, int(round(count * validation_fraction))))
    permutation = np.random.default_rng(seed).permutation(count)
    validation_indices = permutation[:validation_count]
    validation_mask = torch.zeros(count, dtype=torch.bool)
    validation_mask[torch.as_tensor(validation_indices, dtype=torch.long)] = True
    return ~validation_mask, validation_mask


def flatten_observation(observation: np.ndarray) -> np.ndarray:
    """
    Convert an observation into a contiguous one-dimensional float32 vector.
    Args:
        observation: Environment observation.
    Returns:
        Flattened observation.
    """
    return np.asarray(observation, dtype=np.float32).reshape(-1)

