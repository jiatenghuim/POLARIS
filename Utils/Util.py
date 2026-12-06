# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Util.py
@Author       : Yunchar
@Description  : Configuration inheritance, reproducibility, and target updates.
@Reference    : None.
"""

import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml


def dictionary_to_namespace(value: Any) -> Any:
    """Recursively expose dictionary keys as configuration attributes."""
    if isinstance(value, dict):
        return SimpleNamespace(**{key: dictionary_to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [dictionary_to_namespace(item) for item in value]
    return value


def namespace_to_dictionary(value: Any) -> Any:
    """Convert a nested configuration into JSON/YAML serializable dictionaries."""
    if isinstance(value, SimpleNamespace):
        return {key: namespace_to_dictionary(item) for key, item in vars(value).items()}
    if isinstance(value, list):
        return [namespace_to_dictionary(item) for item in value]
    return value


def load_config(config_path: str) -> SimpleNamespace:
    """
    Load YAML, recursively merging optional base configurations relative to each file.
    Args:
        config_path: Experiment YAML path.
    Returns:
        Fully resolved nested namespace, including its source path.
    """
    def merge(base: dict, override: dict) -> dict:
        """Recursively replace only specified keys."""
        result = dict(base)
        for key, value in override.items():
            result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
        return result
    def read(path: Path, visited: set[Path]) -> dict:
        """Resolve relative base files and reject cyclic inheritance."""
        if path in visited:
            raise ValueError(f'Cyclic configuration inheritance: {path}')
        with path.open(encoding='utf-8') as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError('The root YAML value must be a mapping.')
        base = config.pop('base', None)
        if base is not None:
            config = merge(read((path.parent / base).resolve(), visited | {path}), config)
        return config
    path = Path(config_path).expanduser().resolve()
    config = dictionary_to_namespace(read(path, set()))
    config.config_path = str(path)
    return config


def prepare_torch() -> None:
    """Load Triton's native extension before CUDA initialization in the existing durnd environment."""
    if torch.version.cuda is not None and importlib.util.find_spec('triton') is not None:
        import triton  # noqa: F401


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed collection and learning; request deterministic cuDNN kernels."""
    prepare_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def resolve_device(device_name: str) -> torch.device:
    """Resolve auto devices and fail explicitly if an explicitly requested GPU is unavailable."""
    if device_name == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was explicitly requested but is unavailable.')
    return device


def soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    """Interpolate parameters and copy buffers without building autograd graphs."""
    with torch.no_grad():
        for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
            target_parameter.lerp_(source_parameter, tau)
        for target_buffer, source_buffer in zip(target.buffers(), source.buffers()):
            target_buffer.copy_(source_buffer)
