# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : DQN.py
@Author       : Yunchar
@Description  : DQN and Double DQN baselines with uniform one-step replay.
@Reference    : Nature DQN; van Hasselt et al., 2016; CleanRL and Stable-Baselines3.
"""

import copy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from Data.Buffers import ReplayBuffer
from Data.Types import ChunkBatch
from Mods.QNetworks import QNetwork
from Utils.Util import soft_update


def bootstrap_values(online: torch.Tensor, target: torch.Tensor, double: bool) -> torch.Tensor:
    """DQN maximizes target values; Double DQN selects online and evaluates target."""
    if double:
        return target.gather(1, online.argmax(-1, keepdim=True)).squeeze(1)
    return target.max(-1).values


class DQN(object):
    """
    Discrete image-based Q learner shared by both baselines and UGR-DQN.
    Methods:
        1. __init__: Initialization.
        2. take_action: Select epsilon-greedy actions and exact behavior probabilities.
        3. update: Train on uniform one-step replay.
        4. _update_q: Train original and optional shaped heads with Huber losses.
        5. sync_target: Hard/soft synchronize target Q on environment-step intervals.
        6. checkpoint: Return network, optimizer, and update states.
        7. load_checkpoint: Restore learning state for evaluation or continuation.
    """

    def __init__(self, args: SimpleNamespace, frame_shape: tuple[int, ...], action_count: int,
                 device: torch.device) -> None:
        """
        Initialization.
        Args:
            args: Nested experiment configuration.
            frame_shape: Stored uint8 observation shape.
            action_count: Discrete action-space size.
            device: Available torch device.
        """
        # Setups
        self.args = args
        self.device = device
        self.method = args.alg_cfg.method_type
        self.dual_head = self.method == 'UGR-DQN'
        self.double = self.method != 'DQN'
        self.action_count = action_count
        self.rng = np.random.default_rng(args.exp_cfg.seed)

        # Parameters
        self.update_count = 0
        self.last_target_step = 0
        self.mixing = float(args.alg_cfg.mixing_lambda)
        if not 0 <= self.mixing <= 1 or not 0 < args.alg_cfg.gamma <= 1:
            raise ValueError('mixing_lambda must be in [0, 1] and gamma in (0, 1].')
        if args.alg_cfg.target_update_interval < 1 or not 0 < args.alg_cfg.target_tau <= 1:
            raise ValueError('Invalid target-Q synchronization settings.')

        # Components
        stack = args.env_cfg.stack_size if args.env_cfg.family == 'atari' else 1
        obs_shape = (stack, *frame_shape) if stack > 1 else frame_shape
        self.replay_buffer = ReplayBuffer(args.data_cfg.replay_capacity, frame_shape, stack, args.exp_cfg.seed)
        self.q_network = QNetwork(obs_shape, action_count, args.env_cfg.family, args.mod_cfg.feature_dim,
                                 self.dual_head, args.alg_cfg.shaped_gradient_scale).to(device)
        self.target_q_network = copy.deepcopy(self.q_network).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=args.alg_cfg.lr, eps=1e-5)

    @torch.no_grad()
    def take_action(self, obs: np.ndarray, epsilon: float = 0.0) -> tuple[int, float]:
        """Return the action and its full epsilon-greedy marginal probability."""
        tensor = torch.as_tensor(obs, dtype=torch.uint8, device=self.device).unsqueeze(0)
        original, shaped = self.q_network(tensor)
        combined = original if shaped is None else self.mixing * original + (1.0 - self.mixing) * shaped
        greedy = int(combined.argmax(-1).item())
        action = int(self.rng.integers(self.action_count)) if epsilon > 0 and self.rng.random() < epsilon else greedy
        probability = epsilon / self.action_count + (1.0 - epsilon) * float(action == greedy)
        return action, probability

    def update(self, env_step: int) -> dict[str, float]:
        """Sample one-step uniform transitions, independently of the UGR chunk sampler."""
        try:
            batch = self.replay_buffer.sample_chunks(self.args.alg_cfg.batch_size, 1, 1,
                                                    self.args.alg_cfg.gamma, self.device)
        except ValueError:
            return {'train/replay_not_ready': 1.0}
        return self._update_q(batch, batch.rewards_raw)

    def _update_q(self, batch: ChunkBatch, shaped_rewards: torch.Tensor) -> dict[str, float]:
        """Build detached one-step targets and clip joint encoder/head gradients."""
        cfg = self.args.alg_cfg
        with torch.no_grad():
            online_next = self.q_network(batch.observations[batch.targets])
            target_next = self.target_q_network(batch.observations[batch.targets])
            discount = cfg.gamma * (1.0 - batch.terminated)
            original_target = batch.rewards_raw + discount * bootstrap_values(online_next[0], target_next[0], self.double)
            shaped_target = None
            if self.dual_head:
                shaped_target = shaped_rewards + discount * bootstrap_values(online_next[1], target_next[1], True)
        original, shaped = self.q_network(batch.observations[batch.sources])
        chosen_original = original.gather(1, batch.actions[:, None]).squeeze(1)
        original_loss = F.smooth_l1_loss(chosen_original, original_target)
        shaped_loss = torch.zeros((), device=self.device)
        if self.dual_head:
            chosen_shaped = shaped.gather(1, batch.actions[:, None]).squeeze(1)
            shaped_loss = F.smooth_l1_loss(chosen_shaped, shaped_target)
        loss = original_loss + shaped_loss
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite Q loss.')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), cfg.max_grad_norm,
                                                     error_if_nonfinite=True)
        self.optimizer.step()
        self.update_count += 1
        return {'train/original_loss': float(original_loss.item()),
                'train/shaped_loss': float(shaped_loss.item()), 'train/gradient_norm': float(gradient_norm.item()),
                'train/q_mean': float(chosen_original.detach().mean().item()),
                'train/raw_reward_mean': float(batch.rewards_raw.mean().item()),
                'train/shaped_reward_mean': float(shaped_rewards.mean().item()),
                'train/q_updates': float(self.update_count)}

    def sync_target(self, env_step: int) -> None:
        """Synchronize target Q on environment-step intervals for every method."""
        if env_step - self.last_target_step >= self.args.alg_cfg.target_update_interval:
            soft_update(self.target_q_network, self.q_network, self.args.alg_cfg.target_tau)
            self.last_target_step = env_step

    def checkpoint(self) -> dict[str, object]:
        """Export trainable and target weights without the large replay arrays."""
        return {'method': self.method, 'q_network': self.q_network.state_dict(),
                'target_q_network': self.target_q_network.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'update_count': self.update_count, 'last_target_step': self.last_target_step}

    def load_checkpoint(self, state: dict[str, object]) -> None:
        """Restore network and optimizer states; replay is intentionally not checkpointed."""
        if state['method'] != self.method:
            raise ValueError('Checkpoint algorithm does not match the configuration.')
        self.q_network.load_state_dict(state['q_network'])
        self.target_q_network.load_state_dict(state['target_q_network'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.update_count = int(state['update_count'])
        self.last_target_step = int(state['last_target_step'])
