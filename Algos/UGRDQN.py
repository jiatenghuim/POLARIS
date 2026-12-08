# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : UGRDQN.py
@Author       : Yunchar
@Description  : Off-policy chunk-graph Beta shaping with dual-head Double DQN.
@Reference    : UGR, Sections III and V; user's Off-Policy UGR-DQN design.
"""

import copy
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from Algos.DQN import DQN, bootstrap_values
from Algos.Graph import GraphBuilder
from Data.Types import ChunkBatch, PotentialPrediction
from Mods.Potentials import BetaUGR
from Utils.Util import soft_update


class ReturnNormalizer(object):
    """
    Smooth global return quantiles with a guarded degenerate-range cold start.
    Methods:
        1. __init__: Initialization.
        2. update: Update finite quantiles and normalize without batchwise scale resets.
    """

    def __init__(self, config: SimpleNamespace) -> None:
        """Store clipping and exponential moving quantile settings."""
        self.config = config
        self.lower: float | None = None
        self.upper: float | None = None
        if not 0 <= config.ema_decay < 1 or not 0 < config.epsilon < 0.5:
            raise ValueError('Invalid return normalizer decay or label clipping.')
        if not 0 <= config.lower_quantile < config.upper_quantile <= 1 or config.min_range <= 0:
            raise ValueError('Invalid return quantiles or minimum range.')

    def update(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
        """Return clipped normalized labels, or None for an uninformative range."""
        selected = values[mask].detach().float()
        if selected.numel() == 0 or not torch.isfinite(selected).all():
            return None
        lower, upper = torch.quantile(selected, torch.tensor(
            [self.config.lower_quantile, self.config.upper_quantile], device=selected.device)).tolist()
        decay = self.config.ema_decay
        self.lower = lower if self.lower is None else decay * self.lower + (1 - decay) * lower
        self.upper = upper if self.upper is None else decay * self.upper + (1 - decay) * upper
        if self.upper - self.lower < self.config.min_range:
            return None
        return ((values - self.lower) / (self.upper - self.lower)).clamp(
            self.config.epsilon, 1.0 - self.config.epsilon)


def beta_loss(prediction: PotentialPrediction, labels: torch.Tensor,
              mask: torch.Tensor, kl_weight: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Regularize the Beta log score toward Beta(1, 1); labels must be interior."""
    distribution = Beta(prediction.alpha[mask], prediction.beta[mask])
    nll = -distribution.log_prob(labels[mask]).mean()
    prior = Beta(torch.ones_like(distribution.concentration1), torch.ones_like(distribution.concentration0))
    divergence = kl_divergence(distribution, prior).mean()
    return nll + kl_weight * divergence, nll, divergence


@torch.no_grad()
def shaping_rewards(batch: ChunkBatch, prediction: PotentialPrediction, gamma: float,
                    scale: float, mode: str, optimism: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Use one graph prediction and one draw per node for both transition endpoints."""
    if mode == 'optimistic':
        potential = prediction.mean + optimism * prediction.variance.sqrt()
    elif mode == 'thompson':
        potential = Beta(prediction.alpha, prediction.beta).sample().clamp(1e-3, 1 - 1e-3)
    elif mode == 'mean':
        potential = prediction.mean
    else:
        raise ValueError(f'Unknown potential mode: {mode}')
    difference = gamma * (1.0 - batch.terminated) * potential[batch.targets] - potential[batch.sources]
    return batch.rewards_raw + scale * difference, difference


class UGRDQN(DQN):
    """
    Joint raw/shaped Double-DQN learning with detached target graph potentials.
    Methods:
        1. __init__: Initialization.
        2. update: Train BetaUGR periodically and dynamically relabel replay samples.
        3. _optimality_targets: Construct online n-step original-reward Double-DQN labels.
        4. checkpoint: Export all Q, Beta, and normalizer states.
        5. load_checkpoint: Restore a saved UGR model.
    """

    def __init__(self, args: SimpleNamespace, frame_shape: tuple[int, ...], action_count: int,
                 device: torch.device) -> None:
        """Initialize dual Q heads, online/target BetaUGR, and moving return statistics."""
        super().__init__(args, frame_shape, action_count, device)
        cfg = args.alg_cfg
        if cfg.beta.update_interval < 1 or not 0 < cfg.beta.target_tau <= 1 or cfg.beta.kl_weight < 0:
            raise ValueError('Invalid Beta update settings.')
        if cfg.shaping_scale < 0 or cfg.optimism < 0:
            raise ValueError('Potential scale and optimism must be nonnegative.')
        self.beta_network = BetaUGR(args.mod_cfg.feature_dim, tuple(args.mod_cfg.graph_hidden_dims)).to(device)
        self.target_beta_network = copy.deepcopy(self.beta_network).eval().requires_grad_(False)
        self.beta_optimizer = torch.optim.Adam(self.beta_network.parameters(), lr=cfg.beta.lr)
        self.graph_builder = GraphBuilder(cfg.graph)
        self.return_normalizer = ReturnNormalizer(cfg.return_normalizer)
        self.beta_updates = 0
        self.reward_observed = False

    @torch.no_grad()
    def _optimality_targets(self, batch: ChunkBatch) -> torch.Tensor:
        """Bootstrap original Q only; intermediate replay actions make n>1 approximate off-policy."""
        online, _ = self.q_network(batch.bootstrap_observations)
        target, _ = self.target_q_network(batch.bootstrap_observations)
        return batch.returns_raw + batch.bootstrap_discounts * bootstrap_values(online, target, True)

    def update(self, env_step: int) -> dict[str, float]:
        """Build one aligned graph, isolate Beta gradients, and train both Q heads."""
        cfg = self.args.alg_cfg
        try:
            batch = self.replay_buffer.sample_chunks(cfg.chunk_count, cfg.chunk_len, cfg.n_step,
                                                    cfg.gamma, self.device)
        except ValueError:
            return {'train/replay_not_ready': 1.0, 'beta/update_skipped': 1.0,
                    'beta/skip_reason_code': 4.0}
        with torch.no_grad():
            features = self.target_q_network.encode(batch.observations).detach()
            online_original = None
            if cfg.graph.weight_mode in {'importance', 'both'}:
                online_original, _ = self.q_network(batch.observations)
            features, adjacency, metrics = self.graph_builder.build(
                batch, features, online_original, env_step, len(self.replay_buffer))
        # Observe collection globally: a rare reward need not be in this sampled chunk.
        self.reward_observed |= self.replay_buffer.total_nonzero_rewards > 0
        waiting_for_reward = cfg.beta.require_observed_reward and not self.reward_observed
        metrics['beta/update_skipped'] = 1.0
        beta_updated = False
        scheduled = self.update_count % cfg.beta.update_interval == 0
        metrics['beta/skip_reason_code'] = 2.0 if waiting_for_reward else 1.0
        if scheduled and not waiting_for_reward:
            with torch.no_grad():
                targets = self._optimality_targets(batch)
                labels = self.return_normalizer.update(targets, batch.label_mask)
            metrics['beta/skip_reason_code'] = 3.0
            if labels is not None:
                prediction = self.beta_network(features, adjacency)
                loss, nll, divergence = beta_loss(prediction, labels, batch.label_mask, cfg.beta.kl_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite Beta NLL/KL loss.')
                self.beta_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.beta_network.parameters(), cfg.max_grad_norm,
                                               error_if_nonfinite=True)
                self.beta_optimizer.step()
                self.beta_optimizer.zero_grad(set_to_none=True)
                self.beta_updates += 1
                beta_updated = True
                metrics.update({'beta/loss': float(loss.item()), 'beta/nll': float(nll.item()),
                                'beta/kl': float(divergence.item()), 'beta/update_skipped': 0.0,
                                'beta/skip_reason_code': 0.0,
                                'beta/normalizer_lower': self.return_normalizer.lower,
                                'beta/normalizer_upper': self.return_normalizer.upper})
        with torch.no_grad():
            # Exact uniform prior until the first informative Beta update.
            if self.beta_updates == 0:
                ones = torch.ones(features.shape[0], device=self.device)
                prediction = PotentialPrediction(ones, ones, ones * 0.5, ones / 12.0)
            else:
                prediction = self.target_beta_network(features, adjacency)
            rewards, difference = shaping_rewards(batch, prediction, cfg.gamma, cfg.shaping_scale,
                                                  cfg.potential_mode, cfg.optimism)
        metrics.update(self._update_q(batch, rewards))
        if beta_updated:
            soft_update(self.target_beta_network, self.beta_network, cfg.beta.target_tau)
        metrics.update({'beta/updates': float(self.beta_updates),
                        'beta/reward_observed': float(self.reward_observed),
                        'beta/waiting_for_reward': float(waiting_for_reward),
                        'beta/mean_concentration': float((prediction.alpha + prediction.beta).mean().item()),
                        'train/shaping_term_mean': float(difference.mean().item()),
                        'train/shaping_term_std': float(difference.std(unbiased=False).item())})
        return metrics

    def checkpoint(self) -> dict[str, object]:
        """Export original/shaped values, target potentials, and moving quantiles."""
        state = super().checkpoint()
        state.update({'beta_network': self.beta_network.state_dict(),
                      'target_beta_network': self.target_beta_network.state_dict(),
                      'beta_optimizer': self.beta_optimizer.state_dict(), 'beta_updates': self.beta_updates,
                      'return_lower': self.return_normalizer.lower, 'return_upper': self.return_normalizer.upper,
                      'reward_observed': self.reward_observed})
        return state

    def load_checkpoint(self, state: dict[str, object]) -> None:
        """Restore all learned components for identical greedy decisions."""
        super().load_checkpoint(state)
        self.beta_network.load_state_dict(state['beta_network'])
        self.target_beta_network.load_state_dict(state['target_beta_network'])
        self.beta_optimizer.load_state_dict(state['beta_optimizer'])
        self.beta_updates = int(state['beta_updates'])
        self.return_normalizer.lower = state['return_lower']
        self.return_normalizer.upper = state['return_upper']
        self.reward_observed = bool(state['reward_observed'])
