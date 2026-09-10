# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : SAC.py
@Author       : Yunchar
@Description  : Continuous-control Soft Actor-Critic with dynamic potential reward relabeling.
@Reference    : Soft Actor-Critic Algorithms and Applications.
"""

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from Data.Types import PotentialPrediction, ReplayBatch
from Mods.Actors import GaussianActor
from Mods.Critics import TwinQCritic
from Utils.Util import hard_update, soft_update


PotentialEvaluator = Callable[[torch.Tensor], PotentialPrediction]


def relabel_rewards(
    batch: ReplayBatch,
    gamma: float,
    shaping_scale: float,
    potential_evaluator: Optional[PotentialEvaluator],
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Dynamically relabel sampled raw rewards with one frozen potential version.
    Args:
        batch: Replay batch containing immutable raw rewards.
        gamma: Discount factor.
        shaping_scale: Potential shaping coefficient.
        potential_evaluator: Frozen or step-stable state-only potential evaluator.
    Returns:
        Training reward, unscaled potential difference, and potential version.
    """
    if potential_evaluator is None or shaping_scale == 0.0:
        return batch.rewards_raw, torch.zeros_like(batch.rewards_raw), 0
    with torch.no_grad():
        current_prediction = potential_evaluator(batch.obs)
        next_prediction = potential_evaluator(batch.next_obs)
        if current_prediction.version != next_prediction.version:
            raise RuntimeError("Current and next states were evaluated by different potential versions.")
        nonterminal = 1.0 - batch.terminated
        shaping_term = gamma * nonterminal * next_prediction.mean - current_prediction.mean
        reward_shaped = batch.rewards_raw + shaping_scale * shaping_term
    return reward_shaped, shaping_term, current_prediction.version


class SAC(object):
    """
    Soft Actor-Critic agent with twin critics and automatic entropy temperature.
    Methods:
        1. __init__: Initialization.
        2. alpha: Return the positive entropy temperature.
        3. take_action: Sample a stochastic or deterministic environment action.
        4. update: Update critics, actor, entropy temperature, and target critics.
        5. state_dict: Return a checkpointable algorithm state.
        6. load_state_dict: Restore a checkpointable algorithm state.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        actor_hidden_dims: Sequence[int],
        critic_hidden_dims: Sequence[int],
        actor_lr: float,
        critic_lr: float,
        alpha_lr: float,
        gamma: float,
        tau: float,
        automatic_entropy_tuning: bool,
        initial_alpha: float,
        target_entropy: Optional[float],
        log_std_min: float,
        log_std_max: float,
        device: torch.device,
    ) -> None:
        """
        Initialization.
        Args:
            obs_dim: Flattened observation dimension.
            action_dim: Flattened action dimension.
            action_low: Per-dimension action lower bounds.
            action_high: Per-dimension action upper bounds.
            actor_hidden_dims: Actor hidden dimensions.
            critic_hidden_dims: Critic hidden dimensions.
            actor_lr: Actor learning rate.
            critic_lr: Critic learning rate.
            alpha_lr: Entropy temperature learning rate.
            gamma: Discount factor.
            tau: Target critic Polyak coefficient.
            automatic_entropy_tuning: Whether alpha is learned.
            initial_alpha: Initial entropy temperature.
            target_entropy: Desired entropy, or None for negative action dimension.
            log_std_min: Minimum policy log standard deviation.
            log_std_max: Maximum policy log standard deviation.
            device: Training device.
        """
        # Setups
        self.device = device
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.automatic_entropy_tuning = bool(automatic_entropy_tuning)
        self.target_entropy = -float(action_dim) if target_entropy is None else float(target_entropy)

        # Parameters
        self.update_count = 0

        # Components
        self.actor = GaussianActor(
            obs_dim,
            action_dim,
            actor_hidden_dims,
            action_low,
            action_high,
            log_std_min,
            log_std_max,
        ).to(device)
        self.critic = TwinQCritic(obs_dim, action_dim, critic_hidden_dims).to(device)
        self.target_critic = TwinQCritic(obs_dim, action_dim, critic_hidden_dims).to(device)
        hard_update(self.target_critic, self.critic)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.log_alpha = torch.tensor(
            np.log(initial_alpha), dtype=torch.float32, device=device, requires_grad=self.automatic_entropy_tuning
        )
        self.alpha_optimizer = (
            torch.optim.Adam([self.log_alpha], lr=alpha_lr) if self.automatic_entropy_tuning else None
        )

    @property
    def alpha(self) -> torch.Tensor:
        """
        Return the positive entropy temperature.
        """
        return self.log_alpha.exp()

    def take_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float]:
        """
        Sample a stochastic or deterministic environment action.
        Args:
            obs: Flattened observation.
            deterministic: Whether to use the policy mean.
        Returns:
            NumPy action and behavior log probability.
        """
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            action, log_probability = self.actor.sample(tensor, deterministic=deterministic)
        return action.cpu().numpy()[0], float(log_probability.item())

    def update(
        self,
        batch: ReplayBatch,
        shaping_scale: float,
        potential_evaluator: Optional[PotentialEvaluator],
    ) -> Dict[str, float]:
        """
        Update critics, actor, entropy temperature, and target critics.
        Args:
            batch: Uniform replay transition batch.
            shaping_scale: Effective potential shaping coefficient.
            potential_evaluator: Frozen or step-stable potential evaluator.
        Returns:
            SAC and reward-relabeling metrics.
        """
        reward_train, shaping_term, potential_version = relabel_rewards(
            batch, self.gamma, shaping_scale, potential_evaluator
        )
        with torch.no_grad():
            next_action, next_log_probability = self.actor.sample(batch.next_obs)
            target_q1, target_q2 = self.target_critic(batch.next_obs, next_action)
            target_q = torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_log_probability
            nonterminal = 1.0 - batch.terminated
            q_target = reward_train + self.gamma * nonterminal * target_q

        q1, q2 = self.critic(batch.obs, batch.actions)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)
        sampled_action, log_probability = self.actor.sample(batch.obs)
        policy_q1, policy_q2 = self.critic(batch.obs, sampled_action)
        actor_loss = (self.alpha.detach() * log_probability - torch.minimum(policy_q1, policy_q2)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)

        alpha_loss_value = 0.0
        if self.alpha_optimizer is not None:
            alpha_loss = -(self.log_alpha * (log_probability.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = float(alpha_loss.detach().item())

        soft_update(self.target_critic, self.critic, self.tau)
        self.update_count += 1
        return {
            "train/raw_reward_mean": float(batch.rewards_raw.mean().detach().item()),
            "train/shaped_reward_mean": float(reward_train.mean().detach().item()),
            "train/shaping_term_mean": float(shaping_term.mean().detach().item()),
            "train/shaping_term_std": float(shaping_term.std(unbiased=False).detach().item()),
            "train/critic_loss": float(critic_loss.detach().item()),
            "train/actor_loss": float(actor_loss.detach().item()),
            "train/alpha_loss": alpha_loss_value,
            "train/entropy": float((-log_probability).mean().detach().item()),
            "train/alpha": float(self.alpha.detach().item()),
            "train/q_mean": float(torch.minimum(q1, q2).mean().detach().item()),
            "train/q_target_mean": float(q_target.mean().detach().item()),
            "train/potential_version": float(potential_version),
        }

    def state_dict(self) -> Dict[str, object]:
        """
        Return a checkpointable algorithm state.
        Returns:
            Model, optimizer, entropy, and update states.
        """
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optimizer": None if self.alpha_optimizer is None else self.alpha_optimizer.state_dict(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """
        Restore a checkpointable algorithm state.
        Args:
            state: State returned by state_dict.
        """
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target_critic.load_state_dict(state["target_critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        if self.alpha_optimizer is not None and state["alpha_optimizer"] is not None:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self.update_count = int(state["update_count"])
