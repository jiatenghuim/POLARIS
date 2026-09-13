# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Buffers.py
@Author       : Yunchar
@Description  : Long-term transition replay and recent complete-trajectory storage.
@Reference    : None.
"""

from collections import deque
from typing import Deque, List, Optional, Sequence

import numpy as np
import torch

from Data.Types import ReplayBatch, Trajectory, Transition


class AgentReplayBuffer(object):
    """
    Fixed-capacity long-term replay buffer that stores agent-visible benchmark rewards only.
    Methods:
        1. __init__: Initialization.
        2. __len__: Return the number of stored transitions.
        3. add: Add one immutable transition.
        4. sample: Sample a uniformly random tensor batch.
        5. raw_reward_copy: Return a copy of the currently stored raw rewards.
    """

    def __init__(self, capacity: int, obs_shape: Sequence[int], action_shape: Sequence[int], seed: int) -> None:
        """
        Initialization.
        Args:
            capacity: Maximum number of stored transitions.
            obs_shape: Observation tensor shape.
            action_shape: Action tensor shape.
            seed: Independent replay sampling seed.
        """
        # Setups
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)

        # Parameters
        self.position = 0
        self.size = 0

        # Components
        self.observations = np.empty((self.capacity, *obs_shape), dtype=np.float32)
        self.actions = np.empty((self.capacity, *action_shape), dtype=np.float32)
        self.rewards_raw = np.empty((self.capacity, 1), dtype=np.float32)
        self.next_observations = np.empty((self.capacity, *obs_shape), dtype=np.float32)
        self.terminated = np.empty((self.capacity, 1), dtype=np.float32)
        self.truncated = np.empty((self.capacity, 1), dtype=np.float32)
        self.behavior_log_probs = np.empty((self.capacity, 1), dtype=np.float32)
        self.policy_versions = np.empty((self.capacity, 1), dtype=np.int64)
        self.episode_ids = np.empty((self.capacity, 1), dtype=np.int64)
        self.step_ids = np.empty((self.capacity, 1), dtype=np.int64)

    def __len__(self) -> int:
        """
        Return the number of stored transitions.
        """
        return self.size

    def add(self, transition: Transition) -> None:
        """
        Add one immutable transition.
        Args:
            transition: Environment transition containing the agent-visible reward.
        """
        index = self.position
        self.observations[index] = np.asarray(transition.obs, dtype=np.float32)
        self.actions[index] = np.asarray(transition.action, dtype=np.float32)
        self.rewards_raw[index, 0] = float(transition.reward_raw)
        self.next_observations[index] = np.asarray(transition.next_obs, dtype=np.float32)
        self.terminated[index, 0] = float(transition.terminated)
        self.truncated[index, 0] = float(transition.truncated)
        self.behavior_log_probs[index, 0] = float(transition.behavior_log_prob)
        self.policy_versions[index, 0] = int(transition.policy_version)
        self.episode_ids[index, 0] = int(transition.episode_id)
        self.step_ids[index, 0] = int(transition.step_id)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> ReplayBatch:
        """
        Sample a uniformly random tensor batch.
        Args:
            batch_size: Number of transitions to sample.
            device: Target PyTorch device.
        Returns:
            Replay batch containing copies of sampled data.
        """
        if self.size < batch_size:
            raise ValueError(f"Replay size {self.size} is smaller than batch size {batch_size}.")
        indices = self.rng.integers(0, self.size, size=batch_size)

        def tensor(values: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            """
            Copy selected NumPy rows into a device tensor.
            Args:
                values: Replay storage array.
                dtype: Target tensor dtype.
            Returns:
                Selected device tensor.
            """
            return torch.as_tensor(values[indices].copy(), dtype=dtype, device=device)

        return ReplayBatch(
            obs=tensor(self.observations),
            actions=tensor(self.actions),
            rewards_raw=tensor(self.rewards_raw),
            next_obs=tensor(self.next_observations),
            terminated=tensor(self.terminated),
            truncated=tensor(self.truncated),
            behavior_log_probs=tensor(self.behavior_log_probs),
            policy_versions=tensor(self.policy_versions, torch.long),
            episode_ids=tensor(self.episode_ids, torch.long),
            step_ids=tensor(self.step_ids, torch.long),
        )

    def raw_reward_copy(self) -> np.ndarray:
        """
        Return a copy of the currently stored raw rewards.
        Returns:
            One-dimensional raw reward array.
        """
        return self.rewards_raw[: self.size, 0].copy()


class RecentTrajectoryWindow(object):
    """
    Bounded near-on-policy window containing complete episodes only.
    Methods:
        1. __init__: Initialization.
        2. __len__: Return the number of complete trajectories.
        3. transition_count: Return the number of stored complete transitions.
        4. add: Append a transition to the active episode.
        5. finalize_episode: Atomically finalize and store the active episode.
        6. prune: Remove old complete episodes without slicing trajectories.
        7. get_valid_trajectories: Return complete trajectories satisfying age constraints.
        8. clear_active_episode: Discard an unfinished active episode.
        9. _enforce_capacity: Evict oldest complete episodes until both capacity limits hold.
    """

    def __init__(
        self,
        max_episodes: int,
        max_transitions: int,
        max_env_step_age: int,
        max_policy_version_lag: int,
    ) -> None:
        """
        Initialization.
        Args:
            max_episodes: Maximum number of complete episodes.
            max_transitions: Maximum total complete transitions.
            max_env_step_age: Maximum age of the latest trajectory step.
            max_policy_version_lag: Maximum lag of a trajectory policy version.
        """
        # Setups
        self.max_episodes = int(max_episodes)
        self.max_transitions = int(max_transitions)

        # Parameters
        self.max_env_step_age = int(max_env_step_age)
        self.max_policy_version_lag = int(max_policy_version_lag)

        # Components
        self.trajectories: Deque[Trajectory] = deque()
        self.active_transitions: List[Transition] = []

    def __len__(self) -> int:
        """
        Return the number of complete trajectories.
        """
        return len(self.trajectories)

    @property
    def transition_count(self) -> int:
        """
        Return the number of stored complete transitions.
        """
        return sum(len(trajectory) for trajectory in self.trajectories)

    def add(self, transition: Transition) -> None:
        """
        Append a transition to the active episode.
        Args:
            transition: Time-ordered transition for the current episode.
        """
        if self.active_transitions:
            previous = self.active_transitions[-1]
            if transition.episode_id != previous.episode_id or transition.step_id != previous.step_id + 1:
                raise ValueError("Active episode transitions must be contiguous and share an episode ID.")
        elif transition.step_id != 0:
            raise ValueError("A new active episode must start at step_id=0.")
        self.active_transitions.append(transition)

    def finalize_episode(self) -> Trajectory:
        """
        Atomically finalize and store the active episode.
        Returns:
            Newly finalized complete trajectory.
        """
        if not self.active_transitions:
            raise ValueError("Cannot finalize an empty episode.")
        final_transition = self.active_transitions[-1]
        if not (final_transition.terminated or final_transition.truncated):
            raise ValueError("Only terminated or truncated episodes can be finalized.")
        transitions = tuple(self.active_transitions)
        trajectory = Trajectory(
            episode_id=transitions[0].episode_id,
            observations=np.stack([item.obs for item in transitions]).astype(np.float32),
            actions=np.stack([item.action for item in transitions]).astype(np.float32),
            rewards_raw=np.asarray([item.reward_raw for item in transitions], dtype=np.float32),
            next_observations=np.stack([item.next_obs for item in transitions]).astype(np.float32),
            terminated=np.asarray([item.terminated for item in transitions], dtype=np.bool_),
            truncated=np.asarray([item.truncated for item in transitions], dtype=np.bool_),
            behavior_log_probs=np.asarray([item.behavior_log_prob for item in transitions], dtype=np.float32),
            policy_versions=np.asarray([item.policy_version for item in transitions], dtype=np.int64),
            env_steps=np.asarray([item.env_step for item in transitions], dtype=np.int64),
        )
        self.trajectories.append(trajectory)
        self.active_transitions.clear()
        self._enforce_capacity()
        return trajectory

    def prune(self, current_env_step: int, current_policy_version: int) -> None:
        """
        Remove old complete episodes without slicing trajectories.
        Args:
            current_env_step: Current global environment step.
            current_policy_version: Current behavior policy version.
        """
        while self.trajectories:
            oldest = self.trajectories[0]
            env_age = current_env_step - int(oldest.env_steps[-1])
            version_lag = current_policy_version - int(oldest.policy_versions.max())
            if env_age <= self.max_env_step_age and version_lag <= self.max_policy_version_lag:
                break
            self.trajectories.popleft()
        self._enforce_capacity()

    def get_valid_trajectories(self, current_env_step: int, current_policy_version: int) -> List[Trajectory]:
        """
        Return complete trajectories satisfying age constraints.
        Args:
            current_env_step: Current global environment step.
            current_policy_version: Current behavior policy version.
        Returns:
            Shallow list of complete trajectories in time order.
        """
        self.prune(current_env_step, current_policy_version)
        return list(self.trajectories)

    def clear_active_episode(self) -> None:
        """
        Discard an unfinished active episode.
        """
        self.active_transitions.clear()

    def _enforce_capacity(self) -> None:
        """
        Evict oldest complete episodes until both capacity limits hold.
        """
        while len(self.trajectories) > self.max_episodes or self.transition_count > self.max_transitions:
            self.trajectories.popleft()
