# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Buffers.py
@Author       : Yunchar
@Description  : Chronological uint8 replay with boundary-safe chunks and lazy frame stacks.
@Reference    : Off-Policy UGR-DQN; memory-efficient Atari replay.
"""

from typing import Sequence

import numpy as np
import torch

from Data.Types import ChunkBatch


class ReplayBuffer(object):
    """
    Single-frame circular replay; absolute IDs prevent crossing the write pointer.
    Methods:
        1. __init__: Initialization.
        2. __len__: Return replay size.
        3. add: Store an unshaped transition and its behavior probability.
        4. observation: Reconstruct an observation without crossing episode boundaries.
        5. sample_chunks: Sample contiguous subtrajectories and online n-step inputs.
        6. _next_observation: Recover the actual successor, including timeouts.
        7. _return_target: Accumulate raw rewards until n steps or a boundary.
        8. _valid_start: Check retained history and temporal continuity.
    """

    def __init__(self, capacity: int, frame_shape: Sequence[int], stack_size: int, seed: int) -> None:
        """
        Initialization.
        Args:
            capacity: Maximum number of transitions.
            frame_shape: One uint8 frame, or a CHW MiniGrid image.
            stack_size: Four for Atari; one for MiniGrid.
            seed: Replay sampler seed.
        """
        # Setups
        if capacity < stack_size + 2 or stack_size < 1:
            raise ValueError("Replay capacity must exceed stack history plus one transition.")
        self.capacity = int(capacity)
        self.stack_size = int(stack_size)
        self.rng = np.random.default_rng(seed)

        # Parameters
        self.total = 0
        self.episode = 0
        self.episode_step = 0
        self.total_nonzero_rewards = 0
        self.nonzero_rewards = 0

        # Components
        self.frames = np.empty((capacity, *frame_shape), dtype=np.uint8)
        self.ids = np.full(capacity, -1, dtype=np.int64)
        self.episodes = np.zeros(capacity, dtype=np.int64)
        self.steps = np.zeros(capacity, dtype=np.int64)
        self.env_steps = np.zeros(capacity, dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards_raw = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)
        self.truncated = np.zeros(capacity, dtype=np.bool_)
        self.behavior_probs = np.ones(capacity, dtype=np.float32)
        self.boundary_frames: dict[int, np.ndarray] = {}
        self.last_next: np.ndarray | None = None

    def __len__(self) -> int:
        """Return the number of retained transitions."""
        return min(self.total, self.capacity)

    def add(self, obs: np.ndarray, action: int, reward_raw: float, next_obs: np.ndarray,
            terminated: bool, truncated: bool, behavior_prob: float, env_step: int) -> None:
        """
        Store raw uint8 frames; keep successor exceptions only at episode boundaries.
        Args:
            obs: Current single frame.
            action: Discrete behavior action.
            reward_raw: Agent-visible environment reward, never shaped.
            next_obs: Actual successor before reset.
            terminated: True MDP terminal flag.
            truncated: External time-limit flag.
            behavior_prob: Full epsilon-greedy probability of the selected action.
            env_step: Collection step used for freshness weights.
        """
        if not 0.0 < behavior_prob <= 1.0:
            raise ValueError("Behavior probability must lie in (0, 1].")
        if obs.dtype != np.uint8 or next_obs.dtype != np.uint8:
            raise TypeError("Replay expects uint8 frames; normalize only inside the network.")
        index = self.total % self.capacity
        if self.ids[index] >= 0 and self.rewards_raw[index] != 0.0:
            self.nonzero_rewards -= 1
        if reward_raw != 0.0:
            self.total_nonzero_rewards += 1
            self.nonzero_rewards += 1
        self.boundary_frames.pop(int(self.ids[index]), None)
        self.ids[index] = self.total
        self.frames[index] = obs
        self.actions[index] = action
        self.rewards_raw[index] = reward_raw
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self.behavior_probs[index] = behavior_prob
        self.episodes[index] = self.episode
        self.steps[index] = self.episode_step
        self.env_steps[index] = env_step
        self.last_next = next_obs.copy()
        if terminated or truncated:
            self.boundary_frames[self.total] = next_obs.copy()
            self.episode += 1
            self.episode_step = 0
        else:
            self.episode_step += 1
        self.total += 1

    def observation(self, absolute_id: int) -> np.ndarray:
        """
        Reconstruct a retained observation, zero-padding only at real episode starts.
        Args:
            absolute_id: Monotonic transition ID, not a circular storage index.
        Returns:
            CHW MiniGrid image or stacked Atari grayscale frames.
        """
        index = absolute_id % self.capacity
        if self.ids[index] != absolute_id:
            raise ValueError("Requested observation has been overwritten or not collected.")
        if self.stack_size == 1:
            return self.frames[index].copy()
        frames = np.zeros((self.stack_size, *self.frames.shape[1:]), dtype=np.uint8)
        for offset in range(min(self.stack_size, int(self.steps[index]) + 1)):
            previous = absolute_id - offset
            previous_index = previous % self.capacity
            if self.ids[previous_index] != previous or self.episodes[previous_index] != self.episodes[index]:
                raise ValueError("Stack history has been overwritten.")
            frames[-1 - offset] = self.frames[previous_index]
        return frames

    def _next_observation(self, absolute_id: int) -> np.ndarray:
        """Recover a successor from adjacent storage or a boundary exception."""
        index = absolute_id % self.capacity
        if absolute_id in self.boundary_frames:
            frame = self.boundary_frames[absolute_id]
        elif absolute_id == self.total - 1:
            frame = self.last_next
        else:
            next_index = (absolute_id + 1) % self.capacity
            if self.ids[next_index] != absolute_id + 1:
                raise ValueError("Successor was overwritten.")
            frame = self.frames[next_index]
        if self.stack_size == 1:
            return frame.copy()
        return np.concatenate((self.observation(absolute_id)[1:], frame[None]), axis=0)

    def _valid_start(self, start: int, length: int) -> bool:
        """Reject overwritten histories and incomplete chunks; chunks may cross episode boundaries."""
        oldest = max(0, self.total - self.capacity)
        if start < oldest or start + length > self.total:
            return False
        index = start % self.capacity
        required_history = min(self.stack_size - 1, int(self.steps[index]))
        return start - required_history >= oldest

    def _return_target(self, start: int, n_step: int, gamma: float) -> tuple[float, float, np.ndarray]:
        """Build a raw n-step target, bootstrapping timeouts from the real final frame."""
        value = 0.0
        discount = 1.0
        last_id: int | None = None
        for offset in range(n_step):
            absolute_id = start + offset
            if absolute_id >= self.total:
                break
            index = absolute_id % self.capacity
            value += discount * float(self.rewards_raw[index])
            discount *= gamma
            last_id = absolute_id
            if self.terminated[index]:
                discount = 0.0
                break
            if self.truncated[index]:
                break
        next_obs = self.observation(start) if last_id is None else self._next_observation(last_id)
        return value, discount, next_obs

    def sample_chunks(self, count: int, length: int, n_step: int, gamma: float,
                      device: torch.device) -> ChunkBatch:
        """
        Sample K independent chunks with replacement, preserving reset boundaries and short episodes.
        Args:
            count: Number of chunks.
            length: Number of transitions in each chunk.
            n_step: Maximum raw-reward lookahead, which may extend past a chunk.
            gamma: Discount factor.
            device: Tensor destination.
        Returns:
            Aligned transitions, graph node metadata, and bootstrap targets.
        """
        if min(count, length, n_step) < 1:
            raise ValueError("Chunk count, length, and n_step must be positive.")
        oldest = max(0, self.total - self.capacity)
        latest = self.total - length
        if latest < oldest:
            raise ValueError("Replay does not yet contain a complete chunk.")
        starts = []
        for _ in range(max(1000, count * 100)):
            start = int(self.rng.integers(oldest, latest + 1))
            if self._valid_start(start, length):
                starts.append(start)
                if len(starts) == count:
                    break
        if len(starts) != count:
            raise ValueError("Not enough valid replay history for the requested chunk length.")
        observations, bootstraps, returns, discounts, labels, terminal_nodes = [], [], [], [], [], []
        sources, targets, actions, rewards, terminals, timeouts = [], [], [], [], [], []
        node_actions, probs, valid_actions, times, chunks, episodes = [], [], [], [], [], []
        segment_id = 0
        for start in starts:
            for offset in range(length):
                absolute_id = start + offset
                index = absolute_id % self.capacity
                obs = self.observation(absolute_id)
                src_node = len(observations)
                observations.append(obs)
                chunks.append(segment_id)
                episodes.append(int(self.episodes[index]))
                times.append(int(self.env_steps[index]))
                node_actions.append(int(self.actions[index]))
                probs.append(float(self.behavior_probs[index]))
                valid_actions.append(True)
                value, discount, bootstrap = self._return_target(absolute_id, n_step, gamma)
                returns.append(value)
                discounts.append(discount)
                bootstraps.append(bootstrap)
                labels.append(True)
                terminal_nodes.append(False)

                term = bool(self.terminated[index])
                trunc = bool(self.truncated[index])
                boundary = term or trunc
                if boundary:
                    next_obs = self._next_observation(absolute_id)
                    dst_node = len(observations)
                    observations.append(next_obs)
                    chunks.append(segment_id)
                    episodes.append(int(self.episodes[index]))
                    times.append(int(self.env_steps[index]) + 1)
                    node_actions.append(0)
                    probs.append(1.0)
                    valid_actions.append(False)
                    returns.append(0.0)
                    discounts.append(0.0)
                    bootstraps.append(next_obs)
                    labels.append(False)
                    terminal_nodes.append(term)
                    segment_id += 1
                elif offset < length - 1:
                    dst_node = src_node + 1
                else:
                    next_id = absolute_id + 1
                    next_obs = self._next_observation(absolute_id)
                    available = next_id < self.total
                    next_index = next_id % self.capacity
                    dst_node = len(observations)
                    observations.append(next_obs)
                    chunks.append(segment_id)
                    episodes.append(int(self.episodes[index]))
                    times.append(int(self.env_steps[index]) + 1)
                    node_actions.append(int(self.actions[next_index]) if available else 0)
                    probs.append(float(self.behavior_probs[next_index]) if available else 1.0)
                    valid_actions.append(available)
                    if available:
                        ep_value, ep_discount, ep_bootstrap = self._return_target(next_id, n_step, gamma)
                    else:
                        ep_value, ep_discount, ep_bootstrap = 0.0, 0.0, next_obs
                    returns.append(ep_value)
                    discounts.append(ep_discount)
                    bootstraps.append(ep_bootstrap)
                    labels.append(available)
                    terminal_nodes.append(False)

                sources.append(src_node)
                targets.append(dst_node)
                actions.append(int(self.actions[index]))
                rewards.append(float(self.rewards_raw[index]))
                terminals.append(term)
                timeouts.append(trunc)
            segment_id += 1
        def tensor(values: list, dtype: torch.dtype) -> torch.Tensor:
            """Copy sampled values into a device tensor."""
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)
        return ChunkBatch(
            observations=tensor(observations, torch.uint8), sources=tensor(sources, torch.long),
            targets=tensor(targets, torch.long), actions=tensor(actions, torch.long),
            rewards_raw=tensor(rewards, torch.float32), terminated=tensor(terminals, torch.float32),
            truncated=tensor(timeouts, torch.float32), node_actions=tensor(node_actions, torch.long),
            behavior_probs=tensor(probs, torch.float32), action_valid=tensor(valid_actions, torch.bool),
            env_steps=tensor(times, torch.long), chunk_ids=tensor(chunks, torch.long),
            episode_ids=tensor(episodes, torch.long), returns_raw=tensor(returns, torch.float32),
            bootstrap_discounts=tensor(discounts, torch.float32),
            bootstrap_observations=tensor(bootstraps, torch.uint8), label_mask=tensor(labels, torch.bool),
            terminal_nodes=tensor(terminal_nodes, torch.bool),
        )
