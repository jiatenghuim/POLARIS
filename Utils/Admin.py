# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Admin.py
@Author       : Yunchar
@Description  : Discrete-control training, greedy raw-score evaluation, and checkpoints.
@Reference    : Off-Policy UGR-DQN.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm.auto import tqdm

from Algos.DQN import DQN
from Algos.UGRDQN import UGRDQN
from Envs.Loader import make_env
from Envs.Wrappers import FrameHistory
from Utils.Recorder import Recorder
from Utils.Util import namespace_to_dictionary, resolve_device, set_seed


class Administrator(object):
    """
    Single-environment runner with identical data and evaluation conventions for all methods.
    Methods:
        1. __init__: Initialization.
        2. run: Collect, update, evaluate, and save models.
        3. evaluate: Evaluate the greedy mixed Q policy on raw environment rewards.
        4. _save_checkpoint: Save weights, optimizer states, and resolved configuration.
        5. close: Release environment and logging resources.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize seeded training/evaluation environments and the selected algorithm."""
        self.args = args
        set_seed(args.exp_cfg.seed, args.exp_cfg.deterministic_torch)
        torch.set_num_threads(args.exp_cfg.torch_threads)
        self.device = resolve_device(args.exp_cfg.device)
        if args.exp_cfg.total_env_steps < 1 or args.alg_cfg.train_frequency < 1:
            raise ValueError('Training duration and frequency must be positive.')
        if args.exp_cfg.evaluation.interval_env_steps < 1 or args.exp_cfg.evaluation.episodes < 1:
            raise ValueError('Evaluation interval and episode count must be positive.')
        if args.alg_cfg.method_type not in {'DQN', 'DoubleDQN', 'UGR-DQN'}:
            raise ValueError('Unknown method_type.')
        self.env = make_env(args.env_cfg, args.exp_cfg.seed)
        self.eval_env = make_env(args.env_cfg, args.exp_cfg.seed + 10000, evaluation=True)
        method = UGRDQN if args.alg_cfg.method_type == 'UGR-DQN' else DQN
        self.algorithm = method(args, self.env.observation_space.shape, self.env.action_space.n, self.device)
        self.stack_size = args.env_cfg.stack_size if args.env_cfg.family == 'atari' else 1
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        run_tag = getattr(args.exp_cfg, 'run_tag', None)
        tag_part = f'_{run_tag}' if run_tag else ''
        run_name = f'{args.env_cfg.env_id.replace("/", "-")}_{args.alg_cfg.method_type}{tag_part}_seed{args.exp_cfg.seed}_{timestamp}'
        result_root = Path(args.exp_cfg.result_dir)
        if not result_root.is_absolute():
            result_root = Path(__file__).resolve().parents[1] / result_root
        self.result_dir = result_root / run_name
        self.result_dir.mkdir(parents=True, exist_ok=True)
        config = namespace_to_dictionary(args)
        (self.result_dir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        environment = {'env_id': args.env_cfg.env_id,
                       'observation_shape': self.env.observation_space.shape,
                       'action_count': int(self.env.action_space.n),
                       'native_max_steps': getattr(self.env.unwrapped, 'max_steps', None),
                       'outer_max_steps': self.env.spec.max_episode_steps}
        for name in ('minNumRooms', 'maxNumRooms', 'maxRoomSize'):
            if hasattr(self.env.unwrapped, name):
                environment[name] = getattr(self.env.unwrapped, name)
        (self.result_dir / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
        self.recorder = Recorder(str(self.result_dir), args.log_cfg.use_swanlab, args.log_cfg.project,
                                 args.log_cfg.workspace, run_name, config)
        self.best_raw_return = -float('inf')
        print(f'Method: {args.alg_cfg.method_type}; device: {self.device}; results: {self.result_dir}', flush=True)
        if 'minNumRooms' in environment:
            print(f'MultiRoom: rooms={environment["minNumRooms"]}..{environment["maxNumRooms"]}, '
                  f'max_room_size={environment["maxRoomSize"]}, native_max_steps={environment["native_max_steps"]}', flush=True)

    def run(self) -> None:
        """Collect immutable raw rewards and dynamically compute shaping only after sampling."""
        cfg = self.args
        start_time = time.time()
        episode_return, episode_length, episode_count = 0.0, 0, 0
        pending_metrics = {}
        cold_start_reported = False
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            frame, _ = self.env.reset(seed=cfg.exp_cfg.seed)
            history = FrameHistory(self.stack_size)
            observation = history.reset(frame)
            with tqdm(total=cfg.exp_cfg.total_env_steps, unit='step', dynamic_ncols=True,
                      desc=f'{cfg.env_cfg.env_id} | {cfg.alg_cfg.method_type}',
                      disable=not cfg.log_cfg.use_tqdm, mininterval=1.0) as progress:
                for env_step in range(1, cfg.exp_cfg.total_env_steps + 1):
                    fraction = min(1.0, (env_step - 1) / max(1, cfg.alg_cfg.exploration_steps))
                    epsilon = cfg.alg_cfg.epsilon_start + fraction * (cfg.alg_cfg.epsilon_end - cfg.alg_cfg.epsilon_start)
                    if env_step <= cfg.alg_cfg.learning_starts:
                        epsilon = 1.0
                        action = int(self.env.action_space.sample())
                        probability = 1.0 / self.env.action_space.n
                    else:
                        action, probability = self.algorithm.take_action(observation, epsilon)
                    next_frame, reward, terminated, truncated, info = self.env.step(action)
                    self.algorithm.replay_buffer.add(frame, action, reward, next_frame, terminated, truncated,
                                                     probability, env_step)
                    episode_return += float(info.get('raw_reward', reward))
                    episode_length += 1
                    frame = next_frame
                    observation = history.append(frame)
                    metrics = {}
                    if env_step > cfg.alg_cfg.learning_starts and env_step % cfg.alg_cfg.train_frequency == 0:
                        metrics.update(self.algorithm.update(env_step))
                        if metrics.get('beta/waiting_for_reward') == 1.0 and not cold_start_reported:
                            tqdm.write('Beta cold start: no nonzero environment reward has been collected; '
                                       'keeping the uniform prior. Q learning continues. '
                                       'See beta/waiting_for_reward and train/nonzero_rewards_seen.')
                            cold_start_reported = True
                    self.algorithm.sync_target(env_step)
                    if terminated or truncated:
                        metrics.update({'train/raw_episodic_return': episode_return,
                                        'train/episode_length': float(episode_length),
                                        'train/episodes': float(episode_count + 1),
                                        'train/episode_terminated': float(terminated),
                                        'train/episode_truncated': float(truncated)})
                        if cfg.env_cfg.family == 'minigrid':
                            metrics['train/success'] = float(episode_return > 0)
                        episode_return, episode_length = 0.0, 0
                        episode_count += 1
                        frame, _ = self.env.reset()
                        observation = history.reset(frame)
                    pending_metrics.update(metrics)
                    if env_step % cfg.log_cfg.interval_env_steps == 0 or terminated or truncated or metrics.get('beta/update_skipped') == 0:
                        pending_metrics.update({'train/epsilon': epsilon, 'system/replay_size': float(len(self.algorithm.replay_buffer)),
                                                'train/nonzero_rewards_seen': float(self.algorithm.replay_buffer.total_nonzero_rewards),
                                                'system/replay_nonzero_rewards': float(self.algorithm.replay_buffer.nonzero_rewards)})
                        self.recorder.log(pending_metrics, env_step)
                        pending_metrics = {}
                        progress.set_postfix(episode=episode_count, q_updates=self.algorithm.update_count,
                                             beta_updates=getattr(self.algorithm, 'beta_updates', 0),
                                             phase='warmup' if env_step <= cfg.alg_cfg.learning_starts else 'training')
                    # Keep the global evaluation cadence, but never evaluate an
                    # untrained policy during warmup or while replay is not ready.
                    if (env_step > cfg.alg_cfg.learning_starts
                            and self.algorithm.update_count > 0
                            and env_step % cfg.exp_cfg.evaluation.interval_env_steps == 0):
                        progress.set_postfix(phase='evaluation', env_step=env_step,
                                             q_updates=self.algorithm.update_count, refresh=True)
                        evaluation = self.evaluate(cfg.exp_cfg.evaluation.episodes)
                        progress.set_postfix(phase='warmup' if env_step <= cfg.alg_cfg.learning_starts else 'training',
                                             episode=episode_count, q_updates=self.algorithm.update_count)
                        self.recorder.log(evaluation, env_step)
                        score = evaluation['evaluation/raw_return_mean']
                        if score > self.best_raw_return:
                            self.best_raw_return = score
                            self._save_checkpoint('best_raw_return.pt', env_step, score)
                    progress.update(1)
            evaluation = self.evaluate(cfg.exp_cfg.evaluation.episodes)
            score = evaluation['evaluation/raw_return_mean']
            if score > self.best_raw_return:
                self.best_raw_return = score
                self._save_checkpoint('best_raw_return.pt', cfg.exp_cfg.total_env_steps, score)
            evaluation.update({'system/runtime_seconds': time.time() - start_time,
                               'system/training_completed': 1.0,
                               'system/cuda_peak_memory_mb': float(torch.cuda.max_memory_allocated(self.device) / 1024 ** 2)
                               if self.device.type == 'cuda' else 0.0,
                               'train/q_updates': float(self.algorithm.update_count),
                               'beta/updates': float(getattr(self.algorithm, 'beta_updates', 0))})
            self.recorder.log(evaluation, cfg.exp_cfg.total_env_steps)
            self._save_checkpoint('final.pt', cfg.exp_cfg.total_env_steps, score)
            print(json.dumps(evaluation), flush=True)
        finally:
            self.close()

    def evaluate(self, episodes: int) -> dict[str, float]:
        """Evaluate mixed Q policy with no graph construction or Beta inference."""
        eval_epsilon = float(getattr(self.args.exp_cfg.evaluation, 'eval_epsilon', 0.0))
        if not 0.0 <= eval_epsilon <= 1.0:
            raise ValueError('eval_epsilon must lie in [0, 1].')
        returns, lengths = [], []
        started = time.monotonic()
        tqdm.write(f'Evaluation started: {episodes} episodes (eval_epsilon={eval_epsilon}).', nolock=False)
        for episode in range(episodes):
            frame, _ = self.eval_env.reset(seed=self.args.exp_cfg.seed + 10000 + episode)
            history = FrameHistory(self.stack_size)
            observation = history.reset(frame)
            score, length = 0.0, 0
            last_report = time.monotonic()
            with tqdm(desc=f'Evaluation {episode + 1}/{episodes}', unit='step', dynamic_ncols=True,
                      leave=False, disable=not self.args.log_cfg.use_tqdm, mininterval=1.0) as progress:
                while True:
                    action, _ = self.algorithm.take_action(observation, epsilon=eval_epsilon)
                    frame, reward, terminated, truncated, info = self.eval_env.step(action)
                    observation = history.append(frame)
                    score += float(info.get('raw_reward', reward))
                    length += 1
                    progress.update(1)
                    if length % 100 == 0:
                        progress.set_postfix(raw_return=f'{score:.1f}', refresh=False)
                    now = time.monotonic()
                    if now - last_report >= 15.0:
                        tqdm.write(f'Evaluation {episode + 1}/{episodes}: step={length}, '
                                   f'raw_return={score:.1f}, elapsed={now - started:.1f}s.')
                        last_report = now
                    if terminated or truncated:
                        break
            returns.append(score)
            lengths.append(length)
            tqdm.write(f'Evaluation {episode + 1}/{episodes} completed: steps={length}, '
                       f'raw_return={score:.1f}, elapsed={time.monotonic() - started:.1f}s.')
        metrics = {'evaluation/raw_return_mean': float(np.mean(returns)),
                   'evaluation/raw_return_std': float(np.std(returns)),
                   'evaluation/raw_return_min': float(np.min(returns)),
                   'evaluation/episode_length_mean': float(np.mean(lengths))}
        if self.args.env_cfg.family == 'minigrid':
            metrics['evaluation/success_rate'] = float(np.mean(np.asarray(returns) > 0))
        return metrics

    def _save_checkpoint(self, filename: str, env_step: int, raw_return: float) -> None:
        """Persist learned states and evaluation metadata without replay arrays."""
        checkpoint = self.algorithm.checkpoint()
        checkpoint.update({'env_step': env_step, 'raw_evaluation_return': raw_return,
                           'config': namespace_to_dictionary(self.args)})
        torch.save(checkpoint, self.result_dir / filename)

    def close(self) -> None:
        """Close both environments and finish the optional SwanLab run."""
        self.env.close()
        self.eval_env.close()
        self.recorder.close()
