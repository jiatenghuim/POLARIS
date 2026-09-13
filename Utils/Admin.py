# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Admin.py
@Author       : Yunchar
@Description  : POLARIS experiment lifecycle, training, evaluation, logging, and checkpoints.
@Reference    : None.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm

from Algos.POLARIS import POLARIS
from Data.Types import Transition
from Envs.Loader import make_env
from Utils.Recorder import Recorder
from Utils.Util import flatten_observation, resolve_device, set_seed


class Administrator(object):
    """
    Reproducible single-environment POLARIS experiment administrator.
    Methods:
        1. __init__: Initialization.
        2. run: Execute training, periodic raw-reward evaluation, and model selection.
        3. evaluate: Evaluate the deterministic actor using raw environment reward only.
        4. _make_result_dir: Create the deterministic run output directory.
        5. _save_checkpoint: Persist an algorithm checkpoint and raw-return metadata.
        6. _reset_env: Normalize Gymnasium and legacy Gym reset APIs.
        7. _step_env: Normalize Gymnasium and legacy Gym step APIs.
        8. _namespace_to_dict: Convert nested configuration namespaces to dictionaries.
        9. _augment_evaluation: Add AUC and target-threshold metrics to raw evaluation results.
        10. _update_progress_bar: Refresh compact command-line experiment status.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """
        Initialization.
        Args:
            args: Nested YAML configuration namespace.
        """
        # Setups
        self.args = args
        set_seed(args.exp_cfg.seed, args.exp_cfg.deterministic_torch)
        self.device = resolve_device(args.exp_cfg.device)
        reward_mode = str(getattr(args.env_cfg, "reward_mode", "dense"))
        reward_delay_steps = int(getattr(args.env_cfg, "reward_delay_steps", 20))
        self.env = make_env(
            args.env_cfg.env_id,
            args.exp_cfg.seed,
            reward_mode=reward_mode,
            reward_delay_steps=reward_delay_steps,
        )
        self.eval_env = make_env(
            args.env_cfg.env_id,
            args.exp_cfg.seed + 10000,
            reward_mode="dense",
            reward_delay_steps=reward_delay_steps,
        )

        # Parameters
        self.best_raw_return = -float("inf")
        self.policy_version = 0
        self.training_start_time = time.time()
        self.evaluation_steps: list[int] = []
        self.evaluation_returns: list[float] = []
        self.steps_to_target: Optional[int] = None

        # Components
        obs_dim = int(np.prod(self.env.observation_space.shape))
        action_dim = int(np.prod(self.env.action_space.shape))
        self.algorithm = POLARIS(
            args,
            obs_dim,
            action_dim,
            np.asarray(self.env.action_space.low, dtype=np.float32).reshape(-1),
            np.asarray(self.env.action_space.high, dtype=np.float32).reshape(-1),
            self.device,
        )
        result_dir = self._make_result_dir()
        self.recorder = Recorder(
            result_dir=str(result_dir),
            use_swanlab=args.log_cfg.use_swanlab,
            project=args.log_cfg.project,
            workspace=args.log_cfg.workspace,
            run_name=result_dir.name,
            config=self._namespace_to_dict(args),
        )
        self.result_dir = result_dir
        with (result_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(self._namespace_to_dict(args), file, indent=2, ensure_ascii=False)

    def run(self) -> None:
        """
        Execute training, periodic raw-reward evaluation, and model selection.
        """
        obs, _ = self._reset_env(self.env, self.args.exp_cfg.seed)
        obs = flatten_observation(obs)
        episode_id = 0
        episode_step = 0
        episode_raw_return = 0.0
        episode_ground_truth_return = 0.0
        last_episode_return: Optional[float] = None
        last_evaluation_return: Optional[float] = None
        total_env_steps = int(self.args.exp_cfg.total_env_steps)
        progress_refresh_steps = max(1, int(getattr(self.args.log_cfg, "tqdm_refresh_env_steps", 100)))
        progress_mininterval = float(getattr(self.args.log_cfg, "tqdm_mininterval_seconds", 0.5))
        progress_enabled = bool(getattr(self.args.log_cfg, "use_tqdm", True))
        progress_description = f"{self.args.env_cfg.env_id} | {self.args.alg_cfg.ablation}"
        with tqdm(
            total=total_env_steps,
            desc=progress_description,
            unit="step",
            dynamic_ncols=True,
            mininterval=progress_mininterval,
            disable=not progress_enabled,
        ) as progress_bar:
            for env_step in range(1, total_env_steps + 1):
                self.policy_version = env_step // int(self.args.alg_cfg.policy_version_interval_env_steps)
                if env_step <= int(self.args.alg_cfg.learning_starts):
                    action = np.asarray(self.env.action_space.sample(), dtype=np.float32).reshape(-1)
                    action_range = np.asarray(
                        self.env.action_space.high - self.env.action_space.low, dtype=np.float64
                    )
                    behavior_log_prob = float(-np.log(action_range).sum())
                else:
                    action, behavior_log_prob = self.algorithm.take_action(obs)
                next_obs, reward_env, terminated, truncated, info = self._step_env(self.env, action)
                reward_ground_truth = float(info.get("ground_truth_reward", reward_env))
                next_obs = flatten_observation(next_obs)
                transition = Transition(
                    obs=obs.copy(),
                    action=action.copy(),
                    reward_raw=reward_env,
                    next_obs=next_obs.copy(),
                    terminated=terminated,
                    truncated=truncated,
                    episode_id=episode_id,
                    step_id=episode_step,
                    behavior_log_prob=behavior_log_prob,
                    policy_version=self.policy_version,
                    env_step=env_step,
                )
                self.algorithm.add_transition(transition)
                episode_raw_return += reward_env
                episode_ground_truth_return += reward_ground_truth
                obs = next_obs
                episode_step += 1

                metrics: Dict[str, float] = {}
                if env_step > int(self.args.alg_cfg.learning_starts):
                    metrics.update(self.algorithm.update_agent())
                if env_step % int(self.args.alg_cfg.graph.update_interval_env_steps) == 0:
                    self._update_progress_bar(
                        progress_bar,
                        episode_id,
                        episode_step,
                        episode_raw_return,
                        last_episode_return,
                        last_evaluation_return,
                        phase="potential",
                        refresh=True,
                    )
                    metrics.update(self.algorithm.update_potential(env_step, self.policy_version))
                if terminated or truncated:
                    last_episode_return = episode_raw_return
                    metrics.update(
                        {
                            "train/raw_episodic_return": episode_raw_return,
                            "train/ground_truth_episodic_return": episode_ground_truth_return,
                            "train/episode_length": float(episode_step),
                        }
                    )
                    obs, _ = self._reset_env(self.env)
                    obs = flatten_observation(obs)
                    episode_id += 1
                    episode_step = 0
                    episode_raw_return = 0.0
                    episode_ground_truth_return = 0.0
                if env_step % int(self.args.log_cfg.interval_env_steps) == 0 or terminated or truncated:
                    self.recorder.log(metrics, env_step)
                evaluation_completed = False
                if env_step % int(self.args.exp_cfg.evaluation.interval_env_steps) == 0:
                    self._update_progress_bar(
                        progress_bar,
                        episode_id,
                        episode_step,
                        episode_raw_return,
                        last_episode_return,
                        last_evaluation_return,
                        phase="evaluation",
                        refresh=True,
                    )
                    evaluation = self.evaluate(int(self.args.exp_cfg.evaluation.episodes))
                    self._augment_evaluation(evaluation, env_step)
                    self.recorder.log(evaluation, env_step)
                    raw_return = evaluation["evaluation/raw_return_mean"]
                    last_evaluation_return = raw_return
                    evaluation_completed = True
                    if raw_return > self.best_raw_return:
                        self.best_raw_return = raw_return
                        self._save_checkpoint("best_raw_return.pt", env_step, raw_return)
                phase = "warmup" if env_step <= int(self.args.alg_cfg.learning_starts) else "training"
                should_refresh = (
                    env_step % progress_refresh_steps == 0
                    or terminated
                    or truncated
                    or evaluation_completed
                )
                if should_refresh:
                    self._update_progress_bar(
                        progress_bar,
                        episode_id,
                        episode_step,
                        episode_raw_return,
                        last_episode_return,
                        last_evaluation_return,
                        phase=phase,
                        refresh=False,
                    )
                progress_bar.update(1)
        final_evaluation = self.evaluate(int(self.args.exp_cfg.evaluation.episodes))
        self._augment_evaluation(final_evaluation, int(self.args.exp_cfg.total_env_steps))
        final_evaluation["system/runtime_seconds"] = float(time.time() - self.training_start_time)
        final_evaluation["system/cuda_peak_memory_mb"] = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024.0**2))
            if self.device.type == "cuda"
            else 0.0
        )
        final_evaluation["system/training_completed"] = 1.0
        self.recorder.log(final_evaluation, int(self.args.exp_cfg.total_env_steps))
        self._save_checkpoint(
            "final.pt", int(self.args.exp_cfg.total_env_steps), final_evaluation["evaluation/raw_return_mean"]
        )
        self.env.close()
        self.eval_env.close()
        self.recorder.close()

    def evaluate(self, episodes: int) -> Dict[str, float]:
        """
        Evaluate the deterministic actor using raw environment reward only.
        Args:
            episodes: Number of evaluation episodes.
        Returns:
            Raw episodic return and length summary.
        """
        returns = []
        lengths = []
        for episode in range(episodes):
            obs, _ = self._reset_env(self.eval_env, self.args.exp_cfg.seed + 10000 + episode)
            obs = flatten_observation(obs)
            terminated = truncated = False
            episode_return = 0.0
            episode_length = 0
            while not (terminated or truncated):
                action, _ = self.algorithm.take_action(obs, deterministic=True)
                obs, reward_raw, terminated, truncated, _ = self._step_env(self.eval_env, action)
                obs = flatten_observation(obs)
                episode_return += reward_raw
                episode_length += 1
            returns.append(episode_return)
            lengths.append(episode_length)
        return {
            "evaluation/raw_return_mean": float(np.mean(returns)),
            "evaluation/raw_return_std": float(np.std(returns)),
            "evaluation/raw_return_min": float(np.min(returns)),
            "evaluation/episode_length_mean": float(np.mean(lengths)),
        }

    def _make_result_dir(self) -> Path:
        """
        Create the deterministic run output directory.
        Returns:
            Absolute run output path.
        """
        project_root = Path(__file__).resolve().parents[1]
        result_root = Path(self.args.exp_cfg.result_dir)
        if not result_root.is_absolute():
            result_root = project_root / result_root
        configured_name = self.args.exp_cfg.run_name
        if configured_name is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            run_name = (
                f"{self.args.env_cfg.env_id}_{self.args.alg_cfg.ablation}_"
                f"seed{self.args.exp_cfg.seed}_{timestamp}"
            )
        else:
            run_name = str(configured_name)
        reward_mode = str(getattr(self.args.env_cfg, "reward_mode", "dense")).lower()
        if reward_mode == "delayed":
            reward_delay_steps = int(getattr(self.args.env_cfg, "reward_delay_steps", 20))
            run_name = f"Delayed{reward_delay_steps}-{run_name}"
        result_dir = (result_root / run_name).resolve()
        result_dir.mkdir(parents=True, exist_ok=True)
        return result_dir

    def _save_checkpoint(self, filename: str, env_step: int, raw_return: float) -> None:
        """
        Persist an algorithm checkpoint and raw-return metadata.
        Args:
            filename: Checkpoint file name inside the run directory.
            env_step: Current global environment step.
            raw_return: Raw evaluation return used for model selection.
        """
        checkpoint = self.algorithm.checkpoint()
        checkpoint.update({"env_step": env_step, "raw_evaluation_return": raw_return})
        torch.save(checkpoint, self.result_dir / filename)

    @staticmethod
    def _reset_env(env: Any, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Normalize Gymnasium and legacy Gym reset APIs.
        Args:
            env: Environment instance.
            seed: Optional reset seed.
        Returns:
            Observation and information mapping.
        """
        result = env.reset(seed=seed) if seed is not None else env.reset()
        if isinstance(result, tuple) and len(result) == 2:
            return result
        return result, {}

    @staticmethod
    def _step_env(env: Any, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Normalize Gymnasium and legacy Gym step APIs.
        Args:
            env: Environment instance.
            action: Continuous environment action.
        Returns:
            Observation, raw reward, termination, truncation, and information.
        """
        result = env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            return obs, float(reward), bool(terminated), bool(truncated), info
        obs, reward, done, info = result
        truncated = bool(info.get("TimeLimit.truncated", False))
        terminated = bool(done and not truncated)
        return obs, float(reward), terminated, truncated, info

    @staticmethod
    def _namespace_to_dict(value: Any) -> Any:
        """
        Convert nested configuration namespaces to dictionaries.
        Args:
            value: Arbitrary nested configuration value.
        Returns:
            Dictionary-converted value.
        """
        if isinstance(value, SimpleNamespace):
            return {key: Administrator._namespace_to_dict(item) for key, item in vars(value).items()}
        if isinstance(value, list):
            return [Administrator._namespace_to_dict(item) for item in value]
        return value

    def _augment_evaluation(self, metrics: Dict[str, float], env_step: int) -> None:
        """
        Add AUC and target-threshold metrics to raw evaluation results.
        Args:
            metrics: Raw evaluation metric mapping to augment in place.
            env_step: Current global environment step.
        """
        raw_return = float(metrics["evaluation/raw_return_mean"])
        self.evaluation_steps.append(int(env_step))
        self.evaluation_returns.append(raw_return)
        if len(self.evaluation_steps) < 2:
            auc = 0.0
        else:
            steps = np.asarray(self.evaluation_steps, dtype=np.float64)
            returns = np.asarray(self.evaluation_returns, dtype=np.float64)
            auc = float(np.sum(0.5 * (returns[1:] + returns[:-1]) * np.diff(steps)))
        metrics["evaluation/raw_return_auc"] = auc
        target_return = self.args.exp_cfg.evaluation.target_return
        if target_return is not None and self.steps_to_target is None and raw_return >= float(target_return):
            self.steps_to_target = int(env_step)
        metrics["evaluation/steps_to_target"] = (
            float(self.steps_to_target) if self.steps_to_target is not None else -1.0
        )

    def _update_progress_bar(
        self,
        progress_bar: Any,
        episode_id: int,
        episode_step: int,
        episode_raw_return: float,
        last_episode_return: Optional[float],
        last_evaluation_return: Optional[float],
        phase: str,
        refresh: bool,
    ) -> None:
        """
        Refresh compact command-line experiment status.
        Args:
            progress_bar: Active tqdm progress bar.
            episode_id: Current zero-based episode identifier.
            episode_step: Current episode step count.
            episode_raw_return: Accumulated raw return in the active episode.
            last_episode_return: Most recent completed training episode return.
            last_evaluation_return: Most recent deterministic evaluation return.
            phase: Current experiment phase label.
            refresh: Whether tqdm should immediately redraw the terminal line.
        """
        progress_bar.set_postfix(
            {
                "phase": phase,
                "episode": episode_id + 1,
                "ep_step": episode_step,
                "current_return": f"{episode_raw_return:.1f}",
                "last_return": "--" if last_episode_return is None else f"{last_episode_return:.1f}",
                "eval_return": (
                    "--" if last_evaluation_return is None else f"{last_evaluation_return:.1f}"
                ),
                "sac_updates": self.algorithm.sac.update_count,
                "potential_v": self.algorithm.potential_manager.version,
            },
            refresh=refresh,
        )
