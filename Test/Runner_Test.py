# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Runner_Test.py
@Author       : Yunchar
@Description  : Real MiniGrid experiment lifecycle and checkpoint integration tests.
@Reference    : None.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from Utils.Admin import Administrator
from Utils.Util import load_config
from Envs.Loader import make_env


class RunnerTest(unittest.TestCase):
    """Exercise real image environments, evaluation, checkpoint loading, and logging defaults."""

    def test_inherited_swanlab_destination(self) -> None:
        """All benchmark and baseline configurations inherit the requested account defaults."""
        root = Path(__file__).resolve().parents[1]
        for path in (root / 'Cfgs').glob('*.yaml'):
            args = load_config(str(path))
            self.assertEqual(args.log_cfg.project, 'ugrdqn')
            self.assertEqual(args.log_cfg.workspace, 'wuzhe49')

    def test_multiroom_custom_horizon_updates_native_environment(self) -> None:
        """Extending an outer time limit must also extend MultiRoom's native max_steps."""
        root = Path(__file__).resolve().parents[1]
        args = load_config(str(root / 'Cfgs/MultiRoom.yaml'))
        args.env_cfg.env_id = 'MiniGrid-MultiRoom-N6-v0'
        env = make_env(args.env_cfg, 0)
        self.assertEqual(env.unwrapped.max_steps, 120)
        env.close()
        args.env_cfg.max_episode_steps = 130
        env = make_env(args.env_cfg, 0)
        try:
            env.reset(seed=0)
            for step in range(130):
                _, _, terminated, truncated, _ = env.step(0)
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 129)
        finally:
            env.close()

    def test_multiroom_v1_is_really_four_rooms(self) -> None:
        """The legacy N4-S5-v0 actually has six rooms; v1 fixes the registered task."""
        root = Path(__file__).resolve().parents[1]
        args = load_config(str(root / 'Cfgs/MiniGrid.yaml'))
        args.env_cfg.env_id = 'MiniGrid-MultiRoom-N4-S5-v1'
        env = make_env(args.env_cfg, 0)
        try:
            env.reset(seed=0)
            self.assertEqual(env.unwrapped.minNumRooms, 4)
            self.assertEqual(env.unwrapped.maxNumRooms, 4)
            self.assertEqual(len(env.unwrapped.rooms), 4)
            self.assertEqual(env.unwrapped.max_steps, 80)
        finally:
            env.close()

    def test_real_minigrid_training_and_graph_free_evaluation(self) -> None:
        """Train both Q heads in a real environment and reload the saved policy."""
        root = Path(__file__).resolve().parents[1]
        args = load_config(str(root / 'Cfgs/MiniGrid_Smoke.yaml'))
        args.exp_cfg.device = 'cpu'
        args.exp_cfg.total_env_steps = 40
        args.exp_cfg.evaluation.interval_env_steps = 20
        args.exp_cfg.evaluation.episodes = 1
        args.env_cfg.max_episode_steps = 20
        args.alg_cfg.learning_starts = 8
        args.alg_cfg.chunk_len = 3
        args.alg_cfg.chunk_count = 2
        args.log_cfg.use_swanlab = False
        args.log_cfg.use_tqdm = False
        with tempfile.TemporaryDirectory(prefix='ugrdqn_runner_') as directory:
            args.exp_cfg.result_dir = directory
            administrator = Administrator(args)
            administrator.run()
            run = administrator.result_dir
            rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(rows[-1]['system/training_completed'], 1)
            self.assertGreater(rows[-1]['train/q_updates'], 0)
            self.assertTrue((run / 'best_raw_return.pt').is_file())
            checkpoint = torch.load(run / 'final.pt', weights_only=False, map_location='cpu')
            clone = Administrator(args)
            try:
                clone.algorithm.load_checkpoint(checkpoint)
                with patch.object(clone.algorithm.graph_builder, 'build', side_effect=AssertionError('Evaluation must not build a graph')):
                    metrics = clone.evaluate(1)
                self.assertEqual(metrics['evaluation/raw_return_mean'], rows[-1]['evaluation/raw_return_mean'])
            finally:
                clone.close()

    def test_periodic_evaluation_waits_for_actual_learning(self) -> None:
        """Skip warmup/unready replay evaluations and always retain final evaluation."""
        root = Path(__file__).resolve().parents[1]
        cases = [
            ('warmup_only', 8, 3, [(8, 0)]),
            ('trained', 20, 3, [(12, 1), (16, 2), (20, 3), (20, 3)]),
            ('replay_not_ready', 20, 21, [(20, 0)]),
        ]
        for name, total_steps, chunk_len, expected in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix='ugrdqn_eval_schedule_') as directory:
                args = load_config(str(root / 'Cfgs/MiniGrid_Smoke.yaml'))
                args.exp_cfg.device = 'cpu'
                args.exp_cfg.result_dir = directory
                args.exp_cfg.total_env_steps = total_steps
                args.exp_cfg.evaluation.interval_env_steps = 4
                args.exp_cfg.evaluation.episodes = 1
                args.env_cfg.max_episode_steps = 20
                args.alg_cfg.learning_starts = 8
                args.alg_cfg.chunk_len = chunk_len
                args.alg_cfg.chunk_count = 2
                args.log_cfg.use_swanlab = False
                args.log_cfg.use_tqdm = False
                administrator = Administrator(args)
                evaluations = []

                def record_evaluation(episodes: int) -> dict[str, float]:
                    """Observe real collection and optimizer progress at evaluation time."""
                    evaluations.append((administrator.algorithm.replay_buffer.total,
                                        administrator.algorithm.update_count))
                    return {'evaluation/raw_return_mean': 0.0}

                with patch.object(administrator, 'evaluate', side_effect=record_evaluation):
                    administrator.run()
                self.assertEqual(evaluations, expected)


if __name__ == '__main__':
    unittest.main()
