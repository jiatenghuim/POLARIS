# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Admin_Test.py
@Author       : Yunchar
@Description  : Real Gymnasium administrator smoke test.
@Reference    : None.
"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from Envs.Wrappers import DelayedRewardWrapper
from Utils.Admin import Administrator
from Utils.Util import load_config


class AdminTest(unittest.TestCase):
    """
    End-to-end Gymnasium interaction and artifact smoke test.
    Methods:
        1. test_pendulum_training_smoke: Run a compact real-environment SAC experiment.
    """

    def test_pendulum_training_smoke(self) -> None:
        """
        Run a compact real-environment SAC experiment.
        """
        config_path = Path(__file__).resolve().parents[1] / "Cfgs" / "POLARIS_SAC.yaml"
        args = load_config(str(config_path))
        args.alg_cfg.ablation = "A0"
        args.alg_cfg.potential_enabled = False
        args.alg_cfg.learning_starts = 4
        args.alg_cfg.batch_size = 4
        args.alg_cfg.updates_per_env_step = 1
        args.mod_cfg.actor_hidden_dims = [16, 16]
        args.mod_cfg.critic_hidden_dims = [16, 16]
        args.env_cfg.env_id = "Pendulum-v1"
        args.env_cfg.reward_mode = "delayed"
        args.env_cfg.reward_delay_steps = 20
        args.exp_cfg.device = "cpu"
        args.exp_cfg.total_env_steps = 12
        args.exp_cfg.evaluation.interval_env_steps = 12
        args.exp_cfg.evaluation.episodes = 1
        args.log_cfg.use_swanlab = False
        args.log_cfg.use_tqdm = True
        args.log_cfg.tqdm_mininterval_seconds = 0.0
        args.log_cfg.tqdm_refresh_env_steps = 1
        args.log_cfg.interval_env_steps = 4
        with tempfile.TemporaryDirectory(prefix="polaris_smoke_") as directory:
            args.exp_cfg.result_dir = directory
            administrator = Administrator(args)
            self.assertIsInstance(administrator.env.env, DelayedRewardWrapper)
            self.assertNotIsInstance(administrator.eval_env.env, DelayedRewardWrapper)
            terminal_output = io.StringIO()
            with redirect_stderr(terminal_output):
                administrator.run()
            run_dir = administrator.result_dir
            self.assertTrue((run_dir / "final.pt").exists())
            self.assertTrue((run_dir / "metrics.jsonl").exists())
            self.assertTrue((run_dir / "config.json").exists())
            self.assertIn("Pendulum-v1 | A0", terminal_output.getvalue())
            self.assertIn("potential_v", terminal_output.getvalue())
            np.testing.assert_array_equal(
                administrator.algorithm.replay_buffer.raw_reward_copy(),
                np.zeros(args.exp_cfg.total_env_steps, dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
