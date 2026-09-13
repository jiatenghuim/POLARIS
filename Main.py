# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Main.py
@Author       : Yunchar
@Description  : Thin YAML-driven POLARIS experiment entry point.
@Reference    : None.
"""

import argparse
from pathlib import Path

from Utils.Admin import Administrator
from Utils.Util import load_config


def main() -> None:
    """
    Load YAML configuration, apply minimal CLI overrides, and run the administrator.
    """
    default_config = Path(__file__).resolve().parent / "Cfgs" / "POLARIS_SAC.yaml"
    parser = argparse.ArgumentParser(description="Train POLARIS-SAC V1.")
    parser.add_argument("--config", type=str, default=str(default_config))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--total-env-steps", type=int, default=None)
    parser.add_argument("--ablation", choices=["A0", "A1", "A2", "A3", "A4", "A5", "A6"], default=None)
    parser.add_argument("--reward-mode", choices=["dense", "delayed"], default=None)
    parser.add_argument("--reward-delay-steps", type=int, default=None)
    parser.add_argument("--no-progress", action="store_true", help="Disable the tqdm terminal progress bar.")
    cli_args = parser.parse_args()
    args = load_config(cli_args.config)
    if cli_args.seed is not None:
        args.exp_cfg.seed = cli_args.seed
    if cli_args.device is not None:
        args.exp_cfg.device = cli_args.device
    if cli_args.total_env_steps is not None:
        args.exp_cfg.total_env_steps = cli_args.total_env_steps
    if cli_args.ablation is not None:
        args.alg_cfg.ablation = cli_args.ablation
    if cli_args.reward_mode is not None:
        args.env_cfg.reward_mode = cli_args.reward_mode
    if cli_args.reward_delay_steps is not None:
        args.env_cfg.reward_delay_steps = cli_args.reward_delay_steps
    if cli_args.no_progress:
        args.log_cfg.use_tqdm = False
    Administrator(args).run()


if __name__ == "__main__":
    main()
