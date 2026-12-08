# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Main.py
@Author       : Yunchar
@Description  : YAML-driven UGR-DQN, DQN, and Double DQN experiment entry point.
@Reference    : Off-Policy UGR-DQN.
"""

import argparse
import json
import os
from pathlib import Path

import torch

from Utils.Admin import Administrator
from Utils.Util import load_config, prepare_torch


def main() -> None:
    """Resolve experiment overrides and train, or evaluate a saved checkpoint."""
    prepare_torch()
    default_config = Path(__file__).resolve().parent / 'Cfgs' / 'MiniGrid.yaml'
    parser = argparse.ArgumentParser(description='Train Off-Policy UGR-DQN or discrete-control baselines.')
    parser.add_argument('--config', default=str(default_config))
    parser.add_argument('--method', choices=['DQN', 'DoubleDQN', 'UGR-DQN'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device')
    parser.add_argument('--total-env-steps', type=int)
    parser.add_argument('--env-id')
    parser.add_argument('--potential-mode', choices=['optimistic', 'thompson', 'mean'])
    parser.add_argument('--weight-mode', choices=['none', 'freshness', 'importance', 'both'])
    parser.add_argument('--no-similarity-edges', action='store_true')
    parser.add_argument('--no-temporal-edges', action='store_true')
    parser.add_argument('--shaping-scale', type=float)
    parser.add_argument('--optimism', type=float)
    parser.add_argument('--mixing-lambda', type=float)
    parser.add_argument('--n-step', type=int)
    parser.add_argument('--shaped-gradient-scale', type=float)
    parser.add_argument('--eval-epsilon', type=float)
    parser.add_argument('--run-tag')
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--no-swanlab', action='store_true')
    parser.add_argument('--swanlab-mode', choices=['online', 'offline'])
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    cli = parser.parse_args()
    if cli.eval_only and cli.checkpoint is None:
        parser.error('--eval-only requires --checkpoint')
    if cli.checkpoint is not None and not cli.eval_only:
        parser.error('--checkpoint is currently supported for evaluation only')
    args = load_config(cli.config)
    for name in ['seed', 'device', 'total_env_steps']:
        if getattr(cli, name) is not None:
            setattr(args.exp_cfg, name, getattr(cli, name))
    if cli.method is not None:
        args.alg_cfg.method_type = cli.method
    if cli.env_id is not None:
        args.env_cfg.env_id = cli.env_id
    if cli.potential_mode is not None:
        args.alg_cfg.potential_mode = cli.potential_mode
    if cli.weight_mode is not None:
        args.alg_cfg.graph.weight_mode = cli.weight_mode
    if cli.no_similarity_edges:
        args.alg_cfg.graph.similarity_edges = False
    if cli.no_temporal_edges:
        args.alg_cfg.graph.temporal_edges = False
    if cli.shaping_scale is not None:
        args.alg_cfg.shaping_scale = cli.shaping_scale
    if cli.optimism is not None:
        args.alg_cfg.optimism = cli.optimism
    if cli.mixing_lambda is not None:
        args.alg_cfg.mixing_lambda = cli.mixing_lambda
    if cli.n_step is not None:
        args.alg_cfg.n_step = cli.n_step
    if cli.shaped_gradient_scale is not None:
        args.alg_cfg.shaped_gradient_scale = cli.shaped_gradient_scale
    if cli.eval_epsilon is not None:
        args.exp_cfg.evaluation.eval_epsilon = cli.eval_epsilon
    if cli.run_tag is not None:
        args.exp_cfg.run_tag = cli.run_tag
    if cli.no_progress:
        args.log_cfg.use_tqdm = False
    if cli.no_swanlab or cli.eval_only:
        args.log_cfg.use_swanlab = False
    if cli.swanlab_mode is not None:
        # CLI explicitly overrides a shell-wide SWANLAB_MODE setting.
        os.environ['SWANLAB_MODE'] = cli.swanlab_mode
        args.log_cfg.swanlab_mode = cli.swanlab_mode
    administrator = Administrator(args)
    if cli.eval_only:
        try:
            checkpoint = torch.load(cli.checkpoint, map_location=administrator.device, weights_only=False)
            saved_env = checkpoint['config']['env_cfg']
            current_env = vars(args.env_cfg)
            if saved_env != current_env:
                raise ValueError('Checkpoint environment/preprocessing does not match the supplied configuration.')
            administrator.algorithm.load_checkpoint(checkpoint)
            result = administrator.evaluate(args.exp_cfg.evaluation.episodes)
            administrator.recorder.log(result, int(checkpoint['env_step']))
            print(json.dumps(result), flush=True)
        finally:
            administrator.close()
    else:
        administrator.run()


if __name__ == '__main__':
    main()
