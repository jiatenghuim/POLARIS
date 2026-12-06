# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Benchmark.py
@Author       : Yunchar
@Description  : Reproducible sequential method/seed sweeps with retained logs and manifests.
@Reference    : Off-Policy UGR-DQN experimental protocol.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> None:
    """Run every requested method/seed on shared configurations and preserve failures."""
    parser = argparse.ArgumentParser(description='Compare discrete-control algorithms under identical environment settings.')
    parser.add_argument('--configs', nargs='+', default=['Cfgs/MiniGrid_Smoke.yaml', 'Cfgs/Atari_Smoke.yaml'])
    parser.add_argument('--methods', nargs='+', choices=['DQN', 'DoubleDQN', 'UGR-DQN'],
                        default=['DQN', 'DoubleDQN', 'UGR-DQN'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--total-env-steps', type=int)
    parser.add_argument('--swanlab-mode', choices=['offline', 'cloud'], default='offline')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    directory = root / 'Results' / f'benchmark-{datetime.now().strftime("%Y%m%d-%H%M%S-%f")}'
    directory.mkdir(parents=True)
    environment = dict(os.environ, SWANLAB_MODE=args.swanlab_mode, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    manifest = []
    for config in args.configs:
        config_path = Path(config)
        if not config_path.is_absolute():
            config_path = root / config_path
        for method in args.methods:
            for seed in args.seeds:
                name = f'{Path(config).stem}_{method}_seed{seed}'
                command = [sys.executable, str(root / 'Main.py'), '--config', str(config_path.resolve()),
                           '--method', method, '--seed', str(seed), '--device', args.device, '--no-progress']
                if args.total_env_steps is not None:
                    command.extend(['--total-env-steps', str(args.total_env_steps)])
                log_path = directory / f'{name}.log'
                print(f'Running {name}; log: {log_path}', flush=True)
                with log_path.open('w', encoding='utf-8') as output:
                    result = subprocess.run(command, cwd=root, env=environment, stdout=output, stderr=subprocess.STDOUT)
                text = log_path.read_text(encoding='utf-8')
                result_dir = next((line.split('; results: ', 1)[1] for line in text.splitlines()
                                   if line.startswith('Method: ') and '; results: ' in line), None)
                row = {'config': config, 'method': method, 'seed': seed, 'command': command,
                       'exit_code': result.returncode, 'log': str(log_path), 'result_dir': result_dir}
                if result.returncode == 0 and result_dir is not None:
                    metrics = [json.loads(line) for line in (Path(result_dir) / 'metrics.jsonl').read_text().splitlines()]
                    row['final_metrics'] = metrics[-1]
                manifest.append(row)
                (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
                print(f'Finished {name}: exit={result.returncode}', flush=True)
    print(f'Manifest: {directory / "manifest.json"}', flush=True)
    if any(row['exit_code'] != 0 for row in manifest):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
