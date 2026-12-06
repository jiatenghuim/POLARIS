# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Run_GPU.py
@Author       : Yunchar
@Description  : Explicit CUDA launcher for the main discrete-control runner.
@Reference    : None.
"""

import sys

import torch

from Main import main
from Utils.Util import prepare_torch


if __name__ == '__main__':
    prepare_torch()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU training requires an accessible NVIDIA GPU and CUDA-enabled PyTorch.')
    print(f'PyTorch {torch.__version__}; GPU: {torch.cuda.get_device_name(0)}', flush=True)
    if '--device' not in sys.argv and not any(arg.startswith('--device=') for arg in sys.argv):
        sys.argv.extend(['--device', 'cuda:0'])
    main()
