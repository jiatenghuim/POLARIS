# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : __init__.py
@Author       : Yunchar
@Description  : Discrete-action baselines and graph reward shaping.
@Reference    : None.
"""

from Algos.DQN import DQN
from Algos.UGRDQN import UGRDQN

__all__ = ["DQN", "UGRDQN"]
