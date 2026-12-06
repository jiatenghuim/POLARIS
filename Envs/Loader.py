# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@Project      : POLARIS
@File         : Loader.py
@Author       : Yunchar
@Description  : Discrete MiniGrid and Atari environment factory.
@Reference    : Farama MiniGrid and Arcade Learning Environment documentation.
"""

from types import SimpleNamespace

import gymnasium as gym

from Envs.Wrappers import FireResetWrapper, MiniGridImageWrapper, RawRewardWrapper


def make_env(config: SimpleNamespace, seed: int, evaluation: bool = False) -> gym.Env:
    """
    Construct single-frame uint8 observations and preserve true termination flags.
    Args:
        config: Environment family, ID, preprocessing, and time limits.
        seed: Independent action-space seed; reset seeds are applied by the administrator.
        evaluation: Disable training reward clipping for raw-score evaluation.
    Returns:
        Wrapped discrete-action Gymnasium environment.
    """
    kwargs = {}
    if config.max_episode_steps is not None:
        kwargs['max_episode_steps'] = config.max_episode_steps
    if config.family == 'minigrid':
        import minigrid  # noqa: F401
        from minigrid.wrappers import ImgObsWrapper
        if config.max_episode_steps is not None:
            # MiniGrid also terminates internally using max_steps. An outer
            # TimeLimit alone cannot extend its native horizon (N6 defaults to 120).
            kwargs['max_steps'] = config.max_episode_steps
        env = MiniGridImageWrapper(ImgObsWrapper(gym.make(config.env_id, **kwargs)))
    elif config.family == 'atari':
        import ale_py
        gym.register_envs(ale_py)
        env = gym.make(config.env_id, frameskip=1, repeat_action_probability=config.sticky_action_probability,
                       full_action_space=False, **kwargs)
        env = gym.wrappers.AtariPreprocessing(
            env, noop_max=config.noop_max, frame_skip=config.frame_skip, screen_size=84,
            terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
        if 'FIRE' in env.unwrapped.get_action_meanings():
            env = FireResetWrapper(env)
        env = RawRewardWrapper(env, clip_reward=config.clip_rewards and not evaluation)
    else:
        raise ValueError(f'Unsupported environment family: {config.family}')
    if not isinstance(env.action_space, gym.spaces.Discrete):
        env.close()
        raise TypeError('DQN requires discrete actions.')
    if config.family == 'atari' and config.stack_size != 4:
        env.close()
        raise ValueError('Atari configurations require four lazily reconstructed frames.')
    env.action_space.seed(seed)
    return env
