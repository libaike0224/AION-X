"""基线评测用的回合采样器。

一个"回合"= 同一隐藏系统（同一组 params）+ 一个初值 x0 + 一条噪声流，跑 length 步。
训练回合与测试回合共享同一隐藏参数，但初值与噪声种子不同（未见初始条件）。
"""
from __future__ import annotations

import numpy as np

from ..envs.env import DynamicalEnv
from ..envs.generator import EnvGenerator
from ..envs.systems import SYSTEMS


def make_benchmark_system(family: str, seed: int, noise_std: float = 0.01, dt=None):
    """用 EnvGenerator 抽一个基准系统，返回隐藏参数（评价层用，不给学习器）。"""
    inst = EnvGenerator(0).make(family, seed=seed, noise_std=noise_std, dt=dt)
    return {"family": family, "params": inst.meta["params"], "seed": seed}


def sample_episodes(
    family: str,
    params,
    n_episodes: int,
    length: int,
    noise_std: float,
    dt: float,
    seed: int,
):
    """采样 n_episodes 个回合。

    返回:
        obs_list  : list[ndarray (length+1, obs_dim)]  仅含观测
        state_list: list[ndarray (length+1, state_dim)] 真实状态，仅供评价层/ oracle 校验
    """
    sysc = SYSTEMS[family]
    rng = np.random.default_rng(seed)
    obs_list, state_list = [], []
    for _ in range(n_episodes):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in sysc.x0_bounds])
        nseed = int(rng.integers(0, 2 ** 63 - 1))
        env = DynamicalEnv(family, params, x0, dt=dt, noise_std=noise_std, seed=nseed)
        obs = env.reset()
        ys = [obs.y.copy()]
        for _ in range(length):
            ys.append(env.step().observation.y.copy())
        obs_list.append(np.stack(ys))
        state_list.append(np.stack([t["x"] for t in env.audit_trace()]))
    return obs_list, state_list