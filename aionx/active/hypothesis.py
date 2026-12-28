"""AX-MATH-00.4：候选规律集合（假设网格）与一步预测。

网格覆盖阻尼振子 (omega, gamma) 的参数范围；每个候选都是一个"规律假设"。
学习器用观测数据在这些假设上维护后验。
"""
from __future__ import annotations

import numpy as np

from ..envs.integrators import rk4_step
from ..envs.systems import SYSTEMS

DEFAULT_OMEGAS = np.round(np.arange(0.8, 2.0 + 1e-9, 0.1), 4)      # 13 个
DEFAULT_GAMMAS = np.round(np.arange(0.05, 0.3 + 1e-9, 0.025), 4)    # 11 个


class HypothesisGrid:
    def __init__(self, dt: float, family: str = "oscillator",
                 omegas=DEFAULT_OMEGAS, gammas=DEFAULT_GAMMAS):
        self.family = family
        self.sys = SYSTEMS[family]
        self.dt = float(dt)
        self.omegas = np.asarray(omegas, dtype=float)
        self.gammas = np.asarray(gammas, dtype=float)
        self.grid = np.array([(w, g) for w in self.omegas for g in self.gammas], dtype=float)
        self.n = int(self.grid.shape[0])

    def index_of(self, theta) -> int:
        hits = np.flatnonzero(np.all(np.isclose(self.grid, np.asarray(theta, dtype=float)), axis=1))
        return int(hits[0]) if hits.size else -1

    def predict_all(self, y, action=None) -> np.ndarray:
        """对每个候选一步预测下一状态：RK4 一步；若 action=(dim,val) 则覆盖该维（与 env.step 的 do 语义一致）。"""
        y = np.asarray(y, dtype=float)
        P = np.empty((self.n, y.shape[0]), dtype=float)
        for i in range(self.n):
            yn = rk4_step(self.sys.drift, y, self.grid[i], 0.0, self.sys.control_matrix, self.dt)
            if action is not None:
                yn[int(action[0])] = float(action[1])
            P[i] = yn
        return P

    def loglik_increment(self, y, action, y_next, noise_std: float) -> np.ndarray:
        """逐候选的对数似然增量（高斯观测噪声，plug-in：用观测 y 代替真实状态）。"""
        P = self.predict_all(y, action)
        resid = ((np.asarray(y_next, dtype=float)[None, :] - P) ** 2).sum(axis=1)
        return -0.5 * resid / (float(noise_std) ** 2)

    @staticmethod
    def posterior(logw) -> np.ndarray:
        lw = np.asarray(logw, dtype=float)
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def map_index(self, logw) -> int:
        return int(np.argmax(self.posterior(logw)))