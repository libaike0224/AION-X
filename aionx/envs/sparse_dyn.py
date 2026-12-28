"""AX-MATH-00.7 基准环境：稀疏可切换线性动力学（带已知真值因果图）。

x(t) = A1 x(t−1) + A2 x(t−2) + ε_t,  ε_t ~ N(0, σ² I),  x ∈ R^8, 全观测。

真值图（候选边 = 2 个延迟 × 8×8 = 128 条有向边）：
- 阶段 A：8 条自环(滞后1) + 8 条环形交叉边(滞后1) + 3 条滞后2 边 = 19 条；
- 阶段 B：自环保留；保留 4 条交叉边(lag1) 与 1 条 lag2 边；
          删 4 条 A 独有的 lag1 边与 2 条 lag2 边；新增 4 条 lag1 边与 2 条 lag2 边。
- 共享 13 条，A 独有 6 条，B 独有 6 条。
"""
from __future__ import annotations

import numpy as np

D = 8
LAGS = (1, 2)

_SELF = 0.5

_CROSS_A = {(1, 0): 0.40, (2, 1): -0.35, (3, 2): 0.35, (4, 3): 0.45,
            (5, 4): 0.40, (6, 5): 0.35, (7, 6): 0.30, (0, 7): 0.30}
_LAG2_A = {(2, 0): 0.30, (5, 3): -0.25, (7, 1): 0.25}

_CROSS_B = {(2, 1): -0.35, (4, 3): 0.45, (6, 5): 0.35, (0, 7): 0.30,
            (1, 3): 0.40, (5, 2): 0.35, (7, 4): 0.35, (2, 6): -0.30}
_LAG2_B = {(5, 3): -0.25, (3, 7): 0.30, (6, 2): -0.25}


def _build(cross, lag2):
    A1 = np.zeros((D, D))
    A2 = np.zeros((D, D))
    for i in range(D):
        A1[i, i] = _SELF
    for (i, j), w in cross.items():
        A1[i, j] = w
    for (i, j), w in lag2.items():
        A2[i, j] = w
    return A1, A2


def build_graph_A():
    return _build(_CROSS_A, _LAG2_A)


def build_graph_B():
    return _build(_CROSS_B, _LAG2_B)


def spectral_radius(A1, A2):
    """伴随矩阵 [[A1, A2], [I, 0]] 的谱半径；< 1 才稳定。"""
    D_ = A1.shape[0]
    M = np.block([[np.asarray(A1, float), np.asarray(A2, float)],
                  [np.eye(D_), np.zeros((D_, D_))]])
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def graph_to_mask(A1, A2):
    """(2, D, D) bool 结构掩码；S[0]=滞后1（A1）, S[1]=滞后2（A2）。"""
    A1 = np.asarray(A1, float)
    A2 = np.asarray(A2, float)
    return np.stack([A1 != 0.0, A2 != 0.0]).astype(bool)


def sample_episodes(A1, A2, n_ep, length, noise_std, seed, burn_in=50, x0_scale=0.5):
    """返回 list[np.ndarray(shape=(length+1, D))]；ep[t] = x(t)，t=0..length。"""
    A1 = np.asarray(A1, float)
    A2 = np.asarray(A2, float)
    Dd = A1.shape[0]
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(n_ep):
        x_prev = rng.normal(0.0, x0_scale, Dd)
        x_cur = rng.normal(0.0, x0_scale, Dd)
        for _ in range(burn_in):
            x_prev, x_cur = x_cur, A1 @ x_cur + A2 @ x_prev + noise_std * rng.normal(size=Dd)
        ep = np.zeros((length + 1, Dd))
        ep[0] = x_cur
        for t in range(1, length + 1):
            x_prev, x_cur = x_cur, A1 @ x_cur + A2 @ x_prev + noise_std * rng.normal(size=Dd)
            ep[t] = x_cur
        out.append(ep)
    return out