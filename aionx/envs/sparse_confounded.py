"""AX-MATH-00.8 基准环境：带未观测混杂（潜变量）的稀疏一阶线性动力学。

    x(t) = A1·x(t−1) + L·u(t) + ε(t),        ε(t) ~ N(0, σ²I)
    u_p(t) = a·u_p(t−1) + η_p(t),             η ~ N(0, I)   （潜变量，不可观测）

- 真值因果图 H8（滞后 1，D=8，共 15 条边）：
    自环 8 条（0.5）；交叉链 1←0, 2←1, 3←2, 4←3, 5←4（各 0.40）；两个汇节点 6←5, 7←5（各 0.40）。
    无环，谱半径 < 0.6。
- 混杂：一个潜变量 u 以载荷 ρ 同时驱动两个**汇节点** 6 和 7（CONFOUNDED_PAIRS=((6,7),)），
  潜变量有记忆（a=0.8）。因为 6、7 没有下游子节点，混杂效应不会沿真边扩散：
  被动 OLS 会把 u 的相关性当成边 6→7、7→6（伪边），影响局限在源节点 {6,7}。
- 干预接口：`sample_interventional_episode(..., node=j)` 持续随机化 do(x_j(t) ← ±1)，
  节点 j 的滞后列变成与 u、ε 无关的外生序列 → 源自 j 的边的系数可无偏估计。
"""
from __future__ import annotations

import numpy as np

D = 8
LAGS = (1,)
_SELF = 0.5
_CROSS = {(1, 0): 0.40, (2, 1): 0.40, (3, 2): 0.40, (4, 3): 0.40, (5, 4): 0.40,
          (6, 5): 0.40, (7, 5): 0.40}

CONFOUNDED_PAIRS = ((6, 7),)
RHO = 0.7          # 潜变量载荷 λ
A_LATENT = 0.8     # 潜变量 AR(1) 持续系数
DO_VALUE = 1.0     # 持续干预取值 ±DO_VALUE


def build_graph_H8() -> np.ndarray:
    A1 = np.zeros((D, D))
    for i in range(D):
        A1[i, i] = _SELF
    for (i, j), w in _CROSS.items():
        A1[i, j] = w
    return A1


def truth_mask(A1=None) -> np.ndarray:
    A1 = build_graph_H8() if A1 is None else np.asarray(A1, float)
    return (A1 != 0.0)[None].astype(bool)


def spectral_radius(A1) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A1, float)))))


def latent_loadings(n_dim: int = D, pairs=CONFOUNDED_PAIRS, rho: float = RHO) -> np.ndarray:
    L = np.zeros((n_dim, len(pairs)))
    for p, (i, j) in enumerate(pairs):
        L[i, p] = rho
        L[j, p] = rho
    return L


def sample_confounded_episodes(A1, n_ep, length, noise_std, seed, pairs=CONFOUNDED_PAIRS,
                               rho: float = RHO, a_latent: float = A_LATENT,
                               burn_in: int = 50, x0_scale: float = 0.5):
    """被动观测回合（潜变量 u 不进入观测）。"""
    A1 = np.asarray(A1, float)
    Dd = A1.shape[0]
    Lmat = latent_loadings(Dd, pairs=pairs, rho=rho)
    P = Lmat.shape[1]
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(n_ep):
        x = rng.normal(0.0, x0_scale, Dd)
        u = rng.normal(0.0, 1.0, P)
        for _ in range(burn_in):
            u = a_latent * u + rng.normal(0.0, 1.0, P)
            x = A1 @ x + Lmat @ u + noise_std * rng.normal(size=Dd)
        ep = np.zeros((length + 1, Dd))
        ep[0] = x
        for t in range(1, length + 1):
            u = a_latent * u + rng.normal(0.0, 1.0, P)
            x = A1 @ x + Lmat @ u + noise_std * rng.normal(size=Dd)
            ep[t] = x
        out.append(ep)
    return out


def sample_interventional_episode(A1, node, length, noise_std, seed, pairs=CONFOUNDED_PAIRS,
                                  rho: float = RHO, a_latent: float = A_LATENT,
                                  do_value: float = DO_VALUE):
    """持续随机化干预回合：每个时刻 do(x_node(t) ← ±do_value)，其余节点按动力学演化。
    返回 (ep, node)。"""
    A1 = np.asarray(A1, float)
    Dd = A1.shape[0]
    Lmat = latent_loadings(Dd, pairs=pairs, rho=rho)
    P = Lmat.shape[1]
    rng = np.random.default_rng(int(seed))
    s = rng.choice([-do_value, do_value], size=length + 1)
    u = rng.normal(0.0, 1.0, P)
    x_prev = rng.normal(0.0, 0.5, Dd)
    ep = np.zeros((length + 1, Dd))
    for t in range(length + 1):
        u = a_latent * u + rng.normal(0.0, 1.0, P)
        x_new = A1 @ x_prev + Lmat @ u + noise_std * rng.normal(size=Dd)
        x_new[int(node)] = s[t]
        ep[t] = x_new
        x_prev = x_new
    return ep, int(node)
