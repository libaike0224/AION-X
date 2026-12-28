"""AX-MATH-00.10 基准环境：带未观测混杂的三阶段可切换稀疏线性动力学（H10）。

    x(t) = A1(phase)·x(t−1) + L(phase)·u(t) + ε(t),   ε(t) ~ N(0, σ²I)
    u(t) = a·u(t−1) + η(t)                              （潜变量，不可观测）

三个阶段的切换（结构改变 + 混杂开关）：
- P1（混杂开，ρ=0.7）：G1 = H8 基准图（自环 8 条 0.5；链 1←0,2←1,3←2,4←3,5←4 与汇边 6←5,7←5 各 0.40）。
- P2（混杂关，ρ=0.0）：结构切换 G2（链到 4；5←3, 6←4, 7←4）——没有潜变量混杂，「追加被动回合」应当够用。
- P3（混杂开，ρ=0.7）：结构切换 G3（链到 5；6←3, 7←4）——潜变量重新驱动 6、7，被动学习会被系统性偏置。

混杂固定作用在汇节点对 (6,7) 上（CONFOUNDED_PAIRS=((6,7),)），潜变量记忆 a=0.8。
干预接口：`sample_phase_interventional(phase, node, ...)` 持续随机化 do(x_node(t) ← ±1)。
所有图都是无环 DAG，谱半径 = 0.5 < 1（稳定）。
"""
from __future__ import annotations

import numpy as np

from aionx.envs.sparse_confounded import sample_confounded_episodes, sample_interventional_episode

D = 8
LAGS = (1,)
_SELF = 0.5
_CROSS = 0.40

CONFOUNDED_PAIRS = ((6, 7),)
RHO_ON = 0.7
RHO_OFF = 0.0
A_LATENT = 0.8
DO_VALUE = 1.0

_LINKS = {
    "P1": {(1, 0): _CROSS, (2, 1): _CROSS, (3, 2): _CROSS, (4, 3): _CROSS, (5, 4): _CROSS,
           (6, 5): _CROSS, (7, 5): _CROSS},
    "P2": {(1, 0): _CROSS, (2, 1): _CROSS, (3, 2): _CROSS, (4, 3): _CROSS,
           (5, 3): _CROSS, (6, 4): _CROSS, (7, 4): _CROSS},
    "P3": {(1, 0): _CROSS, (2, 1): _CROSS, (3, 2): _CROSS, (4, 3): _CROSS, (5, 4): _CROSS,
           (6, 3): _CROSS, (7, 4): _CROSS},
}

PHASE_NAMES = ("P1", "P2", "P3")
PHASE_RHO = {"P1": RHO_ON, "P2": RHO_OFF, "P3": RHO_ON}
PHASE_CONFOUNDED = {"P1": True, "P2": False, "P3": True}


def _build(name: str) -> np.ndarray:
    A1 = np.zeros((D, D))
    for i in range(D):
        A1[i, i] = _SELF
    for (i, j), w in _LINKS[name].items():
        A1[i, j] = w
    return A1


def build_graph_P1() -> np.ndarray:
    return _build("P1")


def build_graph_P2() -> np.ndarray:
    return _build("P2")


def build_graph_P3() -> np.ndarray:
    return _build("P3")


def phase_graph(phase) -> np.ndarray:
    """phase 可为 0/1/2 或 'P1'/'P2'/'P3'。"""
    name = PHASE_NAMES[int(phase)] if isinstance(phase, (int, np.integer)) else str(phase)
    return _build(name)


def phase_rho(phase) -> float:
    name = PHASE_NAMES[int(phase)] if isinstance(phase, (int, np.integer)) else str(phase)
    return float(PHASE_RHO[name])


def truth_mask(A1=None) -> np.ndarray:
    if A1 is None:
        A1 = build_graph_P1()
    return (np.asarray(A1, float) != 0.0)[None].astype(bool)


def spectral_radius(A1) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A1, float)))))


def sample_phase_passive(phase, n_ep, length, noise_std, seed):
    """某阶段的被动观测回合（潜变量 u 不进入观测）。"""
    A1 = phase_graph(phase)
    return sample_confounded_episodes(A1, n_ep, length, noise_std, seed=seed,
                                      pairs=CONFOUNDED_PAIRS, rho=phase_rho(phase),
                                      a_latent=A_LATENT)


def sample_phase_interventional(phase, node, length, noise_std, seed):
    """某阶段的持续随机化干预回合；返回 (ep, node)。"""
    A1 = phase_graph(phase)
    return sample_interventional_episode(A1, node, length, noise_std, seed=seed,
                                         pairs=CONFOUNDED_PAIRS, rho=phase_rho(phase),
                                         a_latent=A_LATENT, do_value=DO_VALUE)