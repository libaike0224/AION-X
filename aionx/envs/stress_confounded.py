"""AX-MATH-00.16 压力基准环境：拓扑压力族（多混杂对 / 循环切换 / 二阶滞后）。

三个压力配置（同一个生成器，只换 spec）：
    C1 「双混杂对 + D=12 + 4 阶段」：混杂对 (6,7) 与 (10,11) 各由独立潜变量驱动（rho=0.7）；
        四阶段结构各不同，混杂开/关/开/关：P1(on) → P2(off) → P3(on) → P4(off)。
    C2 「循环切换 + D=8 + 4 阶段」：单混杂对 (6,7)；P1(on) → P2(off) → P3(on) → P4(off, 回到 P1 结构 G1)，
        测试「结构回切到旧拓扑」时能否重新适配。
    C3 「二阶滞后 L=2 + D=8 + 3 阶段」：单混杂对；真值同时含滞后 1（0.40）与滞后 2（0.25）边；
        P1(on) → P2(off) → P3(on)。

动力学（L = len(lags)）：
    x(t) = Σ_{d=1..L} A_d · x(t−d) + Lmat · u(t) + ε(t)        ε ~ N(0, σ²I)
    u_p(t) = a · u_p(t−1) + η_p(t)                              η ~ N(0, I)  （潜变量，不可观测）
混杂对 ((a_p, b_p), ...) 每个配对一个独立潜变量（载荷 rho 同时加在两个汇节点上）；
所有图都是无环 DAG，谱半径 < 1（见 spectral_radius）。
干预接口：`sample_passive` 被动回合；`sample_interventional(name, phase, node, ...)` 持续随机化
do(x_node(t) ← ±1) 持续整段。
"""
from __future__ import annotations

import numpy as np

DEFAULT_NOISE = 0.1
DEFAULT_LENGTH = 200
SELF_W = 0.5
CROSS_W = 0.40
LAG2_W = 0.25
RHO_ON = 0.7
RHO_OFF = 0.0
A_LATENT = 0.8
DO_VALUE = 1.0
BURN_IN = 60

# ---- 图定义：(i, j) 表示 j → i ----
_C1_P1 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 5), (8, 5), (9, 8), (10, 9), (11, 9)]
_C1_P2 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 3), (6, 4), (7, 4), (8, 4), (9, 8), (10, 9), (11, 9)]
_C1_P3 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 3), (7, 4), (8, 5), (9, 8), (10, 9), (11, 8)]
_C1_P4 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 3), (7, 5), (8, 5), (9, 8), (10, 8), (11, 9)]

_C2_P1 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 5)]
_C2_P2 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 3), (6, 4), (7, 4)]
_C2_P3 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 3), (7, 4)]
_C2_P4 = list(_C2_P1)                     # 循环：回到 P1 的结构

_C3_L1_P1 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 5)]
_C3_L2_P1 = [(2, 0), (4, 2), (5, 3), (7, 4)]
_C3_L1_P2 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 3), (6, 4), (7, 4)]
_C3_L2_P2 = [(2, 0), (4, 1), (5, 2), (6, 3)]
_C3_L1_P3 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 3), (7, 4)]
_C3_L2_P3 = [(2, 0), (4, 2), (5, 3), (6, 4)]


def _phase(edges, rho, edges_l2=None):
    return {"edges": tuple(edges), "edges_l2": tuple(edges_l2 or ()), "rho": float(rho)}


SPECS = {
    "C1": {"name": "C1", "desc": "双混杂对 + D=12 + 4 阶段（混杂 开/关/开/关）",
           "D": 12, "lags": (1,), "pairs": ((6, 7), (10, 11)),
           "phases": (
               _phase(_C1_P1, RHO_ON),
               _phase(_C1_P2, RHO_OFF),
               _phase(_C1_P3, RHO_ON),
               _phase(_C1_P4, RHO_OFF),
           )},
    "C2": {"name": "C2", "desc": "循环切换 + D=8 + 4 阶段（P4 回到 P1 的 G1 结构，混杂关闭）",
           "D": 8, "lags": (1,), "pairs": ((6, 7),),
           "phases": (
               _phase(_C2_P1, RHO_ON),
               _phase(_C2_P2, RHO_OFF),
               _phase(_C2_P3, RHO_ON),
               _phase(_C2_P4, RHO_OFF),      # 回到 G1 结构；混杂关闭（见协议 §6 设计探索）
           )},
    "C3": {"name": "C3", "desc": "二阶滞后 L=2 + D=8 + 3 阶段（滞后1 0.40 + 滞后2 0.25）",
           "D": 8, "lags": (1, 2), "pairs": ((6, 7),),
           "phases": (
               _phase(_C3_L1_P1, RHO_ON, _C3_L2_P1),
               _phase(_C3_L1_P2, RHO_OFF, _C3_L2_P2),
               _phase(_C3_L1_P3, RHO_ON, _C3_L2_P3),
           )},
}


# ---- C4：m=4 共因子组（4 个节点共享同一潜变量；载荷 0.7 同时加在 {4,5,6,7} 上）----
_C4_L1 = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 3), (6, 2), (7, 3)]
_C4_P1_L2 = [(4, 1), (6, 0), (7, 2)]
_C4_P2_L2 = [(4, 1), (5, 2), (6, 0), (7, 2)]
_C4_P3_L2 = [(4, 1), (5, 2), (6, 1), (7, 2)]

SPECS["C4"] = {"name": "C4", "desc": "m=4 共因子组 + D=8 + L=2 + 3 阶段（4 节点共享同一潜变量）",
               "D": 8, "lags": (1, 2), "pairs": ((4, 5, 6, 7),),
               "phases": (
                   _phase(_C4_L1, RHO_ON, _C4_P1_L2),
                   _phase(_C4_L1, RHO_OFF, _C4_P2_L2),
                   _phase(_C4_L1, RHO_ON, _C4_P3_L2),
               )}

# 00.23 新增压力族 C4 不并入 SPEC_NAMES（保持 00.20–00.22 实验 sc.SPEC_NAMES 口径不变）
SPEC_NAMES = ("C1", "C2", "C3")
SPEC_NAMES_23 = SPEC_NAMES + ("C4",)


def spec(name: str) -> dict:
    return SPECS[str(name)]


def obs_dim(name: str) -> int:
    return int(SPECS[str(name)]["D"])


def lags_of(name: str) -> tuple:
    return tuple(SPECS[str(name)]["lags"])


def phase_names(name: str) -> tuple:
    return tuple(f"P{i + 1}" for i in range(len(SPECS[str(name)]["phases"])))


def phase_index(name: str, phase) -> int:
    if isinstance(phase, (int, np.integer)):
        return int(phase)
    return phase_names(name).index(str(phase))


def phase_rho(name: str, phase) -> float:
    return float(SPECS[str(name)]["phases"][phase_index(name, phase)]["rho"])


def phase_matrices(name: str, phase) -> list:
    """返回 [A_1, ..., A_L]（每个 D×D；对角为自环 0.5，非对角为给定边权重）。"""
    sp = SPECS[str(name)]
    D = int(sp["D"])
    lags = tuple(sp["lags"])
    ph = sp["phases"][phase_index(name, phase)]
    mats = []
    for k, lag in enumerate(lags):
        A = np.zeros((D, D))
        if lag == 1:
            for i in range(D):
                A[i, i] = SELF_W
            for (i, j) in ph["edges"]:
                A[i, j] = CROSS_W
        elif lag == 2:
            for (i, j) in ph["edges_l2"]:
                A[i, j] = LAG2_W
        mats.append(A)
    return mats


def truth_mask(name: str, phase) -> np.ndarray:
    """(L, D, D) bool 真值：A_d 非零即边。"""
    return np.stack([(A != 0.0) for A in phase_matrices(name, phase)], axis=0)


def spectral_radius(name: str, phase) -> float:
    """多滞后伴随矩阵的谱半径。"""
    mats = phase_matrices(name, phase)
    L = len(mats)
    D = mats[0].shape[0]
    if L == 1:
        return float(np.max(np.abs(np.linalg.eigvals(mats[0]))))
    comp = np.zeros((L * D, L * D))
    for k, A in enumerate(mats):
        comp[:D, k * D:(k + 1) * D] = A
    for k in range(1, L):
        comp[k * D:(k + 1) * D, (k - 1) * D:k * D] = np.eye(D)
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def _loadings(D: int, pairs, rho: float) -> np.ndarray:
    """每个「组」（tuple 长度 ≥2）加载一个独立潜变量：组内每个节点载荷均为 rho。"""
    Lm = np.zeros((D, len(pairs)))
    for p, grp in enumerate(pairs):
        for node in grp:
            Lm[int(node), p] = rho
    return Lm


def _step(mats, hist, t, Lmat, u, noise_std, rng):
    """hist 形状 (n_total, D)；返回 x(t)（写入调用方）。"""
    D = mats[0].shape[0]
    x = Lmat @ u + noise_std * rng.normal(size=D)
    for k, A in enumerate(mats):
        x = x + A @ hist[t - 1 - k]
    return x


def sample_passive(name: str, phase, n_ep: int, length: int, noise_std: float, seed: int,
                   burn_in: int = BURN_IN, x0_scale: float = 0.5) -> list:
    """某阶段的被动观测回合（潜变量 u 不进入观测）。返回 n_ep 个 (length+1, D) 数组。"""
    sp = SPECS[str(name)]
    mats = phase_matrices(name, phase)
    D = int(sp["D"])
    rho = phase_rho(name, phase)
    Lmat = _loadings(D, sp["pairs"], rho)
    L = len(mats)
    P = Lmat.shape[1]
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(n_ep):
        n_total = burn_in + length + 1
        hist = np.zeros((n_total, D))
        hist[:L] = rng.normal(0.0, x0_scale, (L, D))
        u = rng.normal(0.0, 1.0, P)
        for t in range(L, n_total):
            u = A_LATENT * u + rng.normal(0.0, 1.0, P)
            hist[t] = _step(mats, hist, t, Lmat, u, noise_std, rng)
        out.append(hist[burn_in:].copy())
    return out


def sample_interventional(name: str, phase, node: int, length: int, noise_std: float,
                          seed: int, do_value: float = DO_VALUE) -> tuple:
    """持续随机化干预回合 do(x_node(t) ← ±do_value)；返回 (ep, node)。"""
    sp = SPECS[str(name)]
    mats = phase_matrices(name, phase)
    D = int(sp["D"])
    rho = phase_rho(name, phase)
    Lmat = _loadings(D, sp["pairs"], rho)
    P = Lmat.shape[1]
    rng = np.random.default_rng(int(seed))
    s = rng.choice([-do_value, do_value], size=length + 1)
    u = rng.normal(0.0, 1.0, P)
    n_total = length + 1
    L = len(mats)
    hist = np.zeros((n_total + L, D))
    hist[:L] = rng.normal(0.0, 0.5, (L, D))
    ep = np.zeros((n_total, D))
    for idx in range(n_total):
        t = L + idx
        u = A_LATENT * u + rng.normal(0.0, 1.0, P)
        x = Lmat @ u + noise_std * rng.normal(size=D)
        for k in range(L):
            x = x + mats[k] @ hist[t - 1 - k]
        x[int(node)] = s[idx]
        hist[t] = x
        ep[idx] = x
    return ep, int(node)