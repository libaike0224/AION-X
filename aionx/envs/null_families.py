"""AX-MATH-00.24-STATCAL null 族生成器（协议 v1.0 §3）。

骨架同 00.23 `stress_confounded`（lag1 交叉 0.40、lag1 自环 0.5、3 阶段 rho=[0.7,0,0.7]、
AR(1) a=0.8 潜变量），但**全部 lag2 交叉边置空**（真值中零 lag2 边），参数化：
    m（共因子组大小） / h（载荷异质幅度） / sigma_obs（额外观测噪声） / D。

- 载荷：组内节点 λ_k = 0.7·(1+δ_k)，δ_k ~ U[−h, h]（由固定种子 20261228+1000D+100m+round(1000h) 决定）；
  h=0 时 λ_k = 0.7 严格（不依赖 RNG）。
- 观测噪声：x_obs = x + ε, ε ~ N(0, sigma_obs^2)；被 do 的节点观测值精确为 ±1（与 00.23 一致）。
- 干预接口：sample_interventional 持续随机化 do(x_node(t) ← ±1) 覆盖整段。

N0..N7 见 SPECS；N8 是 null 变体之外的对照占位（不在本模块生成，功效集直接用 stress_confounded C4）。
"""
from __future__ import annotations

import numpy as np

BASE_NOISE = 0.1
SELF_W = 0.5
CROSS_W = 0.40
RHO_ON = 0.7
RHO_OFF = 0.0
A_LATENT = 0.8
BURN_IN = 60
DO_VALUE = 1.0
LAMBDA_BASE = 0.7

_L1_BASE = [(1, 0), (2, 1), (3, 2), (4, 3), (5, 3), (6, 2), (7, 3)]
_L1_EXT = [(8, 7), (9, 8), (10, 9), (11, 10)]
RHO_SCHEDULE = (RHO_ON, RHO_OFF, RHO_ON)   # 3 阶段：开/关/开


def lag1_edges(D: int) -> tuple:
    edges = list(_L1_BASE)
    if D > 8:
        edges += [e for e in _L1_EXT if e[0] < D]
    return tuple(edges)


def group_nodes(D: int, m: int) -> tuple:
    """共因子组：取最后 m 个节点（D=8,m=4 → (4,5,6,7)，与 C4 组一致）。"""
    return tuple(range(int(D) - int(m), int(D)))


def loadings(D: int, m: int, h: float) -> np.ndarray:
    lam = np.zeros(int(D))
    grp = group_nodes(D, m)
    if float(h) == 0.0:
        lam[list(grp)] = LAMBDA_BASE
        return lam
    rng = np.random.default_rng(20261228 + 1000 * int(D) + 100 * int(m) + int(round(1000 * float(h))))
    for k in grp:
        lam[int(k)] = LAMBDA_BASE * (1.0 + rng.uniform(-float(h), float(h)))
    return lam


def phase_matrices(D: int, phase: int) -> list:
    """返回 [A1, A2]；A1 = 自环 0.5 + lag1 交叉边；A2 全零（null）。"""
    D = int(D)
    A1 = np.zeros((D, D))
    for i in range(D):
        A1[i, i] = SELF_W
    for (i, j) in lag1_edges(D):
        A1[i, j] = CROSS_W
    A2 = np.zeros((D, D))
    return [A1, A2]


def phase_rho(phase: int) -> float:
    return float(RHO_SCHEDULE[int(phase)])


def truth_mask(D: int) -> np.ndarray:
    """(L, D, D) bool：lag1 真边 + 零 lag2 边（所有阶段同构）。"""
    mats = phase_matrices(D, 0)
    return np.stack([(A != 0.0) for A in mats], axis=0)


SPECS = {
    "N0": {"m": 2, "h": 0.0, "sigma_obs": 0.1, "D": 8},
    "N1": {"m": 3, "h": 0.0, "sigma_obs": 0.1, "D": 8},
    "N2": {"m": 4, "h": 0.0, "sigma_obs": 0.1, "D": 8},
    "N3": {"m": 6, "h": 0.0, "sigma_obs": 0.1, "D": 8},
    "N4": {"m": 4, "h": 0.0, "sigma_obs": 0.1, "D": 12},
    "N5": {"m": 4, "h": 0.05, "sigma_obs": 0.1, "D": 8},
    "N6": {"m": 4, "h": 0.10, "sigma_obs": 0.1, "D": 8},
    "N7": {"m": 4, "h": 0.0, "sigma_obs": 0.3, "D": 8},
}


def _loadings_phase(D, m, h, phase):
    """返回 D×1 的载荷列：组内节点 0.7(1+δ)·rho（rho 为 0 时整列 0）。"""
    lam = loadings(D, m, h)
    return lam * (phase_rho(phase) / LAMBDA_BASE)


def sample_passive(D: int, m: int, h: float, sigma_obs: float, phase: int,
                   n_ep: int, length: int, seed: int, noise_std: float = BASE_NOISE,
                   burn_in: int = BURN_IN, x0_scale: float = 0.5) -> list:
    mats = phase_matrices(D, phase)
    D = int(D)
    lam = _loadings_phase(D, m, h, phase)
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(int(n_ep)):
        n_total = burn_in + length + 1
        hist = np.zeros((n_total, D))
        hist[:2] = rng.normal(0.0, x0_scale, (2, D))
        u = float(rng.normal(0.0, 1.0))
        obs = np.zeros((length + 1, D))
        for t in range(2, n_total):
            u = A_LATENT * u + float(rng.normal(0.0, 1.0))
            x = lam * u + noise_std * rng.normal(size=D) + mats[0] @ hist[t - 1] + mats[1] @ hist[t - 2]
            hist[t] = x
        seg = hist[burn_in + 0: burn_in + length + 1]
        obs = seg + float(sigma_obs) * rng.normal(size=seg.shape)
        out.append(obs)
    return out


def sample_interventional(D: int, m: int, h: float, sigma_obs: float, phase: int, node: int,
                          length: int, seed: int, noise_std: float = BASE_NOISE,
                          do_value: float = DO_VALUE) -> tuple:
    mats = phase_matrices(D, phase)
    D = int(D)
    lam = _loadings_phase(D, m, h, phase)
    rng = np.random.default_rng(int(seed))
    s = rng.choice([-do_value, do_value], size=length + 1)
    n_total = length + 1
    hist = np.zeros((n_total + 2, D))
    hist[:2] = rng.normal(0.0, 0.5, (2, D))
    u = float(rng.normal(0.0, 1.0))
    ep = np.zeros((n_total, D))
    for idx in range(n_total):
        t = 2 + idx
        u = A_LATENT * u + float(rng.normal(0.0, 1.0))
        x = lam * u + noise_std * rng.normal(size=D) + mats[0] @ hist[t - 1] + mats[1] @ hist[t - 2]
        x[int(node)] = s[idx]
        hist[t] = x
        ep[idx] = hist[t] + float(sigma_obs) * rng.normal(size=D)
        ep[idx, int(node)] = s[idx]
    return ep, int(node)
