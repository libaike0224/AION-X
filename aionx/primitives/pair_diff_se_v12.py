"""AX-MATH-00.24-STATCAL v1.2：受限模型（Freedman–Lane）episode 块 sign-flip max-T 置换。

协议 v1.2 B3：
    每个回归 y = X β + ε，被检列为 k（lag2 的 x_j(t−2)）；
    受限模型 X0 = X 去掉第 k 列： y = X0 γ + ε0 → γ̂, e0 = y − X0 γ̂
    每次置换： y* = X0 γ̂ + s_g · e0  （s_g 为全局 episode 块符号，同一块在所有回归共享）
    重拟合完整模型 X： β* = (X'X)^+ X'y*，IID-OLS 标准误，得 t*_k
    对该 run 全部源 j∈clean、全部 pair (a<b)∈M 取单一全局 T* = max |t*_k|。

与 pilot（unrestricted 残差）版的区别：本模块严格先施加受限零假设再生成 y*。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.pair_diff_se import _design


def _restricted_reg(eps, gids, a, b, j, ctrl_nodes, lags):
    """构造单个回归并预计算受限拟合与逐 episode 充分统计量；返回 dict 或 None。"""
    X, y, eid = _design(eps, gids, a, b, j, ctrl_nodes, lags)
    if X.shape[0] == 0:
        return None
    lags = tuple(int(d) for d in lags)
    k = 1 + lags.index(lags[-1])
    n, p = X.shape
    if n < p + 8:
        return None
    X0 = np.delete(X, k, axis=1)
    B0 = np.linalg.pinv(X0.T @ X0)
    gamma = B0 @ (X0.T @ y)
    yhat0 = X0 @ gamma
    e0 = y - yhat0
    A = X.T @ X
    Ainv = np.linalg.pinv(A)
    gids_u = sorted(set(int(g) for g in eid))
    per = []
    for g in gids_u:
        idx = eid == g
        Xg = X[idx]
        per.append({
            "g": int(g),
            "Xtyh": Xg.T @ yhat0[idx],
            "Xe0": Xg.T @ e0[idx],
            "yh2": float(yhat0[idx] @ yhat0[idx]),
            "ye": float(yhat0[idx] @ e0[idx]),
            "e2": float(e0[idx] @ e0[idx]),
        })
    return {"A": A, "Ainv": Ainv, "k": k, "n": n, "p": p, "per": per,
            "check_orth": float(np.max(np.abs(X0.T @ e0)))}


def restricted_perm_max_abs_t(passive_eps, do_eps, susp, clean_nodes, lags=(1, 2),
                              n_perm=2000, seed=0):
    """受限 Freedman–Lane episode 块 sign-flip，返回长度 n_perm 的全局 max|t*|。"""
    susp = sorted(int(x) for x in susp)
    clean_nodes = sorted(int(x) for x in clean_nodes)
    P = len(passive_eps)
    G = P + max(clean_nodes) + 1 if clean_nodes else P
    regs = []
    for j in clean_nodes:
        ctrl = [k for k in clean_nodes if k != j]
        eps = list(passive_eps) + list(do_eps[j])
        gids = list(range(P)) + [P + j] * len(do_eps[j])
        for x in range(len(susp)):
            for y in range(x + 1, len(susp)):
                st = _restricted_reg(eps, gids, susp[x], susp[y], j, ctrl, lags)
                if st is not None:
                    regs.append(st)
    if not regs:
        return np.zeros(0)
    rng = np.random.default_rng(int(seed))
    S = (rng.integers(0, 2, size=(G, int(n_perm))) * 2 - 1).astype(float)
    Tmax = np.zeros(int(n_perm))
    for st in regs:
        Ainv, k, n, p = st["Ainv"], st["k"], st["n"], st["p"]
        bstar = np.zeros((p, int(n_perm)))
        yy = np.zeros(int(n_perm))
        for pr in st["per"]:
            s = S[pr["g"], :]
            bstar += pr["Xtyh"][:, None] + pr["Xe0"][:, None] * s[None, :]
            yy += pr["yh2"] + pr["e2"] + 2.0 * pr["ye"] * s
        beta = Ainv @ bstar
        rss = np.maximum(yy - np.sum(beta * bstar, axis=0), 1e-12)
        sig2 = rss / max(n - p, 1)
        se = np.sqrt(np.maximum(sig2 * float(Ainv[k, k]), 1e-24))
        Tmax = np.maximum(Tmax, np.abs(beta[k] / se))
    return Tmax
