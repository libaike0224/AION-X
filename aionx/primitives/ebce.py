"""AX-MATH-00.7 新计算原语 v3：EBCE-0.1（Evidence-Based Causal Edge，证据驱动因果边单元）。

模型（全观测线性延迟动力学）：
    x̂_i(t) = b_i + Σ_{d∈{1,2}} Σ_j S_{d,i,j} · W_{d,i,j} · x_j(t−d)

结构：
    S ∈ {0,1}^{L×D×D}，每条 (d,i,j) 是**离散假设**「边 j→i（延迟 d）存在」。
    从空图 S=0 出发；结构只能通过**离散加边/删边**改变，不存在连续门控、不被梯度压小。

证据（高斯 BIC，大样本下 ≈ −2·对数边际似然）：
    BIC_i(S) = n·log(RSS_i/n) + (k_i+1)·log n      （k_i = 该节点入边数；权重由闭式 OLS 给出）
    ΔBIC < 0  ⇔ 加这条边的证据 > 复杂度代价。
    对每个节点做贪心单步切换（加或删任意一条候选边），只接受 BIC 严格下降的移动，
    迭代到不动点。旧规则失效时（环境切换），原边因 BIC 变差被删除——即“反例检验”。

与 00.6（DCE-0.1）的区别：
- 00.6：g=σ(α/T)，与权重在同一梯度流里被 λ·mean(g) 整体压小（实测无选择性）；
- 00.7：S 是离散的；不存在“门控变小”——边要么在要么不在，删边必须给出 BIC 证据。
"""
from __future__ import annotations

import math

import numpy as np


def _design(episodes, lags):
    """把回合列表拼成一步预测设计矩阵：X 行 = [x(t−d1), ..., x(t−dL)]，Y 行 = x(t)。"""
    m = max(lags)
    Xs, Ys = [], []
    for e in episodes:
        e = np.asarray(e, dtype=np.float64)
        T = len(e)
        n = T - m
        blocks = [e[m - d:T - d] for d in lags]
        Xs.append(np.concatenate(blocks, axis=1))
        Ys.append(e[m:])
    return np.concatenate(Xs, axis=0), np.concatenate(Ys, axis=0)


def _ols(X, y, cols, ridge):
    """带截距的岭 OLS（截距不加罚）。返回 (weights(len(cols)), intercept, rss)。"""
    n = len(y)
    if cols:
        A = X[:, list(cols)]
        Xa = np.column_stack([A, np.ones(n)])
        G = Xa.T @ Xa
        G[:len(cols), :len(cols)] += ridge * np.eye(len(cols))
    else:
        Xa = np.ones((n, 1))
        G = Xa.T @ Xa
    w = np.linalg.solve(G, Xa.T @ y)
    r = y - Xa @ w
    return w[:-1], float(w[-1]), float(r @ r)


class EBCELearner:
    def __init__(self, obs_dim: int, lags=(1, 2), ridge: float = 1e-6, max_moves: int | None = None):
        self.D = int(obs_dim)
        self.lags = tuple(int(d) for d in lags)
        self.L = len(self.lags)
        self.n_cand = self.L * self.D
        self.ridge = float(ridge)
        self.S = np.zeros((self.L, self.D, self.D), dtype=bool)
        self.W = np.zeros((self.L, self.D, self.D))
        self.b = np.zeros(self.D)
        self.moves = []          # (node, op, d, j, delta_bic)
        self.max_moves = int(max_moves) if max_moves else self.L * self.D * self.D * 2

    # ---------- 结构 <-> 每节点候选激活向量 ----------
    def _act_of(self, i):
        act = np.zeros(self.n_cand, dtype=bool)
        for c in range(self.n_cand):
            act[c] = self.S[c // self.D, i, c % self.D]
        return act

    def _write_act(self, i, act):
        for c in range(self.n_cand):
            self.S[c // self.D, i, c % self.D] = bool(act[c])

    @staticmethod
    def _bic(X, y, cols, ridge):
        _, _, rss = _ols(X, y, cols, ridge)
        n = len(y)
        k = len(cols) + 1
        return n * math.log(rss / n + 1e-300) + k * math.log(n)

    def _search_node(self, i, X, y, act):
        cols = np.flatnonzero(act).tolist()
        cur = self._bic(X, y, cols, self.ridge)
        steps = 0
        while steps < self.max_moves:
            steps += 1
            best_val = cur
            best_c = None
            cand = list(range(self.n_cand))          # 加边和删边都是候选
            for c in cand:
                trial = act.copy()
                trial[c] = not trial[c]
                v = self._bic(X, y, np.flatnonzero(trial).tolist(), self.ridge)
                if v < best_val - 1e-9:
                    best_val = v
                    best_c = c
            if best_c is None:
                break
            op = "remove" if act[best_c] else "add"
            act[best_c] = not act[best_c]
            self.moves.append((i, op, best_c // self.D, best_c % self.D, float(best_val - cur)))
            cur = best_val
        return act

    def _refit_weights(self, X, Y):
        self.W = np.zeros((self.L, self.D, self.D))
        self.b = np.zeros(self.D)
        for i in range(self.D):
            cols = np.flatnonzero(self._act_of(i).astype(bool)).tolist()
            w, b, _ = _ols(X, Y[:, i], cols, self.ridge)
            for c, val in zip(cols, w):
                self.W[c // self.D, i, c % self.D] = val
            self.b[i] = b

    def fit(self, episodes, reset_structure: bool = False):
        """在当前结构 S 上做证据驱动贪心搜索（warm start），再闭式重估权重。"""
        if reset_structure:
            self.S[:] = False
        X, Y = _design(episodes, self.lags)
        for i in range(self.D):
            act = self._act_of(i)
            act = self._search_node(i, X, Y[:, i], act)
            self._write_act(i, act)
        self._refit_weights(X, Y)
        return self

    def predict_episodes(self, episodes):
        out = []
        m = max(self.lags)
        L, D = self.L, self.D
        for e in episodes:
            e = np.asarray(e, dtype=np.float64)
            T = len(e)
            P = np.full_like(e, np.nan)
            n = T - m
            X = np.concatenate([e[m - d:T - d] for d in self.lags], axis=1)
            pred = np.zeros((n, D))
            for d_idx in range(L):
                pred += X[:, d_idx * D:(d_idx + 1) * D] @ self.W[d_idx].T
            P[m:] = pred + self.b
            out.append(P)
        return out

    def param_count(self) -> int:
        return int(self.S.sum()) + self.D

    def edge_list(self):
        return [(int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(self.S))]


class OracleAR(EBCELearner):
    """固定结构（真值图）：只做闭式权重重估，作为上界参考。"""

    def __init__(self, S_true, lags=(1, 2), ridge: float = 1e-6):
        super().__init__(np.asarray(S_true).shape[1], lags, ridge)
        self.S = np.array(S_true, dtype=bool)

    def fit(self, episodes, reset_structure: bool = False):
        X, Y = _design(episodes, self.lags)
        self._refit_weights(X, Y)
        return self


class DenseAR(OracleAR):
    """稠密线性 AR(2)：所有候选边都在（S≡1），闭式 OLS。"""

    def __init__(self, obs_dim: int, lags=(1, 2), ridge: float = 1e-6):
        S = np.ones((len(lags), obs_dim, obs_dim), dtype=bool)
        super().__init__(S, lags, ridge)