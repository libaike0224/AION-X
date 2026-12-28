"""基线 2：固定阶线性自回归（向量 AR(p)），最小二乘闭式解 + 小岭正则。

y_t = c + sum_{k=1..p} W_k y_{t-k} + eps
"""
from __future__ import annotations

import numpy as np


class LinearAR:
    def __init__(self, order: int = 16, ridge: float = 1e-6):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = int(order)
        self.ridge = float(ridge)
        self.name = f"linear_ar_{self.order}"
        self.warmup = self.order
        self.W = None

    def _design(self, Y):
        """构造设计矩阵：行 t (t=p..T-1)，特征为 [y_{t-1},...,y_{t-p}, 1]，目标 y_t。"""
        Y = np.asarray(Y, dtype=float)
        p = self.order
        n = len(Y) - p
        lags = [Y[p - 1 - i: len(Y) - 1 - i] for i in range(p)]
        X = np.concatenate(lags + [np.ones((n, 1))], axis=1)
        Tgt = Y[p:]
        return X, Tgt

    def fit(self, episodes):
        Xs, Ts = zip(*(self._design(Y) for Y in episodes))
        X = np.concatenate(Xs, axis=0)
        T = np.concatenate(Ts, axis=0)
        A = X.T @ X + self.ridge * np.eye(X.shape[1])
        b = X.T @ T
        self.W = np.linalg.solve(A, b)
        return self

    def predict_episodes(self, episodes):
        if self.W is None:
            raise RuntimeError("call fit() first")
        out = []
        for Y in episodes:
            Y = np.asarray(Y, dtype=float)
            P = np.full_like(Y, np.nan)
            X, _ = self._design(Y)
            P[self.order:] = X @ self.W
            out.append(P)
        return out