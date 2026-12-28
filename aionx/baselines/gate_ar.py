"""AX-MATH-00.7 对照基线：GateAR（00.6 连续门控 + L1 机制在线性 AR 上的同构版本）。

    ŵ_{d,i,j} = A_{d,i,j} · σ(α_{d,i,j} / T)
    loss = MSE(一步预测) + λ · mean(σ(α/T))
结构不存在离散开关：所有候选边都有一根被梯度与 L1 惩罚一起压的连续门控。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class GateARLearner:
    def __init__(self, obs_dim: int, lags=(1, 2), lam: float = 0.02, lr: float = 5e-3,
                 temp: float = 1.0, seed: int = 0):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(int(seed))
        self.D = int(obs_dim)
        self.lags = tuple(int(d) for d in lags)
        self.L = len(self.lags)
        self.lam = float(lam)
        self.lr = float(lr)
        self.temp = float(temp)
        self.A = nn.Parameter(torch.randn(self.L, self.D, self.D) / np.sqrt(self.D))
        self.alpha = nn.Parameter(torch.zeros(self.L, self.D, self.D))
        self.b = nn.Parameter(torch.zeros(self.D))
        self.mu = None
        self.sd = None
        self.opt = None
        self.gate_init_mean = None

    def gates(self):
        return torch.sigmoid(self.alpha / self.temp)

    def gate_stats(self):
        with torch.no_grad():
            g = self.gates().cpu().numpy()
        return {"mean": float(g.mean()), "q05": float(np.quantile(g, 0.05)), "q50": float(np.quantile(g, 0.5)),
                "q95": float(np.quantile(g, 0.95)), "frac_below_0.1": float((g < 0.1).mean()),
                "frac_above_0.5": float((g > 0.5).mean()), "frac_above_0.9": float((g > 0.9).mean()),
                "n": int(g.size)}

    @staticmethod
    def _design(episodes, lags):
        m = max(lags)
        Xs, Ys = [], []
        for e in episodes:
            e = np.asarray(e, dtype=np.float64)
            T = len(e)
            Xs.append(np.concatenate([e[m - d:T - d] for d in lags], axis=1))
            Ys.append(e[m:])
        return np.concatenate(Xs, axis=0), np.concatenate(Ys, axis=0)

    def fit(self, episodes, epochs: int, eval_cb=None):
        X, Y = self._design(episodes, self.lags)
        if self.mu is None:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-8
            self.opt = torch.optim.Adam([self.A, self.alpha, self.b], lr=self.lr)
            self.gate_init_mean = self.gate_stats()["mean"]
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        Yt = torch.tensor(Y, dtype=torch.float32)
        B = Xt.shape[0]
        curve = []
        for ep in range(int(epochs)):
            self.opt.zero_grad()
            W = self.A * self.gates()
            pred = torch.einsum("bdj,dij->bi", Xt.view(B, self.L, self.D), W) + self.b
            loss = ((pred - Yt) ** 2).mean() + self.lam * self.gates().mean()
            loss.backward()
            self.opt.step()
            if eval_cb is not None and (ep + 1) in eval_cb.get("at", set()):
                curve.append((ep + 1, eval_cb["fn"](self)))
        return curve

    def predict_episodes(self, episodes):
        m = max(self.lags)
        L, D = self.L, self.D
        with torch.no_grad():
            W = (self.A * self.gates()).numpy()
            b = self.b.numpy()
        out = []
        for e in episodes:
            e = np.asarray(e, dtype=np.float64)
            T = len(e)
            P = np.full_like(e, np.nan)
            Xr = np.stack([e[m - d:T - d] for d in self.lags], axis=1)   # (n,L,D)
            Xn = ((Xr.reshape(Xr.shape[0], L * D) - self.mu) / self.sd).reshape(Xr.shape)
            pred = np.einsum("ndj,dij->ni", Xn, W) + b
            P[m:] = pred
            out.append(P)
        return out

    def param_count(self) -> int:
        return int(self.A.numel() + self.alpha.numel() + self.b.numel())