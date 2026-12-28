"""AX-MATH-00.6 新计算原语 v2：DCE-0.1（Differentiable Causal Edges，可微延迟因果边单元）。

数学定义
--------
隐藏节点 i 的递归输入来自其他节点 j 的**带延迟有向边**：

    h_i(t) = tanh( W_x x_t + b + Σ_{d∈{1,2}} Σ_j (A^{(d)}_{ij} · g^{(d)}_{ij}) · h_j(t−d) )
    g^{(d)}_{ij} = σ( α^{(d)}_{ij} / T )        # 连续“存在度”门，0<g<1
    ŷ_{t+1} = x_t + head([h_t, x_t])

与 00.3（RGC-0.1）的区别：
- 结构不是先验/二值 mask，也不是事后离散增删边：g 与 A、W_x 在同一个梯度流里（同一 loss、同一 Adam）；
- 结构稀疏性来自加在 loss 上的惩罚 λ·mean(g)，边“活不活”由梯度决定，不是外部剪枝规则；
- 有向边带延迟（d=1,2），可表达二阶/记忆性关系。

消融：gate_mode="dense" → g≡1（同架构、无结构机制）；对照：标准 GRU（同预算）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class DelayedCausalCell(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 32, delays=(1, 2),
                 gate_mode: str = "learned", temp: float = 1.0, seed: int = 0):
        super().__init__()
        if gate_mode not in ("learned", "dense"):
            raise ValueError(f"unknown gate_mode: {gate_mode}")
        torch.manual_seed(int(seed))
        self.obs_dim = int(obs_dim)
        self.hidden = int(hidden)
        self.delays = tuple(int(d) for d in delays)
        self.D = len(self.delays)
        self.temp = float(temp)
        self.gate_mode = gate_mode
        self.A = nn.Parameter(torch.randn(self.D, self.hidden, self.hidden) / np.sqrt(self.hidden))
        if gate_mode == "learned":
            self.alpha = nn.Parameter(torch.zeros(self.D, self.hidden, self.hidden))
        else:
            self.register_buffer("alpha", torch.zeros(self.D, self.hidden, self.hidden))
        self.Wx = nn.Linear(self.obs_dim, self.hidden)
        self.bias = nn.Parameter(torch.zeros(self.hidden))
        self.head = nn.Linear(self.hidden + self.obs_dim, self.obs_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def gates(self) -> torch.Tensor:
        if self.gate_mode == "learned":
            return torch.sigmoid(self.alpha / self.temp)
        return torch.ones(self.D, self.hidden, self.hidden)

    def structure_penalty(self) -> torch.Tensor:
        if self.gate_mode == "learned":
            return self.gates().mean()
        return torch.zeros((), dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,T,D) → (B,T,D) 对 t 的下一时刻预测。"""
        B, T, _ = x.shape
        W = self.A * self.gates()                   # (D,H,H)
        xin = self.Wx(x) + self.bias                # (B,T,H)
        zero = torch.zeros(B, self.hidden)
        ring = [zero] * self.D
        outs = []
        for t in range(T):
            pre = xin[:, t]
            for d in range(self.D):
                pre = pre + ring[d] @ W[d].t()
            h = torch.tanh(pre)
            outs.append(h)
            ring = [h] + ring[:-1]
        H = torch.stack(outs, dim=1)
        return x + self.head(torch.cat([H, x], dim=-1))


class GRURefCell(nn.Module):
    """对照：标准 GRU（残差 + 跳连读出，与 00.2 一致）。"""

    def __init__(self, obs_dim: int, hidden: int = 32, seed: int = 0):
        super().__init__()
        torch.manual_seed(int(seed))
        self.gru = nn.GRU(obs_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden + obs_dim, obs_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def structure_penalty(self) -> torch.Tensor:
        return torch.zeros((), dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return x + self.head(torch.cat([h, x], dim=-1))


class SwitchLearner:
    """可连续训练（阶段 A → 阶段 B）的学习器封装，三种 kind：

    - "gru_fixed" : GRU 稠密对照（00.2 风格）
    - "dce_dense" : DCE 同架构、g≡1、无惩罚（消融）
    - "dce_struct": DCE，门控 + λ·mean(g) 稀疏惩罚（本原语）
    """

    KINDS = ("gru_fixed", "dce_dense", "dce_struct")

    def __init__(self, kind: str, obs_dim: int = 2, hidden: int = 32, seed: int = 0,
                 lr: float = 5e-3, lam: float = 0.0, temp: float = 1.0):
        if kind not in self.KINDS:
            raise ValueError(f"unknown kind: {kind}")
        self.kind = kind
        self.name = kind
        self.lr = float(lr)
        self.lam = float(lam)
        self.mu = None
        self.sd = None
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if kind == "gru_fixed":
            self.model = GRURefCell(obs_dim, hidden, seed=seed)
        else:
            self.model = DelayedCausalCell(
                obs_dim, hidden, delays=(1, 2),
                gate_mode="learned" if kind == "dce_struct" else "dense",
                temp=float(temp), seed=seed)
        self.gate_init_mean = self.gate_stats()["mean"] if hasattr(self.model, "gates") else None
        self.opt = None
        self.last_train_loss = None

    def _tensors(self, episodes):
        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        X = torch.tensor((np.stack([e[:-1] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
        Y = torch.tensor((np.stack([e[1:] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
        return X, Y

    def fit(self, episodes, epochs: int, eval_cb=None):
        """继续（或首次）训练 epochs 轮。首次调用用该批回合定 z-score 统计量（之后固定）。"""
        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        if self.mu is None:
            cat = np.concatenate(eps, axis=0)
            self.mu = cat.mean(axis=0)
            self.sd = cat.std(axis=0) + 1e-8
            self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        X, Y = self._tensors(eps)
        curve = []
        for ep in range(int(epochs)):
            self.opt.zero_grad()
            loss = ((self.model(X) - Y) ** 2).mean()
            if self.lam > 0.0:
                loss = loss + self.lam * self.model.structure_penalty()
            loss.backward()
            self.opt.step()
            self.last_train_loss = float(loss.detach())
            if eval_cb is not None and (ep + 1) in eval_cb.get("at", set()):
                curve.append((ep + 1, eval_cb["fn"](self)))
        return curve

    def predict_episodes(self, episodes):
        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        with torch.no_grad():
            X = torch.tensor((np.stack([e[:-1] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
            pr = self.model(X).numpy() * self.sd + self.mu
        out = []
        for i, Y in enumerate(eps):
            P = np.full_like(Y, np.nan)
            P[1:] = pr[i]
            out.append(P)
        return out

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def gate_stats(self) -> dict:
        if not hasattr(self.model, "gates"):
            return {"kind": "no_gates"}
        with torch.no_grad():
            g = self.model.gates().cpu().numpy()
        return {"mean": float(g.mean()), "frac_below_0.1": float((g < 0.1).mean()),
                "frac_above_0.9": float((g > 0.9).mean()), "n": int(g.size),
                "frac_above_0.5": float((g > 0.5).mean()),
                "q05": float(np.quantile(g, 0.05)), "q50": float(np.quantile(g, 0.5)),
                "q95": float(np.quantile(g, 0.95))}