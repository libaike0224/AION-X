"""基线 3：固定结构 GRU 循环网络（PyTorch CPU），残差读出 + 线性跳连。

结构（固定，不随数据变化）：
    h_t = GRU(y_t | h_{t-1})                 hidden = 64
    yhat_{t+1} = y_t + W * [h_t ; y_t] + b
训练：全部训练回合一次性整段 BPTT，Adam，固定 seed。
输入输出均做 z-score 归一化（统计量只来自训练回合）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class _GRUNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(obs_dim, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden + obs_dim, obs_dim)

    def forward(self, x):
        h, _ = self.gru(x)
        return x + self.head(torch.cat([h, x], dim=-1))


class GRUBaseline:
    def __init__(self, hidden: int = 64, epochs: int = 1000, lr: float = 5e-3, seed: int = 0):
        self.hidden = int(hidden)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.name = f"gru_rnn_h{self.hidden}"
        self.warmup = 1
        self.mu = None
        self.sd = None
        self.net = None

    def fit(self, episodes):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(self.seed)

        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        obs_dim = eps[0].shape[1]
        cat = np.concatenate(eps, axis=0)
        self.mu = cat.mean(axis=0)
        self.sd = cat.std(axis=0) + 1e-8

        X = torch.tensor((np.stack([e[:-1] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
        Y = torch.tensor((np.stack([e[1:] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)

        net = _GRUNet(obs_dim, self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = ((net(X) - Y) ** 2).mean()
            loss.backward()
            opt.step()
        self.net = net
        self.final_train_loss = float(loss.detach())
        return self

    def predict_episodes(self, episodes):
        if self.net is None:
            raise RuntimeError("call fit() first")
        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        with torch.no_grad():
            X = torch.tensor((np.stack([e[:-1] for e in eps]) - self.mu) / self.sd,
                             dtype=torch.float32)
            pr = self.net(X).numpy() * self.sd + self.mu        # (n_ep, L, obs_dim) 预测下标 1..L
        out = []
        for i, Y in enumerate(eps):
            P = np.full_like(Y, np.nan)
            P[1:] = pr[i]
            out.append(P)
        return out