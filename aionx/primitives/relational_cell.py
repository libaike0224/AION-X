"""AX-MATH-00.3 新计算原语候选：RGC-0.1 关系图门控单元。

数学定义（v0.1）
----------------
结构 G = 隐藏节点之间的二值关系图 M ∈ {0,1}^{H×H}（M[i,j]=1 表示存在边 j→i）。
节点机制 = GRU 门控，三个门（r, z, n）的递归权重都受同一张图约束：

    W_hh_eff = M ⊙ W_hh        （掩码外权重恒为 0）

参数 Θ 的更新：Adam 在预测损失上连续更新（掩码外的权重梯度不生效）。
结构 G 的更新：离散编辑，必须过独立验证集门控（"沙箱"）：
    prune(删边):  候选 = |W| 最小的活跃边；试删后 val ≤ cur·(1+tol) → 接受，否则回滚
    grow(增边):   候选 = 训练梯度最大的非活跃边；试加(小步长)后 val < cur·(1-margin) → 接受，否则回滚
每条编辑都记入 edit_log（round, op, edge, val_before, val_after, accepted）。

学习器只接收观测回合 list[ndarray]，拿不到环境对象、隐藏参数与真实状态。
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn as nn


class RelationalGraphCell(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 48, mask=None,
                 seed: int = 0, init_density: float = 0.25):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden = int(hidden)
        torch.manual_seed(int(seed))
        if mask is None:
            rng = np.random.default_rng(int(seed))
            mask_arr = rng.random((self.hidden, self.hidden)) < float(init_density)
        else:
            mask_arr = np.asarray(mask, dtype=bool)
        # 必须显式拷贝：torch.as_tensor 会与 numpy 共享内存（已踩坑）
        mask_arr = np.array(mask_arr, dtype=bool, copy=True)
        if mask_arr.shape != (self.hidden, self.hidden):
            raise ValueError("mask shape mismatch")
        self.gru = nn.GRU(self.obs_dim, self.hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(self.hidden + self.obs_dim, self.obs_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("mask", torch.tensor(mask_arr, dtype=torch.bool))
        self._sync_mask()

    # ------------------------------------------------------------------ 结构
    def expanded_mask(self) -> torch.Tensor:
        H = self.hidden
        return self.mask.float().unsqueeze(0).expand(3, H, H).reshape(3 * H, H)

    def _sync_mask(self) -> None:
        """把掩码外递归权重压回 0（优化器动量的更新也一并压掉）。"""
        with torch.no_grad():
            self.gru.weight_hh_l0.mul_(self.expanded_mask())

    def n_edges(self) -> int:
        return int(self.mask.sum().item())

    # ------------------------------------------------------------------ 前向
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → 对 t=0..T-1 给出对下一时刻的预测 (B, T, D)。"""
        h, _ = self.gru(x)
        return x + self.head(torch.cat([h, x], dim=-1))


class RelationalGraphModel:
    """RGC-0.1 学习器封装（归一化 + 训练循环 + 联合更新 + 预测）。"""

    def __init__(self, hidden: int = 48, seed: int = 0, init_density: float = 0.25, lr: float = 5e-3):
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.init_density = float(init_density)
        self.lr = float(lr)
        self.name = f"rgc01_h{self.hidden}"
        self.warmup = 1
        self.mu = None
        self.sd = None
        self.cell = None
        self.edit_log = []

    # ------------------------------------------------------------------ 内部工具
    def _init_cell(self, obs_dim: int):
        self.cell = RelationalGraphCell(obs_dim, self.hidden, seed=self.seed,
                                        init_density=self.init_density)
        self.edit_log = []
        mask_np = self.cell.mask.cpu().numpy().astype(bool)
        self._init_edges = int(mask_np.sum())
        self._init_mask_sha = hashlib.sha256(mask_np.tobytes()).hexdigest()

    def _norm(self, episodes):
        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        return eps

    def _tensors(self, eps):
        X = torch.tensor((np.stack([e[:-1] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
        Y = torch.tensor((np.stack([e[1:] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
        return X, Y

    @staticmethod
    def _val_loss(cell, Xva, Yva) -> float:
        with torch.no_grad():
            return float(((cell(Xva) - Yva) ** 2).mean())

    def _snapshot(self):
        return (self.cell.gru.weight_hh_l0.detach().clone(), self.cell.mask.clone())

    def _restore(self, snap) -> None:
        with torch.no_grad():
            self.cell.gru.weight_hh_l0.copy_(snap[0])
            self.cell.mask.copy_(snap[1])

    # ------------------------------------------------------------------ 训练
    def fit_frozen(self, train_episodes, epochs: int = 720) -> "RelationalGraphModel":
        """消融对照：同样的参数更新预算，但结构 G 完全冻结。"""
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        eps = self._norm(train_episodes)
        cat = np.concatenate(eps, axis=0)
        self.mu = cat.mean(axis=0)
        self.sd = cat.std(axis=0) + 1e-8
        self._init_cell(eps[0].shape[1])
        X, Y = self._tensors(eps)
        opt = torch.optim.Adam(self.cell.parameters(), lr=self.lr)
        for _ in range(int(epochs)):
            opt.zero_grad()
            loss = ((self.cell(X) - Y) ** 2).mean()
            loss.backward()
            opt.step()
            self.cell._sync_mask()
        self.final_train_loss = float(loss.detach())
        return self

    def fit_joint(self, train_episodes, val_episodes, rounds: int = 12,
                  epochs_per_round: int = 60, prune_k: int = 4, grow_k: int = 4,
                  prune_tol: float = 1e-4, grow_margin: float = 1e-3,
                  grow_mag: float = 0.05) -> "RelationalGraphModel":
        """参数 Θ（Adam）与结构 G（验证门控增删边）的联合更新。"""
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        tr = self._norm(train_episodes)
        va = self._norm(val_episodes)
        cat = np.concatenate(tr, axis=0)
        self.mu = cat.mean(axis=0)
        self.sd = cat.std(axis=0) + 1e-8
        self._init_cell(tr[0].shape[1])
        Xtr, Ytr = self._tensors(tr)
        Xva, Yva = self._tensors(va)
        opt = torch.optim.Adam(self.cell.parameters(), lr=self.lr)
        H = self.cell.hidden
        cur_val = self._val_loss(self.cell, Xva, Yva)
        last_grad = None

        for r in range(int(rounds)):
            # 1) 参数更新
            for _ in range(int(epochs_per_round)):
                opt.zero_grad()
                loss = ((self.cell(Xtr) - Ytr) ** 2).mean()
                loss.backward()
                last_grad = self.cell.gru.weight_hh_l0.grad.detach().clone()
                opt.step()
                self.cell._sync_mask()
            cur_val = self._val_loss(self.cell, Xva, Yva)

            mask_np = self.cell.mask.cpu().numpy()

            # 2) 剪枝：|W| 最小的活跃边，试删；验证损失不升才接受，否则回滚
            W = self.cell.gru.weight_hh_l0.detach().abs().view(3, H, H).sum(0).cpu().numpy()
            active = np.argwhere(mask_np)
            if len(active) > 0 and prune_k > 0:
                scores = W[active[:, 0], active[:, 1]]
                order = np.argsort(scores, kind="stable")[:int(prune_k)]
                for idx in order:
                    i, j = int(active[idx, 0]), int(active[idx, 1])
                    snap = self._snapshot()
                    with torch.no_grad():
                        self.cell.mask[i, j] = False
                        self.cell._sync_mask()
                    new_val = self._val_loss(self.cell, Xva, Yva)
                    accepted = bool(new_val <= cur_val * (1.0 + prune_tol))
                    self.edit_log.append({"round": r, "op": "prune", "edge": [i, j],
                                          "val_before": round(cur_val, 8),
                                          "val_after": round(new_val, 8),
                                          "accepted": accepted})
                    if accepted:
                        cur_val = new_val
                    else:
                        self._restore(snap)

            # 3) 长边：训练梯度最大的非活跃边，试加(小步长)；验证损失严格下降才接受，否则回滚
            if last_grad is not None and grow_k > 0:
                gs = last_grad.abs().view(3, H, H).sum(0).cpu().numpy().copy()
                gs[self.cell.mask.cpu().numpy()] = -1.0
                order = np.argsort(gs.ravel(), kind="stable")[::-1][:int(grow_k)]
                for flat in order:
                    if gs.ravel()[flat] <= 0:
                        continue
                    i, j = divmod(int(flat), H)
                    snap = self._snapshot()
                    with torch.no_grad():
                        self.cell.mask[i, j] = True
                        g3 = last_grad.view(3, H, H)[:, i, j]
                        self.cell.gru.weight_hh_l0.view(3, H, H)[:, i, j] = -grow_mag * torch.sign(g3)
                    new_val = self._val_loss(self.cell, Xva, Yva)
                    accepted = bool(new_val < cur_val * (1.0 - grow_margin))
                    self.edit_log.append({"round": r, "op": "grow", "edge": [i, j],
                                          "val_before": round(cur_val, 8),
                                          "val_after": round(new_val, 8),
                                          "accepted": accepted})
                    if accepted:
                        cur_val = new_val
                    else:
                        self._restore(snap)

        self.final_train_loss = float(loss.detach())
        self.final_val_loss = float(cur_val)
        return self

    # ------------------------------------------------------------------ 预测
    def predict_episodes(self, episodes):
        if self.cell is None:
            raise RuntimeError("call fit_joint()/fit_frozen() first")
        eps = [np.asarray(e, dtype=np.float64) for e in episodes]
        with torch.no_grad():
            X = torch.tensor((np.stack([e[:-1] for e in eps]) - self.mu) / self.sd, dtype=torch.float32)
            pr = self.cell(X).numpy() * self.sd + self.mu      # (n_ep, L, D) → 预测下标 1..L
        out = []
        for i, Y in enumerate(eps):
            P = np.full_like(Y, np.nan)
            P[1:] = pr[i]
            out.append(P)
        return out