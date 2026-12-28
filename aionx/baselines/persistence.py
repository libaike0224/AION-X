"""基线 1：persistence（直接用上一时刻观测预测下一时刻）。"""
from __future__ import annotations

import numpy as np


class Persistence:
    name = "persistence"
    warmup = 1

    def fit(self, episodes):
        return self

    def predict_episodes(self, episodes):
        out = []
        for Y in episodes:
            P = np.full_like(np.asarray(Y, dtype=float), np.nan)
            P[1:] = Y[:-1]
            out.append(P)
        return out