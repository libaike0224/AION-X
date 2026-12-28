"""评测指标：MSE / NMSE（相对噪声地板 σ²）。"""
from __future__ import annotations

import numpy as np


def episode_nmse(pred_list, target_list, start: int, noise_std: float):
    """逐回合算 MSE（只取 t >= start 的预测行），再对回合平均，除以 σ²。

    返回 (nmse, per_episode_mse_list)。
    """
    per = []
    for P, Y in zip(pred_list, target_list):
        P = np.asarray(P, dtype=float)
        Y = np.asarray(Y, dtype=float)
        err = (P[start:] - Y[start:]) ** 2
        if np.isnan(err).any():
            raise ValueError("predictions contain NaN in evaluation range")
        per.append(float(np.mean(err)))
    nmse = float(np.mean(per)) / (noise_std ** 2)
    return nmse, per


def oracle_predictions(state_list, observed_dims):
    """oracle：用真实下一时刻状态构造"完美一步预测"，用来标定噪声地板。"""
    out = []
    for X in state_list:
        P = np.asarray(X, dtype=float)[:, list(observed_dims)].copy()
        P[0] = np.nan
        out.append(P)
    return out