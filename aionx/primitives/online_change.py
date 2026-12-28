"""AX-MATH-00.11 新原语：OCD-0.1（Online Change Detector，在线切换检测器）。

问题：00.10 的 CTAA-0.1 假设切换时刻由环境告知；真正流式运行时，切换点未知，必须先在线检测。

做法（只看可观测的一步预测误差）：
    1. 当前结构模型每来一步观测，算一步预测平方误差（对 D 个节点取均值）ℓ_t；
    2. 维护指数加权移动平均 s_t = (1−α)·s_{t−1} + α·ℓ_t（α=0.02，等效窗口 ~50 步）；
    3. 基线 s0 = 模型在刚完成适配的被动回合上的平均损失（由 calibrate 设置）；
    4. 当 |log(s_t / s0)| > h（h=0.8，双侧）→ 判定发生切换，检测器解除武装（armed=False），
       由上层流程进入「切换后适配窗口」（16 条被动窗口 + CTAA-0.1 决策）。
    5. 适配完成后，用新模型重新 calibrate，继续监测。
双侧的原因：切换既可能让旧模型的误差暴涨（新结构/新混杂），也可能让误差骤降
（例如混杂关闭，旧模型过去拟合的方差消失）——00.10 的 P1→P2 就是下降型切换。
"""
from __future__ import annotations

import math

import numpy as np

ALPHA = 0.02
LOG_THRESHOLD = 0.8
EPS = 1e-12


def one_step_losses(learner, episode) -> np.ndarray:
    """给定学习器与一条回合，返回每个可预测时刻的均方一步预测误差（跨 D 取均值）。"""
    e = np.asarray(episode, dtype=float)
    pred = learner.predict_episodes([e])[0]
    return np.mean((e[1:] - pred[1:]) ** 2, axis=1)


class EWMAChangeDetector:
    """双侧对数比值 EWMA 切换检测器（确定性、无状态随机性）。"""

    def __init__(self, alpha: float = ALPHA, log_threshold: float = LOG_THRESHOLD, eps: float = EPS):
        self.alpha = float(alpha)
        self.log_threshold = float(log_threshold)
        self.eps = float(eps)
        self.s0 = None
        self.s = None
        self.armed = False
        self.last_z = 0.0

    def calibrate(self, baseline_losses) -> float:
        """用当前模型的基线被动回合损失设基线并武装检测器。"""
        arr = np.asarray(list(baseline_losses), dtype=float).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("baseline_losses must be non-empty finite")
        self.s0 = max(float(arr.mean()), self.eps)
        self.s = self.s0
        self.last_z = 0.0
        self.armed = True
        return self.s0

    def step(self, loss: float) -> bool:
        """喂入一步损失；返回是否检测到切换。检测到后自动解除武装。"""
        if not self.armed or self.s is None or self.s0 is None:
            raise RuntimeError("detector is not armed; call calibrate() first")
        l = float(loss)
        if not math.isfinite(l):
            l = 0.0
        self.s = (1.0 - self.alpha) * self.s + self.alpha * max(l, 0.0)
        z = math.log((max(self.s, 0.0) + self.eps) / (self.s0 + self.eps))
        self.last_z = float(z)
        if abs(z) > self.log_threshold:
            self.armed = False
            return True
        return False

    def disarm(self):
        self.armed = False