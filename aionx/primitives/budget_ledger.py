"""AX-MATH-00.9 数据预算账本（budget ledger）。

目的：把「每条学习流程用了多少数据」变成程序可核对的账本，而不是报告里手写的断言。
单位用**可观测转移步数**：一条回合形状 (T+1, D) 有 T 个可观测的一步转移（x(t−1) → x(t)），
所以 episode_steps(ep) = max(len(ep) − 1, 0)。

等总步数对照（如「16 被动 + 8 干预」vs「24 被动」）的公平性就落在账本上：
两条臂在 BudgetLedger 里登记的 steps 必须完全相等。
"""
from __future__ import annotations

import numpy as np


def episode_steps(ep) -> int:
    """一条回合的可观测转移步数 = 时间点数 − 1。"""
    return max(int(len(ep)) - 1, 0)


def count_steps(episodes) -> int:
    """一组回合的总可观测转移步数（逐回合累加，允许回合长度不同）。"""
    return sum(episode_steps(ep) for ep in episodes)


class BudgetLedger:
    """按臂（arm）记录回合数与总步数。"""

    def __init__(self):
        self._episodes: dict[str, int] = {}
        self._steps: dict[str, int] = {}

    def add(self, arm: str, episodes) -> int:
        eps = list(episodes)
        self._episodes[arm] = len(eps)
        self._steps[arm] = count_steps(eps)
        return self._steps[arm]

    def steps(self, arm: str) -> int:
        return int(self._steps[arm])

    def n_episodes(self, arm: str) -> int:
        return int(self._episodes[arm])

    def arms_at(self, steps: int) -> list[str]:
        """总步数恰好等于 steps 的全部臂（按名字排序）。"""
        return sorted(a for a, s in self._steps.items() if int(s) == int(steps))

    def snapshot(self) -> dict:
        return {"steps": dict(self._steps), "episodes": dict(self._episodes)}


def nested_prefix_equal(long_episodes, short_episodes, n_short: int) -> bool:
    """long 的前 n_short 条回合是否与 short 逐位一致（同一 RNG 流嵌套采样核对）。"""
    if len(short_episodes) < n_short or len(long_episodes) < n_short:
        return False
    return all(bool(np.array_equal(long_episodes[k], short_episodes[k])) for k in range(int(n_short)))