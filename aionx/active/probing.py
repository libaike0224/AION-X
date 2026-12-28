"""AX-MATH-00.4：主动实验机制——期望信息增益驱动的干预选择 + 会话运行器。"""
from __future__ import annotations

import numpy as np

from ..envs.learner_view import LearnerView
from .hypothesis import HypothesisGrid

DEFAULT_DO_VALUES = (-1.0, -0.5, 0.0, 0.5, 1.0)


def action_space(do_values=DEFAULT_DO_VALUES, dim: int = 0):
    """动作集：None=noop；其余为 (dim, value) 的 do 干预。"""
    return [None] + [(int(dim), float(v)) for v in do_values]


class ActiveExperimenter:
    def __init__(self, hyp: HypothesisGrid, noise_std: float,
                 do_values=DEFAULT_DO_VALUES, dim: int = 0):
        self.hyp = hyp
        self.noise_std = float(noise_std)
        self.actions = action_space(do_values, dim)
        self.logw = np.zeros(hyp.n, dtype=float)      # 均匀先验

    def choose_action(self, y):
        """主动策略：对每个动作 a，先算行动后状态的期望 μ_a，
        再评"在 μ_a 处下一步观测的后验预测方差"，取最大者（期望信息增益的确定性代理）。"""
        w = self.hyp.posterior(self.logw)
        best, best_score = None, -1.0
        for a in self.actions:
            mu_a = w @ self.hyp.predict_all(y, a)
            P2 = self.hyp.predict_all(mu_a, None)
            mu2 = w @ P2
            score = float(w @ ((P2 - mu2) ** 2).sum(axis=1))
            if score > best_score:
                best_score, best = score, a
        return best

    def observe(self, y, action, y_next):
        self.logw = self.logw + self.hyp.loglik_increment(y, action, y_next, self.noise_std)
        return self.logw

    def posterior(self) -> np.ndarray:
        return self.hyp.posterior(self.logw)

    def map_index(self) -> int:
        return self.hyp.map_index(self.logw)


STRATEGIES = ("active", "random", "passive", "always_probe", "fixed_cycle_pm")


def run_session(view: LearnerView, learner: ActiveExperimenter, steps: int,
                strategy: str = "active", rng=None) -> dict:
    """通过 LearnerView 与未知环境交互 steps 步。

    策略：
      active          后验驱动的期望信息增益选择
      random          动作集上均匀随机（需 rng）
      passive         永远 noop
      always_probe    固定 do(x←−1.0) 每步（非自适应，00.5 混淆对照）
      fixed_cycle_pm  固定 do(x←−1.0/+1.0) 交替（非自适应，00.5 混淆对照）
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    obs = view.reset()
    y = np.asarray(obs.y, dtype=float)
    ys = [y.copy()]
    actions = []
    posteriors = []
    for t in range(int(steps)):
        if strategy == "active":
            act = learner.choose_action(y)
        elif strategy == "passive":
            act = None
        elif strategy == "always_probe":
            act = (0, -1.0)
        elif strategy == "fixed_cycle_pm":
            act = (0, -1.0 if t % 2 == 0 else 1.0)
        else:
            act = learner.actions[int(rng.integers(len(learner.actions)))]
        action = {} if act is None else {"do": {int(act[0]): float(act[1])}}
        res = view.step(action)
        y_next = np.asarray(res.observation.y, dtype=float)
        learner.observe(y, act, y_next)
        actions.append(None if act is None else [int(act[0]), float(act[1])])
        ys.append(y_next.copy())
        posteriors.append(learner.posterior().copy())
        y = y_next
    return {"ys": ys, "actions": actions, "posteriors": np.stack(posteriors) if posteriors else np.zeros((0, learner.hyp.n))}