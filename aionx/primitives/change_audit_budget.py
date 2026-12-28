"""AX-MATH-00.13 新原语：RCS-CTAA（预算受限的变化触发主动审计，CTAA-0.2）。

00.10/00.11 的 CTAA-0.1 在残差自相关门打开时会花 **8 条干预回合做全节点审计**（B=D=8）。
00.12 已证明（H8 基准，B=2）：把干预预算从 8 降到 2，用 RCS-0.1（风险-覆盖选题器）选 2 个源列，
结构恢复仍然精确。所以把 CTAA-0.1 的「门开后全审计」换成「门开后按选题器选 top-B 审计」：

    1. 切换后用被动窗口暖启动 EBCE，得到临时结构 S_pass 与残差自相关 ac；
    2. 残差自相关门：max_i ac_i ≥ ac_threshold(0.15) → 花干预预算；否则 → 追加 8 条被动回合（同 00.10）；
    3. 门开时：边余量 margins = edge_margins(learner, window)，
       score = RCS-0.1 评分（风险项 exp(−margin/10)·(1+ac/0.2)，覆盖项 2.0·1[列空 ∧ ac<0.2]，取 max），
       贪心选 B 个源列 picks → 只对 picks 的干预回合做 audit_edges（阈值 10.0）→ 窗口数据闭式权重重估；
       未选中的列保持被动结构的判定不变；被探测节点的自环仍不被本次审计改动（do 覆盖自身方程）。
只吃被动窗口与学习器（S、边余量、残差自相关），不接触真值/潜变量；干预回合由调用方按 picks 提供。

selector 钩子（对照臂用，不参与默认机制）：
    - None（默认）：RCS-0.1（risk_coverage_scores → select_probes(budget)）；
    - 传入 callable(learner, ac, margins, budget) -> list[int]：用其返回的列号（截断到 budget）。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.change_audit import (AC_THRESHOLD, AUDIT_THRESHOLD, confound_trigger)
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import (audit_edges, edge_margins, refit_with_structure)
from aionx.primitives.rcs import (AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes)

BUDGET = 2


def all_nodes_selector(learner, ac, margins, budget: int) -> list[int]:
    """对照臂：全节点审计（等价于 CTAA-0.1，预算 B=D）。"""
    return list(range(len(ac)))


def first_nodes_selector(learner, ac, margins, budget: int) -> list[int]:
    """对照臂：不看任何分数，固定选前 B 个源列（证明「选哪 B 列」有区别）。"""
    return list(range(int(budget)))


def adapt_triggered_budget(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                           lags=(1,), ridge: float = 1e-6,
                           ac_threshold: float = AC_THRESHOLD,
                           audit_threshold: float = AUDIT_THRESHOLD,
                           budget: int = BUDGET, ac_tau: float = AC_TAU,
                           cov_bonus: float = COV_BONUS, temp: float = TEMP,
                           selector=None) -> dict:
    """切换后的预算受限触发式自适应。

    inter_by_node: {node: [干预回合, ...]}；门开时只取 picks 里的节点（其余完全不看）。
    返回 dict：S / audit / picks / max_ac / ac / used / n_intervention / audit_log / learner
    """
    plist = list(passive_window)
    learner = EBCELearner(int(obs_dim), lags=tuple(lags), ridge=float(ridge))
    if prev_S is not None:
        learner.S = np.array(prev_S, dtype=bool)
    learner.fit(plist)
    audit, ac = confound_trigger(learner, plist, ac_threshold=ac_threshold)
    max_ac = float(np.max(ac)) if ac.size else 0.0
    picks: list[int] = []
    if audit:
        margins = edge_margins(learner, plist)
        if selector is None:
            score = risk_coverage_scores(learner, ac, margins, ac_tau=ac_tau,
                                         cov_bonus=cov_bonus, temp=temp)
            raw_picks = select_probes(score, budget)
        else:
            raw_picks = selector(learner, ac, margins, budget)
        picks = [int(j) for j in list(raw_picks)[:int(budget)]]
        sub = {int(j): list(inter_by_node[int(j)]) for j in picks}
        S_new, log = audit_edges(learner, sub, threshold=audit_threshold)
        used = "intervention"
        n_inter = int(len(picks))
        final_learner = refit_with_structure(learner, S_new, plist)
        audit_log = {f"{int(k[0])},{int(k[1])},{int(k[2])}": float(v) for k, v in log.items()}
    else:
        extended = plist + list(extra_passive)
        learner.fit(extended)
        S_new = np.array(learner.S, dtype=bool)
        used = "passive"
        n_inter = 0
        final_learner = learner
        audit_log = None
    return {"S": S_new, "audit": audit, "picks": picks, "max_ac": max_ac,
            "ac": [float(x) for x in ac], "used": used, "n_intervention": n_inter,
            "audit_log": audit_log, "learner": final_learner}