"""AX-MATH-00.14 新原语：ABP-0.1（Adaptive-Budget Probing，自适应预算触发式审计，CTAA-0.3）。

背景（00.13 负结果）：门开后的固定 B=2 + RCS 选题在 P1（H8 同拓扑）无损、但 P3（新拓扑 G3：
6←3、7←4，缺失父节点是链上内部列 3、4）只有 0.9648/0.9578 的均值 F1、完美率 9/27 与 4/13：
RCS 的覆盖项只认「干净且列空白」的先验，把预算花在链尾空列 5 上；而被动统计量对 G3 的缺失父节点
不可识别（加边 ΔBIC 全为负、残差 t 与噪声重叠）。

ABP-0.1 的规则：**预算随「探测是否沉默」自适应扩张**，只在必要的时候多花钱：
    1. 与 CTAA-0.1/0.2 完全相同的门：暖启动 EBCE 拟合 16 条窗口 → max_i ac_i ≥ 0.15 才走干预；
       门关 → 追加 8 条被动回合拟合（不变）；
    2. 门开 → **第一轮**：用 RCS-0.1（`risk_coverage_scores` → `select_probes`）选 top-B0=2 源列，
       只审计这两列的干预回合；
    3. 停止判据（只看被动模型输出）：T_high = {i : ac_i ≥ ac_threshold(0.15)}（被潜变量混杂、方程有偏的节点）
       里每个目标是否**已有一条来自干净源列（ac_j < ac_tau=0.2）的被接受交叉父边**：
       - 是 → 判定「混杂偏差已解除」→ **停**（与 00.13 的 B=2 完全相同，H8 只花 2 条）；
       - 否 → 判定「探测沉默：门说有混杂偏差，某些混杂目标却连一条干净父边都没有」→ **扩张**：把剩余
         所有干净源列（ac_j < ac_tau 且不在第一轮 picks 里）全部补审（混杂下这些列对 T_high 的被动
         判定不可信，需要正面确认）；
    4. 用窗口被动数据在新结构上闭式重估权重（`refit_with_structure`）。
自环仍不动（do(x_j) 覆盖自身方程）；只吃被动窗口与学习器输出（S、边余量、ac），不接触真值/潜变量/环境参数。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.change_audit import (AC_THRESHOLD, AUDIT_THRESHOLD, confound_trigger)
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import (audit_edges, edge_margins, refit_with_structure)
from aionx.primitives.rcs import (AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes)

BUDGET = 2


def high_ac_targets(ac, hi_threshold: float) -> list[int]:
    """被潜变量混杂（残差一阶自相关 ≥ 门阈值）的目标节点集合 T_high。"""
    return [i for i in range(len(ac)) if float(ac[i]) >= float(hi_threshold)]


def high_ac_clean_parents_ok(S, ac, ac_tau: float, hi_threshold: float) -> bool:
    """停止判据：T_high 里每个目标是否都已有一条来自「干净源列」（ac_j < ac_tau）的被接受交叉父边。"""
    D = len(ac)
    for i in high_ac_targets(ac, hi_threshold):
        ok = False
        for j in range(D):
            if j != i and float(ac[j]) < float(ac_tau) and bool(S[0, i, j]):
                ok = True
                break
        if not ok:
            return False
    return True


def count_high_ac_additions(S_before, S_after, ac, hi_threshold: float) -> int:
    """被审计改动的结构里，目标 i 的残差自相关 ac_i ≥ hi_threshold 且由无到有（0→1）的交叉边数。"""
    D = len(ac)
    hi = [i for i in range(D) if float(ac[i]) >= float(hi_threshold)]
    n = 0
    for i in hi:
        for j in range(D):
            if i == j:
                continue
            if bool(S_after[0, i, j]) and not bool(S_before[0, i, j]):
                n += 1
    return n


def adapt_triggered_adaptive(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                             lags=(1,), ridge: float = 1e-6,
                             ac_threshold: float = AC_THRESHOLD,
                             audit_threshold: float = AUDIT_THRESHOLD,
                             budget: int = BUDGET, ac_tau: float = AC_TAU,
                             cov_bonus: float = COV_BONUS, temp: float = TEMP) -> dict:
    """切换后的自适应预算触发式自适应（ABP-0.1）。

    返回 dict：S / audit / stage（"round1" | "expanded" | "passive"）/ picks（总审计列）/
    picks_round1 / picks_expanded / additions_high_ac / n_intervention / used /
    max_ac / ac / audit_log / learner
    """
    plist = list(passive_window)
    learner = EBCELearner(int(obs_dim), lags=tuple(lags), ridge=float(ridge))
    if prev_S is not None:
        learner.S = np.array(prev_S, dtype=bool)
    learner.fit(plist)
    audit, ac = confound_trigger(learner, plist, ac_threshold=ac_threshold)
    max_ac = float(np.max(ac)) if ac.size else 0.0
    picks_r1: list[int] = []
    picks_exp: list[int] = []
    picks: list[int] = []
    additions = 0
    certified = None
    if audit:
        margins = edge_margins(learner, plist)
        score = risk_coverage_scores(learner, ac, margins, ac_tau=ac_tau,
                                     cov_bonus=cov_bonus, temp=temp)
        picks_r1 = [int(j) for j in select_probes(score, budget)]
        sub1 = {int(j): list(inter_by_node[int(j)]) for j in picks_r1}
        S1, log1 = audit_edges(learner, sub1, threshold=audit_threshold)
        additions = count_high_ac_additions(learner.S, S1, ac, ac_threshold)
        certified = bool(high_ac_clean_parents_ok(S1, ac, ac_tau, ac_threshold))
        if certified:
            stage = "round1"
            S_final, log = S1, dict(log1)
        else:
            stage = "expanded"
            picks_exp = [int(j) for j in range(int(obs_dim))
                         if float(ac[j]) < float(ac_tau) and int(j) not in picks_r1]
            sub2 = {int(j): list(inter_by_node[int(j)]) for j in picks_exp}
            S2, log2 = audit_edges(learner, sub2, threshold=audit_threshold)
            S_final = np.array(S1, dtype=bool)
            for j in picks_exp:
                S_final[:, :, j] = S2[:, :, j]
            log = dict(log1)
            log.update(log2)
        picks = picks_r1 + picks_exp
        used = "intervention"
        n_inter = int(len(picks))
        final_learner = refit_with_structure(learner, S_final, plist)
        audit_log = {f"{int(k[0])},{int(k[1])},{int(k[2])}": float(v) for k, v in log.items()}
    else:
        extended = plist + list(extra_passive)
        learner.fit(extended)
        S_final = np.array(learner.S, dtype=bool)
        used = "passive"
        n_inter = 0
        stage = "passive"
        final_learner = learner
        audit_log = None
    return {"S": S_final, "audit": audit, "stage": stage, "picks": picks,
            "picks_round1": picks_r1, "picks_expanded": picks_exp,
            "additions_high_ac": int(additions), "certified_round1": certified,
            "n_intervention": n_inter,
            "used": used, "max_ac": max_ac, "ac": [float(x) for x in ac],
            "audit_log": audit_log, "learner": final_learner}