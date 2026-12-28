"""AX-MATH-00.15 新原语：ABP-0.2（自适应预算触发式审计 v2）+ EFP-0.1（证据地板剪枝，Evidence-Floor Pruning）。

背景（00.14 诊断，6 个 P3 失败种子全部 fn=0、只差 fp≥1）：
    失败模式 1（4/6）「round1 提前停」：ABP-0.1 的停止判据只要求「T_high 每个目标有一条干净父边」，
        不排除**未审计列**上还残留指向 T_high 的伪边（例：52001 干净列 1 对 6、7 各一条伪边；
        40101/42401 被混杂源列 6 的 6→7 伪边 margin 10.9–20.8，passive 判定「很自信」）。
    失败模式 2（2/6）「扩张只审干净列」：40501/55001 第一轮 picks [5,3] 的风险位没落到混杂列，
        扩张集合（只含干净列）不包含带着 6→7 伪边的列 6 → 伪边残留。
    另有 P2 被动路径（16+8 暖启动，阈值门关）的 7 个失败种子：伪边 margin 极弱（0.12–7.59），
        而真边 margin ≥ 700（00.14 dev/holdout P2 拟合实测）。

ABP-0.2 的两处修改（都只用学习器输出：S、ac、被动 BIC 余量）：
    1. **停止判据收严（条件 ii）**：除原有「T_high 每个目标有一条来自干净源列（ac_j<ac_tau）的父边」外，
       还要求「不存在指向 T_high 且源列未被审计的已接受交叉边」：任何 j ∉ audited、i ∈ T_high、j≠i、
       S[i,j]=1 → 不算干净 → 不认证。
    2. **扩张集合补齐（doubt columns）**：扩张集合 = 未审的干净列 ∪ **仍带疑点的源列**
       （指向 T_high 且未审计的已接受边的源列集合）——把混杂列 6/7 里没被第一轮风险位选中的 6→7 伪边
       也拉进来审（do(x_j) 直接判它的列）。
    3. **EFP-0.1（可选，`prune_delta>0` 开启）**：对被审计列之外的源列（被动判定列），
       迭代删除被动 BIC 余量 margin < prune_delta 的已接受交叉边（每次删余量最小的一条、重算余量），
       再闭式重估权重。δ=10.0 与审计阈值同值（「被动边也要过与干预证据同样的证据地板」）。
       对已审计列（有干预证据）的边不剪；自环不剪。
       设计依据（仅 canon + 00.14 已公开失败种子）：弱余量真边在 P1/P3 窗口只出现在被混杂目标 6/7 的方程里
       （55/55 条，均会被扩张审计重新确认），干净目标上的真边余量远大于 10；P2 伪边余量 ≤7.59。

被审计列上的边（干预证据）一律不动；自环不动；只吃被动窗口与学习器输出，不接触真值/潜变量/环境参数。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.adaptive_budget import (BUDGET, count_high_ac_additions,
                                              high_ac_targets)
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD, confound_trigger
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import audit_edges, edge_margins, refit_with_structure
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes

PRUNE_DELTA = 10.0


def unverified_high_ac_edges(S, ac, audited, ac_threshold: float = AC_THRESHOLD) -> list[tuple[int, int]]:
    """指向 T_high（ac_i ≥ ac_threshold）且源列 j 未被审计的已接受交叉边 (i, j)（j≠i）。"""
    out = []
    for i in high_ac_targets(ac, ac_threshold):
        for j in range(len(ac)):
            if j != i and j not in audited and bool(S[0, i, j]):
                out.append((int(i), int(j)))
    return out


def prune_passive_columns(template: EBCELearner, S, episodes, protected_cols, delta: float):
    """EFP-0.1：对源列 j ∉ protected_cols 的已接受交叉边（i≠j），迭代删除被动余量 < delta 的边。

    返回 (S_new, removed)：removed 为 [(d, i, j, margin), ...]（按删除顺序）。
    只读 learner.S / 被动 BIC 余量，不碰真值/干预数据。
    """
    S_new = np.array(S, dtype=bool).copy()
    removed = []
    if delta <= 0.0:
        return S_new, removed
    protected = {int(j) for j in protected_cols}
    while True:
        probe = EBCELearner(template.D, lags=template.lags, ridge=template.ridge)
        probe.S = S_new
        mg = edge_margins(probe, list(episodes))
        worst = None
        for d, i, j in zip(*np.nonzero(S_new)):
            if int(i) == int(j) or int(j) in protected:
                continue
            m = float(mg[d, i, j])
            if m < float(delta) and (worst is None or m < worst[0]):
                worst = (m, (int(d), int(i), int(j)))
        if worst is None:
            break
        m, (d, i, j) = worst
        S_new[d, i, j] = False
        removed.append((d, i, j, float(m)))
    return S_new, removed


def adapt_triggered_adaptive_v2(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                                lags=(1,), ridge: float = 1e-6,
                                ac_threshold: float = AC_THRESHOLD,
                                audit_threshold: float = AUDIT_THRESHOLD,
                                budget: int = BUDGET, ac_tau: float = AC_TAU,
                                cov_bonus: float = COV_BONUS, temp: float = TEMP,
                                prune_delta: float = 0.0) -> dict:
    """ABP-0.2（+ 可选 EFP-0.1）。返回 dict 字段与 ABP-0.1 相同，另加：
    unverified_round1（第一轮后指向 T_high 的未审计边）、doubt_cols、n_pruned、pruned_edges。
    """
    D = int(obs_dim)
    plist = list(passive_window)
    learner = EBCELearner(D, lags=tuple(lags), ridge=float(ridge))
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
    unverified: list[tuple[int, int]] = []
    doubt_cols: list[int] = []
    pruned_all: list[tuple[int, int, int, float]] = []
    if audit:
        margins = edge_margins(learner, plist)
        score = risk_coverage_scores(learner, ac, margins, ac_tau=ac_tau,
                                     cov_bonus=cov_bonus, temp=temp)
        picks_r1 = [int(j) for j in select_probes(score, int(budget))]
        sub1 = {int(j): list(inter_by_node[int(j)]) for j in picks_r1}
        S1, log1 = audit_edges(learner, sub1, threshold=audit_threshold)
        audited = set(picks_r1)
        if prune_delta > 0.0:
            S1, rem1 = prune_passive_columns(learner, S1, plist, audited, prune_delta)
            pruned_all.extend(rem1)
        additions = count_high_ac_additions(learner.S, S1, ac, ac_threshold)
        unverified = unverified_high_ac_edges(S1, ac, audited, ac_threshold)
        th = high_ac_targets(ac, ac_threshold)
        parents_ok = all(any(j != i and float(ac[j]) < float(ac_tau) and bool(S1[0, i, j])
                             for j in range(D)) for i in th)
        certified = bool(parents_ok and not unverified)
        if certified:
            stage = "round1"
            S_final, log = S1, dict(log1)
        else:
            stage = "expanded"
            doubt_cols = sorted({int(j) for (_, j) in unverified})
            picks_exp = [int(j) for j in range(D)
                         if int(j) not in audited and (float(ac[j]) < float(ac_tau) or int(j) in doubt_cols)]
            sub2 = {int(j): list(inter_by_node[int(j)]) for j in picks_exp}
            S2, log2 = audit_edges(learner, sub2, threshold=audit_threshold)
            S_final = np.array(S1, dtype=bool)
            for j in picks_exp:
                S_final[:, :, j] = S2[:, :, j]
            audited_all = audited | set(picks_exp)
            if prune_delta > 0.0:
                S_final, rem2 = prune_passive_columns(learner, S_final, plist, audited_all, prune_delta)
                pruned_all.extend(rem2)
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
        if prune_delta > 0.0:
            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)
            pruned_all.extend(remp)
            final_learner = refit_with_structure(learner, S_final, extended)
        else:
            final_learner = learner
        used = "passive"
        n_inter = 0
        stage = "passive"
        audit_log = None
    return {"S": S_final, "audit": audit, "stage": stage, "picks": picks,
            "picks_round1": picks_r1, "picks_expanded": picks_exp,
            "additions_high_ac": int(additions), "certified_round1": certified,
            "unverified_round1": [[int(i), int(j)] for (i, j) in unverified],
            "doubt_cols": list(doubt_cols),
            "n_pruned": int(len(pruned_all)),
            "pruned_edges": [[int(d), int(i), int(j), float(m)] for (d, i, j, m) in pruned_all],
            "n_intervention": n_inter,
            "used": used, "max_ac": max_ac, "ac": [float(x) for x in ac],
            "audit_log": audit_log, "learner": final_learner}