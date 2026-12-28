"""AX-MATH-00.16 新原语：ABP-0.2L（ABP-0.2 的滞后维度泛化，供 L=1 / L=2 统一使用）。

= AX-MATH-00.15 的 ABP-0.2（停止判据条件 ii + 疑点列扩张）与 EFP-0.1（prune_passive_columns）
  原样保留，只把「父边存在 / 未审计入边」的判断从 `S[0, i, j]` 泛化成「任意滞后 d 上存在
  S[d, i, j]」（`any_lag`）。L=1 时与 `adaptive_budget_v2.adapt_triggered_adaptive_v2` 逐字段等价
  （单元测试 `test_v3_matches_v2_on_l1` 校验）。
    - 干预审计 `audit_edges` 本来就是按列 j 审计所有滞后 d（do(x_j) 覆盖 x_j 的各滞后列），
      扩张集合仍按**源列** j 选，合并时整列覆盖 `S_final[:, :, j] = S2[:, :, j]`；
    - EFP `prune_passive_columns` 本来就按 (d,i,j) 逐边迭代，protected_cols 按源列 j 保护；
    - 门、常数、预算 B0=2、δ=10 全部沿用 00.15，不接触真值/潜变量/环境参数。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.adaptive_budget import BUDGET, high_ac_targets
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA, prune_passive_columns
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD, confound_trigger
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import audit_edges, edge_margins, refit_with_structure
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes


def any_lag(S, i: int, j: int) -> bool:
    return bool(np.any(S[:, int(i), int(j)]))


def unverified_high_ac_edges_v3(S, ac, audited, ac_threshold: float = AC_THRESHOLD) -> list:
    """指向 T_high（ac_i ≥ ac_threshold）且源列 j 未被审计的已接受交叉边（任意滞后，j≠i）。"""
    out = []
    D = len(ac)
    for i in high_ac_targets(ac, ac_threshold):
        for j in range(D):
            if j != i and j not in audited and any_lag(S, i, j):
                out.append((int(i), int(j)))
    return out


def clean_parents_ok_v3(S, ac, ac_tau: float, hi_threshold: float) -> bool:
    """条件 (i)：T_high 每个目标都有一条来自干净源列（ac_j < ac_tau）的已接受交叉父边（任意滞后）。"""
    D = len(ac)
    for i in high_ac_targets(ac, hi_threshold):
        ok = False
        for j in range(D):
            if j != i and float(ac[j]) < float(ac_tau) and any_lag(S, i, j):
                ok = True
                break
        if not ok:
            return False
    return True


def count_high_ac_additions_v3(S_before, S_after, ac, hi_threshold: float) -> int:
    """被审计后 T_high 目标上「由无到有」的交叉 (i,j) 关系数（任意滞后）。"""
    D = len(ac)
    n = 0
    for i in range(D):
        if float(ac[i]) < float(hi_threshold):
            continue
        for j in range(D):
            if i == j:
                continue
            if any_lag(S_after, i, j) and not any_lag(S_before, i, j):
                n += 1
    return n


def adapt_triggered_adaptive_v3(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                                lags=(1,), ridge: float = 1e-6,
                                ac_threshold: float = AC_THRESHOLD,
                                audit_threshold: float = AUDIT_THRESHOLD,
                                budget: int = BUDGET, ac_tau: float = AC_TAU,
                                cov_bonus: float = COV_BONUS, temp: float = TEMP,
                                prune_delta: float = 0.0) -> dict:
    """ABP-0.2L（+ EFP-0.1）。返回字段与 adapt_triggered_adaptive_v2 完全一致。"""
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
        additions = count_high_ac_additions_v3(learner.S, S1, ac, ac_threshold)
        unverified = unverified_high_ac_edges_v3(S1, ac, audited, ac_threshold)
        parents_ok = clean_parents_ok_v3(S1, ac, ac_tau, ac_threshold)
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