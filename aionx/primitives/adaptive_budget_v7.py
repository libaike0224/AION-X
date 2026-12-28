"""AX-MATH-00.20 新原语：审计器 v4（v3 + 深滞后全覆盖：L≥2 时取消 round1 提前认证）。

相对 00.19 v6 的唯一变化 —— **覆盖**：
    ABP-0.2L_g2 的两轮审计里，第一轮（round1）只审预算 B0=2 列；若「干净父节点 + 无未认证高疑点边」
    两条件成立就**提前认证并停止**（stage="round1"，只花 2 个干预回合）。这对 lag1 行成立（lag1 全回归审计
    只用被审列即可），但对 **L≥2 的深滞后（d≥2）行不成立**：一条真 lag2 交叉边 i←j 的源列 j 若不在
    picks_round1 里，就从未被 do(x_j) 审过；认证条件只约束「当前结构的高疑点边」，对**尚未被发现的
    lag2 真边**没有任何覆盖保证 → 00.19 的 holdout P1 里 6/8 种子在 round1 认证后停在 [5,7]/[6,5]，
    列 4 从未被审，7←4 全部漏检（dev 1/12 同因）。这是**覆盖失效**，不是功率问题。

审计器 v4 的规则（一句话）：**L≥2 时，round1 认证不再允许提前停止审计；必须把未审列（s_j < ac_tau
或 unverified 疑点列）按 v3 第二轮同样的规则补审完**。L=1 路径完全不动（与 v6 逐位一致）。
    - 机制上不是「加大预算」：它花的是 v3「未认证时本来就要花的那一轮」；只有当 v3 会提前停
      （stage="round1" 且 L≥2）时才多花 (D − |picks_round1|) 个回合，且只审干净列（s_j < ac_tau）。
    - 覆盖后审计列集合 = {j : j∈picks_round1 或 s_j < ac_tau 或 j∈doubt_cols}（L≥2 时与 v3 的
      expanded 分支口径逐字一致）。
    - 自环通道（v3 的 own-lag 2SLS 判决）与 EFP 剪枝原样保留，在覆盖审计之后统一执行。
    - 新增返回字段：`coverage_forced`（本轮是否因「L≥2 且 round1 本可认证」而强制覆盖补审）。

审计函数本身与 v3 逐位相同：直接复用 `adaptive_budget_v6.audit_edges_v3`（不复制、不改写）。
只吃学习器输出（S、残差可疑度 s、被动窗口）与干预回合，不接触真值图、潜变量或环境参数。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.adaptive_budget import BUDGET
from aionx.primitives.adaptive_budget_v2 import prune_passive_columns
from aionx.primitives.adaptive_budget_v3 import (clean_parents_ok_v3,
                                                 count_high_ac_additions_v3,
                                                 unverified_high_ac_edges_v3)
from aionx.primitives.adaptive_budget_v4 import (CC_THRESHOLD, confound_trigger_v2)
from aionx.primitives.adaptive_budget_v6 import AUDIT_T, audit_edges_v3
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import edge_margins, refit_with_structure
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes

# 对外名字：审计器 v4 的边审计与 v3 逐位相同（覆盖是控制流层的改动，不在边打分里）
audit_edges_v4 = audit_edges_v3


def adapt_triggered_adaptive_v7(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                                lags=(1,), ridge: float = 1e-6,
                                ac_threshold: float = AC_THRESHOLD,
                                cc_threshold: float = CC_THRESHOLD,
                                audit_threshold: float = AUDIT_THRESHOLD,
                                audit_t: float = AUDIT_T,
                                budget: int = BUDGET, ac_tau: float = AC_TAU,
                                cov_bonus: float = COV_BONUS, temp: float = TEMP,
                                prune_delta: float = 0.0) -> dict:
    """ABP-0.2L_g2 + 审计器 v4（v3 + 深滞后全覆盖）。返回字段同 v6，另加 coverage_forced。"""
    D = int(obs_dim)
    plist = list(passive_window)
    learner = EBCELearner(D, lags=tuple(lags), ridge=float(ridge))
    if prev_S is not None:
        learner.S = np.array(prev_S, dtype=bool)
    learner.fit(plist)
    audit, s, ac_raw, cc = confound_trigger_v2(learner, plist, cc_threshold=cc_threshold)
    max_s = float(np.max(s)) if s.size else 0.0
    max_ac = float(np.max(ac_raw)) if ac_raw.size else 0.0
    L = int(learner.L)
    picks_r1: list[int] = []
    picks_exp: list[int] = []
    picks: list[int] = []
    additions = 0
    certified = None
    coverage_forced = False
    unverified: list[tuple[int, int]] = []
    doubt_cols: list[int] = []
    pruned_all: list[tuple[int, int, int, float]] = []
    max_t_iv = 0.0
    n_iv_tests = 0
    own_all: dict = {}
    _ = ac_threshold  # 旧门阈值保留在签名里供调用方显式对齐（门 v2 用 s 与 cc_threshold）
    if audit:
        margins = edge_margins(learner, plist)
        score = risk_coverage_scores(learner, s, margins, ac_tau=ac_tau,
                                     cov_bonus=cov_bonus, temp=temp)
        picks_r1 = [int(j) for j in select_probes(score, int(budget))]
        sub1 = {int(j): list(inter_by_node[int(j)]) for j in picks_r1}
        S1, log1, info1 = audit_edges_v3(learner, sub1, threshold=audit_threshold,
                                         s=s, ac_tau=ac_tau, t_threshold=audit_t)
        n_iv_tests += info1["n_tests"]; max_t_iv = max(max_t_iv, info1["max_abs_t"])
        for k_, v_ in info1["own_t"].items():
            if k_ not in own_all or v_[0] > own_all[k_][0]:
                own_all[k_] = v_
        audited = set(picks_r1)
        if prune_delta > 0.0:
            S1, rem1 = prune_passive_columns(learner, S1, plist, audited, prune_delta)
            pruned_all.extend(rem1)
        additions = count_high_ac_additions_v3(learner.S, S1, s, cc_threshold)
        unverified = unverified_high_ac_edges_v3(S1, s, audited, cc_threshold)
        parents_ok = clean_parents_ok_v3(S1, s, ac_tau, cc_threshold)
        certified = bool(parents_ok and not unverified)
        # ---- 审计器 v4 的唯一改动：L≥2 时 round1 认证不提前停止（深滞后全覆盖） ----
        if certified and L >= 2:
            coverage_forced = True
        if certified and not coverage_forced:
            stage = "round1"
            S_final, log = S1, dict(log1)
        else:
            stage = "expanded"
            doubt_cols = sorted({int(j) for (_, j) in unverified})
            picks_exp = [int(j) for j in range(D)
                         if int(j) not in audited and (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]
            sub2 = {int(j): list(inter_by_node[int(j)]) for j in picks_exp}
            S2, log2, info2 = audit_edges_v3(learner, sub2, threshold=audit_threshold,
                                             s=s, ac_tau=ac_tau, t_threshold=audit_t)
            n_iv_tests += info2["n_tests"]; max_t_iv = max(max_t_iv, info2["max_abs_t"])
            for k_, v_ in info2["own_t"].items():
                if k_ not in own_all or v_[0] > own_all[k_][0]:
                    own_all[k_] = v_
            S_final = np.array(S1, dtype=bool)
            for j in picks_exp:
                S_final[:, :, j] = S2[:, :, j]
            audited_all = audited | set(picks_exp)
            if prune_delta > 0.0:
                S_final, rem2 = prune_passive_columns(learner, S_final, plist, audited_all, prune_delta)
                pruned_all.extend(rem2)
            log = dict(log1)
            log.update(log2)
        # ---- 自环深滞后通道（审计器 v3 原样）：合并两轮 own-lag 证据后判决 ----
        self_loop_decisions = {}
        n_self_removed = 0
        n_self_added = 0
        for (d_idx, i_), (abst, st, jj) in sorted(own_all.items()):
            new_val = bool(float(abst) >= float(audit_t))
            old_val = bool(S_final[d_idx, i_, i_])
            S_final[d_idx, i_, i_] = new_val
            if old_val and not new_val:
                n_self_removed += 1
            if (not old_val) and new_val:
                n_self_added += 1
            self_loop_decisions[f"{int(d_idx)},{int(i_)},{int(i_)}"] = {
                "abs_t": float(abst), "t": float(st), "j": int(jj),
                "old": bool(old_val), "new": bool(new_val)}
            log[(int(d_idx), int(i_), int(i_))] = float(st)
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
        self_loop_decisions = {}
        n_self_removed = 0
        n_self_added = 0
    return {"S": S_final, "audit": audit, "stage": stage, "picks": picks,
            "picks_round1": picks_r1, "picks_expanded": picks_exp,
            "additions_high_ac": int(additions), "certified_round1": certified,
            "coverage_forced": bool(coverage_forced),
            "unverified_round1": [[int(i), int(j)] for (i, j) in unverified],
            "doubt_cols": list(doubt_cols),
            "n_pruned": int(len(pruned_all)),
            "pruned_edges": [[int(d), int(i), int(j), float(m)] for (d, i, j, m) in pruned_all],
            "n_intervention": n_inter,
            "used": used, "max_ac": max_ac, "ac": [float(x) for x in ac_raw],
            "cc": [float(x) for x in cc], "s": [float(x) for x in s], "max_s": max_s,
            "max_t_iv": float(max_t_iv), "n_iv_tests": int(n_iv_tests),
            "max_abs_own_t": float(max([v[0] for v in own_all.values()], default=0.0)),
            "n_self_tests": int(len(own_all)),
            "n_self_removed": int(n_self_removed), "n_self_added": int(n_self_added),
            "self_loop_decisions": self_loop_decisions,
            "audit_log": audit_log, "learner": final_learner}