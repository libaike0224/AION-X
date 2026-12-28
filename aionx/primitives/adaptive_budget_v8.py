"""AX-MATH-00.22 新原语：审计器 v5（v4 + 共因子对差分通道：被同一潜变量混杂的一对可疑节点的深滞后边审计）。

背景（AX-MATH-00.21 canon 诊断的结论）：
    C3 的 P1/P3 里，两个高可疑度节点（残差可疑度 s ≥ ac_tau，典型是 6 与 7）共享同一潜变量 u(t)
    （载荷 0.7，AR(1) ρ=0.8），因此水平回归 / 2SLS 里 u(t) 无法用「干净控制」消掉 → 深滞后（lag2）
    真边 6←4 被强功率压制（canon t=1.61 << 3.9），而把 7←4（lag1）等真边误判成 6←4 的 FP 也来自同一混杂。
    00.21 8 路候选全部未通过 canon 接受规则（FP=0、FN<4、TP≥32），唯一通过的是「共因子对差分」：
    两个可疑节点同载荷加载同一潜变量，对差分 d(t) = x_a(t) − x_b(t) 把 u(t) 消掉：
        d(t) = 0.5·d(t−1) + [A1_a − A1_b]·x(t−1) + [A2_a − A2_b]·x(t−2) + e(t)
    于是 x_j(t−2) 的系数就是 A2[a,j] − A2[b,j]，符号决定这条 lag2 边归 a 还是归 b（正 → a，负 → b）。

审计器 v5 规则（一句话）：
    在 v4（L≥2 全覆盖）基础上，若 L == 2 且恰有 2 个高可疑度节点 (a, b)（s ≥ ac_tau），
    则对每个**干净源列** j（j ∉ {a,b}）的 lag2（d=2）边判决改用共因子对差分通道：
        - 回归 d(t) 对 [d(t−1), x_j(t−1), x_j(t−2), 其他所有干净节点的 lag1 与 lag2, 1]（OLS）；
        - 取 x_j(t−2) 的系数 β 与其 t：a←j 接受 iff β>0 且 |t| ≥ t_threshold；b←j 接受 iff β<0 且 |t| ≥ t_threshold；
        - 其余（i 为干净节点、j 为可疑节点、L≠2、|susp|≠2）沿用 v3/v4 原判（2SLS / ΔBIC），一支不改。
    - lag1（d=1）行完全不动（原全回归 ΔBIC）。
    - 自环通道（v3 own-lag 2SLS）原样保留。
    - 只吃学习器输出（S、残差可疑度 s）与干预回合，不接触真值图、潜变量或环境参数。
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

PAIR_LAGS = (1, 2)      # 共因子对差分通道只对 L=2（lags=(1,2)）定义
PAIR_TARGET_LAG = 2     # 被判的滞后阶（lag2 交叉边）


def pair_diff_lag_t(episodes, a: int, b: int, j: int, ctrl_nodes, lags=(1, 2)):
    """共因子对差分回归：d(t) = x_a(t) − x_b(t) 对 [d(t−1), x_j(t−d) d∈lags, 其他干净节点各滞后, 1]。

    返回 (beta, t)：x_j(t−lags[−1]) 的系数与 t 值；行数不足/奇异 → None。
    """
    a, b, j = int(a), int(b), int(j)
    lags = tuple(int(d) for d in lags)
    ctrl_nodes = [int(k) for k in ctrl_nodes]
    target_lag = lags[-1]
    mx = max(max(lags), 2)
    rows = []
    for e in episodes:
        e = np.asarray(e, dtype=float)
        Tm = len(e)
        for t in range(mx, Tm):
            r = [e[t, a] - e[t, b], e[t - 1, a] - e[t - 1, b]]
            r += [e[t - d, j] for d in lags]
            for k in ctrl_nodes:
                r += [e[t - d, k] for d in lags]
            rows.append(r)
    p_extra = 2 + len(lags) + len(ctrl_nodes) * len(lags)
    if len(rows) < p_extra + 8:
        return None
    A = np.asarray(rows, dtype=float)
    n = A.shape[0]
    y = A[:, 0]
    X = np.column_stack([A[:, 1:], np.ones(n)])
    try:
        XtX = X.T @ X
        beta = np.linalg.pinv(XtX) @ (X.T @ y)
    except np.linalg.LinAlgError:
        return None
    resid = y - X @ beta
    p = X.shape[1]
    sig2 = float(resid @ resid) / max(n - p, 1)
    V = sig2 * np.linalg.pinv(XtX)
    se = float(np.sqrt(max(float(V[1 + lags.index(target_lag), 1 + lags.index(target_lag)]), 1e-12)))
    b2 = float(beta[1 + lags.index(target_lag)])
    return b2, float(b2 / se)


def audit_edges_v5(learner: EBCELearner, inter_by_node: dict, threshold: float = AUDIT_THRESHOLD,
                   s=None, ac_tau: float = AC_TAU, t_threshold: float = AUDIT_T, passive_eps=None):
    """审计器 v5 = v3/v4 边打分 + 共因子对差分通道（仅 L=2、恰 2 个高可疑节点、干净源列 j 的 lag2 边）。

    passive_eps：学习器拟合用的被动回合（窗口）。对差分方程 d(t) = x_a(t) − x_b(t) 里潜变量 u(t)
        恒等抵消（无论被动还是 do 回合），因此对差分通道把被动回合与 do(j) 回合**合并**做 OLS
        （被动样本量大 → 共线性导致的有限样本 t 塌缩被压回去；00.22 canon 设计探索：单用 do 回合
        P3 6←4 的 t=1.61，合并后 t=14~19）。passive_eps=None 时退化为只用 do 回合。
    返回 (S_new, log, iv_info)。iv_info 在 v3 字段之外追加：
        n_pair_tests / max_abs_pair_t / pair_nodes（实际启用的可疑对，空列表=未启用）。
    """
    S_new, log, info = audit_edges_v3(learner, inter_by_node, threshold=threshold,
                                      s=s, ac_tau=ac_tau, t_threshold=t_threshold)
    info = dict(info)
    info["n_pair_tests"] = 0
    info["max_abs_pair_t"] = 0.0
    info["pair_nodes"] = []
    D = int(learner.D)
    L = int(learner.L)
    lags = tuple(int(d) for d in learner.lags)
    if s is None or L != 2 or lags != PAIR_LAGS:
        return S_new, log, info
    susp = [k for k in range(D) if float(s[k]) >= float(ac_tau)]
    if len(susp) != 2:
        return S_new, log, info
    a, b = int(susp[0]), int(susp[1])
    clean_nodes = [k for k in range(D) if float(s[k]) < float(ac_tau)]
    n_pair = 0
    max_t = 0.0
    for j, eps in inter_by_node.items():
        j = int(j)
        if j in (a, b):
            continue
        ctrl_nodes = [k for k in clean_nodes if k != j]
        eps_pool = list(passive_eps) + list(eps) if passive_eps is not None else list(eps)
        out = pair_diff_lag_t(eps_pool, a, b, j, ctrl_nodes, lags)
        if out is None:
            continue
        beta, tstat = out
        n_pair += 1
        max_t = max(max_t, abs(float(tstat)))
        S_new[1, a, j] = bool(beta > 0.0 and abs(float(tstat)) >= float(t_threshold))
        S_new[1, b, j] = bool(beta < 0.0 and abs(float(tstat)) >= float(t_threshold))
        ev = float(tstat) if beta > 0.0 else float(-tstat)   # 带方向的证据：正=支持 a←j
        log[(1, a, j)] = ev
        log[(1, b, j)] = -ev
    info["n_pair_tests"] = int(n_pair)
    info["max_abs_pair_t"] = float(max_t)
    info["pair_nodes"] = [a, b]
    info["max_abs_t"] = float(max(float(info.get("max_abs_t", 0.0)), float(max_t)))
    return S_new, log, info


def adapt_triggered_adaptive_v8(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                                lags=(1,), ridge: float = 1e-6,
                                ac_threshold: float = AC_THRESHOLD,
                                cc_threshold: float = CC_THRESHOLD,
                                audit_threshold: float = AUDIT_THRESHOLD,
                                audit_t: float = AUDIT_T,
                                budget: int = BUDGET, ac_tau: float = AC_TAU,
                                cov_bonus: float = COV_BONUS, temp: float = TEMP,
                                prune_delta: float = 0.0) -> dict:
    """ABP-0.2L_g2 + 审计器 v5（v4 全覆盖 + 共因子对差分通道）。返回字段同 v7，另加
    n_pair_tests / max_abs_pair_t / pair_nodes。"""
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
    n_pair_tests = 0
    max_pair_t = 0.0
    pair_nodes: list[int] = []
    own_all: dict = {}
    _ = ac_threshold  # 旧门阈值保留在签名里供调用方显式对齐（门 v2 用 s 与 cc_threshold）
    if audit:
        margins = edge_margins(learner, plist)
        score = risk_coverage_scores(learner, s, margins, ac_tau=ac_tau,
                                     cov_bonus=cov_bonus, temp=temp)
        picks_r1 = [int(j) for j in select_probes(score, int(budget))]
        sub1 = {int(j): list(inter_by_node[int(j)]) for j in picks_r1}
        S1, log1, info1 = audit_edges_v5(learner, sub1, threshold=audit_threshold,
                                         s=s, ac_tau=ac_tau, t_threshold=audit_t,
                                         passive_eps=plist)
        n_iv_tests += info1["n_tests"]; max_t_iv = max(max_t_iv, info1["max_abs_t"])
        n_pair_tests += int(info1.get("n_pair_tests", 0))
        max_pair_t = max(max_pair_t, float(info1.get("max_abs_pair_t", 0.0)))
        if info1.get("pair_nodes"):
            pair_nodes = list(info1["pair_nodes"])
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
        # ---- v4 的覆盖：L≥2 时 round1 认证不提前停止（深滞后全覆盖） ----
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
            S2, log2, info2 = audit_edges_v5(learner, sub2, threshold=audit_threshold,
                                             s=s, ac_tau=ac_tau, t_threshold=audit_t,
                                             passive_eps=plist)
            n_iv_tests += info2["n_tests"]; max_t_iv = max(max_t_iv, info2["max_abs_t"])
            n_pair_tests += int(info2.get("n_pair_tests", 0))
            max_pair_t = max(max_pair_t, float(info2.get("max_abs_pair_t", 0.0)))
            if info2.get("pair_nodes"):
                pair_nodes = list(info2["pair_nodes"])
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
            "n_pair_tests": int(n_pair_tests), "max_abs_pair_t": float(max_pair_t),
            "pair_nodes": list(pair_nodes),
            "max_abs_own_t": float(max([v[0] for v in own_all.values()], default=0.0)),
            "n_self_tests": int(len(own_all)),
            "n_self_removed": int(n_self_removed), "n_self_added": int(n_self_added),
            "self_loop_decisions": self_loop_decisions,
            "audit_log": audit_log, "learner": final_learner}