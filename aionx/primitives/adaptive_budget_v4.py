"""AX-MATH-00.17 新原语：门 v2（残差依赖门）+ ABP-0.2L_g2（ABP-0.2L 换门）。

背景（00.16 的负结果 / 边界）：
    00.16 在压力族 C3（L=2 二阶滞后 + 混杂）上发现：残差一阶自相关门 `max_i |ac_i| ≥ 0.15`
    会失效 —— 同一批数据，L=1 拟合 ac[6,7]≈0.36（门开），L=2 拟合 ac[6,7]≈0.01（门永远关），
    原因是滞后 2 列把潜变量经 x(t−2) 传下来的持续性吸收掉了；门关 → 所有流式臂零干预，
    C3 退化成纯被动（主臂均值 F1≈0.896）。

门 v2（`gate_suspicion_v2`）：
    只看「学习器在被动窗口上的残差 R」：
        ac_i = |corr(R_i(t), R_i(t−1))|                    （旧门的时序持续性）
        cc_i = max_{j≠i} |corr(R_i(t), R_j(t))|            （同期跨节点残差相关）
        s_i  = max(ac_i, cc_i)
    规则：`audit = max_i s_i ≥ cc_threshold`（默认 0.15，与 AC_THRESHOLD 同值）。
    语义：节点 i 的残差若被「自己的过去」或「同回合别的节点的残差」解释掉一部分
    → 模型没解释掉的共享成分（隐藏混杂）→ 授权花干预预算审计。
    L=2 下滞后列吸收的是「时序」持续性（ac 塌掉），但吸收不了「同期共享」成分：
    潜变量 u(t) 同时进入混杂对 6、7 的当前观测，残差 R_6(t)、R_7(t) 同期相关 ≈0.98，
    无混杂阶段（ρ=0）≈0.04 —— 门 v2 在 L=2 下仍能开门。

ABP-0.2L_g2（`adapt_triggered_adaptive_v4`）：
    与 00.16 的 v3 完全相同（ABP-0.2L 停止判据条件 ii + 疑点列扩张 + EFP-0.1 δ 剪枝，
    按任意滞后 any_lag 判断、按源列 j 选探针），**唯一区别**：把 v3 里处处使用的残差可疑度
    向量 `ac` 换成门 v2 的 `s = max(ac, cc)`（阈值、预算 B0=2、τ=0.2、δ=10、温度、覆盖奖励全部不变）。
    L=1 有混杂时 s_6≈0.98（旧 ac≈0.36），T_high / 干净列集合不变，风险项权重变大；
    是否改变 L=1 的 picks 由测试与实验核对（00.17 预注册要求 L=1 不退化）。

只吃学习器输出（S、残差、BIC 余量、被动窗口），不接触真值图、潜变量或环境参数。
"""
from __future__ import annotations

import numpy as np

from aionx.primitives.adaptive_budget import BUDGET
from aionx.primitives.adaptive_budget_v2 import prune_passive_columns
from aionx.primitives.adaptive_budget_v3 import (any_lag, clean_parents_ok_v3,
                                                 count_high_ac_additions_v3,
                                                 unverified_high_ac_edges_v3)
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD, residual_autocorr
from aionx.primitives.ebce import EBCELearner, _design
from aionx.primitives.ebce_active import audit_edges, edge_margins, refit_with_structure
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes

CC_THRESHOLD = 0.15       # 门 v2 阈值（与 AC_THRESHOLD 同值，冻结）


def residual_matrix(learner: EBCELearner, episodes) -> np.ndarray:
    """被动窗口上的一步预测残差矩阵 R（按 _design 的展平顺序；与 residual_autocorr 同一口径）。"""
    X, Y = _design(episodes, learner.lags)
    pred = np.zeros_like(Y)
    for d_idx in range(learner.L):
        pred += X[:, d_idx * learner.D:(d_idx + 1) * learner.D] @ learner.W[d_idx].T
    pred += learner.b
    return Y - pred


def residual_cross_corr(learner: EBCELearner, episodes) -> np.ndarray:
    """每个节点的同期残差最大相关 cc_i = max_{j≠i} |corr(R_i(t), R_j(t))|。"""
    R = residual_matrix(learner, episodes)
    D = R.shape[1]
    cc = np.zeros(D, dtype=float)
    if R.shape[0] < 3:
        return cc
    if float(np.std(R)) == 0.0:
        return cc
    for i in range(D):
        ri = R[:, i]
        si = float(np.std(ri))
        if si == 0.0:
            continue
        for j in range(D):
            if j == i:
                continue
            rj = R[:, j]
            if float(np.std(rj)) == 0.0:
                continue
            c = abs(float(np.corrcoef(ri, rj)[0, 1]))
            if c > cc[i]:
                cc[i] = c
    return cc


def gate_suspicion_v2(learner: EBCELearner, episodes):
    """门 v2 残差可疑度：返回 (s, ac, cc)，s_i = max(ac_i, cc_i)。"""
    ac = residual_autocorr(learner, episodes)
    cc = residual_cross_corr(learner, episodes)
    return np.maximum(ac, cc), ac, cc


def confound_trigger_v2(learner: EBCELearner, episodes, cc_threshold: float = CC_THRESHOLD):
    """门 v2 门控：返回 (audit, s, ac, cc)。audit = max(s) ≥ cc_threshold。"""
    s, ac, cc = gate_suspicion_v2(learner, episodes)
    max_s = float(np.max(s)) if s.size else 0.0
    return bool(max_s >= float(cc_threshold)), s, ac, cc


def adapt_triggered_adaptive_v4(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                                lags=(1,), ridge: float = 1e-6,
                                ac_threshold: float = AC_THRESHOLD,
                                cc_threshold: float = CC_THRESHOLD,
                                audit_threshold: float = AUDIT_THRESHOLD,
                                budget: int = BUDGET, ac_tau: float = AC_TAU,
                                cov_bonus: float = COV_BONUS, temp: float = TEMP,
                                prune_delta: float = 0.0) -> dict:
    """ABP-0.2L_g2：ABP-0.2L + 门 v2（s = max(ac, cc) 取代 ac）。返回字段同 v3，另加 s / cc / max_s。"""
    D = int(obs_dim)
    plist = list(passive_window)
    learner = EBCELearner(D, lags=tuple(lags), ridge=float(ridge))
    if prev_S is not None:
        learner.S = np.array(prev_S, dtype=bool)
    learner.fit(plist)
    audit, s, ac_raw, cc = confound_trigger_v2(learner, plist, cc_threshold=cc_threshold)
    max_s = float(np.max(s)) if s.size else 0.0
    max_ac = float(np.max(ac_raw)) if ac_raw.size else 0.0
    picks_r1: list[int] = []
    picks_exp: list[int] = []
    picks: list[int] = []
    additions = 0
    certified = None
    unverified: list[tuple[int, int]] = []
    doubt_cols: list[int] = []
    pruned_all: list[tuple[int, int, int, float]] = []
    _ = ac_threshold  # 旧门阈值保留在签名里供调用方显式对齐（门 v2 用 s 与 cc_threshold）
    if audit:
        margins = edge_margins(learner, plist)
        score = risk_coverage_scores(learner, s, margins, ac_tau=ac_tau,
                                     cov_bonus=cov_bonus, temp=temp)
        picks_r1 = [int(j) for j in select_probes(score, int(budget))]
        sub1 = {int(j): list(inter_by_node[int(j)]) for j in picks_r1}
        S1, log1 = audit_edges(learner, sub1, threshold=audit_threshold)
        audited = set(picks_r1)
        if prune_delta > 0.0:
            S1, rem1 = prune_passive_columns(learner, S1, plist, audited, prune_delta)
            pruned_all.extend(rem1)
        additions = count_high_ac_additions_v3(learner.S, S1, s, cc_threshold)
        unverified = unverified_high_ac_edges_v3(S1, s, audited, cc_threshold)
        parents_ok = clean_parents_ok_v3(S1, s, ac_tau, cc_threshold)
        certified = bool(parents_ok and not unverified)
        if certified:
            stage = "round1"
            S_final, log = S1, dict(log1)
        else:
            stage = "expanded"
            doubt_cols = sorted({int(j) for (_, j) in unverified})
            picks_exp = [int(j) for j in range(D)
                         if int(j) not in audited and (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]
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
            "used": used, "max_ac": max_ac, "ac": [float(x) for x in ac_raw],
            "cc": [float(x) for x in cc], "s": [float(x) for x in s], "max_s": max_s,
            "audit_log": audit_log, "learner": final_learner}