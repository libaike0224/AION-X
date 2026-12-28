"""AX-MATH-00.19 新原语：审计器 v3（v2 + 自环深滞后通道）+ ABP-0.2L_g2 + 审计器 v3。

相对 00.18 v5 的唯一变化：2SLS 的同一回归同时给出**自身滞后系数** x_i(t−d) 的 t（t_own）；
`audit_edges_v3` 额外收集每个目标 i 的 (d≥2) 自环证据 max_j |t_own|（j 遍历所有被审计源列，j≠i）；
`adapt_triggered_adaptive_v6` 在合并两轮审计、EFP 之后，对每个有证据的 (d≥2, i) 自环做判决：
    S_final[d, i, i] = (max_j |t_own^{(j)}_d| >= audit_t)      （证据不足/无证据 → 保持被动结构）
理由：C3 真值里 lag2 自环为 0（只有 lag1 自环 0.5）；00.18 的残余 FP 主源是被混杂节点 6/7 的
被动 lag2 自环（吸收 u(t) 持续性），而 do(x_j) 审计只审 j≠i 的源列、EFP 又跳过 i==j（自环从不被剪）
→ 自环从不被任何机制质疑。do(x_j)（j≠i）下 x_i 的结构方程未被 do 改写，且 s_j(t−1..t−3L) 与 u(t)、ε(t)
独立，同一 2SLS 的 own-lag 系数一致估计 → 可用它做自环的可证伪检验：证实不了就拒绝。
d=1（lag1）与 L=1 路径：完全不动（L=1 时 z_lags=()、深滞后/自环块不执行 → 与 v4/v5 逐位一致）。

（以下为 00.18 文档，保留）审计器 v2（IV 深滞后审计）+ ABP-0.2L_g2 + 审计器 v2。

背景（00.17 的第二层边界，见 docs/ax_math_00_17_report.md §6）：
    门 v2 在 C3（L=2 二阶滞后 + 混杂）的混杂相按需开门后，审计器（`ebce_active.audit_edges`，
    全回归 OLS + ΔBIC）暴露第二层边界：
      1. **深层滞后的内生控制偏差**：do(x_j) 回合上，目标 i 的方程里其它节点的滞后列（尤其
         被混杂节点的 lag1/lag2 列）与未观测潜变量 u(t) 相关；被审计列 s_j(t−d)（d≥2）又与
         这些内生列（含 s_j(t−1) 经真滞后链传播的项）共线 → FWL 的残差化把内生混杂通道的
         偏差漏到外生干预列上：do(x5) 对目标 6/7 接受伪 lag2 边（ΔBIC 23.6/24.0），do(x4)
         对目标 7 反而拒绝真 lag2 边 7←4（ΔBIC −3.1）。
      2. **残差自相关门**（00.16）已由 00.17 门 v2 修掉。
      3. 被动拟合在混杂节点上保留伪 lag2 自环 6←6、7←7（吸收潜变量持续性；自环不由 do 审计）。

审计器 v2（`audit_edges_v2`）的识别策略：
    - **d = 1（lag1 行）**：保持 00.8 的原审计 —— 全回归 OLS 的 ΔBIC_drop ≥ threshold。
      理由：do(x_j) 下 s_j(t−1) 独立于 t−1 之前的一切（含所有内生滞后列与 u(t)），
      lag1 列不存在上述内生共线溢出；00.15–00.17 的 L=1/L=2 实测 lag1 全对。
    - **d ≥ 2（深滞后行，仅当 L≥2）**：改用**工具变量（2SLS）审计**：
        结构方程（目标 i，do(x_j) 回合）：
            x_i(t) = Σ_{d∈lags} a_d x_i(t−d) + Σ_{d∈lags} w_d s_j(t−d) + Σ_{k∈C} c_k x_k(t−1) + b + e(t)
        其中 C 是「当前被动结构 S[0,i,k]=1、k≠i,j、且门 v2 可疑度 s_k < ac_tau（干净）」的 lag1 父节点
        （干净的已认证中介，用来挡住经干净中介的间接因果路径，例如 C3 里 do(x1)→x2(t−1)→x3(t)）。
        工具集 Z = {s_j(t−1), ..., s_j(t−3L)} ∪ C ∪ {1}：持续随机化 do 下 s_j 的任意滞后都与
        u(t)、ε(t) 独立，故为有效工具；被混杂目标自身滞后 x_i(t−d) 与 u(t) 相关 → 用 2SLS 一致估计。
        判据：|t_d| ≥ AUDIT_T（=3.9；与 ΔBIC_drop=10 在 n≈200 时等价：ΔBIC≈t²−log n，
        10+log 200 ≈ 15.3 → |t|≈3.9）。不显著 → 不接受该深滞后边。

只吃学习器输出（S、残差可疑度 s、被动窗口）与干预回合，不接触真值图、潜变量或环境参数。
ABP-0.2L_g2 的其余部分（门 v2、条件 ii、疑点列扩张、EFP-0.1 δ=10、按源列选探针、预算 B0=2）
与 00.17 v4 逐行相同。
"""
from __future__ import annotations

import math

import numpy as np

from aionx.primitives.adaptive_budget import BUDGET
from aionx.primitives.adaptive_budget_v2 import prune_passive_columns
from aionx.primitives.adaptive_budget_v3 import (any_lag, clean_parents_ok_v3,
                                                 count_high_ac_additions_v3,
                                                 unverified_high_ac_edges_v3)
from aionx.primitives.adaptive_budget_v4 import (CC_THRESHOLD, confound_trigger_v2)
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD
from aionx.primitives.ebce import EBCELearner, _design
from aionx.primitives.ebce_active import edge_margins, refit_with_structure
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes

AUDIT_T = 3.9             # 审计器 v2 深滞后 2SLS 的 |t| 阈值（冻结；与 ΔBIC_drop=10, n=200 等价）


def _iv_lag_t_both(episodes, i: int, j: int, lags, z_lags, ctrl_cols, ridge_z: float = 0.0):
    """do(x_j) 回合上目标 i 的 2SLS：返回 (t_s, t_own)。

    X = [x_i(t−d) d∈lags] + [s_j(t−d) d∈lags] + [x_k(t−1) (k,1)∈ctrl_cols] + 1
    Z = [s_j(t−z) z∈z_lags] + [x_k(t−1) (k,1)∈ctrl_cols] + 1
    t_s[k]   = 第 k 个滞后 d=lags[k] 的 s_j(t−d) 系数 t（交叉边审计，与 v5 逐位相同）；
    t_own[k] = 第 k 个滞后 d=lags[k] 的 x_i(t−d) 系数 t（自身滞后：lag≥2 时为自环审计证据）。
    退化（行数不足/奇异）→ 两个列表全 0（拒绝），不抛异常。
    """
    lags = tuple(int(d) for d in lags)
    z_lags = tuple(int(z) for z in z_lags)
    ctrl_cols = [(int(k), int(d)) for (k, d) in ctrl_cols]
    L = len(lags)
    mx = max(max(lags), max(z_lags), max([d for _, d in ctrl_cols], default=1))
    rows = []
    for e in episodes:
        e = np.asarray(e, dtype=float)
        Tm = len(e)
        s = e[:, int(j)]
        for t in range(mx, Tm):
            r = [e[t, int(i)]]
            r += [e[t - d, int(i)] for d in lags]
            r += [s[t - d] for d in lags]
            r += [s[t - z] for z in z_lags]
            r += [e[t - d, k] for (k, d) in ctrl_cols]
            rows.append(r)
    if len(rows) < (2 * L + len(ctrl_cols) + 4):
        return [0.0] * L, [0.0] * L
    A = np.array(rows, dtype=float)
    n = A.shape[0]
    p = 1
    y = A[:, 0]
    Yl = A[:, p:p + L]; p += L
    Scols = A[:, p:p + L]; p += L
    Zex = A[:, p:p + len(z_lags)]; p += len(z_lags)
    C = A[:, p:]
    X = np.column_stack([Yl, Scols, C, np.ones(n)])
    Z = np.column_stack([Zex, C, np.ones(n)])
    ZtZ = Z.T @ Z
    try:
        Pz = Z @ np.linalg.pinv(ZtZ) @ Z.T
        XtPX = X.T @ Pz @ X
        XtPy = X.T @ Pz @ y
        beta = np.linalg.pinv(XtPX) @ XtPy
    except np.linalg.LinAlgError:
        return [0.0] * L, [0.0] * L
    resid = y - X @ beta
    sig2 = float(resid @ resid) / max(n - 1, 1)
    Xhat = Pz @ X
    XhX = Xhat.T @ Xhat
    Ainv = np.linalg.pinv(XhX)
    V = sig2 * (Ainv @ XhX @ Ainv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    t = beta / se
    return [float(t[L + d]) for d in range(L)], [float(t[d]) for d in range(L)]


def _iv_lag_t(episodes, i: int, j: int, lags, z_lags, ctrl_cols, ridge_z: float = 0.0) -> list[float]:
    """只返回 s_j 各滞后系数的 t（与 00.18 v5 逐位一致的包装）。"""
    ts, _ = _iv_lag_t_both(episodes, i, j, lags, z_lags, ctrl_cols, ridge_z=ridge_z)
    return ts


def _clean_ctrl_cols(learner: EBCELearner, i: int, j: int, s, ac_tau: float) -> list[tuple[int, int]]:
    """目标 i 的干净 lag1 父节点（当前被动结构 S[0,i,k]=1，k≠i,j，s_k < ac_tau）。"""
    out = []
    for k in range(learner.D):
        if k == i or k == j:
            continue
        if bool(learner.S[0, i, k]) and (s is None or float(s[k]) < float(ac_tau)):
            out.append((int(k), 1))
    return out


def audit_edges_v3(learner: EBCELearner, inter_by_node: dict, threshold: float = AUDIT_THRESHOLD,
                   s=None, ac_tau: float = AC_TAU, t_threshold: float = AUDIT_T):
    """审计器 v2：lag1 用全回归 ΔBIC（原审计）；lag≥2 用 2SLS |t| 阈值（仪器 = s 的深滞后 + 干净控制）。

    返回 (S_new, log, iv_info)：log[(d,i,j)] = ΔBIC_drop（d=1）或 t_IV（d≥2）；
    iv_info = {"n_tests": int, "max_abs_t": float}。
    """
    S_new = np.array(learner.S, dtype=bool)
    log = {}
    n_tests = 0
    max_abs_t = 0.0
    own_best = {}
    lags = tuple(learner.lags)
    L = learner.L
    z_lags = tuple(range(1, 3 * L + 1)) if L >= 2 else ()
    for j, eps in inter_by_node.items():
        j = int(j)
        X, Y = _design(eps, lags)
        cols_all = list(range(learner.n_cand))
        # ---------- d=1：原全回归 ΔBIC（不动） ----------
        full_cache = {}
        for i in range(learner.D):
            if i == j:
                continue
            full = learner._bic(X, Y[:, i], cols_all, learner.ridge)
            full_cache[i] = full
            c = 0 * learner.D + j           # lags[0] == 1
            wo = [c2 for c2 in cols_all if c2 != c]
            delta = learner._bic(X, Y[:, i], wo, learner.ridge) - full
            S_new[0, i, j] = bool(delta >= threshold)
            log[(0, i, j)] = float(delta)
        # ---------- d≥2：2SLS 深滞后审计 ----------
        if L >= 2 and z_lags:
            for i in range(learner.D):
                if i == j:
                    continue
                ctrl = _clean_ctrl_cols(learner, i, j, s, ac_tau)
                ts, town = _iv_lag_t_both(eps, i, j, lags, z_lags, ctrl)
                for d_idx in range(1, L):
                    td = float(ts[d_idx])
                    n_tests += 1
                    max_abs_t = max(max_abs_t, abs(td))
                    S_new[d_idx, i, j] = bool(abs(td) >= float(t_threshold))
                    log[(d_idx, i, j)] = float(td)
                    to = float(town[d_idx])
                    key = (int(d_idx), int(i))
                    if key not in own_best or abs(to) > own_best[key][0]:
                        own_best[key] = (abs(to), to, int(j))
    info = {"n_tests": int(n_tests), "max_abs_t": float(max_abs_t),
            "own_t": {k: (float(v[0]), float(v[1]), int(v[2])) for k, v in own_best.items()},
            "n_own_tests": int(len(own_best)),
            "max_abs_own_t": float(max([v[0] for v in own_best.values()], default=0.0))}
    return S_new, log, info


def adapt_triggered_adaptive_v6(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                                lags=(1,), ridge: float = 1e-6,
                                ac_threshold: float = AC_THRESHOLD,
                                cc_threshold: float = CC_THRESHOLD,
                                audit_threshold: float = AUDIT_THRESHOLD,
                                audit_t: float = AUDIT_T,
                                budget: int = BUDGET, ac_tau: float = AC_TAU,
                                cov_bonus: float = COV_BONUS, temp: float = TEMP,
                                prune_delta: float = 0.0) -> dict:
    """ABP-0.2L_g2 + 审计器 v3（v2 + 自环深滞后通道）。返回字段同 v5，另加 max_abs_own_t / n_self_tests / self_loop_decisions。"""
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
        if certified:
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
        # ---- 自环深滞后通道（审计器 v3）：合并两轮 own-lag 证据后判决 ----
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