"""AX-MATH-00.15 单元测试：ABP-0.2 停止判据（条件 ii：T_high 不许有未审计源列的已接受入边）
+ 疑点列扩张 + EFP-0.1 证据地板剪枝（prune_passive_columns）。

覆盖：
    - H8 窗口：第一轮 B=2 后认证通过 → round1 停（δ=0 与 δ=10 都停，1.0）；
    - G3 窗口（暖启动 S2）：第一轮沉默 + 未审计列 1、3 有指向 T_high 的伪边 → unverified 非空、
      doubt=[1,3]、扩张 [0,1,2,3,4] 恢复 1.0；δ=10 时 EFP 先剪掉这两条弱伪边（余量 0.56/2.51），
      unverified 清空但 6 仍无干净父边 → 照样扩张；
    - unverified_high_ac_edges 精确语义（只数高 ac 目标、排除已审计与自环）；
    - EFP 对门关被动路径：24 条 P2 被动回合（seed=1）底拟合有 7→0 伪边（余量 0.316）→
      δ=0 保留（F1=0.9677）、δ=10 剪掉（F1=1.0，n_pruned=1）；
    - EFP 尊重 protected_cols：把源列 0 保护起来 → 不剪；δ=0 → 空操作；不修改输入 S；
    - 签名不泄漏真值，PRUNE_DELTA=10.0。
"""
import inspect

import numpy as np

from aionx.envs.sparse_confounded import build_graph_H8
from aionx.envs.switching_confounded import (LAGS, phase_graph, sample_phase_interventional,
                                             sample_phase_passive, truth_mask)
from aionx.primitives.adaptive_budget_v2 import (PRUNE_DELTA, adapt_triggered_adaptive_v2,
                                                 prune_passive_columns, unverified_high_ac_edges)
from aionx.primitives.ebce import EBCELearner

D, NOISE, T_EP = 8, 0.1, 200


def _inter(pi, base):
    return {j: [sample_phase_interventional(pi, j, T_EP, NOISE, seed=base + 100 * pi + j)[0]]
            for j in range(D)}


def _f1(S, T):
    S = np.asarray(S, bool)[0] if np.asarray(S).ndim == 3 else np.asarray(S, bool)
    T = np.asarray(T, bool)[0] if np.asarray(T).ndim == 3 else np.asarray(T, bool)
    tp = int((S & T).sum())
    p = tp / max(int(S.sum()), 1)
    r = tp / int(T.sum())
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def test_h8_round1_certified_v2_both_deltas():
    eps = sample_phase_passive(0, 24, T_EP, NOISE, seed=101)
    T = truth_mask(build_graph_H8())
    for delta in (0.0, PRUNE_DELTA):
        res = adapt_triggered_adaptive_v2(None, eps[:16], eps[16:], _inter(0, 1500), D, lags=LAGS,
                                          prune_delta=delta)
        assert res["audit"] is True and res["stage"] == "round1" and res["certified_round1"] is True
        assert res["picks_round1"] == [5, 6] and res["picks_expanded"] == []
        assert res["picks"] == [5, 6] and res["n_intervention"] == 2
        assert res["unverified_round1"] == [] and res["doubt_cols"] == []
        assert res["n_pruned"] == 0
        assert np.array_equal(res["S"], T) and _f1(res["S"], T) == 1.0


def test_g3_unverified_doubt_columns_and_efp_pre_prune():
    S2 = truth_mask(phase_graph(1)).copy()                 # P2（去混杂）结构作暖启动
    win = sample_phase_passive(2, 16, T_EP, NOISE, seed=2101)
    ext = sample_phase_passive(2, 8, T_EP, NOISE, seed=2102)
    inter = _inter(2, 1500)
    T3 = truth_mask(phase_graph(2))
    # δ=0：第一轮沉默后，未审计列 1、3 上各有一条指向 T_high 目标 6 的伪边（6←1、6←3）
    r0 = adapt_triggered_adaptive_v2(S2, win, ext, inter, D, lags=LAGS, prune_delta=0.0)
    assert r0["stage"] == "expanded" and r0["certified_round1"] is False
    assert r0["picks_round1"] == [6, 5]
    assert r0["unverified_round1"] == [[6, 1], [6, 3]] and r0["doubt_cols"] == [1, 3]
    assert r0["picks_expanded"] == [0, 1, 2, 3, 4] and r0["picks"] == [6, 5, 0, 1, 2, 3, 4]
    assert r0["n_intervention"] == 7 and r0["n_pruned"] == 0 and _f1(r0["S"], T3) == 1.0
    # δ=10：EFP 在停止判据之前剪掉 6←1（余量 0.56）与 6←3（余量 2.51）→ unverified 清空，
    # 但目标 6 没有来自干净列的父边（parents_ok=False）→ 仍然扩张，结果不变
    r10 = adapt_triggered_adaptive_v2(S2, win, ext, inter, D, lags=LAGS, prune_delta=PRUNE_DELTA)
    assert r10["stage"] == "expanded" and r10["certified_round1"] is False
    assert r10["n_pruned"] == 2 and r10["unverified_round1"] == [] and r10["doubt_cols"] == []
    pruned = {(i, j) for (_, i, j, m) in r10["pruned_edges"]}
    assert pruned == {(6, 1), (6, 3)}
    assert all(0.0 < m < PRUNE_DELTA for (_, _, _, m) in r10["pruned_edges"])
    assert r10["picks_expanded"] == [0, 1, 2, 3, 4] and r10["n_intervention"] == 7
    assert _f1(r10["S"], T3) == 1.0


def test_unverified_high_ac_edges_exact_semantics():
    ac = np.array([0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.36, 0.36])
    S = np.zeros((1, 8, 8), dtype=bool)
    S[0, 6, 5] = True      # 6 的干净父边（5 未审计 → 但在本轮 audited={5}）
    S[0, 6, 1] = True      # 6 的未审计父边（1 ∉ audited）
    S[0, 7, 6] = True      # 7 的未审计父边（源列 6 被混杂、未审计）
    S[0, 7, 7] = True      # 自环不算
    S[0, 2, 0] = True      # 目标 2 不是高 ac（ac_2=0.01 < 0.15）→ 不计
    out = unverified_high_ac_edges(S, ac, audited={5}, ac_threshold=0.15)
    assert out == [(6, 1), (7, 6)]
    assert unverified_high_ac_edges(S, ac, audited={5, 1}, ac_threshold=0.15) == [(7, 6)]
    assert unverified_high_ac_edges(S, ac, audited={5, 1, 6}, ac_threshold=0.15) == []
    # 阈值提高到 0.40 → T_high 为空 → 无未验证边
    assert unverified_high_ac_edges(S, ac, audited={5}, ac_threshold=0.40) == []


def test_efp_prunes_weak_passive_fp_and_respects_protected():
    S1 = truth_mask(phase_graph(0)).copy()
    T2 = truth_mask(phase_graph(1))
    eps = sample_phase_passive(1, 24, T_EP, NOISE, seed=1)      # 门关（P2 去混杂）
    inter = _inter(1, 1500)
    # 基线 δ=0：24 条被动拟合残留伪边 7←0（F1=30/31）
    r0 = adapt_triggered_adaptive_v2(S1, eps[:16], eps[16:], inter, D, lags=LAGS, prune_delta=0.0)
    assert r0["audit"] is False and r0["stage"] == "passive" and r0["picks"] == []
    assert r0["n_pruned"] == 0 and r0["n_intervention"] == 0
    assert abs(_f1(r0["S"], T2) - 30 / 31) < 1e-9
    # δ=10：剪掉该弱伪边 → 精确恢复
    r10 = adapt_triggered_adaptive_v2(S1, eps[:16], eps[16:], inter, D, lags=LAGS,
                                      prune_delta=PRUNE_DELTA)
    assert r10["stage"] == "passive" and r10["picks"] == [] and r10["n_intervention"] == 0
    assert r10["n_pruned"] == 1 and len(r10["pruned_edges"]) == 1
    d, i, j, m = r10["pruned_edges"][0]
    assert (d, i, j) == (0, 7, 0) and 0.0 < m < PRUNE_DELTA
    assert _f1(r10["S"], T2) == 1.0
    # 直接调 prune_passive_columns：保护源列 0 → 不剪；δ=0 → 空操作；不修改输入 S
    L = EBCELearner(D, lags=LAGS)
    L.S = S1.copy()
    L.fit(eps)
    S_in = L.S.copy()
    Sp, rem_p = prune_passive_columns(L, L.S, eps, protected_cols={0}, delta=PRUNE_DELTA)
    assert rem_p == [] and np.array_equal(Sp, L.S) and np.array_equal(L.S, S_in)
    assert abs(_f1(Sp, T2) - 30 / 31) < 1e-9
    Sp0, rem0 = prune_passive_columns(L, L.S, eps, protected_cols=set(), delta=0.0)
    assert rem0 == [] and np.array_equal(Sp0, L.S)
    S_called = L.S.copy()
    Sp_free, rem_free = prune_passive_columns(L, L.S, eps, protected_cols=set(), delta=PRUNE_DELTA)
    assert np.array_equal(L.S, S_called)                        # 输入不被就地修改
    assert len(rem_free) == 1 and rem_free[0][1:3] == (7, 0)
    assert bool(S_called[0, 7, 0]) is True and bool(Sp_free[0, 7, 0]) is False
    assert not np.array_equal(S_called, Sp_free)


def test_signature_no_truth():
    p = set(inspect.signature(adapt_triggered_adaptive_v2).parameters)
    assert p == {"prev_S", "passive_window", "extra_passive", "inter_by_node", "obs_dim", "lags",
                 "ridge", "ac_threshold", "audit_threshold", "budget", "ac_tau", "cov_bonus", "temp",
                 "prune_delta"}
    for bad in ("A1", "S_true", "truth", "rho", "pairs", "latent", "u", "env"):
        assert bad not in p
    q = set(inspect.signature(prune_passive_columns).parameters)
    assert q == {"template", "S", "episodes", "protected_cols", "delta"}
    assert PRUNE_DELTA == 10.0