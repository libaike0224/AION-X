"""AX-MATH-00.13 单元测试：CTAA-0.2（预算受限的触发式审计，adapt_triggered_budget）。

覆盖：
    - 门开时只审计 picks 里的源列、n_intervention==budget、未选列保持被动判定；
    - 默认 selector = RCS-0.1（picks 与 00.12 静态 canon 一致），对照 selector 生效；
    - budget=D + all_nodes_selector 与 CTAA-0.1（adapt_triggered）逐位等价；
    - 门关时不花干预、额外 8 条被动回合进入拟合（used="passive"）；
    - 签名不泄漏真值。
"""
import inspect

import numpy as np

from aionx.envs.sparse_confounded import build_graph_H8
from aionx.envs.switching_confounded import (D as D8, LAGS, phase_graph, sample_phase_interventional,
                                             sample_phase_passive, truth_mask)
from aionx.primitives.change_audit import adapt_triggered
from aionx.primitives.change_audit_budget import (BUDGET, all_nodes_selector, adapt_triggered_budget,
                                                  first_nodes_selector)
from aionx.primitives.ebce import EBCELearner

NOISE, T_EP = 0.1, 200


def _inter(pi, base):
    return {j: [sample_phase_interventional(pi, j, T_EP, NOISE, seed=base + 100 * pi + j)[0]]
            for j in range(D8)}


def _h8_window(seed=101):
    eps = sample_phase_passive(0, 24, T_EP, NOISE, seed=seed)
    return eps[:16], eps[16:], _inter(0, 1500)


def test_gate_open_audits_only_selected_columns():
    win, extra, inter = _h8_window(101)
    res = adapt_triggered_budget(None, win, extra, inter, D8, lags=LAGS, budget=2, selector=None)
    assert res["audit"] is True and res["used"] == "intervention"
    assert res["picks"] == [5, 6]                      # 00.12 canon 101 的 RCS picks
    assert res["n_intervention"] == 2 == BUDGET
    assert res["S"].shape == (1, 8, 8) and bool(res["S"].dtype == bool)
    # 只审计了 picks 的两个源列：audit_log 的源节点集合 ⊆ picks，且恰好覆盖 2 列
    srcs = {int(k.split(",")[2]) for k in res["audit_log"]}
    assert srcs == set(res["picks"])
    assert len(res["audit_log"]) == 2 * 7              # 每列 7 个目标 i≠j
    # 结构与 00.12 静态实测一致：精确恢复 H8 真值
    T = truth_mask(build_graph_H8())[0]
    assert np.array_equal(res["S"][0], T)
    assert res["max_ac"] >= 0.15


def test_budget_one_audits_one_column_and_keeps_others_passive():
    win, extra, inter = _h8_window(101)
    res1 = adapt_triggered_budget(None, win, extra, inter, D8, lags=LAGS, budget=1, selector=None)
    assert res1["audit"] is True and len(res1["picks"]) == 1 and res1["n_intervention"] == 1
    srcs = {int(k.split(",")[2]) for k in res1["audit_log"]}
    assert srcs == set(res1["picks"])
    # 没被探测的列必须与被动拟合结果一致（只被改动的列 = picks）
    L = EBCELearner(D8, lags=LAGS)
    L.fit(list(win))
    pick = res1["picks"][0]
    for j in range(D8):
        if j != pick:
            assert np.array_equal(res1["S"][:, :, j], L.S[:, :, j])
    # budget=1 时只探测了 1 列 → 另一处缺口仍在（不如 budget=2）
    T = truth_mask(build_graph_H8())[0]
    assert not np.array_equal(res1["S"][0], T)


def test_budget_d_with_all_nodes_selector_equals_ctaa_v1():
    win, extra, inter = _h8_window(101)
    r1 = adapt_triggered(None, win, extra, inter, D8, lags=LAGS)
    r2 = adapt_triggered_budget(None, win, extra, inter, D8, lags=LAGS, budget=D8,
                                selector=all_nodes_selector)
    assert np.array_equal(np.array(r1["S"]), np.array(r2["S"]))
    assert np.allclose(r1["learner"].W, r2["learner"].W) and np.allclose(r1["learner"].b, r2["learner"].b)
    assert r2["picks"] == list(range(D8)) and r2["n_intervention"] == D8


def test_first_nodes_selector_is_fixed_prefix():
    win, extra, inter = _h8_window(101)
    res = adapt_triggered_budget(None, win, extra, inter, D8, lags=LAGS, budget=2,
                                 selector=first_nodes_selector)
    assert res["audit"] is True and res["picks"] == [0, 1] and res["n_intervention"] == 2
    srcs = {int(k.split(",")[2]) for k in res["audit_log"]}
    assert srcs == {0, 1}


def test_gate_closed_spends_no_intervention_and_uses_extra_passive():
    # P2（去混杂）窗口：暖启动 P1 真值结构 → 门应关闭
    S1 = truth_mask(phase_graph(0)).copy()
    win = sample_phase_passive(1, 16, T_EP, NOISE, seed=201)
    extra = sample_phase_passive(1, 8, T_EP, NOISE, seed=202)
    res = adapt_triggered_budget(S1, win, extra, _inter(1, 1500), D8, lags=LAGS, budget=2)
    assert res["audit"] is False and res["used"] == "passive"
    assert res["picks"] == [] and res["n_intervention"] == 0 and res["audit_log"] is None
    # 被动分支：在 window+extra 共 24 条回合上拟合（等价于直接 fit(24 条)）
    L = EBCELearner(D8, lags=LAGS)
    L.S = S1.copy()
    L.fit(list(win) + list(extra))
    assert np.array_equal(res["S"], L.S) and np.allclose(res["learner"].W, L.W)


def test_selector_inputs_only_learner_outputs():
    p = set(inspect.signature(adapt_triggered_budget).parameters)
    assert p == {"prev_S", "passive_window", "extra_passive", "inter_by_node", "obs_dim", "lags",
                 "ridge", "ac_threshold", "audit_threshold", "budget", "ac_tau", "cov_bonus",
                 "temp", "selector"}
    for bad in ("A1", "S_true", "truth", "rho", "pairs", "latent", "u", "env"):
        assert bad not in p
    q = set(inspect.signature(all_nodes_selector).parameters)
    r = set(inspect.signature(first_nodes_selector).parameters)
    assert q == {"learner", "ac", "margins", "budget"} and r == {*q}
    # 默认 budget 常数
    assert BUDGET == 2