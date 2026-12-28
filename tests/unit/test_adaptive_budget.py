"""AX-MATH-00.14 单元测试：ABP-0.1（自适应预算触发式审计，adapt_triggered_adaptive）。

覆盖：
    - H8 窗口：第一轮 RCS B=2 后「干净父边认证」通过 → 停（stage=round1，2 条干预，精确恢复）；
    - G3 窗口：第一轮探测沉默（混杂目标没有干净父边）→ 扩张到剩余干净列（stage=expanded），
      恢复结构，而同窗口固定 B=2 只有 0.933；
    - 门关：不花干预、追加 8 条被动回合（stage=passive）；
    - 停止/扩张辅助函数的精确语义（只数高 ac 目标的新增边、只认干净父边、自环不算）；
    - 签名不泄漏真值。
"""
import inspect

import numpy as np

from aionx.envs.sparse_confounded import build_graph_H8
from aionx.envs.switching_confounded import (LAGS, phase_graph, sample_phase_interventional,
                                             sample_phase_passive, truth_mask)
from aionx.primitives.adaptive_budget import (BUDGET, adapt_triggered_adaptive,
                                              count_high_ac_additions, high_ac_clean_parents_ok,
                                              high_ac_targets)
from aionx.primitives.change_audit_budget import adapt_triggered_budget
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


def test_h8_round1_certified_stops_at_budget_two():
    eps = sample_phase_passive(0, 24, T_EP, NOISE, seed=101)
    res = adapt_triggered_adaptive(None, eps[:16], eps[16:], _inter(0, 1500), D, lags=LAGS)
    assert res["audit"] is True and res["used"] == "intervention"
    assert res["stage"] == "round1" and res["certified_round1"] is True
    assert res["picks_round1"] == [5, 6] and res["picks_expanded"] == []
    assert res["picks"] == [5, 6] and res["n_intervention"] == 2 == BUDGET
    assert res["additions_high_ac"] == 2
    T = truth_mask(build_graph_H8())
    assert np.array_equal(res["S"], T) and _f1(res["S"], T) == 1.0


def test_g3_silent_round1_expands_to_remaining_clean_columns():
    S2 = truth_mask(phase_graph(1)).copy()                 # P2（去混杂）结构作暖启动
    win = sample_phase_passive(2, 16, T_EP, NOISE, seed=2101)
    ext = sample_phase_passive(2, 8, T_EP, NOISE, seed=2102)
    inter = _inter(2, 1500)
    res = adapt_triggered_adaptive(S2, win, ext, inter, D, lags=LAGS)
    T3 = truth_mask(phase_graph(2))
    assert res["audit"] is True and res["stage"] == "expanded"
    assert res["certified_round1"] is False and res["additions_high_ac"] == 0
    assert res["picks_round1"] == [6, 5]
    assert res["picks_expanded"] == [0, 1, 2, 3, 4]        # 所有剩余干净列（ac<0.2，不含 6/7）
    assert res["picks"] == [6, 5, 0, 1, 2, 3, 4] and res["n_intervention"] == 7
    assert _f1(res["S"], T3) == 1.0
    # 对照：同一窗口固定 B=2 只有 0.9333 —— 扩张带来的恢复是真的
    rf = adapt_triggered_budget(S2, win, ext, inter, D, lags=LAGS, budget=2, selector=None)
    assert rf["picks"] == [6, 5] and rf["n_intervention"] == 2
    assert abs(_f1(rf["S"], T3) - 0.9333) < 5e-4


def test_gate_closed_p2_uses_passive_branch():
    S1 = truth_mask(phase_graph(0)).copy()
    win = sample_phase_passive(1, 16, T_EP, NOISE, seed=201)
    ext = sample_phase_passive(1, 8, T_EP, NOISE, seed=202)
    res = adapt_triggered_adaptive(S1, win, ext, _inter(1, 1500), D, lags=LAGS)
    assert res["audit"] is False and res["stage"] == "passive" and res["used"] == "passive"
    assert res["picks"] == [] and res["picks_round1"] == [] and res["picks_expanded"] == []
    assert res["n_intervention"] == 0 and res["certified_round1"] is None and res["audit_log"] is None
    L = EBCELearner(D, lags=LAGS)
    L.S = S1.copy()
    L.fit(list(win) + list(ext))
    assert np.array_equal(res["S"], L.S) and np.allclose(res["learner"].W, L.W)


def test_stop_criterion_helpers_exact_semantics():
    ac = np.array([0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.36, 0.36])
    assert high_ac_targets(ac, 0.15) == [6, 7]
    assert high_ac_targets(ac, 0.40) == []
    S = np.zeros((1, 8, 8), dtype=bool)
    S[0, 6, 5] = True     # 6 有一条干净父边 5
    # 7 只有一条来自被混杂源 6 的伪边 → 不算干净父边 → 未认证
    S[0, 7, 6] = True
    assert high_ac_clean_parents_ok(S, ac, 0.2, 0.15) is False
    S[0, 7, 4] = True     # 补上干净父边 4 → 认证通过
    assert high_ac_clean_parents_ok(S, ac, 0.2, 0.15) is True
    # 自环不算干净父边（ac_6=0.36 ≥ ac_tau，即便加上也不改变结果）
    S2 = np.zeros((1, 8, 8), dtype=bool)
    S2[0, 6, 6] = True
    S2[0, 6, 5] = True
    S2[0, 7, 4] = True
    assert high_ac_clean_parents_ok(S2, ac, 0.2, 0.15) is True
    # count_high_ac_additions：只数 i ∈ T_high 的 0→1 交叉边（删除不计、非高 ac 目标不计）
    before = np.zeros((1, 8, 8), dtype=bool)
    before[0, 6, 5] = True
    after = before.copy()
    after[0, 6, 5] = False       # 删除：不计
    after[0, 6, 3] = True        # 6←3 新增：计 1
    after[0, 7, 4] = True        # 7←4 新增：计 1
    after[0, 2, 1] = True        # 目标 2 不是高 ac：不计
    assert count_high_ac_additions(before, after, ac, 0.15) == 2


def test_signature_no_truth():
    p = set(inspect.signature(adapt_triggered_adaptive).parameters)
    assert p == {"prev_S", "passive_window", "extra_passive", "inter_by_node", "obs_dim", "lags",
                 "ridge", "ac_threshold", "audit_threshold", "budget", "ac_tau", "cov_bonus", "temp"}
    for bad in ("A1", "S_true", "truth", "rho", "pairs", "latent", "u", "env"):
        assert bad not in p
    assert BUDGET == 2