"""AX-MATH-00.10 单元测试：CTAA-0.1（残差自相关触发门 + 切换后触发式自适应）。"""
import inspect

import numpy as np

from aionx.envs.switching_confounded import (D, LAGS, phase_graph, sample_phase_interventional,
                                             sample_phase_passive, truth_mask)
from aionx.primitives.change_audit import (AC_THRESHOLD, AUDIT_THRESHOLD, adapt_triggered,
                                           confound_trigger)
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import audit_edges

NOISE = 0.1
T = 200
_CACHE = {}


def _phase_data(seed=101):
    key = ("data", seed)
    if key not in _CACHE:
        p1 = sample_phase_passive(0, 24, T, NOISE, seed=seed)
        p2 = sample_phase_passive(1, 24, T, NOISE, seed=seed + 1000)
        inter1 = {j: [sample_phase_interventional(0, j, T, NOISE, seed=500 + j)[0]]
                  for j in range(D)}
        _CACHE[key] = (p1, p2, inter1)
    return _CACHE[key]


def test_trigger_detects_confounded_phase_and_not_clean_phase():
    p1, p2, _ = _phase_data()
    L1 = EBCELearner(D, lags=LAGS)
    L1.fit(p1[:16])
    audit1, ac1 = confound_trigger(L1, p1[:16])
    assert audit1 is True
    assert ac1.shape == (D,)
    assert ac1.max() >= 0.3 and ac1[6] > 0.3 and ac1[7] > 0.3
    assert ac1[:6].max() < 0.08
    L2 = EBCELearner(D, lags=LAGS)
    L2.fit(p2[:16])
    audit2, ac2 = confound_trigger(L2, p2[:16])
    assert audit2 is False
    assert ac2.max() < AC_THRESHOLD and ac2.max() < 0.1
    # 阈值是真正的门：同一残差，把阈值抬到 1.0 就不触发，降到 0.0 就触发
    audit_hi, _ = confound_trigger(L1, p1[:16], ac_threshold=1.0)
    audit_lo, _ = confound_trigger(L2, p2[:16], ac_threshold=0.0)
    assert audit_hi is False and audit_lo is True


def test_adapt_triggered_fires_and_uses_audit_on_confounded_phase():
    p1, _, inter1 = _phase_data()
    res = adapt_triggered(None, p1[:16], p1[16:], inter1, D, lags=LAGS)
    assert res["audit"] is True and res["used"] == "intervention"
    assert res["n_intervention"] == 8
    assert res["audit_log"] is not None and len(res["audit_log"]) == 7 * 8   # 8 个源节点 × 7 个 i≠j 目标
    assert res["max_ac"] >= AC_THRESHOLD
    # 与直接调用 audit_edges 的结果一致（触发分支没有偷换机制）
    L = EBCELearner(D, lags=LAGS)
    L.fit(p1[:16])
    S_ref, _ = audit_edges(L, inter1, threshold=AUDIT_THRESHOLD)
    assert np.array_equal(res["S"], S_ref)
    assert np.array_equal(res["S"], truth_mask(phase_graph(0)))   # 混杂阶段审计后精确恢复 P1 真值
    # 返回的 learner 用新结构在被动窗口上重估了权重：结构掩码外权重为 0
    assert np.all(res["learner"].W[~res["S"]] == 0.0)
    assert np.array_equal(res["learner"].S, res["S"])


def test_adapt_triggered_skips_intervention_on_clean_phase():
    _, p2, _ = _phase_data()
    # 门不开时即使干预字典为空也能工作：说明该分支根本不消费干预数据
    res = adapt_triggered(None, p2[:16], p2[16:], {}, D, lags=LAGS)
    assert res["audit"] is False and res["used"] == "passive"
    assert res["n_intervention"] == 0 and res["audit_log"] is None
    # 与直接把 24 条被动回合喂给 EBECE 的结果一致
    L = EBCELearner(D, lags=LAGS)
    L.fit(p2)
    assert np.array_equal(res["S"], L.S)
    assert res["max_ac"] < AC_THRESHOLD


def test_adapt_triggered_reproducible_and_no_side_effect_on_prev():
    p1, _, inter1 = _phase_data()
    prev = np.zeros((1, D, D), dtype=bool)
    prev[0, 0, 1] = True
    prev_copy = prev.copy()
    r1 = adapt_triggered(prev, p1[:16], p1[16:], inter1, D, lags=LAGS)
    r2 = adapt_triggered(prev, p1[:16], p1[16:], inter1, D, lags=LAGS)
    assert np.array_equal(prev, prev_copy)          # 不修改传入的上一阶段结构
    assert np.array_equal(r1["S"], r2["S"])
    assert r1["max_ac"] == r2["max_ac"]
    assert r1["audit_log"] == r2["audit_log"]


def test_change_audit_signatures_do_not_accept_truth():
    p = set(inspect.signature(confound_trigger).parameters)
    assert p == {"learner", "episodes", "ac_threshold"}
    q = set(inspect.signature(adapt_triggered).parameters)
    assert q == {"prev_S", "passive_window", "extra_passive", "inter_by_node", "obs_dim",
                 "lags", "ridge", "ac_threshold", "audit_threshold"}
    for bad in ("A1", "S_true", "truth", "rho", "phase"):
        assert bad not in q and bad not in p