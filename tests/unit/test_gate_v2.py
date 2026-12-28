"""AX-MATH-00.17 单元测试：门 v2（残差依赖门 s=max(ac,cc)）+ ABP-0.2L_g2（v4）。

覆盖：
    - residual_cross_corr：C3（L=2）混杂相 cc[6],cc[7] > 0.9，去混杂相 max cc < 0.1；C1 双混杂对同理；
    - gate_suspicion_v2：s = max(ac, cc) 逐元素成立（构造性断言）；
    - confound_trigger_v2 修好 00.16 的边界：C3 P1 同一学习器/窗口上旧门 ac 全 < 0.15 门关，
      门 v2 s ≈ 0.98 门开；去混杂相（C3 P2）门 v2 关闭；
    - v4 在门关（L=1 去混杂窗口，或 cc_threshold 设到 1.5 强制关）时与 v3 逐字段一致（被动分支不改行为）；
    - v4 在 C3 混杂窗口上审计触发、返回有限、S 形状 (2,8,8)、picks 非空、干预条数 = picks 数；
    - 签名为纯观测量（不接触真值/潜变量/环境参数）。
"""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives import adaptive_budget_v3 as v3  # noqa: E402
from aionx.primitives import adaptive_budget_v4 as v4  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, confound_trigger  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402

NOISE, T_EP = 0.1, 200


def _inter(nm, pi, base=1500):
    D = sc.obs_dim(nm)
    return {j: [sc.sample_interventional(nm, pi, j, T_EP, NOISE, seed=base + 100 * pi + j)[0]]
            for j in range(D)}


def test_cc_high_only_on_confounded_phases():
    for nm, on, off in (("C3", 0, 1), ("C1", 0, 1), ("C2", 0, 1)):
        D, lags = sc.obs_dim(nm), sc.lags_of(nm)
        L_on = EBCELearner(D, lags=lags)
        L_on.fit(sc.sample_passive(nm, on, 16, T_EP, NOISE, seed=101))
        cc_on = v4.residual_cross_corr(L_on, sc.sample_passive(nm, on, 16, T_EP, NOISE, seed=101))
        pairs = sc.spec(nm)["pairs"]
        for (a, b) in pairs:
            assert cc_on[a] > 0.9 and cc_on[b] > 0.9, (nm, a, b, cc_on[a], cc_on[b])
        clean = [i for i in range(D) if all(i not in pr for pr in pairs)]
        assert max(float(cc_on[i]) for i in clean) < 0.15

        L_off = EBCELearner(D, lags=lags)
        L_off.fit(sc.sample_passive(nm, off, 16, T_EP, NOISE, seed=101))
        cc_off = v4.residual_cross_corr(L_off, sc.sample_passive(nm, off, 16, T_EP, NOISE, seed=101))
        assert float(np.max(cc_off)) < 0.15


def test_gate_suspicion_is_elementwise_max_of_ac_and_cc():
    eps = sc.sample_passive("C3", 0, 16, T_EP, NOISE, seed=101)
    L = EBCELearner(8, lags=(1, 2))
    L.fit(eps)
    s, ac, cc = v4.gate_suspicion_v2(L, eps)
    assert np.array_equal(s, np.maximum(ac, cc))
    assert s[6] > 0.9 and s[7] > 0.9 and ac[6] < AC_THRESHOLD and ac[7] < AC_THRESHOLD


def test_gate_v2_fixes_l2_blind_spot_where_old_gate_closed():
    eps = sc.sample_passive("C3", 0, 16, T_EP, NOISE, seed=101)
    L = EBCELearner(8, lags=(1, 2))
    L.fit(eps)
    audit_old, ac_old = confound_trigger(L, eps, ac_threshold=AC_THRESHOLD)
    audit_new, s, ac, cc = v4.confound_trigger_v2(L, eps)
    assert audit_old is False and float(np.max(ac_old)) < AC_THRESHOLD     # 00.16 边界：旧门关
    assert audit_new is True and float(np.max(s)) >= v4.CC_THRESHOLD       # 门 v2：开
    # 去混杂相（C3 P2）门 v2 关
    eps2 = sc.sample_passive("C3", 1, 16, T_EP, NOISE, seed=101)
    L2 = EBCELearner(8, lags=(1, 2))
    L2.fit(eps2)
    audit2, s2, _, _ = v4.confound_trigger_v2(L2, eps2)
    assert audit2 is False and float(np.max(s2)) < v4.CC_THRESHOLD


def test_v4_matches_v3_when_gate_closed():
    # L=1 去混杂窗口（C2 P2）：两门都关 → 被动分支完全一致
    eps = sc.sample_passive("C2", 1, 24, T_EP, NOISE, seed=101)
    inter = _inter("C2", 1)
    r3 = v3.adapt_triggered_adaptive_v3(None, eps[:16], eps[16:], inter, 8, lags=(1,), prune_delta=10.0)
    r4 = v4.adapt_triggered_adaptive_v4(None, eps[:16], eps[16:], inter, 8, lags=(1,), prune_delta=10.0)
    assert r3["audit"] is False and r4["audit"] is False and r4["used"] == "passive"
    assert np.array_equal(r3["S"], r4["S"]) and r3["n_pruned"] == r4["n_pruned"]
    assert r4["stage"] == "passive" and r4["picks"] == [] and r4["n_intervention"] == 0
    # 把 cc_threshold 设到 1.5：即使在 C3 混杂窗口也强制关门，退化回 v3 同款被动
    eps3 = sc.sample_passive("C3", 0, 24, T_EP, NOISE, seed=101)
    inter3 = _inter("C3", 0)
    r4c = v4.adapt_triggered_adaptive_v4(None, eps3[:16], eps3[16:], inter3, 8, lags=(1, 2),
                                         cc_threshold=1.5, prune_delta=10.0)
    assert r4c["audit"] is False and r4c["n_intervention"] == 0 and r4c["stage"] == "passive"
    assert float(np.max(r4c["s"])) < 1.5


def test_v4_opens_and_audits_on_c3_confounded_window():
    eps = sc.sample_passive("C3", 0, 24, T_EP, NOISE, seed=101)
    inter = _inter("C3", 0)
    r = v4.adapt_triggered_adaptive_v4(None, eps[:16], eps[16:], inter, 8, lags=(1, 2), prune_delta=10.0)
    assert r["audit"] is True and r["used"] == "intervention"
    assert r["S"].shape == (2, 8, 8) and r["S"].dtype == bool
    assert len(r["picks"]) == r["n_intervention"] >= 2 and r["stage"] in ("round1", "expanded")
    assert len(r["s"]) == 8 and len(r["cc"]) == 8 and len(r["ac"]) == 8
    assert np.isfinite(r["max_s"]) and np.isfinite(r["max_ac"])
    assert 0.0 < r["max_ac"] < AC_THRESHOLD and r["max_s"] > 0.9
    assert r["picks"] == r["picks_round1"] + r["picks_expanded"]


def test_v4_signature_no_truth_arguments():
    sig = inspect.signature(v4.adapt_triggered_adaptive_v4)
    names = set(sig.parameters)
    for bad in ("truth", "graph", "rho", "latent", "phase", "spec", "env"):
        assert bad not in names
    assert v4.CC_THRESHOLD == 0.15
    esig = inspect.signature(v4.confound_trigger_v2)
    assert set(esig.parameters) == {"learner", "episodes", "cc_threshold"}