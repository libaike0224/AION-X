"""AX-MATH-00.19 单元测试：审计器 v3（v2 + 自环深滞后通道，`adaptive_budget_v6`）。

覆盖：
    - `_iv_lag_t_both` 的 t_s 与 v5 `_iv_lag_t` 逐位一致（交叉边通道不变）；
    - 自环通道：C3 canon 101 P1，被混杂目标 6/7 的 own-lag |t| < AUDIT_T（证实不了 lag2 自环 → 拒绝）；
    - `audit_edges_v3` 在 L=1 时与 00.8 `audit_edges` 逐位一致，且 own_t / n_own_tests 为空；
    - `audit_edges_v3` 在 C3 上非自环行与 v2 逐位一致（仅新增 own_t 证据）；
    - `adapt_triggered_adaptive_v6` 在 C3 canon 101 P1 清除 6←6、7←7 自环（n_self_removed=2）且不加边；
    - v6 在 L=1（C2 canon 101 P1）与 v5 逐字段一致（S / stage / picks / n_pruned）；
    - 签名是纯观测量（不接收真值/潜变量/环境参数）。
"""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives import adaptive_budget_v4 as v4  # noqa: E402
from aionx.primitives import adaptive_budget_v5 as v5  # noqa: E402
from aionx.primitives import adaptive_budget_v6 as v6  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import audit_edges  # noqa: E402

NOISE, T_EP = 0.1, 200


def _inter(nm, pi, base=1500):
    D = sc.obs_dim(nm)
    return {j: [sc.sample_interventional(nm, pi, j, T_EP, NOISE, seed=base + 100 * pi + j)[0]]
            for j in range(D)}


def _passive_learner(nm, pi, seed=101):
    eps = sc.sample_passive(nm, pi, 16, T_EP, NOISE, seed=seed)
    L = EBCELearner(sc.obs_dim(nm), lags=sc.lags_of(nm))
    L.fit(list(eps))
    return L, list(eps)


def test_iv_lag_t_both_ts_matches_v5():
    inter = _inter("C3", 0)
    z = tuple(range(1, 7))
    for i, j in ((6, 5), (7, 4), (7, 5), (3, 2)):
        ts5 = v5._iv_lag_t(inter[j], i, j, (1, 2), z, [])
        ts6, town = v6._iv_lag_t_both(inter[j], i, j, (1, 2), z, [])
        assert all(float(a) == float(b) for a, b in zip(ts5, ts6))
        assert len(town) == 2
        assert v6._iv_lag_t(inter[j], i, j, (1, 2), z, []) == ts5


def test_own_lag_t_rejects_lag2_selfloops_on_canon():
    """C3 canon 101 P1：对每个被审 j，目标 6/7 的 own-lag2 |t| 都 < AUDIT_T（真值无 lag2 自环）。"""
    inter = _inter("C3", 0)
    z = tuple(range(1, 7))
    for i in (6, 7):
        best = 0.0
        for j in range(8):
            if j == i:
                continue
            _, town = v6._iv_lag_t_both(inter[j], i, j, (1, 2), z, [])
            best = max(best, abs(town[1]))
        assert best < v6.AUDIT_T, (i, best)


def test_audit_edges_v3_l1_equals_v1():
    for nm, pi in (("C2", 0), ("C1", 0)):
        L, _ = _passive_learner(nm, pi)
        inter = _inter(nm, pi)
        sub = {j: inter[j] for j in (5, 6, 7)}
        S1, log1 = audit_edges(L, sub)
        S3, log3, info = v6.audit_edges_v3(L, sub)
        assert np.array_equal(S1, S3)
        assert set(log1.keys()) == set(log3.keys())
        for k in log1:
            assert float(log1[k]) == float(log3[k])
        assert info["n_tests"] == 0 and info["own_t"] == {} and info["n_own_tests"] == 0


def test_audit_edges_v3_cross_edges_equal_v2_and_has_own_evidence():
    L, _ = _passive_learner("C3", 0)
    inter = _inter("C3", 0)
    sub = {j: inter[j] for j in range(8)}
    S2, log2, info2 = v5.audit_edges_v2(L, sub)
    S3, log3, info3 = v6.audit_edges_v3(L, sub)
    D = sc.obs_dim("C3")
    for d in range(2):
        for i in range(D):
            for j in range(D):
                if i == j:
                    continue
                assert bool(S2[d, i, j]) == bool(S3[d, i, j]), (d, i, j)
                assert float(log2[(d, i, j)]) == float(log3[(d, i, j)])
    assert info3["n_tests"] == info2["n_tests"]
    assert info3["max_abs_t"] == info2["max_abs_t"]
    assert len(info3["own_t"]) == D and info3["n_own_tests"] == D
    for i in range(D):
        assert (1, i) in info3["own_t"]
        assert info3["own_t"][(1, i)][0] < v6.AUDIT_T


def test_adapt_v6_removes_selfloops_canon101_p1():
    eps = sc.sample_passive("C3", 0, 24, T_EP, NOISE, seed=101)
    inter = _inter("C3", 0)
    r = v6.adapt_triggered_adaptive_v6(None, eps[:16], eps[16:], inter, sc.obs_dim("C3"),
                                       lags=sc.lags_of("C3"), audit_threshold=v5.AUDIT_THRESHOLD,
                                       audit_t=v6.AUDIT_T, budget=2, ac_tau=0.2, cov_bonus=2.0,
                                       temp=10.0, prune_delta=10.0)
    S = np.array(r["S"], bool)
    assert r["stage"] == "expanded"
    assert not S[1, 6, 6] and not S[1, 7, 7]
    assert int(r["n_self_removed"]) == 2 and int(r["n_self_added"]) == 0
    assert r["self_loop_decisions"]["1,6,6"]["new"] is False
    assert r["self_loop_decisions"]["1,7,7"]["new"] is False
    assert max(v["abs_t"] for v in r["self_loop_decisions"].values()) < v6.AUDIT_T


def test_adapt_v6_equals_v5_on_l1_c2_p1():
    eps = sc.sample_passive("C2", 0, 24, T_EP, NOISE, seed=101)
    inter = _inter("C2", 0)
    kw = dict(lags=sc.lags_of("C2"), audit_threshold=v5.AUDIT_THRESHOLD, audit_t=v6.AUDIT_T,
              budget=2, ac_tau=0.2, cov_bonus=2.0, temp=10.0, prune_delta=10.0, cc_threshold=v4.CC_THRESHOLD)
    r5 = v5.adapt_triggered_adaptive_v5(None, eps[:16], eps[16:], inter, sc.obs_dim("C2"), **kw)
    r6 = v6.adapt_triggered_adaptive_v6(None, eps[:16], eps[16:], inter, sc.obs_dim("C2"), **kw)
    assert np.array_equal(np.array(r5["S"], bool), np.array(r6["S"], bool))
    for k in ("stage", "picks", "n_pruned", "n_intervention", "max_s", "audit"):
        assert r5[k] == r6[k], k
    assert int(r6["n_self_removed"]) == 0 and int(r6["n_self_added"]) == 0
    assert r6["self_loop_decisions"] == {}


def test_signatures_are_pure_observables():
    sig = inspect.signature(v6.adapt_triggered_adaptive_v6)
    names = set(sig.parameters)
    for bad in ("truth", "truth_mask", "u_true", "latent", "rho"):
        assert bad not in names
    sig3 = inspect.signature(v6.audit_edges_v3)
    for bad in ("truth", "truth_mask", "u_true", "latent", "rho"):
        assert bad not in set(sig3.parameters)