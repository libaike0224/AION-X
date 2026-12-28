"""AX-MATH-00.18 单元测试：审计器 v2（IV 深滞后审计）+ ABP-0.2L_g2 + 审计器 v2（v5）。

覆盖：
    - L=1 时 audit_edges_v2 与原 audit_edges 逐位一致（S 与 log 完全相同）；
    - C3 canon 101 P1：旧审计（全回归 ΔBIC）接受伪 lag2 边 6←5、7←5 且拒绝真 lag2 边 7←4；
      审计器 v2 拒绝 6←5、7←5，且接受 7←4；
    - _iv_lag_t：对 do(x5) 目标 6/7 的 lag2 系数 |t| < AUDIT_T；对 do(x4) 目标 7 的 lag2 系数 |t| ≥ AUDIT_T；
    - _iv_lag_t 退化输入（过短/常量）返回全 0、不抛异常；
    - _clean_ctrl_cols：只取 S[0,i,k]=1、k≠i,j、s_k < ac_tau 的 lag1 父节点；
    - v5 与 v4 在 L=1（C2 canon 101 P1 窗口）逐字段一致（S / picks / stage / n_pruned）；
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


def test_audit_edges_v2_equals_v1_for_l1():
    """L=1：审计器 v2 与 00.8 原审计逐位一致（S 与 log 完全相同）。"""
    for nm, pi in (("C2", 0), ("C1", 0)):
        L, _ = _passive_learner(nm, pi)
        inter = _inter(nm, pi)
        sub = {j: inter[j] for j in (5, 6, 7)}
        S1, log1 = audit_edges(L, sub)
        S2, log2, info = v5.audit_edges_v2(L, sub)
        assert np.array_equal(S1, S2)
        assert set(log1.keys()) == set(log2.keys())
        for k in log1:
            assert float(log1[k]) == float(log2[k])
        assert info["n_tests"] == 0 and info["max_abs_t"] == 0.0


def test_v2_rejects_confounded_lag2_and_accepts_true_lag2_c3_p1():
    """C3 canon 101 P1：旧审计接受伪 lag2 6←5/7←5、拒绝真 lag2 7←4；v2 反过来。"""
    L, eps = _passive_learner("C3", 0)
    inter = _inter("C3", 0)
    sub = {j: inter[j] for j in (5, 7, 4)}
    S_old, log_old = audit_edges(L, sub)
    assert bool(S_old[1, 6, 5]) is True and bool(S_old[1, 7, 5]) is True
    assert bool(S_old[1, 7, 4]) is False
    s, _, _ = v4.gate_suspicion_v2(L, eps)
    S_new, log_new, info = v5.audit_edges_v2(L, sub, s=s)
    assert bool(S_new[1, 6, 5]) is False
    assert bool(S_new[1, 7, 5]) is False
    assert bool(S_new[1, 7, 4]) is True
    # lag1：两套审计一致（do(x5) → 6/7 的 lag1 真边都接受；lag2 的 log 值是 t 统计量）
    for i in (6, 7):
        assert bool(S_new[0, i, 5]) is True and bool(S_old[0, i, 5]) is True
    assert info["n_tests"] == 3 * 7 * 1 and info["max_abs_t"] >= v5.AUDIT_T


def test_iv_lag_t_values_on_c3_p1():
    inter = _inter("C3", 0)
    z = tuple(range(1, 7))
    t_sp = v5._iv_lag_t(inter[5], 6, 5, (1, 2), z, [])
    assert t_sp[0] > 3.9 and abs(t_sp[1]) < v5.AUDIT_T
    t7 = v5._iv_lag_t(inter[7], 6, 7, (1, 2), z, [])
    assert abs(t7[0]) < v5.AUDIT_T and abs(t7[1]) < v5.AUDIT_T
    t_tr = v5._iv_lag_t(inter[4], 7, 4, (1, 2), z, [])
    assert abs(t_tr[0]) < v5.AUDIT_T and t_tr[1] >= v5.AUDIT_T
    # 控制干净中介 x5(t−1) 后点估计回落到真值 0.25 附近，但工具变弱、t 变小（如实记录功率代价）
    t_med = v5._iv_lag_t(inter[4], 7, 4, (1, 2), z, [(5, 1)])
    assert 0.2 < t_med[1] < t_tr[1]


def test_iv_lag_t_degenerate_inputs_return_zeros():
    short = [np.zeros((10, 4))]
    out = v5._iv_lag_t(short, 1, 0, (1, 2), (1, 2, 3, 4, 5, 6), [])
    assert out == [0.0, 0.0]
    const = [np.zeros((60, 4))]
    out2 = v5._iv_lag_t(const, 1, 0, (1, 2), (1, 2, 3, 4, 5, 6), [])
    assert len(out2) == 2 and all(np.isfinite(out2))


def test_clean_ctrl_cols_rules():
    L = EBCELearner(8, lags=(1, 2))
    S = np.zeros((2, 8, 8), dtype=bool)
    S[0, 6, 5] = True      # 干净父（s5 低）
    S[0, 6, 7] = True      # 混杂父（s7 高）→ 排除
    S[1, 6, 4] = True      # 非 lag1 → 不看 S[0]
    S[0, 6, 5] = True
    L.S = S
    s = np.zeros(8); s[6] = s[7] = 0.98
    ctrl = v5._clean_ctrl_cols(L, 6, 0, s, 0.2)
    assert ctrl == [(5, 1)]
    # j 自身被排除
    assert v5._clean_ctrl_cols(L, 6, 5, s, 0.2) == []


def test_v5_equals_v4_on_l1_c2_p1():
    """L=1 上 v5 与 v4 逐字段一致（门 v2 路径不变）。"""
    eps = sc.sample_passive("C2", 0, 24, T_EP, NOISE, seed=101)
    inter = _inter("C2", 0)
    kw = dict(lags=(1,), cc_threshold=v4.CC_THRESHOLD, budget=2, prune_delta=10.0)
    r4 = v4.adapt_triggered_adaptive_v4(None, eps[:16], eps[16:], inter, 8, **kw)
    r5 = v5.adapt_triggered_adaptive_v5(None, eps[:16], eps[16:], inter, 8, **kw)
    assert np.array_equal(r4["S"], r5["S"])
    assert r4["picks"] == r5["picks"] and r4["stage"] == r5["stage"]
    assert r4["n_pruned"] == r5["n_pruned"] and r4["audit"] == r5["audit"]
    assert r5["n_iv_tests"] == 0


def test_signatures_are_pure_observables():
    sig_iv = inspect.signature(v5._iv_lag_t).parameters
    assert list(sig_iv) == ["episodes", "i", "j", "lags", "z_lags", "ctrl_cols", "ridge_z"]
    sig_a = inspect.signature(v5.audit_edges_v2).parameters
    for bad in ("truth", "truth_mask", "u", "latent", "rho"):
        assert bad not in sig_a and bad not in sig_iv
    assert v5.AUDIT_T == 3.9