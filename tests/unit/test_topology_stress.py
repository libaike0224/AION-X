"""AX-MATH-00.16 单元测试：拓扑压力族环境 + ABP-0.2L（v3，滞后维度泛化）+ 滞后感知损失/扫描函数。

覆盖：
    - 压力族 C1/C2/C3：谱半径全部 0.5、真值形状、二配置双混杂对、L=2 的 lag2 边权重 0.25；
    - 采样确定性 / 干预 do(x_node)=±1 / 无 NaN；
    - v3 在 L=1 时与 v2 逐字段等价（S / stage / picks / certified / n_pruned / audit）；
    - v3 滞后感知算子在 L=2 下的语义：any_lag / unverified_high_ac_edges_v3 / clean_parents_ok_v3 /
      count_high_ac_additions_v3（只认任意滞后上的关系、按源列 j 计）；
    - v3 在 L=2 数据上返回有限值，且「滞后2列吸收残差自相关」的门失效边界可复现（设计诊断）；
    - 实验脚本 _one_step_losses：L=1 与 00.11 逐位相同，L=2 跳过前 2 个 NaN 时刻且有限；
    - _scan_detection：常数流不触发、方差突变流触发（真报警，非恒真）。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.envs.switching_confounded import (LAGS as L1, sample_phase_interventional,  # noqa: E402
                                             sample_phase_passive)
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA, adapt_triggered_adaptive_v2  # noqa: E402
from aionx.primitives.adaptive_budget_v3 import (adapt_triggered_adaptive_v3, any_lag,  # noqa: E402
                                                 clean_parents_ok_v3, count_high_ac_additions_v3,
                                                 unverified_high_ac_edges_v3)
from aionx.primitives.change_audit import AC_THRESHOLD  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import residual_autocorr  # noqa: E402
from aionx.primitives.online_change import EWMAChangeDetector  # noqa: E402

D8, NOISE, T_EP = 8, 0.1, 200


# ---------------- 压力族环境 ----------------
def test_spectral_radius_all_specs_phases():
    for nm in sc.SPEC_NAMES:
        for p in sc.phase_names(nm):
            rho = sc.spectral_radius(nm, p)
            assert abs(rho - 0.5) < 1e-9, (nm, p, rho)


def test_spec_shapes_and_truth_masks():
    for nm in sc.SPEC_NAMES:
        D = sc.obs_dim(nm)
        lags = sc.lags_of(nm)
        for p in sc.phase_names(nm):
            T = sc.truth_mask(nm, p)
            assert T.shape == (len(lags), D, D) and T.dtype == bool
            assert T[0].diagonal().all()               # lag1 自环恒在
    assert sc.obs_dim("C1") == 12 and len(sc.spec("C1")["pairs"]) == 2
    assert sc.lags_of("C3") == (1, 2)
    assert sc.spec("C3")["phases"][0]["edges_l2"] != ()
    assert sc.phase_rho("C1", "P1") == 0.7 and sc.phase_rho("C1", "P2") == 0.0
    assert sc.phase_rho("C2", "P4") == 0.0 and sc.spec("C2")["phases"][3]["edges"] == sc.spec("C2")["phases"][0]["edges"]


def test_phase_matrices_lag2_weights_only_on_l2_edges():
    A1, A2 = sc.phase_matrices("C3", 0)
    assert A1.shape == (8, 8) and A2.shape == (8, 8)
    assert np.allclose(A1.diagonal(), sc.SELF_W)
    assert np.allclose(A2.diagonal(), 0.0)
    for (i, j) in sc.spec("C3")["phases"][0]["edges_l2"]:
        assert A2[i, j] == sc.LAG2_W and A1[i, j] in (0.0, sc.CROSS_W)
    assert np.allclose(A1[A1 != 0], np.round(A1[A1 != 0], 6))


def test_sample_passive_shapes_determinism_finite():
    for nm in sc.SPEC_NAMES:
        D = sc.obs_dim(nm)
        e1 = sc.sample_passive(nm, 0, 3, 50, NOISE, seed=777)
        e2 = sc.sample_passive(nm, 0, 3, 50, NOISE, seed=777)
        assert len(e1) == 3 and all(x.shape == (51, D) for x in e1)
        assert all(np.array_equal(a, b) for a, b in zip(e1, e2))
        assert all(np.isfinite(x).all() for x in e1)


def test_sample_interventional_sets_node_to_pm_one():
    for nm in ("C1", "C3"):
        D = sc.obs_dim(nm)
        ep, node = sc.sample_interventional(nm, 0, 5, 40, NOISE, seed=555)
        assert node == 5 and ep.shape == (41, D)
        assert set(np.round(np.abs(ep[:, 5]), 8)).issubset({1.0})
        assert np.allclose(ep[:, 5], np.sign(ep[:, 5]))
        assert np.isfinite(ep).all()


# ---------------- v3 vs v2 @ L=1 ----------------
def test_v3_matches_v2_on_l1():
    eps = sample_phase_passive(0, 24, T_EP, NOISE, seed=101)
    inter = {j: [sample_phase_interventional(0, j, T_EP, NOISE, seed=1500 + j)[0]] for j in range(D8)}
    for delta in (0.0, PRUNE_DELTA):
        r2 = adapt_triggered_adaptive_v2(None, eps[:16], eps[16:], inter, D8, lags=L1, prune_delta=delta)
        r3 = adapt_triggered_adaptive_v3(None, eps[:16], eps[16:], inter, D8, lags=L1, prune_delta=delta)
        assert np.array_equal(r2["S"], r3["S"])
        for k in ("audit", "used", "stage", "picks", "picks_round1", "picks_expanded",
                  "certified_round1", "unverified_round1", "doubt_cols", "n_pruned",
                  "n_intervention", "additions_high_ac"):
            assert r2.get(k) == r3.get(k), k
        assert np.allclose(r2["ac"], r3["ac"]) and np.isclose(r2["max_ac"], r3["max_ac"])


def test_v3_l2_returns_finite_fields():
    eps = sc.sample_passive("C3", 0, 24, T_EP, NOISE, seed=101)
    inter = {j: [sc.sample_interventional("C3", 0, j, T_EP, NOISE, seed=1500 + j)[0]] for j in range(D8)}
    r = adapt_triggered_adaptive_v3(None, eps[:16], eps[16:], inter, 8, lags=(1, 2), prune_delta=PRUNE_DELTA)
    assert r["S"].shape == (2, 8, 8) and r["S"].dtype == bool
    assert np.isfinite(r["max_ac"]) and len(r["ac"]) == 8
    assert r["n_intervention"] in (0, 2, len(range(8)))


# ---------------- 滞后感知算子语义 ----------------
def test_any_lag_and_edge_helpers_l2():
    S = np.zeros((2, 4, 4), bool)
    S[1, 2, 0] = True          # 只有滞后2上存在 2←0
    S[0, 1, 3] = True          # 滞后1上存在 1←3
    assert any_lag(S, 2, 0) is True and any_lag(S, 0, 2) is False
    ac = np.array([0.01, 0.30, 0.30, 0.01])     # 高 ac 目标：1 与 2；干净源列：0 与 3
    # 未审计交叉边：两个高 ac 目标各一条（源列 3 与 0 都未审计）
    assert unverified_high_ac_edges_v3(S, ac, set(), 0.15) == [(1, 3), (2, 0)]
    assert unverified_high_ac_edges_v3(S, ac, {0}, 0.15) == [(1, 3)]
    assert unverified_high_ac_edges_v3(S, ac, {0, 3}, 0.15) == []
    # 干净父边：目标 1←3（ac_3=0.01<tau=0.2），目标 2←0（ac_0=0.01<tau）→ 条件 (i) 成立
    assert clean_parents_ok_v3(S, ac, 0.2, 0.15) is True
    # 目标 2 的父边只有源列 1（ac_1=0.30 ≥ tau）→ 不算干净父边 → False（隔离 ac_tau 条件）
    Sn = np.zeros_like(S)
    Sn[0, 1, 3] = True
    Sn[0, 2, 1] = True
    assert clean_parents_ok_v3(Sn, ac, 0.2, 0.15) is False
    # 若边全被删 → 高 ac 目标没有父边 → False
    assert clean_parents_ok_v3(np.zeros_like(S), ac, 0.2, 0.15) is False
    # 由无到有的高 ac 交叉关系计数：只数高 ac 目标上的新关系
    Sb = np.zeros((2, 4, 4), bool)
    assert count_high_ac_additions_v3(Sb, S, ac, 0.15) == 2
    assert count_high_ac_additions_v3(S, S, ac, 0.15) == 0
    # 低 ac 目标（3，ac=0.01）上的新关系不计入
    Slow = np.zeros((2, 4, 4), bool)
    Slow[0, 3, 1] = True
    assert count_high_ac_additions_v3(Sb, Slow, ac, 0.15) == 0


# ---------------- 门失效边界（设计诊断，可复现）----------------
def test_l2_lag_columns_absorb_residual_autocorr_gate_boundary():
    eps = sc.sample_passive("C3", 0, 24, T_EP, NOISE, seed=101)
    L1f = EBCELearner(8, lags=(1,))
    L1f.fit(eps)
    ac1 = residual_autocorr(L1f, eps)
    L2f = EBCELearner(8, lags=(1, 2))
    L2f.fit(eps)
    ac2 = residual_autocorr(L2f, eps)
    # L=1 拟合下混杂节点 6/7 的 ac 高于门阈值 0.15；L=2 加入滞后2列后被吸收到阈值以下
    assert ac1[6] >= AC_THRESHOLD and ac1[7] >= AC_THRESHOLD
    assert ac2[6] < AC_THRESHOLD and ac2[7] < AC_THRESHOLD
    assert ac2[6] < 0.1 * ac1[6]


# ---------------- 实验脚本的滞后感知损失 / 扫描 ----------------
def test_one_step_losses_l1_matches_s11_and_l2_finite():
    import ax_math_00_11_stream as s11
    import ax_math_00_16_topology_stress as b16

    eps1 = sample_phase_passive(0, 2, 120, NOISE, seed=101)
    L = EBCELearner(8, lags=(1,))
    L.fit(eps1)
    l1 = b16._one_step_losses(L, eps1[0])
    assert np.array_equal(l1, s11.one_step_losses(L, eps1[0]))

    eps2 = sc.sample_passive("C3", 0, 2, 120, NOISE, seed=101)
    L2 = EBCELearner(8, lags=(1, 2))
    L2.fit(eps2)
    l2 = b16._one_step_losses(L2, eps2[0])
    assert l2.shape == (120 - 1,) and np.isfinite(l2).all()
    assert l2.mean() > 0.0


def test_scan_detection_does_not_fire_on_stationary_stream():
    import ax_math_00_16_topology_stress as b16

    eps = sample_phase_passive(0, 32, T_EP, NOISE, seed=42)
    L = EBCELearner(8, lags=(1,))
    L.fit(eps[:16])
    base = b16._baseline_losses(L, eps[:16])
    det = EWMAChangeDetector(alpha=0.02, log_threshold=0.8)
    det.calibrate(base)
    r = b16._scan_detection(det, L, eps[16:])
    assert r["detected"] is False and r["raw_steps"] is None


def test_scan_detection_fires_on_loss_regime_shift():
    import ax_math_00_16_topology_stress as b16

    eps = sample_phase_passive(0, 32, T_EP, NOISE, seed=42)
    L = EBCELearner(8, lags=(1,))
    L.fit(eps[:16])
    base = b16._baseline_losses(L, eps[:16])
    det = EWMAChangeDetector(alpha=0.02, log_threshold=0.8)
    det.calibrate(base)
    shifted = [e * 6.0 + 3.0 for e in eps[16:]]     # 尺度+均值突变 → 一步损失暴涨
    r = b16._scan_detection(det, L, shifted)
    assert r["detected"] is True and r["episode_index"] == 0
    assert r["max_steps_allowed"] == 48 * T_EP