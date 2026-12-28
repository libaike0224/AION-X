"""AX-MATH-00.20 单元测试：审计器 v4（v3 + 深滞后全覆盖：L≥2 时 round1 认证不提前停止，`adaptive_budget_v7`）。

覆盖：
    - L=1（C2、C1 canon 101 P1）：v7 与 v6 逐字段一致（S / stage / picks / n_pruned / n_intervention / n_self_removed）；
    - C3 canon 201 P1：v6 认证后停在 round1（picks=[7,5]，列 4 从未被审）；v7 强制覆盖（coverage_forced=True，
      stage=expanded，certified_round1 仍 True，列 4 进入 picks_expanded 并被审，n_intervention=7）；
    - C3 canon 101 P1：v6 本就 expanded（未认证），v7 does not force（coverage_forced=False）、结果与 v6 逐位一致；
    - 自环通道保留：v7 在 C3 101/201 P1 仍清 6←6、7←7（n_self_removed=2，n_self_added=0），lag2 对角全 False；
    - 被动相位（C2 P2/P4，门不开）：stage=passive、coverage_forced=False；
    - 覆盖后仍存在的真 lag2 漏检（201 的 7←4 |t|=2.34<3.9）如实保留（这是功率边界，不是覆盖 bug）；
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
from aionx.primitives import adaptive_budget_v7 as v7  # noqa: E402

NOISE, T_EP = 0.1, 200
KW = dict(audit_threshold=v5.AUDIT_THRESHOLD, audit_t=v6.AUDIT_T, budget=2,
          ac_tau=0.2, cov_bonus=2.0, temp=10.0, prune_delta=10.0, cc_threshold=v4.CC_THRESHOLD)


def _inter(nm, pi, base=1500):
    D = sc.obs_dim(nm)
    return {j: [sc.sample_interventional(nm, pi, j, T_EP, NOISE, seed=base + 100 * pi + j)[0]]
            for j in range(D)}


def _adapt(fn, nm, pi, seed):
    eps = sc.sample_passive(nm, pi, 24, T_EP, NOISE, seed=seed)
    return fn(None, eps[:16], eps[16:], _inter(nm, pi), sc.obs_dim(nm),
              lags=sc.lags_of(nm), **KW)


def test_v7_l1_c2_matches_v6():
    r6 = _adapt(v6.adapt_triggered_adaptive_v6, "C2", 0, 101)
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C2", 0, 101)
    assert np.array_equal(np.array(r6["S"], bool), np.array(r7["S"], bool))
    for k in ("stage", "picks", "picks_round1", "picks_expanded", "n_pruned", "n_intervention",
              "max_s", "audit", "certified_round1", "n_self_removed", "n_self_added"):
        assert r6[k] == r7[k], k
    assert r7["coverage_forced"] is False


def test_v7_l1_c1_matches_v6():
    r6 = _adapt(v6.adapt_triggered_adaptive_v6, "C1", 0, 101)
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C1", 0, 101)
    assert np.array_equal(np.array(r6["S"], bool), np.array(r7["S"], bool))
    for k in ("stage", "picks", "n_pruned", "n_intervention", "audit"):
        assert r6[k] == r7[k], k
    assert r7["coverage_forced"] is False


def test_v7_c3_201_forces_coverage_and_audits_column4():
    r6 = _adapt(v6.adapt_triggered_adaptive_v6, "C3", 0, 201)
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C3", 0, 201)
    # v6：认证后停在 round1，只审 2 列
    assert r6["stage"] == "round1" and r6["certified_round1"] is True
    assert r6["picks"] == [7, 5] and r6["picks_expanded"] == [] and r6["n_intervention"] == 2
    # v7：强制覆盖 → 认证仍成立，但必须补审未审干净列（含列 4）
    assert r7["stage"] == "expanded" and r7["certified_round1"] is True
    assert r7["coverage_forced"] is True
    assert r7["picks_round1"] == [7, 5]
    assert 4 in r7["picks_expanded"] and 4 in r7["picks"]
    assert r7["n_intervention"] == len(r7["picks"]) == 7
    # 覆盖不许改变已审列的结果：列 7/5 的结果与 v6 一致
    S6, S7 = np.array(r6["S"], bool), np.array(r7["S"], bool)
    for j in (7, 5):
        assert np.array_equal(S6[:, :, j], S7[:, :, j])


def test_v7_c3_201_still_fn_power_not_coverage():
    """201 的 7←4 在覆盖后仍漏检：|t|≈2.34 < 3.9（功率边界，如实保留）。"""
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C3", 0, 201)
    S = np.array(r7["S"], bool)
    T = sc.truth_mask("C3", 0)
    fn = {(int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(~S & T))}
    fp = {(int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(S & ~T))}
    assert fn == {(1, 7, 4)} and fp == set()
    assert abs(float(r7["audit_log"]["1,7,4"])) < v6.AUDIT_T


def test_v7_c3_101_not_forced_and_matches_v6():
    r6 = _adapt(v6.adapt_triggered_adaptive_v6, "C3", 0, 101)
    r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C3", 0, 101)
    assert r6["certified_round1"] is False and r7["certified_round1"] is False
    assert r7["coverage_forced"] is False
    assert r6["stage"] == r7["stage"] == "expanded"
    assert np.array_equal(np.array(r6["S"], bool), np.array(r7["S"], bool))
    assert r6["picks"] == r7["picks"] and r6["n_intervention"] == r7["n_intervention"] == 8
    assert int(r7["n_self_removed"]) == 2 and int(r7["n_self_added"]) == 0


def test_v7_selfloop_channel_preserved_after_coverage():
    for seed in (101, 201):
        r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C3", 0, seed)
        S = np.array(r7["S"], bool)
        assert not S[1].diagonal().any()
        assert int(r7["n_self_added"]) == 0
        assert int(r7["n_self_removed"]) == 2


def test_v7_passive_phase_coverage_forced_false():
    for pi in (1, 3):
        r7 = _adapt(v7.adapt_triggered_adaptive_v7, "C2", pi, 101)
        assert r7["audit"] is False and r7["stage"] == "passive"
        assert r7["coverage_forced"] is False and r7["picks"] == []


def test_v7_signature_is_pure_observables():
    sig = inspect.signature(v7.adapt_triggered_adaptive_v7)
    names = set(sig.parameters)
    for bad in ("truth", "truth_mask", "u_true", "latent", "rho"):
        assert bad not in names
    assert set(sig.parameters) == set(inspect.signature(v6.adapt_triggered_adaptive_v6).parameters)

def test_audit_edges_v4_is_v3_unchanged():
    """审计器 v4 的边打分逻辑就是 v3（不复制、不改写）：别名必须是同一个函数对象。"""
    assert v7.audit_edges_v4 is v6.audit_edges_v3
