"""AX-MATH-00.20 系统测试：审计器 v4（v3 + 深滞后全覆盖，v7）流式流水线在压力族 canon 种子上的行为。

覆盖（canon 101/201/301，只读环境与学习器输出）：
    - C3 canon 101 P1：主臂 AUD4 = AUD3 逐位一致（未认证 → 本就 expanded，coverage_forced=False），F1=1.0，
      自环清 2 条；P3 = AUD3（fn={(1,6,4)}，F1=0.9730）；P2 被动 F1=1.0；
    - C3 canon 201 P1：AUD3 认证后停在 round1（picks=[7,5]，2 回合）；AUD4 强制覆盖（stage=expanded，
      coverage_forced=True，picks 含列 4，7 回合，步数 +1000=14400）；覆盖后 7←4 仍漏检（|t|=2.34<3.9，
      功率边界）→ F1 仍 0.9730；自环清 2 条；
    - C3 canon 301 P1：AUD4 与 AUD3 一致（未认证），F1=1.0；
    - C1 canon 101（L=1）：AUD4 臂与 AUD3 臂逐阶段记录完全相等、步数/干预回合相等。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_20_coverage as b20  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402

MAIN = "STREAM_ABP2_EFP_GATE2_AUD4"
PREV = "STREAM_ABP2_EFP_GATE2_AUD3"


def _run_c3(seed: int):
    """跑 C3 一个种子，返回 (result, per_phase_final_S)。"""
    orig = b20.adapt_triggered_adaptive_v7
    store = []

    def wrapper(*a, **k):
        r = orig(*a, **k)
        store.append(np.array(r["S"], dtype=bool))
        return r

    b20.adapt_triggered_adaptive_v7 = wrapper
    try:
        res = b20.run_spec_seed("C3", seed)
    finally:
        b20.adapt_triggered_adaptive_v7 = orig
    return res, store


def _fp_fn(S, T):
    fp = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(S & ~T)))
    fn = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(~S & T)))
    return fp, fn


def test_c3_canon101_aud4_equals_aud3_and_perfect():
    res, store = _run_c3(101)
    m, p = res["arms"][MAIN]["P1"], res["arms"][PREV]["P1"]
    assert dict(m) == dict(p)
    assert abs(m["f1"] - 1.0) < 1e-9 and m["fp"] == 0 and m["fn"] == 0
    assert m["coverage_forced"] is False and m["stage"] == "expanded"
    assert int(m["n_self_removed"]) == 2 and int(m["n_self_added"]) == 0
    assert not store[0][1].diagonal().any()
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"]


def test_c3_canon101_p3_matches_aud3_fn_lag2():
    res, store = _run_c3(101)
    m = res["arms"][MAIN]["P3"]
    assert dict(m) == dict(res["arms"][PREV]["P3"])
    assert m["fp"] == 0 and m["fn"] == 1 and abs(m["f1"] - 0.9730) < 1e-3
    fp, fn = _fp_fn(store[2], sc.truth_mask("C3", 2))
    assert fp == set() and fn == {(1, 6, 4)}


def test_c3_canon101_p2_passive_forced_false():
    res, _ = _run_c3(101)
    m = res["arms"][MAIN]["P2"]
    assert m["f1"] == 1.0 and m["stage"] == "passive" and m["coverage_forced"] is False


def test_c3_canon201_forces_full_coverage_with_audited_column4():
    res, store = _run_c3(201)
    m = res["arms"][MAIN]["P1"]
    pv = res["arms"][PREV]["P1"]
    # AUD3：认证后 round1 提前停止
    assert pv["stage"] == "round1" and pv["picks"] == [7, 5] and pv["n_intervention"] == 2
    # AUD4：强制覆盖
    assert m["stage"] == "expanded" and m["certified_round1"] is True and m["coverage_forced"] is True
    assert m["picks_round1"] == [7, 5] and 4 in m["picks_expanded"]
    assert len(m["picks_expanded"]) == 5 and m["n_intervention"] == 7
    # 步数：+5 回合 × 200 步
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"] + 5 * 200 == 14400
    # 覆盖后 7←4 仍漏检（功率边界），无 FP，自环清 2 条
    assert m["fp"] == 0 and m["fn"] == 1 and abs(m["f1"] - 0.9730) < 1e-3
    fp, fn = _fp_fn(store[0], sc.truth_mask("C3", 0))
    assert fp == set() and fn == {(1, 7, 4)}
    assert not store[0][1].diagonal().any()
    assert int(m["n_self_removed"]) == 2 and int(m["n_self_added"]) == 0


def test_c3_canon301_p1_perfect_not_forced():
    res, store = _run_c3(301)
    m = res["arms"][MAIN]["P1"]
    assert dict(m) == dict(res["arms"][PREV]["P1"])
    assert abs(m["f1"] - 1.0) < 1e-9 and m["coverage_forced"] is False
    assert not store[0][1].diagonal().any()


def test_c1_canon101_l1_arms_identical():
    res = b20.run_spec_seed("C1", 101)
    for p in sc.phase_names("C1"):
        a = dict(res["arms"][MAIN][p])
        b = dict(res["arms"][PREV][p])
        assert a == b, p
        assert a["f1"] == 1.0
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"]
    assert res["streams"][MAIN]["intervention_episodes"] == res["streams"][PREV]["intervention_episodes"]