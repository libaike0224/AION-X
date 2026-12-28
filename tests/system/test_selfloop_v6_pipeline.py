"""AX-MATH-00.19 系统测试：审计器 v3（v2 + 自环深滞后通道，v6）流式流水线在压力族 canon 种子上的行为。

覆盖（canon 101/201/301，全部只读环境与学习器输出）：
    - C3 canon 101 P1：主臂（AUD3）perfect 1.0（fp=0 fn=0）；00.18 主臂（AUD2）同种子 fp=2（自环）；
      最终结构 S[1,i,i] 全 False；
    - C3 canon 201 P1：AUD3 fp=0 / fn=1（真 lag2 7←4 漏检，round1 认证路径），F1=0.9730；自环已清；
    - C3 canon 301 P1：AUD3 perfect 1.0；
    - C3 canon 101 P3：AUD3 fp=0 / fn=1（真 lag2 6←4 漏检），F1=0.9730；自环已清；
    - C3 canon 101 P2：被动路径 F1=1.0；
    - C1 canon 101（L=1）：AUD3 臂与 AUD2 臂逐阶段记录完全相同（自环通道在 L=1 不改变任何行为）。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_19_selfloop as b19  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402

MAIN = "STREAM_ABP2_EFP_GATE2_AUD3"
PREV = "STREAM_ABP2_EFP_GATE2_AUD2"


def _run_c3(seed: int):
    """跑 C3 一个种子，返回 (result, per_phase_final_S)。"""
    orig = b19.adapt_triggered_adaptive_v6
    store = []

    def wrapper(*a, **k):
        r = orig(*a, **k)
        store.append(np.array(r["S"], dtype=bool))
        return r

    b19.adapt_triggered_adaptive_v6 = wrapper
    try:
        res = b19.run_spec_seed("C3", seed)
    finally:
        b19.adapt_triggered_adaptive_v6 = orig
    return res, store


def _fp_fn(S, T):
    fp = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(S & ~T)))
    fn = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(~S & T)))
    return fp, fn


def test_c3_canon101_p1_perfect_with_selfloops_removed():
    res, store = _run_c3(101)
    m = res["arms"][MAIN]["P1"]
    assert abs(m["f1"] - 1.0) < 1e-9 and m["fp"] == 0 and m["fn"] == 0
    assert int(m["n_self_removed"]) == 2 and int(m["n_self_added"]) == 0
    S = store[0]
    assert not S[1].diagonal().any()
    fp, fn = _fp_fn(S, sc.truth_mask("C3", 0))
    assert fp == set() and fn == set()
    assert res["arms"][PREV]["P1"]["fp"] == 2


def test_c3_canon201_p1_selfloops_cleared_fn_true_lag2():
    res, store = _run_c3(201)
    m = res["arms"][MAIN]["P1"]
    assert m["fp"] == 0 and m["fn"] == 1
    assert abs(m["f1"] - 0.9730) < 1e-3
    S = store[0]
    assert not S[1].diagonal().any()
    fp, fn = _fp_fn(S, sc.truth_mask("C3", 0))
    assert fp == set() and fn == {(1, 7, 4)}


def test_c3_canon301_p1_perfect():
    res, store = _run_c3(301)
    m = res["arms"][MAIN]["P1"]
    assert abs(m["f1"] - 1.0) < 1e-9 and m["fp"] == 0 and m["fn"] == 0
    assert not store[0][1].diagonal().any()


def test_c3_canon101_p3_selfloops_cleared_fn_true_lag2():
    res, store = _run_c3(101)
    m = res["arms"][MAIN]["P3"]
    assert m["fp"] == 0 and m["fn"] == 1
    S = store[2]
    assert not S[1].diagonal().any()
    fp, fn = _fp_fn(S, sc.truth_mask("C3", 2))
    assert fp == set() and fn == {(1, 6, 4)}


def test_c3_canon101_p2_passive_perfect():
    res, _ = _run_c3(101)
    m = res["arms"][MAIN]["P2"]
    assert m["f1"] == 1.0 and m["stage"] == "passive"


def test_c1_canon101_l1_arms_identical():
    res = b19.run_spec_seed("C1", 101)
    for p in sc.phase_names("C1"):
        a = dict(res["arms"][MAIN][p])
        b = dict(res["arms"][PREV][p])
        assert a == b, p
        assert a["f1"] == 1.0
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"]
    assert res["streams"][MAIN]["intervention_episodes"] == res["streams"][PREV]["intervention_episodes"]