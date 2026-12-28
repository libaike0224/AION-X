"""AX-MATH-00.18 系统测试：审计器 v2 流式流水线（门 v2 + 审计器 v2，v5）在压力族 canon 种子上的行为。

覆盖（canon 101/201/301，全部只读环境与学习器输出）：
    - C3 canon 101 P1：主臂 stage=expanded，F1=0.9500 / fp=2 / fn=0；残余 FP 恰为被混杂节点的被动
      lag2 自环 {(1,6,6),(1,7,7)}；旧审计臂（GATE2）同种子 fp=4 fn=1（含伪 lag2 6←5、7←5，缺真 lag2 7←4）；
    - C3 canon 101 P3：主臂 fp=2 fn=1（真 lag2 6←4 因 IV |t|≈3.64 < 3.9 被拒，功率边界）；
    - C3 canon 201/301 P1：fp 仅自环（无 6←5/7←5 伪 lag2 交叉边）；301 fp=1 fn=0；
    - C3 canon 101 P2：去混杂相被动路径 F1=1.0；
    - C1 canon 101（L=1）：GATE2_AUD2 臂与 GATE2 臂逐阶段记录完全相同（审计器 v2 在 L=1 不改变任何行为）。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_18_auditor_v2 as b18  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402

MAIN = "STREAM_ABP2_EFP_GATE2_AUD2"
PREV = "STREAM_ABP2_EFP_GATE2"


def _run_c3(seed: int):
    """跑 C3 一个种子，返回 (result, per_phase_final_S)。"""
    orig = b18.adapt_triggered_adaptive_v5
    store = []

    def wrapper(*a, **k):
        r = orig(*a, **k)
        store.append(np.array(r["S"], dtype=bool))
        return r

    b18.adapt_triggered_adaptive_v5 = wrapper
    try:
        res = b18.run_spec_seed("C3", seed)
    finally:
        b18.adapt_triggered_adaptive_v5 = orig
    return res, store


def _fp_fn(S, T):
    fp = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(S & ~T)))
    fn = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(~S & T)))
    return fp, fn


def test_c3_canon101_p1_self_loop_only_fp():
    res, store = _run_c3(101)
    m = res["arms"][MAIN]["P1"]
    assert m["stage"] == "expanded"
    assert abs(m["f1"] - 0.95) < 1e-9 and m["fp"] == 2 and m["fn"] == 0
    fp, fn = _fp_fn(store[0], sc.truth_mask("C3", 0))
    assert fp == {(1, 6, 6), (1, 7, 7)} and fn == set()
    old = res["arms"][PREV]["P1"]
    assert old["fp"] == 4 and old["fn"] == 1


def test_c3_canon101_p3_borderline_lag2_miss():
    res, store = _run_c3(101)
    m = res["arms"][MAIN]["P3"]
    assert m["fp"] == 2 and m["fn"] == 1
    fp, fn = _fp_fn(store[2], sc.truth_mask("C3", 2))
    assert fp == {(1, 6, 6), (1, 7, 7)} and fn == {(1, 6, 4)}


def test_c3_canon201_p1_no_confounded_lag2_fp():
    res, store = _run_c3(201)
    fp, fn = _fp_fn(store[0], sc.truth_mask("C3", 0))
    assert fp == {(1, 6, 6), (1, 7, 7)}
    assert (1, 6, 5) not in fp and (1, 7, 5) not in fp


def test_c3_canon301_p1_fp_one_self_loop():
    res, store = _run_c3(301)
    m = res["arms"][MAIN]["P1"]
    fp, fn = _fp_fn(store[0], sc.truth_mask("C3", 0))
    assert m["fp"] == 1 and m["fn"] == 0
    assert fp == {(1, 7, 7)} and fn == set()


def test_c3_canon101_p2_passive_perfect():
    res, _ = _run_c3(101)
    m = res["arms"][MAIN]["P2"]
    assert m["f1"] == 1.0 and m["stage"] == "passive"


def test_c1_canon101_l1_arms_identical():
    res = b18.run_spec_seed("C1", 101)
    for p in sc.phase_names("C1"):
        a = dict(res["arms"][MAIN][p])
        b = dict(res["arms"][PREV][p])
        assert a == b, p
        assert a["f1"] == 1.0
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"]
    assert res["streams"][MAIN]["intervention_episodes"] == res["streams"][PREV]["intervention_episodes"]