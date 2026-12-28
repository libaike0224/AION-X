"""AX-MATH-00.22 系统测试：审计器 v5（v4 + 共因子对差分通道，v8）流式流水线在压力族 canon 种子上的行为。

覆盖（canon 101/201/301，只读环境与学习器输出）：
    - C3 canon 101 P1：v8 与 v7 一致（P1 本来完美），F1=1.0；
    - C3 canon 101 P3：v7 漏 (1,6,4)（F1=0.9730），v8 F1=1.0（pair 通道修回 6←4）；
    - C3 canon 201 P1：v7 漏 (1,7,4)（F1=0.9730），v8 F1=1.0；P3 同 101；
    - C3 canon 301 P1/P3 同；
    - C1/C2 canon 101（L=1）：v8 臂与 v7 臂逐阶段记录完全相等、步数/干预回合相等、pair 不启用。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_22_cofactor as b22  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402

MAIN = "STREAM_ABP2_EFP_GATE2_AUD5"
PREV = "STREAM_ABP2_EFP_GATE2_AUD4"


def _run(nm: str, seed: int):
    orig = b22.adapt_triggered_adaptive_v8
    store = []

    def wrapper(*a, **k):
        r = orig(*a, **k)
        store.append(np.array(r["S"], dtype=bool))
        return r

    b22.adapt_triggered_adaptive_v8 = wrapper
    try:
        res = b22.run_spec_seed(nm, seed)
    finally:
        b22.adapt_triggered_adaptive_v8 = orig
    return res, store


def _fp_fn(S, T):
    fp = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(S & ~T)))
    fn = set((int(d), int(i), int(j)) for d, i, j in zip(*np.nonzero(~S & T)))
    return fp, fn


def test_c3_canon101_aud5_perfect_and_prev_fn_retained():
    res, store = _run("C3", 101)
    m5, m4 = res["arms"][MAIN], res["arms"][PREV]
    # v7 的 P3 漏 (1,6,4) 仍如实存在；v8 修回 → 全阶段完美
    assert m4["P3"]["fn"] == 1 and abs(m4["P3"]["f1"] - 0.9730) < 1e-3
    for p in ("P1", "P2", "P3"):
        assert m5[p]["f1"] == 1.0 and m5[p]["fp"] == 0 and m5[p]["fn"] == 0, p
    for pi, T in zip(range(3), [sc.truth_mask("C3", p) for p in range(3)]):
        fp, fn = _fp_fn(store[pi], T)
        assert fp == set() and fn == set()
    # P1/P3 启用 pair 通道
    assert m5["P1"]["pair_nodes"] == [6, 7] and int(m5["P1"]["n_pair_tests"]) > 0
    assert m5["P3"]["pair_nodes"] == [6, 7] and int(m5["P3"]["n_pair_tests"]) > 0
    assert int(m5["P2"]["n_pair_tests"]) == 0


def test_c3_canon201_aud5_fixes_p1_and_p3():
    res, _ = _run("C3", 201)
    m5, m4 = res["arms"][MAIN], res["arms"][PREV]
    assert m4["P1"]["fn"] == 1 and abs(m4["P1"]["f1"] - 0.9730) < 1e-3
    for p in ("P1", "P2", "P3"):
        assert m5[p]["f1"] == 1.0 and m5[p]["fp"] == 0 and m5[p]["fn"] == 0, p
    # 201 的 P1 是覆盖强制（coverage_forced）的种子：v8 保留覆盖、pair 修复 7←4
    assert m5["P1"]["coverage_forced"] is True and m5["P1"]["stage"] == "expanded"
    assert m5["P1"]["pair_nodes"] == [6, 7]


def test_c3_canon301_aud5_perfect():
    res, _ = _run("C3", 301)
    m5, m4 = res["arms"][MAIN], res["arms"][PREV]
    assert m4["P3"]["fn"] == 1
    for p in ("P1", "P2", "P3"):
        assert m5[p]["f1"] == 1.0 and m5[p]["fp"] == 0 and m5[p]["fn"] == 0, p


def test_l1_c2_canon101_aud5_equals_aud4():
    res, _ = _run("C2", 101)
    for p in ("P1", "P2", "P3", "P4"):
        assert dict(res["arms"][MAIN][p]) == dict(res["arms"][PREV][p]), p
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"]
    assert res["streams"][MAIN]["intervention_episodes"] == res["streams"][PREV]["intervention_episodes"]


def test_l1_c1_canon101_aud5_equals_aud4():
    res, _ = _run("C1", 101)
    for p in ("P1", "P2", "P3", "P4"):
        assert dict(res["arms"][MAIN][p]) == dict(res["arms"][PREV][p]), p
    assert res["streams"][MAIN]["total_steps"] == res["streams"][PREV]["total_steps"]