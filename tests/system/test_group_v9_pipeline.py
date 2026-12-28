"""AX-MATH-00.23 系统测试：审计器 v6（v9）流式流水线在 C4（m=4 共因子组）与 C1–C3 canon 种子上的行为。

覆盖（canon 101/201/301，只读环境与学习器输出）：
    - C4 canon 101：AUD5（对照）P1 漏 lag2 真边（fn=2、F1≈0.9412）；AUD6（主臂）P1/P2/P3 全完美；
      P1/P3 pair_nodes=[4,5,6,7]、n_pair_tests=24、max_abs_pair_t ≥ 3.9；P2 被动相位（audit=False、n_pair_tests=0）；
    - C4 canon 201/301：AUD6 全阶段完美；AUD5 在 201 的 P1 与 P3 漏边（P1 fn≥1），301 P1 漏边；
    - C1/C2 canon 101（L=1）：AUD6 与 AUD5 逐阶段记录字典完全相等（含 audit_log）、streams 步数/干预回合相等；
    - C3 canon 101：AUD6 与 AUD5 除 audit_log 外逐字段相等（S 判决等价）。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_23_group as b23  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import AUDIT_T  # noqa: E402

MAIN = "STREAM_ABP2_EFP_GATE2_AUD6"
PREV = "STREAM_ABP2_EFP_GATE2_AUD5"


def test_c4_canon101_aud5_fails_aud6_perfect():
    res = b23.run_spec_seed("C4", 101)
    m5, m6 = res["arms"][PREV], res["arms"][MAIN]
    # 对照 AUD5：P1 漏 2 条 lag2 边（pair 通道在 m=4 不启用）
    assert m5["P1"]["fn"] == 2 and m5["P1"]["fp"] == 0
    assert abs(m5["P1"]["f1"] - 0.9412) < 1e-3
    assert m5["P1"]["pair_nodes"] == [] and int(m5["P1"]["n_pair_tests"]) == 0
    # 主臂 AUD6：全阶段完美
    for p in ("P1", "P2", "P3"):
        assert m6[p]["f1"] == 1.0 and m6[p]["fp"] == 0 and m6[p]["fn"] == 0, p
    for p in ("P1", "P3"):
        assert m6[p]["pair_nodes"] == [4, 5, 6, 7]
        assert int(m6[p]["n_pair_tests"]) == 24
        assert float(m6[p]["max_abs_pair_t"]) >= float(AUDIT_T)
    assert m6["P2"]["audit"] is False and m6["P2"]["stage"] == "passive"
    assert int(m6["P2"]["n_pair_tests"]) == 0 and m6["P2"]["pair_nodes"] == []
    assert int(m6["P2"]["n_intervention"]) == 0


def test_c4_canon201_301_aud6_perfect_and_aud5_failures():
    res201 = b23.run_spec_seed("C4", 201)
    res301 = b23.run_spec_seed("C4", 301)
    m5_201, m6_201 = res201["arms"][PREV], res201["arms"][MAIN]
    m5_301, m6_301 = res301["arms"][PREV], res301["arms"][MAIN]
    assert m5_201["P1"]["fn"] == 2 and m5_201["P3"]["fn"] == 2
    assert m5_301["P1"]["fn"] == 2
    for m6 in (m6_201, m6_301):
        for p in ("P1", "P2", "P3"):
            assert m6[p]["f1"] == 1.0 and m6[p]["fp"] == 0 and m6[p]["fn"] == 0, p
        for p in ("P1", "P3"):
            assert m6[p]["pair_nodes"] == [4, 5, 6, 7]
            assert int(m6[p]["n_pair_tests"]) == 24


def _strip(rec):
    return {k: v for k, v in rec.items() if k != "audit_log"}


def test_c1_c2_canon101_aud6_equals_aud5():
    for nm in ("C1", "C2"):
        res = b23.run_spec_seed(nm, 101)
        a, b = res["arms"][MAIN], res["arms"][PREV]
        for p in sc.phase_names(nm):
            assert a[p] == b[p], (nm, p)
            assert int(a[p]["n_pair_tests"]) == 0 and a[p]["pair_nodes"] == []
        sa, sb = res["streams"][MAIN], res["streams"][PREV]
        assert sa["total_steps"] == sb["total_steps"]
        assert sa["intervention_episodes"] == sb["intervention_episodes"]


def test_c3_canon101_aud6_equals_aud5_except_audit_log():
    res = b23.run_spec_seed("C3", 101)
    a, b = res["arms"][MAIN], res["arms"][PREV]
    for p in ("P1", "P2", "P3"):
        assert _strip(a[p]) == _strip(b[p]), p
        assert a[p]["f1"] == 1.0 and a[p]["fp"] == 0 and a[p]["fn"] == 0
        if p in ("P1", "P3"):
            assert a[p]["pair_nodes"] == [6, 7] and int(a[p]["n_pair_tests"]) == 6
    sa, sb = res["streams"][MAIN], res["streams"][PREV]
    assert sa["total_steps"] == sb["total_steps"]
    assert sa["intervention_episodes"] == sb["intervention_episodes"]