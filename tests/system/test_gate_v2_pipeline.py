"""AX-MATH-00.17 系统测试：门 v2 + ABP-0.2L_g2（v4）装进压力族 C1/C2/C3 流式闭环（canon 101）。

检查：
    - C1（L=1 双混杂对 D=12）：主臂 GATE2 四阶段全完美、与 00.16 v3 同水平；P1/P3 扩张 picks 与疑点列；
    - C2（L=1 循环切换）：GATE2 与 v3 逐阶段同结果（P1 round1 2 条、P3 expanded 7 条、剪 2 条、总步数 18400）；
    - C3（L=2 二阶滞后）：门 v2 在该开的地方开（P1 max_s≈0.98 >0.15，而旧门 max_ac≈0.013），
      P1 round1(2 条,picks [7,5]) F1 0.878、P3 expanded(7 条) F1 0.923 —— 比 v3 被动（0.850/0.821、零干预）高，
      但仍 < 1.0（残留：审计器在 L=2+混杂下的滞后2假阳性、EFP 误剪真 lag2 边）→ 第二层边界如实断言；
    - 可重复：C2 101 现场重跑逐位一致；预算账本自洽；监控段无虚警。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_17_gate_v2 as bench  # noqa: E402

MAIN = bench.MAIN
V3 = "STREAM_ABP2_EFP"


@pytest.fixture(scope="module")
def r_c1():
    return bench.run_spec_seed("C1", 101)


@pytest.fixture(scope="module")
def r_c2():
    return bench.run_spec_seed("C2", 101)


@pytest.fixture(scope="module")
def r_c3():
    return bench.run_spec_seed("C3", 101)


def test_c1_gate2_perfect_with_same_cost_profile(r_c1):
    a = r_c1["arms"][MAIN]
    for p in ("P1", "P2", "P3", "P4"):
        assert a[p]["f1"] == 1.0 and a[p]["fp"] == 0 and a[p]["fn"] == 0
    assert a["P1"]["stage"] == "expanded" and a["P1"]["picks_round1"] == [11, 5]
    assert a["P1"]["picks_expanded"] == [0, 1, 2, 3, 4, 6, 8, 9] and a["P1"]["doubt_cols"] == [6, 9]
    assert a["P3"]["stage"] == "expanded" and a["P3"]["picks_round1"] == [11, 6]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 3, 4, 5, 8, 9] and a["P3"]["doubt_cols"] == [4]
    assert a["P3"]["n_pruned"] == 1
    assert a["P1"]["max_s"] > 0.9 and a["P2"]["max_s"] < 0.15
    s = r_c1["streams"]
    assert s[MAIN]["total_steps"] == 20600 and s[V3]["total_steps"] == 20400
    assert s[MAIN]["intervention_episodes"] == 20 and s["STREAM_CTAA"]["total_steps"] == 21400
    assert r_c1["finite"] is True


def test_c2_gate2_matches_v3_on_l1(r_c2):
    a = r_c2["arms"][MAIN]
    assert r_c2["finite"] is True
    assert (a["P1"]["stage"], a["P1"]["n_intervention"], a["P1"]["picks"]) == ("round1", 2, [5, 6])
    assert (a["P2"]["stage"], a["P2"]["n_intervention"], a["P2"]["f1"]) == ("passive", 0, 1.0)
    assert a["P3"]["stage"] == "expanded" and a["P3"]["picks_round1"] == [6, 5]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 3, 4] and a["P3"]["n_pruned"] == 2
    assert a["P4"]["stage"] == "passive" and a["P4"]["f1"] == 1.0
    for p in ("P1", "P2", "P3", "P4"):
        assert a[p]["f1"] == 1.0
    assert r_c2["streams"][MAIN]["total_steps"] == 18400
    assert r_c2["streams"][MAIN]["intervention_episodes"] == 9
    assert r_c2["streams"][V3]["total_steps"] == 18400


def test_c3_gate_v2_opens_and_improves_over_v3_but_boundary_remains(r_c3):
    a = r_c3["arms"][MAIN]
    assert r_c3["finite"] is True
    # 门 v2 开：P1 max_s≈0.98，旧门 max_ac≈0.01
    assert a["P1"]["max_s"] > 0.9 and a["P1"]["max_ac"] < 0.15
    assert a["P1"]["stage"] == "round1" and a["P1"]["picks"] == [7, 5] and a["P1"]["n_pruned"] == 2
    assert abs(a["P1"]["f1"] - 0.8780487804878049) < 1e-9 and a["P1"]["fp"] == 4 and a["P1"]["fn"] == 1
    assert a["P2"]["stage"] == "passive" and a["P2"]["f1"] == 1.0 and a["P2"]["n_pruned"] == 4
    assert a["P3"]["stage"] == "expanded" and a["P3"]["picks_round1"] == [5, 3]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 4, 7] and a["P3"]["doubt_cols"] == [7]
    assert abs(a["P3"]["f1"] - 0.9230769230769231) < 1e-9
    # 对比 00.16 v3（旧门）：C3 零干预、P1 0.850 / P3 0.821
    v3a = r_c3["arms"][V3]
    assert v3a["P1"]["n_intervention"] == 0 and v3a["P3"]["n_intervention"] == 0
    assert v3a["P1"]["f1"] < a["P1"]["f1"] and v3a["P3"]["f1"] < a["P3"]["f1"]
    mean_g = sum(a[p]["f1"] for p in ("P1", "P2", "P3")) / 3.0
    mean_v3 = sum(v3a[p]["f1"] for p in ("P1", "P2", "P3")) / 3.0
    assert mean_g > mean_v3
    # 第二层边界仍在：C3 主臂不是全 1.0
    assert min(a[p]["f1"] for p in ("P1", "P2", "P3")) < 1.0
    assert r_c3["streams"][MAIN]["total_steps"] == 13400 and r_c3["streams"][MAIN]["intervention_episodes"] == 9


def test_budget_ledger_and_monitor(r_c2, r_c3):
    for r in (r_c2, r_c3):
        for arm in bench.STREAM_ARMS:
            s = r["streams"][arm]
            assert s["total_steps"] == sum(s["budget_steps"].values())
            assert s["passive_episodes"] == sum(s["budget_episodes"].values()) - s["intervention_episodes"]
            assert s["passive_episodes"] >= 0
        for p, m in r["streams"][MAIN]["monitor"].items():
            assert m["false_alarms"] == 0 and m["n_steps"] > 0


def test_canon101_reproducible_c2():
    a = bench.run_spec_seed("C2", 101)
    b = bench.run_spec_seed("C2", 101)
    assert a["streams"] == b["streams"] and a["finite"] is True and b["finite"] is True
    for arm in bench.ARMS:
        for p in ("P1", "P2", "P3", "P4"):
            assert a["arms"][arm][p]["f1"] == b["arms"][arm][p]["f1"]