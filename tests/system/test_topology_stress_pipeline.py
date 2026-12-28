"""AX-MATH-00.16 系统测试：ABP-0.2L(v3) + EFP-0.1 装进三套拓扑压力配置（C1 / C2 / C3）。

检查（canon 101，设计集种子；dev/holdout 种子不在测试里运行）：
    - C1（双混杂对 + D=12 + 4 阶段）：主臂 STREAM_ABP2_EFP 四阶段 F1 全 1.0（fp=0,fn=0），
      P1 扩张 10、P3 扩张 9（P3 EFP 剪 2 条）；总步数 20400 < CTAA 21400；P2/P4 门关 passive；
    - C2（循环切换 + D=8 + 4 阶段）：主臂 P1 round1(2) / P2 passive / P3 expanded(7, 剪 2) /
      P4 回到 G1 结构 passive 且 F1=1.0；总步数 18400 < CTAA 19800；rcs_B2 在 P3 退化；
    - C3（L=2 + D=8 + 3 阶段）：边界实锤 —— 所有流式臂每个阶段 max_ac < AC_THRESHOLD=0.15，
      n_intervention=0（门在 L=2 下失效，退化为被动）；P1 F1=0.85 < 1.0；
    - 可重复：C2 101 现场重跑逐位一致（S/流式记录全等）；
    - 预算账本自洽：total_steps == Σ budget_steps；passive_episodes == Σ episodes − 干预回合；
    - 监测器：canon 101 三配置主臂监控段无虚警（false_alarms=0）；
    - NO_ADAPT 消融：所有阶段结构停在 CTAA 的 P1 结果（C1/C2 在后续阶段 F1 < 1.0）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_16_topology_stress as bench  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD  # noqa: E402


@pytest.fixture(scope="module")
def r_c1():
    return bench.run_spec_seed("C1", 101)


@pytest.fixture(scope="module")
def r_c2():
    return bench.run_spec_seed("C2", 101)


@pytest.fixture(scope="module")
def r_c3():
    return bench.run_spec_seed("C3", 101)


def test_c1_two_pairs_d12_main_arm_perfect_and_cheaper(r_c1):
    a = r_c1["arms"][bench.MAIN]
    assert r_c1["finite"] is True
    for p in ("P1", "P2", "P3", "P4"):
        assert a[p]["f1"] == 1.0 and a[p]["fp"] == 0 and a[p]["fn"] == 0
    assert a["P1"]["stage"] == "expanded" and a["P1"]["n_intervention"] == 10
    assert a["P2"]["stage"] == "passive" and a["P2"]["n_intervention"] == 0
    assert a["P3"]["stage"] == "expanded" and a["P3"]["picks_round1"] == [11, 9]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 3, 4, 5, 8] and a["P3"]["doubt_cols"] == [4]
    assert a["P3"]["n_pruned"] == 2 and a["P3"]["n_intervention"] == 9
    assert a["P4"]["stage"] == "passive" and a["P4"]["n_intervention"] == 0
    s_main = r_c1["streams"][bench.MAIN]
    s_ctaa = r_c1["streams"]["STREAM_CTAA"]
    assert s_main["total_steps"] == 20400 and s_ctaa["total_steps"] == 21400
    assert s_main["intervention_episodes"] == 19 and s_ctaa["intervention_episodes"] == 24


def test_c2_cycle_freezing_g1_return_and_budget(r_c2):
    a = r_c2["arms"][bench.MAIN]
    assert r_c2["finite"] is True
    assert (a["P1"]["stage"], a["P1"]["n_intervention"], a["P1"]["f1"], a["P1"]["picks"]) == \
        ("round1", 2, 1.0, [5, 6])
    assert (a["P2"]["stage"], a["P2"]["n_intervention"], a["P2"]["f1"]) == ("passive", 0, 1.0)
    assert a["P3"]["stage"] == "expanded" and a["P3"]["picks_round1"] == [5, 6]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 3, 4] and a["P3"]["n_pruned"] == 2
    assert a["P3"]["n_intervention"] == 7 and a["P3"]["f1"] == 1.0
    # P4 回到 P1 的 G1 结构（混杂关）：切换被检测到，门关 → 被动重拟合后恢复 1.0
    assert a["P4"]["stage"] == "passive" and a["P4"]["f1"] == 1.0 and a["P4"]["n_intervention"] == 0
    s = r_c2["streams"]
    assert s[bench.MAIN]["total_steps"] == 18400 and s["STREAM_CTAA"]["total_steps"] == 19800
    rcs = r_c2["arms"]["STREAM_RCS_B2"]
    assert rcs["P3"]["n_intervention"] == 2 and rcs["P3"]["picks"] == [5, 6]   # 固定 B=2 只看两列
    assert r_c2["arms"]["STREAM_CTAA"]["P1"]["f1"] == 1.0 and r_c2["arms"]["STREAM_CTAA"]["P4"]["f1"] == 1.0


def test_c2_budget_ledger_self_consistent(r_c2):
    for arm in bench.STREAM_ARMS:
        s = r_c2["streams"][arm]
        assert s["total_steps"] == sum(s["budget_steps"].values())
        assert s["passive_episodes"] == sum(s["budget_episodes"].values()) - s["intervention_episodes"]
        assert s["passive_episodes"] >= 0


def test_c3_l2_gate_boundary_real(r_c3):
    assert r_c3["finite"] is True
    for arm in bench.STREAM_ARMS:
        for p in ("P1", "P2", "P3"):
            assert r_c3["arms"][arm][p]["max_ac"] < AC_THRESHOLD
            assert r_c3["arms"][arm][p]["n_intervention"] == 0
    a = r_c3["arms"][bench.MAIN]
    assert a["P1"]["stage"] == "passive" and a["P1"]["f1"] < 1.0     # 被动 EBCE 在 L=2 + 混杂下仍有偏
    assert a["P2"]["stage"] == "passive" and a["P3"]["stage"] == "passive"
    assert a["P2"]["n_pruned"] == 4 and a["P3"]["n_pruned"] == 1      # EFP 被动路径仍在剪伪边
    # 切换检测器本身是工作的（P2/P3 都被检测到），失效点在残差自相关门
    for p in ("P2", "P3"):
        assert r_c3["streams"][bench.MAIN]["detections"][p]["detected"] is True


def test_canon101_reproducible_c2():
    a = bench.run_spec_seed("C2", 101)
    b = bench.run_spec_seed("C2", 101)
    assert a["streams"] == b["streams"] and a["finite"] == b["finite"] is True
    for arm in bench.ARMS:
        for p in ("P1", "P2", "P3", "P4"):
            assert a["arms"][arm][p]["f1"] == b["arms"][arm][p]["f1"]
            assert a["arms"][arm][p]["n_intervention"] == b["arms"][arm][p]["n_intervention"]


def test_no_false_alarms_on_monitor(r_c1, r_c2, r_c3):
    for r in (r_c1, r_c2, r_c3):
        for p, m in r["streams"][bench.MAIN]["monitor"].items():
            assert m["false_alarms"] == 0, p
            assert m["n_steps"] > 0


def test_no_adapt_ablation_stays_at_p1(r_c1, r_c2):
    for r in (r_c1, r_c2):
        na = r["arms"]["NO_ADAPT"]
        assert na["P1"]["f1"] == 1.0
        assert min(na[p]["f1"] for p in na if p != "P1") < 1.0
        assert all(na[p]["n_intervention"] == 0 for p in na)