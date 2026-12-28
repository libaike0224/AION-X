"""AX-MATH-00.14 系统测试：ABP-0.1 装进 00.11 流式切换闭环（七臂，canon 种子 101/201）。

检查（与 00.13 同骨架）：
    - STREAM_ABP：P1 花 2 条（round1）→ P2 门关 0 干预（passive）→ P3 探测沉默扩张（expanded）恢复 F1=1.0；
    - 成本账本：total_steps / intervention_episodes 与预算账本一致（13400/9 与 13200/8）；
    - 同 P1 结构的流式臂之间检测流一致（CTAA / RCS_B2 / ABP 在 101 上 P2/P3 检测步相同）；
    - 可重复：同一种子两次跑逐位一致。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_14_adaptive_budget as bench  # noqa: E402


@pytest.fixture(scope="module")
def r101():
    return bench.run_seed(101, verbose=False)


@pytest.fixture(scope="module")
def r201():
    return bench.run_seed(201, verbose=False)


def test_stream_abp_three_phases_canon101(r101):
    a = r101["arms"]["STREAM_ABP"]
    assert (a["P1"]["stage"], a["P1"]["n_intervention"], a["P1"]["f1"], a["P1"]["picks"]) == \
        ("round1", 2, 1.0, [5, 6])
    assert a["P1"]["certified_round1"] is True and a["P1"]["picks_expanded"] == []
    assert (a["P2"]["stage"], a["P2"]["n_intervention"], a["P2"]["f1"]) == ("passive", 0, 1.0)
    assert a["P2"]["used"] == "passive" and a["P2"]["audit"] is False
    assert a["P3"]["stage"] == "expanded" and a["P3"]["certified_round1"] is False
    assert a["P3"]["picks_round1"] == [6, 5]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 3, 4]
    assert a["P3"]["picks"] == [6, 5, 0, 1, 2, 3, 4] and a["P3"]["n_intervention"] == 7
    assert a["P3"]["f1"] == 1.0
    # 对照：00.13 的固定 B=2 在同一 canon 种子上 P3 退化
    assert r101["arms"]["STREAM_RCS_B2"]["P3"]["f1"] < 0.97
    assert r101["arms"]["STREAM_CTAA"]["P3"]["f1"] == 1.0


def test_budget_ledger_and_total_steps_canon101(r101):
    s = r101["streams"]
    assert s["STREAM_ABP"]["total_steps"] == 13400
    assert s["STREAM_ABP"]["intervention_episodes"] == 9
    assert sum(s["STREAM_ABP"]["budget_episodes"].values()) == 18 + 25 + 24
    assert s["STREAM_CTAA"]["total_steps"] == 14800 and s["STREAM_CTAA"]["intervention_episodes"] == 16
    assert s["STREAM_RCS_B2"]["total_steps"] == 12400 and s["STREAM_RCS_B2"]["intervention_episodes"] == 4
    assert s["ORACLE_ABP"]["total_steps"] == 13000 and s["ORACLE_ABP"]["intervention_episodes"] == 9
    assert r101["arms"]["NO_ADAPT"]["P1"]["n_intervention"] == 0
    assert r101["arms"]["NO_ADAPT"]["P3"]["f1"] < 0.90


def test_detection_stream_identical_for_same_p1_structure_101(r101):
    assert r101["arms"]["STREAM_ABP"]["P1"]["stage"] == "round1"
    for p in ("P2", "P3"):
        raw = {arm: r101["streams"][arm]["detections"][p]["raw_steps"]
               for arm in bench.STREAM_ARMS}
        assert len(set(raw.values())) == 1 and None not in raw.values()


def test_stage_trace_matches_abp_canon101(r101):
    tr = r101["stage_trace"]
    assert tr["P1"]["certified_round1"] is True and tr["P1"]["picks_round1"] == [5, 6]
    assert tr["P1"]["additions_high_ac"] == 2
    p3 = tr["P3"]
    assert p3["certified_round1"] is False and p3["additions_high_ac"] == 0
    assert p3["clean_parents_after_round1"]["6"] == [3] and p3["clean_parents_after_round1"]["7"] == []
    assert abs(p3["f1_after_round1"] - 28 / 29) < 1e-9
    assert p3["f1_after_round1"] < 1.0 and r101["arms"]["STREAM_ABP"]["P3"]["f1"] == 1.0


def test_canon201_expanded_with_six_probes(r201):
    a = r201["arms"]["STREAM_ABP"]
    assert a["P1"]["stage"] == "round1" and a["P1"]["n_intervention"] == 2 and a["P1"]["f1"] == 1.0
    assert a["P2"]["stage"] == "passive" and a["P2"]["n_intervention"] == 0
    assert a["P3"]["stage"] == "expanded" and a["P3"]["n_intervention"] == 6
    assert a["P3"]["picks_round1"] == [5, 0] and a["P3"]["picks_expanded"] == [1, 2, 3, 4]
    assert a["P3"]["f1"] == 1.0
    assert r201["streams"]["STREAM_ABP"]["total_steps"] == 13200
    assert r201["streams"]["STREAM_ABP"]["intervention_episodes"] == 8


def test_deterministic_repeat(r101):
    again = bench.run_seed(101, verbose=False)
    assert again["arms"] == r101["arms"]
    assert again["streams"] == r101["streams"]
    assert again["stage_trace"] == r101["stage_trace"]