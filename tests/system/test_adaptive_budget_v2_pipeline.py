"""AX-MATH-00.15 系统测试：ABP-0.2 + EFP-0.1 装进 00.11 流式切换闭环（七臂）。

种子：canon 101 / 201 + 00.14 已公开的 P3 失败种子 42401（round1 伪边 7←6 余量 20.82，曾是 ABP-0.1 的失败点）。
检查：
    - canon 101：STREAM_ABP2_EFP 三阶段 round1(2) / passive(0) / expanded(7)，F1 全 1.0，总步数 13400、干预 9；
    - canon 101：P3 扩张轮 EFP 剪掉 1 条弱伪边（n_pruned=1），ABP2（δ=0）n_pruned=0，二者都 1.0；
    - 种子 42401：P3 第一轮 picks [5,4]，未审计混杂列 6 上有 7←6（δ=10 时）→ doubt_cols=[6]，
      扩张集合必须含 6（[0,1,2,3,6]），否则 7←6 伪边残留（F1 掉到 30/31）；
    - canon 201：P3 扩张 6 条（[5,0]+[1,2,3,4]），total_steps 13200、干预 8；
    - 同 P1 结构指纹的流式臂之间 P2/P3 检测步一致；
    - 可重复：101 重跑逐位一致；预算账本与 total_steps 一致。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_15_abp2_efp as bench  # noqa: E402


@pytest.fixture(scope="module")
def r101():
    return bench.run_seed(101, verbose=False)


@pytest.fixture(scope="module")
def r201():
    return bench.run_seed(201, verbose=False)


@pytest.fixture(scope="module")
def r42401():
    return bench.run_seed(42401, verbose=False)


def test_stream_abp2_efp_three_phases_canon101(r101):
    a = r101["arms"]["STREAM_ABP2_EFP"]
    assert (a["P1"]["stage"], a["P1"]["n_intervention"], a["P1"]["f1"], a["P1"]["picks"]) == \
        ("round1", 2, 1.0, [5, 6])
    assert a["P1"]["certified_round1"] is True and a["P1"]["unverified_round1"] == []
    assert a["P1"]["n_pruned"] == 0
    assert (a["P2"]["stage"], a["P2"]["n_intervention"], a["P2"]["f1"]) == ("passive", 0, 1.0)
    assert a["P2"]["used"] == "passive" and a["P2"]["audit"] is False and a["P2"]["picks"] == []
    assert a["P3"]["stage"] == "expanded" and a["P3"]["certified_round1"] is False
    assert a["P3"]["picks_round1"] == [6, 5]
    assert a["P3"]["picks_expanded"] == [0, 1, 2, 3, 4]
    assert a["P3"]["picks"] == [6, 5, 0, 1, 2, 3, 4] and a["P3"]["n_intervention"] == 7
    assert a["P3"]["n_pruned"] == 1 and a["P3"]["f1"] == 1.0
    # 消融：ABP2（δ=0）同样 1.0 但没剪任何边；00.13 固定 B=2 在同一 canon 种子上 P3 退化
    assert r101["arms"]["STREAM_ABP2"]["P3"]["n_pruned"] == 0
    assert r101["arms"]["STREAM_ABP2"]["P3"]["f1"] == 1.0
    assert r101["arms"]["STREAM_RCS_B2"]["P3"]["f1"] < 0.97
    assert r101["arms"]["STREAM_CTAA"]["P3"]["f1"] == 1.0


def test_budget_ledger_and_total_steps_canon101(r101):
    s = r101["streams"]
    assert s["STREAM_ABP2_EFP"]["total_steps"] == 13400
    assert s["STREAM_ABP2_EFP"]["intervention_episodes"] == 9
    assert s["STREAM_ABP2"]["total_steps"] == 13400 and s["STREAM_ABP2"]["intervention_episodes"] == 9
    assert sum(s["STREAM_ABP2_EFP"]["budget_episodes"].values()) == 18 + 25 + 24
    assert s["STREAM_CTAA"]["total_steps"] == 14800 and s["STREAM_CTAA"]["intervention_episodes"] == 16
    assert s["STREAM_RCS_B2"]["total_steps"] == 12400 and s["STREAM_RCS_B2"]["intervention_episodes"] == 4
    assert s["ORACLE_ABP2_EFP"]["total_steps"] == 13000 and s["ORACLE_ABP2_EFP"]["intervention_episodes"] == 9
    assert r101["arms"]["NO_ADAPT"]["P1"]["n_intervention"] == 0
    assert r101["arms"]["NO_ADAPT"]["P3"]["f1"] < 0.90


def test_seed42401_doubt_column_expansion_removes_confounded_fp(r42401):
    # ABP2（δ=0）：第一轮后 6←3、7←6 两条未审计入边 → doubt=[3,6]，扩张必须含混杂列 6
    b = r42401["arms"]["STREAM_ABP2"]["P3"]
    assert b["stage"] == "expanded" and b["certified_round1"] is False
    assert b["picks_round1"] == [5, 4]
    assert b["unverified_round1"] == [[6, 3], [7, 6]] and b["doubt_cols"] == [3, 6]
    assert b["picks_expanded"] == [0, 1, 2, 3, 6] and b["n_intervention"] == 7
    assert b["n_pruned"] == 0 and b["f1"] == 1.0
    # ABP2_EFP（δ=10）：EFP 先剪掉弱伪边 6←3，只剩 7←6（余量 20.82 > 10）→ doubt=[6]，仍须扩张到列 6
    a = r42401["arms"]["STREAM_ABP2_EFP"]["P3"]
    assert a["stage"] == "expanded" and a["certified_round1"] is False
    assert a["picks_round1"] == [5, 4]
    assert a["unverified_round1"] == [[7, 6]] and a["doubt_cols"] == [6]
    assert a["picks_expanded"] == [0, 1, 2, 3, 6]
    assert a["picks"] == [5, 4, 0, 1, 2, 3, 6] and a["n_intervention"] == 7
    assert a["n_pruned"] == 1 and a["f1"] == 1.0
    # 对照：00.14 的 ABP-0.1 在同一种子 P3 上只有 30/31（伪边残留）
    abp = r42401["arms"]["STREAM_ABP"]["P3"]
    assert abp["stage"] == "round1" and abs(abp["f1"] - 30 / 31) < 1e-9


def test_canon201_expanded_with_six_probes_no_pruning(r201):
    a = r201["arms"]["STREAM_ABP2_EFP"]
    assert a["P1"]["stage"] == "round1" and a["P1"]["n_intervention"] == 2 and a["P1"]["f1"] == 1.0
    assert a["P1"]["picks"] == [3, 5]
    assert a["P2"]["stage"] == "passive" and a["P2"]["n_intervention"] == 0 and a["P2"]["f1"] == 1.0
    assert a["P3"]["stage"] == "expanded" and a["P3"]["n_intervention"] == 6
    assert a["P3"]["picks"] == [5, 0, 1, 2, 3, 4] and a["P3"]["picks_round1"] == [5, 0]
    assert a["P3"]["picks_expanded"] == [1, 2, 3, 4]
    assert a["P3"]["n_pruned"] == 0 and a["P3"]["f1"] == 1.0
    assert r201["streams"]["STREAM_ABP2_EFP"]["total_steps"] == 13200
    assert r201["streams"]["STREAM_ABP2_EFP"]["intervention_episodes"] == 8


def test_detection_stream_identical_for_same_p1_fingerprint(r101):
    fp = {arm: (round(r101["arms"][arm]["P1"]["f1"], 12),
                tuple(sorted(r101["arms"][arm]["P1"]["picks"])))
          for arm in bench.STREAM_ARMS}
    arms = list(bench.STREAM_ARMS)
    compared = 0
    for x in range(len(arms)):
        for y in range(x + 1, len(arms)):
            a, b = arms[x], arms[y]
            if fp[a] != fp[b]:
                continue
            compared += 1
            for p in ("P2", "P3"):
                ra = r101["streams"][a]["detections"][p]["raw_steps"]
                rb = r101["streams"][b]["detections"][p]["raw_steps"]
                assert ra is not None and ra == rb
    assert compared >= 1


def test_deterministic_repeat(r101):
    again = bench.run_seed(101, verbose=False)
    assert again["arms"] == r101["arms"]
    assert again["streams"] == r101["streams"]
    assert again["finite"] is True and r101["finite"] is True