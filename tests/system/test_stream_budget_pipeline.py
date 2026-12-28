"""系统测试：AX-MATH-00.13 预算受限的流式闭环（BL-STREAM）端到端。

固定 canon 种子 101：六臂、检测步数跨臂一致、成本与 picks、P3 负结果（预算 2 在新拓扑 G3 上不无损）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_13_stream_budget as bench  # noqa: E402

PH = ("P1", "P2", "P3")
STREAM_ARMS = ("STREAM_CTAA", "STREAM_RCS_B2", "STREAM_FIRST_B2")


def test_seed101_stream_budget_arms_cost_and_picks():
    res = bench.run_seed(101, verbose=False)
    arms, st = res["arms"], res["streams"]

    # 1) 三条流式臂检测到同样的切换（P2/P3 首回合内），P2 门关（不花干预）
    for arm in STREAM_ARMS:
        for p in ("P2", "P3"):
            d = st[arm]["detections"][p]
            assert d["detected"] is True and 1 <= d["raw_steps"] <= 200
        assert arms[arm]["P2"]["audit"] is False and arms[arm]["P2"]["n_intervention"] == 0
        assert arms[arm]["P2"]["f1"] == 1.0
    def _det(d):
        return {p: (d[p]["detected"], d[p]["raw_steps"], d[p]["episode_index"]) for p in ("P2", "P3")}
    assert _det(st["STREAM_CTAA"]["detections"]) == _det(st["STREAM_RCS_B2"]["detections"]) == \
        _det(st["STREAM_FIRST_B2"]["detections"])

    # 2) 预算受限主臂：门开时恰好 2 条干预回合（picks 两列），P1 精确恢复
    r = arms["STREAM_RCS_B2"]
    assert r["P1"]["audit"] is True and r["P1"]["picks"] == [5, 6] and r["P1"]["n_intervention"] == 2
    assert r["P1"]["f1"] == 1.0 and r["P3"]["audit"] is True and r["P3"]["n_intervention"] == 2
    assert r["P3"]["picks"] == [6, 5] and round(r["P3"]["f1"], 4) == 0.9655
    assert st["STREAM_RCS_B2"]["intervention_episodes"] == 4
    assert st["STREAM_RCS_B2"]["total_steps"] == 12400
    assert st["STREAM_RCS_B2"]["post_switch_steps"] == {"P2": 5000, "P3": 3800}

    # 3) 全审计臂成本（00.11 基准）与边界臂：16 干预 / 14800 步 vs 14400 步
    assert st["STREAM_CTAA"]["intervention_episodes"] == 16
    assert st["STREAM_CTAA"]["total_steps"] == 14800
    assert st["ORACLE_CTAA"]["total_steps"] == 14400 and st["ORACLE_CTAA"]["intervention_episodes"] == 16
    assert st["ORACLE_RCS_B2"]["total_steps"] == 12000 and st["ORACLE_RCS_B2"]["intervention_episodes"] == 4

    # 4) 选题能力有贡献：固定 [0,1] 的同预算对照在 P1 上明显更差；RCS 在 P1/P2 全对、P3 退化（负结果）
    assert arms["STREAM_FIRST_B2"]["P1"]["picks"] == [0, 1]
    assert arms["STREAM_FIRST_B2"]["P1"]["f1"] < r["P1"]["f1"] - 0.05
    assert arms["STREAM_CTAA"]["P3"]["f1"] == 1.0 and r["P3"]["f1"] < 1.0
    # 5) 诊断：P1/P3 的 28 对穷举上界齐全
    for p in ("P1", "P3"):
        pb = res["pair_bound"][p]
        assert pb["n_pairs"] == 28 and pb["best_f1"] >= pb["mean_f1"] >= pb["passive_f1"] - 1e-12
    assert res["pair_bound"]["P3"]["best_pair"] == "4,6" and res["pair_bound"]["P3"]["best_f1"] == 1.0
    assert res["finite"] is True


def test_seed101_stream_budget_reproducible():
    r1 = bench.run_seed(101, verbose=False)
    r2 = bench.run_seed(101, verbose=False)
    assert r1["arms"] == r2["arms"]
    assert r1["streams"] == r2["streams"]
    assert r1["pair_bound"] == r2["pair_bound"]