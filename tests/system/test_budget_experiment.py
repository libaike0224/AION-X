"""系统测试：AX-MATH-00.9 预算账本实验端到端（H8 混杂基准，等总步数对照）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_9_budget as bench  # noqa: E402
from aionx.envs.sparse_confounded import build_graph_H8, truth_mask  # noqa: E402

A1 = build_graph_H8()
S_TRUE = truth_mask(A1)


def test_budget_arms_equal_steps_and_nested():
    res = bench.run_seed(A1, S_TRUE, 101, verbose=False)
    steps = res["budget"]["steps"]
    # 逐臂步数账本（由 BudgetLedger 现场计算）：
    #   B2 == P18 == 3600；B8 == P24 == POOL == 4800；P16 == 3200；P64 == 12800
    assert steps == {"P16": 3200, "P18": 3600, "B2": 3600, "P24": 4800, "B8": 4800,
                     "POOL": 4800, "P64": 12800}
    assert res["budget"]["episodes"] == {"P16": 16, "P18": 18, "B2": 18, "P24": 24, "B8": 24,
                                         "POOL": 24, "P64": 64}
    assert res["equal_budget_3600"] == ["B2", "P18"]
    assert res["equal_budget_4800"] == ["B8", "P24", "POOL"]
    assert all(res["nested"].values())


def test_seed101_mechanism_and_arm_ordering():
    res = bench.run_seed(A1, S_TRUE, 101, verbose=False)
    arms = res["arms"]
    # 1) 混杂让被动失败（16 回合），追加 8 条被动回合（同 4800 步）也没有救回来
    assert arms["P16"]["f1"] < 1.0 and arms["P24"]["f1"] < 1.0 and arms["P24"]["fp"] >= 1
    # 2) 同为 4800 步：全审计完美，24 条被动回合不完美
    assert arms["B8"]["precision"] == 1.0 and arms["B8"]["recall"] == 1.0
    assert arms["B8"]["f1"] > arms["P24"]["f1"] + 0.05
    # 3) 残差自相关把 {6,7} 选为 top-2（与 00.8 相同诊断）
    assert set(res["top_nodes"]) == {6, 7}
    # 4) 64 回合（4 倍步数）仍不完美；干预数据当普通数据的消融臂也不完美
    assert arms["P64"]["f1"] < 1.0 and arms["P64"]["fp"] >= 1
    assert arms["POOL"]["f1"] < arms["B8"]["f1"] - 0.05
    # 5) 审计机制真实：真边 ΔBIC 全部 > 10、非边 ΔBIC 全部 < 10
    ls = res["audit_log_summary_B8"]
    assert ls["min_true_delta"] > 10.0 and ls["max_nonedge_delta"] < 10.0


def test_seed101_reproducible():
    r1 = bench.run_seed(A1, S_TRUE, 101, verbose=False)
    r2 = bench.run_seed(A1, S_TRUE, 101, verbose=False)
    assert r1["arms"] == r2["arms"]
    assert r1["budget"] == r2["budget"]
    assert r1["top_nodes"] == r2["top_nodes"]
    assert r1["residual_autocorr"] == r2["residual_autocorr"]
    assert r1["nested"] == r2["nested"]