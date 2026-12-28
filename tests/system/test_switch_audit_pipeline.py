"""系统测试：AX-MATH-00.10 三阶段切换 + CTAA-0.1 触发式审计端到端（H10 基准）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_10_switch as bench  # noqa: E402

PH = ("P1", "P2", "P3")


def test_seed101_three_arms_mechanism_and_budget():
    res = bench.run_seed(101, verbose=False)
    arms = res["arms"]
    # 1) 触发门：混杂开→关→开 对应 触发/不触发/触发
    assert res["decisions"]["TRIGGERED"] == [True, False, True]
    ac = res["ac_max"]["TRIGGERED"]
    assert ac[0] >= 0.15 and ac[2] >= 0.15 and ac[1] < 0.15
    # 2) 混杂阶段（P1/P3）被动策略失败，干净阶段（P2）被动策略精确恢复
    for p in ("P1", "P3"):
        assert arms["PASSIVE"][p]["f1"] < 1.0
        assert arms["PASSIVE"][p]["fp"] + arms["PASSIVE"][p]["fn"] >= 1
    assert arms["PASSIVE"]["P2"]["precision"] == 1.0 and arms["PASSIVE"]["P2"]["recall"] == 1.0
    # 3) ALWAYS 与 TRIGGERED 三个阶段全部精确恢复
    for arm in ("ALWAYS", "TRIGGERED"):
        for p in PH:
            assert arms[arm][p]["precision"] == 1.0 and arms[arm][p]["recall"] == 1.0
    # 4) 等总步数账本：每阶段 4800 步（三臂相同）、全局 14400 步；TRIGGERED 少花 8 条干预
    bc = res["budget_checks"]
    assert bc["steps_equal_per_phase"] is True and bc["steps_equal_total"] is True
    assert all(v == 4800 for v in bc["steps_per_phase"]["P1"].values())
    assert bc["total_steps"] == {"PASSIVE": 14400, "ALWAYS": 14400, "TRIGGERED": 14400}
    assert bc["intervention_episodes"] == {"PASSIVE": 0, "ALWAYS": 24, "TRIGGERED": 16}
    assert bc["passive_episodes"] == {"PASSIVE": 72, "ALWAYS": 48, "TRIGGERED": 56}
    # 5) 审计证据语义：被触发的 P1/P3 审计日志里真边 ΔBIC 全部 >10、非边全部 <10
    for p in ("P1", "P3"):
        ls = arms["TRIGGERED"][p]["audit_log_summary"]
        assert ls["min_true_delta"] > 10.0 and ls["max_nonedge_delta"] < 10.0
        assert ls["n_entries"] == 56
    assert arms["TRIGGERED"]["P2"]["audit_log_summary"] == {}
    assert res["finite"] is True


def test_seed101_reproducible_and_budget_ledger_consistent():
    r1 = bench.run_seed(101, verbose=False)
    r2 = bench.run_seed(101, verbose=False)
    assert r1["arms"] == r2["arms"]
    assert r1["decisions"] == r2["decisions"]
    assert r1["ac_max"] == r2["ac_max"]
    assert r1["budget"] == r2["budget"]
    # 账本逐项核对：每阶段各臂回合数 24，步数 4800
    snap = r1["budget"]
    for arm in ("PASSIVE", "ALWAYS", "TRIGGERED"):
        for p in PH:
            assert snap["episodes"][f"{arm}:{p}"] == 24
            assert snap["steps"][f"{arm}:{p}"] == 24 * 200