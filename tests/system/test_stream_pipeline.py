"""系统测试：AX-MATH-00.11 在线检测 + CTAA 流式闭环端到端（H11 流式切换基准）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_11_stream as bench  # noqa: E402

PH = ("P1", "P2", "P3")


def test_seed101_stream_mechanism_and_budget():
    res = bench.run_seed(101, verbose=False)
    arms = res["arms"]
    st = res["stream"]
    # 1) 在线检测：两次切换都被检测到，延迟 ≤ 1 条回合（200 步）
    for p in ("P2", "P3"):
        d = st["detections"][p]
        assert d["detected"] is True
        assert 1 <= d["raw_steps"] <= 200
        assert d["episode_index"] == 0 and d["step_in_episode"] == d["raw_steps"]
    # 2) 平稳监测窗口（3 阶段 × 16 回合 = 9600 步）零误报，max|z| 低于阈值 0.8
    for p in PH:
        mo = st["monitor"][p]
        assert mo["false_alarms"] == 0 and mo["n_steps"] == 16 * 200
        assert 0.0 <= mo["max_abs_z"] < 0.8
    # 3) 流式 ARM：触发决策与 00.10 一致 [True, False, True]，三阶段精确恢复
    assert st["decisions"] == [True, False, True]
    for p in PH:
        assert arms["STREAM_CTAA"][p]["precision"] == 1.0
        assert arms["STREAM_CTAA"][p]["recall"] == 1.0
        assert arms["ORACLE_CTAA"][p]["precision"] == 1.0
        assert arms["ORACLE_CTAA"][p]["recall"] == 1.0
    # 4) 消融：不检测不适配（结构停在 S1）在 P2/P3 上失败
    assert arms["NO_ADAPT"]["P1"]["f1"] == 1.0
    assert arms["NO_ADAPT"]["P2"]["f1"] < 0.9 and arms["NO_ADAPT"]["P3"]["f1"] < 0.9
    # 5) 流式成本：每次切换后适配花 5000 步（比 oracle 多 1 条回合），总 14800 vs 14400
    assert st["post_switch_steps"] == {"P2": 5000, "P3": 5000}
    assert st["total_steps"] == 14800 and st["oracle_total_steps"] == 14400
    assert st["overhead_steps"] == 400
    assert st["intervention_episodes"] == 16 and res["oracle"]["intervention_episodes"] == 16
    assert res["finite"] is True


def test_seed101_stream_reproducible():
    r1 = bench.run_seed(101, verbose=False)
    r2 = bench.run_seed(101, verbose=False)
    assert r1["arms"] == r2["arms"]
    assert r1["stream"] == r2["stream"]
    assert r1["oracle"] == r2["oracle"]