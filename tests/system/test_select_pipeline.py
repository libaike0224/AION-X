"""系统测试：AX-MATH-00.12 预算受限主动选题 RCS-0.1 端到端（H8 混杂基准，经典三种子）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_12_select as bench  # noqa: E402
from aionx.envs.sparse_confounded import build_graph_H8, truth_mask  # noqa: E402


def test_canon_seed101_rcs_mechanism_and_budget():
    S_true = truth_mask(build_graph_H8())
    res = bench.run_seed(101, 0, bench.CANON_INTER_BASE, 0, S_true, verbose=False)
    arms = res["arms"]
    # 1) 选题：风险项选中被混杂的弱边源列 6，覆盖项选中空白干净列 5
    assert res["picks"]["RCS_B2"] == [5, 6]
    # 2) 审计后精确恢复（15 条真边，0 FP 0 FN）
    assert arms["RCS_B2"]["precision"] == 1.0 and arms["RCS_B2"]["recall"] == 1.0
    assert arms["RCS_B2"]["tp"] == 15 and arms["RCS_B2"]["fp"] == 0 and arms["RCS_B2"]["fn"] == 0
    # 3) 被动本身有错（伪边 6→7 + 漏边 5→6、5→7），00.8 的残差自相关规则只能修伪边
    assert arms["PASSIVE"]["fp"] == 1 and arms["PASSIVE"]["fn"] == 2
    assert arms["AC_B2"]["f1"] < 0.95 and arms["AC_B2"]["fn"] == 2
    # 4) 所有审计臂花同样预算：2 条干预回合；被动臂 0
    for arm in ("RCS_B2", "AC_B2", "SUS_B2", "NOCOV_B2", "NOAC_B2", "COVONLY_B2"):
        assert arms[arm]["intervention_episodes"] == 2
    assert arms["PASSIVE"]["intervention_episodes"] == 0
    # 5) 穷举 28 对随机均值 < RCS；RCS 达到 28 对里最好的那一对
    assert arms["RANDOM_B2"]["n_pairs"] == 28
    assert arms["RCS_B2"]["f1"] > arms["RANDOM_B2"]["f1"]
    assert arms["RCS_B2"]["f1"] == arms["BEST_B2"]["f1"]
    assert res["finite"] is True


def test_canon_three_seeds_all_perfect_and_reproducible():
    S_true = truth_mask(build_graph_H8())
    for sd in bench.CANON_SEEDS:
        res = bench.run_seed(sd, 0, bench.CANON_INTER_BASE, 0, S_true, verbose=False)
        assert res["arms"]["RCS_B2"]["precision"] == 1.0
        assert res["arms"]["RCS_B2"]["recall"] == 1.0
        assert res["arms"]["AC_B2"]["intervention_episodes"] == 2
    r1 = bench.run_seed(201, 0, bench.CANON_INTER_BASE, 0, S_true, verbose=False)
    r2 = bench.run_seed(201, 0, bench.CANON_INTER_BASE, 0, S_true, verbose=False)
    assert r1["arms"] == r2["arms"] and r1["picks"] == r2["picks"]
    assert r1["residual_autocorr"] == r2["residual_autocorr"]