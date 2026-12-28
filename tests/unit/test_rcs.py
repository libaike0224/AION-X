"""AX-MATH-00.12 单元测试：RCS-0.1 风险-覆盖选题器（列证据、评分公式、贪心选题、签名）。"""
import inspect
import math

import numpy as np

from aionx.primitives.ebce import EBCELearner
from aionx.primitives.rcs import (AC_TAU, COV_BONUS, TEMP, column_evidence,
                                  risk_coverage_scores, select_probes)


def _toy_learner():
    """D=3：源列 0 有两条被接受的交叉出边 0→1、0→2；节点 1 只有自环 1→1。"""
    L = EBCELearner(3, lags=(1,))
    L.S[0, 1, 0] = True     # 0→1，源列 0
    L.S[0, 2, 0] = True     # 0→2，源列 0
    L.S[0, 1, 1] = True     # 自环 1→1：探测不到，必须忽略
    margins = np.zeros((1, 3, 3))
    margins[0, 1, 0] = TEMP * math.log(4.0)   # exp(−margin/TEMP)=0.25
    margins[0, 2, 0] = 0.0                    # exp(0)=1.0
    margins[0, 1, 1] = 0.0                    # 自环余量 0（若被误计入 sus 会变得很大）
    return L, margins


def test_column_evidence_excludes_self_loops_and_flags_blank_columns():
    L, margins = _toy_learner()
    sus, cov = column_evidence(L, margins)
    assert np.allclose(sus, [1.25, 0.0, 0.0])     # 0.25 + 1.0；自环被忽略，列 1/2 无交叉出边
    assert list(cov) == [False, True, True]       # 列 0 有交叉出边 → 不算空白；自环不算交叉出边


def test_risk_coverage_score_exact_with_confound_weight_and_clean_gate():
    L, margins = _toy_learner()
    ac = np.array([0.01, 0.35, 0.02])
    score = risk_coverage_scores(L, ac, margins, AC_TAU, COV_BONUS, TEMP)
    # 列 0：risk = 1.25·(1 + 0.01/0.2) = 1.3125；无覆盖项
    assert np.isclose(score[0], 1.25 * (1.0 + 0.01 / 0.2))
    # 列 1：列空但 ac=0.35 ≥ 0.2（被混杂节点）→ 不给覆盖分，risk=0
    assert score[1] == 0.0
    # 列 2：列空且干净（ac=0.02 < 0.2）→ 覆盖项 COV_BONUS
    assert np.isclose(score[2], COV_BONUS)
    # 消融开关：去覆盖 → 只剩 risk；去混杂加权 → risk 变回纯 sus；只覆盖 → 只剩覆盖项
    no_cov = risk_coverage_scores(L, ac, margins, AC_TAU, COV_BONUS, TEMP, use_cov=False)
    assert np.allclose(no_cov, [1.3125, 0.0, 0.0])
    no_ac = risk_coverage_scores(L, ac, margins, AC_TAU, COV_BONUS, TEMP, use_ac=False)
    assert np.isclose(no_ac[0], 1.25) and not np.isclose(no_ac[0], 1.3125)
    cov_only = risk_coverage_scores(L, ac, margins, AC_TAU, COV_BONUS, TEMP, use_risk=False)
    assert np.allclose(cov_only, [0.0, 0.0, COV_BONUS])
    # 阈值确实起作用：ac=0.19 的空白列拿覆盖分，ac=0.21 的不拿
    ac2 = np.array([0.01, 0.19, 0.21])
    s2 = risk_coverage_scores(L, ac2, margins, AC_TAU, COV_BONUS, TEMP, use_risk=False)
    assert np.isclose(s2[1], COV_BONUS) and s2[2] == 0.0


def test_select_probes_greedy_tiebreak_and_no_duplicate():
    score = np.array([0.0, 1.0, 1.0, 0.5])
    assert select_probes(score, 1) == [1]            # 并列取节点号小者
    assert select_probes(score, 2) == [1, 2]
    assert select_probes(score, 3) == [1, 2, 3]
    assert select_probes(score, 4) == [1, 2, 3, 0]   # 选过的不会重复出现
    assert len(set(select_probes(score, 4))) == 4
    assert select_probes(score, 2) == [1, 2]         # 确定性：再调一次结果一致


def test_rcs_constants_and_signature_no_truth():
    assert AC_TAU == 0.2 and COV_BONUS == 2.0 and TEMP == 10.0
    p = set(inspect.signature(risk_coverage_scores).parameters)
    assert p == {"learner", "ac", "margins", "ac_tau", "cov_bonus", "temp",
                 "use_risk", "use_ac", "use_cov"}
    q = set(inspect.signature(column_evidence).parameters)
    assert q == {"learner", "margins", "temp"}
    r = set(inspect.signature(select_probes).parameters)
    assert r == {"score", "budget"}
    for bad in ("A1", "S_true", "truth", "rho", "pairs", "latent", "u", "inter"):
        assert bad not in p and bad not in q and bad not in r