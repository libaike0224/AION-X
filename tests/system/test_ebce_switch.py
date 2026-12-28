"""系统测试：AX-MATH-00.7 EBCE-0.1 在稀疏可切换基准环境上的端到端链路。"""
import copy

import numpy as np

from aionx.baselines.gate_ar import GateARLearner
from aionx.baselines.metrics import episode_nmse
from aionx.envs.sparse_dyn import (D, build_graph_A, build_graph_B,
                                   graph_to_mask, sample_episodes)
from aionx.primitives.ebce import DenseAR, EBCELearner, OracleAR

NOISE = 0.1
START = 2


def _data():
    A1A, A2A = build_graph_A()
    A1B, A2B = build_graph_B()
    trA = sample_episodes(A1A, A2A, 8, 150, NOISE, seed=1)
    trB = sample_episodes(A1B, A2B, 1, 150, NOISE, seed=2)
    teA = sample_episodes(A1A, A2A, 4, 150, NOISE, seed=3)
    teB = sample_episodes(A1B, A2B, 4, 150, NOISE, seed=4)
    return (A1A, A2A), (A1B, A2B), trA, trB, teA, teB


def _nmse(learner, eps):
    return float(episode_nmse(learner.predict_episodes(eps), eps, START, NOISE)[0])


def test_end_to_end_recovery_and_switch_pipeline():
    (A1A, A2A), (A1B, A2B), trA, trB, teA, teB = _data()
    SA, SB = graph_to_mask(A1A, A2A), graph_to_mask(A1B, A2B)

    eb = EBCELearner(D)
    eb.fit(trA, reset_structure=True)
    tp = int((eb.S & SA).sum())
    assert tp / int(eb.S.sum()) >= 0.9 and tp / int(SA.sum()) >= 0.9      # 阶段 A 结构发现
    nmse_a_before = _nmse(eb, teA)
    assert np.isfinite(nmse_a_before) and nmse_a_before < 1.3

    eb2 = copy.deepcopy(eb)
    eb2.moves = []
    eb2.fit(trB)                                                          # 切换到 B（warm start）
    assert np.isfinite(_nmse(eb2, teB)) and np.isfinite(_nmse(eb2, teA))
    assert int((eb2.S & SB).sum()) >= int((eb2.S & SA).sum())            # B 拟合后更像 B

    d = DenseAR(D)
    d.fit(trA)
    assert d.param_count() > eb2.param_count()
    d.fit(trB)
    assert np.isfinite(_nmse(d, teB))

    o = OracleAR(SB)
    o.fit(trB)
    assert _nmse(o, teB) <= _nmse(d, teB) + 0.02

    g = GateARLearner(D, lam=0.02)
    g.fit(trA, 30)
    g.fit(trB, 20)
    assert np.isfinite(_nmse(g, teB)) and g.param_count() > d.param_count()


def test_pipeline_reproducible_bitwise():
    _, _, trA, trB, teA, teB = _data()
    a1 = EBCELearner(D); a1.fit(trA); a1.fit(trB)
    a2 = EBCELearner(D); a2.fit(trA); a2.fit(trB)
    assert np.array_equal(a1.S, a2.S) and np.array_equal(a1.W, a2.W)
    assert _nmse(a1, teB) == _nmse(a2, teB) and _nmse(a1, teA) == _nmse(a2, teA)