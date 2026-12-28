"""系统测试：AX-MATH-00.8 主动干预审计端到端（H8 混杂基准）。"""
import numpy as np

from aionx.envs.sparse_confounded import (LAGS, D, build_graph_H8, sample_confounded_episodes,
                                          sample_interventional_episode, truth_mask)
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import (audit_edges, refit_with_structure,
                                          residual_autocorr, select_nodes_to_probe)


def _pipeline():
    A1 = build_graph_H8()
    S_true = truth_mask(A1)
    passive = sample_confounded_episodes(A1, 16, 200, 0.1, seed=101)
    L = EBCELearner(D, lags=LAGS)
    L.fit(passive)
    ac = residual_autocorr(L, passive)
    top = select_nodes_to_probe(ac, 2)
    inter = {j: [sample_interventional_episode(A1, j, 200, 0.1, seed=500 + j)[0]] for j in range(D)}
    S_all, log = audit_edges(L, inter, threshold=10.0)
    S_act, _ = audit_edges(L, {j: inter[j] for j in top}, threshold=10.0)
    return A1, S_true, passive, L, ac, top, S_all, log, S_act


def test_end_to_end_confounding_diagnosed_and_audited():
    A1, S_true, passive, L, ac, top, S_all, log, S_act = _pipeline()
    # 1) 混杂让被动结构不完美（有错误边）
    fp = int((L.S & ~S_true).sum())
    fn = int((~L.S & S_true).sum())
    assert fp + fn >= 1
    # 2) 残差自相关把被潜变量驱动的节点 6、7 排到最前
    assert set(top) == {6, 7}
    assert min(ac[6], ac[7]) > 0.2 and max(ac[:6]) < 0.08
    # 3) 全审计（8 节点）完全恢复真值
    assert np.array_equal(S_all, S_true)
    # 4) 预算 2（按可疑度选节点）至少把假阳性清零
    assert int((S_act & ~S_true).sum()) == 0
    # 5) 干预证据的语义：非边 Δ 小、真边 Δ 大（源节点审计日志）
    true_deltas = [log[(0, i, j)] for i in range(D) for j in range(D) if i != j and S_true[0, i, j]]
    nonedge_deltas = [log[(0, i, j)] for i in range(D) for j in range(D) if i != j and not S_true[0, i, j]]
    assert min(true_deltas) > 10.0 and max(nonedge_deltas) < 10.0


def test_pipeline_reproducible_and_refit_works():
    _, _, passive, L, _, _, S_all, log, _ = _pipeline()
    _, _, _, L2, _, _, S_all2, log2, _ = _pipeline()
    assert np.array_equal(S_all, S_all2)
    assert all(log[k] == log2[k] for k in log)
    out = refit_with_structure(L, S_all, passive)
    preds = out.predict_episodes(passive[:2])
    assert all(np.isfinite(p[1:]).all() for p in preds)
    assert np.all(out.W[~out.S] == 0.0)