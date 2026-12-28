"""AX-MATH-00.8 单元测试：EBCEA-0.1 主动干预消歧（可疑度诊断 / 干预审计）。"""
import inspect

import numpy as np

from aionx.envs.sparse_confounded import (build_graph_H8, sample_confounded_episodes,
                                          sample_interventional_episode, truth_mask)
from aionx.primitives.ebce import EBCELearner, _design
from aionx.primitives.ebce_active import (audit_edges, edge_margins, refit_with_structure,
                                          residual_autocorr, select_nodes_to_probe,
                                          suspicion_scores)


def _small_confounded():
    """D=3：真边 = 自环(3) + 1←0；节点 1 与 2 共享潜变量。"""
    A1 = 0.5 * np.eye(3)
    A1[1, 0] = 0.4
    pairs = ((1, 2),)
    return A1, pairs, (A1 != 0)[None]


def _eps(A1, pairs, n=16, T=150, seed=3):
    return sample_confounded_episodes(A1, n, T, 0.1, seed=seed, pairs=pairs)


def test_edge_margins_positive_for_active_and_zero_for_inactive():
    A1 = 0.5 * np.eye(3)
    A1[1, 0] = 0.4
    eps = sample_confounded_episodes(A1, 10, 120, 0.05, seed=1, pairs=((1, 2),))
    L = EBCELearner(3, lags=(1,))
    L.fit(eps)
    m = edge_margins(L, eps)
    act = L.S
    assert np.all(m[act] > 0.0)
    assert np.all(m[~act] == 0.0)


def test_suspicion_scores_sum_by_source_and_selection_tie_break():
    L = EBCELearner(3, lags=(1,))
    L.S[0, 0, 2] = True
    L.S[0, 1, 2] = True
    L.S[0, 0, 0] = True
    m = np.zeros_like(L.S, dtype=float)
    m[0, 0, 2] = 5.0      # 低余量（可疑）
    m[0, 1, 2] = 5.0
    m[0, 0, 0] = 500.0    # 高余量（自信）
    sc = suspicion_scores(L, m)
    assert np.isclose(sc[2], 2 * np.exp(-0.5)) and np.isclose(sc[0], np.exp(-50.0)) and sc[1] == 0.0
    assert select_nodes_to_probe(sc, 1) == [2]          # 选出低余量的源节点
    assert select_nodes_to_probe(np.zeros(4), 2) == [0, 1]   # 并列按编号升序
    assert select_nodes_to_probe(sc, 3) == [2, 0, 1]


def test_residual_autocorr_flags_only_latent_driven_nodes():
    A1, pairs, _ = _small_confounded()
    eps = _eps(A1, pairs)
    L = EBCELearner(3, lags=(1,))
    L.fit(eps)
    ac = residual_autocorr(L, eps)
    # 节点 1、2 被潜变量驱动 → 残差自相关明显；节点 0 没有 → 接近 0
    assert ac[1] > 0.15 and ac[2] > 0.15 and ac[0] < 0.06


def test_audit_removes_spurious_edges_and_keeps_true_edges():
    A1, pairs, S_true = _small_confounded()
    eps = _eps(A1, pairs)
    L = EBCELearner(3, lags=(1,))
    L.fit(eps)
    # 人工注入一条伪边 2→1（模拟混杂导致的假阳性）
    L.S[0, 1, 2] = True
    inter = {j: [sample_interventional_episode(A1, j, 200, 0.1, seed=500 + j, pairs=pairs)[0]]
             for j in range(3)}
    S_new, log = audit_edges(L, inter, threshold=10.0)
    assert np.array_equal(S_new, S_true)                 # 伪边被删、真边保留
    assert log[(0, 1, 2)] < 10.0                         # 伪边的干预证据被否定
    assert log[(0, 1, 0)] > 50.0                         # 真边 0→1 的干预证据强
    assert L.S[0, 1, 2]                                     # 原学习器结构未被修改（返回的是拷贝）


def test_audit_keeps_self_edges_untouched():
    A1, pairs, _ = _small_confounded()
    L = EBCELearner(3, lags=(1,))
    L.S[:] = True                                        # 故意把结构设成全 1
    L.S[0, 1, 1] = False                                 # 故意把一条自环设成 False
    inter = {j: [sample_interventional_episode(A1, j, 120, 0.1, seed=500 + j, pairs=pairs)[0]]
             for j in range(3)}
    S_new, log = audit_edges(L, inter, threshold=10.0)
    for i in range(3):
        assert S_new[0, i, i] == L.S[0, i, i]            # 自环不由本次审计改动
    assert not any(i == j for (_d, i, j) in log)         # 日志里没有 i==j


def test_refit_with_structure_and_signature():
    A1, pairs, S_true = _small_confounded()
    eps = _eps(A1, pairs, n=8)
    tpl = EBCELearner(3, lags=(1,))
    tpl.fit(eps)
    out = refit_with_structure(tpl, S_true, eps)
    assert np.array_equal(out.S, S_true)
    assert np.all(out.W[~out.S] == 0.0)
    assert np.all(np.isfinite(out.W)) and np.all(np.isfinite(out.b))
    assert set(inspect.signature(audit_edges).parameters) == {"learner", "inter_by_node", "threshold"}
    assert set(inspect.signature(residual_autocorr).parameters) == {"learner", "episodes"}


def test_design_alignment_for_lag1():
    e = np.arange(10, dtype=float).reshape(5, 2)
    X, Y = _design([e], (1,))
    assert np.array_equal(X[0], e[0]) and np.array_equal(Y[0], e[1])
    assert X.shape == (4, 2) and Y.shape == (4, 2)