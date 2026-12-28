"""AX-MATH-00.7 单元测试：EBCE-0.1（证据驱动因果边）。"""
import inspect

import numpy as np

from aionx.envs.sparse_dyn import sample_episodes
from aionx.primitives.ebce import DenseAR, EBCELearner, OracleAR, _design, _ols

_bic = EBCELearner._bic


def _small_system():
    """D=3：自环保留；A: 边 0→1(lag1)；B: 边 1→2(lag1)。"""
    A1A = 0.5 * np.eye(3)
    A1A[1, 0] = 0.4
    A2A = np.zeros((3, 3))
    A1B = 0.5 * np.eye(3)
    A1B[2, 1] = 0.4
    A2B = np.zeros((3, 3))
    return (A1A, A2A), (A1B, A2B)


def _mask(A1, A2):
    return np.stack([A1 != 0, A2 != 0]).astype(bool)


def test_design_alignment_manual():
    e = np.arange(14, dtype=float).reshape(7, 2)     # e[t] = [2t, 2t+1]
    X, Y = _design([e], (1, 2))
    # 第一行 t=2：特征 = [x(1), x(0)]，目标 = x(2)
    assert np.array_equal(X[0], np.concatenate([e[1], e[0]]))
    assert np.array_equal(Y[0], e[2])
    assert X.shape == (5, 4) and Y.shape == (5, 2)


def test_ols_matches_lstsq_and_bic_prefers_true_support():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6))
    y = X[:, 0] * 1.2 - X[:, 4] * 0.8 + 0.1 * rng.normal(size=400)
    w, b, rss = _ols(X, y, [0, 4], 1e-10)
    w_ref, *_ = np.linalg.lstsq(np.column_stack([X[:, [0, 4]], np.ones(400)]), y, rcond=None)
    assert np.allclose(w, w_ref[:2], atol=1e-6) and abs(b - w_ref[2]) < 1e-6
    assert rss < 6.0
    b_true = _bic(X, y, [0, 4], 1e-10)
    assert b_true < _bic(X, y, [], 1e-10)            # 真边应当被证据支持
    assert b_true < _bic(X, y, [0, 4, 2], 1e-10)    # 多一条无用边 BIC 更差


def test_recovers_sparse_graph_from_empty():
    (A1A, A2A), _ = _small_system()
    eps = sample_episodes(A1A, A2A, 8, 150, 0.05, seed=3, burn_in=30)
    L = EBCELearner(3)
    assert int(L.S.sum()) == 0                       # 空图起步
    L.fit(eps)
    assert np.array_equal(L.S, _mask(A1A, A2A))      # 精确恢复（无 FP 无 FN）
    assert L.moves[0][1] == "add"


def test_pure_noise_yields_empty_graph():
    """没有任何因果边时（纯噪声），证据必须拒绝所有边——抓「去掉复杂度惩罚」变异。"""
    eps = sample_episodes(np.zeros((3, 3)), np.zeros((3, 3)), 8, 120, 0.5, seed=5, burn_in=5)
    L = EBCELearner(3)
    L.fit(eps)
    assert int(L.S.sum()) == 0


def test_switch_removes_old_edges_and_adds_new():
    """反例检验：环境切换后，旧边必须被删掉、新边被加上——抓「只加不删」变异。"""
    (A1A, A2A), (A1B, A2B) = _small_system()
    epsA = sample_episodes(A1A, A2A, 8, 150, 0.05, seed=3, burn_in=30)
    epsB = sample_episodes(A1B, A2B, 8, 150, 0.05, seed=4, burn_in=30)
    L = EBCELearner(3)
    L.fit(epsA)
    assert np.array_equal(L.S, _mask(A1A, A2A))
    L.fit(epsB)
    assert np.array_equal(L.S, _mask(A1B, A2B))
    ops = [m[1] for m in L.moves if m[0] is not None]
    assert "remove" in ops                           # 确实发生了删边


def test_weights_zero_on_inactive_edges_and_predict_manual():
    (A1A, A2A), _ = _small_system()
    eps = sample_episodes(A1A, A2A, 6, 100, 0.05, seed=3, burn_in=20)
    L = EBCELearner(3)
    L.fit(eps)
    assert np.all(L.W[~L.S] == 0.0)                  # 非激活边权重严格为 0
    assert not np.allclose(L.W[L.S], 0.0, atol=1e-4)
    ep = eps[0]
    P = L.predict_episodes([ep])[0]
    assert np.isnan(P[0]).all() and np.isnan(P[1]).all()
    t = 10
    manual = L.b + L.W[0] @ ep[t - 1] + L.W[1] @ ep[t - 2]
    assert np.allclose(P[t], manual, atol=1e-10)


def test_greedy_is_local_optimum_and_deterministic():
    (A1A, A2A), _ = _small_system()
    eps = sample_episodes(A1A, A2A, 6, 100, 0.05, seed=3, burn_in=20)
    a, b = EBCELearner(3), EBCELearner(3)
    a.fit(eps)
    b.fit(eps)
    assert np.array_equal(a.S, b.S) and np.array_equal(a.W, b.W)
    # 任意单条边切换都不应再降低该节点 BIC
    X, Y = _design(eps, a.lags)
    for i in range(3):
        act = a._act_of(i)
        cur = _bic(X, Y[:, i], np.flatnonzero(act).tolist(), a.ridge)
        for c in range(a.n_cand):
            tr = act.copy()
            tr[c] = not tr[c]
            assert _bic(X, Y[:, i], np.flatnonzero(tr).tolist(), a.ridge) >= cur - 1e-9


def test_param_count_and_fit_signature():
    L = EBCELearner(3)
    assert L.param_count() == 3
    sig = inspect.signature(EBCELearner.fit)
    assert set(sig.parameters) == {"self", "episodes", "reset_structure"}
    (A1A, A2A), _ = _small_system()
    eps = sample_episodes(A1A, A2A, 6, 100, 0.05, seed=3, burn_in=20)
    L.fit(eps)
    assert L.param_count() == int(L.S.sum()) + 3
    assert set(L.edge_list()) == set(map(tuple, np.argwhere(L.S).tolist()))


def test_dense_and_oracle():
    (A1A, A2A), _ = _small_system()
    eps = sample_episodes(A1A, A2A, 6, 100, 0.05, seed=3, burn_in=20)
    d = DenseAR(3)
    assert int(d.S.sum()) == 2 * 9
    d.fit(eps)
    assert np.all(d.W != 0.0)
    o = OracleAR(_mask(A1A, A2A))
    o.fit(eps)
    assert np.array_equal(o.S, _mask(A1A, A2A))
    assert np.all(o.W[~o.S] == 0.0)