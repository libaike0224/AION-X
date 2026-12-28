"""系统测试：AX-MATH-00.6 DCE-0.1 在两阶段（A→B）切换任务上的端到端链路。"""
import numpy as np

from aionx.primitives.dce import SwitchLearner


def _toy_episodes(seed, n_ep=4, T=40, D=2):
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        y = np.zeros((T + 1, D))
        y[0] = rng.normal(size=D)
        for t in range(1, T + 1):
            y[t] = 0.9 * y[t - 1] + 0.05 * rng.normal(size=D)
        eps.append(y)
    return eps


def test_all_three_learners_run_two_phases_and_gate_evolves():
    epsA, epsB = _toy_episodes(0), _toy_episodes(1)
    for kind in ("gru_fixed", "dce_dense", "dce_struct"):
        L = SwitchLearner(kind, obs_dim=2, hidden=8, seed=0, lr=5e-3, lam=0.1)
        L.fit(epsA, 5)
        L.fit(epsB, 5)
        P = L.predict_episodes(epsB)
        assert np.isfinite(P[0][1:]).all()
    S = SwitchLearner("dce_struct", obs_dim=2, hidden=8, seed=0, lr=5e-3, lam=0.1)
    m0 = S.gate_stats()["mean"]
    S.fit(epsA, 15)
    assert S.gate_stats()["mean"] < m0 - 0.01        # 稀疏惩罚让门控均值下降（结构在变）
    D = SwitchLearner("dce_dense", obs_dim=2, hidden=8, seed=0)
    D.fit(epsA, 3)
    assert D.gate_stats()["mean"] == 1.0


def test_switch_learner_same_seed_reproducible():
    epsA, epsB = _toy_episodes(0), _toy_episodes(1)
    a = SwitchLearner("dce_struct", obs_dim=2, hidden=8, seed=3, lr=5e-3, lam=0.1)
    b = SwitchLearner("dce_struct", obs_dim=2, hidden=8, seed=3, lr=5e-3, lam=0.1)
    a.fit(epsA, 8)
    a.fit(epsB, 4)
    b.fit(epsA, 8)
    b.fit(epsB, 4)
    pa, pb = a.predict_episodes(epsB), b.predict_episodes(epsB)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(pa, pb))
