"""单元测试：固定结构基线（persistence / linear AR / GRU）与指标。"""
import numpy as np
import pytest

from aionx.baselines import GRUBaseline, LinearAR, Persistence
from aionx.baselines.metrics import episode_nmse


def test_persistence_predicts_previous_value():
    Y = np.array([[1.0], [2.0], [4.0], [8.0]])
    P = Persistence().fit([Y]).predict_episodes([Y])[0]
    assert np.isnan(P[0])
    assert np.array_equal(P[1:], Y[:-1])


def test_linear_ar_recovers_known_ar2():
    rng = np.random.default_rng(0)
    n = 3000
    y = np.zeros((n, 1))
    for t in range(2, n):
        y[t] = 0.6 * y[t - 1] - 0.3 * y[t - 2] + rng.normal(0.0, 1e-3)
    model = LinearAR(order=2, ridge=0.0).fit([y])
    P = model.predict_episodes([y])[0]
    mse = float(np.mean((P[2:] - y[2:]) ** 2))
    assert mse < 1e-5
    assert abs(model.W[0, 0] - 0.6) < 0.05
    assert abs(model.W[1, 0] + 0.3) < 0.05


def test_linear_ar_prediction_is_deterministic():
    rng = np.random.default_rng(1)
    eps = [rng.normal(size=(80, 2)) for _ in range(4)]
    a1 = LinearAR(4).fit(eps)
    a2 = LinearAR(4).fit(eps)
    assert np.array_equal(a1.W, a2.W)
    p1 = a1.predict_episodes(eps)
    p2 = a2.predict_episodes(eps)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(p1, p2))


def test_linear_ar_requires_fit_before_predict():
    with pytest.raises(RuntimeError):
        LinearAR(2).predict_episodes([np.zeros((10, 1))])


def _toy_episodes(seed=0, n_ep=4, T=100, D=1):
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        y = np.zeros((T + 1, D))
        y[0] = rng.normal(size=D)
        for t in range(1, T + 1):
            y[t] = 0.9 * y[t - 1] + 0.05 * rng.normal(size=D)
        eps.append(y)
    return eps


def test_gru_training_reduces_loss():
    eps = _toy_episodes()
    g1 = GRUBaseline(hidden=16, epochs=1, seed=0).fit(eps)
    g2 = GRUBaseline(hidden=16, epochs=120, seed=0).fit(eps)
    assert g2.final_train_loss < g1.final_train_loss * 0.5


def test_gru_predictions_shape_and_finite():
    eps = _toy_episodes()
    g = GRUBaseline(hidden=16, epochs=5, seed=0).fit(eps)
    preds = g.predict_episodes(eps)
    assert len(preds) == len(eps)
    for P, Y in zip(preds, eps):
        assert P.shape == Y.shape
        assert np.isnan(P[0])
        assert np.isfinite(P[1:]).all()


def test_gru_same_seed_bitwise_identical():
    eps = _toy_episodes()
    a = GRUBaseline(hidden=16, epochs=15, seed=7).fit(eps).predict_episodes(eps)
    b = GRUBaseline(hidden=16, epochs=15, seed=7).fit(eps).predict_episodes(eps)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))


def test_gru_different_seed_gives_different_predictions():
    eps = _toy_episodes()
    a = GRUBaseline(hidden=16, epochs=15, seed=7).fit(eps).predict_episodes(eps)
    b = GRUBaseline(hidden=16, epochs=15, seed=8).fit(eps).predict_episodes(eps)
    assert not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))


def test_episode_nmse_exact_value():
    Y = [np.array([[0.0], [1.0], [1.0], [1.0]])]
    P = [np.array([[np.nan], [0.9], [1.0], [1.1]])]
    nmse, per = episode_nmse(P, Y, start=1, noise_std=0.1)
    expected = ((0.01 + 0.0 + 0.01) / 3) / 0.01
    assert np.isclose(nmse, expected)


def test_episode_nmse_rejects_nan_predictions():
    Y = [np.array([[0.0], [1.0], [1.0]])]
    P = [np.array([[np.nan], [np.nan], [1.0]])]
    with pytest.raises(ValueError):
        episode_nmse(P, Y, start=1, noise_std=0.1)