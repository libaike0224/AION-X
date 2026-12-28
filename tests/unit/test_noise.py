"""单元测试：观测噪声与部分可观测。"""
import numpy as np

from aionx.envs.env import DynamicalEnv
from aionx.envs.systems import LinearOscillator


def _make(noise_std):
    return DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.6, 0.2]),
                        noise_std=noise_std, seed=123)


def test_zero_noise_means_clean_observation():
    env = _make(0.0)
    obs = env.reset()
    x = env.hidden_state
    assert np.array_equal(obs.y, x[[0]])


def test_observation_dim_is_partial():
    env = _make(0.0)
    obs = env.reset()
    assert obs.y.shape == (1,)
    assert obs.observed_dims == (0,)


def test_noise_empirical_std_matches():
    env = _make(0.2)
    env.reset()
    ys = []
    for _ in range(4000):
        ys.append(env.step().observation.y[0])
    ys = np.array(ys)
    # 用一步差分近似噪声尺度：轨迹本身低频，噪声高频
    diffs = np.diff(ys)
    est_sigma = np.std(diffs) / np.sqrt(2.0)
    assert 0.15 < est_sigma < 0.25


def test_noise_is_reproducible():
    a = _make(0.2); a.reset()
    b = _make(0.2); b.reset()
    for _ in range(50):
        assert np.array_equal(a.step().observation.y, b.step().observation.y)