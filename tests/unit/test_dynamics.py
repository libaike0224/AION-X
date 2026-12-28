"""单元测试：动力系统基本性质。"""
import numpy as np
import pytest

from aionx.envs.env import DynamicalEnv
from aionx.envs.systems import SYSTEMS, LinearOscillator, LorenzSystem, Pendulum


def test_oscillator_origin_is_equilibrium():
    params = np.array([1.3, 0.15])
    x = np.zeros(2)
    for _ in range(100):
        x = x + 0.01 * LinearOscillator.drift(x, params)
    assert np.allclose(x, 0.0)


def test_lorenz_origin_is_equilibrium():
    params = np.array([10.0, 28.0, 8.0 / 3.0])
    assert np.allclose(LorenzSystem.drift(np.zeros(3), params), 0.0)


def test_pendulum_origin_is_equilibrium():
    params = np.array([2.5, 0.1])
    assert np.allclose(Pendulum.drift(np.zeros(2), params), 0.0, atol=1e-15)


def test_system_registry_complete():
    assert set(SYSTEMS) == {"oscillator", "lorenz", "pendulum"}
    for name, cls in SYSTEMS.items():
        assert cls.state_dim == len(cls.x0_bounds)
        assert len(cls.param_names) == len(cls.param_bounds)
        assert cls.control_matrix.shape == (cls.state_dim,)
        assert len(cls.default_observed_dims) <= cls.state_dim


@pytest.mark.parametrize("family", ["oscillator", "lorenz", "pendulum"])
def test_env_rollout_all_families_finite(family):
    sys = SYSTEMS[family]
    params = np.array([0.5 * (lo + hi) for lo, hi in sys.param_bounds])
    x0 = np.array([0.5 * (lo + hi) for lo, hi in sys.x0_bounds])
    env = DynamicalEnv(family, params, x0, seed=1)
    env.reset()
    for _ in range(500):
        r = env.step()
        assert np.isfinite(r.observation.y).all()