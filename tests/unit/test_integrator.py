"""单元测试：积分器精度、收敛阶与稳定性。"""
import numpy as np
import pytest

from aionx.envs.integrators import rk4_step
from aionx.envs.systems import LinearOscillator, LorenzSystem, Pendulum


def _rollout(cls, x0, params, dt, n_steps, u=0.0):
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(n_steps):
        x = rk4_step(cls.drift, x, params, u, cls.control_matrix, dt)
    return x


def test_rk4_matches_analytic_solution():
    params = np.array([1.3, 0.15])
    x0 = np.array([1.0, 0.3])
    dt, T = 0.01, 5.0
    x = _rollout(LinearOscillator, x0, params, dt, int(round(T / dt)))
    ref = LinearOscillator.analytic(x0, T, params)
    assert np.linalg.norm(x - ref) < 1e-6


def test_rk4_is_fourth_order():
    params = np.array([1.3, 0.15])
    x0 = np.array([1.0, 0.3])
    T = 5.0
    ref = LinearOscillator.analytic(x0, T, params)
    errs = []
    for dt in (0.04, 0.02, 0.01):
        x = _rollout(LinearOscillator, x0, params, dt, int(round(T / dt)))
        errs.append(float(np.linalg.norm(x - ref)))
    for i in range(len(errs) - 1):
        assert errs[i] / errs[i + 1] > 8.0      # 理论 16，留出裕量


def test_oscillator_energy_monotonically_decreases():
    params = np.array([1.3, 0.15])
    x = np.array([1.0, 0.3])
    prev = LinearOscillator.energy(x, params)
    for _ in range(2000):
        x = rk4_step(LinearOscillator.drift, x, params, 0.0,
                     LinearOscillator.control_matrix, 0.01)
        e = LinearOscillator.energy(x, params)
        assert e <= prev + 1e-9
        prev = e
    assert prev < LinearOscillator.energy(np.array([1.0, 0.3]), params)


def test_pendulum_energy_conserved_without_damping():
    params = np.array([2.5, 0.0])
    x = np.array([0.8, 0.0])
    e0 = Pendulum.energy(x, params)
    for _ in range(5000):
        x = rk4_step(Pendulum.drift, x, params, 0.0, Pendulum.control_matrix, 0.01)
    assert abs(Pendulum.energy(x, params) - e0) < 1e-6


def test_pendulum_energy_decreases_with_damping():
    params = np.array([2.5, 0.2])
    x = np.array([0.8, 0.0])
    e0 = Pendulum.energy(x, params)
    for _ in range(5000):
        x = rk4_step(Pendulum.drift, x, params, 0.0, Pendulum.control_matrix, 0.01)
    assert Pendulum.energy(x, params) < e0


def test_lorenz_stays_bounded_and_finite():
    params = np.array([10.0, 28.0, 8.0 / 3.0])
    x = np.array([1.0, 1.0, 20.0])
    traj = []
    for _ in range(10000):
        x = rk4_step(LorenzSystem.drift, x, params, 0.0, LorenzSystem.control_matrix, 0.005)
        traj.append(x.copy())
    traj = np.asarray(traj)
    assert np.isfinite(traj).all()
    assert np.abs(traj).max() < 100.0


def test_rk4_step_does_not_mutate_input():
    x = np.array([1.0, 0.3])
    x_before = x.copy()
    _ = rk4_step(LinearOscillator.drift, x, np.array([1.3, 0.15]), 0.0,
                 LinearOscillator.control_matrix, 0.01)
    assert np.array_equal(x, x_before)