"""单元测试：干预接口（控制输入 u / do-干预）。"""
import numpy as np
import pytest

from aionx.envs.env import DynamicalEnv


def test_constant_control_reaches_expected_steady_state():
    # 阻尼振子 dv = -omega^2 x - 2 gamma v + u 的稳态： x* = u / omega^2
    omega, gamma = 1.2, 0.3
    env = DynamicalEnv("oscillator", np.array([omega, gamma]), np.array([0.0, 0.0]),
                       noise_std=0.0, seed=1)
    env.reset()
    u = 0.5
    for _ in range(4000):
        env.step({"u": u})
    x = env.hidden_state
    assert abs(x[0] - u / omega ** 2) < 2e-3
    assert abs(x[1]) < 2e-2


def test_do_intervention_sets_state_component():
    env = DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.0, 0.0]),
                       noise_std=0.0, seed=1)
    env.reset()
    env.step({"do": {0: 0.75}})
    assert env.hidden_state[0] == pytest.approx(0.75)


def test_do_intervention_does_not_change_hidden_params():
    env = DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.0, 0.0]),
                       noise_std=0.0, seed=1)
    env.reset()
    before = env.active_params.copy()
    env.step({"do": {0: 0.75}})
    assert np.array_equal(env.active_params, before)


def test_action_log_records_interventions():
    env = DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.0, 0.0]),
                       noise_std=0.0, seed=1)
    env.reset()
    env.step()
    env.step({"u": 0.1})
    env.step({"do": {0: 0.2}})
    log = env.action_log
    assert len(log) == 2
    assert log[0]["step"] == 2 and log[0]["u"] == pytest.approx(0.1)
    assert log[1]["step"] == 3 and log[1]["do"] == {0: 0.2}


def test_invalid_action_raises():
    env = DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.0, 0.0]), seed=1)
    env.reset()
    with pytest.raises(ValueError):
        env.step({"foo": 1.0})
    with pytest.raises(ValueError):
        env.step({"do": {5: 1.0}})
    with pytest.raises(ValueError):
        env.step({"u": np.array([1.0, 2.0])})