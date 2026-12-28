"""系统测试：环境切换（此前中断的修复点，覆盖时间触发 / 阈值触发 / 边界情况）。"""
import numpy as np
import pytest

from aionx.envs.env import DynamicalEnv
from aionx.envs.generator import EnvGenerator
from aionx.envs.integrators import rk4_step
from aionx.envs.switching import SwitchRule


# ---------------------------------------------------------------- 时间触发
def test_time_switch_fires_at_exact_step():
    inst = EnvGenerator(5).make_switching(seed=11, kind="time", switch_step=100, max_steps=300)
    env = inst.env
    env.reset()
    assert env.active_system_name == "oscillator"
    assert np.allclose(env.active_params, inst.meta["params"])

    for k in range(1, 101):
        env.step()
        if k < 100:
            assert len(env.events) == 0
            assert np.allclose(env.active_params, inst.meta["params"])
    assert len(env.events) == 1
    ev = env.events[0]
    assert ev["step"] == 100
    assert ev["type"] == "switch"
    assert ev["trigger"] == "time"
    assert ev["to_params"] == pytest.approx(inst.meta["switch_to_params"])
    assert env.active_params == pytest.approx(inst.meta["switch_to_params"])

    # 触发后不会重复记录
    for _ in range(200):
        env.step()
    assert len(env.events) == 1


def test_switch_keeps_state_continuous_and_dynamics_correct():
    inst = EnvGenerator(5).make_switching(seed=11, kind="time", switch_step=100, max_steps=300)
    env = inst.env
    env.reset()
    for _ in range(101):
        env.step()
    trace = env.audit_trace()
    x_before = trace[99]["x"]      # 第 99 步后
    x_at = trace[100]["x"]         # 第 100 步（切换步）
    x_after = trace[101]["x"]      # 第 101 步

    # 状态连续：切换步的增量与单步量级一致，没有发生跳变/重置
    step_size = np.linalg.norm(x_at - x_before)
    assert step_size < 0.2
    # 切换后的下一步必须按新参数推进（与手工 RK4 一致）
    params_b = np.array(inst.meta["switch_to_params"])
    B = np.array([0.0, 1.0])
    from aionx.envs.systems import LinearOscillator
    expected = rk4_step(LinearOscillator.drift, x_at, params_b, 0.0, B, env._dt)
    assert np.array_equal(x_after, expected)


def test_switch_actually_changes_dynamics():
    inst_sw = EnvGenerator(5).make_switching(seed=11, kind="time", switch_step=100, max_steps=300)
    # 对照：完全相同的初值/参数/噪声种子，但不带切换规则
    inst_no = DynamicalEnv(
        "oscillator", np.array(inst_sw.meta["params"]), np.array(inst_sw.meta["x0"]),
        noise_std=0.05, seed=inst_sw.meta["noise_seed"], max_steps=300,
    )
    a, b = inst_sw.env, inst_no
    a.reset(); b.reset()
    for _ in range(200):
        a.step(); b.step()
    # 前 99 步一致（切换尚未发生），之后必须分叉
    ta, tb = a.audit_trace(), b.audit_trace()
    assert np.array_equal(ta[99]["x"], tb[99]["x"])
    assert not np.allclose(ta[200]["x"], tb[200]["x"])


# ---------------------------------------------------------------- 阈值触发
def test_threshold_switch_fires_at_first_crossing():
    inst = EnvGenerator(5).make_switching(seed=13, kind="threshold", max_steps=800)
    expected = inst.meta["expected_switch_step"]
    assert expected is not None and 1 <= expected <= 800
    env = inst.env
    env.reset()
    for k in range(1, expected + 1):
        env.step()
        if k < expected:
            assert len(env.events) == 0, f"unexpected early switch at step {k}"
    assert len(env.events) == 1
    assert env.events[0]["step"] == expected
    assert env.events[0]["trigger"] == "threshold"
    assert env.active_params == pytest.approx(inst.meta["switch_to_params"])
    for _ in range(50):
        env.step()
    assert len(env.events) == 1


def test_threshold_switch_not_fired_when_never_crossed():
    rule = SwitchRule(kind="threshold", target_system="oscillator",
                      target_params=(1.0, 0.1), dim=0, threshold=1e9, direction="above")
    env = DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.5, 0.1]),
                       noise_std=0.0, seed=1, schedule=[rule], max_steps=200)
    env.reset()
    for _ in range(200):
        env.step()
    assert env.events == []
    assert env.active_params == pytest.approx([1.3, 0.15])


def test_threshold_switch_determinism():
    a = EnvGenerator(5).make_switching(seed=13, kind="threshold", max_steps=800)
    b = EnvGenerator(5).make_switching(seed=13, kind="threshold", max_steps=800)
    assert a.meta["expected_switch_step"] == b.meta["expected_switch_step"]
    a.env.reset(); b.env.reset()
    for _ in range(400):
        a.env.step(); b.env.step()
    assert a.env.events == b.env.events


# ---------------------------------------------------------------- 边界情况
def test_switch_dimension_mismatch_raises():
    rule = SwitchRule(kind="time", target_system="lorenz",
                      target_params=(10.0, 28.0, 8.0 / 3.0), at_step=10)
    with pytest.raises(ValueError):
        DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.5, 0.1]),
                     schedule=[rule], max_steps=100)


def test_switch_to_pendulum_same_dim_works():
    # 同维不同家族之间切换也应当可用
    rule = SwitchRule(kind="time", target_system="pendulum",
                      target_params=(2.5, 0.1), at_step=50)
    env = DynamicalEnv("oscillator", np.array([1.3, 0.15]), np.array([0.5, 0.1]),
                       noise_std=0.0, seed=1, schedule=[rule], max_steps=100)
    env.reset()
    for _ in range(60):
        env.step()
    assert env.active_system_name == "pendulum"
    assert len(env.events) == 1 and env.events[0]["step"] == 50


def test_time_switch_requires_positive_step():
    with pytest.raises(ValueError):
        SwitchRule(kind="time", target_system="oscillator", target_params=(1.0, 0.1), at_step=0)
    with pytest.raises(ValueError):
        EnvGenerator(5).make_switching(seed=11, kind="time", switch_step=100, max_steps=100)