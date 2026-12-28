"""系统测试：随机种子可重复性。"""
import numpy as np
import pytest

from aionx.envs.generator import EnvGenerator


def _rollout(inst, steps):
    env = inst.env
    obs = env.reset()
    ys = [obs.y.copy()]
    for _ in range(steps):
        ys.append(env.step().observation.y.copy())
    return np.stack(ys)


@pytest.mark.parametrize("family", ["oscillator", "lorenz", "pendulum"])
def test_same_seed_gives_bitwise_identical_trajectory(family):
    a = EnvGenerator(42).make(family, seed=7, noise_std=0.05)
    b = EnvGenerator(42).make(family, seed=7, noise_std=0.05)
    assert np.array_equal(_rollout(a, 300), _rollout(b, 300))


def test_different_seed_gives_different_trajectory():
    a = EnvGenerator(42).make("oscillator", seed=7)
    b = EnvGenerator(42).make("oscillator", seed=8)
    assert not np.array_equal(_rollout(a, 50), _rollout(b, 50))


def test_reset_restores_identical_episode():
    inst = EnvGenerator(1).make("oscillator", seed=3)
    r1 = _rollout(inst, 100)
    inst.env.reset()
    r2 = _rollout(inst, 100)
    assert np.array_equal(r1, r2)


def test_master_seed_controls_default_generation():
    a = EnvGenerator(123).make("oscillator")
    b = EnvGenerator(123).make("oscillator")
    c = EnvGenerator(124).make("oscillator")
    assert np.allclose(a.meta["params"], b.meta["params"])
    assert not np.allclose(a.meta["params"], c.meta["params"])


def test_switching_env_reproducible():
    a = EnvGenerator(5).make_switching(seed=11, kind="time", switch_step=100)
    b = EnvGenerator(5).make_switching(seed=11, kind="time", switch_step=100)
    assert np.array_equal(_rollout(a, 300), _rollout(b, 300))
    assert a.env.events == b.env.events

    c = EnvGenerator(5).make_switching(seed=13, kind="threshold")
    d = EnvGenerator(5).make_switching(seed=13, kind="threshold")
    assert np.array_equal(_rollout(c, 400), _rollout(d, 400))
    assert c.env.events == d.env.events


def test_env_instance_meta_is_not_shared():
    a = EnvGenerator(9).make("oscillator", seed=1)
    b = EnvGenerator(9).make("oscillator", seed=2)
    assert a.meta["params"] != b.meta["params"]
    # 修改一个实例的 meta 不影响另一个
    a.meta["params"][0] = -1.0
    assert b.meta["params"][0] != -1.0