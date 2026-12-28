"""系统测试：动作序列回放（干预可复现）。"""
import numpy as np

from aionx.envs.generator import EnvGenerator


def _run(inst, actions):
    env = inst.env
    obs = env.reset()
    xs = [env.hidden_state.copy()]
    ys = [obs.y.copy()]
    for act in actions:
        res = env.step(act)
        xs.append(env.hidden_state.copy())
        ys.append(res.observation.y.copy())
    return np.stack(xs), np.stack(ys)


def _make_actions(n, seed=0):
    rng = np.random.default_rng(seed)
    actions = []
    for i in range(n):
        if i % 5 == 0:
            actions.append({"u": float(rng.uniform(-0.5, 0.5))})
        elif i % 17 == 0:
            actions.append({"do": {0: float(rng.uniform(-0.5, 0.5))}})
        else:
            actions.append(None)
    return actions


def test_replay_with_actions_is_identical():
    actions = _make_actions(400)
    a = EnvGenerator(3).make("oscillator", seed=21)
    xs1, ys1 = _run(a, actions)
    b = EnvGenerator(3).make("oscillator", seed=21)
    xs2, ys2 = _run(b, actions)
    assert np.array_equal(xs1, xs2)
    assert np.array_equal(ys1, ys2)
    assert a.env.action_log == b.env.action_log


def test_replay_with_actions_on_lorenz_is_identical():
    actions = _make_actions(300, seed=5)
    a = EnvGenerator(3).make("lorenz", seed=4)
    xs1, ys1 = _run(a, actions)
    b = EnvGenerator(3).make("lorenz", seed=4)
    xs2, ys2 = _run(b, actions)
    assert np.array_equal(xs1, xs2)
    assert np.array_equal(ys1, ys2)


def test_different_actions_produce_different_trajectory():
    actions = _make_actions(100)
    alt = [None] * len(actions)
    a = EnvGenerator(3).make("oscillator", seed=21)
    xs1, _ = _run(a, actions)
    b = EnvGenerator(3).make("oscillator", seed=21)
    xs2, _ = _run(b, alt)
    assert not np.array_equal(xs1, xs2)