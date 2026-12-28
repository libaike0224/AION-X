"""系统测试：隐藏参数泄漏检查。

学习器可见的只有两样东西：
1. Observation（t / step / y / observed_dims）
2. public_spec()（固定字段的规格字典）

任何隐藏参数（omega/gamma/sigma/rho/beta 等）、真实状态 x、事件日志、审计轨迹
都不允许出现在这两者和 LearnerView 的公开接口里。
"""
import json

import numpy as np
import pytest

from aionx.envs.generator import EnvGenerator
from aionx.envs.learner_view import LearnerView

ALLOWED_OBS_FIELDS = {"t", "step", "y", "observed_dims"}
ALLOWED_SPEC_KEYS = {
    "state_dim", "observation_dim", "observed_dims", "dt",
    "action_dim", "control_enabled", "integrator", "noise_std", "max_steps",
}


@pytest.mark.parametrize("family", ["oscillator", "lorenz", "pendulum"])
def test_observation_schema_has_no_hidden_fields(family):
    inst = EnvGenerator(9).make(family, seed=21, noise_std=0.05)
    view = LearnerView(inst.env)
    obs = view.reset()
    assert set(obs.__dataclass_fields__.keys()) == ALLOWED_OBS_FIELDS
    assert len(obs.y) == len(obs.observed_dims) == view.public_spec()["observation_dim"]
    for _ in range(20):
        res = view.step()
        assert set(res.__dataclass_fields__.keys()) == {"observation", "terminated"}
        assert set(res.observation.__dataclass_fields__.keys()) == ALLOWED_OBS_FIELDS
        assert len(res.observation.y) == len(obs.observed_dims)


@pytest.mark.parametrize("family", ["oscillator", "lorenz", "pendulum"])
def test_public_spec_has_exact_key_set(family):
    inst = EnvGenerator(9).make(family, seed=21)
    spec = inst.env.public_spec()
    assert set(spec.keys()) == ALLOWED_SPEC_KEYS
    # 任何隐藏参数名都不应出现在序列化文本里
    text = json.dumps(spec).lower()
    for pname in ("omega", "gamma", "sigma", "rho", "beta", "g_over_l", "damping", "params"):
        assert pname not in text


def test_public_spec_does_not_contain_hidden_values():
    for family in ("oscillator", "lorenz", "pendulum"):
        inst = EnvGenerator(9).make(family, seed=21)
        text = json.dumps(inst.env.public_spec())
        for p in list(inst.meta["params"]) + list(inst.meta["x0"]):
            # 隐藏值不应以任何数值形式出现在规格里
            for fmt in (repr(float(p)), f"{p:.4f}", f"{p:.6f}"):
                assert fmt not in text, f"{family}: hidden value {p} leaked into public_spec"


def test_observation_only_contains_observed_dims():
    inst = EnvGenerator(9).make("oscillator", seed=21, noise_std=0.0)
    env = inst.env
    obs = env.reset()
    x = env.hidden_state
    assert obs.observed_dims == (0,)
    assert np.array_equal(obs.y, x[[0]])          # 只含 dim 0，不含速度 dim 1
    r = env.step()
    x1 = env.audit_trace()[-1]["x"]
    assert np.array_equal(r.observation.y, x1[[0]])   # 逐步核对：观测=真实状态第 0 维
    assert r.observation.y.shape == (1,)              # 长度 1，不可能包含第 2 个状态分量


def test_learner_view_exposes_only_interaction_api():
    inst = EnvGenerator(9).make("oscillator", seed=21)
    view = LearnerView(inst.env)
    assert not hasattr(view, "__dict__")            # __slots__：无实例字典
    for attr in ("_params", "_x", "meta", "events", "audit_trace",
                 "hidden_state", "active_params", "action_log", "env"):
        assert not hasattr(view, attr), f"LearnerView leaked attribute: {attr}"
    spec = view.public_spec()
    assert set(spec.keys()) == ALLOWED_SPEC_KEYS
    # 修改返回的 spec 副本不影响环境
    spec["dt"] = -1.0
    assert view.public_spec()["dt"] > 0


def test_hidden_params_actually_affect_observations():
    """隐藏参数不是摆设：同初值同噪声种子，换参数后观测轨迹必须不同。"""
    a = EnvGenerator(9).make("oscillator", seed=21, noise_std=0.0)
    b = EnvGenerator(9).make("oscillator", seed=21, noise_std=0.0)
    # 手动篡改 b 的隐藏参数（环境侧），学习器只能通过观测间接感受差异
    from aionx.envs.env import DynamicalEnv
    b.env = DynamicalEnv("oscillator", np.array([1.9, 0.25]),
                         np.array(b.meta["x0"]), noise_std=0.0,
                         seed=b.meta["noise_seed"])
    a.env.reset(); b.env.reset()
    ya, yb = [], []
    for _ in range(200):
        ya.append(a.env.step().observation.y[0])
        yb.append(b.env.step().observation.y[0])
    assert not np.allclose(ya, yb)