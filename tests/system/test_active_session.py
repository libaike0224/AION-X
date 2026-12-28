"""系统测试：AX-MATH-00.4 主动实验会话（只通过 LearnerView 交互）。"""
import numpy as np

from aionx.active import ActiveExperimenter, HypothesisGrid, run_session
from aionx.envs.env import DynamicalEnv
from aionx.envs.learner_view import LearnerView

DT = 0.2
NOISE = 0.02
X0 = np.array([0.15, 0.0])
TRUTH = (1.4, 0.15)
SEED = 1000


def _make_env(theta=TRUTH, seed=SEED):
    return DynamicalEnv("oscillator", theta, X0, dt=DT, noise_std=NOISE,
                        observe_dims=(0, 1), seed=seed)


def _session(strategy, steps=30, seed=SEED, theta=TRUTH):
    env = _make_env(theta, seed)
    view = LearnerView(env)
    hyp = HypothesisGrid(DT)
    exp = ActiveExperimenter(hyp, NOISE)
    rng = np.random.default_rng(seed + 7)
    hist = run_session(view, exp, steps, strategy=strategy, rng=rng)
    return hyp, exp, hist


def test_learner_view_has_no_hidden_access():
    env = _make_env()
    view = LearnerView(env)
    assert not hasattr(view, "audit_trace")
    assert not hasattr(view, "active_params")
    assert not hasattr(view, "hidden_state")
    spec = view.public_spec()
    assert "params" not in spec and "x0" not in spec
    assert spec["observation_dim"] == 2


def test_passive_session_uses_no_intervention():
    hyp, exp, hist = _session("passive", steps=10)
    assert all(a is None for a in hist["actions"])
    assert hist["posteriors"].shape == (10, hyp.n)
    assert np.allclose(hist["posteriors"].sum(axis=1), 1.0)


def test_active_identifies_truth_within_30_steps():
    hyp, exp, hist = _session("active", steps=30)
    k = hyp.index_of(TRUTH)
    assert exp.map_index() == k
    assert exp.posterior()[k] >= 0.95
    assert sum(a is not None for a in hist["actions"]) > 0      # 主动确实在干预


def test_passive_does_not_identify_within_30_steps():
    hyp, exp, hist = _session("passive", steps=30)
    k = hyp.index_of(TRUTH)
    assert exp.posterior()[k] < 0.5
    assert exp.map_index() != k


def test_active_session_is_deterministic():
    _, exp1, h1 = _session("active", steps=15)
    _, exp2, h2 = _session("active", steps=15)
    assert h1["actions"] == h2["actions"]
    assert np.array_equal(h1["posteriors"], h2["posteriors"])
    assert np.array_equal(exp1.logw, exp2.logw)


def test_random_session_reproducible_and_uses_seed():
    _, _, h1 = _session("random", steps=15, seed=SEED)
    _, _, h2 = _session("random", steps=15, seed=SEED)
    _, _, h3 = _session("random", steps=15, seed=SEED + 1)
    assert h1["actions"] == h2["actions"]
    assert h1["actions"] != h3["actions"]

def test_always_probe_is_constant_fixed_action():
    hyp, exp, hist = _session("always_probe", steps=8)
    assert all(a == [0, -1.0] for a in hist["actions"])


def test_fixed_cycle_pm_alternates():
    hyp, exp, hist = _session("fixed_cycle_pm", steps=8)
    vals = [a[1] for a in hist["actions"]]
    assert vals == [-1.0, 1.0] * 4


def test_unknown_strategy_raises():
    env = _make_env()
    view = LearnerView(env)
    hyp = HypothesisGrid(DT)
    exp = ActiveExperimenter(hyp, NOISE)
    try:
        run_session(view, exp, 3, strategy="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
