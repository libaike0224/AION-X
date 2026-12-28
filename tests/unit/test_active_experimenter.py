"""单元测试：AX-MATH-00.4 候选规律集与主动实验机制。"""
import numpy as np
import pytest

from aionx.active import ActiveExperimenter, HypothesisGrid, action_space
from aionx.envs.integrators import rk4_step
from aionx.envs.systems import SYSTEMS

SYS = SYSTEMS["oscillator"]
DT = 0.2
NOISE = 0.02


def test_hypothesis_grid_shape_and_index():
    hyp = HypothesisGrid(DT)
    assert hyp.n == 13 * 11 == 143
    assert hyp.index_of((1.4, 0.15)) >= 0
    assert hyp.index_of((1.4, 0.15)) == hyp.index_of([1.4, 0.15])
    assert hyp.index_of((0.0, 0.0)) == -1


def test_predict_all_matches_rk4_and_do_override():
    hyp = HypothesisGrid(DT)
    y = np.array([0.3, -0.2])
    P = hyp.predict_all(y, None)
    for i in (0, 50, hyp.n - 1):
        ref = rk4_step(SYS.drift, y, hyp.grid[i], 0.0, SYS.control_matrix, DT)
        assert np.allclose(P[i], ref, atol=0, rtol=0)
    P_do = hyp.predict_all(y, (0, 1.0))
    assert np.allclose(P_do[:, 0], 1.0)             # do 覆盖第 0 维
    assert np.allclose(P_do[:, 1], P[:, 1])          # 速度维预测不变（按 env.step 语义）


def test_loglik_and_posterior_concentrate_on_matching_candidate():
    hyp = HypothesisGrid(DT)
    y = np.array([0.5, 0.1])
    k = hyp.index_of((1.7, 0.20))
    y_next = hyp.predict_all(y, None)[k]             # 无噪声恰好是候选 k 的预测
    inc = hyp.loglik_increment(y, None, y_next, NOISE)
    assert inc[k] == pytest.approx(0.0)
    assert int(np.argmax(inc)) == k
    w = hyp.posterior(inc)
    assert w.sum() == pytest.approx(1.0)
    assert hyp.map_index(inc) == k
    assert w[k] == pytest.approx(w.max())
    assert w[k] > 5.0 / hyp.n                        # 单次观测后质量高于均匀先验
    logw = np.zeros(hyp.n)
    prev = 1.0 / hyp.n
    for _ in range(5):                               # 重复同一观测：质量单调增长
        logw = logw + inc
        cur = hyp.posterior(logw)[k]
        assert cur > prev
        prev = cur
    assert hyp.map_index(logw) == k


def test_posterior_concentrates_with_do_action():
    hyp = HypothesisGrid(DT)
    y = np.array([0.2, 0.0])
    act = (0, 1.0)
    k = hyp.index_of((1.4, 0.15))
    y_next = hyp.predict_all(y, act)[k]
    inc = hyp.loglik_increment(y, act, y_next, NOISE)
    w = hyp.posterior(inc)
    assert hyp.map_index(inc) == k
    assert w[k] == pytest.approx(w.max())
    logw = np.zeros(hyp.n)
    prev = 1.0 / hyp.n
    for _ in range(5):
        logw = logw + inc
        cur = hyp.posterior(logw)[k]
        assert cur > prev
        prev = cur
    assert hyp.map_index(logw) == k


def test_action_space_contents():
    acts = action_space()
    assert acts[0] is None
    assert len(acts) == 6
    assert acts[1] == (0, -1.0) and acts[-1] == (0, 1.0)


def test_choose_action_probes_when_posterior_uniform():
    hyp = HypothesisGrid(DT)
    exp = ActiveExperimenter(hyp, NOISE)
    act = exp.choose_action(np.array([0.15, 0.0]))
    assert act is not None
    assert act[0] == 0 and abs(act[1]) == 1.0        # 不确定时把状态推到最大振幅


def test_choose_action_noop_when_posterior_is_delta():
    hyp = HypothesisGrid(DT)
    exp = ActiveExperimenter(hyp, NOISE)
    exp.logw[:] = -1e9
    exp.logw[hyp.index_of((1.4, 0.15))] = 0.0        # 后验坍缩为一个候选 → 无方差可减
    act = exp.choose_action(np.array([0.15, 0.0]))
    assert act is None                               # 全打平 → 取动作集靠前的 noop


def test_observe_updates_logw_and_map():
    hyp = HypothesisGrid(DT)
    exp = ActiveExperimenter(hyp, NOISE)
    y = np.array([0.15, 0.0])
    k = hyp.index_of((1.1, 0.10))
    y_next = hyp.predict_all(y, None)[k]
    exp.observe(y, None, y_next)
    assert exp.map_index() == k
    assert exp.posterior()[k] == pytest.approx(exp.posterior().max())
    assert exp.posterior()[k] > 1.0 / hyp.n
    assert not np.allclose(exp.logw, 0.0)