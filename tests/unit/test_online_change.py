"""AX-MATH-00.11 单元测试：OCD-0.1 在线切换检测器（EWMA 双侧对数比值）。"""
import inspect

import numpy as np
import pytest

from aionx.envs.switching_confounded import D, LAGS, sample_phase_passive
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.online_change import (ALPHA, LOG_THRESHOLD, EWMAChangeDetector,
                                            one_step_losses)


def test_one_step_losses_shape_and_values():
    eps = sample_phase_passive(0, 2, 60, 0.1, seed=7)
    L = EBCELearner(D, lags=LAGS)
    L.fit(eps)
    l = one_step_losses(L, eps[0])
    assert l.shape == (60,)          # T+1 个时间点 → 60 个一步预测损失
    assert np.all(np.isfinite(l)) and np.all(l >= 0.0)
    assert l.mean() > 0.0
    # 完美预测器的损失为 0（用恒等线性模型构造确定性数据来验证）
    L2 = EBCELearner(1, lags=(1,))
    L2.S[:] = True
    L2.W[0, 0, 0] = 1.0
    L2.b[:] = 0.0
    const = np.ones((11, 1)) * 3.0
    assert np.allclose(one_step_losses(L2, const), 0.0)


def test_ewma_smoothing_exact_and_calibration():
    det = EWMAChangeDetector(alpha=0.2, log_threshold=0.5)
    with pytest.raises(RuntimeError):
        det.step(1.0)                                   # 未校准不能 step
    with pytest.raises(ValueError):
        det.calibrate([])
    s0 = det.calibrate([1.0, 3.0])                      # s0 = 均值 2.0
    assert s0 == 2.0 and det.armed is True
    # 一步步核对 EWMA：s1 = 0.8*2 + 0.2*1 = 1.8；s2 = 0.8*1.8 + 0.2*1.5 = 1.74
    assert det.step(1.0) is False
    assert np.isclose(det.s, 1.8)
    assert det.step(1.5) is False
    assert np.isclose(det.s, 1.74)
    assert abs(det.last_z) < 0.5


def test_detector_is_two_sided_and_disarms_after_alarm():
    # 下降型切换（P1→P2 那种：误差骤降）必须能触发
    det_drop = EWMAChangeDetector(alpha=0.5, log_threshold=0.8)
    det_drop.calibrate([1.0, 1.0])
    hits = []
    for _ in range(20):
        hit = det_drop.step(0.01)
        hits.append(hit)
        if hit:
            break
    assert hits[-1] is True and len(hits) >= 2
    assert det_drop.last_z < -0.8
    # 检测到后自动解除武装：再 step 会报错，重新 calibrate 才能继续
    with pytest.raises(RuntimeError):
        det_drop.step(0.01)
    det_drop.calibrate([0.01, 0.01])
    assert det_drop.armed is True and det_drop.step(0.01) is False
    # 上升型切换同样能触发
    det_rise = EWMAChangeDetector(alpha=0.5, log_threshold=0.8)
    det_rise.calibrate([0.01, 0.01])
    hits2 = []
    for _ in range(20):
        hit = det_rise.step(1.0)
        hits2.append(hit)
        if hit:
            break
    assert hits2[-1] is True and det_rise.last_z > 0.8
    # 阈值确实生效：同样序列把阈值调到 10 就不触发
    det_hi = EWMAChangeDetector(alpha=0.5, log_threshold=10.0)
    det_hi.calibrate([0.01, 0.01])
    assert not any(det_hi.step(1.0) for _ in range(20))


def test_detector_constants_and_signature():
    assert ALPHA == 0.02 and LOG_THRESHOLD == 0.8
    p = set(inspect.signature(EWMAChangeDetector.__init__).parameters)
    assert p == {"self", "alpha", "log_threshold", "eps"}
    q = set(inspect.signature(EWMAChangeDetector.calibrate).parameters)
    assert q == {"self", "baseline_losses"}
    r = set(inspect.signature(one_step_losses).parameters)
    assert r == {"learner", "episode"}
    for bad in ("A1", "S_true", "truth", "phase", "rho"):
        assert bad not in p and bad not in r