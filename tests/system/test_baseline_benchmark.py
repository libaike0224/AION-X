"""系统测试：基线评测链路（噪声地板、非平凡性、线性系统可学、只用观测）。"""
import numpy as np
import pytest

from aionx.baselines import LinearAR, Persistence, make_benchmark_system, sample_episodes
from aionx.baselines.metrics import episode_nmse, oracle_predictions

NOISE = 0.01
START = 16


@pytest.fixture(scope="module")
def osc():
    si = make_benchmark_system("oscillator", 101, noise_std=NOISE, dt=0.05)
    tr, _ = sample_episodes("oscillator", si["params"], 24, 300, NOISE, 0.05, 101 + 999)
    te, st = sample_episodes("oscillator", si["params"], 8, 300, NOISE, 0.05, 101 + 1999)
    return tr, te, st, si


def test_same_params_different_initial_conditions(osc):
    """训练回合与测试回合必须是同一隐藏系统、不同初值。"""
    tr, te, _, _ = osc
    assert not np.array_equal(tr[0][0], te[0][0])          # 初值不同
    assert not np.array_equal(tr[0], te[0])                # 轨迹不同


def test_oracle_matches_noise_floor(osc):
    _, te, st, _ = osc
    nmse, _ = episode_nmse(oracle_predictions(st, [0]), te, START, NOISE)
    assert 0.85 <= nmse <= 1.15


def test_persistence_far_from_noise_floor(osc):
    tr, te, _, _ = osc
    nmse, _ = episode_nmse(Persistence().fit(tr).predict_episodes(te), te, START, NOISE)
    assert nmse > 1.5


def test_ar_beats_persistence_and_approaches_floor(osc):
    tr, te, _, _ = osc
    nmse_ar, _ = episode_nmse(LinearAR(16).fit(tr).predict_episodes(te), te, START, NOISE)
    nmse_p, _ = episode_nmse(Persistence().fit(tr).predict_episodes(te), te, START, NOISE)
    assert nmse_ar < nmse_p
    assert nmse_ar <= 1.35


def test_baselines_receive_only_ndarray_observations(osc):
    tr, te, _, _ = osc
    for eps in (tr, te):
        for e in eps:
            assert type(e) is np.ndarray                  # 纯数组，不携带环境引用
    # 观测维度与 public_spec 一致
    spec = make_benchmark_system("oscillator", 101, noise_std=NOISE, dt=0.05)
    assert tr[0].shape == (301, 1)
    assert spec["family"] == "oscillator"


def test_episode_shapes_for_lorenz_partial_observability():
    si = make_benchmark_system("lorenz", 103, noise_std=NOISE, dt=0.01)
    tr, st = sample_episodes("lorenz", si["params"], 2, 50, NOISE, 0.01, 103 + 999)
    assert tr[0].shape == (51, 2)        # 只观测 x, y
    assert st[0].shape == (51, 3)        # 真实状态 3 维（仅评价层）