"""系统测试：RGC-0.1 端到端链路（观测回合 → 联合更新 → 一步预测 NMSE）。"""
import numpy as np
import pytest

from aionx.baselines import Persistence, make_benchmark_system, sample_episodes
from aionx.baselines.metrics import episode_nmse
from aionx.primitives import RelationalGraphModel

NOISE = 0.01
START = 16


@pytest.fixture(scope="module")
def osc():
    si = make_benchmark_system("oscillator", 101, noise_std=NOISE, dt=0.05)
    tr, _ = sample_episodes("oscillator", si["params"], 24, 300, NOISE, 0.05, 101 + 999)
    va, _ = sample_episodes("oscillator", si["params"], 8, 300, NOISE, 0.05, 101 + 1499)
    te, _ = sample_episodes("oscillator", si["params"], 8, 300, NOISE, 0.05, 101 + 1999)
    return tr, va, te


def test_val_and_test_episodes_disjoint(osc):
    tr, va, te = osc
    assert not np.array_equal(va[0], te[0])
    assert va[0].shape == te[0].shape == (301, 1)


def test_rgc_joint_end_to_end_beats_persistence(osc):
    tr, va, te = osc
    m = RelationalGraphModel(hidden=16, seed=0, init_density=0.25, lr=5e-3)
    m.fit_joint(tr, va, rounds=6, epochs_per_round=30, prune_k=4, grow_k=4)
    nmse, _ = episode_nmse(m.predict_episodes(te), te, START, NOISE)
    nmse_p, _ = episode_nmse(Persistence().fit(tr).predict_episodes(te), te, START, NOISE)
    assert np.isfinite(nmse)
    assert nmse < nmse_p * 0.8            # 6*30 epoch 的小模型应明显好于 persistence
    assert len(m.edit_log) > 0            # 联合更新确实跑过编辑提案


def test_rgc_joint_training_reduces_train_loss(osc):
    tr, va, _ = osc
    m1 = RelationalGraphModel(hidden=16, seed=0, init_density=0.25, lr=5e-3)
    m1.fit_frozen(tr, epochs=2)
    m2 = RelationalGraphModel(hidden=16, seed=0, init_density=0.25, lr=5e-3)
    m2.fit_frozen(tr, epochs=120)
    assert m2.final_train_loss < m1.final_train_loss * 0.5


def test_rgc_joint_same_seed_bitwise_identical_on_env_data(osc):
    tr, va, te = osc
    kw = dict(rounds=3, epochs_per_round=15, prune_k=4, grow_k=4)
    a = RelationalGraphModel(hidden=16, seed=0, init_density=0.25, lr=5e-3).fit_joint(tr, va, **kw)
    b = RelationalGraphModel(hidden=16, seed=0, init_density=0.25, lr=5e-3).fit_joint(tr, va, **kw)
    pa, pb = a.predict_episodes(te), b.predict_episodes(te)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(pa, pb))
    assert a.edit_log == b.edit_log
    assert a._init_mask_sha == b._init_mask_sha