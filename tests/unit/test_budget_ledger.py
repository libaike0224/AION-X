"""AX-MATH-00.9 单元测试：数据预算账本（步数计数 / BudgetLedger / 嵌套采样核对 / 签名）。"""
import inspect

import numpy as np

from aionx.envs.sparse_confounded import build_graph_H8, sample_confounded_episodes
from aionx.primitives.budget_ledger import (BudgetLedger, count_steps, episode_steps,
                                            nested_prefix_equal)


def test_episode_steps_and_count_steps():
    e201 = np.zeros((201, 8))
    e11 = np.zeros((11, 8))
    e1 = np.zeros((1, 8))
    assert episode_steps(e201) == 200
    assert episode_steps(e11) == 10
    assert episode_steps(e1) == 0
    # 混合长度的回合：总步数逐回合累加，不是第一条 × 条数
    assert count_steps([e201, e201, e11]) == 200 + 200 + 10
    assert count_steps([]) == 0


def test_ledger_records_steps_and_arms_at():
    led = BudgetLedger()
    assert led.add("A", [np.zeros((201, 8))] * 16) == 3200
    assert led.add("B", [np.zeros((201, 8))] * 24) == 4800
    assert led.add("C", [np.zeros((201, 8))] * 24) == 4800
    assert led.steps("A") == 3200
    assert led.n_episodes("B") == 24
    assert led.arms_at(4800) == ["B", "C"]
    assert led.arms_at(3200) == ["A"]
    assert led.arms_at(3600) == []
    snap = led.snapshot()
    assert snap["steps"]["A"] == 3200 and snap["episodes"]["B"] == 24


def test_ledger_add_same_arm_overwrites():
    led = BudgetLedger()
    e = np.zeros((201, 8))
    led.add("A", [e] * 4)
    led.add("A", [e] * 6)
    assert led.steps("A") == 1200
    assert led.n_episodes("A") == 6
    assert led.arms_at(1200) == ["A"] and led.arms_at(800) == []


def test_nested_prefix_equal_behavior():
    long_eps = [np.full((5, 2), float(k)) for k in range(6)]
    short_eps = long_eps[:4]
    assert nested_prefix_equal(long_eps, short_eps, 4) is True
    diff = [e.copy() for e in short_eps]
    diff[2][0, 0] += 1.0
    assert nested_prefix_equal(long_eps, diff, 4) is False
    assert nested_prefix_equal(long_eps, short_eps, 5) is False   # short 太短
    assert nested_prefix_equal([], short_eps, 1) is False


def test_confounded_sampler_is_nested_in_seed():
    """同一 seed 的长回合序列，其前 n 条与短序列逐位一致（等预算对照共用同一批被动回合）。"""
    A1 = build_graph_H8()
    a16 = sample_confounded_episodes(A1, 16, 50, 0.1, seed=7)
    a24 = sample_confounded_episodes(A1, 24, 50, 0.1, seed=7)
    assert nested_prefix_equal(a24, a16, 16) is True
    assert len(a24) == 24 and a24[16].shape == (51, 8)


def test_budget_ledger_signature():
    assert set(inspect.signature(BudgetLedger.add).parameters) == {"self", "arm", "episodes"}
    assert set(inspect.signature(count_steps).parameters) == {"episodes"}
    assert set(inspect.signature(episode_steps).parameters) == {"ep"}