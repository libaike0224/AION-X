"""AX-MATH-00.8 单元测试：带未观测混杂的稀疏一阶线性系统（H8 基准）。"""
import numpy as np

from aionx.envs.sparse_confounded import (CONFOUNDED_PAIRS, D, build_graph_H8,
                                          sample_confounded_episodes,
                                          sample_interventional_episode,
                                          spectral_radius, truth_mask)


def test_graph_h8_stable_and_counts():
    A1 = build_graph_H8()
    S = truth_mask(A1)
    assert spectral_radius(A1) < 0.6
    assert S.shape == (1, D, D) and int(S.sum()) == 15
    # 混杂对 (6,7) 之间不存在任何真边（先验证「混杂之前它们没有关系」）
    for (a, b) in CONFOUNDED_PAIRS:
        assert A1[a, b] == 0.0 and A1[b, a] == 0.0


def test_passive_sampler_reproducible_shaped():
    A1 = build_graph_H8()
    e1 = sample_confounded_episodes(A1, 2, 40, 0.1, seed=7, burn_in=10)
    e2 = sample_confounded_episodes(A1, 2, 40, 0.1, seed=7, burn_in=10)
    e3 = sample_confounded_episodes(A1, 2, 40, 0.1, seed=8, burn_in=10)
    assert len(e1) == 2 and e1[0].shape == (41, D)
    assert all(np.array_equal(a, b) for a, b in zip(e1, e2))
    assert not np.array_equal(e1[0], e3[0])
    # 零噪声、零混杂、零初值时轨迹恒为 0
    z = sample_confounded_episodes(A1 * 0.0, 1, 20, 0.0, seed=1, rho=0.0, burn_in=10)
    assert np.allclose(z[0], 0.0)


def test_interventional_episode_forces_node_and_is_reproducible():
    A1 = build_graph_H8()
    ep, node = sample_interventional_episode(A1, 5, 50, 0.1, seed=500 + 5)
    ep2, _ = sample_interventional_episode(A1, 5, 50, 0.1, seed=500 + 5)
    assert node == 5 and ep.shape == (51, D)
    assert np.array_equal(ep, ep2)
    # 被干预节点全回合取值 ±1（持续随机化 do）
    assert set(np.unique(np.abs(ep[:, 5])).tolist()) == {1.0}
    # 其它节点不是 ±1 常量（仍按动力学演化）
    assert np.std(ep[:, 0]) > 0.05 and len(np.unique(ep[:, 0])) > 20
    # 不同节点对应不同列被强制
    ep7, _ = sample_interventional_episode(A1, 7, 50, 0.1, seed=500 + 7)
    assert set(np.unique(np.abs(ep7[:, 7])).tolist()) == {1.0}