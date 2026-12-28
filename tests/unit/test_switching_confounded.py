"""AX-MATH-00.10 单元测试：三阶段切换混杂基准 H10。"""
import inspect

import numpy as np

from aionx.envs.sparse_confounded import build_graph_H8
from aionx.envs.switching_confounded import (D, PHASE_CONFOUNDED, PHASE_NAMES, PHASE_RHO,
                                              build_graph_P1, build_graph_P2, build_graph_P3,
                                              phase_graph, phase_rho, sample_phase_interventional,
                                              sample_phase_passive, spectral_radius, truth_mask)


def test_three_graphs_stable_distinct_and_counts():
    masks = [truth_mask(phase_graph(p)) for p in PHASE_NAMES]
    graphs = [phase_graph(p) for p in PHASE_NAMES]
    assert np.array_equal(build_graph_P1(), build_graph_H8())   # P1 复用 00.8 H8 基准图
    for A, S in zip(graphs, masks):
        assert A.shape == (D, D) and S.shape == (1, D, D)
        assert int(S.sum()) == 15                                 # 8 自环 + 7 交叉边
        assert spectral_radius(A) < 0.6
        assert np.allclose(np.diag(A), 0.5)
    # 三个阶段的真值图两两不同
    assert not np.array_equal(masks[0], masks[1])
    assert not np.array_equal(masks[1], masks[2])
    assert not np.array_equal(masks[0], masks[2])
    # 混杂配置：开 → 关 → 开
    assert PHASE_RHO == {"P1": 0.7, "P2": 0.0, "P3": 0.7}
    assert PHASE_CONFOUNDED == {"P1": True, "P2": False, "P3": True}
    assert phase_rho(0) == 0.7 and phase_rho(1) == 0.0 and phase_rho(2) == 0.7


def test_passive_sampler_reproducible_and_phase_dependent():
    e1 = sample_phase_passive(0, 2, 40, 0.1, seed=7)
    e2 = sample_phase_passive("P1", 2, 40, 0.1, seed=7)
    assert len(e1) == 2 and e1[0].shape == (41, D)
    assert all(np.array_equal(a, b) for a, b in zip(e1, e2))
    # 嵌套采样：24 回合的前 16 条与 16 回合逐位一致（各臂共用同一批被动窗口）
    a24 = sample_phase_passive(2, 24, 30, 0.1, seed=11)
    a16 = sample_phase_passive(2, 16, 30, 0.1, seed=11)
    assert all(np.array_equal(a24[k], a16[k]) for k in range(16))
    # 不同阶段（不同图/混杂）产生不同数据
    e_p2 = sample_phase_passive(1, 2, 40, 0.1, seed=7)
    assert not np.array_equal(e1[0], e_p2[0])
    # P1 的采样与 00.8 的 H8 采样逐位一致（跨里程碑复用同一基准数据）
    from aionx.envs.sparse_confounded import sample_confounded_episodes
    ref = sample_confounded_episodes(build_graph_H8(), 2, 40, 0.1, seed=7)
    assert all(np.array_equal(a, b) for a, b in zip(e1, ref))


def test_interventional_sampler_forces_node_and_reproducible():
    ep, node = sample_phase_interventional(2, 5, 50, 0.1, seed=500 + 5)
    ep2, _ = sample_phase_interventional("P3", 5, 50, 0.1, seed=500 + 5)
    assert node == 5 and ep.shape == (51, D)
    assert np.array_equal(ep, ep2)
    assert set(np.unique(np.abs(ep[:, 5])).tolist()) == {1.0}
    assert np.std(ep[:, 0]) > 0.05 and len(np.unique(ep[:, 0])) > 20
    # 干预签名：只接收阶段/节点/采样参数，不接收真值结构或学习器
    params = set(inspect.signature(sample_phase_passive).parameters)
    assert params == {"phase", "n_ep", "length", "noise_std", "seed"}
    params_i = set(inspect.signature(sample_phase_interventional).parameters)
    assert params_i == {"phase", "node", "length", "noise_std", "seed"}