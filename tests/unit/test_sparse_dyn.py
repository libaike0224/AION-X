"""AX-MATH-00.7 单元测试：稀疏可切换线性动力学基准环境。"""
import numpy as np

from aionx.envs.sparse_dyn import (build_graph_A, build_graph_B, graph_to_mask,
                                   sample_episodes, spectral_radius)


def test_graphs_stable_and_counts():
    A1A, A2A = build_graph_A()
    A1B, A2B = build_graph_B()
    assert spectral_radius(A1A, A2A) < 0.95
    assert spectral_radius(A1B, A2B) < 0.95
    SA, SB = graph_to_mask(A1A, A2A), graph_to_mask(A1B, A2B)
    assert int(SA.sum()) == 19 and int(SB.sum()) == 19
    assert int((SA & SB).sum()) == 13
    assert int((SA & ~SB).sum()) == 6 and int((~SA & SB).sum()) == 6


def test_sampler_shaped_reproducible_and_deterministic():
    A1, A2 = build_graph_A()
    e1 = sample_episodes(A1, A2, 3, 40, 0.1, seed=7, burn_in=10)
    e2 = sample_episodes(A1, A2, 3, 40, 0.1, seed=7, burn_in=10)
    e3 = sample_episodes(A1, A2, 3, 40, 0.1, seed=8, burn_in=10)
    assert len(e1) == 3 and e1[0].shape == (41, 8)
    assert all(np.array_equal(a, b) for a, b in zip(e1, e2))
    assert not np.array_equal(e1[0], e3[0])
    # 零噪声时 ep[t] = A1 ep[t-1] + A2 ep[t-2] 精确成立（t>=2）
    z = sample_episodes(A1, A2, 2, 30, 0.0, seed=5, burn_in=5)
    for ep in z:
        for t in range(2, len(ep)):
            assert np.allclose(ep[t], A1 @ ep[t - 1] + A2 @ ep[t - 2], atol=1e-10)


def test_sampler_works_for_any_dim():
    D3 = 3
    A1 = 0.5 * np.eye(D3)
    A1[1, 0] = 0.4
    A2 = np.zeros((D3, D3))
    A2[2, 1] = -0.3
    eps = sample_episodes(A1, A2, 2, 25, 0.05, seed=11, burn_in=5)
    assert eps[0].shape == (26, D3)