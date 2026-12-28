"""单元测试：AX-MATH-00.6 DCE-0.1 可微延迟因果边单元。"""
import inspect
import numpy as np
import pytest
import torch

from aionx.primitives.dce import DelayedCausalCell, GRURefCell, SwitchLearner


def _ref_forward(cell: DelayedCausalCell, x: torch.Tensor):
    """用 numpy 手写一遍延迟递推，作为 forward 的独立参考实现。"""
    with torch.no_grad():
        W = (cell.A * cell.gates()).numpy()
        xin = (cell.Wx(x) + cell.bias).numpy()
        B, T, _ = x.shape
        D, H = cell.D, cell.hidden
        ring = [np.zeros((B, H)) for _ in range(D)]
        hs = []
        for t in range(T):
            pre = xin[:, t].copy()
            for d in range(D):
                pre += ring[d] @ W[d].T
            h = np.tanh(pre)
            hs.append(h)
            ring = [h] + ring[:-1]
        Hh = np.stack(hs, axis=1)
        cat = np.concatenate([Hh, x.numpy()], axis=-1)
        return x.numpy() + cat @ cell.head.weight.detach().numpy().T + cell.head.bias.detach().numpy()


def test_forward_matches_manual_delayed_reference():
    cell = DelayedCausalCell(obs_dim=2, hidden=5, delays=(1, 2), gate_mode="learned", seed=1)
    with torch.no_grad():
        cell.head.weight.normal_(0.0, 0.3)
        cell.head.bias.normal_(0.0, 0.1)
        cell.alpha.normal_(0.0, 0.5)                # 让门控不全 = 0.5，参考实现也读同一批 gates()
    x = torch.randn(3, 12, 2)
    out = cell(x).detach().numpy()
    ref = _ref_forward(cell, x)
    assert np.allclose(out, ref, atol=1e-5)


def test_gates_in_unit_interval_and_dense_is_ones():
    learned = DelayedCausalCell(2, 6, gate_mode="learned", seed=0)
    g = learned.gates()
    assert g.shape == (2, 6, 6)
    assert bool((g > 0).all() and (g < 1).all())
    assert torch.allclose(g, torch.sigmoid(learned.alpha / learned.temp))
    dense = DelayedCausalCell(2, 6, gate_mode="dense", seed=0)
    assert torch.allclose(dense.gates(), torch.ones(2, 6, 6))


def test_structure_penalty_equals_mean_gate_and_has_gradient():
    cell = DelayedCausalCell(2, 4, gate_mode="learned", seed=0)
    assert torch.allclose(cell.structure_penalty(), cell.gates().mean())
    cell.structure_penalty().backward()
    assert cell.alpha.grad is not None
    assert float(cell.alpha.grad.abs().sum()) > 0.0
    dense = DelayedCausalCell(2, 4, gate_mode="dense", seed=0)
    assert float(dense.structure_penalty()) == 0.0


def test_head_zero_init_makes_identity_initial_output():
    cell = DelayedCausalCell(2, 6, gate_mode="learned", seed=0)
    x = torch.randn(2, 7, 2)
    assert torch.allclose(cell(x), x)


def test_cell_is_deterministic_same_seed():
    """head 零初始化下输出恒等（=x），所以直接比参数。"""
    a = DelayedCausalCell(2, 6, seed=11)
    b = DelayedCausalCell(2, 6, seed=11)
    c = DelayedCausalCell(2, 6, seed=12)
    assert torch.equal(a.A, b.A) and torch.equal(a.Wx.weight, b.Wx.weight)
    assert not torch.equal(a.A, c.A)


def test_gru_ref_cell_shape():
    g = GRURefCell(2, hidden=6, seed=0)
    x = torch.randn(2, 5, 2)
    assert torch.allclose(g(x), x)       # head 零初始化 → 残差恒等
    assert g.structure_penalty().item() == 0.0


def _toy_episodes(seed=0, n_ep=3, T=30, D=2):
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        y = np.zeros((T + 1, D))
        y[0] = rng.normal(size=D)
        for t in range(1, T + 1):
            y[t] = 0.9 * y[t - 1] + 0.05 * rng.normal(size=D)
        eps.append(y)
    return eps


def test_switch_learner_fit_predict_and_frozen_stats():
    eps = _toy_episodes()
    L = SwitchLearner("dce_struct", obs_dim=2, hidden=6, seed=0, lr=5e-3, lam=0.05)
    L.fit(eps, 5)
    mu1, sd1 = L.mu.copy(), L.sd.copy()
    L.fit(_toy_episodes(seed=3), 5)
    assert np.array_equal(L.mu, mu1) and np.array_equal(L.sd, sd1)   # 统计量首次定死后不再变
    P = L.predict_episodes(eps)
    for p, y in zip(P, eps):
        assert p.shape == y.shape
        assert np.isnan(p[0]).all()
        assert np.isfinite(p[1:]).all()


def test_switch_learner_fit_signature_only_observation_arrays():
    sig = inspect.signature(SwitchLearner.fit)
    names = list(sig.parameters)
    assert names[:3] == ["self", "episodes", "epochs"]
    for banned in ("env", "params", "state", "truth"):
        assert all(banned not in n for n in names)


def test_gate_stats_change_under_sparsity_penalty():
    eps = _toy_episodes()
    L = SwitchLearner("dce_struct", obs_dim=2, hidden=6, seed=0, lr=5e-3, lam=0.5)
    m0 = L.gate_stats()["mean"]
    L.fit(eps, 20)
    m1 = L.gate_stats()["mean"]
    assert m0 < 0.51 and m1 < m0 - 0.02           # 稀疏惩罚把门控均值压下去
    D = SwitchLearner("dce_dense", obs_dim=2, hidden=6, seed=0)
    D.fit(eps, 3)
    assert D.gate_stats()["mean"] == 1.0