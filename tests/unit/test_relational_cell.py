"""单元测试：RGC-0.1 关系图门控单元（mask 约束、快照回滚、验证门控、可复现、确定性）。"""
import inspect
import numpy as np
import pytest
import torch

from aionx.primitives import RelationalGraphCell, RelationalGraphModel
from aionx.primitives.relational_cell import RelationalGraphModel as _RGM


def _toy_episodes(seed=0, n_ep=3, T=40, D=1):
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        y = np.zeros((T + 1, D))
        y[0] = rng.normal(size=D)
        for t in range(1, T + 1):
            y[t] = 0.9 * y[t - 1] + 0.05 * rng.normal(size=D)
        eps.append(y)
    return eps


# ---------------------------------------------------------------- mask 约束
def test_mask_blocks_masked_recurrent_weights():
    cell = RelationalGraphCell(obs_dim=2, hidden=12, seed=3, init_density=0.25)
    W = cell.gru.weight_hh_l0.detach().view(3, 12, 12)
    m = cell.mask.cpu().numpy()
    assert cell.n_edges() > 0 and cell.n_edges() < 12 * 12
    assert torch.count_nonzero(W[:, ~torch.tensor(m)]) == 0   # 掩码外递归权重恒 0
    assert torch.count_nonzero(W) > 0                          # 掩码内非全 0


def test_mask_not_shared_with_input_numpy_array():
    """回归测试：torch.as_tensor 会与 numpy 共享内存（已踩坑，曾污染初始 mask）。"""
    rng = np.random.default_rng(0)
    arr = rng.random((10, 10)) < 0.25
    arr0 = arr.copy()
    cell = RelationalGraphCell(obs_dim=1, hidden=10, mask=arr, seed=0)
    # (1) 改 numpy 原数组 → 模块 mask 不变
    arr[:] = False
    assert np.array_equal(cell.mask.cpu().numpy(), arr0)
    # (2) 改模块 mask → 传入的 numpy 数组不变
    arr2 = np.array(rng.random((10, 10)) < 0.25, copy=True)
    arr2_0 = arr2.copy()
    c2 = RelationalGraphCell(obs_dim=1, hidden=10, mask=arr2, seed=0)
    with torch.no_grad():
        c2.mask[0, 0] = not bool(c2.mask[0, 0])
    assert np.array_equal(arr2, arr2_0)


def test_sync_mask_after_manual_weight_perturbation():
    """参数更新后掩码外权重必须被压回 0，掩码内保留。"""
    cell = RelationalGraphCell(obs_dim=1, hidden=8, seed=1, init_density=0.5)
    W0 = cell.gru.weight_hh_l0.detach().clone()
    with torch.no_grad():
        cell.gru.weight_hh_l0.add_(1.0)     # 模拟优化器盲目改动所有递归权重
    cell._sync_mask()
    W = cell.gru.weight_hh_l0.detach()
    exp = cell.expanded_mask()
    assert torch.allclose(W[exp == 0], torch.zeros_like(W[exp == 0]))
    assert torch.allclose(W[exp == 1], W0[exp == 1] + 1.0)


def test_forward_shape_and_residual():
    cell = RelationalGraphCell(obs_dim=2, hidden=8, seed=0)
    x = torch.randn(3, 5, 2)
    y = cell(x)
    assert y.shape == (3, 5, 2)
    assert torch.isfinite(y).all()
    # head 初始化为 0 → 初态输出恒等于输入（残差跳连）
    assert torch.allclose(y, x)


# ---------------------------------------------------------------- 快照与回滚
def test_snapshot_restore_exact():
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m._init_cell(obs_dim=1)
    snap = m._snapshot()
    with torch.no_grad():
        m.cell.gru.weight_hh_l0.add_(0.3)
        m.cell.mask[0, 0] = not bool(m.cell.mask[0, 0])
    m._restore(snap)
    assert torch.equal(m.cell.gru.weight_hh_l0, snap[0])
    assert torch.equal(m.cell.mask, snap[1])


# ---------------------------------------------------------------- 门控逻辑
def test_prune_rejected_when_tol_negative():
    """prune_tol=-1 时任何删边代价都不可接受 → 全部回滚，边数不变。"""
    eps = _toy_episodes()
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m.fit_joint(eps, eps, rounds=2, epochs_per_round=3, prune_k=4, grow_k=0,
                prune_tol=-1.0)
    assert len(m.edit_log) > 0
    assert all(e["op"] == "prune" and not e["accepted"] for e in m.edit_log)
    assert m.cell.n_edges() == int(m.cell.mask.sum())


def test_grow_forced_accept_increases_edges_and_respects_mask():
    """grow_margin=-1 → 长边必被接受；新边权重初始化 = -mag*sign(grad)，且掩码外仍为 0。"""
    eps = _toy_episodes()
    m_frozen = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m_frozen.fit_frozen(eps, epochs=6)
    n0 = m_frozen.cell.n_edges()
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m.fit_joint(eps, eps, rounds=2, epochs_per_round=3, prune_k=0, grow_k=4,
                grow_margin=-1.0)
    assert any(e["op"] == "grow" and e["accepted"] for e in m.edit_log)
    assert m.cell.n_edges() > n0
    W = m.cell.gru.weight_hh_l0.detach()
    assert torch.count_nonzero(W[~m.cell.expanded_mask().bool()]) == 0


def test_grow_rejected_when_margin_impossible():
    """grow_margin=100 → 任何增边都过不了门控 → 全部回滚，边数不变。"""
    eps = _toy_episodes()
    va = _toy_episodes(seed=5)
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m.fit_joint(eps, va, rounds=2, epochs_per_round=3, prune_k=0, grow_k=4, grow_margin=100.0)
    grows = [e for e in m.edit_log if e["op"] == "grow"]
    assert len(grows) > 0
    assert all(not e["accepted"] for e in grows)
    assert m.cell.n_edges() == m._init_edges


def test_joint_edit_log_satisfies_gate_conditions():
    eps = _toy_episodes()
    va = _toy_episodes(seed=5)
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m.fit_joint(eps, va, rounds=3, epochs_per_round=5, prune_k=4, grow_k=4,
                prune_tol=1e-4, grow_margin=1e-3)
    assert len(m.edit_log) > 0
    for e in m.edit_log:
        if not e["accepted"]:
            continue
        if e["op"] == "prune":
            assert e["val_after"] <= e["val_before"] * (1.0 + 1e-4) + 1e-7
        else:
            assert e["val_after"] < e["val_before"] * (1.0 - 1e-3) + 1e-7


def test_grow_candidates_are_only_inactive_edges():
    """grow 只能加非活跃边：不删边时终态边数 = 初始边数 + 接受 grow 数，且提案边互不重复。"""
    eps = _toy_episodes()
    va = _toy_episodes(seed=5)
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m.fit_joint(eps, va, rounds=3, epochs_per_round=5, prune_k=0, grow_k=4,
                grow_margin=-1.0)
    grow_logs = [e for e in m.edit_log if e["op"] == "grow" and e["accepted"]]
    assert len(grow_logs) > 0
    edges = [tuple(e["edge"]) for e in grow_logs]
    assert len(set(edges)) == len(edges)          # 同一条边不会被重复加两次
    mask = m.cell.mask.cpu().numpy()
    assert int(mask.sum()) == m._init_edges + len(grow_logs)
    for i, j in edges:
        assert bool(mask[i, j])                   # 被接受的 grow 边确实在终态图里


# ---------------------------------------------------------------- 消融与可复现
def test_frozen_keeps_structure_and_no_edits():
    eps = _toy_episodes()
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m.fit_frozen(eps, epochs=5)
    assert m.edit_log == []
    assert m.cell.n_edges() == m._init_edges


def test_joint_and_frozen_start_from_identical_initial_structure():
    m1 = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m1.fit_frozen(_toy_episodes(), epochs=2)
    m2 = RelationalGraphModel(hidden=8, seed=0, init_density=0.25)
    m2.fit_joint(_toy_episodes(), _toy_episodes(seed=5), rounds=1, epochs_per_round=2,
                 prune_k=0, grow_k=0)
    assert m1._init_edges == m2._init_edges
    assert m1._init_mask_sha == m2._init_mask_sha


def test_joint_same_seed_bitwise_identical():
    eps = _toy_episodes()
    va = _toy_episodes(seed=5)
    a = RelationalGraphModel(hidden=8, seed=7, init_density=0.25).fit_joint(
        eps, va, rounds=2, epochs_per_round=4, prune_k=2, grow_k=2)
    b = RelationalGraphModel(hidden=8, seed=7, init_density=0.25).fit_joint(
        eps, va, rounds=2, epochs_per_round=4, prune_k=2, grow_k=2)
    pa = a.predict_episodes(eps)
    pb = b.predict_episodes(eps)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(pa, pb))
    assert a.edit_log == b.edit_log


def test_joint_different_seed_differs():
    eps = _toy_episodes()
    va = _toy_episodes(seed=5)
    a = RelationalGraphModel(hidden=8, seed=7, init_density=0.25).fit_joint(
        eps, va, rounds=1, epochs_per_round=4)
    b = RelationalGraphModel(hidden=8, seed=8, init_density=0.25).fit_joint(
        eps, va, rounds=1, epochs_per_round=4)
    assert a._init_mask_sha != b._init_mask_sha


def test_predict_shape_nan_head_and_finiteness():
    eps = _toy_episodes()
    m = RelationalGraphModel(hidden=8, seed=0, init_density=0.25).fit_joint(
        eps, _toy_episodes(seed=5), rounds=1, epochs_per_round=3)
    preds = m.predict_episodes(eps)
    for P, Y in zip(preds, eps):
        assert P.shape == Y.shape
        assert np.isnan(P[0]).all()
        assert np.isfinite(P[1:]).all()


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        RelationalGraphModel(hidden=8).predict_episodes([np.zeros((10, 1))])


def test_fit_accepts_only_observation_arrays():
    """不泄漏：fit_joint/fit_frozen 的参数只有回合数据与超参，没有 env/params 入口。"""
    sig = inspect.signature(_RGM.fit_joint)
    params = list(sig.parameters)
    assert params[:3] == ["self", "train_episodes", "val_episodes"]
    for banned in ("env", "system", "params", "state"):
        assert all(banned not in p for p in params)
    sig2 = inspect.signature(_RGM.fit_frozen)
    assert list(sig2.parameters)[:2] == ["self", "train_episodes"]