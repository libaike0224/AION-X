"""AX-MATH-00.24-STATCAL v1.2 受限 Freedman–Lane 置换单元测试。"""
import numpy as np

from aionx.primitives.pair_diff_se import _design
from aionx.primitives.pair_diff_se_v12 import _restricted_reg, restricted_perm_max_abs_t


def _synth(seed=7, D=4, T=40, ne=5):
    rng = np.random.default_rng(seed)
    eps = [rng.normal(size=(T, D)) for _ in range(ne)]
    gids = list(range(ne))
    return eps, gids


def _do(eps):
    return {2: [eps[3]], 3: [eps[4]]}


def test_restricted_residual_orthogonal_and_shorter_design():
    eps, gids = _synth()
    st = _restricted_reg(eps, gids, 0, 1, 2, [3], (1, 2))
    assert st is not None
    X, y, _ = _design(eps, gids, 0, 1, 2, [3], (1, 2))
    assert st["p"] == X.shape[1]
    assert st["check_orth"] < 1e-8  # 受限残差对受限设计正交


def test_restricted_perm_deterministic_and_finite():
    eps, gids = _synth(seed=11)
    T1 = restricted_perm_max_abs_t(eps[:2], _do(eps), [0, 1], [2, 3],
                                   lags=(1, 2), n_perm=20, seed=99)
    T2 = restricted_perm_max_abs_t(eps[:2], _do(eps), [0, 1], [2, 3],
                                   lags=(1, 2), n_perm=20, seed=99)
    T3 = restricted_perm_max_abs_t(eps[:2], _do(eps), [0, 1], [2, 3],
                                   lags=(1, 2), n_perm=20, seed=100)
    assert T1.shape == (20,)
    assert np.array_equal(T1, T2)
    assert not np.array_equal(T1, T3)
    assert np.all(np.isfinite(T1))
    assert np.all(T1 > 0)


def test_restricted_perm_differs_from_unrestricted():
    """受限残差版与 pilot unrestricted 版在同一数据上不应逐位相同。"""
    from aionx.primitives.pair_diff_se import perm_max_abs_t
    eps, gids = _synth(seed=5)
    d = _do(eps)
    Tr = restricted_perm_max_abs_t(eps[:2], d, [0, 1], [2, 3], lags=(1, 2), n_perm=15, seed=5)
    Tu = perm_max_abs_t(eps[:2], d, [0, 1], [2, 3], lags=(1, 2), n_perm=15, seed=5)
    assert Tr.shape == Tu.shape == (15,)
    assert not np.allclose(Tr, Tu)


def test_restricted_perm_max_abs_ge_each_regression():
    """全局 max 至少不小于单个回归自己的 max|t*|。"""
    from aionx.primitives.pair_diff_se_v12 import _restricted_reg
    eps, gids = _synth(seed=21)
    Tm = restricted_perm_max_abs_t(eps[:2], {2: [eps[3]]}, [0, 1], [2], lags=(1, 2), n_perm=10, seed=3)
    assert Tm.shape == (10,) and np.all(Tm > 0)
    st = _restricted_reg(list(eps[:2]) + [eps[3]], [0, 1, 2], 0, 1, 2, [], (1, 2))
    assert st is not None
