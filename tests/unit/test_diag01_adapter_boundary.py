"""v0.5.5 adapter trace prune strict boundary tests (no lossy coercion)."""
import numpy as np
import pytest


def _adapter_trace_with_pruned(pruned):
    import numpy as np
    D, L = 4, 2
    return {"D": D, "L": L, "lags": (1, 2), "audit_triggered": True,
            "s": [0.0, 0.0, 5.0, 5.0], "ac_tau": 1.0, "audit_t": 3.9,
            "picks_round1": [0], "picks_expanded": [1], "rounds": [],
            "stage": "expanded", "S_final": np.zeros((L, D, D), bool),
            "self_loop_decisions": {}, "n_pair_tests_total": 0,
            "pruned_edges": list(pruned), "pruned_round1": list(pruned), "pruned_round2": []}


@pytest.mark.parametrize("bad", [
    [[1.5, 3, 1, 2.5]], [[1, 3.5, 1, 2.5]], [[1, 3, 1.5, 2.5]],
    [["1", 3, 1, 2.5]], [[True, 3, 1, 2.5]], [[1, True, 1, 2.5]],
    [[1, 3, 1, "2.5"]], [[1, 3, 1, True]], [[1, 3, 1, float("nan")]],
    [[1, 3, 1, float("inf")]], [[1, -1, 1, 2.5]], [[1, 4, 1, 2.5]],
    [[2, 3, 1, 2.5]], [[-1, 3, 1, 2.5]], [[1, 3, 1, 2.5, 0.0]],
])
def test_adapter_rejects_malformed_trace_prune_without_coercion(bad):
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    with pytest.raises(ValueError):
        execution_from_trace(_adapter_trace_with_pruned(bad))


def test_adapter_accepts_numpy_scalars_and_filters_lag1_selfloop():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    pruned = [[np.int64(0), np.int64(2), np.int64(2), np.float64(1.0)],
              [np.int64(1), np.int64(3), np.int64(1), np.float64(2.5)]]
    ex = execution_from_trace(_adapter_trace_with_pruned(pruned))
    assert ex["pruned_lag2_edges"] == [[1, 3, 1, 2.5]]
    assert ex["pruned_lag2_edges_round1"] == [[1, 3, 1, 2.5]]


def test_adapter_malformed_round_list_rejected_before_consumer():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    tr = _adapter_trace_with_pruned([[1, 3, 1, 2.5]])
    tr["pruned_round2"] = [[1, 3, 1, float("nan")]]
    with pytest.raises(ValueError):
        execution_from_trace(tr)
