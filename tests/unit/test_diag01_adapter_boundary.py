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


@pytest.mark.parametrize("bad", [
    [[np.bool_(True), 3, 1, 2.5]], [[1, np.bool_(True), 1, 2.5]],
    [[1, 3, np.bool_(True), 2.5]], [[1, 3, 1, np.bool_(True)]],
    [[1, 3, 1, float("-inf")]], [[1, 3, 1, np.float32(np.nan)]],
    [[1, 3, 1, np.float64(np.inf)]],
])
def test_adapter_rejects_numpy_bool_and_nonfinite(bad):
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    with pytest.raises(ValueError):
        execution_from_trace(_adapter_trace_with_pruned(bad))


@pytest.mark.parametrize("key,bad", [
    ("pruned_round1", [[1, 3.5, 1, 2.5]]),
    ("pruned_round1", [[1, 4, 1, 2.5]]),
    ("pruned_round2", [["1", 3, 1, 2.5]]),
    ("pruned_round2", [[1, -1, 1, 2.5]]),
])
def test_adapter_malformed_round1_or_round2_rejected(key, bad):
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    tr = _adapter_trace_with_pruned([[1, 3, 1, 2.5]])
    tr[key] = bad
    with pytest.raises(ValueError):
        execution_from_trace(tr)


def _valid_adapter_trace(**over):
    tr = _adapter_trace_with_pruned([[1, 3, 1, 2.5]])
    tr["D"] = 4; tr["susp"] = [2, 3]
    tr.update(over)
    return tr


def test_adapter_to_consumer_duplicate_prune_edge_rejected():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    from aionx.diagnostics.diag01_dual_channel import build_edge_records
    dup = [[1, 3, 1, 2.5], [1, 3, 1, 2.5]]
    tr = _valid_adapter_trace(pruned_edges=dup, pruned_round1=dup, pruned_round2=[])
    ex = execution_from_trace(tr)
    with pytest.raises(ValueError):
        build_edge_records(ex)


def test_adapter_to_consumer_main_round_mismatch_rejected():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    from aionx.diagnostics.diag01_dual_channel import build_edge_records
    tr = _valid_adapter_trace(pruned_edges=[[1, 3, 1, 2.5]], pruned_round1=[], pruned_round2=[])
    ex = execution_from_trace(tr)
    with pytest.raises(ValueError):
        build_edge_records(ex)
