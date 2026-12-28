"""P0/P1 prune ledger tests for AX-MATH-00.24-DIAG-01 v0.5.6."""
from __future__ import annotations

import numpy as np
import pytest

from aionx.diagnostics.diag01_dual_channel import (build_edge_records,
                                                   build_prune_ledger,
                                                   build_report)
from aionx.diagnostics.diag01_static_fixture import build_static_fixture


def _prune_ex(fx, main, r1, r2):
    ex = dict(fx["execution"])
    ex["pruned_lag2_edges"] = main
    ex["pruned_lag2_edges_round1"] = r1
    ex["pruned_lag2_edges_round2"] = r2
    return ex


def test_source_not_audited_prune_edge_in_ledger_not_silent():
    fx = build_static_fixture()
    ev = [1, 2, 4, 2.5]  # source j=4 is not in audited_sources {0,1,2,3}
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    rep = build_report(edges, ex["D"], fx["truth_lag2"], execution=ex)
    assert rep["n_pruned_lag2_total"] == 1
    assert rep["n_pruned_lag2_audited"] == 0
    assert rep["n_pruned_lag2_source_not_audited"] == 1
    assert rep["source_not_audited_pruned_edges"] == [
        {"target_i": 2, "source_j": 4, "margin": 2.5, "round": 1}]
    assert rep["prune_ledger_identity_ok"] is True
    e = [x for x in edges if x["target_i"] == 2 and x["source_j"] == 4][0]
    assert e["v3_evaluated"] is False and e["pruned"] is False
    assert e["category"] == "not_evaluated"


def test_round1_prune_then_source_enters_expanded_is_audited_ledger():
    fx = build_static_fixture()
    # source j=3 is picked in expanded (audited_sources includes 3); round1 prune event on j=3
    ev = [1, 0, 3, 2.0]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    rep = build_report(edges, ex["D"], fx["truth_lag2"], execution=ex)
    assert rep["n_pruned_lag2_audited"] == 1
    assert rep["n_pruned_lag2_source_not_audited"] == 0
    e = [x for x in edges if x["target_i"] == 0 and x["source_j"] == 3][0]
    assert e["v3_evaluated"] is True and e["pruned"] is True
    assert e["prune_round"] == 1 and e["prune_margin"] == 2.0
    assert rep["pruned_lag2_audited_events"] == [
        {"target_i": 0, "source_j": 3, "margin": 2.0, "round": 1}]


def test_round2_prune_and_mixed_audited_counts():
    fx = build_static_fixture()
    ev1 = [1, 4, 1, 2.5]
    ev2 = [1, 0, 1, 3.0]
    ex = _prune_ex(fx, [ev1, ev2], [ev1], [ev2])
    edges = build_edge_records(ex, fx["truth_lag2"])
    rep = build_report(edges, ex["D"], fx["truth_lag2"], execution=ex)
    assert rep["n_pruned_lag2_total"] == 2
    assert rep["n_pruned_lag2_audited"] == 2
    assert rep["n_pruned_lag2_source_not_audited"] == 0
    got = {(e["target_i"], e["source_j"]): (e["prune_round"], e["prune_margin"])
           for e in edges if e["pruned"]}
    assert got == {(4, 1): (1, 2.5), (0, 1): (2, 3.0)}


def test_ledger_rejects_tampered_edge_margin():
    fx = build_static_fixture()
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    for e in edges:
        if e["target_i"] == 4 and e["source_j"] == 1:
            e["prune_margin"] = 9.9
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges)


def test_ledger_rejects_tampered_edge_round():
    fx = build_static_fixture()
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    for e in edges:
        if e["target_i"] == 4 and e["source_j"] == 1:
            e["prune_round"] = 2
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges)


def test_ledger_rejects_missing_pruned_edge():
    fx = build_static_fixture()
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    edges = [e for e in edges if not (e["target_i"] == 4 and e["source_j"] == 1 and e["pruned"])]
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges)


def test_ledger_rejects_pruned_flag_on_unaudited_edge():
    fx = build_static_fixture()
    ev = [1, 2, 4, 2.5]  # unaudited j=4
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    for e in edges:
        if e["target_i"] == 2 and e["source_j"] == 4:
            e["pruned"] = True
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges)


def test_adapter_to_edge_records_to_report_prune_ledger_chain():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    D, L = 4, 2
    S_final = np.zeros((L, D, D), bool)
    rounds = [
        {"round": 1, "sources": [1], "v3_lag2": np.zeros((D, D), bool),
         "merged_lag2": np.zeros((D, D), bool), "log_lag2": {},
         "n_pair_tests": 0, "pair_nodes": [], "n_tests": 0},
        {"round": 2, "sources": [2], "v3_lag2": np.zeros((D, D), bool),
         "merged_lag2": np.zeros((D, D), bool), "log_lag2": {},
         "n_pair_tests": 0, "pair_nodes": [], "n_tests": 0},
    ]
    pruned = [
        [0, 2, 0, 1.0],      # lag1 -> filtered
        [1, 2, 2, 1.0],      # self-loop -> filtered
        [1, 3, 1, 2.5],      # round1 audited source j=1
        [1, 0, 3, 4.0],      # round1 unaudited source j=3
        [1, 0, 2, 3.0],      # round2 audited source j=2
    ]
    trace = {
        "D": D, "L": L, "lags": (1, 2), "audit_triggered": True,
        "s": [0.0, 0.0, 5.0, 5.0], "ac_tau": 1.0, "audit_t": 3.9,
        "picks_round1": [1], "picks_expanded": [2], "rounds": rounds,
        "stage": "expanded", "S_final": S_final, "self_loop_decisions": {},
        "n_pair_tests_total": 0, "n_pruned": len(pruned),
        "pruned_edges": pruned,
        "pruned_round1": [pruned[0], pruned[1], pruned[2], pruned[3]],
        "pruned_round2": [pruned[4]],
    }
    ex = execution_from_trace(trace)
    assert ex["n_pruned_raw"] == 5
    assert ex["prune_counts"]["raw_records"] == 5
    assert ex["prune_counts"]["lag1_filtered"] == 1
    assert ex["prune_counts"]["selfloop_filtered"] == 1
    assert ex["prune_counts"]["lag2_edges"] == 3
    edges = build_edge_records(ex)
    rep = build_report(edges, D, execution=ex)
    assert rep["n_pruned_raw"] == 5
    assert rep["prune_counts"]["raw_records"] == 5
    assert rep["n_pruned_lag2_total"] == 3
    assert rep["n_pruned_lag2_audited"] == 2
    assert rep["n_pruned_lag2_source_not_audited"] == 1
    assert rep["source_not_audited_pruned_edges"] == [
        {"target_i": 0, "source_j": 3, "margin": 4.0, "round": 1}]
    got = {(e["target_i"], e["source_j"]): (e["prune_round"], e["prune_margin"])
           for e in edges if e["pruned"]}
    assert got == {(3, 1): (1, 2.5), (0, 2): (2, 3.0)}
    assert rep["assertions"]["prune_ledger_identity_ok"] is True
    assert rep["assertions"]["prune_ledger_validated"] is True
    assert rep["assertions"]["prune_counts_consistent"] is True
    assert rep["prune_counts"]["round1"]["raw_records"] == 4
    assert rep["prune_counts"]["round1"]["lag2_edges"] == 2
    assert rep["prune_counts"]["round2"]["raw_records"] == 1
    assert rep["prune_counts"]["round2"]["lag2_edges"] == 1
    assert rep["prune_counts"]["main_equals_round1_plus_round2"] is True


def test_ledger_rejects_duplicate_pruned_edge_record_direct():
    fx = build_static_fixture()
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    dup = [dict(e) for e in edges if e["pruned"]][0]
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges + [dup])


def test_ledger_rejects_duplicate_edge_record_key_direct():
    fx = build_static_fixture()
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    dup = dict(edges[0])
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges + [dup])


def test_report_rejects_raw_count_mismatch_with_same_filtered_lag2():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    D, L = 4, 2
    S_final = np.zeros((L, D, D), bool)
    trace = {
        "D": D, "L": L, "lags": (1, 2), "audit_triggered": True,
        "s": [0.0, 0.0, 5.0, 5.0], "ac_tau": 1.0, "audit_t": 3.9,
        "picks_round1": [1], "picks_expanded": [], "rounds": [],
        "stage": "expanded", "S_final": S_final, "self_loop_decisions": {},
        "n_pair_tests_total": 0, "n_pruned": 2,
        # main has an extra lag1 record; filtered lag2 set is identical to round1
        "pruned_edges": [[0, 2, 0, 1.0], [1, 3, 1, 2.5]],
        "pruned_round1": [[1, 3, 1, 2.5]], "pruned_round2": [],
    }
    ex = execution_from_trace(trace)
    assert ex["prune_counts"]["main"]["lag2_edges"] == 1
    assert ex["prune_counts"]["round1"]["lag2_edges"] == 1
    assert ex["prune_counts"]["main_equals_round1_plus_round2"] is False
    with pytest.raises(ValueError):
        build_edge_records(ex)


def test_adapter_rejects_n_pruned_mismatch_and_invalid_type():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    fx = build_static_fixture()
    base = {
        "D": fx["execution"]["D"], "L": 2, "lags": (1, 2), "audit_triggered": True,
        "s": fx["execution"]["s"], "ac_tau": fx["execution"]["ac_tau"],
        "audit_t": fx["execution"]["t_threshold"],
        "picks_round1": [], "picks_expanded": [], "rounds": [],
        "stage": "expanded", "S_final": np.zeros((2, fx["execution"]["D"], fx["execution"]["D"]), bool),
        "self_loop_decisions": {}, "n_pair_tests_total": 0,
        "pruned_edges": [[1, 3, 1, 2.5]], "pruned_round1": [[1, 3, 1, 2.5]],
        "pruned_round2": [],
    }
    tr = dict(base, n_pruned=2)
    with pytest.raises(ValueError):
        execution_from_trace(tr)
    tr = dict(base, n_pruned=True)
    with pytest.raises(ValueError):
        execution_from_trace(tr)
    ok = dict(base, n_pruned=1)
    ex = execution_from_trace(ok)
    assert ex["n_pruned_raw"] == 1
    assert ex["prune_counts"]["main"]["raw_records"] == 1


@pytest.mark.parametrize("kind,bad", [
    ("target_i", True),
    ("target_i", 1.5),
    ("source_j", "1"),
    ("target_i", 99),
    ("source_j", -1),
    ("selfloop", None),
])
def test_ledger_rejects_illegal_edge_key_types_ranges_selfloop_direct(kind, bad):
    fx = build_static_fixture()
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    edges = build_edge_records(ex, fx["truth_lag2"])
    e = edges[0]
    if kind == "selfloop":
        e["target_i"] = e["source_j"]
    else:
        e[kind] = bad
    with pytest.raises(ValueError):
        build_prune_ledger(ex, edges)


def _ex_with_valid_counts(fx):
    ev = [1, 4, 1, 2.5]
    ex = _prune_ex(fx, [ev], [ev], [])
    ex["n_pruned_raw"] = 1
    m = {"raw_records": 1, "filtered_lag1": 0, "filtered_selfloop": 0, "lag2_edges": 1}
    z = {"raw_records": 0, "filtered_lag1": 0, "filtered_selfloop": 0, "lag2_edges": 0}
    ex["prune_counts"] = {"main": dict(m), "round1": dict(m), "round2": dict(z),
                          "raw_records": 1, "lag1_filtered": 0,
                          "selfloop_filtered": 0, "lag2_edges": 1,
                          "main_equals_round1_plus_round2": True}
    return ex


@pytest.mark.parametrize("scope,field,bad", [
    ("main", "raw_records", True),
    ("main", "filtered_lag1", 1.5),
    ("round1", "filtered_selfloop", "1"),
    ("round2", "lag2_edges", -1),
    ("main", "lag2_edges", np.bool_(True)),
    ("round1", "raw_records", float("nan")),
])
def test_consumer_rejects_illegal_prune_count_types(scope, field, bad):
    fx = build_static_fixture()
    ex = _ex_with_valid_counts(fx)
    ex["prune_counts"][scope][field] = bad
    with pytest.raises(ValueError):
        build_edge_records(ex)


@pytest.mark.parametrize("bad", [True, 1.5, "1", -1, np.bool_(True)])
def test_consumer_rejects_illegal_n_pruned_raw_type(bad):
    fx = build_static_fixture()
    ex = _ex_with_valid_counts(fx)
    ex["n_pruned_raw"] = bad
    with pytest.raises(ValueError):
        build_edge_records(ex)
