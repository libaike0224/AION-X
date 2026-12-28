"""Static contract tests for AX-MATH-00.24-DIAG-01 v0.5.

STATUS: written for static review only; NOT executed (GPT 8137184232: L0/L1, no pytest).
All tests are static: no oracle run, no v9 run, no seeds, no experiments.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "protocol"


# ---------------------------------------------------------------- oracle checks
def test_oracle_does_not_import_aionx():
    src = (ROOT / "aionx/diagnostics/diag01_oracle_slow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("aionx"):
                    bad.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith("aionx"):
                bad.append(mod)
    assert bad == [], f"oracle must not import aionx: {bad}"


def test_oracle_uses_explicit_lstsq():
    src = (ROOT / "aionx/diagnostics/diag01_oracle_slow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    has_lstsq = any(
        isinstance(n, ast.Attribute) and n.attr == "lstsq"
        for n in ast.walk(tree)
    )
    assert has_lstsq, "oracle must call np.linalg.lstsq explicitly (no ridge/pinv substitute)"
    assert "pair_diff_lag_t" in src


# ---------------------------------------------------------------- manifest validator (P5)
def _validator_mod():
    import importlib.util
    p = PROTO / "validate_seed_manifest.py"
    spec = importlib.util.spec_from_file_location("diag01_validator", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canon(m: dict) -> bytes:
    return json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def test_validator_is_independent_from_generator():
    src = (PROTO / "validate_seed_manifest.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert "make_seed_manifest" not in a.name
        elif isinstance(node, ast.ImportFrom):
            assert "make_seed_manifest" not in (node.module or "")
    # no AST call to build_manifest(...)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "build_manifest"


def test_validator_accepts_current_manifest_and_sha():
    v = _validator_mod()
    raw = (PROTO / "seed_manifest.json").read_bytes()
    sha_text = (PROTO / "seed_manifest.sha256").read_text(encoding="utf-8")
    rep = v.validate_manifest_bytes(raw, sha_text)
    assert rep["ok"] is True
    assert rep["unique_seeds"] == 85
    assert rep["total_assignments"] == 1460
    assert rep["total_cells"] == 79
    assert rep["deepseek_blind"] == {"unique_seeds": 5, "families": 8, "assignments": 40}
    rep2 = v.validate_manifest_bytes(raw, sha_text, expected_git_blob_sha1=rep["git_blob_sha1"])
    assert rep2["ok"] is True


def test_validator_rejects_missing_seed():
    v = _validator_mod()
    m = json.loads((PROTO / "seed_manifest.json").read_text(encoding="utf-8"))
    b = m["blocks"]["core_noise_sigma"]
    b["seed_values"] = b["seed_values"][:-1]
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(_canon(m))


def test_validator_rejects_duplicate_seed():
    v = _validator_mod()
    m = json.loads((PROTO / "seed_manifest.json").read_text(encoding="utf-8"))
    b = m["blocks"]["core_noise_sigma"]
    b["seed_values"][1] = b["seed_values"][0]
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(_canon(m))


def test_validator_rejects_changed_i0_i1():
    v = _validator_mod()
    m = json.loads((PROTO / "seed_manifest.json").read_text(encoding="utf-8"))
    m["blocks"]["core_noise_sigma"]["cells"][0]["i1"] -= 1
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(_canon(m))


def test_validator_rejects_forged_assertions():
    v = _validator_mod()
    m = json.loads((PROTO / "seed_manifest.json").read_text(encoding="utf-8"))
    m["assertions"]["unique_seed_values_across_blocks"] = 84
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(_canon(m))


def test_validator_rejects_unknown_assertion_key():
    v = _validator_mod()
    m = json.loads((PROTO / "seed_manifest.json").read_text(encoding="utf-8"))
    m["assertions"]["forged_ok"] = True
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(_canon(m))


def test_validator_rejects_wrong_sha_and_noncanonical():
    v = _validator_mod()
    raw = (PROTO / "seed_manifest.json").read_bytes()
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(raw, "0" * 64 + "  seed_manifest.json\n")
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(raw, "badformat")
    m = json.loads(raw.decode("utf-8"))
    pretty = json.dumps(m, ensure_ascii=False, indent=2).encode("utf-8")
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(pretty)


def test_validator_rejects_blind_count_change():
    v = _validator_mod()
    m = json.loads((PROTO / "seed_manifest.json").read_text(encoding="utf-8"))
    m["blocks"]["deepseek_blind"]["doubao_must_not_run"] = False
    with pytest.raises(v.ManifestValidationError):
        v.validate_manifest_bytes(_canon(m))


# ---------------------------------------------------------------- P1 truth table
TRUTH_TABLE = [
    # (in_susp, pair_evaluated, pair_hit, v3_hit) -> (merged, category)
    (True, True, True, True, True, "both"),
    (True, True, True, False, True, "pair_only"),
    (True, True, False, True, False, "v3_overridden"),
    (True, True, False, False, False, "neither"),
    (True, False, None, True, True, "not_pair_evaluated"),
    (True, False, None, False, False, "not_pair_evaluated"),
    (False, False, None, True, True, "v3_only"),
    (False, False, None, False, False, "neither"),
]


@pytest.mark.parametrize("in_susp,pe,ph,vh,exp_merged,exp_cat", TRUTH_TABLE)
def test_truth_table_rows(in_susp, pe, ph, vh, exp_merged, exp_cat):
    from aionx.diagnostics.diag01_dual_channel import (classify_edge, merge_rule_lag2)
    susp = {0} if in_susp else set()
    i = 0
    m = merge_rule_lag2(i, susp, ph, vh, pair_evaluated=pe)
    assert m is exp_merged, (i, susp, ph, vh, pe)
    e = {"target_i": i, "source_j": 1, "in_susp": in_susp, "v3_evaluated": True,
         "pair_evaluated": pe, "pair_hit": ph, "v3_hit": vh, "merged": exp_merged}
    assert classify_edge(e) == exp_cat


@pytest.mark.parametrize("e", [
    {"target_i": 0, "source_j": 1, "in_susp": True, "v3_evaluated": True,
     "pair_evaluated": True, "pair_hit": None, "v3_hit": True},
    {"target_i": 0, "source_j": 1, "in_susp": False, "v3_evaluated": True,
     "pair_evaluated": True, "pair_hit": True, "v3_hit": True},
    {"target_i": 0, "source_j": 1, "in_susp": True, "v3_evaluated": True,
     "pair_evaluated": False, "pair_hit": False, "v3_hit": True},
    {"target_i": 0, "source_j": 1, "in_susp": True, "v3_evaluated": False,
     "pair_evaluated": False, "pair_hit": None, "v3_hit": True},
    {"target_i": 0, "source_j": 1, "in_susp": True, "v3_evaluated": True,
     "pair_evaluated": False, "pair_hit": None, "v3_hit": None},
])
def test_illegal_states_raise(e):
    from aionx.diagnostics.diag01_dual_channel import classify_edge
    with pytest.raises(ValueError):
        classify_edge(e)


def test_illegal_merge_semantics_raise():
    from aionx.diagnostics.diag01_dual_channel import merge_rule_lag2
    with pytest.raises(ValueError):
        merge_rule_lag2(0, {0}, True, None, pair_evaluated=False)   # ph not None
    with pytest.raises(ValueError):
        merge_rule_lag2(0, set(), True, True, pair_evaluated=True)   # not in susp
    with pytest.raises(ValueError):
        merge_rule_lag2(0, {0}, None, True, pair_evaluated=True)     # pe requires bool
    # v3 not evaluated edge -> None
    assert merge_rule_lag2(0, {0}, None, None, pair_evaluated=False) is None


# ---------------------------------------------------------------- P6 static fixture + masks
def test_static_fixture_exact_report():
    from aionx.diagnostics.diag01_static_fixture import build_static_fixture, fixture_report
    fx = build_static_fixture()
    rep = fixture_report()
    exp = fx["expected"]
    assert rep["categories"] == exp["categories"], rep["categories"]
    assert rep["confusion"] == exp["confusion"], rep["confusion"]
    assert rep["v3_overridden_TP"] == exp["v3_overridden_TP"]
    assert rep["v3_overridden_FP"] == exp["v3_overridden_FP"]
    assert rep["fp_breakdown"] == exp["fp_breakdown"], rep["fp_breakdown"]
    assert rep["run_fp_attribution"] == exp["run_fp_attribution"]
    # prune layer (DeepSeek R12 8137328427): audit-expected True but pruned -> merged False
    pruned_edges = [e for e in fx["edges"] if e["pruned"]]
    assert len(pruned_edges) == exp["pruned_edges_in_U_v3"] == 1
    pe0 = pruned_edges[0]
    assert pe0["target_i"] == 4 and pe0["source_j"] == 1
    assert pe0["audited_decision_expected"] is True
    assert pe0["merge_rule_expected"] is False and pe0["merged"] is False
    assert pe0["prune_margin"] == 2.5 and pe0["decision_source"] == "pruned"
    assert pe0["category"] == "both"   # category is audit-channel state, prune is separate bool field
    assert rep["merge_rule_violations"] == 0
    assert rep["n_edges_in_U_v3"] == 16
    assert rep["n_edges_pair_evaluated"] == 6
    assert rep["assertions"]["fp_neither_zero"] is True
    assert rep["assertions"]["mask_equals_edge_set"] is True
    # every edge in U_v3 counted exactly once
    assert sum(rep["categories"].values()) == fx["execution"]["D"] * (fx["execution"]["D"] - 1)
    # v3_overridden edges are merged=False
    for e in fx["edges"]:
        if e["category"] == "v3_overridden":
            assert e["merged"] is False and e["merged_evaluated"] is True
            assert e["in_susp"] is True and e["pair_hit"] is False and e["v3_hit"] is True
    # excluded reasons sum to U_all - n_edges_pair_evaluated
    exc = fx["execution"]["excluded_reason_counts"]
    assert sum(exc.values()) + rep["n_edges_pair_evaluated"] == 20


def test_fixture_masks_rebuilt_from_edges_exact_set():
    from aionx.diagnostics.diag01_dual_channel import edges_to_matrices, classify_edges
    from aionx.diagnostics.diag01_static_fixture import build_static_fixture
    fx = build_static_fixture()
    edges, D = fx["edges"], fx["execution"]["D"]
    mats = edges_to_matrices(edges, D)
    for ch, key in (("v3", "v3_evaluated"), ("pair", "pair_evaluated"), ("merged", "v3_evaluated")):
        mask_set = set(zip(*np.nonzero(mats["masks"][ch])))
        edge_set = {(e["target_i"], e["source_j"]) for e in edges if e[key]}
        assert mask_set == edge_set, ch
        n_eval = sum(1 for e in edges if e[key])
        assert int(mats["masks"][ch].sum()) == n_eval
    cats = classify_edges(edges)
    assert len(cats["not_pair_evaluated"]) == 4
    assert sorted(e["v3_hit"] for e in cats["not_pair_evaluated"]) == [False, False, True, True]
    assert len(cats["v3_overridden"]) == 1
    assert len(cats["not_evaluated"]) == 4


def test_edges_to_matrices_rejects_duplicate_or_bad_edge():
    from aionx.diagnostics.diag01_dual_channel import edges_to_matrices
    from aionx.diagnostics.diag01_static_fixture import build_static_fixture
    fx = build_static_fixture()
    edges = fx["edges"]
    with pytest.raises(ValueError):
        edges_to_matrices(edges + [edges[0]], fx["execution"]["D"])
    bad = dict(edges[0])
    bad["target_i"], bad["source_j"] = 1, 1
    with pytest.raises(ValueError):
        edges_to_matrices([bad], fx["execution"]["D"])


# ---------------------------------------------------------------- P7 N4 schema
def _rec(**kw):
    base = {"family": "N0", "seed": 1, "target_i": 0, "source_j": 1,
            "merged_evaluated": True, "merged": False,
            "pair_evaluated": True, "pair_hit": False,
            "v3_evaluated": True, "v3_hit": False, "truth_label": False}
    base.update(kw)
    return base


def test_n4_missing_evaluated_field_raises():
    from aionx.diagnostics.diag01_n4_analysis import edge_fp_table
    r = _rec()
    del r["merged_evaluated"]
    with pytest.raises(ValueError):
        edge_fp_table([r], use="merged")


def test_n4_na_hit_not_defaulted_false():
    from aionx.diagnostics.diag01_n4_analysis import edge_fp_table, focus_descriptive_contrast
    # unevaluated must carry hit=None; value False is a schema error
    with pytest.raises(ValueError):
        edge_fp_table([_rec(merged_evaluated=False, merged=False)], use="merged")
    # unevaluated rows excluded from denominator
    rows = edge_fp_table([
        _rec(merged_evaluated=True, merged=True, target_i=9, source_j=7),
        _rec(merged_evaluated=False, merged=None, target_i=9, source_j=7),
        _rec(merged_evaluated=False, merged=None, target_i=0, source_j=1),
    ], use="merged")
    assert len(rows) == 1
    assert rows[0]["tested"] == 1 and rows[0]["fp"] == 1
    con = focus_descriptive_contrast([
        _rec(merged_evaluated=True, merged=True, target_i=9, source_j=7),
        _rec(merged_evaluated=False, merged=None, target_i=9, source_j=7),
    ], use="merged")
    assert con["focus_stats"]["tested"] == 1 and con["focus_stats"]["fp"] == 1


def test_n4_evaluated_true_requires_bool_hit():
    from aionx.diagnostics.diag01_n4_analysis import edge_fp_table
    with pytest.raises(ValueError):
        edge_fp_table([_rec(merged_evaluated=True, merged=None)], use="merged")
    with pytest.raises(ValueError):
        edge_fp_table([_rec(pair_evaluated=True, pair_hit=None)], use="pair")
    with pytest.raises(ValueError):
        edge_fp_table([_rec(pair_evaluated=False, pair_hit=True)], use="pair")


# ---------------------------------------------------------------- P7 adapter (pure, no v9 run)
def test_execution_from_trace_pure():
    from aionx.diagnostics.diag01_v9_adapter import execution_from_trace
    from aionx.diagnostics.diag01_dual_channel import dual_channel_audit
    D, L = 4, 2
    s = [0.0, 0.0, 5.0, 5.0]          # susp={2,3} (m=2)
    r1 = {"round": 1, "sources": [0],
          "v3_lag2": np.array([[False, False, False, False]] * 4),
          "merged_lag2": None,
          "log_lag2": {(2, 0): 4.1, (3, 0): 1.0},
          "n_pair_tests": 2, "pair_nodes": [2, 3], "n_tests": 8}
    r2 = {"round": 2, "sources": [1],
          "v3_lag2": np.array([[False] * 4 for _ in range(4)]),
          "merged_lag2": None,
          "log_lag2": {(2, 1): 0.2, (3, 1): 5.2},
          "n_pair_tests": 2, "pair_nodes": [2, 3], "n_tests": 8}
    # v3 hits: (2,0)=T, (0,1)=T, (1,0)=F, (1,1) diag, etc.
    V1 = np.zeros((D, D), bool); V1[2, 0] = True
    V2 = np.zeros((D, D), bool); V2[0, 1] = True
    r1["v3_lag2"] = V1; r2["v3_lag2"] = V2
    S_final = np.zeros((L, D, D), bool)
    # merged: (2,0) pair hit T->correct T; (3,0) pair miss -> T; wait: set truth below
    S_final[1, 2, 0] = True   # pair hit
    S_final[1, 3, 0] = False  # pair miss
    S_final[1, 2, 1] = False  # pair miss
    S_final[1, 3, 1] = True   # pair hit
    S_final[1, 0, 1] = True   # v3 preserved
    # (1,0) v3 F -> merged False; (1,2) etc unaudited zero
    trace = {"D": D, "L": L, "lags": (1, 2), "audit_triggered": True,
             "s": s, "ac_tau": 1.0, "audit_t": 3.9,
             "picks_round1": [0], "picks_expanded": [1], "rounds": [r1, r2],
             "stage": "expanded", "S_final": S_final, "self_loop_decisions": {},
             "n_pair_tests_total": 4, "excluded_reason_counts": None}
    ex = execution_from_trace(trace)
    assert ex["audited_sources"] == [0, 1]
    assert ex["susp"] == [2, 3]
    assert ex["pair_evaluated_edges"] == [(2, 0), (3, 0), (2, 1), (3, 1)]
    assert ex["pair_scores"][(2, 0)] == 4.1
    # excluded: U_all=12, audited 6, pe 4, non-susp i for j=0: i=1; j=1:i=0 -> 2
    exc = ex["excluded_reason_counts"]
    assert exc["source_not_audited"] == 6
    assert exc["pair_not_in_susp"] == 2
    assert sum(exc.values()) + 4 == 12
    assert ex["v3_lag2_hits"] == [(0, 1), (2, 0)]
    # merged hits from S_final for audited sources
    assert (2, 0) in ex["merged_lag2_hits"] and (3, 1) in ex["merged_lag2_hits"]
    # audit integration: merge rule violations must be 0 for legal trace
    truth = np.zeros((L, D, D), bool)
    truth[1, 2, 0] = True; truth[1, 3, 1] = True; truth[1, 0, 1] = True
    rep = dual_channel_audit(ex, truth)
    assert rep["merge_rule_violations"] == 0
    assert rep["n_edges_in_U_v3"] == 6 and rep["n_edges_pair_evaluated"] == 4
    cats = rep["categories"]
    # (2,0): pe ph T vh T -> both; (3,0): pe ph F vh F -> neither;
    # (2,1): pe ph F vh F -> neither; (3,1): pe ph T vh F -> pair_only;
    # (1,0): i not susp, v3 F -> neither; (0,1): i not susp, v3 T -> v3_only
    assert cats["both"] == 1 and cats["pair_only"] == 1 and cats["v3_only"] == 1
    assert cats["neither"] == 3 and cats["v3_overridden"] == 0 and cats["not_pair_evaluated"] == 0


# ---------------------------------------------------------------- misc metadata
def test_generator_header_version_is_v05():
    head = (PROTO / "make_seed_manifest.py").read_text(encoding="utf-8")[:400]
    assert "protocol v0.5" in head
    assert "protocol v0.3" not in head


def test_candidate_constants_are_tbd():
    c = json.loads((PROTO / "candidate_constants.json").read_text(encoding="utf-8"))
    s = json.dumps(c, ensure_ascii=False)
    for k in ("tol_rel", "rcond", "atol", "rtol"):
        assert k in s
    assert "candidate_TBD" in s
