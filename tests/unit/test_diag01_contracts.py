"""DIAG-01 contract tests.

STATUS: written for static review only. Per GPT 8136769242, tests MUST NOT be
executed until an explicit run permission is issued. No results are claimed here.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _oracle_imports() -> set[str]:
    src = (ROOT / "aionx" / "diagnostics" / "diag01_oracle_slow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    return imports


def test_oracle_has_no_forbidden_imports():
    imports = _oracle_imports()
    forbidden = ("aionx.primitives", "pair_diff_se", "adaptive_budget")
    bad = [m for m in imports if any(f in m for f in forbidden)]
    assert bad == [], f"oracle imports forbidden modules: {bad}"


def test_oracle_source_uses_explicit_lstsq_loop():
    src = (ROOT / "aionx" / "diagnostics" / "diag01_oracle_slow.py").read_text(encoding="utf-8")
    assert "np.linalg.lstsq" in src
    assert "np.linalg.pinv" in src
    # must not contain closed-form sufficient-statistics names from被测路径
    for name in ("_sufficient_stats", "restricted_perm_max_abs_t", "_restricted_reg", "Xtyh"):
        assert name not in src


def test_manifest_canonical_hash_and_assertions():
    raw = (ROOT / "protocol" / "seed_manifest.json").read_bytes()
    m = json.loads(raw.decode("utf-8"))
    canon = json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert canon == raw
    h = hashlib.sha256(raw).hexdigest()
    rec = (ROOT / "protocol" / "seed_manifest.sha256").read_text().split()[0]
    assert h == rec
    a = m["assertions"]
    assert a["unique_seed_values_across_blocks"] == 85
    assert a["total_cell_seed_assignments"] == 1460
    assert a["overlap_across_blocks"] == 0
    assert a["overlap_with_historical"] == 0


def test_manifest_deepseek_blind_is_5_seeds_x_8_families():
    m = json.loads((ROOT / "protocol" / "seed_manifest.json").read_text(encoding="utf-8"))
    b = m["blocks"]["deepseek_blind"]
    assert len(b["seed_values"]) == 5
    assert len(b["cells"]) == 8
    assert m["assertions"]["deepseek_blind_unique_seeds"] == 5
    assert m["assertions"]["deepseek_blind_cell_seed_assignments"] == 40
    assert b["doubao_must_not_run"] is True


def test_manifest_no_historical_overlap():
    m = json.loads((ROOT / "protocol" / "seed_manifest.json").read_text(encoding="utf-8"))
    hist = {400001}
    hist |= set(range(500001, 500001 + 4000, 100))
    hist |= set(range(530001, 530001 + 4000, 100))
    hist |= set(range(560001, 560001 + 20000, 1000))
    seeds: set[int] = set()
    for b in m["blocks"].values():
        base = int(b["seed_base"])
        for c in b["cells"]:
            seeds.update(base + 100 * i for i in range(int(c["i0"]), int(c["i1"]) + 1))
    assert seeds.isdisjoint(hist)


def test_merge_rule_and_four_classes():
    from aionx.diagnostics.diag01_dual_channel import classify_edges, merge_rule_lag2
    susp = {4, 5, 6, 7}
    assert merge_rule_lag2(5, susp, False, True) is False  # pair negative overwrites v3 positive
    assert merge_rule_lag2(5, susp, True, False) is True
    assert merge_rule_lag2(3, susp, False, True) is True
    edges = [
        {"pair_hit": True, "v3_hit": False},
        {"pair_hit": False, "v3_hit": True},
        {"pair_hit": True, "v3_hit": True},
        {"pair_hit": False, "v3_hit": False},
    ]
    cats = classify_edges(edges)
    assert list(cats) == ["pair_only", "v3_only", "both", "neither"]
    assert [len(cats[k]) for k in ("pair_only", "v3_only", "both", "neither")] == [1, 1, 1, 1]


def test_confusion_matrix_counts():
    from aionx.diagnostics.diag01_dual_channel import confusion
    pred = np.array([[False, True], [True, False]])
    truth = np.array([[False, True], [False, True]])
    # tp=1 (0,1); fp=1 (1,0); fn=1 (1,1); tn=1 (0,0)
    assert confusion(pred, truth, np.ones_like(pred, dtype=bool)) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_classify_rss_policy():
    from aionx.diagnostics.diag01_oracle_slow import classify_rss
    assert classify_rss(1.0, 1.0, 1e-12) == "ok"
    assert classify_rss(-1e-15, 1.0, 1e-12) == "floor_triggered"
    assert classify_rss(-1e-9, 1.0, 1e-12) == "bad_negative"
    assert classify_rss(0.0, 1e-30, 1e-12) == "floor_triggered"
    with pytest.raises(ValueError):
        classify_rss(1.0, 1.0, None)


def test_oracle_requires_explicit_candidates():
    from aionx.diagnostics.diag01_oracle_slow import oracle_permutation_max_abs_t
    with pytest.raises(ValueError):
        oracle_permutation_max_abs_t([], {}, [], [], n_perm=2, seed=0)


def test_candidate_constants_are_not_marked_frozen():
    c = json.loads((ROOT / "protocol" / "candidate_constants.json").read_text(encoding="utf-8"))
    assert c["status"] == "CANDIDATE_NOT_FROZEN"
    assert c["rcond"]["status"].endswith("TBD")
    assert c["rss_tol_rel"]["status"].endswith("TBD")
    assert c["tolerance"]["status"].endswith("TBD")