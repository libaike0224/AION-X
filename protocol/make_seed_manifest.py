#!/usr/bin/env python3
"""AX-MATH-00.24-DIAG-01 seed manifest generator (protocol v0.5; manifest_version DIAG-01-v0.4).

Deterministic generator for `protocol/seed_manifest.json`.
Canonicalization: json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
encoded UTF-8; file == canonical bytes; sha256(file) == canonical sha256.

Each cell maps to seeds via block-level `seed_base` + 100*i for i in [i0..i1],
and block-level `seed_values` enumerates every seed value explicitly.
All seeds diagnostic-only / non-confirmatory. Historical blocks never reused:
400001; 500001+100i i0..39; 530001+100i i0..39; 560001+1000i i0..19.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FAMS = [f"N{i}" for i in range(8)]
PILOT = {400001}
CALIBRATION_V12 = set(range(500001, 500001 + 100 * 40, 100))       # CONSUMED
VALIDATION_DEV_V12 = set(range(530001, 530001 + 100 * 40, 100))    # CONSUMED
HOLDOUT = set(range(560001, 560001 + 1000 * 20, 1000))             # SEALED
HISTORICAL = PILOT | CALIBRATION_V12 | VALIDATION_DEV_V12 | HOLDOUT
DIAG_TAG = "diagnostic-only; non-confirmatory; new block"


def _seeds(base: int, i0: int, i1: int) -> list[int]:
    return [base + 100 * i for i in range(i0, i1 + 1)]


def build_manifest() -> dict:
    blocks = {}

    cells = []
    for f in FAMS:
        for s in (0.0, 0.1, 0.3):
            cells.append({"cell_id": f"core|{f}|sigma={s}", "family": f, "sigma_obs": s,
                          "i0": 0, "i1": 19, "executor": "doubao",
                          "purpose": "D1/D2/D3 core null-family sizing & sigma sweep",
                          "isolation": DIAG_TAG})
    blocks["core_noise_sigma"] = {
        "seed_rule": "700001+100*i, i=0..19", "seed_base": 700001,
        "seed_values": _seeds(700001, 0, 19), "n_per_cell": 20,
        "pairing": "CRN across sigma per family; runs independent",
        "rng_derivation": "numpy.random.default_rng(seed); permutation rng default_rng(seed+7)",
        "cells": cells,
        "n_cells": len(cells),
    }

    cells = []
    for f in FAMS:
        for mode in ("none", "x_only", "y_only", "both"):
            cells.append({"cell_id": f"noisedecomp|{f}|{mode}", "family": f, "noise_mode": mode,
                          "sigma_obs": 0.0 if mode == "none" else 0.1,
                          "i0": 0, "i1": 19, "executor": "doubao",
                          "purpose": "D3 noise placement decomposition (EIV vs response noise)",
                          "isolation": DIAG_TAG})
    blocks["noise_decomposition"] = {
        "seed_rule": "710001+100*i, i=0..19", "seed_base": 710001,
        "seed_values": _seeds(710001, 0, 19), "n_per_cell": 20,
        "pairing": "CRN across noise modes per family; runs independent",
        "rng_derivation": "numpy.random.default_rng(seed); permutation rng default_rng(seed+7)",
        "cells": cells,
        "n_cells": len(cells),
    }

    cells = []
    for G in (8, 16, 32, 64):
        cells.append({"cell_id": f"block|G={G},m=2,n_do_ep=1", "G": G, "m": 2, "n_do_ep": 1,
                      "i0": 0, "i1": 19, "executor": "doubao",
                      "purpose": "D4 block-count sweep at fixed test count (m=2)",
                      "isolation": DIAG_TAG})
    for m in (3, 4, 6):
        cells.append({"cell_id": f"block|G=16,m={m},n_do_ep=1", "G": 16, "m": m, "n_do_ep": 1,
                      "i0": 0, "i1": 19, "executor": "doubao",
                      "purpose": "D4 test-count sweep at fixed G=16", "isolation": DIAG_TAG})
    for m in (2, 4):
        cells.append({"cell_id": f"block|G=16,m={m},n_do_ep=4", "G": 16, "m": m, "n_do_ep": 4,
                      "i0": 0, "i1": 19, "executor": "doubao",
                      "purpose": "D4 multiple independent do episodes vs single do episode",
                      "isolation": DIAG_TAG})
    blocks["block_structure"] = {
        "seed_rule": "720001+100*i, i=0..19", "seed_base": 720001,
        "seed_values": _seeds(720001, 0, 19), "n_per_cell": 20,
        "pairing": "CRN across G/m/n_do_ep; report per cell only (no pooling cells as independent evidence); paired differences by same seed allowed",
        "rng_derivation": "numpy.random.default_rng(seed); permutation rng default_rng(seed+7)",
        "cells": cells,
        "n_cells": len(cells),
    }

    cells = []
    for st in ("skew", "heavy_tail_t3", "heteroskedastic", "time_varying_var",
               "outlier_episode_x5", "block_heterogeneity_passive_vs_do"):
        cells.append({"cell_id": f"stress|{st}", "stress_type": st,
                      "i0": 0, "i1": 19, "executor": "doubao",
                      "purpose": "D4 distribution/block stress on known null generator",
                      "isolation": DIAG_TAG})
    blocks["distribution_stress"] = {
        "seed_rule": "740001+100*i, i=0..19", "seed_base": 740001,
        "seed_values": _seeds(740001, 0, 19), "n_per_cell": 20,
        "pairing": "CRN across stress types by index; separate runs",
        "rng_derivation": "numpy.random.default_rng(seed)",
        "cells": cells,
        "n_cells": len(cells),
    }

    cells = []
    for f in FAMS:
        cells.append({"cell_id": f"blind|{f}", "family": f,
                      "i0": 0, "i1": 4, "executor": "deepseek",
                      "purpose": "DeepSeek independent procedural-blind recheck subset",
                      "isolation": "programmatic blind only (same container/filesystem); doubao must not run or read results"})
    blocks["deepseek_blind"] = {
        "seed_rule": "730001+100*i, i=0..4 (5 unique seeds x 8 families = 40 cell-seed assignments)",
        "seed_base": 730001, "seed_values": _seeds(730001, 0, 4), "n_per_cell": 5,
        "pairing": "same 5 seeds reused across families (CRN); only 5 independent seeds per family",
        "rng_derivation": "numpy.random.default_rng(seed)",
        "owner": "DeepSeek", "doubao_must_not_run": True,
        "isolation_level": "programmatic-blind-not-physically-isolated",
        "cells": cells,
        "n_cells": len(cells),
    }

    blocksets = {}
    for name, b in blocks.items():
        base = int(b["seed_base"])
        sv = [int(x) for x in b["seed_values"]]
        assert sv == [base + 100 * i for i in range(len(sv))]
        ss = set()
        for c in b["cells"]:
            cs = [base + 100 * i for i in range(int(c["i0"]), int(c["i1"]) + 1)]
            assert all(x in sv for x in cs)
            ss.update(cs)
        # v0.4: per-block counts required by GPT 8136814088
        b["unique_seed_count"] = len(sv)
        b["unique_seed_values"] = sv
        b["cell_seed_assignments"] = sum((int(c["i1"]) - int(c["i0"]) + 1) for c in b["cells"])
        b["unique_seeds_used_by_cells"] = len(ss)
        assert len(ss) == len(sv), (name, len(ss), len(sv))
        blocksets[name] = ss
    names = list(blocksets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (blocksets[names[i]] & blocksets[names[j]]), (names[i], names[j])
    allseeds = set().union(*blocksets.values())
    assert not (allseeds & PILOT), sorted(allseeds & PILOT)
    assert not (allseeds & CALIBRATION_V12), sorted(allseeds & CALIBRATION_V12)
    assert not (allseeds & VALIDATION_DEV_V12), sorted(allseeds & VALIDATION_DEV_V12)
    assert not (allseeds & HOLDOUT), sorted(allseeds & HOLDOUT)
    assert not (allseeds & HISTORICAL), sorted(allseeds & HISTORICAL)
    assert not (blocksets["deepseek_blind"] & (PILOT | CALIBRATION_V12 | VALIDATION_DEV_V12 | HOLDOUT))
    assignments = sum((int(c["i1"]) - int(c["i0"]) + 1) for b in blocks.values() for c in b["cells"])

    return {
        "manifest_version": "DIAG-01-v0.4",
        "milestone": "AX-MATH-00.24-DIAG-01",
        "status": "DRAFT_FOR_GPT_REVIEW_NOT_FROZEN",
        "usage": "diagnostic-only / non-confirmatory; not calibration/validation/holdout; not for threshold changes",
        "created_utc": "2026-12-28",
        "canonicalization": "json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':')) UTF-8; file == canonical bytes",
        "common_random_numbers": {
            "enabled": True,
            "note": "Same numeric seed reused across conditions within a block by design; conditions are separate runs; cross-block reuse forbidden; intra-block CRN means cells must be reported per cell and not pooled as independent evidence.",
        },
        "forbidden_historical_blocks": [
            "400001 (pilot exploratory)",
            "500001+100*i i=0..39 (v1.2 calibration, CONSUMED)",
            "530001+100*i i=0..39 (v1.2 validation-dev, CONSUMED)",
            "560001+1000*i i=0..19 (holdout, SEALED)",
        ],
        "blocks": blocks,
        "assertions": {
            "unique_seed_values_across_blocks": len(allseeds),
            "total_cell_seed_assignments": assignments,
            "min_seed": min(allseeds),
            "max_seed": max(allseeds),
            "overlap_across_blocks": 0,
            "overlap_with_historical": 0,
            "overlap_with_pilot_400001": 0,
            "overlap_with_calibration_v12_500001": 0,
            "overlap_with_validation_dev_v12_530001": 0,
            "overlap_with_holdout_560001": 0,
            "deepseek_blind_unique_seeds": len(blocksets["deepseek_blind"]),
            "deepseek_blind_cell_seed_assignments": sum(
                (int(c["i1"]) - int(c["i0"]) + 1) for c in blocks["deepseek_blind"]["cells"]),
        },
    }


def canonical_bytes(m: dict) -> bytes:
    return json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    m = build_manifest()
    b = canonical_bytes(m)
    (root / "protocol" / "seed_manifest.json").write_bytes(b)
    h = hashlib.sha256(b).hexdigest()
    (root / "protocol" / "seed_manifest.sha256").write_text(f"{h}  seed_manifest.json\n", encoding="utf-8")
    print(json.dumps({"sha256": h, "bytes": len(b), "assertions": m["assertions"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
