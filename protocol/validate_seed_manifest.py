#!/usr/bin/env python3
"""Independent validator for protocol/seed_manifest.json (AI-MATH-00.24-DIAG-01).

STATUS: written for static review only; not a test/experiment.

Design constraints (GPT 8137184232 P5):
  * MUST NOT import or call protocol/make_seed_manifest.py (no build_manifest()).
  * Recomputes every count from the raw committed JSON bytes:
      - canonical bytes check: json.dumps(parsed, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")) UTF-8 == raw bytes;
      - per block: seed_values == [seed_base + 100*i], cells' i0/i1 map to seeds,
        n_cells / n_per_cell / unique_seed_count / cell_seed_assignments /
        unique_seeds_used_by_cells;
      - pairwise disjoint blocks; zero overlap with historical frozen sets
        (400001; 440001; 500001+100i i<40; 530001+100i i<40;
         560001+1000i i<20);
      - totals: 79 cells, 1460 cell-seed assignments, 85 unique seeds;
      - deepseek_blind: exactly 5 unique seeds [730001..730401], 8 families,
        40 cell-seed assignments, doubao_must_not_run is True;
      - manifest["assertions"] must equal independently recomputed values;
      - file SHA-256 matches seed_manifest.sha256 text;
      - optional git blob SHA-1 ("git hash-object" style) match.
All failure modes raise ManifestValidationError with a concrete message.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_TOTAL_CELLS = 79
EXPECTED_TOTAL_ASSIGNMENTS = 1460
EXPECTED_TOTAL_UNIQUE = 85
FAMS = tuple(f"N{i}" for i in range(8))
HIST_PILOT = {400001}
HIST_CALIB_V12 = set(range(500001, 500001 + 100 * 40, 100))
HIST_VALDEV_V12 = set(range(530001, 530001 + 100 * 40, 100))
HIST_HOLDOUT = set(range(560001, 560001 + 1000 * 20, 1000))
HIST_EXTRA_440001 = {440001}
HISTORICAL = HIST_PILOT | HIST_CALIB_V12 | HIST_VALDEV_V12 | HIST_HOLDOUT | HIST_EXTRA_440001
BLOCK_EXPECT = {
    "core_noise_sigma": {"cells": 24, "assignments": 480, "unique": 20, "base": 700001},
    "noise_decomposition": {"cells": 32, "assignments": 640, "unique": 20, "base": 710001},
    "block_structure": {"cells": 9, "assignments": 180, "unique": 20, "base": 720001},
    "distribution_stress": {"cells": 6, "assignments": 120, "unique": 20, "base": 740001},
    "deepseek_blind": {"cells": 8, "assignments": 40, "unique": 5, "base": 730001},
}


class ManifestValidationError(ValueError):
    pass


def _fail(msg: str) -> None:
    raise ManifestValidationError(msg)


def git_blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def validate_manifest_bytes(raw: bytes, sha256_text: str | None = None,
                            expected_git_blob_sha1: str | None = None) -> dict:
    """Validate raw manifest JSON bytes; return computed summary or raise."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail(f"manifest is not valid UTF-8: {exc}")
    try:
        m = json.loads(text)
    except json.JSONDecodeError as exc:
        _fail(f"manifest is not valid JSON: {exc}")
    if not isinstance(m, dict):
        _fail("manifest root must be an object")

    # 1) canonical bytes
    canon = json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if canon != raw:
        _fail("manifest file bytes are not canonical JSON (sort_keys/separators/ensure_ascii)")
    sha = hashlib.sha256(raw).hexdigest()
    if sha256_text is not None:
        cols = sha256_text.strip().split()
        if len(cols) != 2 or cols[1] != "seed_manifest.json":
            _fail(f"seed_manifest.sha256 format invalid: {sha256_text!r}")
        if cols[0] != sha:
            _fail(f"seed_manifest.sha256 mismatch: file says {cols[0]}, computed {sha}")
    if expected_git_blob_sha1 is not None:
        gb = git_blob_sha1(raw)
        if expected_git_blob_sha1 != gb:
            _fail(f"git blob SHA-1 mismatch: expected {expected_git_blob_sha1}, computed {gb}")

    if m.get("manifest_version") != "DIAG-01-v0.4":
        _fail(f"unexpected manifest_version: {m.get('manifest_version')!r}")
    if m.get("milestone") != "AX-MATH-00.24-DIAG-01":
        _fail(f"unexpected milestone: {m.get('milestone')!r}")

    blocks = m.get("blocks")
    if not isinstance(blocks, dict):
        _fail("manifest.blocks missing or not an object")
    if set(blocks) != set(BLOCK_EXPECT):
        _fail(f"block set mismatch: got {sorted(blocks)}, expected {sorted(BLOCK_EXPECT)}")

    blocksets: dict[str, set[int]] = {}
    computed_blocks: dict[str, dict] = {}
    total_cells = 0
    total_assignments = 0
    for name, exp in BLOCK_EXPECT.items():
        b = blocks[name]
        if not isinstance(b, dict):
            _fail(f"block {name} is not an object")
        for key in ("seed_rule", "seed_base", "seed_values", "n_per_cell", "pairing",
                    "rng_derivation", "cells", "n_cells", "unique_seed_count",
                    "unique_seed_values", "cell_seed_assignments",
                    "unique_seeds_used_by_cells"):
            if key not in b:
                _fail(f"block {name} missing key {key}")
        base = int(b["seed_base"])
        if base != exp["base"]:
            _fail(f"block {name} seed_base {base} != expected {exp['base']}")
        sv = [int(x) for x in b["seed_values"]]
        if sv != [base + 100 * i for i in range(len(sv))]:
            _fail(f"block {name} seed_values are not seed_base+100*i")
        if len(sv) != exp["unique"]:
            _fail(f"block {name} unique seed count {len(sv)} != expected {exp['unique']}")
        if len(set(sv)) != len(sv):
            _fail(f"block {name} seed_values contain duplicates")
        if [int(x) for x in b["unique_seed_values"]] != sv:
            _fail(f"block {name} unique_seed_values != seed_values")
        if int(b["unique_seed_count"]) != len(sv):
            _fail(f"block {name} unique_seed_count stale")
        cells = b["cells"]
        if not isinstance(cells, list) or len(cells) != exp["cells"]:
            _fail(f"block {name} cell count {len(cells) if isinstance(cells, list) else 'NA'} "
                  f"!= expected {exp['cells']}")
        if int(b["n_cells"]) != len(cells):
            _fail(f"block {name} n_cells != len(cells)")
        union: set[int] = set()
        assignments = 0
        for idx, c in enumerate(cells):
            for key in ("cell_id", "i0", "i1"):
                if key not in c:
                    _fail(f"block {name} cell[{idx}] missing {key}")
            i0, i1 = int(c["i0"]), int(c["i1"])
            if i0 < 0 or i1 < i0 or i1 >= len(sv):
                _fail(f"block {name} cell[{idx}] illegal i0/i1 = {i0}/{i1}")
            n_cell = i1 - i0 + 1
            if n_cell != int(b["n_per_cell"]):
                _fail(f"block {name} cell[{idx}] seed count {n_cell} != n_per_cell {b['n_per_cell']}")
            union.update(base + 100 * i for i in range(i0, i1 + 1))
            assignments += n_cell
        if set(sv) != union:
            _fail(f"block {name} cell seeds do not cover unique_seed_values")
        if assignments != exp["assignments"]:
            _fail(f"block {name} assignments {assignments} != expected {exp['assignments']}")
        if int(b["cell_seed_assignments"]) != assignments:
            _fail(f"block {name} cell_seed_assignments stale")
        if int(b["unique_seeds_used_by_cells"]) != len(union):
            _fail(f"block {name} unique_seeds_used_by_cells stale")
        blocksets[name] = union
        computed_blocks[name] = {"cells": len(cells), "assignments": assignments,
                                 "unique": len(union), "base": base}
        total_cells += len(cells)
        total_assignments += assignments

    # 2) disjointness
    names = sorted(blocksets)
    for a in range(len(names)):
        for b_ in range(a + 1, len(names)):
            inter = blocksets[names[a]] & blocksets[names[b_]]
            if inter:
                _fail(f"blocks {names[a]} and {names[b_]} overlap: {sorted(inter)[:5]}")
    allseeds = set().union(*blocksets.values())
    if len(allseeds) != EXPECTED_TOTAL_UNIQUE:
        _fail(f"unique seeds across blocks = {len(allseeds)} != {EXPECTED_TOTAL_UNIQUE}")
    if total_cells != EXPECTED_TOTAL_CELLS:
        _fail(f"total cells = {total_cells} != {EXPECTED_TOTAL_CELLS}")
    if total_assignments != EXPECTED_TOTAL_ASSIGNMENTS:
        _fail(f"total assignments = {total_assignments} != {EXPECTED_TOTAL_ASSIGNMENTS}")
    for nm, hset in (("pilot_400001", HIST_PILOT), ("historical", HISTORICAL),
                     ("calibration_v12", HIST_CALIB_V12), ("validation_dev_v12", HIST_VALDEV_V12),
                     ("holdout", HIST_HOLDOUT), ("extra_440001", HIST_EXTRA_440001)):
        inter = allseeds & hset
        if inter:
            _fail(f"overlap with historical set {nm}: {sorted(inter)[:5]}")

    # 3) deepseek_blind specifics
    bl = blocks["deepseek_blind"]
    if [int(x) for x in bl["seed_values"]] != [730001 + 100 * i for i in range(5)]:
        _fail("deepseek_blind seed_values must be [730001..730401]")
    if bl.get("doubao_must_not_run") is not True:
        _fail("deepseek_blind.doubao_must_not_run must be True")
    fams = sorted(str(c.get("family")) for c in bl["cells"])
    if fams != sorted(FAMS):
        _fail(f"deepseek_blind families mismatch: {fams}")
    if bl["cell_seed_assignments"] != 40 or len(blocksets["deepseek_blind"]) != 5:
        _fail("deepseek_blind must be 5 unique seeds x 8 families = 40 assignments")

    # 4) assertions block must carry independently recomputed values
    a = m.get("assertions")
    if not isinstance(a, dict):
        _fail("manifest.assertions missing")
    computed_assertions = {
        "unique_seed_values_across_blocks": len(allseeds),
        "total_cell_seed_assignments": total_assignments,
        "min_seed": min(allseeds),
        "max_seed": max(allseeds),
        "overlap_across_blocks": 0,
        "overlap_with_historical": 0,
        "overlap_with_pilot_400001": 0,
        "overlap_with_calibration_v12_500001": 0,
        "overlap_with_validation_dev_v12_530001": 0,
        "overlap_with_holdout_560001": 0,
        "deepseek_blind_unique_seeds": len(blocksets["deepseek_blind"]),
        "deepseek_blind_cell_seed_assignments": int(bl["cell_seed_assignments"]),
    }
    for k, v in computed_assertions.items():
        if k not in a:
            _fail(f"assertions missing key {k}")
        if a[k] != v:
            _fail(f"assertions[{k}] = {a[k]!r} != recomputed {v!r}")
    extra = set(a) - set(computed_assertions)
    if extra:
        _fail(f"assertions has unknown/unverifiable keys: {sorted(extra)}")

    return {
        "ok": True,
        "sha256": sha,
        "git_blob_sha1": git_blob_sha1(raw),
        "bytes": len(raw),
        "blocks": computed_blocks,
        "total_cells": total_cells,
        "total_assignments": total_assignments,
        "unique_seeds": len(allseeds),
        "min_seed": min(allseeds),
        "max_seed": max(allseeds),
        "deepseek_blind": {"unique_seeds": len(blocksets["deepseek_blind"]),
                           "families": len(bl["cells"]),
                           "assignments": int(bl["cell_seed_assignments"])},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "seed_manifest.json"))
    ap.add_argument("--sha-file", default=str(Path(__file__).resolve().parent / "seed_manifest.sha256"))
    ap.add_argument("--git-blob-sha1", default=None)
    args = ap.parse_args()
    raw = Path(args.manifest).read_bytes()
    sha_text = Path(args.sha_file).read_text(encoding="utf-8") if args.sha_file else None
    try:
        rep = validate_manifest_bytes(raw, sha_text, args.git_blob_sha1)
    except ManifestValidationError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
