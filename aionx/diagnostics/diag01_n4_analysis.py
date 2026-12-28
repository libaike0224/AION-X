"""AX-MATH-00.24-DIAG-01 D1-N4 uniform edge analysis (v0.5 schema-strict).

STATUS: written for static review only; not executed.

v0.5 (GPT 8137184232 §四.3 / 8137260608 P7): input schema MUST carry explicit
per-channel evaluated flags. Missing flags or hits are schema errors; an
unevaluated edge (evaluated=False, hit=None) is excluded from that channel's
denominator and is NEVER defaulted to a negative prediction (no `.get(use, False)`).

Record schema (one dict per edge in U_v3; produced by diag01_dual_channel.build_edge_records):
    {
      "family": str, "seed": int, "source_j": int, "target_i": int,
      "pair": [a, b] | None,
      "v3_evaluated": bool, "v3_hit": bool | None,
      "pair_evaluated": bool, "pair_hit": bool | None,
      "merged_evaluated": bool, "merged": bool | None,
      "truth_label": bool | None,
      "e_i": float | None, "cond_X": float | None, "rank_X": int | None,
      "p": int | None, "sv_min": float | None, "pinv_dropped": int | None,
      "n": int | None, "block_cond": float | None
    }
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _hit_key(use: str) -> str:
    if use not in ("merged", "pair", "v3"):
        raise ValueError(f"unknown channel use={use!r}; expected 'merged' | 'pair' | 'v3'")
    return {"merged": "merged", "pair": "pair_hit", "v3": "v3_hit"}[use]


def _eval_state(r: dict, use: str) -> bool:
    """Return evaluated flag; raise schema error if missing/malformed."""
    ek = f"{use}_evaluated"
    hk = _hit_key(use)
    if ek not in r:
        raise ValueError(f"schema error: record missing {ek!r} (family={r.get('family')}, "
                         f"seed={r.get('seed')}, i={r.get('target_i')}, j={r.get('source_j')})")
    ev = r[ek]
    if not isinstance(ev, (bool, np.bool_)):
        raise ValueError(f"schema error: {ek} must be bool, got {type(ev).__name__}")
    ev = bool(ev)
    if hk not in r:
        raise ValueError(f"schema error: record missing hit key {hk!r}")
    hit = r[hk]
    if ev:
        if not isinstance(hit, (bool, np.bool_)):
            raise ValueError(f"schema error: {hk} must be bool when {ek}=True, got {hit!r}")
    else:
        if hit is not None:
            raise ValueError(f"schema error: {hk} must be None when {ek}=False, got {hit!r}")
    return ev


def edge_fp_table(records: Iterable[dict], use: str = "merged") -> list[dict]:
    """Uniform FP counts and denominators over explicitly evaluated edges only."""
    agg: dict[tuple[str, int, int], dict] = defaultdict(lambda: {"tested": 0, "fp": 0})
    hk = _hit_key(use)
    for r in records:
        if not _eval_state(r, use):
            continue
        key = (str(r["family"]), int(r["target_i"]), int(r["source_j"]))
        agg[key]["tested"] += 1
        if bool(r[hk]):
            agg[key]["fp"] += 1
    rows = []
    for (fam, i, j), v in sorted(agg.items(), key=lambda kv: (-kv[1]["fp"] / max(kv[1]["tested"], 1), kv[0])):
        ci = wilson(v["fp"], v["tested"])
        rows.append({
            "family": fam, "target_i": i, "source_j": j,
            "fp": int(v["fp"]), "tested": int(v["tested"]),
            "fp_rate": (v["fp"] / v["tested"]) if v["tested"] else None,
            "wilson95": list(ci) if ci else None,
        })
    return rows


def focus_descriptive_contrast(
    records: Iterable[dict],
    focus: tuple[int, int] = (9, 7),
    use: str = "merged",
) -> dict:
    """Pre-declared descriptive contrast for (9,7); never used as confirmatory test."""
    recs = [r for r in records if _eval_state(r, use)]
    ft, fs = int(focus[0]), int(focus[1])
    hk = _hit_key(use)
    foc = [r for r in recs if int(r["target_i"]) == ft and int(r["source_j"]) == fs]
    other = [r for r in recs if not (int(r["target_i"]) == ft and int(r["source_j"]) == fs)]

    def _rate(rs):
        k = sum(1 for r in rs if bool(r[hk]))
        n = len(rs)
        ci = wilson(k, n)
        return {"fp": int(k), "tested": int(n), "rate": (k / n) if n else None,
                "wilson95": list(ci) if ci else None}

    return {
        "focus": [ft, fs], "use": use,
        "focus_stats": _rate(foc),
        "other_edges_stats": _rate(other),
        "note": "descriptive only; pre-registered; no confirmatory claim",
    }


def conditioning_summary(records: Iterable[dict]) -> dict:
    """Summarise condition number / rank / dropped singular values for focus vs others."""
    def _summ(rs, key):
        vals = [float(r.get(key)) for r in rs if r.get(key) is not None and np.isfinite(r.get(key))]
        if not vals:
            return None
        a = np.asarray(vals, float)
        return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
                "max": float(a.max()), "p95": float(np.quantile(a, 0.95))}

    recs = list(records)
    return {
        "cond_X_all": _summ(recs, "cond_X"),
        "cond_X_focus_9_7": _summ([r for r in recs if int(r.get("target_i", -1)) == 9 and int(r.get("source_j", -1)) == 7], "cond_X"),
        "rank_deficient_count": int(sum(1 for r in recs if r.get("rank_X") is not None and r.get("p") is not None and int(r["rank_X"]) < int(r["p"]))),
        "pinv_dropped_positive_count": int(sum(1 for r in recs if (r.get("pinv_dropped") or 0) > 0)),
    }
