"""AX-MATH-00.24-DIAG-01 D1-N4 uniform edge analysis.

GPT 8136723054:
  - Report FP counts and denominators for ALL source-target combinations uniformly,
    not only (9,7).
  - (9,7) is a pre-declared descriptive contrast only, no selective enlargement.
  - Record column correlation / condition number / singular spectrum / rank for
    each regression so that any concentration can be checked for collinearity or
    ill-conditioning.

Record schema (one dict per evaluated regression or edge):
    {
      "family": str, "seed": int, "source_j": int, "target_i": int,
      "pair": [a, b], "tested": bool, "e_i": float | None,
      "pair_hit": bool, "v3_hit": bool, "merged": bool,
      "cond_X": float | None, "rank_X": int | None, "p": int | None,
      "sv_min": float | None, "pinv_dropped": int | None,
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


def edge_fp_table(records: Iterable[dict], use: str = "merged") -> list[dict]:
    """Uniform FP counts and denominators for all observed (family, target_i, source_j)."""
    agg: dict[tuple[str, int, int], dict] = defaultdict(lambda: {"tested": 0, "fp": 0})
    for r in records:
        if not r.get("tested", True):
            continue
        key = (str(r["family"]), int(r["target_i"]), int(r["source_j"]))
        agg[key]["tested"] += 1
        if bool(r.get(use, False)):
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
    recs = list(records)
    ft, fs = int(focus[0]), int(focus[1])
    foc = [r for r in recs if int(r["target_i"]) == ft and int(r["source_j"]) == fs and r.get("tested", True)]
    other = [r for r in recs if not (int(r["target_i"]) == ft and int(r["source_j"]) == fs) and r.get("tested", True)]
    def _rate(rs):
        k = sum(1 for r in rs if r.get(use))
        n = len(rs)
        ci = wilson(k, n)
        return {"fp": int(k), "tested": int(n), "rate": (k / n) if n else None, "wilson95": list(ci) if ci else None}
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