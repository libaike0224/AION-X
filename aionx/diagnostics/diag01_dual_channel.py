"""AX-MATH-00.24-DIAG-01 v0.5.6 dual-channel per-edge audit (pair vs v3/2SLS).

v0.5.6: add prune provenance ledger: every input lag2 prune event must be
partitioned into either an audited U_v3 edge record (pruned=True, margin, round)
or source_not_audited_pruned_edges detail, with no duplicates/omissions.
v0.5.4: lag2 prune interface strictly accepts d==1 only, i!=j, 0<=i,j<D;
d/i/j accept Python/NumPy integer scalars but reject bool/float/str; margin numeric finite;
duplicate prune edges rejected; round1/round2 disjoint; main==round1 U round2 with identical margins.
Lag1/self-loop filtering is adapter-boundary responsibility (tested separately).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

LAG_IDX = 1
CATEGORIES = ("pair_only", "v3_only", "both", "neither", "v3_overridden",
              "not_pair_evaluated", "not_evaluated")
PAIR_EVALUATED_CATEGORIES = ("pair_only", "both", "neither", "v3_overridden")


def merge_rule_lag2(i: int, susp_set: set[int], pair_hit: bool | None,
                    v3_hit: bool | None, pair_evaluated: bool | None = None) -> bool | None:
    pe = bool(pair_evaluated) if pair_evaluated is not None else (pair_hit is not None)
    if pe:
        if int(i) not in susp_set:
            raise ValueError("pair_evaluated=True is only legal for i in susp")
        if not isinstance(pair_hit, (bool, np.bool_)):
            raise ValueError("pair_evaluated=True requires boolean pair_hit")
        if v3_hit is None:
            return None
        return bool(pair_hit)
    if pair_hit is not None:
        raise ValueError("pair_evaluated=False requires pair_hit=None")
    if v3_hit is None:
        return None
    return bool(v3_hit)


def classify_edge(e: dict) -> str:
    v3e = e.get("v3_evaluated", e.get("v3_hit") is not None)
    pe = bool(e.get("pair_evaluated", False))
    vh = e.get("v3_hit")
    ph = e.get("pair_hit")
    if not v3e:
        if pe or vh is not None or ph is not None:
            raise ValueError("not v3_evaluated edge must carry v3_hit=None, pair_evaluated=False, pair_hit=None")
        return "not_evaluated"
    if not isinstance(vh, (bool, np.bool_)):
        raise ValueError("v3_evaluated edge requires boolean v3_hit")
    vh = bool(vh)
    if pe:
        if e.get("in_susp") is not True:
            raise ValueError("pair_evaluated=True requires in_susp=True")
        if not isinstance(ph, (bool, np.bool_)):
            raise ValueError("pair_evaluated=True requires boolean pair_hit")
        ph = bool(ph)
        if ph and vh:
            return "both"
        if ph and not vh:
            return "pair_only"
        if (not ph) and vh:
            return "v3_overridden"
        return "neither"
    if ph is not None:
        raise ValueError("pair_evaluated=False requires pair_hit=None")
    if e.get("in_susp") is True:
        return "not_pair_evaluated"
    return "v3_only" if vh else "neither"


def classify_edges(edges: list[dict]) -> dict[str, list[dict]]:
    cats: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for e in edges:
        cats[classify_edge(e)].append(e)
    return cats


def confusion(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> dict[str, int]:
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    m = np.ones_like(pred, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return {
        "tp": int(np.sum(m & pred & truth)),
        "fp": int(np.sum(m & pred & ~truth)),
        "fn": int(np.sum(m & ~pred & truth)),
        "tn": int(np.sum(m & ~pred & ~truth)),
    }


def edges_to_matrices(edges: list[dict], D: int) -> dict[str, Any]:
    D = int(D)
    seen: set[tuple[int, int]] = set()
    masks = {k: np.zeros((D, D), dtype=bool) for k in ("v3", "pair", "merged")}
    preds = {k: np.zeros((D, D), dtype=bool) for k in ("v3", "pair", "merged")}
    for e in edges:
        i, j = int(e["target_i"]), int(e["source_j"])
        if i == j or not (0 <= i < D and 0 <= j < D):
            raise ValueError(f"illegal edge (target={i}, source={j}) for D={D}")
        if (i, j) in seen:
            raise ValueError(f"duplicate edge {(i, j)}")
        seen.add((i, j))
        _ = classify_edge(e)
        if e.get("v3_evaluated", e.get("v3_hit") is not None):
            masks["v3"][i, j] = True
            preds["v3"][i, j] = bool(e["v3_hit"])
            masks["merged"][i, j] = True
            preds["merged"][i, j] = bool(e["merged"])
        if e.get("pair_evaluated", False):
            masks["pair"][i, j] = True
            preds["pair"][i, j] = bool(e["pair_hit"])
    for ch, key in (("v3", "v3_evaluated"), ("pair", "pair_evaluated"), ("merged", "v3_evaluated")):
        from_edges = {(int(e["target_i"]), int(e["source_j"]))
                      for e in edges if bool(e.get(key, e.get("v3_hit") is not None))}
        from_mask = set(zip(*np.nonzero(masks[ch])))
        if from_edges != from_mask:
            raise AssertionError(f"mask/edge set mismatch for channel {ch}: "
                                 f"{len(from_edges)} vs {len(from_mask)}")
    return {"masks": masks, "preds": preds}


def _parse_prune_item(item, D: int, label: str):
    if not isinstance(item, (list, tuple)) or len(item) != 4:
        raise ValueError(f"{label} item must be [d,i,j,margin], got {item!r}")
    d_, i_, j_, m_ = item
    for name, v in (("d", d_), ("i", i_), ("j", j_)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{label} {name} must be integer scalar (not bool/float/str), got {v!r}")
    if isinstance(m_, (bool, np.bool_)) or not isinstance(m_, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} margin must be numeric (not bool/str), got {m_!r}")
    mf = float(m_)
    if not math.isfinite(mf):
        raise ValueError(f"{label} margin must be finite, got {m_!r}")
    if int(d_) != 1:
        raise ValueError(f"{label} d must be 1 for lag2 prune interface, got {d_!r}")
    if not (0 <= int(i_) < int(D) and 0 <= int(j_) < int(D)):
        raise ValueError(f"{label} i/j out of range [0,{D}), got ({i_},{j_})")
    if int(i_) == int(j_):
        raise ValueError(f"{label} self-loop edge is illegal for lag2 prune: ({i_},{j_})")
    return int(d_), int(i_), int(j_), mf


def _parse_prune_dict(items, D: int, label: str) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for item in items or []:
        d_, i_, j_, m_ = _parse_prune_item(item, D, label)
        key = (i_, j_)
        if key in out:
            raise ValueError(f"{label} duplicate prune edge {key}")
        out[key] = m_
    return out


def _parse_prune_lists(execution: dict, D: int) -> dict[tuple[int, int], float]:
    main = _parse_prune_dict(execution.get("pruned_lag2_edges", []), D, "pruned_lag2_edges")
    r1 = _parse_prune_dict(execution.get("pruned_lag2_edges_round1", []), D, "pruned_lag2_edges_round1")
    r2 = _parse_prune_dict(execution.get("pruned_lag2_edges_round2", []), D, "pruned_lag2_edges_round2")
    both = set(r1) & set(r2)
    if both:
        raise ValueError(f"prune edge(s) present in both round1 and round2: {sorted(both)}")
    if set(main) != (set(r1) | set(r2)):
        raise ValueError("pruned_lag2_edges must equal pruned_lag2_edges_round1 U round2")
    for key in main:
        src = r1[key] if key in r1 else r2[key]
        if main[key] != src:
            raise ValueError(f"prune margin mismatch for {key}: main={main[key]} vs round={src}")
    return main


def _prune_round_map(execution: dict, D: int) -> dict[tuple[int, int], int]:
    r1 = _parse_prune_dict(execution.get("pruned_lag2_edges_round1", []), D, "pruned_lag2_edges_round1")
    r2 = _parse_prune_dict(execution.get("pruned_lag2_edges_round2", []), D, "pruned_lag2_edges_round2")
    m: dict[tuple[int, int], int] = {k: 1 for k in r1}
    m.update({k: 2 for k in r2})
    return m


def _strict_nonneg_int(v, label: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{label} must be integer scalar (not bool/float/str), got {v!r}")
    iv = int(v)
    if iv < 0:
        raise ValueError(f"{label} must be non-negative, got {v!r}")
    return iv


def _strict_edge_index(v, label: str, D: int) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{label} must be integer scalar (not bool/float/str), got {v!r}")
    iv = int(v)
    if not (0 <= iv < D):
        raise ValueError(f"{label} out of range [0,{D}), got {v!r}")
    return iv


def _validate_prune_counts(execution: dict) -> dict | None:
    """P0-A: validate raw/filtered prune counts in the consumer layer."""
    pc = execution.get("prune_counts")
    if pc is None:
        return None
    if not isinstance(pc, dict):
        raise ValueError("prune_counts must be a dict")
    for scope in ("main", "round1", "round2"):
        c = pc.get(scope)
        if not isinstance(c, dict):
            raise ValueError(f"prune_counts missing scope {scope}")
        raw = _strict_nonneg_int(c.get("raw_records"), f"prune_counts {scope}.raw_records")
        lag1 = _strict_nonneg_int(c.get("filtered_lag1"), f"prune_counts {scope}.filtered_lag1")
        selfloop = _strict_nonneg_int(c.get("filtered_selfloop"), f"prune_counts {scope}.filtered_selfloop")
        lag2 = _strict_nonneg_int(c.get("lag2_edges"), f"prune_counts {scope}.lag2_edges")
        if raw != lag1 + selfloop + lag2:
            raise ValueError(f"prune_counts {scope} raw != filtered_lag1 + filtered_selfloop + lag2_edges")
    main = {k: _strict_nonneg_int(pc["main"].get(k), f"prune_counts main.{k}")
            for k in ("raw_records", "filtered_lag1", "filtered_selfloop", "lag2_edges")}
    r1 = {k: _strict_nonneg_int(pc["round1"].get(k), f"prune_counts round1.{k}")
          for k in ("raw_records", "filtered_lag1", "filtered_selfloop", "lag2_edges")}
    r2 = {k: _strict_nonneg_int(pc["round2"].get(k), f"prune_counts round2.{k}")
          for k in ("raw_records", "filtered_lag1", "filtered_selfloop", "lag2_edges")}
    if main["raw_records"] != r1["raw_records"] + r2["raw_records"]:
        raise ValueError("prune_counts main raw_records != round1 + round2 raw_records")
    if (
        main["filtered_lag1"] != r1["filtered_lag1"] + r2["filtered_lag1"]
        or main["filtered_selfloop"] != r1["filtered_selfloop"] + r2["filtered_selfloop"]
        or main["lag2_edges"] != r1["lag2_edges"] + r2["lag2_edges"]
    ):
        raise ValueError("prune_counts main filtered/lag2 counts != round1 + round2")
    n_raw = execution.get("n_pruned_raw")
    if n_raw is not None:
        n_raw_i = _strict_nonneg_int(n_raw, "n_pruned_raw")
        if n_raw_i != main["raw_records"]:
            raise ValueError(f"n_pruned_raw={n_raw_i} != prune_counts main raw_records={main['raw_records']}")
    return pc


def build_prune_ledger(execution: dict, edges: list[dict]) -> dict:
    """P0 prune ledger: partition lag2 prune events into audited U_v3 records and
    source_not_audited_pruned_edges, failing closed on duplicates/omissions/mismatch."""
    D = int(execution["D"])
    audited = {int(j) for j in execution["audited_sources"]}
    pruned = _parse_prune_lists(execution, D)
    pruned_round = _prune_round_map(execution, D)
    edge_by_key: dict[tuple[int, int], dict] = {}
    pruned_edges: dict[tuple[int, int], dict] = {}
    for e in edges:
        if not isinstance(e, dict):
            raise ValueError(f"edge record must be a dict, got {type(e).__name__}")
        ti = _strict_edge_index(e.get("target_i"), "edge target_i", D)
        sj = _strict_edge_index(e.get("source_j"), "edge source_j", D)
        if ti == sj:
            raise ValueError(f"self-loop edge record is illegal: ({ti}, {sj})")
        key = (ti, sj)
        if key in edge_by_key:
            raise ValueError(f"duplicate edge record key {key}")
        edge_by_key[key] = e
        if bool(e.get("pruned", False)):
            pruned_edges[key] = e
    edge_by_key = {k: e for k, e in edge_by_key.items() if bool(e.get("v3_evaluated", False))}
    audited_events: list[dict] = []
    unaudited_events: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for (i, j), margin in sorted(pruned.items()):
        key = (int(i), int(j))
        if key in seen:
            raise ValueError(f"duplicate prune event {key}")
        seen.add(key)
        rnd = pruned_round[key]
        if j in audited:
            e = edge_by_key.get(key)
            if e is None:
                raise ValueError(f"audited prune event {key} missing from U_v3 edge records")
            if bool(e.get("pruned", False)) is not True:
                raise ValueError(f"audited prune event {key} not marked pruned in edge record")
            if e.get("prune_round") != rnd:
                raise ValueError(f"audited prune round mismatch for {key}: edge={e.get('prune_round')} vs ledger={rnd}")
            if e.get("prune_margin") != float(margin):
                raise ValueError(f"audited prune margin mismatch for {key}: edge={e.get('prune_margin')} vs ledger={margin}")
            audited_events.append({"target_i": int(i), "source_j": int(j),
                                   "margin": float(margin), "round": int(rnd)})
        else:
            unaudited_events.append({"target_i": int(i), "source_j": int(j),
                                     "margin": float(margin), "round": int(rnd)})
    for key, e in pruned_edges.items():
        if not bool(e.get("v3_evaluated", False)):
            raise ValueError(f"non-U_v3 edge {key} cannot carry pruned=True; use source_not_audited_pruned_edges ledger")
        if key not in pruned:
            raise ValueError(f"edge record {key} has pruned=True but is absent from input prune ledger")
        if e.get("prune_round") != pruned_round[key]:
            raise ValueError(f"pruned edge round mismatch for {key}")
        if e.get("prune_margin") != float(pruned[key]):
            raise ValueError(f"pruned edge margin mismatch for {key}")
    if set(pruned_edges) != { (ev["target_i"], ev["source_j"]) for ev in audited_events }:
        raise ValueError("pruned=True edge records do not match audited prune events")
    if len(audited_events) + len(unaudited_events) != len(pruned):
        raise ValueError("prune ledger partition is incomplete")
    return {
        "n_pruned_lag2_total": int(len(pruned)),
        "n_pruned_lag2_audited": int(len(audited_events)),
        "n_pruned_lag2_source_not_audited": int(len(unaudited_events)),
        "pruned_lag2_audited_events": audited_events,
        "source_not_audited_pruned_edges": unaudited_events,
        "prune_ledger_identity_ok": True,
    }


def build_edge_records(execution: dict, truth_lag2: np.ndarray | None = None) -> list[dict]:
    _validate_prune_counts(execution)
    D = int(execution["D"])
    audited = {int(j) for j in execution["audited_sources"]}
    susp = {int(k) for k in execution["susp"]}
    v3_hits = {(int(i), int(j)) for i, j in execution["v3_lag2_hits"]}
    merged_hits = {(int(i), int(j)) for i, j in execution["merged_lag2_hits"]}
    pair_scores = {(int(i), int(j)): float(v) for (i, j), v in execution["pair_scores"].items()}
    pair_evaluated_edges = {(int(i), int(j)) for i, j in execution["pair_evaluated_edges"]}
    t_thr = float(execution["t_threshold"])
    pruned = _parse_prune_lists(execution, D)
    pruned_round = _prune_round_map(execution, D)
    edges: list[dict] = []
    for j in range(D):
        for i in range(D):
            if i == j:
                continue
            if j not in audited:
                e = {
                    "target_i": int(i), "source_j": int(j),
                    "in_susp": bool(i in susp),
                    "v3_evaluated": False, "pair_evaluated": False, "merged_evaluated": False,
                    "pair_hit": None, "pair_score_best_i": None, "v3_hit": None, "merged": None,
                    "pruned": False, "prune_margin": None, "prune_round": None,
                    "audited_decision_expected": None, "merge_rule_expected": None,
                    "merge_rule_violation": False, "decision_source": "not_evaluated",
                    "raw_channel_state": "NA",
                    "truth_label": None if truth_lag2 is None else bool(np.asarray(truth_lag2, bool)[i, j]),
                }
                e["category"] = classify_edge(e)
                edges.append(e)
                continue
            v3_hit = (i, j) in v3_hits
            pe = (i, j) in pair_evaluated_edges
            if pe:
                score = pair_scores.get((i, j))
                if score is None:
                    raise ValueError(f"pair_evaluated edge {(i, j)} has no score")
                ph: bool | None = bool(score >= t_thr)
            else:
                score = None
                ph = None
            merged = (i, j) in merged_hits
            audited_expected = merge_rule_lag2(i, susp, ph, v3_hit, pair_evaluated=pe)
            is_pruned = (i, j) in pruned
            expected = False if (is_pruned and audited_expected is True) else audited_expected
            e = {
                "target_i": int(i), "source_j": int(j),
                "in_susp": bool(i in susp),
                "v3_evaluated": True, "pair_evaluated": bool(pe), "merged_evaluated": True,
                "pair_hit": ph, "pair_score_best_i": score,
                "v3_hit": bool(v3_hit), "merged": bool(merged),
                "pruned": bool(is_pruned),
                "prune_margin": None if not is_pruned else float(pruned[(i, j)]),
                "prune_round": None if not is_pruned else pruned_round[(i, j)],
                "audited_decision_expected": None if audited_expected is None else bool(audited_expected),
                "merge_rule_expected": None if expected is None else bool(expected),
                "merge_rule_violation": bool(merged != expected),
                "decision_source": "pruned" if is_pruned else ("pair" if pe else "v3"),
                "raw_channel_state": f"pair={'NA' if ph is None else int(ph)},"
                                     f"v3={int(v3_hit)},pruned={int(is_pruned)},merged={int(merged)}",
                "truth_label": None if truth_lag2 is None else bool(np.asarray(truth_lag2, bool)[i, j]),
            }
            e["category"] = classify_edge(e)
            edges.append(e)
    return edges


def fp_breakdown(edges: list[dict], truth_lag2: np.ndarray) -> dict[str, int]:
    truth = np.asarray(truth_lag2, bool)
    c = {"fp_from_pair_only": 0, "fp_from_2sls_only": 0, "fp_both": 0, "fp_neither": 0}
    total = 0
    for e in edges:
        if not e.get("v3_evaluated", True):
            continue
        i, j = int(e["target_i"]), int(e["source_j"])
        if bool(e["merged"]) and not bool(truth[i, j]):
            total += 1
            pe = bool(e.get("pair_evaluated", False))
            ph = e.get("pair_hit")
            vh = bool(e["v3_hit"])
            if pe and ph is True and vh:
                c["fp_both"] += 1
            elif pe and ph is True and not vh:
                c["fp_from_pair_only"] += 1
            elif (not pe) and vh:
                c["fp_from_2sls_only"] += 1
            else:
                c["fp_neither"] += 1
    if c["fp_neither"] != 0:
        raise AssertionError(f"fp_neither must be 0 under merge rule, got {c['fp_neither']}")
    if sum(c.values()) != total:
        raise AssertionError("fp_breakdown sum != merged FP total")
    c["fp_merged_total"] = total
    return c


def run_fp_attribution(edges: list[dict], truth_lag2: np.ndarray) -> dict[str, int]:
    truth = np.asarray(truth_lag2, bool)
    fb = fp_breakdown(edges, truth)
    return {
        "fp_run": int(fb["fp_merged_total"] > 0),
        "fp_from_pair_runs": int((fb["fp_from_pair_only"] + fb["fp_both"]) > 0),
        "fp_from_2sls_runs": int((fb["fp_from_2sls_only"] + fb["fp_both"]) > 0),
        "fp_from_pair_only": int(fb["fp_from_pair_only"]),
        "fp_from_2sls_only": int(fb["fp_from_2sls_only"]),
        "fp_both": int(fb["fp_both"]),
    }


def build_report(edges: list[dict], D: int, truth_lag2: np.ndarray | None = None,
                 execution: dict | None = None) -> dict:
    mats = edges_to_matrices(edges, D)
    masks, preds = mats["masks"], mats["preds"]
    cats = classify_edges(edges)
    cat_counts = {c: len(cats[c]) for c in CATEGORIES}
    conf: dict[str, Any] = {}
    if truth_lag2 is not None:
        truth = np.asarray(truth_lag2, bool)
        for ch in ("pair", "v3", "merged"):
            c = confusion(preds[ch], truth, masks[ch])
            c["denominator"] = int(masks[ch].sum())
            c["evaluated"] = int(masks[ch].sum())
            conf[ch] = c
    violations = int(sum(1 for e in edges if bool(e.get("merge_rule_violation", False))))
    ov_tp = ov_fp = 0
    if truth_lag2 is not None:
        truth = np.asarray(truth_lag2, bool)
        for e in cats["v3_overridden"]:
            if truth[int(e["target_i"]), int(e["source_j"])]:
                ov_tp += 1
            else:
                ov_fp += 1
    fb = fp_breakdown(edges, truth_lag2) if truth_lag2 is not None else None
    rfa = run_fp_attribution(edges, truth_lag2) if truth_lag2 is not None else None
    excluded = None if execution is None else dict(execution.get("excluded_reason_counts", {}))
    if execution is not None:
        prune_counts = _validate_prune_counts(execution)
        ledger = build_prune_ledger(execution, edges)
        prune_trace_counts = execution.get("prune_counts")
        n_pruned_raw = execution.get("n_pruned_raw")
        if prune_counts is not None and n_pruned_raw is None:
            raise ValueError("prune_counts present but n_pruned_raw missing")
    else:
        prune_counts = None
        audited_events = [{"target_i": int(e["target_i"]), "source_j": int(e["source_j"]),
                           "margin": None if e.get("prune_margin") is None else float(e["prune_margin"]),
                           "round": e.get("prune_round")}
                          for e in edges if bool(e.get("pruned", False))]
        ledger = {
            "n_pruned_lag2_total": int(len(audited_events)),
            "n_pruned_lag2_audited": int(len(audited_events)),
            "n_pruned_lag2_source_not_audited": 0,
            "pruned_lag2_audited_events": audited_events,
            "source_not_audited_pruned_edges": [],
            "prune_ledger_identity_ok": True,
        }
        prune_trace_counts = None
        n_pruned_raw = None
    return {
        "D": int(D),
        "n_edges_in_U_v3": int(sum(1 for e in edges if e.get("v3_evaluated", True))),
        "n_edges_pair_evaluated": int(sum(1 for e in edges if e.get("pair_evaluated", False))),
        "categories": cat_counts,
        "v3_overridden_TP": int(ov_tp), "v3_overridden_FP": int(ov_fp),
        "confusion": conf, "fp_breakdown": fb, "run_fp_attribution": rfa,
        "merge_rule_violations": violations, "excluded_reason_counts": excluded,
        "n_pruned_raw": n_pruned_raw,
        "prune_counts": prune_trace_counts,
        **ledger,
        "assertions": {
            "merge_rule_violations_zero": violations == 0,
            "mask_equals_edge_set": True,
            "fp_neither_zero": True if fb is None else fb["fp_neither"] == 0,
            "prune_ledger_identity_ok": bool(ledger["prune_ledger_identity_ok"]),
            "prune_ledger_validated": execution is not None,
            "prune_counts_consistent": (
                True if execution is None else (prune_counts is None or bool(
                    prune_counts["main"]["raw_records"] ==
                    int(prune_counts["round1"]["raw_records"]) + int(prune_counts["round2"]["raw_records"])
                ))
            ),
        },
    }


def dual_channel_audit(execution: dict, truth_mask: np.ndarray | None = None) -> dict:
    D = int(execution["D"])
    truth_lag2 = None if truth_mask is None else np.asarray(truth_mask, bool)[LAG_IDX]
    edges = build_edge_records(execution, truth_lag2)
    rep = build_report(edges, D, truth_lag2, execution=execution)
    rep["edges"] = edges
    rep["susp"] = [int(k) for k in execution["susp"]]
    rep["audited_sources"] = [int(j) for j in execution["audited_sources"]]
    rep["picks_round1"] = [int(j) for j in execution["picks_round1"]]
    rep["picks_expanded"] = [int(j) for j in execution["picks_expanded"]]
    rep["stage"] = execution.get("stage")
    rep["audit_triggered"] = bool(execution.get("audit_triggered", False))
    return rep
