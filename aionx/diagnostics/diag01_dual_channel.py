"""AX-MATH-00.24-DIAG-01 v0.5 dual-channel per-edge audit (pair vs v3/2SLS).

STATUS: written for static review only. NOT executed; per GPT 8137184232 the
current permission is L0/L1 (edit docs/protocol/code + static review), any
pytest / oracle / smoke / benchmark / diagnostic run is forbidden.

v0.5 changes (addresses GPT 8137184232 P1-P7 and DeepSeek R10 G-01/G-03):
  * P1: complete truth table for in_susp x v3_evaluated x pair_evaluated x
        pair_hit x v3_hit; `pair_hit` is None when pair is not evaluated
        (never False masquerading as a negative); `merged` is uniquely defined:
            merged = None                         if not v3_evaluated
                   = bool(pair_hit)               if pair_evaluated   (=> i in susp)
                   = bool(v3_hit)                 otherwise
        This matches the v9 code fact: audit_edges_v6 only overwrites lag2
        for i in susp when `best[i]` is finite; otherwise the v3 decision is kept.
  * P2: evaluation universe is built from the actual execution record (which
        sources were audited in round1 / expanded round), NOT from the full
        inter_by_node and NOT from the full D x D matrix. Masks are derived
        from the edge rows; set-equality assertions prove mask == edge set.
        Per-channel denominator, evaluated count and exclusion reasons reported.
  * P3: `v3_overridden` is a first-class category (i in susp, pair_evaluated,
        pair_hit=False, v3_hit=True, merged=False) and is counted separately.
  * P4: `fp_breakdown` (fp_from_pair_only / fp_from_2sls_only / fp_both /
        fp_neither) plus per-run `fp_from_pair_runs` / `fp_from_2sls_runs`;
        fp_neither is asserted to be 0 (mathematically impossible under the
        merge rule) instead of being silently omitted.
  * P6: classification is a pure function of edge dicts, so static fixtures
        can cover all six categories without running any experiment.
"""
from __future__ import annotations

from typing import Any

import numpy as np

LAG_IDX = 1  # row index of lag 2 when lags=(1,2)

# Seven-state category set (mutually exclusive over legal states).
# GPT R10: at least pair_only / v3_only / both / neither / v3_overridden /
# not_pair_evaluated (+ not_evaluated for edges outside U_v3).
CATEGORIES = ("pair_only", "v3_only", "both", "neither", "v3_overridden",
              "not_pair_evaluated", "not_evaluated")
# Categories whose edges were evaluated by the pair channel.
PAIR_EVALUATED_CATEGORIES = ("pair_only", "both", "neither", "v3_overridden")


def merge_rule_lag2(i: int, susp_set: set[int], pair_hit: bool | None,
                    v3_hit: bool | None, pair_evaluated: bool | None = None) -> bool | None:
    """v9 code fact with explicit not-evaluated semantics.

    - if v3 itself was not evaluated -> None;
    - if pair channel actually evaluated this edge (i in susp and finite best[i])
      -> pair decision overwrites v3 (pair_hit must be bool);
    - otherwise -> v3 decision is kept.
    """
    if v3_hit is None:
        return None
    pe = bool(pair_evaluated) if pair_evaluated is not None else (pair_hit is not None)
    if pe:
        if int(i) not in susp_set:
            raise ValueError("pair_evaluated=True is only legal for i in susp")
        if pair_hit is None:
            raise ValueError("pair_evaluated=True requires boolean pair_hit")
        return bool(pair_hit)
    if pair_hit is not None:
        raise ValueError("pair_evaluated=False requires pair_hit=None")
    return bool(v3_hit)


def classify_edge(e: dict) -> str:
    """Six-state category of one edge record (raises on illegal combinations)."""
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
    # rows 5/6: i in susp, pair not evaluated -> v3 decision is preserved,
    # but the state is distinct from v3_only (row 7, i not in susp).
    if e.get("in_susp") is True:
        return "not_pair_evaluated"
    return "v3_only" if vh else "neither"


def classify_edges(edges: list[dict]) -> dict[str, list[dict]]:
    """Split edge dicts into the six categories using classify_edge()."""
    cats: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for e in edges:
        cats[classify_edge(e)].append(e)
    return cats


def confusion(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> dict[str, int]:
    """Binary confusion matrix on lag2 matrix; mask=True restricts to evaluated edges."""
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if mask is None:
        m = np.ones_like(pred, dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool)
    tp = int(np.sum(m & pred & truth))
    fp = int(np.sum(m & pred & ~truth))
    fn = int(np.sum(m & ~pred & truth))
    tn = int(np.sum(m & ~pred & ~truth))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def edges_to_matrices(edges: list[dict], D: int) -> dict[str, Any]:
    """Rebuild per-channel masks/predictions from edges; assert set equality."""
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
    # Set-equality assertions: mask edge set == edge-row set for each channel.
    for ch, key in (("v3", "v3_evaluated"), ("pair", "pair_evaluated"), ("merged", "v3_evaluated")):
        from_edges = {(int(e["target_i"]), int(e["source_j"]))
                      for e in edges if bool(e.get(key, e.get("v3_hit") is not None))}
        from_mask = set(zip(*np.nonzero(masks[ch])))
        if from_edges != from_mask:
            raise AssertionError(f"mask/edge set mismatch for channel {ch}: "
                                 f"{len(from_edges)} vs {len(from_mask)}")
    return {"masks": masks, "preds": preds}


def build_edge_records(execution: dict, truth_lag2: np.ndarray | None = None) -> list[dict]:
    """Build per-edge rows for U_v3 from a real execution record (adapter output).

    U_v3 = {(i,j): i != j, j in audited_sources of this run}. Edges whose source
    was never audited are NOT included here; they are reported as excluded.
    """
    D = int(execution["D"])
    audited = [int(j) for j in execution["audited_sources"]]
    susp = {int(k) for k in execution["susp"]}
    v3_hits = {(int(i), int(j)) for i, j in execution["v3_lag2_hits"]}
    merged_hits = {(int(i), int(j)) for i, j in execution["merged_lag2_hits"]}
    pair_scores = {(int(i), int(j)): float(v) for (i, j), v in execution["pair_scores"].items()}
    pair_evaluated_edges = {(int(i), int(j)) for i, j in execution["pair_evaluated_edges"]}
    t_thr = float(execution["t_threshold"])
    pruned = {}
    for item in execution.get("pruned_lag2_edges", []) or []:
        if len(item) == 3:
            pruned[(int(item[0]), int(item[1]))] = float(item[2])
    edges: list[dict] = []
    for j in audited:
        for i in range(D):
            if i == j:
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
                "v3_evaluated": True,
                "pair_evaluated": bool(pe),
                "merged_evaluated": True,
                "pair_hit": ph,
                "pair_score_best_i": score,
                "v3_hit": bool(v3_hit),
                "merged": bool(merged),
                "pruned": bool(is_pruned),
                "prune_margin": None if not is_pruned else float(pruned[(i, j)]),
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
    """Decompose merged FP edges by channel attribution; assert fp_neither == 0.

    merged FP := v3_evaluated & merged=True & truth=False.
    Definition (set expressions):
      fp_from_pair_only = merged FP & pair_evaluated & pair_hit=True & v3_hit=False
      fp_from_2sls_only = merged FP & not pair_evaluated & v3_hit=True
      fp_both           = merged FP & pair_evaluated & pair_hit=True & v3_hit=True
      fp_neither        = merged FP & (pair_hit is not True or not pair_evaluated) & v3_hit is False
                          -> mathematically empty under the merge rule; asserted 0.
    A v3_overridden edge has merged=False and is therefore never a merged FP.
    """
    truth = np.asarray(truth_lag2, bool)
    c = {"fp_from_pair_only": 0, "fp_from_2sls_only": 0, "fp_both": 0, "fp_neither": 0}
    total = 0
    for e in edges:
        if not e.get("v3_evaluated", True):
            continue
        i, j = int(e["target_i"]), int(e["source_j"])
        t = bool(truth[i, j])
        if bool(e["merged"]) and not t:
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
    """Per-run FP attribution flags/counts (0/1) for aggregation over active runs."""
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
    """Aggregate categories / six-state counts / three confusion matrices / FP breakdown."""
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
    # v3_overridden split by truth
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
    excluded = None
    if execution is not None:
        excluded = dict(execution.get("excluded_reason_counts", {}))
    return {
        "D": int(D),
        "n_edges_in_U_v3": int(sum(1 for e in edges if e.get("v3_evaluated", True))),
        "n_edges_pair_evaluated": int(sum(1 for e in edges if e.get("pair_evaluated", False))),
        "categories": cat_counts,
        "v3_overridden_TP": int(ov_tp),
        "v3_overridden_FP": int(ov_fp),
        "confusion": conf,
        "fp_breakdown": fb,
        "run_fp_attribution": rfa,
        "merge_rule_violations": violations,
        "excluded_reason_counts": excluded,
        "assertions": {
            "merge_rule_violations_zero": violations == 0,
            "mask_equals_edge_set": True,  # enforced inside edges_to_matrices
            "fp_neither_zero": True if fb is None else fb["fp_neither"] == 0,
        },
    }


def dual_channel_audit(execution: dict, truth_mask: np.ndarray | None = None) -> dict:
    """Full audit from a real v9 execution record (see diag01_v9_adapter).

    truth_mask: (L, D, D) bool; lag2 slice used. If None, confusion/fp fields are empty.
    """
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
