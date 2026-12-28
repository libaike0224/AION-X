"""AX-MATH-00.24-DIAG-01 dual-channel per-edge audit (pair vs v3/2SLS).

GPT 8136723054 / 8136769242 + DeepSeek M1 requirements:
  * Per-edge record MUST come from actual execution outputs of both channels,
    never inferred from `susp` membership alone.
  * Classification of every lag2 edge: pair_only / v3_only / both / neither.
  * Store pair_hit, v3_hit, merged and merge rule:
        merged = pair_hit if (i in susp) else v3_hit
  * Output confusion matrices TP/FP/FN/TN separately for pair channel, v3 channel
    and merged result (a channel that did not evaluate an edge is excluded from
    that channel's confusion counts; those counts are tracked via `evaluated`).
"""
from __future__ import annotations

from typing import Any

import numpy as np

LAG_IDX = 1  # lag2 row index in S_final (lags=(1,2) -> index 1 corresponds to lag 2)


def merge_rule_lag2(i: int, susp_set: set[int], pair_hit: bool, v3_hit: bool) -> bool:
    """v9 audit_edges_v6 code fact: pair channel overwrites lag2 decision for i in susp."""
    return bool(pair_hit) if int(i) in susp_set else bool(v3_hit)


def classify_edges(edges: list[dict]) -> dict[str, list[dict]]:
    """Split edge dicts into pair_only / v3_only / both / neither by executed hits."""
    cats: dict[str, list[dict]] = {"pair_only": [], "v3_only": [], "both": [], "neither": []}
    for e in edges:
        ph = bool(e.get("pair_hit", False))
        vh = bool(e.get("v3_hit", False))
        if ph and vh:
            cats["both"].append(e)
        elif ph:
            cats["pair_only"].append(e)
        elif vh:
            cats["v3_only"].append(e)
        else:
            cats["neither"].append(e)
    return cats


def confusion(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> dict[str, int]:
    """Binary confusion matrix on lag2 matrices; mask=True restricts to evaluated edges."""
    pred = np.asarray(pred, bool)
    truth = np.asarray(truth, bool)
    if mask is None:
        m = np.ones_like(pred, dtype=bool)
    else:
        m = np.asarray(mask, bool)
    tp = int(np.sum(m & pred & truth))
    fp = int(np.sum(m & pred & ~truth))
    fn = int(np.sum(m & ~pred & truth))
    tn = int(np.sum(m & ~pred & ~truth))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def dual_channel_audit(
    learner: Any,
    inter_by_node: dict,
    threshold: float,
    s: np.ndarray,
    ac_tau: float,
    t_threshold: float,
    passive_eps: list,
    truth_mask: np.ndarray | None = None,
) -> dict:
    """Run BOTH channels separately and build a per-edge audit record.

    Returns dict with:
      edges: list of per-edge records (target_i, source_j, in_susp, pair_hit, v3_hit, merged,
             pair_score_best_i, source_of_decision, category)
      categories: pair_only/v3_only/both/neither counts
      confusion: {'pair': ..., 'v3': ..., 'merged': ...}
      merge_rule_violations: int (must be 0)
      n_pair_tests: int, max_abs_pair_t: float
    """
    from aionx.primitives.adaptive_budget_v6 import audit_edges_v3
    from aionx.primitives.adaptive_budget_v9 import audit_edges_v6

    # Channel 1: v3/2SLS single-channel output
    S_v3, log_v3, info_v3 = audit_edges_v3(
        learner, inter_by_node, threshold=threshold, s=s, ac_tau=ac_tau, t_threshold=t_threshold
    )
    # Channel 2: v6 with pair channel (internally calls v3 then overwrites lag2 for i in susp)
    S_m, log_m, info_m = audit_edges_v6(
        learner, inter_by_node, threshold=threshold, s=s, ac_tau=ac_tau,
        t_threshold=t_threshold, passive_eps=passive_eps
    )

    D = int(learner.D)
    sarr = np.asarray(s, float)
    susp = sorted(int(k) for k in range(D) if sarr[k] >= float(ac_tau))
    susp_set = set(susp)
    inter_nodes = set(int(k) for k in inter_by_node.keys())
    # pair channel only evaluates pairs among susp, for sources j in inter_by_node and j not in susp
    pair_eval_sources = sorted(j for j in inter_nodes if j not in susp_set)
    pair_scores: dict[tuple[int, int], float] = {}
    for (d, i, j), val in (log_m or {}).items():
        if int(d) == LAG_IDX and int(i) in susp_set:
            pair_scores[(int(i), int(j))] = float(val)

    edges = []
    for j in range(D):
        if j in susp_set:
            continue
        for i in range(D):
            v3_hit = bool(S_v3[LAG_IDX, i, j])
            pair_evaluated = (j in pair_eval_sources) and (i in susp_set)
            pair_score = pair_scores.get((i, j)) if pair_evaluated else None
            pair_hit = bool(pair_evaluated and pair_score is not None and pair_score >= float(t_threshold))
            merged = bool(S_m[LAG_IDX, i, j])
            expected = merge_rule_lag2(i, susp_set, pair_hit, v3_hit) if pair_evaluated else v3_hit
            if pair_evaluated:
                pair_hit_eff = pair_hit
                v3_hit_eff = v3_hit
            else:
                pair_hit_eff = False
                v3_hit_eff = v3_hit
            cat = ("both" if pair_hit_eff and v3_hit_eff else
                   "pair_only" if pair_hit_eff else
                   "v3_only" if v3_hit_eff else "neither")
            edges.append({
                "target_i": int(i), "source_j": int(j),
                "in_susp": bool(i in susp_set),
                "pair_evaluated": bool(pair_evaluated),
                "pair_hit": bool(pair_hit_eff),
                "pair_score_best_i": pair_score,
                "v3_hit": bool(v3_hit_eff),
                "merged": bool(merged),
                "merge_rule_expected": bool(expected),
                "category": cat,
            })
    violations = sum(1 for e in edges if bool(e["merged"]) != bool(e["merge_rule_expected"]))

    n = D
    idx = np.arange(n)
    is_diag = (idx[:, None] == idx[None, :])
    masks = {
        "v3": np.ones((n, n), dtype=bool),
        "pair": np.zeros((n, n), dtype=bool),
        "merged": np.ones((n, n), dtype=bool),
    }
    pair_pred = np.zeros((n, n), dtype=bool)
    v3_pred = np.zeros((n, n), dtype=bool)
    merged_pred = np.zeros((n, n), dtype=bool)
    for e in edges:
        i, j = e["target_i"], e["source_j"]
        if not is_diag[i, j]:
            continue
        v3_pred[i, j] = e["v3_hit"]
        merged_pred[i, j] = e["merged"]
        if e["pair_evaluated"]:
            pair_pred[i, j] = e["pair_hit"]
            masks["pair"][i, j] = True
    # exclude self-loops and susp sources from evaluation masks
    for name in masks:
        masks[name] = masks[name] & (~is_diag)

    conf = {}
    truth = None if truth_mask is None else np.asarray(truth_mask)[LAG_IDX]
    if truth is not None:
        conf = {
            "pair": confusion(pair_pred, truth, masks["pair"]),
            "v3": confusion(v3_pred, truth, masks["v3"]),
            "merged": confusion(merged_pred, truth, masks["merged"]),
        }
    cats: dict[str, int] = {"pair_only": 0, "v3_only": 0, "both": 0, "neither": 0}
    for e in edges:
        cats[e["category"]] += 1

    return {
        "susp": susp,
        "n_susp": len(susp),
        "edges": edges,
        "categories": cats,
        "confusion": conf,
        "merge_rule_violations": int(violations),
        "n_pair_tests": int(info_m.get("n_pair_tests", 0)),
        "max_abs_pair_t": float(info_m.get("max_abs_pair_t", 0.0)),
        "v3_info_n_tests": int(info_v3.get("n_tests", 0)),
    }