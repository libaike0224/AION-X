"""AX-MATH-00.24-DIAG-01 v0.5 real v9 execution adapter (trace + verified replay).

v0.5.3: trace records pruned_round1/pruned_round2 separately while keeping the
merged pruned_edges list identical to the production run for verification;
passive no-audit prune path labels its single pass as round1.
v0.5.5: trace prune tuple boundary is strict: validate raw types/finite before
filtering lag1/self-loop; no lossy int/float coercion.
v0.5.6: record prune raw/lag2/lag1-selfloop counts in execution so n_pruned
semantics stay explicit (trace n_pruned remains raw record count).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from aionx.primitives.adaptive_budget import BUDGET
from aionx.primitives.adaptive_budget_v2 import prune_passive_columns
from aionx.primitives.adaptive_budget_v3 import (clean_parents_ok_v3,
                                                 count_high_ac_additions_v3,
                                                 unverified_high_ac_edges_v3)
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD, confound_trigger_v2
from aionx.primitives.adaptive_budget_v6 import (AUDIT_T, audit_edges_v3)
from aionx.primitives.adaptive_budget_v9 import adapt_triggered_adaptive_v9, audit_edges_v6
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD
from aionx.primitives.ebce import EBCELearner
from aionx.primitives.ebce_active import edge_margins, refit_with_structure
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP, risk_coverage_scores, select_probes


def _lag2_log(log: dict) -> dict[tuple[int, int], float]:
    return {(int(i), int(j)): float(v) for (d, i, j), v in log.items() if int(d) == 1}


def _replay_v9_with_trace(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                          lags=(1,), ridge: float = 1e-6,
                          ac_threshold: float = AC_THRESHOLD,
                          cc_threshold: float = CC_THRESHOLD,
                          audit_threshold: float = AUDIT_THRESHOLD,
                          audit_t: float = AUDIT_T,
                          budget: int = BUDGET, ac_tau: float = AC_TAU,
                          cov_bonus: float = COV_BONUS, temp: float = TEMP,
                          prune_delta: float = 0.0) -> dict:
    D = int(obs_dim)
    plist = list(passive_window)
    learner = EBCELearner(D, lags=tuple(lags), ridge=float(ridge))
    if prev_S is not None:
        learner.S = np.array(prev_S, dtype=bool)
    learner.fit(plist)
    audit, s, ac_raw, cc = confound_trigger_v2(learner, plist, cc_threshold=cc_threshold)
    L = int(learner.L)
    trace: dict[str, Any] = {
        "D": D, "L": L, "lags": tuple(int(x) for x in learner.lags),
        "audit_triggered": bool(audit), "s": [float(x) for x in s],
        "ac_tau": float(ac_tau), "audit_t": float(audit_t),
        "picks_round1": [], "picks_expanded": [],
        "stage": "passive", "rounds": [], "self_loop_decisions": {},
        "n_pair_tests_total": 0, "coverage_forced": False,
        "certified_round1": None, "audit_log": None,
        "pruned_edges": [], "n_pruned": 0,
        "pruned_round1": [], "pruned_round2": [],
        "max_abs_pair_t": 0.0, "n_iv_tests": 0,
    }
    if not audit:
        extended = plist + list(extra_passive)
        learner.fit(extended)
        S_final = np.array(learner.S, dtype=bool)
        if prune_delta > 0.0:
            S_final, remp = prune_passive_columns(learner, S_final, extended, set(), prune_delta)
            trace["pruned_edges"] = [[int(d), int(i), int(j_), float(m)]
                                     for (d, i, j_, m) in remp]
            trace["pruned_round1"] = [[int(d), int(i), int(j_), float(m)]
                                      for (d, i, j_, m) in remp]
            trace["n_pruned"] = len(remp)
        trace["S_final"] = S_final
        return trace

    margins = edge_margins(learner, plist)
    score = risk_coverage_scores(learner, s, margins, ac_tau=ac_tau, cov_bonus=cov_bonus, temp=temp)
    picks_r1 = [int(j) for j in select_probes(score, int(budget))]
    sub1 = {int(j): list(inter_by_node[int(j)]) for j in picks_r1}
    S1, log1, info1 = audit_edges_v6(learner, sub1, threshold=audit_threshold, s=s,
                                     ac_tau=ac_tau, t_threshold=audit_t, passive_eps=plist)
    V1, _vlog1, _vinfo1 = audit_edges_v3(learner, sub1, threshold=audit_threshold, s=s,
                                         ac_tau=ac_tau, t_threshold=audit_t)
    trace["picks_round1"] = list(picks_r1)
    trace["rounds"].append({
        "round": 1, "sources": list(picks_r1),
        "merged_lag2": (S1[1].copy() if L >= 2 else None),
        "v3_lag2": (V1[1].copy() if L >= 2 else None),
        "log_lag2": _lag2_log(log1),
        "n_pair_tests": int(info1.get("n_pair_tests", 0)),
        "pair_nodes": [int(k) for k in info1.get("pair_nodes", [])],
        "n_tests": int(info1.get("n_tests", 0)),
    })
    trace["n_pair_tests_total"] += int(info1.get("n_pair_tests", 0))
    trace["max_abs_pair_t"] = max(trace["max_abs_pair_t"], float(info1.get("max_abs_pair_t", 0.0)))
    trace["n_iv_tests"] += int(info1.get("n_tests", 0))
    own_all = {k_: tuple(v_) for k_, v_ in info1["own_t"].items()}
    audited = set(picks_r1)
    if prune_delta > 0.0:
        S1, _rem1 = prune_passive_columns(learner, S1, plist, audited, prune_delta)
        trace["pruned_edges"].extend([[int(d), int(i), int(j_), float(m)]
                                      for (d, i, j_, m) in _rem1])
        trace["pruned_round1"].extend([[int(d), int(i), int(j_), float(m)]
                                       for (d, i, j_, m) in _rem1])
    additions = count_high_ac_additions_v3(learner.S, S1, s, cc_threshold)
    unverified = unverified_high_ac_edges_v3(S1, s, audited, cc_threshold)
    parents_ok = clean_parents_ok_v3(S1, s, ac_tau, cc_threshold)
    certified = bool(parents_ok and not unverified)
    trace["certified_round1"] = certified
    coverage_forced = False
    if certified and L >= 2:
        coverage_forced = True
    trace["coverage_forced"] = bool(coverage_forced)
    if certified and not coverage_forced:
        stage = "round1"
        S_final, log = S1, dict(log1)
        picks_exp: list[int] = []
    else:
        stage = "expanded"
        doubt_cols = sorted({int(j) for (_, j) in unverified})
        picks_exp = [int(j) for j in range(D)
                     if int(j) not in audited and (float(s[j]) < float(ac_tau) or int(j) in doubt_cols)]
        sub2 = {int(j): list(inter_by_node[int(j)]) for j in picks_exp}
        S2, log2, info2 = audit_edges_v6(learner, sub2, threshold=audit_threshold, s=s,
                                         ac_tau=ac_tau, t_threshold=audit_t, passive_eps=plist)
        V2, _vlog2, _vinfo2 = audit_edges_v3(learner, sub2, threshold=audit_threshold, s=s,
                                             ac_tau=ac_tau, t_threshold=audit_t)
        trace["picks_expanded"] = list(picks_exp)
        trace["rounds"].append({
            "round": 2, "sources": list(picks_exp),
            "merged_lag2": (S2[1].copy() if L >= 2 else None),
            "v3_lag2": (V2[1].copy() if L >= 2 else None),
            "log_lag2": _lag2_log(log2),
            "n_pair_tests": int(info2.get("n_pair_tests", 0)),
            "pair_nodes": [int(k) for k in info2.get("pair_nodes", [])],
            "n_tests": int(info2.get("n_tests", 0)),
        })
        trace["n_pair_tests_total"] += int(info2.get("n_pair_tests", 0))
        trace["max_abs_pair_t"] = max(trace["max_abs_pair_t"], float(info2.get("max_abs_pair_t", 0.0)))
        trace["n_iv_tests"] += int(info2.get("n_tests", 0))
        for k_, v_ in info2["own_t"].items():
            if k_ not in own_all or v_[0] > own_all[k_][0]:
                own_all[k_] = tuple(v_)
        S_final = np.array(S1, dtype=bool)
        for j in picks_exp:
            S_final[:, :, j] = S2[:, :, j]
        audited_all = audited | set(picks_exp)
        if prune_delta > 0.0:
            S_final, _rem2 = prune_passive_columns(learner, S_final, plist, audited_all, prune_delta)
            trace["pruned_edges"].extend([[int(d), int(i), int(j_), float(m)]
                                          for (d, i, j_, m) in _rem2])
            trace["pruned_round2"].extend([[int(d), int(i), int(j_), float(m)]
                                           for (d, i, j_, m) in _rem2])
        trace["n_pruned"] = len(trace["pruned_edges"])
        log = dict(log1)
        log.update(log2)
    self_loop_decisions: dict[str, dict] = {}
    for (d_idx, i_), (abst, st, jj) in sorted(own_all.items()):
        new_val = bool(float(abst) >= float(audit_t))
        old_val = bool(S_final[d_idx, i_, i_])
        S_final[d_idx, i_, i_] = new_val
        self_loop_decisions[f"{int(d_idx)},{int(i_)},{int(i_)}"] = {
            "abs_t": float(abst), "t": float(st), "j": int(jj),
            "old": bool(old_val), "new": bool(new_val)}
        log[(int(d_idx), int(i_), int(i_))] = float(st)
    trace["stage"] = stage
    trace["S_final"] = S_final
    trace["self_loop_decisions"] = self_loop_decisions
    trace["audit_log"] = {f"{int(k[0])},{int(k[1])},{int(k[2])}": float(v) for k, v in log.items()}
    trace["_additions"] = int(additions)
    return trace


def _trace_prune_lag2_counts(trace: dict, key: str, D: int) -> tuple[list[list], dict]:
    """Strict raw trace prune tuple validation + explicit filter counts."""
    out: list[list] = []
    raw = filtered_lag1 = filtered_selfloop = 0
    for item in trace.get(key, []) or []:
        raw += 1
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise ValueError(f"trace {key} item must be [d,i,j,margin], got {item!r}")
        d_, i_, j_, m_ = item
        for name, v in (("d", d_), ("i", i_), ("j", j_)):
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"trace {key} {name} must be integer scalar, got {v!r}")
        if isinstance(m_, (bool, np.bool_)) or not isinstance(m_, (int, float, np.integer, np.floating)):
            raise ValueError(f"trace {key} margin must be numeric scalar, got {m_!r}")
        mf = float(m_)
        if not math.isfinite(mf):
            raise ValueError(f"trace {key} margin must be finite, got {m_!r}")
        d_i, i_i, j_i = int(d_), int(i_), int(j_)
        if d_i not in (0, 1):
            raise ValueError(f"trace {key} d must be 0 or 1, got {d_!r}")
        if not (0 <= i_i < D and 0 <= j_i < D):
            raise ValueError(f"trace {key} index out of range [0,{D}): ({i_},{j_})")
        if d_i == 0:
            filtered_lag1 += 1
        elif i_i == j_i:
            filtered_selfloop += 1
        else:
            out.append([d_i, i_i, j_i, mf])
    if raw != filtered_lag1 + filtered_selfloop + len(out):
        raise AssertionError(f"trace {key} prune raw count invariant violated")
    return out, {"raw_records": int(raw), "filtered_lag1": int(filtered_lag1),
                 "filtered_selfloop": int(filtered_selfloop), "lag2_edges": int(len(out))}


def _trace_prune_lag2(trace: dict, key: str, D: int) -> list[list]:
    """Contract boundary v0.5.5: strictly validate raw trace prune tuples, then
    drop lag1 (d==0) and self-loops (i==j). No lossy int/float coercion."""
    out, _counts = _trace_prune_lag2_counts(trace, key, D)
    return out


def execution_from_trace(trace: dict) -> dict:
    D = int(trace["D"])
    L = int(trace["L"])
    lags = tuple(int(x) for x in trace["lags"])
    s = [float(x) for x in trace["s"]]
    ac_tau = float(trace["ac_tau"])
    susp = sorted(int(k) for k in range(D) if s[k] >= ac_tau)
    susp_set = set(susp)
    picks_r1 = [int(j) for j in trace.get("picks_round1", [])]
    picks_exp = [int(j) for j in trace.get("picks_expanded", [])]
    audited_sources = sorted(set(picks_r1) | set(picks_exp))
    by_j: dict[int, dict] = {}
    for r in trace.get("rounds", []):
        for j in r.get("sources", []):
            by_j[int(j)] = r
    v3_hits: set[tuple[int, int]] = set()
    merged_hits: set[tuple[int, int]] = set()
    pair_evaluated_edges: set[tuple[int, int]] = set()
    pair_scores: dict[tuple[int, int], float] = {}
    S_final = trace.get("S_final")
    for j in audited_sources:
        r = by_j.get(j)
        if r is None:
            continue
        if r.get("v3_lag2") is not None:
            V = np.asarray(r["v3_lag2"], bool)
            for i in range(D):
                if i != j and bool(V[i, j]):
                    v3_hits.add((int(i), int(j)))
        if S_final is not None and L >= 2:
            for i in range(D):
                if i != j and bool(np.asarray(S_final, bool)[1, i, j]):
                    merged_hits.add((int(i), int(j)))
        if j not in susp_set and len(susp) >= 2 and L == 2 and lags == (1, 2):
            for (i, jj), val in (r.get("log_lag2") or {}).items():
                if jj == j and i in susp_set and np.isfinite(float(val)):
                    pair_evaluated_edges.add((int(i), int(j)))
                    pair_scores[(int(i), int(j))] = float(val)
    reasons = {"source_not_audited": 0, "pair_not_in_susp": 0, "pair_source_in_susp": 0,
               "pair_susp_lt2": 0, "pair_channel_disabled": 0,
               "pair_regression_invalid": 0, "pair_not_evaluated_other": 0}
    for j in range(D):
        for i in range(D):
            if i == j:
                continue
            if j not in audited_sources:
                reasons["source_not_audited"] += 1
                continue
            if (i, j) in pair_evaluated_edges:
                continue
            if i not in susp_set:
                reasons["pair_not_in_susp"] += 1
            elif j in susp_set:
                reasons["pair_source_in_susp"] += 1
            elif len(susp) < 2:
                reasons["pair_susp_lt2"] += 1
            elif not (L == 2 and lags == (1, 2)):
                reasons["pair_channel_disabled"] += 1
            elif j in audited_sources:
                reasons["pair_regression_invalid"] += 1
            else:
                reasons["pair_not_evaluated_other"] += 1
    pruned_main, c_main = _trace_prune_lag2_counts(trace, "pruned_edges", D)
    pruned_r1, c_r1 = _trace_prune_lag2_counts(trace, "pruned_round1", D)
    pruned_r2, c_r2 = _trace_prune_lag2_counts(trace, "pruned_round2", D)
    trace_n_pruned = trace.get("n_pruned")
    if trace_n_pruned is not None:
        if isinstance(trace_n_pruned, (bool, np.bool_)) or not isinstance(trace_n_pruned, (int, np.integer)):
            raise ValueError(f"trace n_pruned must be integer scalar, got {trace_n_pruned!r}")
        if int(trace_n_pruned) != int(c_main["raw_records"]):
            raise ValueError(
                f"trace n_pruned={int(trace_n_pruned)} != main pruned_edges raw_records={c_main['raw_records']}"
            )
    for scope, counts in (("main", c_main), ("round1", c_r1), ("round2", c_r2)):
        if int(counts["raw_records"]) != (
            int(counts["filtered_lag1"]) + int(counts["filtered_selfloop"]) + int(counts["lag2_edges"])
        ):
            raise AssertionError(f"{scope} prune raw count invariant violated")
    prune_counts = {
        "main": c_main, "round1": c_r1, "round2": c_r2,
        "raw_records": int(c_main["raw_records"]),
        "lag1_filtered": int(c_main["filtered_lag1"]),
        "selfloop_filtered": int(c_main["filtered_selfloop"]),
        "lag2_edges": int(c_main["lag2_edges"]),
        "main_equals_round1_plus_round2": (
            int(c_main["raw_records"]) == int(c_r1["raw_records"]) + int(c_r2["raw_records"])
        ),
    }
    return {
        "D": D, "L": L, "lags": lags, "s": s, "ac_tau": ac_tau,
        "susp": susp, "t_threshold": float(trace["audit_t"]),
        "audit_triggered": bool(trace.get("audit_triggered", False)),
        "stage": trace.get("stage"),
        "picks_round1": picks_r1, "picks_expanded": picks_exp,
        "audited_sources": audited_sources,
        "v3_lag2_hits": sorted(v3_hits), "merged_lag2_hits": sorted(merged_hits),
        "pair_evaluated_edges": sorted(pair_evaluated_edges, key=lambda t: (t[1], t[0])),
        "pair_scores": {(int(i), int(j)): float(v) for (i, j), v in pair_scores.items()},
        "excluded_reason_counts": reasons,
        "pruned_lag2_edges": pruned_main,
        "pruned_lag2_edges_round1": pruned_r1,
        "pruned_lag2_edges_round2": pruned_r2,
        "n_pruned_raw": int(c_main["raw_records"]),
        "prune_counts": prune_counts,
        "self_loop_decisions": trace.get("self_loop_decisions", {}),
        "n_pair_tests_total": int(trace.get("n_pair_tests_total", 0)),
        "S_final": trace.get("S_final"),
    }


def run_v9_with_trace(prev_S, passive_window, extra_passive, inter_by_node, obs_dim: int,
                      lags=(1,), ridge: float = 1e-6,
                      ac_threshold: float = AC_THRESHOLD,
                      cc_threshold: float = CC_THRESHOLD,
                      audit_threshold: float = AUDIT_THRESHOLD,
                      audit_t: float = AUDIT_T,
                      budget: int = BUDGET, ac_tau: float = AC_TAU,
                      cov_bonus: float = COV_BONUS, temp: float = TEMP,
                      prune_delta: float = 0.0, verify: bool = True) -> dict:
    kwargs = dict(prev_S=prev_S, passive_window=passive_window, extra_passive=extra_passive,
                  inter_by_node=inter_by_node, obs_dim=obs_dim, lags=lags, ridge=ridge,
                  ac_threshold=ac_threshold, cc_threshold=cc_threshold,
                  audit_threshold=audit_threshold, audit_t=audit_t, budget=budget,
                  ac_tau=ac_tau, cov_bonus=cov_bonus, temp=temp, prune_delta=prune_delta)
    res = adapt_triggered_adaptive_v9(**kwargs)
    trace = _replay_v9_with_trace(**kwargs)
    ver: dict[str, bool] = {
        "S_equal": bool(np.array_equal(np.asarray(res["S"], bool), np.asarray(trace["S_final"], bool))),
        "stage_equal": res.get("stage") == trace.get("stage"),
        "audit_equal": bool(res.get("audit")) == bool(trace.get("audit_triggered")),
        "picks_round1_equal": list(res.get("picks_round1", [])) == list(trace.get("picks_round1", [])),
        "picks_expanded_equal": list(res.get("picks_expanded", [])) == list(trace.get("picks_expanded", [])),
        "n_pair_tests_equal": int(res.get("n_pair_tests", 0)) == int(trace.get("n_pair_tests_total", 0)),
        "self_loop_equal": res.get("self_loop_decisions", {}) == trace.get("self_loop_decisions", {}),
        "audit_log_equal": res.get("audit_log") == trace.get("audit_log"),
        "n_pruned_equal": int(res.get("n_pruned", 0)) == int(trace.get("n_pruned", 0)),
        "pruned_edges_equal": res.get("pruned_edges", []) == trace.get("pruned_edges", []),
    }
    if verify and not all(ver.values()):
        raise RuntimeError(f"v9 replay verification failed: {ver}")
    execution = execution_from_trace(trace)
    return {"trace": trace, "execution": execution, "verification": ver, "run": res}
