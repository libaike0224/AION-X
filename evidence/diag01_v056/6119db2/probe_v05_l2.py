#!/usr/bin/env python3
"""Doubao L2 isolated probe for DIAG-01 v0.5.1 adapter (GPT R12).

Seeds: 999011-999020 (declared probe seeds, zero overlap with all protocol/
historical/holdout/blind sets). N0-equivalent synthetic generator only.
CPU numpy path (4090 container, GPU not used by this code).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "AION-X"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_24_statcal as S  # noqa: E402
from aionx.envs import null_families as nf  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import AUDIT_T  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.diagnostics.diag01_v9_adapter import run_v9_with_trace  # noqa: E402
from aionx.diagnostics.diag01_dual_channel import build_edge_records, build_report  # noqa: E402

PROBE_SEEDS = list(range(999011, 999021))
HIST = ({400001} | {440001 + 100 * i for i in range(20)}
        | set(range(500001, 500001 + 100 * 40, 100))
        | set(range(530001, 530001 + 100 * 40, 100))
        | set(range(560001, 560001 + 1000 * 20, 1000))
        | set(range(700001, 700001 + 100 * 20, 100))
        | set(range(710001, 710001 + 100 * 20, 100))
        | set(range(720001, 720001 + 100 * 20, 100))
        | set(range(730001, 730001 + 100 * 5, 100))
        | set(range(740001, 740001 + 100 * 20, 100)))
assert not (set(PROBE_SEEDS) & HIST), sorted(set(PROBE_SEEDS) & HIST)


def main() -> int:
    t0 = time.time()
    sp = nf.SPECS["N0"]
    D, m, h, so = int(sp["D"]), int(sp["m"]), float(sp["h"]), float(sp["sigma_obs"])
    truth2 = nf.truth_mask(D)[1]
    inter = S._inter_dict(D, m, h, so)
    out = {"probe_seeds": PROBE_SEEDS, "family": "N0-equivalent",
           "params": {"D": D, "m": m, "h": h, "sigma_obs": so,
                      "N_WINDOW": S.N_WINDOW, "N_EXTRA": S.N_EXTRA, "T_EP": S.T_EP,
                      "audit_t": float(AUDIT_T), "budget": S.B0,
                      "prune_delta": float(PRUNE_DELTA)},
           "python": platform.python_version(), "numpy": np.__version__,
           "device": "CPU (numpy; GPU not used)", "records": []}
    for seed in PROBE_SEEDS:
        ts = time.time()
        eps = nf.sample_passive(D, m, h, so, 0, S.N_WINDOW + S.N_EXTRA, S.T_EP, seed=int(seed))
        res = run_v9_with_trace(
            None, eps[:S.N_WINDOW], eps[S.N_WINDOW:], inter, obs_dim=D, lags=(1, 2),
            ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
            audit_threshold=AUDIT_THRESHOLD, audit_t=float(AUDIT_T), budget=S.B0,
            ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
            prune_delta=PRUNE_DELTA, verify=True)
        trace, execution, ver, run = res["trace"], res["execution"], res["verification"], res["run"]
        Sfin = np.asarray(run["S"], bool)
        edges = build_edge_records(execution, truth2)
        rep = build_report(edges, D, truth2, execution=execution)
        # per-edge comparison: evaluated merged vs real S_final[1,i,j]
        mism = 0
        checked = 0
        lag2_merged = []
        for e in edges:
            if not e.get("v3_evaluated", False):
                continue
            i, j = int(e["target_i"]), int(e["source_j"])
            checked += 1
            if bool(e["merged"]) != bool(Sfin[1, i, j]):
                mism += 1
        for i, j in zip(*np.nonzero(Sfin[1])):
            if i != j:
                lag2_merged.append([int(i), int(j)])
        rec = {
            "seed": int(seed),
            "verification": ver,
            "verification_all_true": bool(all(ver.values())),
            "stage": run.get("stage"),
            "audit": bool(run.get("audit")),
            "picks_round1": list(run.get("picks_round1", [])),
            "picks_expanded": list(run.get("picks_expanded", [])),
            "n_pair_tests": int(run.get("n_pair_tests", 0)),
            "n_pruned": int(run.get("n_pruned", 0)),
            "n_pruned_raw": rep.get("n_pruned_raw"),
            "prune_counts": rep.get("prune_counts"),
            "n_pruned_lag2_total": rep.get("n_pruned_lag2_total"),
            "n_pruned_lag2_audited": rep.get("n_pruned_lag2_audited"),
            "n_pruned_lag2_source_not_audited": rep.get("n_pruned_lag2_source_not_audited"),
            "pruned_lag2_audited_events": rep.get("pruned_lag2_audited_events"),
            "source_not_audited_pruned_edges": rep.get("source_not_audited_pruned_edges"),
            "prune_ledger_identity_ok": rep.get("prune_ledger_identity_ok"),
            "pruned_edges": run.get("pruned_edges", []),
            "S_final_lag2_cross_edges": lag2_merged,
            "adapter_edges_checked": checked,
            "adapter_merged_vs_Sfinal_mismatches": mism,
            "merge_rule_violations": int(rep["merge_rule_violations"]),
            "categories": rep["categories"],
            "n_edges_in_U_v3": int(rep["n_edges_in_U_v3"]),
            "n_edges_pair_evaluated": int(rep["n_edges_pair_evaluated"]),
            "excluded_reason_counts": execution["excluded_reason_counts"],
            "seconds": round(time.time() - ts, 3),
        }
        out["records"].append(rec)
        print(json.dumps({k: rec[k] for k in ("seed", "verification_all_true", "stage",
                                               "n_pruned", "adapter_edges_checked",
                                               "adapter_merged_vs_Sfinal_mismatches",
                                               "merge_rule_violations")}, ensure_ascii=False),
              flush=True)
    out["summary"] = {
        "n_seeds": len(PROBE_SEEDS),
        "n_verification_all_true": int(sum(r["verification_all_true"] for r in out["records"])),
        "total_edge_mismatches": int(sum(r["adapter_merged_vs_Sfinal_mismatches"] for r in out["records"])),
        "total_merge_rule_violations": int(sum(r["merge_rule_violations"] for r in out["records"])),
        "n_runs_with_prune": int(sum(r["n_pruned"] > 0 for r in out["records"])),
        "sum_n_pruned_raw": int(sum(r["n_pruned_raw"] for r in out["records"])),
        "sum_n_pruned_lag2_total": int(sum(r["n_pruned_lag2_total"] for r in out["records"])),
        "sum_n_pruned_lag2_audited": int(sum(r["n_pruned_lag2_audited"] for r in out["records"])),
        "sum_n_pruned_lag2_source_not_audited": int(sum(r["n_pruned_lag2_source_not_audited"] for r in out["records"])),
        "all_prune_ledger_identity_ok": bool(all(r["prune_ledger_identity_ok"] for r in out["records"])),
        "seconds": round(time.time() - t0, 3),
    }
    p = Path("/root/autodl-tmp/aionx_audit/probe_v056_p2/probe_results_v056_p2.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(out["summary"], ensure_ascii=False), "FILE", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
