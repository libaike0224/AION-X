"""Static per-edge fixture for DIAG-01 v0.5 (no randomness, no v9 run).

STATUS: written for static review only; do not execute before run permission.

Covers all 8 legal rows of the truth table (in_susp x pair_evaluated x pair_hit x v3_hit)
and all 7 categories:
  row1 both, row2 pair_only, row3 v3_overridden, row4 neither,
  row5 not_pair_evaluated (v3 positive preserved), row6 not_pair_evaluated (v3 negative preserved),
  row7 v3_only, row8 neither (non-pair-evaluated region), plus not_evaluated
  (source not audited by this run).
D=5, audited sources {0,1,2,3}, susp={2,3,4}; 16 edges in U_v3, 4 unaudited.
"""
from __future__ import annotations

import numpy as np

from aionx.diagnostics.diag01_dual_channel import build_report, build_edge_records


def build_static_fixture() -> dict:
    """Return execution record, truth lag2 matrix, edges, and hand-computed expectations."""
    D = 5
    execution = {
        "D": D, "L": 2, "lags": (1, 2),
        "s": [0.0, 0.0, 5.0, 5.0, 5.0], "ac_tau": 1.0,
        "susp": [2, 3, 4],
        "t_threshold": 3.9,
        "audit_triggered": True, "stage": "expanded",
        "picks_round1": [0, 1], "picks_expanded": [2, 3],
        "audited_sources": [0, 1, 2, 3],
        # raw v3/2SLS lag2 hits
        "v3_lag2_hits": [[1, 0], [3, 0], [4, 0], [4, 1], [0, 2], [4, 2],
                         [0, 3], [2, 3]],
        # merged final lag2 hits = S_final from the real run
        "merged_lag2_hits": [[1, 0], [2, 0], [3, 1], [4, 0], [0, 2],
                             [4, 2], [0, 3], [2, 3]],
        # one post-audit prune deletion inside U_v3 (hypothetical protection gap case;
        # exercises audit->prune difference: (4,1) audit-expected True but final False)
        "pruned_lag2_edges": [[4, 1, 2.5]],
        "pair_evaluated_edges": [[2, 0], [3, 0], [4, 0], [2, 1], [3, 1], [4, 1]],
        "pair_scores": {(2, 0): 4.5, (3, 0): 1.0, (4, 0): 4.2,
                        (2, 1): 0.2, (3, 1): 5.0, (4, 1): 4.0},
        "excluded_reason_counts": {
            "source_not_audited": 4, "pair_not_in_susp": 6, "pair_source_in_susp": 4,
            "pair_susp_lt2": 0, "pair_channel_disabled": 0,
            "pair_regression_invalid": 0, "pair_not_evaluated_other": 0,
        },
        "self_loop_decisions": {}, "n_pair_tests_total": 6, "S_final": None,
    }
    truth = np.zeros((2, D, D), dtype=bool)
    # lag2 truth (row=target_i, col=source_j), audited edges only
    for (i, j) in [(1, 0), (2, 0), (3, 0),
                   (3, 1),
                   (0, 2), (1, 2), (3, 2),
                   (0, 3), (1, 3)]:
        truth[1, i, j] = True
    edges = build_edge_records(execution, truth[1])
    expected = {
        "categories": {"pair_only": 2, "v3_only": 3, "both": 2, "neither": 4,
                       "v3_overridden": 1, "not_pair_evaluated": 4, "not_evaluated": 4},
        "confusion": {
            "pair": {"tp": 2, "fp": 2, "fn": 1, "tn": 1, "denominator": 6, "evaluated": 6},
            "v3": {"tp": 4, "fp": 4, "fn": 5, "tn": 3, "denominator": 16, "evaluated": 16},
            "merged": {"tp": 5, "fp": 3, "fn": 4, "tn": 4, "denominator": 16, "evaluated": 16},
        },
        "v3_overridden_TP": 1,
        "v3_overridden_FP": 0,
        "pruned_edges_in_U_v3": 1,
        "fp_breakdown": {"fp_from_pair_only": 0, "fp_from_2sls_only": 2, "fp_both": 1,
                         "fp_neither": 0, "fp_merged_total": 3},
        "run_fp_attribution": {"fp_run": 1, "fp_from_pair_runs": 1, "fp_from_2sls_runs": 1,
                               "fp_from_pair_only": 0, "fp_from_2sls_only": 2, "fp_both": 1},
    }
    return {"execution": execution, "truth_lag2": truth[1], "truth_mask": truth,
            "edges": edges, "expected": expected}


def fixture_report() -> dict:
    fx = build_static_fixture()
    return build_report(fx["edges"], fx["execution"]["D"], fx["truth_lag2"],
                        execution=fx["execution"])
