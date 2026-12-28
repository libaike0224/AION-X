#!/usr/bin/env python3
"""Counterexamples for the RCD-M0 dynamics generator review.

Runs against research/rcd-m0-generator-implementation @ ad52fd5.
Writes runs/rcd_m0_review_counterexamples.json; no training, no 00.24 data.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcd.world.dynamics import WorldConfig, generate_episode  # noqa: E402
from rcd.world.oracle import predict_next  # noqa: E402


def main() -> int:
    out = {}

    ep = generate_episode(1, WorldConfig(coupling_scale=0.0))
    off = ep.coefficients - np.diag(np.diag(ep.coefficients))
    out["P0_1_zero_coupling"] = {
        "adjacency_edges": int((ep.adjacency > 0).sum()),
        "offdiag_coefficient_nonzero": int((np.abs(off) > 0).sum()),
        "inconsistent": bool((ep.adjacency > 0).sum() > 0 and (np.abs(off) > 0).sum() == 0),
    }
    ep = generate_episode(1, WorldConfig(self_damping=0.90))
    off = ep.coefficients - np.diag(np.diag(ep.coefficients))
    out["P0_1_damping_090"] = {
        "norm2": float(np.linalg.norm(ep.coefficients, 2)),
        "adjacency_edges": int((ep.adjacency > 0).sum()),
        "offdiag_coefficient_nonzero": int((np.abs(off) > 0).sum()),
        "inconsistent": bool((ep.adjacency > 0).sum() > 0 and (np.abs(off) > 0).sum() == 0),
    }

    ep = generate_episode(3)
    exposed = sorted(k for k in ("seed", "latent_states", "adjacency", "coefficients")
                     if hasattr(ep, k))
    out["P0_2_truth_exposed_on_episode"] = {
        "fields_present": exposed,
        "leak": bool(exposed),
    }

    ep = generate_episode(1, WorldConfig(self_damping=0.95))
    out["P0_3_contraction_contract"] = {
        "self_damping": 0.95,
        "norm2": float(np.linalg.norm(ep.coefficients, 2)),
        "claimed_bound_doc": 0.92,
        "violates_claim": bool(np.linalg.norm(ep.coefficients, 2) >= 0.92),
    }

    # P1: NaN noise accepted -> non-finite observations
    try:
        ep = generate_episode(3, WorldConfig(process_noise=float("nan")))
        out["P1_nan_process_noise"] = {"accepted": True,
                                       "observations_finite": bool(np.isfinite(ep.observations).all())}
    except Exception as exc:  # noqa: BLE001
        out["P1_nan_process_noise"] = {"accepted": False, "error": type(exc).__name__}

    # P1: invalid intervention timing accepted when no node
    try:
        cfg = WorldConfig(intervention_node=None, intervention_start=10, intervention_stop=5)
        ep = generate_episode(2, cfg)
        out["P1_timing_without_node"] = {"accepted": True, "mask_count": int(ep.intervention_mask.sum())}
    except Exception as exc:  # noqa: BLE001
        out["P1_timing_without_node"] = {"accepted": False, "error": type(exc).__name__}

    # P1: float intervention node passes validate, then IndexError
    try:
        generate_episode(4, WorldConfig(intervention_node=1.5))
        out["P1_float_node"] = {"accepted": True}
    except Exception as exc:  # noqa: BLE001
        out["P1_float_node"] = {"accepted": False, "error": type(exc).__name__}

    # P1: oracle ignores intervention mask
    cfg = WorldConfig(n_nodes=3, horizon=12, burn_in=2, process_noise=0.0, observation_noise=0.0,
                      intervention_node=1, intervention_value=1.0,
                      intervention_start=3, intervention_stop=7)
    ep = generate_episode(7, cfg)
    pred = predict_next(ep.latent_states[:-1], ep.coefficients)
    violations = int(np.sum(np.abs(pred[3:7, 1] - ep.latent_states[4:8, 1]) > 1e-9))
    out["P1_oracle_ignores_intervention"] = {
        "intervention_mask_rows": int(ep.intervention_mask.sum()),
        "one_step_oracle_violations": violations,
    }

    out["boundary_semantics"] = {}
    for start, stop, horizon, burn in [(0, 1, 4, 0), (0, 4, 4, 0), (3, 4, 4, 0), (0, 4, 4, 5)]:
        cfg = WorldConfig(n_nodes=2, horizon=horizon, burn_in=burn, coupling_scale=0.0,
                          self_damping=0.0, process_noise=0.0, observation_noise=0.0,
                          intervention_node=0, intervention_value=5.0,
                          intervention_start=start, intervention_stop=stop)
        ep = generate_episode(1, cfg)
        out["boundary_semantics"][f"{start}-{stop}-{horizon}-{burn}"] = {
            "mask_count": int(ep.intervention_mask.sum()),
            "target_values": [float(v) for v in ep.latent_states[:, 0]],
        }

    out["executed_at_utc"] = datetime.now(timezone.utc).isoformat()
    out["note"] = "adversarial review evidence; not a model/C1 result"
    path = ROOT / "runs" / "rcd_m0_review_counterexamples.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
