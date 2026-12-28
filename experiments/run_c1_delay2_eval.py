#!/usr/bin/env python3
"""C1-DELAY-2 evaluation runner (protocol v1.1).

Usage:
  python3 experiments/run_c1_delay2_eval.py --split validation --out runs/ax_c1_delay2_eval_validation.json
  python3 experiments/run_c1_delay2_eval.py --split sealed --out runs/ax_c1_delay2_eval_results.json --sealed-once

Sealed is single-use: a marker file runs/.c1_delay2_sealed_used blocks a second run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.c1_delay2_diag import (  # noqa: E402
    CAUSES,
    HYPOTHESES,
    SPLIT_SEEDS,
    build_episodes,
    run_method,
    train_bms,
    train_residual_classifier,
)

METHODS = (
    "agent",
    "B1_residual_threshold",
    "B2_supervised_residual_classifier",
    "B3_eig_same_space",
    "B4_random_actions",
    "B5_bms_fixed_candidates",
)
SEALED_MARKER = ROOT / "runs" / ".c1_delay2_sealed_used"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _bootstrap_ci(a: list[float], b: list[float], n: int = 2000, seed: int = 20261228) -> dict:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(means, 0.025)),
                                                  float(np.quantile(means, 0.975))],
            "lower_gt_zero": bool(np.quantile(means, 0.025) > 0)}


def _summarize(rows: list[dict]) -> dict:
    sc = [r["scores"] for r in rows]
    nonident = [s for s in sc if s["nonidentifiable"]]
    out = {
        "n": len(sc),
        "n_nonidentifiable": len(nonident),
        "cause_set_coverage": _mean([s["coverage"] for s in sc]),
        "cause_set_precision": _mean([s["precision"] for s in sc]),
        "exact_cause_top1": _mean([s["exact"] for s in sc]),
        "wrong_exact_rate_on_nonidentifiable": _mean([s["wrong_exact"] for s in nonident]),
        "equivalence_class_coverage_on_nonidentifiable": _mean(
            [s["equivalence_coverage"] for s in nonident]),
        "abstention_rate": _mean([1.0 if r["result"].get("identifiability") == "unknown" else 0.0
                                  for r in rows]),
        "counterfactual_brier": _mean([s["counterfactual_brier"] for s in sc]),
        "counterfactual_mae": _mean([s["counterfactual_mae"] for s in sc]),
        "mean_actions": _mean([s["n_actions"] for s in sc]),
        "failure_region_precision": _mean([s["failure_region_precision"] for s in sc]),
        "failure_region_recall": _mean([s["failure_region_recall"] for s in sc]),
    }
    out["coverage_by_cause"] = {
        c: _mean([s["coverage"] for s in sc if s["truth"] == c]) for c in CAUSES
    }
    return out


def run(split: str, out_path: Path, sealed_once: bool) -> dict:
    if split == "sealed":
        if not sealed_once:
            raise SystemExit("sealed run requires --sealed-once")
        if SEALED_MARKER.exists():
            raise SystemExit("sealed already used (marker exists); refusing a second run")
        SEALED_MARKER.write_text(
            json.dumps({"used_at_utc": datetime.now(timezone.utc).isoformat(),
                        "split_seeds": list(SPLIT_SEEDS[split])}, ensure_ascii=False),
            encoding="utf-8",
        )

    dev = build_episodes("dev")
    episodes = build_episodes(split)
    model = train_residual_classifier(dev)
    bms = train_bms(dev)
    results = {}
    rng = np.random.default_rng(12345)
    for method in METHODS:
        rows = run_method(method, episodes, model=model, bms=bms, rng=rng)
        results[method] = {"summary": _summarize(rows),
                           "rows": [{"seed": r["seed"], "cause": r["cause"],
                                     "nonidentifiable": r["nonidentifiable"],
                                     "scores": r["scores"]} for r in rows]}
    # paired differences agent vs strongest baseline (B3_eig_same_space)
    a = [r["scores"]["coverage"] for r in results["agent"]["rows"]]
    b = [r["scores"]["coverage"] for r in results["B3_eig_same_space"]["rows"]]
    diff_cov = _bootstrap_ci(a, b)
    ba = [r["scores"]["counterfactual_brier"] if r["scores"]["counterfactual_brier"] is not None
          else 1.0 for r in results["agent"]["rows"]]
    bb = [r["scores"]["counterfactual_brier"] if r["scores"]["counterfactual_brier"] is not None
          else 1.0 for r in results["B3_eig_same_space"]["rows"]]
    diff_brier = _bootstrap_ci(ba, bb)

    agent = results["agent"]["summary"]
    gates = {
        "coverage_ge_0.80": bool(agent["cause_set_coverage"] >= 0.80),
        "brier_le_0.10": bool(agent["counterfactual_brier"] is not None
                              and agent["counterfactual_brier"] <= 0.10),
        "wrong_exact_le_0.10": bool(agent["wrong_exact_rate_on_nonidentifiable"] is not None
                                    and agent["wrong_exact_rate_on_nonidentifiable"] <= 0.10),
        "mean_actions_le_3.0": bool(agent["mean_actions"] <= 3.0),
    }
    evidence = {
        "coverage_diff_vs_B3": diff_cov,
        "brier_diff_vs_B3": diff_brier,
        "strictly_better_than_B3": bool(diff_cov["lower_gt_zero"] or diff_brier["lower_gt_zero"]),
    }
    gates["all_engineering_gates"] = all(gates.values())
    if gates["all_engineering_gates"] and evidence["strictly_better_than_B3"]:
        verdict = "c1_fixture_agent_beats_eig_baseline_bounded_claim_only"
    elif gates["all_engineering_gates"]:
        verdict = "active_diagnosis_engineering_fixture_demo_not_above_eig"
    else:
        verdict = "failed_engineering_gates_no_c1_claim"

    doc = {
        "milestone": "C1-DELAY-2-EVAL",
        "protocol": "docs/AION_X_C1_DELAY2_EVAL_PROTOCOL_v1.1.md",
        "status": "collaborator_prototype_evaluation_not_model_result_not_agi",
        "split": split,
        "seeds": list(SPLIT_SEEDS[split]),
        "n_episodes": len(episodes),
        "hypotheses": list(HYPOTHESES),
        "methods": list(METHODS),
        "results": results,
        "gates": gates,
        "evidence_vs_strongest_baseline": evidence,
        "verdict": verdict,
        "note": ("C1-DELAY-2 fixture action outcomes are deterministic cause signatures; "
                 "the EIG strong baseline with the same hypothesis space is expected to tie the agent. "
                 "No claim beyond this fixture; not C1 pass, not mechanism invention."),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_only": True,
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "code_sha256": {
            "diag": _sha256(ROOT / "experiments" / "c1_delay2_diag.py"),
            "world": _sha256(ROOT / "experiments" / "ax_c1_delay2_world.py"),
            "runner": _sha256(Path(__file__)),
            "protocol": _sha256(ROOT / "docs" / "AION_X_C1_DELAY2_EVAL_PROTOCOL_v1.1.md"),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("validation", "sealed"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sealed-once", action="store_true")
    args = ap.parse_args()
    path = Path(args.out)
    if not path.is_absolute():
        path = ROOT / path
    doc = run(args.split, path, args.sealed_once)
    print(json.dumps({"out": str(path), "split": args.split, "verdict": doc["verdict"],
                      "gates": doc["gates"],
                      "agent": doc["results"]["agent"]["summary"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
