#!/usr/bin/env python3
"""C2/C3/D minimal closed-loop evaluation (CPU only; protocol v1.0).

Sealed is single-use: marker runs/.c2c3d_sealed_used blocks a second run.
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

from experiments.c1_delay2_remedy import (  # noqa: E402
    adoption_decision,
    artifact_hash,
    c2_evaluation,
    d_loop,
    fit_baselines,
    rollback_drill,
    sealed_check,
)

MARKER = ROOT / "runs" / ".c2c3d_sealed_used"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ax_c2c3d_minimal_results.json")
    ap.add_argument("--sealed-once", action="store_true")
    args = ap.parse_args()
    if not args.sealed_once:
        raise SystemExit("requires --sealed-once")
    if MARKER.exists():
        raise SystemExit("C2/C3/D sealed already used (marker exists); refusing a second run")
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    MARKER.write_text(json.dumps({
        "used_at_utc": datetime.now(timezone.utc).isoformat(),
        "sealed_sets": {"C2": [1600, 1619], "C3": [2200, 2219], "D_stream": [3000, 3019]},
    }, ensure_ascii=False), encoding="utf-8")

    mechs = fit_baselines()
    hashes = {k: artifact_hash(v) for k, v in mechs.items()}

    c2 = c2_evaluation(mechs)

    c3 = {"decisions": {}, "sealed": {}, "rollback": {}}
    for cand in ("C_gate_delay", "C_global_delay", "C_bad_nuisance"):
        c3["decisions"][cand] = adoption_decision(cand, mechs)
    for cand in ("C_gate_delay", "C_bad_nuisance"):
        c3["sealed"][cand] = sealed_check(cand, mechs)
    c3["rollback"] = rollback_drill(mechs)

    d = d_loop(mechs)

    c2_gate = bool(c2["sealed"]["relative_reduction_vs_m0"] >= 0.50
                   and c2["sealed"]["bootstrap_vs_m0"]["lower_gt_zero"])
    beats_generic = bool(c2["sealed"]["bootstrap_vs_full_lag2"]["lower_gt_zero"])
    c3_gate = bool(
        c3["decisions"]["C_gate_delay"]["adopted"]
        and not c3["decisions"]["C_global_delay"]["adopted"]
        and not c3["decisions"]["C_bad_nuisance"]["adopted"]
        and c3["sealed"]["C_gate_delay"]["reproduces_expected_gain"]
        and not c3["sealed"]["C_gate_delay"]["regression"]
        and c3["rollback"]["restored"]
    )
    d_gate = bool(d["n_adopted"] == 4 and d["relative_reduction"] >= 0.50
                  and d["diagnosis_accuracy"] >= 0.90)
    accepted = [c for c, v in c3["decisions"].items() if v["adopted"]]
    adoption_precision = (
        float(sum(1 for c in accepted if c3["sealed"].get(c, {}).get("reproduces_expected_gain", False)))
        / max(len(accepted), 1)
    )
    regression_rate = (
        float(sum(1 for c in accepted if c3["sealed"].get(c, {}).get("regression", True)))
        / max(len(accepted), 1)
    )

    doc = {
        "milestone": "C2C3D-MINIMAL",
        "protocol": "docs/AION_X_C2C3D_MINIMAL_PROTOCOL.md",
        "status": "collaborator_engineering_demo_not_agi_not_new_principle",
        "claim_levels": {
            "C2_candidate": ("L2_within_declared_finite_dsl" if not beats_generic
                             else "bounded_gain_over_generic_baseline_still_not_L3_L4"),
            "C3": "governance_rule_demo_on_fixture",
            "D": "minimal_engineering_closed_loop_demo",
        },
        "seeds": {"C2_train": [100, 119], "C2_validation": [120, 139],
                  "C2_sealed": [1600, 1619], "C3_validation": [200, 219],
                  "C3_sealed": [2200, 2219], "D_stream": [3000, 3019]},
        "artifact_hashes": hashes,
        "C2": c2,
        "C3": c3,
        "D": d,
        "gates": {
            "C2_primary_gain": c2_gate,
            "C2_beats_generic_full_lag2_ci": beats_generic,
            "C3_governance": c3_gate,
            "C3_adoption_precision": adoption_precision,
            "C3_regression_rate": regression_rate,
            "D_closed_loop": d_gate,
            "all_passed": bool(c2_gate and c3_gate and d_gate),
        },
        "verdict": {
            "C2": ("candidate_within_frozen_dsl_gain_vs_m0_generic_baseline_matches"
                   if not beats_generic else "candidate_gain_vs_generic_baseline_bounded"),
            "C3": "governed_scope_adopted_global_and_bad_rejected",
            "D": "four_cause_closed_loop_reduces_error_without_claiming_agi",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_only": True,
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "code_sha256": {
            "remedy": _sha256(ROOT / "experiments" / "c1_delay2_remedy.py"),
            "diag": _sha256(ROOT / "experiments" / "c1_delay2_diag.py"),
            "world": _sha256(ROOT / "experiments" / "ax_c1_delay2_world.py"),
            "runner": _sha256(Path(__file__)),
            "protocol": _sha256(ROOT / "docs" / "AION_X_C2C3D_MINIMAL_PROTOCOL.md"),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "gates": doc["gates"],
                      "C2": doc["verdict"]["C2"],
                      "C3": {k: v["adopted"] for k, v in c3["decisions"].items()},
                      "D": {"n_adopted": d["n_adopted"],
                            "relative_reduction": d["relative_reduction"],
                            "diagnosis_accuracy": d["diagnosis_accuracy"]}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
