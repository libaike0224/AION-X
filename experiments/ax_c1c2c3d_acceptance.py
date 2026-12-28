#!/usr/bin/env python3
"""Acceptance QA for the C1-DELAY-2 eval + C2/C3/D minimal loop deliverable.

This script does not rerun sealed. It verifies: tests, sealed markers, hashes,
gates recorded, and writes runs/ax_c1c2c3d_acceptance.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = [
    "tests/unit/test_ax_c1_delay2_world.py",
    "tests/unit/test_c1_delay2_eval.py",
    "tests/unit/test_c1_delay2_remedy.py",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    checks = {}
    proc = subprocess.run([sys.executable, "-m", "pytest", *TESTS, "-q", "--tb=short"],
                          cwd=str(ROOT), capture_output=True, text=True)
    checks["new_tests_pass"] = proc.returncode == 0
    checks["new_tests_summary"] = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""

    c1p = ROOT / "runs" / "ax_c1_delay2_eval_results.json"
    c2p = ROOT / "runs" / "ax_c2c3d_minimal_results.json"
    mutp = ROOT / "runs" / "ax_c1_c2c3d_mutation_report.json"
    checks["c1_results_exist"] = c1p.exists()
    checks["c2c3d_results_exist"] = c2p.exists()
    c1 = json.loads(c1p.read_text(encoding="utf-8")) if c1p.exists() else None
    c2 = json.loads(c2p.read_text(encoding="utf-8")) if c2p.exists() else None
    mut = json.loads(mutp.read_text(encoding="utf-8")) if mutp.exists() else None

    checks["c1_sealed_marker"] = (ROOT / "runs" / ".c1_delay2_sealed_used").exists()
    checks["c2c3d_sealed_marker"] = (ROOT / "runs" / ".c2c3d_sealed_used").exists()

    def hashes_ok(doc, key):
        if not doc:
            return False
        for name, expected in doc.get(key, {}).items():
            rel = {
                "diag": "experiments/c1_delay2_diag.py",
                "world": "experiments/ax_c1_delay2_world.py",
                "runner": None,
                "protocol": None,
                "remedy": "experiments/c1_delay2_remedy.py",
            }.get(name)
            if rel is None:
                continue
            if sha(ROOT / rel) != expected:
                return False
        return True

    checks["c1_code_hashes_match"] = hashes_ok(c1, "code_sha256")
    checks["c2c3d_code_hashes_match"] = hashes_ok(c2, "code_sha256")
    checks["protocols_exist"] = all((ROOT / p).exists() for p in (
        "docs/AION_X_C1_DELAY2_EVAL_PROTOCOL_v1.1.md",
        "docs/AION_X_C2C3D_MINIMAL_PROTOCOL.md",
    ))
    checks["mutation_audit_all_caught"] = bool(mut and mut.get("all_caught"))

    gates = {
        "C1_engineering_gates": c1.get("gates") if c1 else None,
        "C1_evidence_vs_strongest_baseline": c1.get("evidence_vs_strongest_baseline") if c1 else None,
        "C2C3D_gates": c2.get("gates") if c2 else None,
    }
    checks["all_deliverable_checks"] = all(
        v for k, v in checks.items() if isinstance(v, bool)
    )
    doc = {
        "milestone": "C1C2C3D-ACCEPTANCE",
        "status": "qa_complete_scientific_verdict_in_results_json",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gates": gates,
        "C1_verdict": c1.get("verdict") if c1 else None,
        "C2C3D_verdict": c2.get("verdict") if c2 else None,
        "mutation": {"n_caught": mut.get("n_caught") if mut else None,
                     "n_mutants": mut.get("n_mutants") if mut else None},
        "note": ("QA completeness only. C1 scientific verdict is downgrade: the fixture's deterministic "
                 "action signatures make the EIG baseline tie the agent. C2 is L2 within the frozen DSL. "
                 "C3/D are fixture engineering demos, not AGI evidence."),
    }
    out = ROOT / "runs" / "ax_c1c2c3d_acceptance.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "checks": checks, "gates": gates}, ensure_ascii=False, indent=2))
    return 0 if checks["all_deliverable_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
