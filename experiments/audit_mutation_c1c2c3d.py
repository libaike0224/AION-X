#!/usr/bin/env python3
"""Targeted mutation audit for the new C1-DELAY-2 eval + C2/C3/D code (M151-M169).

Runs only the new test modules, so it is fast on CPU. Baseline tests must pass first.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_mutation_test import MUTATIONS  # noqa: E402

NEW_IDS = {f"M{i}" for i in range(151, 170)}
NEW_TESTS = [
    "tests/unit/test_ax_c1_delay2_world.py",
    "tests/unit/test_c1_delay2_eval.py",
    "tests/unit/test_c1_delay2_remedy.py",
]
IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", ".git", "runs", "docs", "*.zip")


def run_pytest(cwd: Path):
    p = subprocess.run([sys.executable, "-m", "pytest", *NEW_TESTS, "-q", "--tb=no"],
                       cwd=cwd, capture_output=True, text=True, timeout=240)
    out = (p.stdout or "") + (p.stderr or "")
    failed = [line.split("FAILED ", 1)[1].split(" - ")[0].strip()
              for line in out.splitlines() if line.startswith("FAILED ")]
    summary = out.strip().splitlines()[-1] if out.strip() else ""
    return p.returncode, summary, failed


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="aionx_mut_new_", dir=str(ROOT / "runs")))
    base = work / "base"
    shutil.copytree(ROOT, base, ignore=IGNORE)
    rc, summary, _ = run_pytest(base)
    baseline_ok = rc == 0
    rows = []
    selected = [m for m in MUTATIONS if m["id"] in NEW_IDS]
    for m in selected:
        target = work / m["id"]
        shutil.copytree(base, target)
        f = target / m["file"]
        s = f.read_text(encoding="utf-8")
        if m["old"] not in s:
            rows.append({"id": m["id"], "file": m["file"], "desc": m["desc"],
                         "caught": False, "error": "old string not found", "failed_tests": [],
                         "summary": ""})
            continue
        f.write_text(s.replace(m["old"], m["new"], 1), encoding="utf-8")
        rc, summary, failed = run_pytest(target)
        rows.append({"id": m["id"], "file": m["file"], "desc": m["desc"],
                     "caught": rc != 0, "failed_tests": failed[:10],
                     "summary": summary})
    all_caught = baseline_ok and all(r["caught"] for r in rows)
    report = {
        "kind": "targeted_new_code_mutation_audit",
        "baseline_ok": baseline_ok,
        "baseline_summary": summary if baseline_ok else "",
        "n_mutants": len(rows),
        "n_caught": sum(1 for r in rows if r["caught"]),
        "all_caught": all_caught,
        "new_ids": sorted(NEW_IDS),
        "tests": NEW_TESTS,
        "rows": rows,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out = ROOT / "runs" / "ax_c1_c2c3d_mutation_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ROOT / "runs" / "ax_c1_c2c3d_mutation_report.md"
    lines = ["# C1-DELAY-2/C2/C3/D 新代码变异审计", "",
             f"- baseline_ok: {baseline_ok}",
             f"- caught: {report['n_caught']}/{report['n_mutants']}",
             f"- all_caught: {all_caught}", "",
             "| ID | 文件 | 说明 | 捕获 | 捕获测试 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['file']} | {r['desc']} | {'YES' if r['caught'] else 'NO'} | "
                     f"{', '.join(r['failed_tests'][:3]) or r.get('error','')} |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"baseline_ok": baseline_ok, "n_caught": report["n_caught"],
                      "n_mutants": report["n_mutants"], "all_caught": all_caught,
                      "out": str(out)}, ensure_ascii=False, indent=2))
    return 0 if all_caught else 1


if __name__ == "__main__":
    raise SystemExit(main())
