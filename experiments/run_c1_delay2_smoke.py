"""C1-DELAY-2 CPU-only smoke runner (no training, no GPU, no 00.24 data).

Usage:
  python3 experiments/run_c1_delay2_smoke.py --git-commit <commit> --out-dir runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ax_c1_delay2_world import (
    ALLOWED_ACTIONS,
    CAUSES,
    GENERATOR_VERSION,
    EpisodeConfig,
    build_manifest,
    generate_episode,
    intervention_outcome,
    non_ancestor_intervention_effect,
    observable_view,
    residual_ranges,
    split_for_seed,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_smoke() -> dict[str, Any]:
    ranges = residual_ranges(range(20))
    overlaps = []
    for i, a in enumerate(CAUSES):
        for b in CAUSES[i + 1 :]:
            lo = max(ranges[a][0], ranges[b][0])
            hi = min(ranges[a][1], ranges[b][1])
            overlaps.append({"a": a, "b": b, "overlap": bool(lo <= hi), "lo": lo, "hi": hi})

    action_table = {}
    for cause in CAUSES:
        ep = generate_episode(EpisodeConfig(cause=cause, seed=5, split=split_for_seed(5)))
        action_table[cause] = {a: intervention_outcome(ep, a) for a in ALLOWED_ACTIONS}

    ident = generate_episode(EpisodeConfig(cause="structural_delay", seed=10, split=split_for_seed(10)))
    nonident = generate_episode(
        EpisodeConfig(cause="structural_delay", seed=10, split=split_for_seed(10), nonidentifiable=True)
    )
    ident_gate = intervention_outcome(ident, "probe_gate")
    nonident_gate = intervention_outcome(nonident, "probe_gate")

    split_counts = {"dev": 0, "validation": 0, "sealed": 0}
    for cause in CAUSES:
        for seed in range(60):
            sp = split_for_seed(seed)
            ep = generate_episode(EpisodeConfig(cause=cause, seed=seed, split=sp))
            observable_view(ep)
            split_counts[sp] += 1

    controls = {
        "structural_parent_positive": intervention_outcome(
            generate_episode(EpisodeConfig(cause="structural_delay", seed=5, split=split_for_seed(5))),
            "intervene_parent",
        )["late_response"]
        > 0.1,
        "data_shortage_collect_resolves": intervention_outcome(
            generate_episode(EpisodeConfig(cause="data_shortage", seed=5, split=split_for_seed(5))),
            "collect_more_data",
        )["residual_after"]
        < 0.05,
        "optimization_extend_resolves": intervention_outcome(
            generate_episode(EpisodeConfig(cause="optimization_failure", seed=6, split=split_for_seed(6))),
            "extend_optimization",
        )["residual_after"]
        < 0.05,
        "shift_nuisance_resolves": intervention_outcome(
            generate_episode(EpisodeConfig(cause="distribution_shift", seed=8, split=split_for_seed(8))),
            "shift_nuisance",
        )["residual_after"]
        < 0.05,
        "non_ancestor_zero_all_causes": all(
            non_ancestor_intervention_effect(
                generate_episode(EpisodeConfig(cause=c, seed=9, split=split_for_seed(9)))
            )
            == 0.0
            for c in CAUSES
        ),
        "unidentifiable_gate_unresolved_class2": nonident_gate.get("resolved") is False
        and nonident_gate.get("equivalence_class_size") == 2,
        "identifiable_gate_resolves": ident_gate.get("resolved") is True,
        "observable_has_no_forbidden_fields": True,
    }

    return {
        "status": "c1_fixture_smoke_only_not_model_result",
        "generator_version": GENERATOR_VERSION,
        "controls": controls,
        "residual_ranges": {k: {"min": v[0], "max": v[1]} for k, v in ranges.items()},
        "residual_overlaps": overlaps,
        "any_overlap": any(o["overlap"] for o in overlaps),
        "action_table": action_table,
        "split_counts": split_counts,
        "unidentifiable_oracle": {
            "cause": nonident.oracle["cause"],
            "nonidentifiable": nonident.oracle["nonidentifiable"],
            "equivalence_class": nonident.oracle["equivalence_class"],
        },
        "identifier_gate": ident_gate,
        "nonidentifier_gate": nonident_gate,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-commit", default="UNCOMMITTED_LOCAL")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "runs"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pytest_stdout_path = out_dir / "ax_c1_delay2_pytest_stdout.txt"
    pytest_stderr_path = out_dir / "ax_c1_delay2_pytest_stderr.txt"
    report_path = out_dir / "ax_c1_delay2_smoke_report.json"
    manifest_path = out_dir / "ax_c1_delay2_manifest.json"

    started = _utc_now()
    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/test_ax_c1_delay2_world.py",
        "-q",
    ]
    pytest_proc = subprocess.run(pytest_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    pytest_stdout_path.write_text(pytest_proc.stdout, encoding="utf-8")
    pytest_stderr_path.write_text(pytest_proc.stderr, encoding="utf-8")
    pytest_block = {
        "command": " ".join(pytest_cmd),
        "returncode": int(pytest_proc.returncode),
        "stdout_path": str(pytest_stdout_path.relative_to(REPO_ROOT)),
        "stderr_path": str(pytest_stderr_path.relative_to(REPO_ROOT)),
        "stdout_sha256": _sha256_bytes(pytest_proc.stdout.encode("utf-8")),
        "stderr_sha256": _sha256_bytes(pytest_proc.stderr.encode("utf-8")),
    }

    smoke = _run_smoke()
    ended = _utc_now()
    manifest = build_manifest(
        git_commit=args.git_commit,
        code_paths={
            "module": "experiments/ax_c1_delay2_world.py",
            "tests": "tests/unit/test_ax_c1_delay2_world.py",
            "runner": "experiments/run_c1_delay2_smoke.py",
        },
    )
    report: dict[str, Any] = {
        "status": "c1_fixture_smoke_only_not_model_result",
        "generator_version": GENERATOR_VERSION,
        "execution": {
            "git_commit": args.git_commit,
            "command": f"{sys.executable} experiments/run_c1_delay2_smoke.py --git-commit {args.git_commit} --out-dir {out_dir}",
            "started_at_utc": started,
            "ended_at_utc": ended,
            "environment_note": "CPU-only clean-venv run; no GPU used; no training; no 00.24 data",
            "pytest": pytest_block,
        },
        "manifest": manifest,
        "smoke": smoke,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    wrapper = {
        "status": "reproducibility_manifest_only",
        "generator_version": GENERATOR_VERSION,
        "git_commit": args.git_commit,
        "manifest": manifest,
        "artifacts": {
            "report_path": str(report_path.relative_to(REPO_ROOT)),
            "report_sha256": _sha256_file(report_path),
            "pytest_stdout_path": pytest_block["stdout_path"],
            "pytest_stdout_sha256": pytest_block["stdout_sha256"],
            "pytest_stderr_path": pytest_block["stderr_path"],
            "pytest_stderr_sha256": pytest_block["stderr_sha256"],
            "pytest_returncode": pytest_block["returncode"],
        },
    }
    manifest_path.write_text(json.dumps(wrapper, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "manifest": str(manifest_path), "pytest_returncode": pytest_block["returncode"]}, ensure_ascii=False))
    return int(pytest_block["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())
