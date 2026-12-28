"""R46 M0 reproducibility runner (CPU-only, no training, no 00.24 sampling).

Runs unit tests, deterministic M0 diagnostics, and writes:
  runs/ax_sgcd_r46_m0_report.json
  runs/ax_sgcd_r46_manifest.json
  runs/ax_sgcd_r46_pytest_stdout.txt
  runs/ax_sgcd_r46_pytest_stderr.txt

Usage:
  python3 experiments/run_r46_m0.py --git-commit <commit> --out-dir runs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ax_sgcd_r44_probe import (
    GENERATOR_VERSION,
    ProbeConfig,
    build_manifest,
    run_m0_diagnostics,
    simulate_ab,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-commit", default="UNCOMMITTED_LOCAL")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    parser.add_argument("--noise-repeats", type=int, default=200)
    parser.add_argument("--grid-repeats", type=int, default=100)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pytest_stdout_path = out_dir / "ax_sgcd_r46_pytest_stdout.txt"
    pytest_stderr_path = out_dir / "ax_sgcd_r46_pytest_stderr.txt"
    report_path = out_dir / "ax_sgcd_r46_m0_report.json"
    manifest_path = out_dir / "ax_sgcd_r46_manifest.json"

    started = _utc_now()
    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/test_ax_sgcd_r44_probe.py",
        "-q",
    ]
    pytest_proc = subprocess.run(
        pytest_cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    pytest_stdout_path.write_text(pytest_proc.stdout, encoding="utf-8")
    pytest_stderr_path.write_text(pytest_proc.stderr, encoding="utf-8")
    pytest_block = {
        "command": " ".join(pytest_cmd),
        "returncode": int(pytest_proc.returncode),
        "stdout_path": str(pytest_stdout_path.relative_to(repo_root)),
        "stderr_path": str(pytest_stderr_path.relative_to(repo_root)),
        "stdout_sha256": _sha256_bytes(pytest_proc.stdout.encode("utf-8")),
        "stderr_sha256": _sha256_bytes(pytest_proc.stderr.encode("utf-8")),
    }

    cfg = ProbeConfig()
    pair = simulate_ab(cfg, noise_seed=None)
    diagnostics = run_m0_diagnostics(
        cfg,
        n_noise_repeats=args.noise_repeats,
        n_grid_repeats=args.grid_repeats,
    )
    ended = _utc_now()
    execution = {
        "git_commit": args.git_commit,
        "command": (
            f"{sys.executable} experiments/run_r46_m0.py --git-commit {args.git_commit} "
            f"--out-dir {out_dir}"
        ),
        "started_at_utc": started,
        "ended_at_utc": ended,
        "pytest": pytest_block,
        "environment_note": "CPU-only clean-venv run; no GPU used; no training; no 00.24 data",
    }
    manifest = build_manifest(cfg, pair, execution=execution)
    payload: Dict[str, Any] = {
        "status": "m0_incremental_diagnostics_only_not_model_result",
        "generator_version": GENERATOR_VERSION,
        "manifest": manifest,
        "diagnostics": diagnostics,
    }
    report_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_sha = _sha256_file(report_path)
    wrapper: Dict[str, Any] = {
        "status": "reproducibility_manifest_only",
        "generator_version": GENERATOR_VERSION,
        "git_commit": args.git_commit,
        "manifest": manifest,
        "artifacts": {
            "report_path": str(report_path.relative_to(repo_root)),
            "report_sha256": report_sha,
            "pytest_stdout_path": pytest_block["stdout_path"],
            "pytest_stdout_sha256": pytest_block["stdout_sha256"],
            "pytest_stderr_path": pytest_block["stderr_path"],
            "pytest_stderr_sha256": pytest_block["stderr_sha256"],
            "pytest_returncode": int(pytest_proc.returncode),
        },
    }
    manifest_path.write_text(
        json.dumps(wrapper, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(report_path), "manifest": str(manifest_path), "pytest_returncode": int(pytest_proc.returncode)}, ensure_ascii=False))
    return int(pytest_proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())