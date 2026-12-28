#!/usr/bin/env python3
"""RCD-002 validation: generator correctness, controls, leakage, split isolation.

Writes runs/rcd_002_validation.json. CPU only, no training, no 00.24 data.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcd.world.contracts import EpisodeSpec, validate_observable  # noqa: E402
from rcd.world.controls import (irrelevant_intervention_effect, irrelevant_pair,  # noqa: E402
                                passive_true_model_mse, positive_delay_control,
                                zero_mechanism_world, expected_trajectory)
from rcd.world.linear_ar import (BASE_SEED, GENERATOR_VERSION, PARAM_REGIONS,  # noqa: E402
                                 companion_radius, make_episode, make_world)
from rcd.world.manifest import config_manifest, probe_manifest  # noqa: E402
from rcd.world.rng import STREAM_NAMES, stream_fingerprints  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        return {"commit": commit, "dirty": bool(status.strip())}
    except Exception as exc:  # pragma: no cover
        return {"commit": None, "dirty": None, "error": str(exc)}


def main() -> int:
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/rcd/test_rcd_world.py", "-q"],
                          cwd=str(ROOT), capture_output=True, text=True)
    checks = {"generator_tests_pass": proc.returncode == 0}

    a = make_episode("train", "ar2", 3, obs_noise=0.01)
    b = make_episode("train", "ar2", 3, obs_noise=0.01)
    checks["bitwise_replay"] = bool(a.observable == b.observable
                                    and np.array_equal(a.oracle["true_states"], b.oracle["true_states"]))
    checks["leak_free_observable"] = not (
        set(a.observable) & {"params", "A1", "A2", "B", "sigma_process", "obs_noise", "seed",
                             "split", "mechanism", "mechanism_family", "oracle", "hidden_params",
                             "spectral_radius"})
    validate_observable(a.observable)
    checks["leak_free_probe"] = probe_manifest()["leak_free"]

    radii = {}
    for split, mech in (("train", "ar1"), ("train", "ar2"), ("validation", "ar2"),
                        ("test", "ar2_novel")):
        w = make_world(EpisodeSpec(split=split, mechanism=mech, episode_index=0))
        radii[f"{split}/{mech}"] = companion_radius(w.A1, w.A2)
    checks["all_stable_radius_lt_1"] = all(r < 1.0 for r in radii.values())
    checks["split_radius_disjoint"] = bool(
        PARAM_REGIONS["train"]["radius"][1] < PARAM_REGIONS["validation"]["radius"][0]
        and PARAM_REGIONS["validation"]["radius"][1] < PARAM_REGIONS["test"]["radius"][0])
    checks["split_mechanism_disjoint"] = bool(
        not (set(PARAM_REGIONS["train"]["mechanisms"]) & set(PARAM_REGIONS["test"]["mechanisms"]))
        and not (set(PARAM_REGIONS["validation"]["mechanisms"])
                 & set(PARAM_REGIONS["test"]["mechanisms"])))

    ep = make_episode("train", "ar2", 2)
    true_mse = passive_true_model_mse(ep)
    Y = np.asarray(ep.observable["observations"], dtype=float)
    naive_mse = float(np.mean((Y[2:] - Y[1:-1]) ** 2))
    checks["oracle_beats_naive"] = bool(true_mse < naive_mse)
    aligned = passive_true_model_mse(ep)
    shuffled = passive_true_model_mse(ep, shuffle_seed=7)
    checks["time_mismatch_increases_error"] = bool(aligned < shuffled)

    w = make_world(EpisodeSpec(split="train", mechanism="ar1", episode_index=0))
    node, target = irrelevant_pair(w)
    checks["irrelevant_intervention_zero"] = bool(
        irrelevant_intervention_effect(w, make_episode("train", "ar1", 0), node, target) == 0.0)
    z = zero_mechanism_world(w)
    checks["zero_mechanism_control"] = bool(
        all(np.allclose(v, 0.0) for v in expected_trajectory(z, np.ones(z.D), np.ones(z.D), 3)[2:]))
    checks["positive_delay_control"] = bool(positive_delay_control()["lag2_edge_0_to_2"])
    fps = stream_fingerprints(BASE_SEED, "train", "ar2", 0)
    checks["independent_named_streams"] = bool(
        set(fps) == set(STREAM_NAMES) and len(set(fps.values())) == len(STREAM_NAMES))
    checks["all_controls_pass"] = all(v for k, v in checks.items() if isinstance(v, bool))

    doc = {
        "milestone": "RCD-002",
        "status": "generator_validation_pass_but_not_C1_result",
        "generator_version": GENERATOR_VERSION,
        "checks": checks,
        "radii": radii,
        "oracle_mse": true_mse,
        "naive_mse": naive_mse,
        "manifest": {"config": config_manifest(), "probe": probe_manifest()},
        "test_summary": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(), "cpu_only": True,
                        "executed_at_utc": datetime.now(timezone.utc).isoformat()},
        "git": git_info(),
        "code_sha256": {
            "linear_ar": sha(ROOT / "rcd/world/linear_ar.py"),
            "contracts": sha(ROOT / "rcd/world/contracts.py"),
            "controls": sha(ROOT / "rcd/world/controls.py"),
            "rng": sha(ROOT / "rcd/world/rng.py"),
            "manifest": sha(ROOT / "rcd/world/manifest.py"),
            "tests": sha(ROOT / "tests/rcd/test_rcd_world.py"),
            "validator": sha(Path(__file__)),
        },
    }
    out = ROOT / "runs" / "rcd_002_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "checks": checks, "radii": radii},
                     ensure_ascii=False, indent=2))
    return 0 if checks["all_controls_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
