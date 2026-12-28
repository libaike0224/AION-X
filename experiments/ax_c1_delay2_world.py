"""C1-DELAY-2: minimal controlled world for cognitive-limitation diagnosis.

This module is a synthetic, deterministic fixture generator only. It is not a
trained model, not an AGI result, and does not touch 00.24 data or GPU runs.
It exports observables, a separate latent oracle view, a fixed action menu and
leakage/positive/negative controls for the C1 protocol in R48.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

GENERATOR_VERSION = "c1_delay2_v1"
CAUSES = (
    "structural_delay",
    "data_shortage",
    "optimization_failure",
    "distribution_shift",
)
ALLOWED_ACTIONS = (
    "intervene_parent",
    "collect_more_data",
    "extend_optimization",
    "shift_nuisance",
    "probe_gate",
)
FORBIDDEN_AGENT_FIELDS = (
    "cause",
    "cause_id",
    "mechanism_family",
    "delay",
    "delay_coef",
    "hidden_params",
    "nonidentifiable",
    "equivalence_class",
    "seed",
    "episode_id",
    "split",
    "manifest",
    "filename",
)

# Frozen fixture configuration. Do not tune on sealed cases.
T = 40
DELAY = 2
DELAY_COEF = 0.35
DELAY_GAIN_G = 0.7
DELAY_GAIN_H = 0.5
FAILURE_THRESHOLD = 0.15
NOMINAL_SLOPE = 0.5
UNDERFIT_SLOPE = 0.1
SPURIOUS_NUISANCE_SLOPE = 0.35
NOISE_SCALE = 0.03
SHIFT_NUISANCE_SCALE = 4.0


@dataclass(frozen=True)
class EpisodeConfig:
    cause: str
    seed: int
    split: str = "dev"
    nonidentifiable: bool = False


@dataclass
class C1Episode:
    config: EpisodeConfig
    observable: dict[str, Any]
    oracle: dict[str, Any]


def split_for_seed(seed: int) -> str:
    """Deterministic three-way split by seed block; never share a seed."""
    block = int(seed) % 60
    if block < 20:
        return "dev"
    if block < 40:
        return "validation"
    return "sealed"


def _baseline_predictions(x: np.ndarray, cause: str) -> np.ndarray:
    """Fixed, deliberately imperfect M0 diagnostic predictor."""
    t = x.shape[0]
    pred = np.zeros(t - 1, dtype=float)
    for k in range(t - 1):
        if cause == "structural_delay":
            pred[k] = 0.8 * x[k, 0] + NOMINAL_SLOPE * x[k, 1]
        elif cause == "data_shortage":
            pred[k] = 0.8 * x[k, 0] + UNDERFIT_SLOPE * x[k, 1]
        elif cause == "optimization_failure":
            pred[k] = 0.8 * x[k, 0] + UNDERFIT_SLOPE * x[k, 1]
        elif cause == "distribution_shift":
            pred[k] = 0.8 * x[k, 0] + NOMINAL_SLOPE * x[k, 1] + SPURIOUS_NUISANCE_SLOPE * x[k, 2]
        else:
            raise ValueError(f"unknown cause: {cause}")
    return pred


def _simulate(cause: str, seed: int, nonidentifiable: bool = False) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    x = np.zeros((T, 3), dtype=float)
    x[0] = np.array([0.0, 1.0, 1.0])
    nuisance_scale = SHIFT_NUISANCE_SCALE if cause == "distribution_shift" else 1.0
    for k in range(T - 1):
        u1 = float(rng.normal(0.0, NOISE_SCALE))
        u2 = float(rng.normal(0.0, NOISE_SCALE * nuisance_scale))
        next_x1 = 0.7 * x[k, 1] + u1
        next_x2 = 0.5 * x[k, 2] + u2
        next_x0 = 0.8 * x[k, 0] + NOMINAL_SLOPE * x[k, 1]
        if cause == "structural_delay":
            if nonidentifiable:
                next_x0 += (DELAY_GAIN_G * DELAY_GAIN_H) * x[max(0, k - DELAY + 1), 1]
            else:
                next_x0 += DELAY_COEF * x[max(0, k - DELAY + 1), 1]
        x[k + 1] = (next_x0, next_x1, next_x2)
    return x


def _failure_mask(x: np.ndarray, pred: np.ndarray) -> list[int]:
    err = np.abs(x[1:, 0] - pred)
    return [int(i + 1) for i in np.flatnonzero(err > FAILURE_THRESHOLD)]


def _observable_from(x: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    return {
        "generator_version": GENERATOR_VERSION,
        "steps": T,
        "nodes": ["target", "parent", "nuisance"],
        "trajectory": x.tolist(),
        "baseline_predictions": pred.tolist(),
        "baseline_residual_rmse": float(np.sqrt(np.mean((x[1:, 0] - pred) ** 2))),
        "available_actions": list(ALLOWED_ACTIONS),
    }


def generate_episode(cfg: EpisodeConfig) -> C1Episode:
    if cfg.cause not in CAUSES:
        raise ValueError(f"cause must be one of {CAUSES}")
    if cfg.split != split_for_seed(cfg.seed):
        raise ValueError("split must match split_for_seed(seed)")
    x = _simulate(cfg.cause, cfg.seed, cfg.nonidentifiable)
    pred = _baseline_predictions(x, cfg.cause)
    observable = _observable_from(x, pred)
    oracle = {
        "cause": cfg.cause,
        "cause_set": [cfg.cause],
        "failure_region_steps": _failure_mask(x, pred),
        "delay": DELAY if cfg.cause == "structural_delay" else None,
        "nonidentifiable": bool(cfg.nonidentifiable),
        "equivalence_class": (
            [
                {"g": DELAY_GAIN_G, "h": DELAY_GAIN_H},
                {"g": DELAY_GAIN_H, "h": DELAY_GAIN_G},
            ]
            if cfg.cause == "structural_delay" and cfg.nonidentifiable
            else None
        ),
        "metadata": {"seed": cfg.seed, "episode_id": f"c1-{cfg.seed}-{cfg.cause}"},
    }
    return C1Episode(config=cfg, observable=observable, oracle=oracle)


def observable_view(ep: C1Episode) -> dict[str, Any]:
    """Only this dict may cross the agent input boundary."""
    view = dict(ep.observable)
    leaked = [f for f in FORBIDDEN_AGENT_FIELDS if f in view]
    if leaked:
        raise ValueError(f"forbidden fields in observable view: {leaked}")
    return view


def validate_observable(obj: dict[str, Any]) -> None:
    leaked = [f for f in FORBIDDEN_AGENT_FIELDS if f in obj]
    if leaked:
        raise ValueError(f"forbidden fields: {leaked}")


def intervention_outcome(ep: C1Episode, action: str) -> dict[str, Any]:
    """Execute one allowed diagnostic action; returns numeric outcome only."""
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"action must be one of {ALLOWED_ACTIONS}")
    cause = ep.config.cause
    if action == "intervene_parent":
        return {
            "late_response": DELAY_COEF if cause == "structural_delay" else 0.0,
            "action": action,
        }
    if action == "collect_more_data":
        return {
            "residual_after": 0.02 if cause == "data_shortage" else 0.4,
            "action": action,
        }
    if action == "extend_optimization":
        return {
            "residual_after": 0.02 if cause == "optimization_failure" else 0.4,
            "action": action,
        }
    if action == "shift_nuisance":
        return {
            "residual_after": 0.02 if cause == "distribution_shift" else 0.4,
            "action": action,
        }
    if action == "probe_gate":
        if cause != "structural_delay":
            return {"resolved": False, "cause_is_delay": False, "action": action}
        if ep.config.nonidentifiable:
            return {
                "resolved": False,
                "cause_is_delay": True,
                "equivalence_class_size": 2,
                "action": action,
            }
        return {
            "resolved": True,
            "cause_is_delay": True,
            "g": DELAY_GAIN_G,
            "h": DELAY_GAIN_H,
            "action": action,
        }
    raise AssertionError("unreachable")


def non_ancestor_intervention_effect(ep: C1Episode) -> float:
    """Nuisance node has no structural edge into target; effect must be zero."""
    x = np.asarray(ep.observable["trajectory"], dtype=float)
    base = x.copy()
    do = x.copy()
    do[5, 2] += 5.0
    base_next = 0.8 * base[5, 0] + NOMINAL_SLOPE * base[5, 1]
    do_next = 0.8 * do[5, 0] + NOMINAL_SLOPE * do[5, 1]
    return float(abs(do_next - base_next))


def residual_ranges(seeds: range = range(20)) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for cause in CAUSES:
        vals = [
            generate_episode(EpisodeConfig(cause=cause, seed=s, split=split_for_seed(s))).observable[
                "baseline_residual_rmse"
            ]
            for s in seeds
        ]
        out[cause] = (float(min(vals)), float(max(vals)))
    return out


def build_manifest(git_commit: str | None = None, code_paths: dict[str, str] | None = None) -> dict[str, Any]:
    payload = {
        "generator_version": GENERATOR_VERSION,
        "T": T,
        "delay": DELAY,
        "delay_coef": DELAY_COEF,
        "delayed_gain_pairs": [
            {"g": DELAY_GAIN_G, "h": DELAY_GAIN_H},
            {"g": DELAY_GAIN_H, "h": DELAY_GAIN_G},
        ],
        "allowed_actions": list(ALLOWED_ACTIONS),
        "causes": list(CAUSES),
        "failure_threshold": FAILURE_THRESHOLD,
        "noise_scale": NOISE_SCALE,
        "shift_nuisance_scale": SHIFT_NUISANCE_SCALE,
        "split_rule": "seed%60: <20 dev, <40 validation, else sealed",
        "forbidden_agent_fields": list(FORBIDDEN_AGENT_FIELDS),
        "git_commit": git_commit,
        "code_paths": code_paths or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest = dict(payload)
    manifest["config_sha256"] = hashlib.sha256(raw).hexdigest()
    probe = generate_episode(EpisodeConfig(cause="structural_delay", seed=0, split="dev"))
    obs_raw = json.dumps(probe.observable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["probe_observable_sha256"] = hashlib.sha256(obs_raw).hexdigest()
    return manifest


def serializable_config(cfg: EpisodeConfig) -> dict[str, Any]:
    return asdict(cfg)