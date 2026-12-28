"""RCD-002: controlled linear AR(L) world with hidden parameters and interventions.

    x(t+1) = A1 x(t) + A2 x(t-1) + ... + B u(t) + w(t),   w ~ N(0, sigma^2 I)
    y(t)   = P x(t) + v(t),                              v ~ N(0, obs_noise^2 I)

- x is the hidden full state; y is the observed subset (observe_dims).
- Mechanisms: ar1 (no lag-2 edges), ar2 (lag-2 edges), ar2_novel (different
  lag-2 topology; appears only in the test split -> structural OOD).
- Parameter regions (spectral radius, process noise) are disjoint per split.
- Independent named random streams (params/init/process/observation/intervention).
- All hidden fields live only in `oracle`; `observable` is leak-audited.

This is generator/contract infrastructure, not a trained model or a C1 result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rcd.world.contracts import Episode, EpisodeSpec, Intervention, validate_observable
from rcd.world.rng import Streams

GENERATOR_VERSION = "rcd_linear_ar_v1"
DEFAULT_D, LAGS = 4, 2
BASE_SEED = 910000  # RCD seed space, disjoint from 00.24 and earlier C1 fixtures

# Disjoint parameter regions per split (min/max inclusive). Test also uses an
# unseen mechanism (ar2_novel) -> both parameter and mechanism OOD.
PARAM_REGIONS = {
    "train": {"radius": (0.35, 0.50), "sigma": (0.005, 0.020),
              "mechanisms": ("ar1", "ar2")},
    "validation": {"radius": (0.55, 0.68), "sigma": (0.020, 0.050),
                   "mechanisms": ("ar1", "ar2")},
    "test": {"radius": (0.75, 0.86), "sigma": (0.050, 0.100),
             "mechanisms": ("ar2_novel",)},
}


def _base_matrices(mechanism: str, D: int) -> tuple[np.ndarray, np.ndarray]:
    A1 = 0.30 * np.eye(D)
    for i in range(1, D):
        A1[i, i - 1] += 0.12
    A2 = np.zeros((D, D))
    if mechanism == "ar2":
        for i in range(D):
            A2[(i + 2) % D, i] = 0.80
    elif mechanism == "ar2_novel":
        for i in range(D):
            A2[(i + 1) % D, i] = 0.72
            A2[(i + 3) % D, i] = 0.56
    elif mechanism != "ar1":
        raise ValueError(f"unknown mechanism: {mechanism}")
    return A1, A2


def companion_radius(A1: np.ndarray, A2: np.ndarray) -> float:
    D = A1.shape[0]
    comp = np.zeros((2 * D, 2 * D))
    comp[:D, :D] = A1
    comp[:D, D:] = A2
    comp[D:, :D] = np.eye(D)
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def _to_radius(A1: np.ndarray, A2: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale A1,A2 jointly so the companion radius equals target (bisection)."""
    r = companion_radius(A1, A2)
    if r < 1e-12:
        return A1, A2
    lo, hi = 0.0, max(1.0, float(target) / r * 4.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if companion_radius(A1 * mid, A2 * mid) < float(target):
            lo = mid
        else:
            hi = mid
    factor = 0.5 * (lo + hi)
    return A1 * factor, A2 * factor


@dataclass
class LinearARWorld:
    A1: np.ndarray
    A2: np.ndarray
    B: np.ndarray
    sigma: float
    radius: float
    mechanism: str
    split: str
    D: int
    lags: int
    observe_dims: tuple[int, ...]


def _sample_params(streams: Streams, split: str, mechanism: str, D: int
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    region = PARAM_REGIONS[split]
    if mechanism not in region["mechanisms"]:
        raise ValueError(f"mechanism {mechanism} not allowed in split {split}")
    rng = streams.rng("params")
    target_radius = float(rng.uniform(*region["radius"]))
    sigma = float(rng.uniform(*region["sigma"]))
    A1, A2 = _base_matrices(mechanism, D)
    A1, A2 = _to_radius(A1, A2, target_radius)
    B = 0.10 * np.eye(D)
    return A1, A2, B, sigma, companion_radius(A1, A2)


def make_world(spec: EpisodeSpec, base_seed: int = BASE_SEED, D: int = DEFAULT_D) -> LinearARWorld:
    streams = Streams(base_seed, spec.split, spec.mechanism, spec.episode_index)
    A1, A2, B, sigma, radius = _sample_params(streams, spec.split, spec.mechanism, D)
    dims = tuple(range(D)) if spec.observe_dims is None else tuple(int(i) for i in spec.observe_dims)
    return LinearARWorld(A1=A1, A2=A2, B=B, sigma=sigma, radius=radius,
                         mechanism=spec.mechanism, split=spec.split, D=D, lags=2,
                         observe_dims=dims)


def simulate(world: LinearARWorld, spec: EpisodeSpec, base_seed: int = BASE_SEED) -> Episode:
    if spec.split not in PARAM_REGIONS:
        raise ValueError(f"unknown split: {spec.split}")
    if spec.mechanism not in PARAM_REGIONS[spec.split]["mechanisms"]:
        raise ValueError("split/mechanism mismatch")
    streams = Streams(base_seed, spec.split, spec.mechanism, spec.episode_index)
    init_rng = streams.rng("init")
    process_rng = streams.rng("process")
    obs_rng = streams.rng("observation")
    inter_rng = streams.rng("intervention")
    D, L = world.D, world.lags
    T = int(spec.steps)
    if T <= L:
        raise ValueError("steps must exceed lags")
    if spec.intervention is not None and int(spec.intervention.start) < L - 1:
        raise ValueError("intervention.start must be >= lags - 1")

    X = np.zeros((T, D), dtype=float)
    X[:L] = init_rng.normal(0.0, 0.5, size=(L, D))
    U = np.zeros((T, D), dtype=float)
    applied = []
    for t in range(L - 1, T - 1):
        nxt = world.A1 @ X[t] + world.A2 @ X[t - 1] + world.B @ U[t]
        nxt = nxt + world.sigma * process_rng.normal(size=D)
        if spec.intervention is not None:
            iv = spec.intervention
            if iv.start <= t < iv.end:
                nxt[int(iv.node)] = float(iv.value)
                applied.append({"t": int(t + 1), "node": int(iv.node), "value": float(iv.value)})
        X[t + 1] = nxt

    dims = world.observe_dims
    Y = X[:, dims].copy()
    if spec.obs_noise > 0.0:
        Y = Y + float(spec.obs_noise) * obs_rng.normal(size=Y.shape)

    observable = {
        "generator_version": GENERATOR_VERSION,
        "steps": T,
        "D": D,
        "lags": L,
        "observe_dims": list(dims),
        "observations": Y.tolist(),
        "interventions": (
            [{"node": int(spec.intervention.node), "value": float(spec.intervention.value),
              "start": int(spec.intervention.start), "end": int(spec.intervention.end)}]
            if spec.intervention is not None else []
        ),
        "dt": 1.0,
    }
    validate_observable(observable)
    oracle = {
        "mechanism": spec.mechanism,
        "split": spec.split,
        "true_states": X,
        "A1": world.A1,
        "A2": world.A2,
        "B": world.B,
        "sigma_process": world.sigma,
        "spectral_radius": world.radius,
        "obs_noise": float(spec.obs_noise),
        "base_seed": int(base_seed),
        "episode_index": int(spec.episode_index),
    }
    return Episode(spec=spec, observable=observable, oracle=oracle)


def make_episode(split: str, mechanism: str, episode_index: int, *,
                 steps: int = 60, intervention: Intervention | None = None,
                 observe_dims: tuple[int, ...] | None = None,
                 obs_noise: float = 0.0, base_seed: int = BASE_SEED) -> Episode:
    spec = EpisodeSpec(split=split, mechanism=mechanism, episode_index=episode_index,
                       steps=steps, intervention=intervention,
                       observe_dims=observe_dims, obs_noise=obs_noise)
    world = make_world(spec, base_seed=base_seed)
    return simulate(world, spec, base_seed=base_seed)
