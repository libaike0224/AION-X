"""Reproducible synthetic dynamical world for AION-X RCD M0.

The public generator returns observations only. Ground truth is available only
through the explicitly named oracle generator for evaluator/test code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math
import numbers

import numpy as np

MAX_OPERATOR_NORM = 0.90


@dataclass(frozen=True)
class WorldConfig:
    n_nodes: int = 4
    horizon: int = 64
    burn_in: int = 66
    coupling_scale: float = 0.18
    self_damping: float = 0.55
    process_noise: float = 0.01
    observation_noise: float = 0.0
    intervention_node: Optional[int] = None
    intervention_value: float = 0.8
    intervention_start: Optional[int] = None
    intervention_stop: Optional[int] = None

    def validate(self) -> None:
        for name in ("n_nodes", "horizon", "burn_in"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise ValueError(f"{name} must be an integer")
        if self.n_nodes < 2:
            raise ValueError("n_nodes must be >= 2")
        if self.horizon < 2 or self.burn_in < 0:
            raise ValueError("horizon must be >= 2 and burn_in >= 0")
        for name in ("coupling_scale", "process_noise", "observation_noise"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("self_damping", "intervention_value"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= self.self_damping <= MAX_OPERATOR_NORM:
            raise ValueError(f"self_damping must be in [0, {MAX_OPERATOR_NORM}]")
        if self.intervention_node is None:
            if self.intervention_start is not None or self.intervention_stop is not None:
                raise ValueError("intervention_start/stop require intervention_node")
        else:
            if isinstance(self.intervention_node, bool) or not isinstance(self.intervention_node, numbers.Integral):
                raise ValueError("intervention_node must be an integer")
            if not 0 <= self.intervention_node < self.n_nodes:
                raise ValueError("intervention_node out of range")
            for name in ("intervention_start", "intervention_stop"):
                value = getattr(self, name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, numbers.Integral)):
                    raise ValueError(f"{name} must be an integer")
            start = 0 if self.intervention_start is None else self.intervention_start
            stop = self.horizon if self.intervention_stop is None else self.intervention_stop
            if not (0 <= start < stop <= self.horizon):
                raise ValueError("intervention interval must satisfy 0 <= start < stop <= horizon")


@dataclass(frozen=True)
class ObservableEpisode:
    """Only data legitimately visible to a learner."""
    observations: np.ndarray
    intervention_mask: np.ndarray
    intervention_values: np.ndarray


@dataclass(frozen=True)
class OracleEpisode:
    """Evaluator-only truth bundle. Never pass this object to a learner."""
    observable: ObservableEpisode
    latent_states: np.ndarray
    adjacency: np.ndarray
    coefficients: np.ndarray
    seed: int


def recommended_burn_in(contraction_bound: float = MAX_OPERATOR_NORM,
                        residual_tolerance: float = 1e-3) -> int:
    """Steps needed to shrink a deterministic transient below tolerance."""
    if not math.isfinite(contraction_bound) or not 0.0 <= contraction_bound < 1.0:
        raise ValueError("contraction_bound must be finite and in [0, 1)")
    if not math.isfinite(residual_tolerance) or not 0.0 < residual_tolerance < 1.0:
        raise ValueError("residual_tolerance must be finite and in (0, 1)")
    if contraction_bound == 0.0:
        return 0
    return int(math.ceil(math.log(residual_tolerance) / math.log(contraction_bound)))


def _stable_matrix(n: int, rng: np.random.Generator, scale: float,
                   damping: float) -> tuple[np.ndarray, np.ndarray]:
    """Create sparse couplings; adjacency is defined by final nonzero support."""
    sampled_support = (rng.random((n, n)) < 0.35)
    np.fill_diagonal(sampled_support, False)
    raw = rng.normal(0.0, scale, size=(n, n)) * sampled_support
    raw_norm = float(np.linalg.norm(raw, ord=2))
    available = MAX_OPERATOR_NORM - damping
    if raw_norm > available and raw_norm > 0.0:
        raw *= available / raw_norm
    raw[raw == 0.0] = 0.0
    adjacency = raw != 0.0
    operator = damping * np.eye(n, dtype=np.float64) + raw
    actual_norm = float(np.linalg.norm(operator, ord=2))
    if actual_norm > MAX_OPERATOR_NORM + 1e-12:
        raise RuntimeError("operator norm contract violated")
    if not np.array_equal(adjacency, (operator - damping * np.eye(n)) != 0.0):
        raise RuntimeError("adjacency does not match final off-diagonal support")
    return adjacency.astype(np.int8), operator


def _generate_oracle_episode(seed: int, config: WorldConfig) -> OracleEpisode:
    config.validate()
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise ValueError("seed must be an integer")
    structure_ss, process_ss, observation_ss = np.random.SeedSequence(int(seed)).spawn(3)
    structure_rng = np.random.default_rng(structure_ss)
    process_rng = np.random.default_rng(process_ss)
    observation_rng = np.random.default_rng(observation_ss)

    adjacency, operator = _stable_matrix(
        config.n_nodes, structure_rng, config.coupling_scale, config.self_damping
    )
    states = np.zeros((config.horizon + config.burn_in + 1, config.n_nodes), dtype=np.float64)
    mask = np.zeros_like(states, dtype=bool)
    intervention_values = np.full_like(states, np.nan)

    for t in range(1, states.shape[0]):
        next_state = operator @ states[t - 1]
        next_state += process_rng.normal(0.0, config.process_noise, size=config.n_nodes)
        visible_t = t - 1 - config.burn_in
        if config.intervention_node is not None and 0 <= visible_t < config.horizon:
            start = 0 if config.intervention_start is None else config.intervention_start
            stop = config.horizon if config.intervention_stop is None else config.intervention_stop
            if start <= visible_t < stop:
                j = int(config.intervention_node)
                next_state[j] = config.intervention_value
                mask[t, j] = True
                intervention_values[t, j] = config.intervention_value
        states[t] = next_state

    start_idx = config.burn_in + 1
    stop_idx = start_idx + config.horizon
    visible_states = states[start_idx:stop_idx].copy()
    visible_mask = mask[start_idx:stop_idx].copy()
    visible_values = intervention_values[start_idx:stop_idx].copy()
    observations = visible_states + observation_rng.normal(
        0.0, config.observation_noise, size=visible_states.shape
    )
    observable = ObservableEpisode(
        observations=observations,
        intervention_mask=visible_mask,
        intervention_values=visible_values,
    )
    return OracleEpisode(
        observable=observable,
        latent_states=visible_states,
        adjacency=adjacency,
        coefficients=operator,
        seed=int(seed),
    )


def generate_episode(seed: int, config: WorldConfig = WorldConfig()) -> ObservableEpisode:
    """Learner-facing API: returns no seed, latent state, graph, or coefficients."""
    return _generate_oracle_episode(seed, config).observable


def generate_oracle_episode(seed: int, config: WorldConfig = WorldConfig()) -> OracleEpisode:
    """Evaluator-only API. Keep its result outside the learner process/interface."""
    return _generate_oracle_episode(seed, config)
