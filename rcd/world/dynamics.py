"""Minimal reproducible synthetic dynamical world for AION-X RCD M0.

The generator intentionally starts with a fully observed linear dynamical system.
It is a correctness fixture, not evidence of a novel learning mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class WorldConfig:
    n_nodes: int = 4
    horizon: int = 64
    burn_in: int = 8
    coupling_scale: float = 0.18
    self_damping: float = 0.55
    process_noise: float = 0.01
    observation_noise: float = 0.0
    intervention_node: Optional[int] = None
    intervention_value: float = 0.8
    intervention_start: Optional[int] = None
    intervention_stop: Optional[int] = None

    def validate(self) -> None:
        if self.n_nodes < 2:
            raise ValueError("n_nodes must be >= 2")
        if self.horizon < 2 or self.burn_in < 0:
            raise ValueError("horizon must be >= 2 and burn_in >= 0")
        if not 0.0 <= self.self_damping < 1.0:
            raise ValueError("self_damping must be in [0, 1)")
        if self.coupling_scale < 0 or self.process_noise < 0 or self.observation_noise < 0:
            raise ValueError("scales/noise must be non-negative")
        if self.intervention_node is not None:
            if not 0 <= self.intervention_node < self.n_nodes:
                raise ValueError("intervention_node out of range")
            start = 0 if self.intervention_start is None else self.intervention_start
            stop = self.horizon if self.intervention_stop is None else self.intervention_stop
            if not (0 <= start < stop <= self.horizon):
                raise ValueError("intervention interval must satisfy 0 <= start < stop <= horizon")


@dataclass(frozen=True)
class Episode:
    observations: np.ndarray
    latent_states: np.ndarray
    adjacency: np.ndarray
    coefficients: np.ndarray
    intervention_mask: np.ndarray
    intervention_values: np.ndarray
    seed: int


def _stable_matrix(n: int, rng: np.random.Generator, scale: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
    """Create sparse directed couplings and conservatively bound operator norm."""
    adjacency = (rng.random((n, n)) < 0.35).astype(np.float64)
    np.fill_diagonal(adjacency, 0.0)
    raw = rng.normal(0.0, scale, size=(n, n)) * adjacency
    raw_norm = float(np.linalg.norm(raw, ord=2))
    available = max(0.0, 0.90 - damping)
    if raw_norm > available and raw_norm > 0.0:
        raw *= available / raw_norm
    operator = damping * np.eye(n) + raw
    return adjacency, operator


def generate_episode(seed: int, config: WorldConfig = WorldConfig()) -> Episode:
    """Generate an episode with independent RNG streams for structure/process/observation."""
    config.validate()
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
                j = config.intervention_node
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
    return Episode(
        observations=observations,
        latent_states=visible_states,
        adjacency=adjacency,
        coefficients=operator,
        intervention_mask=visible_mask,
        intervention_values=visible_values,
        seed=int(seed),
    )
