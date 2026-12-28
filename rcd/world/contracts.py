"""RCD world/observation contracts.

Observable fields are exactly the fields an agent may read. Hidden world fields
(parameters, seed, split, mechanism label) live only in the oracle object and
are rejected by validate_observable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FORBIDDEN_OBSERVABLE_FIELDS = (
    "params", "A1", "A2", "B", "sigma_process", "obs_noise", "seed", "split",
    "mechanism", "mechanism_family", "oracle", "hidden_params", "spectral_radius",
)

OBSERVABLE_FIELDS = (
    "generator_version", "steps", "D", "lags", "observe_dims",
    "observations", "interventions", "dt",
)


@dataclass(frozen=True)
class Intervention:
    node: int
    value: float
    start: int
    end: int


@dataclass
class EpisodeSpec:
    split: str
    mechanism: str
    episode_index: int
    steps: int = 60
    intervention: Intervention | None = None
    observe_dims: tuple[int, ...] | None = None
    obs_noise: float = 0.0


@dataclass
class Episode:
    spec: EpisodeSpec
    observable: dict[str, Any]
    oracle: dict[str, Any] = field(default_factory=dict)


def validate_observable(obj: dict[str, Any]) -> None:
    leaked = sorted(set(obj) & set(FORBIDDEN_OBSERVABLE_FIELDS))
    if leaked:
        raise ValueError(f"forbidden fields in observable: {leaked}")
