"""Isolated pure-synthetic SGCD R44 three-phase probe (CPU-only, no 00.24 seeds).

This is a design/reference fixture, NOT a model benchmark and NOT an experiment on
00.24.  It implements the transition order clarified in
docs/AION_X_R44_ADVERSARIAL_REVIEW.md:

  1. apply current-time do(clamp) to x before recording y and before relation update
  2. record y_t = x_t + sigma_y * eta_t
  3. r_{t+1} = alpha*r_t + beta*x_i(t)*x_j(t) + gamma*xi_t
  4. x_i(t+1) = a*x_i(t) + r_t*x_j(t) + u_i + sigma_x*eps_i(t)
     x_j(t+1) = b*x_j(t) + u_j + sigma_x*eps_j(t)

Phases: I evidence -> II clamp do(x_i=0,x_j=0) -> III release and do(x_j=1).
All RNG streams are explicit and independent; no global RNG is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class ProbeConfig:
    alpha: float = 0.99
    beta: float = 0.05
    gamma: float = 0.0
    a: float = 0.8
    b: float = 0.9
    sigma_x: float = 0.0
    sigma_y: float = 0.0
    t_phase1: int = 10
    t_phase2: int = 15
    t_phase3: int = 5
    x_i0: float = 0.0
    x_j0: float = 1.0
    r0_a: float = 1.0
    r0_b: float = -1.0
    u_i: float = 0.0
    u_j: float = 0.0
    do_xj_phase3: float = 1.0
    oracle_threshold: float = 0.05

    def validate(self) -> None:
        if self.t_phase1 < 1 or self.t_phase2 < 1 or self.t_phase3 < 2:
            raise ValueError("phase lengths must be: phase1>=1, phase2>=1, phase3>=2")
        if self.alpha < 0.0 or self.alpha > 1.0:
            raise ValueError("alpha must be in [0,1]")
        if self.sigma_x < 0 or self.sigma_y < 0:
            raise ValueError("noise std must be nonnegative")
        if self.oracle_threshold <= 0:
            raise ValueError("oracle_threshold must be positive")

    @property
    def t_total(self) -> int:
        return self.t_phase1 + self.t_phase2 + self.t_phase3

    @property
    def t_phase2_start(self) -> int:
        return self.t_phase1

    @property
    def t_phase3_start(self) -> int:
        return self.t_phase1 + self.t_phase2


def _stream(seed: Optional[int], stream_id: int) -> np.random.Generator:
    if seed is None:
        # Deterministic no-noise fixture: still use an explicit local generator,
        # never the global numpy RNG.
        return np.random.Generator(np.random.PCG64(0))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(stream_id)])))


def simulate_episode(
    config: ProbeConfig,
    r0: float,
    noise_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Simulate one three-phase episode.

    If noise_seed is None, all noise is zero (deterministic correctness fixture).
    If noise_seed is provided, streams 0..4 are independent: r, x_i, x_j, y_i, y_j.
    """
    config.validate()
    total = config.t_total
    rng_r = _stream(noise_seed, 0)
    rng_xi = _stream(noise_seed, 1)
    rng_xj = _stream(noise_seed, 2)
    rng_yi = _stream(noise_seed, 3)
    rng_yj = _stream(noise_seed, 4)

    x_i = np.zeros(total, dtype=float)
    x_j = np.zeros(total, dtype=float)
    r_state = np.zeros(total, dtype=float)
    y_i = np.zeros(total, dtype=float)
    y_j = np.zeros(total, dtype=float)
    do_i = np.full(total, np.nan, dtype=float)  # NaN = no intervention
    do_j = np.full(total, np.nan, dtype=float)

    xi = float(config.x_i0)
    xj = float(config.x_j0)
    r = float(r0)

    for t in range(total):
        in_phase1 = t < config.t_phase1
        in_phase2 = config.t_phase1 <= t < config.t_phase2_start + config.t_phase2
        if in_phase1:
            di, dj = np.nan, np.nan
        elif in_phase2:
            di, dj = 0.0, 0.0
        else:
            di, dj = np.nan, float(config.do_xj_phase3)
        do_i[t] = di
        do_j[t] = dj

        # Transition order step 1: apply current-time intervention before
        # recording and before the relation-state update.
        if not np.isnan(di):
            xi = float(di)
        if not np.isnan(dj):
            xj = float(dj)

        x_i[t] = xi
        x_j[t] = xj
        r_state[t] = r

        if noise_seed is None:
            eta_i = eta_j = eps_i = eps_j = zeta = 0.0
        else:
            eta_i = float(rng_yi.standard_normal())
            eta_j = float(rng_yj.standard_normal())
            eps_i = float(rng_xi.standard_normal())
            eps_j = float(rng_xj.standard_normal())
            zeta = float(rng_r.standard_normal())

        y_i[t] = xi + config.sigma_y * eta_i
        y_j[t] = xj + config.sigma_y * eta_j

        # Transition step 3: relation update uses the clamped/current x values.
        r_next = config.alpha * r + config.beta * xi * xj + config.gamma * zeta
        # Transition step 4: endpoint updates use r_t and current x_j(t).
        xi_next = config.a * xi + r * xj + config.u_i + config.sigma_x * eps_i
        xj_next = config.b * xj + config.u_j + config.sigma_x * eps_j

        xi, xj, r = xi_next, xj_next, r_next

    return {
        "config": asdict(config),
        "r0": float(r0),
        "noise_seed": noise_seed,
        "x_i": x_i,
        "x_j": x_j,
        "r_state": r_state,
        "y_i": y_i,
        "y_j": y_j,
        "do_i": do_i,
        "do_j": do_j,
        "phase2_start": config.t_phase2_start,
        "phase3_start": config.t_phase3_start,
    }


def observable_view(result: Dict[str, Any]) -> Dict[str, Any]:
    """The only model-visible fields: observations and intervention flags.

    Deliberately excludes r_state, r0, noise_seed, and any episode label/seed.
    """
    return {
        "y_i": result["y_i"].copy(),
        "y_j": result["y_j"].copy(),
        "do_i": result["do_i"].copy(),
        "do_j": result["do_j"].copy(),
    }


def simulate_ab(config: ProbeConfig, noise_seed: Optional[int] = None) -> Dict[str, Any]:
    """Run A/B pair. Same noise_seed gives paired common random numbers by design."""
    a = simulate_episode(config, config.r0_a, noise_seed=noise_seed)
    b = simulate_episode(config, config.r0_b, noise_seed=noise_seed)
    return {"A": a, "B": b, "paired_common_random_numbers": noise_seed is not None}


def phase1_evidence_max_abs_diff(pair: Dict[str, Any]) -> float:
    a, b = pair["A"], pair["B"]
    end = a["phase2_start"]
    return float(max(
        np.max(np.abs(a["y_i"][:end] - b["y_i"][:end])),
        np.max(np.abs(a["y_j"][:end] - b["y_j"][:end])),
    ))


def phase2_silent_max_abs_diff(pair: Dict[str, Any], observable_only: bool = True) -> float:
    a, b = pair["A"], pair["B"]
    start, end = a["phase2_start"], a["phase3_start"]
    if observable_only:
        ai, bi = a["y_i"][start:end], b["y_i"][start:end]
        aj, bj = a["y_j"][start:end], b["y_j"][start:end]
    else:
        ai, bi = a["x_i"][start:end], b["x_i"][start:end]
        aj, bj = a["x_j"][start:end], b["x_j"][start:end]
    return float(max(np.max(np.abs(ai - bi)), np.max(np.abs(aj - bj))))


def phase2_relation_diff(pair: Dict[str, Any]) -> float:
    a, b = pair["A"], pair["B"]
    start, end = a["phase2_start"], a["phase3_start"]
    return float(np.max(np.abs(a["r_state"][start:end] - b["r_state"][start:end])))


def phase3_oracle_max_abs_diff(pair: Dict[str, Any]) -> float:
    a, b = pair["A"], pair["B"]
    start = a["phase3_start"]
    return float(np.max(np.abs(a["x_i"][start:] - b["x_i"][start:])))


def run_correctness_checks(config: Optional[ProbeConfig] = None) -> Dict[str, Any]:
    """Deterministic correctness checks only; no training or sampling."""
    cfg = config or ProbeConfig()
    pair = simulate_ab(cfg, noise_seed=None)
    p1_diff = phase1_evidence_max_abs_diff(pair)
    p2_obs_diff = phase2_silent_max_abs_diff(pair, observable_only=True)
    p2_latent_diff = phase2_relation_diff(pair)
    p3_diff = phase3_oracle_max_abs_diff(pair)
    same = simulate_ab(cfg, noise_seed=None)
    same_r_pair = {
        "A": simulate_episode(cfg, cfg.r0_a, noise_seed=None),
        "B": simulate_episode(cfg, cfg.r0_a, noise_seed=None),
    }

    # Zero-relation ablation: must disable r0, beta, gamma together.
    zero_cfg = ProbeConfig(**{**asdict(cfg), "r0_a": 0.0, "r0_b": 0.0, "beta": 0.0, "gamma": 0.0})
    zero_pair = simulate_ab(zero_cfg, noise_seed=None)
    zero_diff = phase3_oracle_max_abs_diff(zero_pair)

    # No-evidence control: x_j is never excited and beta=0, so r never affects y.
    no_exc = ProbeConfig(**{**asdict(cfg), "x_j0": 0.0, "b": 0.0, "u_j": 0.0, "beta": 0.0})
    no_exc_pair = simulate_ab(no_exc, noise_seed=None)
    no_exc_p1 = phase1_evidence_max_abs_diff(no_exc_pair)

    checks = {
        "phase1_evidence_max_abs_diff": p1_diff,
        "phase1_evidence_present": bool(p1_diff > 0.0),
        "phase2_observable_max_abs_diff": p2_obs_diff,
        "phase2_observable_bitwise_equal": bool(p2_obs_diff == 0.0),
        "phase2_relation_max_abs_diff": p2_latent_diff,
        "phase2_relation_preserved": bool(p2_latent_diff > 0.0),
        "phase3_oracle_max_abs_diff": p3_diff,
        "phase3_oracle_above_threshold": bool(p3_diff >= cfg.oracle_threshold),
        "same_r_bitwise_equal": bool(
            np.array_equal(same_r_pair["A"]["y_i"], same_r_pair["B"]["y_i"])
            and np.array_equal(same_r_pair["A"]["y_j"], same_r_pair["B"]["y_j"])
            and np.array_equal(same_r_pair["A"]["r_state"], same_r_pair["B"]["r_state"])
        ),
        "repeat_bitwise_equal": bool(
            np.array_equal(pair["A"]["y_i"], same["A"]["y_i"])
            and np.array_equal(pair["B"]["y_i"], same["B"]["y_i"])
        ),
        "zero_relation_ablation_max_abs_diff": zero_diff,
        "zero_relation_ablation_passes": bool(zero_diff == 0.0),
        "no_excitation_phase1_max_abs_diff": no_exc_p1,
        "no_excitation_unidentifiable_expected": bool(no_exc_p1 == 0.0),
        "phase_lengths": [cfg.t_phase1, cfg.t_phase2, cfg.t_phase3],
        "boundary_order": "do_before_record_and_relation_update",
    }
    return checks


if __name__ == "__main__":
    import json
    print(json.dumps(run_correctness_checks(), indent=2, ensure_ascii=False))