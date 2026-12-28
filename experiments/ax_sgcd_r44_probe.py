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

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np

GENERATOR_VERSION = "sgcd_r44_probe_v1"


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
    # Non-ancestor autonomous node k: independent of i/j, for irrelevant-do control.
    include_k: bool = True
    c: float = 0.7
    x_k0: float = 0.5
    u_k: float = 0.0
    do_k_phase3: Optional[float] = None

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
    rng_xk = _stream(noise_seed, 5)
    rng_yk = _stream(noise_seed, 6)

    x_i = np.zeros(total, dtype=float)
    x_j = np.zeros(total, dtype=float)
    r_state = np.zeros(total, dtype=float)
    y_i = np.zeros(total, dtype=float)
    y_j = np.zeros(total, dtype=float)
    x_k = np.zeros(total, dtype=float)
    y_k = np.zeros(total, dtype=float)
    do_i = np.full(total, np.nan, dtype=float)  # NaN = no intervention
    do_j = np.full(total, np.nan, dtype=float)
    do_k = np.full(total, np.nan, dtype=float)

    xi = float(config.x_i0)
    xj = float(config.x_j0)
    r = float(r0)
    xk = float(config.x_k0) if config.include_k else 0.0

    for t in range(total):
        in_phase1 = t < config.t_phase1
        in_phase2 = config.t_phase1 <= t < config.t_phase2_start + config.t_phase2
        if in_phase1:
            di, dj = np.nan, np.nan
        elif in_phase2:
            di, dj = 0.0, 0.0
        else:
            di, dj = np.nan, float(config.do_xj_phase3)
        dk = (
            float(config.do_k_phase3)
            if (config.include_k and config.do_k_phase3 is not None and not in_phase1 and not in_phase2)
            else np.nan
        )
        do_i[t] = di
        do_j[t] = dj
        do_k[t] = dk

        # Transition order step 1: apply current-time intervention before
        # recording and before the relation-state update.
        if not np.isnan(di):
            xi = float(di)
        if not np.isnan(dj):
            xj = float(dj)
        if not np.isnan(dk):
            xk = float(dk)

        x_i[t] = xi
        x_j[t] = xj
        x_k[t] = xk
        r_state[t] = r

        if noise_seed is None:
            eta_i = eta_j = eta_k = eps_i = eps_j = eps_k = zeta = 0.0
        else:
            eta_i = float(rng_yi.standard_normal())
            eta_j = float(rng_yj.standard_normal())
            eta_k = float(rng_yk.standard_normal())
            eps_i = float(rng_xi.standard_normal())
            eps_j = float(rng_xj.standard_normal())
            eps_k = float(rng_xk.standard_normal())
            zeta = float(rng_r.standard_normal())

        y_i[t] = xi + config.sigma_y * eta_i
        y_j[t] = xj + config.sigma_y * eta_j
        y_k[t] = xk + config.sigma_y * eta_k

        # Transition step 3: relation update uses the clamped/current x values.
        r_next = config.alpha * r + config.beta * xi * xj + config.gamma * zeta
        # Transition step 4: endpoint updates use r_t and current x_j(t).
        xi_next = config.a * xi + r * xj + config.u_i + config.sigma_x * eps_i
        xj_next = config.b * xj + config.u_j + config.sigma_x * eps_j
        xk_next = config.c * xk + config.u_k + config.sigma_x * eps_k if config.include_k else 0.0

        xi, xj, xk, r = xi_next, xj_next, xk_next, r_next

    return {
        "config": asdict(config),
        "r0": float(r0),
        "noise_seed": noise_seed,
        "x_i": x_i,
        "x_j": x_j,
        "r_state": r_state,
        "y_i": y_i,
        "y_j": y_j,
        "x_k": x_k,
        "y_k": y_k,
        "do_i": do_i,
        "do_j": do_j,
        "do_k": do_k,
        "phase2_start": config.t_phase2_start,
        "phase3_start": config.t_phase3_start,
    }


def observable_view(result: Dict[str, Any]) -> Dict[str, Any]:
    """The only model-visible fields: observations and intervention flags.

    Deliberately excludes r_state, r0, noise_seed, episode_id, and manifest fields.
    """
    view = {
        "y_i": result["y_i"].copy(),
        "y_j": result["y_j"].copy(),
        "do_i": result["do_i"].copy(),
        "do_j": result["do_j"].copy(),
    }
    if "y_k" in result and result.get("config", {}).get("include_k", True):
        view["y_k"] = result["y_k"].copy()
        view["do_k"] = result["do_k"].copy()
    return view


def simulate_ab(
    config: ProbeConfig,
    noise_seed: Optional[int] = None,
    paired: bool = True,
    noise_seed_b: Optional[int] = None,
) -> Dict[str, Any]:
    """Run A/B pair.

    paired=True and noise_seed given: common random numbers (CRN) diagnostic.
    paired=False: B gets a separate noise stream (if noise_seed_b is None,
    derived deterministically as noise_seed+1000003); not CRN.
    """
    if paired:
        seed_a, seed_b = noise_seed, noise_seed
    else:
        seed_a = noise_seed
        seed_b = noise_seed_b if noise_seed_b is not None else (
            None if noise_seed is None else int(noise_seed) + 1_000_003
        )
    a = simulate_episode(config, config.r0_a, noise_seed=seed_a)
    b = simulate_episode(config, config.r0_b, noise_seed=seed_b)
    return {
        "A": a,
        "B": b,
        "paired_common_random_numbers": bool(paired and noise_seed is not None),
        "seed_a": seed_a,
        "seed_b": seed_b,
    }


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


def config_sha256(config: ProbeConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_manifest(
    config: ProbeConfig,
    pair: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit manifest: config hash, environment, CRN policy, optional output hashes."""
    cfg_dict = asdict(config)
    manifest: Dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "config": cfg_dict,
        "config_sha256": config_sha256(config),
        "phase_lengths": [config.t_phase1, config.t_phase2, config.t_phase3],
        "boundary_order": "do_before_record_and_relation_update",
        "phase3_do_semantics": "sustained_do_xj_replaces_equation",
        "crn_policy": "paired_common_random_numbers_only_for_diagnostic; independent_noise_required_for_formal_eval",
        "model_input_fields": ["y_i", "y_j", "do_i", "do_j", "y_k", "do_k"],
        "forbidden_model_inputs": ["r_state", "r0", "noise_seed", "episode_id", "manifest", "seed", "filename"],
    }
    if pair is not None:
        manifest["paired_common_random_numbers"] = bool(pair.get("paired_common_random_numbers", False))
        manifest["seed_a"] = pair.get("seed_a")
        manifest["seed_b"] = pair.get("seed_b")
        manifest["observable_hashes"] = {}
        for ep in ("A", "B"):
            for key in ("y_i", "y_j", "y_k", "do_i", "do_j", "do_k"):
                if key in pair[ep]:
                    manifest["observable_hashes"][f"{ep}.{key}"] = _array_sha256(pair[ep][key])
    return manifest


def known_dynamics_r0_estimate(config: ProbeConfig, result: Dict[str, Any]) -> Dict[str, Any]:
    """Phase-I OLS estimate of r0 for known dynamics (requires beta=gamma=0, y=x).

    Model: x_i(t+1)-a*x_i(t)-u_i = r0 * alpha^t * x_j(t) + sigma_x eps.
    """
    if config.beta != 0.0 or config.gamma != 0.0:
        raise ValueError("known_dynamics_r0_estimate requires beta=0 and gamma=0")
    if config.sigma_y != 0.0:
        raise ValueError("known_dynamics_r0_estimate requires noiseless y=x (sigma_y=0)")
    t1 = config.t_phase1
    if t1 < 2:
        return {"identifiable": False, "reason": "phase1_too_short", "excitation_energy": 0.0}
    t_idx = np.arange(t1 - 1)
    x_i = result["x_i"]
    x_j = result["x_j"]
    z = (config.alpha ** t_idx) * x_j[:t1 - 1]
    response = x_i[1:t1] - config.a * x_i[:t1 - 1] - config.u_i
    denom = float(np.dot(z, z))
    if denom < 1e-12:
        return {
            "identifiable": False,
            "reason": "no_excitation_sum_xj2_zero",
            "excitation_energy": denom,
            "r0_hat": None,
            "se": None,
        }
    r_hat = float(np.dot(z, response) / denom)
    se = float(config.sigma_x / np.sqrt(denom)) if config.sigma_x > 0 else 0.0
    return {
        "identifiable": True,
        "reason": "excited",
        "excitation_energy": denom,
        "r0_hat": r_hat,
        "se": se,
        "ci95": [r_hat - 1.96 * se, r_hat + 1.96 * se],
    }


def unknown_dynamics_design_rank(config: ProbeConfig, result: Dict[str, Any]) -> Dict[str, Any]:
    """Check local design rank for (a, r0, u_i) in Phase I (requires beta=0).

    Design columns: [x_i(t), alpha^t*x_j(t), 1] for t=0..T1-2.
    If x_j is constant and alpha=1, the r0 and u_i columns are collinear:
    only r0+u_i is identifiable without further assumptions.
    """
    if config.beta != 0.0 or config.gamma != 0.0:
        raise ValueError("unknown_dynamics_design_rank requires beta=0 and gamma=0")
    t1 = config.t_phase1
    t_idx = np.arange(t1 - 1)
    x_i = result["x_i"]
    x_j = result["x_j"]
    design = np.column_stack([
        x_i[:t1 - 1],
        (config.alpha ** t_idx) * x_j[:t1 - 1],
        np.ones(t1 - 1),
    ])
    rank = int(np.linalg.matrix_rank(design, tol=1e-9))
    return {
        "rank": rank,
        "n_columns": 3,
        "all_three_identifiable_linearized": bool(rank == 3),
        "r0_and_ui_columns_collinear": bool(
            np.linalg.matrix_rank(design[:, [1, 2]], tol=1e-9) < 2
        ),
        "note": "local design rank only; nonlinear/global identifiability needs separate analysis",
    }


def history_future_mismatch_control(pair: Dict[str, Any]) -> Dict[str, float]:
    """Fixture-level alignment control using a deterministic sign predictor.

    The predictor reads only observable Phase-I history and predicts the sign of
    the Phase-III x_i readout. Aligned pairing should be correct; cross-episode
    history/future mismatch should degrade. This is a leakage/alignment control,
    not a learned model.
    """
    t1 = pair["A"]["phase2_start"]
    t3 = pair["A"]["phase3_start"]

    def pred_sign(ep: Dict[str, Any]) -> float:
        return 1.0 if ep["y_i"][t1 - 1] >= 0 else -1.0

    def actual_sign(ep: Dict[str, Any]) -> float:
        return 1.0 if ep["x_i"][t3 + 1] >= 0 else -1.0

    aligned = float(pred_sign(pair["A"]) == actual_sign(pair["A"])) + float(
        pred_sign(pair["B"]) == actual_sign(pair["B"])
    )
    mismatched = float(pred_sign(pair["A"]) == actual_sign(pair["B"])) + float(
        pred_sign(pair["B"]) == actual_sign(pair["A"])
    )
    return {
        "aligned_correct_out_of_2": aligned,
        "mismatched_correct_out_of_2": mismatched,
        "degraded_under_mismatch": bool(aligned > mismatched),
    }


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

    # Non-ancestor node k intervention must not alter target edge readout.
    cfg_k0 = ProbeConfig(**{**asdict(cfg), "do_k_phase3": None})
    cfg_k1 = ProbeConfig(**{**asdict(cfg), "do_k_phase3": 7.0})
    k0 = simulate_episode(cfg_k0, cfg_k0.r0_a, noise_seed=None)
    k1 = simulate_episode(cfg_k1, cfg_k1.r0_a, noise_seed=None)
    non_ancestor_invariant = bool(
        np.array_equal(k0["y_i"], k1["y_i"])
        and np.array_equal(k0["y_j"], k1["y_j"])
        and np.array_equal(k0["x_i"], k1["x_i"])
        and np.array_equal(k0["x_j"], k1["x_j"])
        and np.array_equal(k0["r_state"], k1["r_state"])
    )

    # Independent-noise evaluation must not be CRN; Phase II observations differ
    # once sigma_y > 0 because A/B noise streams are independent.
    noisy_cfg = ProbeConfig(**{**asdict(cfg), "sigma_x": 1e-3, "sigma_y": 1e-3})
    indep = simulate_ab(noisy_cfg, noise_seed=123, paired=False)
    crn = simulate_ab(noisy_cfg, noise_seed=123, paired=True)
    indep_phase2_diff = float(np.max(np.abs(
        indep["A"]["y_i"][indep["A"]["phase2_start"]:indep["A"]["phase3_start"]]
        - indep["B"]["y_i"][indep["B"]["phase2_start"]:indep["B"]["phase3_start"]]
    )))
    crn_phase2_diff = float(np.max(np.abs(
        crn["A"]["y_i"][crn["A"]["phase2_start"]:crn["A"]["phase3_start"]]
        - crn["B"]["y_i"][crn["B"]["phase2_start"]:crn["B"]["phase3_start"]]
    )))

    known_cfg = ProbeConfig(**{**asdict(cfg), "beta": 0.0, "gamma": 0.0})
    known_ep = simulate_episode(known_cfg, known_cfg.r0_a, noise_seed=None)
    known = known_dynamics_r0_estimate(known_cfg, known_ep)
    unknown_rank = unknown_dynamics_design_rank(known_cfg, known_ep)
    mismatch = history_future_mismatch_control(pair)
    manifest = build_manifest(cfg, pair)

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
        "non_ancestor_do_invariant": non_ancestor_invariant,
        "crn_phase2_diff_should_be_zero": crn_phase2_diff,
        "independent_noise_phase2_diff_should_be_nonzero": indep_phase2_diff,
        "independent_noise_phase2_nonzero": bool(indep_phase2_diff > 0.0),
        "known_dynamics_r0_identifiable": bool(known["identifiable"]),
        "known_dynamics_r0_hat": known.get("r0_hat"),
        "unknown_dynamics_design_rank": unknown_rank,
        "history_future_mismatch": mismatch,
        "manifest_config_sha256": manifest["config_sha256"],
        "phase_lengths": [cfg.t_phase1, cfg.t_phase2, cfg.t_phase3],
        "boundary_order": "do_before_record_and_relation_update",
    }
    return checks


if __name__ == "__main__":
    import json
    print(json.dumps(run_correctness_checks(), indent=2, ensure_ascii=False))