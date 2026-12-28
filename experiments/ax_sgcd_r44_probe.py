"""Isolated pure-synthetic SGCD M0 probe (CPU-only, no 00.24 seeds).

R46 update: this is a design/reference fixture, NOT a model benchmark and NOT an
experiment on 00.24.  It implements the transition order clarified in
docs/AION_X_R44_ADVERSARIAL_REVIEW.md:

  1. apply current-time do(clamp) to x before recording y and before relation update
  2. record y_t = x_t + sigma_y * eta_t
  3. r_{t+1} = alpha*r_t + beta*x_i(t)*x_j(t) + gamma*xi_t
  4. x_i(t+1) = a*x_i(t) + r_t*x_j(t) + u_i + sigma_x*eps_i(t)
     x_j(t+1) = b*x_j(t) + k_to_j*x_k(t) + m_to_j*x_m(t) + u_j + sigma_x*eps_j(t)
     x_k(t+1) = c*x_k(t) + u_k + sigma_x*eps_k(t)
     x_m(t+1) = d_m*x_m(t) + u_m + sigma_x*eps_m(t)

Phases: I evidence -> II clamp do(x_i=0,x_j=0) -> III release and do(x_j=1).
All RNG streams are explicit and independent; no global RNG is used.

Identifiability functions take only the observable view (y/do).  Latent oracle
views are explicitly separate and are never accepted by identifier functions.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GENERATOR_VERSION = "sgcd_r46_probe_v2"

# Pre-registered grid for the known-dynamics diagnostic only.
R_GRID: Tuple[float, ...] = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)

FORBIDDEN_MODEL_INPUTS: Tuple[str, ...] = (
    "r_state",
    "r0",
    "x_i",
    "x_j",
    "x_k",
    "x_m",
    "noise_seed",
    "episode_id",
    "manifest",
    "seed",
    "filename",
    "config",
)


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
    # Node k: autonomous by default (non-ancestor). Set k_to_j != 0 to make k
    # an ancestor of j (and therefore of the target x_i via j -> i).
    include_k: bool = True
    c: float = 0.7
    x_k0: float = 0.5
    u_k: float = 0.0
    do_k_phase1: Optional[float] = None
    do_k_phase3: Optional[float] = None
    k_to_j: float = 0.0
    # Node m: second autonomous node, used as the non-ancestor negative control.
    include_m: bool = True
    d_m: float = 0.6
    x_m0: float = 0.25
    u_m: float = 0.0
    do_m_phase3: Optional[float] = None
    m_to_j: float = 0.0
    r_grid: Tuple[float, ...] = R_GRID

    def validate(self) -> None:
        if self.t_phase1 < 1 or self.t_phase2 < 1 or self.t_phase3 < 2:
            raise ValueError("phase lengths must be: phase1>=1, phase2>=1, phase3>=2")
        if self.alpha < 0.0 or self.alpha > 1.0:
            raise ValueError("alpha must be in [0,1]")
        if self.sigma_x < 0 or self.sigma_y < 0:
            raise ValueError("noise std must be nonnegative")
        if self.oracle_threshold <= 0:
            raise ValueError("oracle_threshold must be positive")
        if len(self.r_grid) < 2:
            raise ValueError("r_grid must contain at least two points")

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
    If noise_seed is provided, streams 0..8 are independent:
    r, x_i, x_j, y_i, y_j, x_k, y_k, x_m, y_m.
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
    rng_xm = _stream(noise_seed, 7)
    rng_ym = _stream(noise_seed, 8)

    x_i = np.zeros(total, dtype=float)
    x_j = np.zeros(total, dtype=float)
    r_state = np.zeros(total, dtype=float)
    y_i = np.zeros(total, dtype=float)
    y_j = np.zeros(total, dtype=float)
    x_k = np.zeros(total, dtype=float)
    y_k = np.zeros(total, dtype=float)
    x_m = np.zeros(total, dtype=float)
    y_m = np.zeros(total, dtype=float)
    do_i = np.full(total, np.nan, dtype=float)  # NaN = no intervention
    do_j = np.full(total, np.nan, dtype=float)
    do_k = np.full(total, np.nan, dtype=float)
    do_m = np.full(total, np.nan, dtype=float)

    xi = float(config.x_i0)
    xj = float(config.x_j0)
    r = float(r0)
    xk = float(config.x_k0) if config.include_k else 0.0
    xm = float(config.x_m0) if config.include_m else 0.0

    for t in range(total):
        in_phase1 = t < config.t_phase1
        in_phase2 = config.t_phase1 <= t < config.t_phase2_start + config.t_phase2
        if in_phase1:
            di, dj = np.nan, np.nan
        elif in_phase2:
            di, dj = 0.0, 0.0
        else:
            di, dj = np.nan, float(config.do_xj_phase3)
        dk = np.nan
        if config.include_k:
            if not in_phase1 and not in_phase2 and config.do_k_phase3 is not None:
                dk = float(config.do_k_phase3)
            elif in_phase1 and config.do_k_phase1 is not None:
                dk = float(config.do_k_phase1)
        dm = (
            float(config.do_m_phase3)
            if (config.include_m and config.do_m_phase3 is not None and not in_phase1 and not in_phase2)
            else np.nan
        )
        do_i[t] = di
        do_j[t] = dj
        do_k[t] = dk
        do_m[t] = dm

        # Transition order step 1: apply current-time intervention before
        # recording and before the relation-state update.
        if not np.isnan(di):
            xi = float(di)
        if not np.isnan(dj):
            xj = float(dj)
        if not np.isnan(dk):
            xk = float(dk)
        if not np.isnan(dm):
            xm = float(dm)

        x_i[t] = xi
        x_j[t] = xj
        x_k[t] = xk
        x_m[t] = xm
        r_state[t] = r

        if noise_seed is None:
            eta_i = eta_j = eta_k = eta_m = 0.0
            eps_i = eps_j = eps_k = eps_m = zeta = 0.0
        else:
            eta_i = float(rng_yi.standard_normal())
            eta_j = float(rng_yj.standard_normal())
            eta_k = float(rng_yk.standard_normal())
            eta_m = float(rng_ym.standard_normal())
            eps_i = float(rng_xi.standard_normal())
            eps_j = float(rng_xj.standard_normal())
            eps_k = float(rng_xk.standard_normal())
            eps_m = float(rng_xm.standard_normal())
            zeta = float(rng_r.standard_normal())

        y_i[t] = xi + config.sigma_y * eta_i
        y_j[t] = xj + config.sigma_y * eta_j
        y_k[t] = xk + config.sigma_y * eta_k
        y_m[t] = xm + config.sigma_y * eta_m

        # Transition step 3: relation update uses the clamped/current x values.
        r_next = config.alpha * r + config.beta * xi * xj + config.gamma * zeta
        # Transition step 4: endpoint updates use r_t and current x values.
        xi_next = config.a * xi + r * xj + config.u_i + config.sigma_x * eps_i
        xj_next = (
            config.b * xj
            + config.k_to_j * xk
            + config.m_to_j * xm
            + config.u_j
            + config.sigma_x * eps_j
        )
        xk_next = config.c * xk + config.u_k + config.sigma_x * eps_k if config.include_k else 0.0
        xm_next = config.d_m * xm + config.u_m + config.sigma_x * eps_m if config.include_m else 0.0

        xi, xj, xk, xm, r = xi_next, xj_next, xk_next, xm_next, r_next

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
        "x_m": x_m,
        "y_m": y_m,
        "do_i": do_i,
        "do_j": do_j,
        "do_k": do_k,
        "do_m": do_m,
        "phase2_start": config.t_phase2_start,
        "phase3_start": config.t_phase3_start,
    }


def observable_view(result: Dict[str, Any]) -> Dict[str, Any]:
    """The only model/identifier-visible fields: observations and intervention flags.

    Deliberately excludes r_state, r0, latent x_*, noise_seed, episode_id,
    config, manifest and seed fields.
    """
    view = {
        "y_i": result["y_i"].copy(),
        "y_j": result["y_j"].copy(),
        "do_i": result["do_i"].copy(),
        "do_j": result["do_j"].copy(),
    }
    cfg = result.get("config", {})
    if "y_k" in result and cfg.get("include_k", True):
        view["y_k"] = result["y_k"].copy()
        view["do_k"] = result["do_k"].copy()
    if "y_m" in result and cfg.get("include_m", True):
        view["y_m"] = result["y_m"].copy()
        view["do_m"] = result["do_m"].copy()
    return view


def latent_oracle_view(result: Dict[str, Any]) -> Dict[str, Any]:
    """Separate oracle-only view. Identifier functions must not accept this dict."""
    return {
        "x_i": result["x_i"].copy(),
        "x_j": result["x_j"].copy(),
        "r_state": result["r_state"].copy(),
        "r0": result["r0"],
        "noise_seed": result["noise_seed"],
    }


def _validate_observable(observable: Dict[str, Any]) -> None:
    if not isinstance(observable, dict):
        raise TypeError("identifier input must be an observable dict")
    bad = [k for k in FORBIDDEN_MODEL_INPUTS if k in observable]
    if bad:
        raise ValueError(f"identifier input contains forbidden latent/metadata fields: {bad}")
    if "y_i" not in observable or "y_j" not in observable:
        raise KeyError("observable input must contain y_i and y_j")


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


def _file_sha256(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def structural_edges(config: ProbeConfig) -> List[Tuple[str, str]]:
    """Edges implied by structural equations (not node names).

    i <- j is always present through r*x_j; k -> j appears only when k_to_j != 0;
    m -> j appears only when m_to_j != 0.
    """
    edges: List[Tuple[str, str]] = [("j", "i")]
    if config.include_k and config.k_to_j != 0.0:
        edges.append(("k", "j"))
    if config.include_m and config.m_to_j != 0.0:
        edges.append(("m", "j"))
    return edges


def graph_reachable(config: ProbeConfig, source: str, target: str) -> bool:
    adjacency: Dict[str, List[str]] = {}
    for u, v in structural_edges(config):
        adjacency.setdefault(u, []).append(v)
    seen = {source}
    stack = [source]
    while stack:
        cur = stack.pop()
        if cur == target:
            return True
        for nxt in adjacency.get(cur, []):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def build_manifest(
    config: ProbeConfig,
    pair: Optional[Dict[str, Any]] = None,
    execution: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit manifest: config hash, environment, code hashes, CRN policy, output hashes."""
    cfg_dict = asdict(config)
    repo_root = Path(__file__).resolve().parents[1]
    files = {
        "probe_script": "experiments/ax_sgcd_r44_probe.py",
        "unit_tests": "tests/unit/test_ax_sgcd_r44_probe.py",
        "runner": "experiments/run_r46_m0.py",
        "budget_ledger_template": "docs/AION_X_R45_M0_BUDGET_LEDGER_TEMPLATE.md",
        "requirements_lock": "requirements-r46.lock",
    }
    code_hashes = {
        name: _file_sha256(repo_root / rel)
        for name, rel in files.items()
    }
    manifest: Dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "git_commit": (execution or {}).get("git_commit", "UNCOMMITTED_LOCAL"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "requirements_lock_sha256": code_hashes.get("requirements_lock"),
        },
        "code_sha256": code_hashes,
        "config": cfg_dict,
        "config_sha256": config_sha256(config),
        "phase_lengths": [config.t_phase1, config.t_phase2, config.t_phase3],
        "boundary_order": "do_before_record_and_relation_update",
        "phase3_do_semantics": "sustained_do_xj_replaces_equation",
        "crn_policy": "paired_common_random_numbers_only_for_diagnostic; independent_noise_required_for_formal_eval",
        "model_input_fields": ["y_i", "y_j", "do_i", "do_j", "y_k", "do_k", "y_m", "do_m"],
        "forbidden_model_inputs": list(FORBIDDEN_MODEL_INPUTS),
        "structural_edges": [list(e) for e in structural_edges(config)],
    }
    if execution:
        for key in (
            "command",
            "started_at_utc",
            "ended_at_utc",
            "pytest",
            "environment_note",
        ):
            if key in execution:
                manifest[key] = execution[key]
    if pair is not None:
        manifest["paired_common_random_numbers"] = bool(pair.get("paired_common_random_numbers", False))
        manifest["seed_a"] = pair.get("seed_a")
        manifest["seed_b"] = pair.get("seed_b")
        manifest["observable_hashes"] = {}
        for ep in ("A", "B"):
            for key in ("y_i", "y_j", "y_k", "y_m", "do_i", "do_j", "do_k", "do_m"):
                if key in pair[ep]:
                    manifest["observable_hashes"][f"{ep}.{key}"] = _array_sha256(pair[ep][key])
    core = {k: v for k, v in manifest.items() if k != "manifest_core_sha256"}
    manifest["manifest_core_sha256"] = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return manifest


def _observable_hashes(view: Dict[str, Any]) -> Dict[str, str]:
    return {k: _array_sha256(np.asarray(v, dtype=float)) for k, v in view.items()}


def metadata_reshuffle_invariance(pair: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata/file-order shuffle must not change the observable input."""
    a = pair["A"]
    b = pair["B"]
    base_a = _observable_hashes(observable_view(a))
    base_b = _observable_hashes(observable_view(b))

    def shuffled(ep: Dict[str, Any], tag: str) -> Dict[str, Any]:
        out = dict(ep)
        out["episode_id"] = f"shuffled-{tag}"
        out["noise_seed"] = 999999 - int(ep.get("noise_seed") or 0)
        out["manifest"] = {"tag": tag, "file_order": [3, 1, 2]}
        out["seed"] = 424242
        out["filename"] = f"{tag}.npz"
        return out

    new_a = _observable_hashes(observable_view(shuffled(a, "A")))
    new_b = _observable_hashes(observable_view(shuffled(b, "B")))
    return {
        "invariant": bool(base_a == new_a and base_b == new_b),
        "metadata_fields_ignored": ["episode_id", "noise_seed", "manifest", "seed", "filename"],
        "A_observable_sha256": base_a,
        "B_observable_sha256": base_b,
    }


def forbidden_fields_audit(observable: Dict[str, Any]) -> Dict[str, Any]:
    present = [k for k in FORBIDDEN_MODEL_INPUTS if k in observable]
    return {"clean": len(present) == 0, "present_forbidden_fields": present}


def classification_label_permutation_control(pair: Dict[str, Any]) -> Dict[str, Any]:
    """Fixture-level classification label-permutation diagnostic only.

    Binary classification fixture: label = sign of r0 (A=+1, B=-1). The
    deterministic predictor reads only Phase-I observable y_i. This is not a
    model training/evaluation result.
    """
    t1 = pair["A"]["phase2_start"]

    def pred(ep: Dict[str, Any]) -> int:
        return 1 if ep["y_i"][t1 - 1] >= 0 else -1

    labels = {
        "A": 1 if pair["A"]["r0"] >= 0 else -1,
        "B": 1 if pair["B"]["r0"] >= 0 else -1,
    }
    permuted = {"A": labels["B"], "B": labels["A"]}
    aligned = float(pred(pair["A"]) == labels["A"]) + float(pred(pair["B"]) == labels["B"])
    permuted_correct = float(pred(pair["A"]) == permuted["A"]) + float(
        pred(pair["B"]) == permuted["B"]
    )
    return {
        "fixture_only": True,
        "task_type": "binary_classification_label_fixture",
        "aligned_correct_out_of_2": aligned,
        "permuted_correct_out_of_2": permuted_correct,
        "degraded_under_label_permutation": bool(aligned > permuted_correct),
    }


def history_future_mismatch_control(pair: Dict[str, Any]) -> Dict[str, Any]:
    """Fixture-level alignment control using a deterministic sign predictor.

    The predictor reads only observable Phase-I history and predicts the sign of
    the Phase-III x_i readout. Aligned pairing should be correct; cross-episode
    history/future mismatch should degrade. This is explicitly a fixture-level
    diagnostic, NOT a model leakage test.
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
        "fixture_only": True,
        "not_a_model_leakage_test": True,
        "aligned_correct_out_of_2": aligned,
        "mismatched_correct_out_of_2": mismatched,
        "degraded_under_mismatch": bool(aligned > mismatched),
    }


def known_dynamics_r0_estimate(
    config: ProbeConfig,
    observable: Dict[str, Any],
) -> Dict[str, Any]:
    """Phase-I OLS estimate of r0 for known dynamics using observable y only.

    Scope: beta=gamma=0, sigma_y=0 (so y=x), known alpha,a,u_i. Process noise
    sigma_x may be positive; z = alpha^t * y_j(t), response =
    y_i(t+1)-a*y_i(t)-u_i. Identifier input is observable-only; latent fields
    are rejected.
    """
    _validate_observable(observable)
    if config.beta != 0.0 or config.gamma != 0.0:
        raise ValueError("known_dynamics_r0_estimate requires beta=0 and gamma=0")
    if config.sigma_y != 0.0:
        raise ValueError("known_dynamics_r0_estimate requires sigma_y=0 (y=x)")
    t1 = config.t_phase1
    if t1 < 2:
        return {
            "identifiable": False,
            "reason": "phase1_too_short",
            "excitation_energy": 0.0,
            "scope": "known_dynamics_sigma_y_zero_phase1_ols",
            "input_fields_used": ["y_i", "y_j"],
        }
    t_idx = np.arange(t1 - 1)
    y_i = np.asarray(observable["y_i"], dtype=float)
    y_j = np.asarray(observable["y_j"], dtype=float)
    z = (config.alpha ** t_idx) * y_j[:t1 - 1]
    response = y_i[1:t1] - config.a * y_i[:t1 - 1] - config.u_i
    denom = float(np.dot(z, z))
    if denom < 1e-12:
        return {
            "identifiable": False,
            "reason": "no_excitation_sum_xj2_zero",
            "excitation_energy": denom,
            "r0_hat": None,
            "se": None,
            "scope": "known_dynamics_sigma_y_zero_phase1_ols",
            "input_fields_used": ["y_i", "y_j"],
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
        "scope": "known_dynamics_sigma_y_zero_phase1_ols",
        "input_fields_used": ["y_i", "y_j"],
    }


def known_dynamics_r_grid_posterior(
    config: ProbeConfig,
    observable: Dict[str, Any],
    grid: Optional[Sequence[float]] = None,
    true_r0: Optional[float] = None,
) -> Dict[str, Any]:
    """Conditional known-dynamics grid posterior from Phase-I OLS estimate.

    This is a diagnostic conditional on known dynamics, sigma_y=0 and Gaussian
    process noise. It is not a general unknown-dynamics posterior.
    """
    _validate_observable(observable)
    grid_arr = np.asarray(grid if grid is not None else config.r_grid, dtype=float)
    est = known_dynamics_r0_estimate(config, observable)
    if not est.get("identifiable", False):
        return {
            "identifiable": False,
            "reason": est.get("reason"),
            "grid": grid_arr.tolist(),
            "scope": "known_dynamics_sigma_y_zero_grid_posterior_only",
        }
    r_hat = float(est["r0_hat"])
    se = float(est["se"])
    if se > 0.0:
        logits = -0.5 * ((r_hat - grid_arr) / se) ** 2
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
    else:
        # Exact point estimate: put mass on nearest grid point (tie -> smaller).
        idx = int(np.argmin(np.abs(grid_arr - r_hat)))
        w = np.zeros_like(grid_arr)
        w[idx] = 1.0
    order = np.argsort(grid_arr)
    sorted_grid = grid_arr[order]
    sorted_w = w[order]
    cum = np.cumsum(sorted_w)
    credible_mask_sorted = cum <= 0.95
    if not np.any(credible_mask_sorted):
        credible_mask_sorted[0] = True
    # Add first point crossing 0.95 so the set is nonempty and >= 95%.
    if np.sum(sorted_w[credible_mask_sorted]) < 0.95:
        crossing = int(np.searchsorted(cum, 0.95, side="left"))
        if crossing < len(sorted_w):
            credible_mask_sorted[crossing] = True
    credible_grid = np.where(credible_mask_sorted)[0]
    credible_values = sorted_grid[credible_grid].tolist()
    map_idx = int(np.argmax(w))
    out: Dict[str, Any] = {
        "identifiable": True,
        "grid": grid_arr.tolist(),
        "weights": w.tolist(),
        "map_index": map_idx,
        "map_value": float(grid_arr[map_idx]),
        "posterior_mean": float(np.sum(w * grid_arr)),
        "credible_set_95": credible_values,
        "r0_hat": r_hat,
        "se": se,
        "scope": "known_dynamics_sigma_y_zero_grid_posterior_only",
    }
    if true_r0 is not None:
        out["true_r0"] = float(true_r0)
        out["true_in_95_credible_set"] = bool(
            any(abs(float(true_r0) - float(g)) < 1e-12 for g in credible_values)
        )
        out["true_on_grid"] = bool(np.any(np.abs(grid_arr - float(true_r0)) < 1e-12))
    return out


def known_dynamics_noise_stats(
    config: Optional[ProbeConfig] = None,
    n_repeats: int = 200,
    seed_start: int = 1000,
) -> Dict[str, Any]:
    """Independent-noise repeated diagnostic for known-dynamics r0 estimation."""
    cfg = config or ProbeConfig(
        beta=0.0,
        gamma=0.0,
        sigma_x=0.01,
        sigma_y=0.0,
        r0_a=1.0,
        r0_b=-1.0,
    )
    if cfg.beta != 0.0 or cfg.gamma != 0.0:
        raise ValueError("known_dynamics_noise_stats requires beta=0 and gamma=0")
    if cfg.sigma_y != 0.0:
        raise ValueError("known_dynamics_noise_stats requires sigma_y=0")
    if cfg.sigma_x <= 0.0:
        raise ValueError("known_dynamics_noise_stats requires sigma_x>0")
    estimates: List[float] = []
    ses: List[float] = []
    covered = 0
    for k in range(n_repeats):
        seed = seed_start + k
        ep = simulate_episode(cfg, cfg.r0_a, noise_seed=seed)
        est = known_dynamics_r0_estimate(cfg, observable_view(ep))
        if not est.get("identifiable", False):
            continue
        estimates.append(float(est["r0_hat"]))
        ses.append(float(est["se"]))
        lo, hi = est["ci95"]
        covered += int(lo <= cfg.r0_a <= hi)
    arr = np.asarray(estimates, dtype=float)
    if arr.size == 0:
        return {"n_repeats": n_repeats, "n_valid": 0, "identifiable": False}
    true_r0 = float(cfg.r0_a)
    # Theoretical SE under known dynamics with y=x and process noise sigma_x.
    det = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    t_idx = np.arange(cfg.t_phase1 - 1)
    z = (cfg.alpha ** t_idx) * det["x_j"][: cfg.t_phase1 - 1]
    denom = float(np.dot(z, z))
    theoretical_se = float(cfg.sigma_x / np.sqrt(denom)) if denom > 0 else None
    return {
        "n_repeats": int(n_repeats),
        "n_valid": int(arr.size),
        "true_r0": true_r0,
        "sigma_x": float(cfg.sigma_x),
        "sigma_y": float(cfg.sigma_y),
        "bias": float(np.mean(arr) - true_r0),
        "rmse": float(np.sqrt(np.mean((arr - true_r0) ** 2))),
        "mean_reported_se": float(np.mean(ses)),
        "theoretical_se": theoretical_se,
        "coverage_95": float(covered / arr.size),
        "seed_start": int(seed_start),
        "scope": "known_dynamics_sigma_y_zero_process_noise_only",
    }


def known_dynamics_r_grid_diagnostic(
    config: Optional[ProbeConfig] = None,
    n_repeats: int = 100,
    seed_start: int = 5000,
) -> Dict[str, Any]:
    """Pre-registered r-grid confusion/coverage diagnostic (known dynamics only)."""
    cfg = config or ProbeConfig(beta=0.0, gamma=0.0, sigma_x=0.01, sigma_y=0.0)
    if cfg.beta != 0.0 or cfg.gamma != 0.0:
        raise ValueError("known_dynamics_r_grid_diagnostic requires beta=0 and gamma=0")
    if cfg.sigma_y != 0.0:
        raise ValueError("known_dynamics_r_grid_diagnostic requires sigma_y=0")
    grid = [float(g) for g in cfg.r_grid]
    k = len(grid)
    confusion = [[0 for _ in range(k)] for _ in range(k)]
    covered = 0
    total = 0
    for ti, true_r in enumerate(grid):
        cfg_t = ProbeConfig(**{**asdict(cfg), "r0_a": true_r})
        for j in range(n_repeats):
            seed = seed_start + ti * n_repeats + j
            ep = simulate_episode(cfg_t, true_r, noise_seed=seed)
            post = known_dynamics_r_grid_posterior(
                cfg_t, observable_view(ep), grid=grid, true_r0=true_r
            )
            if not post.get("identifiable", False):
                continue
            confusion[ti][int(post["map_index"])] += 1
            covered += int(post["true_in_95_credible_set"])
            total += 1
    correct = sum(confusion[i][i] for i in range(k))
    return {
        "grid": grid,
        "n_repeats_per_grid_point": int(n_repeats),
        "n_total": int(total),
        "confusion_matrix_rows_true_cols_map": confusion,
        "map_accuracy": float(correct / total) if total else None,
        "empirical_credible_coverage_95": float(covered / total) if total else None,
        "seed_start": int(seed_start),
        "scope": "known_dynamics_sigma_y_zero_grid_diagnostic_only",
    }


def known_alpha_local_design_rank(
    config: ProbeConfig,
    observable: Dict[str, Any],
) -> Dict[str, Any]:
    """Known-alpha, beta=gamma=0 local linearized design-rank diagnostic.

    Design columns: [y_i(t), alpha^t*y_j(t), 1] for t=0..T1-2.
    Requires sigma_y=0 so y=x. This is NOT a general unknown-dynamics global
    identifiability result; it only diagnoses local linearized rank with alpha
    assumed known and beta=gamma=0.
    """
    _validate_observable(observable)
    if config.beta != 0.0 or config.gamma != 0.0:
        raise ValueError("known_alpha_local_design_rank requires beta=0 and gamma=0")
    if config.sigma_y != 0.0:
        raise ValueError("known_alpha_local_design_rank requires sigma_y=0 (y=x)")
    t1 = config.t_phase1
    t_idx = np.arange(t1 - 1)
    y_i = np.asarray(observable["y_i"], dtype=float)
    y_j = np.asarray(observable["y_j"], dtype=float)
    design = np.column_stack([
        y_i[: t1 - 1],
        (config.alpha ** t_idx) * y_j[: t1 - 1],
        np.ones(t1 - 1),
    ])
    rank = int(np.linalg.matrix_rank(design, tol=1e-9))
    collinear = bool(np.linalg.matrix_rank(design[:, [1, 2]], tol=1e-9) < 2)
    return {
        "scope": "known_alpha_local_linearized_design_rank_only",
        "alpha_assumed_known": True,
        "beta_gamma_zero_assumed": True,
        "identifiability_claim": "local_linearized_only_not_global",
        "rank": rank,
        "n_columns": 3,
        "all_three_identifiable_linearized": bool(rank == 3),
        "r0_and_ui_columns_collinear": collinear,
        "equivalence_class_note": (
            "if columns are collinear, only the linear combination is identifiable "
            "locally; not_global identifiability and this does not establish general "
            "unknown-dynamics identifiability"
        ),
        "input_fields_used": ["y_i", "y_j"],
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

    # Ancestor path positive control: k -> j -> i from structural equation.
    # Intervene in Phase I because Phase II/III clamp x_j before k can propagate.
    cfg_anc0 = ProbeConfig(**{**asdict(cfg), "k_to_j": 0.5, "do_k_phase1": None})
    cfg_anc1 = ProbeConfig(**{**asdict(cfg), "k_to_j": 0.5, "do_k_phase1": 7.0})
    anc0 = simulate_episode(cfg_anc0, cfg_anc0.r0_a, noise_seed=None)
    anc1 = simulate_episode(cfg_anc1, cfg_anc1.r0_a, noise_seed=None)
    ancestor_do_changes_target = bool(
        not np.array_equal(anc0["y_i"], anc1["y_i"]) and
        not np.array_equal(anc0["x_j"], anc1["x_j"])
    )
    ancestor_reachable = graph_reachable(cfg_anc1, "k", "i")
    non_ancestor_k_reachable = graph_reachable(cfg_k1, "k", "i")

    # Non-ancestor node m negative control.
    cfg_m0 = ProbeConfig(**{**asdict(cfg), "do_m_phase3": None})
    cfg_m1 = ProbeConfig(**{**asdict(cfg), "do_m_phase3": 7.0})
    m0 = simulate_episode(cfg_m0, cfg_m0.r0_a, noise_seed=None)
    m1 = simulate_episode(cfg_m1, cfg_m1.r0_a, noise_seed=None)
    non_ancestor_m_invariant = bool(
        np.array_equal(m0["y_i"], m1["y_i"])
        and np.array_equal(m0["y_j"], m1["y_j"])
        and np.array_equal(m0["x_i"], m1["x_i"])
        and np.array_equal(m0["x_j"], m1["x_j"])
        and np.array_equal(m0["r_state"], m1["r_state"])
    )
    m_changes = bool(not np.array_equal(m0["y_m"], m1["y_m"]))
    m_reachable = graph_reachable(cfg_m1, "m", "i")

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
    known_obs = observable_view(known_ep)
    known = known_dynamics_r0_estimate(known_cfg, known_obs)
    local_rank = known_alpha_local_design_rank(known_cfg, known_obs)
    mismatch = history_future_mismatch_control(pair)
    label_perm = classification_label_permutation_control(pair)
    metadata = metadata_reshuffle_invariance(pair)
    audit_clean = forbidden_fields_audit(known_obs)

    # Identifier must reject latent fields.
    forbidden_rejected = False
    try:
        bad_obs = dict(known_obs)
        bad_obs["r_state"] = known_ep["r_state"]
        known_dynamics_r0_estimate(known_cfg, bad_obs)
    except ValueError:
        forbidden_rejected = True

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
        "ancestor_do_changes_target": ancestor_do_changes_target,
        "ancestor_reachable_k_to_i": ancestor_reachable,
        "non_ancestor_k_not_reachable": bool(not non_ancestor_k_reachable),
        "non_ancestor_m_invariant": non_ancestor_m_invariant,
        "non_ancestor_m_intervention_live": m_changes,
        "non_ancestor_m_not_reachable": bool(not m_reachable),
        "crn_phase2_diff_should_be_zero": crn_phase2_diff,
        "independent_noise_phase2_diff_should_be_nonzero": indep_phase2_diff,
        "independent_noise_phase2_nonzero": bool(indep_phase2_diff > 0.0),
        "known_dynamics_r0_identifiable": bool(known["identifiable"]),
        "known_dynamics_r0_hat": known.get("r0_hat"),
        "known_alpha_local_design_rank": local_rank,
        "history_future_mismatch": mismatch,
        "classification_label_permutation": label_perm,
        "metadata_reshuffle": metadata,
        "forbidden_fields_audit": audit_clean,
        "identifier_rejects_latent_fields": bool(forbidden_rejected),
        "manifest_config_sha256": manifest["config_sha256"],
        "generator_version": GENERATOR_VERSION,
        "phase_lengths": [cfg.t_phase1, cfg.t_phase2, cfg.t_phase3],
        "boundary_order": "do_before_record_and_relation_update",
    }
    return checks


def run_m0_diagnostics(
    config: Optional[ProbeConfig] = None,
    n_noise_repeats: int = 200,
    n_grid_repeats: int = 100,
) -> Dict[str, Any]:
    """R46 M0 incremental diagnostics (no training, no 00.24 data)."""
    cfg = config or ProbeConfig()
    noise_cfg = ProbeConfig(
        **{
            **asdict(cfg),
            "beta": 0.0,
            "gamma": 0.0,
            "sigma_x": 0.01,
            "sigma_y": 0.0,
            "r0_a": 1.0,
            "r0_b": -1.0,
        }
    )
    grid_cfg = ProbeConfig(
        **{
            **asdict(noise_cfg),
            "r_grid": R_GRID,
        }
    )
    return {
        "status": "incremental_m0_diagnostics_only_not_model_result",
        "generator_version": GENERATOR_VERSION,
        "boundary_note": "known_dynamics diagnostics use sigma_y=0 and known alpha; not general unknown dynamics",
        "known_dynamics_noise_stats": known_dynamics_noise_stats(
            noise_cfg, n_repeats=n_noise_repeats, seed_start=1000
        ),
        "known_dynamics_r_grid_diagnostic": known_dynamics_r_grid_diagnostic(
            grid_cfg, n_repeats=n_grid_repeats, seed_start=5000
        ),
        "correctness_checks": run_correctness_checks(cfg),
    }


if __name__ == "__main__":
    print(json.dumps(run_m0_diagnostics(), indent=2, ensure_ascii=False))