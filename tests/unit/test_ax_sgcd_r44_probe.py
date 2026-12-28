"""Deterministic unit tests for the isolated SGCD R44 pure-synthetic probe."""

import json

import numpy as np
import pytest

from experiments.ax_sgcd_r44_probe import (
    ProbeConfig,
    observable_view,
    phase1_evidence_max_abs_diff,
    phase2_relation_diff,
    phase2_silent_max_abs_diff,
    phase3_oracle_max_abs_diff,
    run_correctness_checks,
    simulate_ab,
    simulate_episode,
)


def test_phase_boundaries_and_intervention_schedule():
    cfg = ProbeConfig()
    out = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    assert len(out["y_i"]) == cfg.t_phase1 + cfg.t_phase2 + cfg.t_phase3
    assert out["phase2_start"] == cfg.t_phase1
    assert out["phase3_start"] == cfg.t_phase1 + cfg.t_phase2
    assert np.all(np.isnan(out["do_i"][:cfg.t_phase1]))
    assert np.all(out["do_i"][cfg.t_phase1:cfg.t_phase1 + cfg.t_phase2] == 0.0)
    assert np.all(out["do_j"][cfg.t_phase1:cfg.t_phase1 + cfg.t_phase2] == 0.0)
    assert np.all(np.isnan(out["do_i"][cfg.t_phase1 + cfg.t_phase2:]))
    assert np.all(out["do_j"][cfg.t_phase1 + cfg.t_phase2:] == cfg.do_xj_phase3)


def test_three_phase_evidence_silence_and_oracle_readout():
    cfg = ProbeConfig()
    pair = simulate_ab(cfg, noise_seed=None)
    assert phase1_evidence_max_abs_diff(pair) > 0.0
    assert phase2_silent_max_abs_diff(pair, observable_only=True) == 0.0
    assert phase2_silent_max_abs_diff(pair, observable_only=False) == 0.0
    assert phase2_relation_diff(pair) > 0.0
    assert phase3_oracle_max_abs_diff(pair) >= cfg.oracle_threshold


def test_clamp_boundary_does_not_leak_phase1_product_into_r():
    # boundary is clamped before record/relation update; solve relation exactly
    cfg = ProbeConfig(beta=0.0, gamma=0.0)
    pair = simulate_ab(cfg, noise_seed=None)
    a = pair["A"]
    t2 = a["phase2_start"]
    t3 = a["phase3_start"]
    # r(t3) should be alpha^(phase2 length) * r(t2)
    expected = a["r_state"][t2] * (cfg.alpha ** cfg.t_phase2)
    assert np.isclose(a["r_state"][t3], expected, rtol=0, atol=1e-12)
    # with beta=0, x_i at first Phase III sample is 0; next sample equals r(t3)
    assert a["x_i"][t3] == 0.0
    assert np.isclose(a["x_i"][t3 + 1], a["r_state"][t3], rtol=0, atol=1e-12)


def test_phase3_do_xj_replaces_equation_and_reads_r():
    cfg = ProbeConfig(beta=0.0, gamma=0.0, a=0.8)
    out = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    t3 = out["phase3_start"]
    assert np.all(out["x_j"][t3:] == cfg.do_xj_phase3)
    # x_i(t3)=0; at t3+1, x_i = a*0 + r(t3)*do_xj_phase3
    assert np.isclose(
        out["x_i"][t3 + 1],
        out["r_state"][t3] * cfg.do_xj_phase3,
        rtol=0,
        atol=1e-12,
    )


def test_same_relation_and_same_seed_are_bitwise_identical():
    cfg = ProbeConfig()
    a = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    b = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    assert np.array_equal(a["y_i"], b["y_i"])
    assert np.array_equal(a["y_j"], b["y_j"])
    assert np.array_equal(a["r_state"], b["r_state"])


def test_zero_relation_ablation_requires_all_relation_sources_zero():
    # If x_i is excited, beta*x_i*x_j regenerates r even when r0=0; "r=0"
    # ablation must therefore disable beta and gamma explicitly.
    cfg_regen = ProbeConfig(r0_a=0.0, x_i0=0.5, beta=0.05, gamma=0.0)
    out_regen = simulate_episode(cfg_regen, cfg_regen.r0_a, noise_seed=None)
    assert np.max(np.abs(out_regen["r_state"])) > 0.0

    cfg_zero = ProbeConfig(r0_a=0.0, r0_b=0.0, x_i0=0.5, beta=0.0, gamma=0.0)
    pair_zero = simulate_ab(cfg_zero, noise_seed=None)
    assert np.max(np.abs(pair_zero["A"]["r_state"])) == 0.0
    assert phase3_oracle_max_abs_diff(pair_zero) == 0.0


def test_no_excitation_is_observationally_unidentifiable():
    cfg = ProbeConfig(x_j0=0.0, b=0.0, u_j=0.0, beta=0.0, gamma=0.0)
    pair = simulate_ab(cfg, noise_seed=None)
    assert phase1_evidence_max_abs_diff(pair) == 0.0
    assert phase2_silent_max_abs_diff(pair, observable_only=True) == 0.0


def test_observable_view_excludes_latent_state_and_metadata():
    cfg = ProbeConfig()
    out = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    view = observable_view(out)
    assert set(view.keys()) == {"y_i", "y_j", "do_i", "do_j"}
    assert "r_state" not in view
    assert "r0" not in view
    assert "noise_seed" not in view


def test_rng_reproducibility_and_seed_isolation():
    cfg = ProbeConfig(sigma_x=1e-3, sigma_y=1e-3)
    a1 = simulate_episode(cfg, cfg.r0_a, noise_seed=12345)
    a2 = simulate_episode(cfg, cfg.r0_a, noise_seed=12345)
    b1 = simulate_episode(cfg, cfg.r0_b, noise_seed=12345)
    c1 = simulate_episode(cfg, cfg.r0_a, noise_seed=12346)
    assert np.array_equal(a1["y_i"], a2["y_i"])
    assert np.array_equal(a1["y_j"], a2["y_j"])
    # same noise stream by design for paired A/B; hidden r still differs
    assert not np.array_equal(a1["y_i"], b1["y_i"])
    assert not np.array_equal(a1["y_i"], c1["y_i"])


def test_correctness_json_serializable_and_all_pass():
    checks = run_correctness_checks()
    text = json.dumps(checks)
    assert isinstance(text, str)
    failing = [k for k, v in checks.items() if isinstance(v, bool) and not v]
    assert failing == []