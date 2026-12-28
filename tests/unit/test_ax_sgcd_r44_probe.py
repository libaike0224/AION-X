"""Deterministic unit tests for the isolated SGCD R46 M0 pure-synthetic probe."""

import json

import numpy as np
import pytest

from experiments.ax_sgcd_r44_probe import (
    FORBIDDEN_MODEL_INPUTS,
    GENERATOR_VERSION,
    ProbeConfig,
    build_manifest,
    classification_label_permutation_control,
    config_sha256,
    forbidden_fields_audit,
    graph_reachable,
    history_future_mismatch_control,
    known_alpha_local_design_rank,
    known_dynamics_noise_stats,
    known_dynamics_r0_estimate,
    known_dynamics_r_grid_diagnostic,
    known_dynamics_r_grid_posterior,
    latent_oracle_view,
    metadata_reshuffle_invariance,
    observable_view,
    phase1_evidence_max_abs_diff,
    phase2_relation_diff,
    phase2_silent_max_abs_diff,
    phase3_oracle_max_abs_diff,
    run_correctness_checks,
    run_m0_diagnostics,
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
    cfg = ProbeConfig(beta=0.0, gamma=0.0)
    pair = simulate_ab(cfg, noise_seed=None)
    a = pair["A"]
    t2 = a["phase2_start"]
    t3 = a["phase3_start"]
    expected = a["r_state"][t2] * (cfg.alpha ** cfg.t_phase2)
    assert np.isclose(a["r_state"][t3], expected, rtol=0, atol=1e-12)
    assert a["x_i"][t3] == 0.0
    assert np.isclose(a["x_i"][t3 + 1], a["r_state"][t3], rtol=0, atol=1e-12)


def test_phase3_do_xj_replaces_equation_and_reads_r():
    cfg = ProbeConfig(beta=0.0, gamma=0.0, a=0.8)
    out = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    t3 = out["phase3_start"]
    assert np.all(out["x_j"][t3:] == cfg.do_xj_phase3)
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
    assert {"y_i", "y_j", "do_i", "do_j", "y_k", "do_k", "y_m", "do_m"} <= set(view.keys())
    for key in FORBIDDEN_MODEL_INPUTS:
        assert key not in view
    oracle = latent_oracle_view(out)
    assert "r_state" in oracle and "x_i" in oracle and "r0" in oracle


def test_identifier_accepts_only_observable_and_rejects_latent_fields():
    cfg = ProbeConfig(beta=0.0, gamma=0.0)
    ep = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    obs = observable_view(ep)
    out = known_dynamics_r0_estimate(cfg, obs)
    assert out["identifiable"] is True
    assert out["input_fields_used"] == ["y_i", "y_j"]

    with pytest.raises(ValueError):
        known_dynamics_r0_estimate(cfg, ep)
    bad = dict(obs)
    bad["x_i"] = ep["x_i"]
    with pytest.raises(ValueError):
        known_dynamics_r0_estimate(cfg, bad)
    bad2 = dict(obs)
    bad2["noise_seed"] = 123
    with pytest.raises(ValueError):
        known_alpha_local_design_rank(cfg, bad2)


def test_rng_reproducibility_and_seed_isolation():
    cfg = ProbeConfig(sigma_x=1e-3, sigma_y=1e-3)
    a1 = simulate_episode(cfg, cfg.r0_a, noise_seed=12345)
    a2 = simulate_episode(cfg, cfg.r0_a, noise_seed=12345)
    b1 = simulate_episode(cfg, cfg.r0_b, noise_seed=12345)
    c1 = simulate_episode(cfg, cfg.r0_a, noise_seed=12346)
    assert np.array_equal(a1["y_i"], a2["y_i"])
    assert np.array_equal(a1["y_j"], a2["y_j"])
    assert not np.array_equal(a1["y_i"], b1["y_i"])
    assert not np.array_equal(a1["y_i"], c1["y_i"])


def test_correctness_json_serializable_and_all_pass():
    checks = run_correctness_checks()
    text = json.dumps(checks)
    assert isinstance(text, str)
    failing = [k for k, v in checks.items() if isinstance(v, bool) and not v]
    assert failing == []
    assert checks["generator_version"] == GENERATOR_VERSION


def test_non_ancestor_node_do_is_invariant_and_independent_rng():
    cfg0 = ProbeConfig(do_k_phase3=None)
    cfg1 = ProbeConfig(do_k_phase3=7.0)
    a0 = simulate_episode(cfg0, cfg0.r0_a, noise_seed=777)
    a1 = simulate_episode(cfg1, cfg1.r0_a, noise_seed=777)
    for key in ("y_i", "y_j", "x_i", "x_j", "r_state", "do_i", "do_j"):
        assert np.array_equal(a0[key], a1[key], equal_nan=True)
    assert not np.array_equal(a0["y_k"], a1["y_k"])


def test_ancestor_positive_control_and_graph_reachability():
    cfg_base = ProbeConfig(k_to_j=0.5, do_k_phase1=None)
    cfg_do = ProbeConfig(k_to_j=0.5, do_k_phase1=7.0)
    assert graph_reachable(cfg_do, "k", "i") is True
    assert graph_reachable(ProbeConfig(do_k_phase3=7.0), "k", "i") is False
    a0 = simulate_episode(cfg_base, cfg_base.r0_a, noise_seed=None)
    a1 = simulate_episode(cfg_do, cfg_do.r0_a, noise_seed=None)
    assert not np.array_equal(a0["x_j"], a1["x_j"])
    assert not np.array_equal(a0["y_i"], a1["y_i"])
    assert not np.array_equal(a0["r_state"], a1["r_state"])


def test_non_ancestor_m_negative_control_and_live_intervention():
    cfg0 = ProbeConfig(do_m_phase3=None)
    cfg1 = ProbeConfig(do_m_phase3=7.0)
    assert graph_reachable(cfg1, "m", "i") is False
    a0 = simulate_episode(cfg0, cfg0.r0_a, noise_seed=777)
    a1 = simulate_episode(cfg1, cfg1.r0_a, noise_seed=777)
    for key in ("y_i", "y_j", "x_i", "x_j", "r_state", "do_i", "do_j"):
        assert np.array_equal(a0[key], a1[key], equal_nan=True)
    assert not np.array_equal(a0["y_m"], a1["y_m"])


def test_crn_and_independent_noise_are_distinct_modes():
    cfg = ProbeConfig(sigma_x=1e-3, sigma_y=1e-3)
    crn = simulate_ab(cfg, noise_seed=123, paired=True)
    indep = simulate_ab(cfg, noise_seed=123, paired=False)
    assert crn["paired_common_random_numbers"] is True
    assert indep["paired_common_random_numbers"] is False
    assert crn["seed_a"] == crn["seed_b"] == 123
    assert indep["seed_a"] != indep["seed_b"]
    t2, t3 = crn["A"]["phase2_start"], crn["A"]["phase3_start"]
    assert np.array_equal(crn["A"]["y_i"][t2:t3], crn["B"]["y_i"][t2:t3])
    assert not np.array_equal(indep["A"]["y_i"][t2:t3], indep["B"]["y_i"][t2:t3])


def test_known_dynamics_identifiability_and_no_excitation_control():
    cfg = ProbeConfig(beta=0.0, gamma=0.0)
    ep = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    out = known_dynamics_r0_estimate(cfg, observable_view(ep))
    assert out["identifiable"] is True
    assert out["excitation_energy"] > 0.0
    assert np.isclose(out["r0_hat"], cfg.r0_a, atol=1e-12)
    assert out["scope"] == "known_dynamics_sigma_y_zero_phase1_ols"

    no_exc = ProbeConfig(beta=0.0, gamma=0.0, x_j0=0.0, b=0.0, u_j=0.0)
    ep0 = simulate_episode(no_exc, no_exc.r0_a, noise_seed=None)
    out0 = known_dynamics_r0_estimate(no_exc, observable_view(ep0))
    assert out0["identifiable"] is False
    assert out0["excitation_energy"] == 0.0


def test_known_alpha_local_design_rank_naming_confound_and_scope():
    cfg = ProbeConfig(beta=0.0, gamma=0.0)
    ep = simulate_episode(cfg, cfg.r0_a, noise_seed=None)
    rank = known_alpha_local_design_rank(cfg, observable_view(ep))
    assert rank["rank"] == 3
    assert rank["all_three_identifiable_linearized"] is True
    assert rank["scope"] == "known_alpha_local_linearized_design_rank_only"
    assert rank["identifiability_claim"] == "local_linearized_only_not_global"
    assert "not_global" in rank["equivalence_class_note"]

    conf = ProbeConfig(
        beta=0.0, gamma=0.0, alpha=1.0, x_j0=1.0, b=1.0, u_j=0.0, x_i0=0.49
    )
    ep_conf = simulate_episode(conf, conf.r0_a, noise_seed=None)
    rank_conf = known_alpha_local_design_rank(conf, observable_view(ep_conf))
    assert rank_conf["r0_and_ui_columns_collinear"] is True
    assert rank_conf["all_three_identifiable_linearized"] is False


def test_known_dynamics_noise_stats_and_grid_posterior():
    cfg = ProbeConfig(beta=0.0, gamma=0.0, sigma_x=0.01, sigma_y=0.0, r0_a=1.0)
    stats = known_dynamics_noise_stats(cfg, n_repeats=40, seed_start=1000)
    assert stats["n_valid"] == 40
    assert abs(stats["bias"]) < 0.05
    assert stats["coverage_95"] >= 0.8
    assert stats["theoretical_se"] > 0.0

    ep = simulate_episode(cfg, cfg.r0_a, noise_seed=1234)
    post = known_dynamics_r_grid_posterior(
        cfg, observable_view(ep), grid=cfg.r_grid, true_r0=1.0
    )
    assert post["identifiable"] is True
    assert post["scope"] == "known_dynamics_sigma_y_zero_grid_posterior_only"
    assert post["true_in_95_credible_set"] is True
    assert 0.0 <= min(post["weights"]) <= max(post["weights"]) <= 1.0
    assert np.isclose(sum(post["weights"]), 1.0, atol=1e-12)


def test_r_grid_diagnostic_shape_and_metrics():
    cfg = ProbeConfig(beta=0.0, gamma=0.0, sigma_x=0.01, sigma_y=0.0)
    diag = known_dynamics_r_grid_diagnostic(cfg, n_repeats=4, seed_start=7000)
    assert diag["n_total"] == 4 * len(cfg.r_grid)
    assert diag["grid"] == list(cfg.r_grid)
    assert len(diag["confusion_matrix_rows_true_cols_map"]) == len(cfg.r_grid)
    assert sum(sum(row) for row in diag["confusion_matrix_rows_true_cols_map"]) == diag["n_total"]
    assert 0.0 <= diag["map_accuracy"] <= 1.0
    assert 0.0 <= diag["empirical_credible_coverage_95"] <= 1.0


def test_history_future_and_label_permutation_fixture_diagnostics():
    cfg = ProbeConfig()
    pair = simulate_ab(cfg, noise_seed=None)
    out = history_future_mismatch_control(pair)
    assert out["aligned_correct_out_of_2"] == 2.0
    assert out["mismatched_correct_out_of_2"] == 0.0
    assert out["degraded_under_mismatch"] is True
    assert out["fixture_only"] is True
    assert out["not_a_model_leakage_test"] is True

    label = classification_label_permutation_control(pair)
    assert label["aligned_correct_out_of_2"] == 2.0
    assert label["permuted_correct_out_of_2"] == 0.0
    assert label["degraded_under_label_permutation"] is True
    assert label["fixture_only"] is True


def test_metadata_reshuffle_and_forbidden_audit():
    cfg = ProbeConfig()
    pair = simulate_ab(cfg, noise_seed=None)
    meta = metadata_reshuffle_invariance(pair)
    assert meta["invariant"] is True
    clean = forbidden_fields_audit(observable_view(pair["A"]))
    assert clean["clean"] is True
    assert clean["present_forbidden_fields"] == []
    dirty = observable_view(pair["A"])
    dirty["episode_id"] = "x"
    dirty["manifest"] = {}
    audit = forbidden_fields_audit(dirty)
    assert audit["clean"] is False
    assert "episode_id" in audit["present_forbidden_fields"]


def test_manifest_complete_fields_and_deterministic_hash():
    cfg = ProbeConfig()
    pair = simulate_ab(cfg, noise_seed=None)
    execution = {
        "git_commit": "test-commit",
        "command": "pytest",
        "started_at_utc": "2026-12-28T00:00:00Z",
        "ended_at_utc": "2026-12-28T00:00:01Z",
        "pytest": {"returncode": 0, "stdout_sha256": "a" * 64, "stderr_sha256": "b" * 64},
    }
    m1 = build_manifest(cfg, pair, execution=execution)
    m2 = build_manifest(cfg, pair, execution=execution)
    assert m1 == m2
    assert m1["generator_version"] == GENERATOR_VERSION
    assert m1["git_commit"] == "test-commit"
    assert m1["config_sha256"] == config_sha256(cfg)
    assert len(m1["config_sha256"]) == 64
    assert "code_sha256" in m1 and "probe_script" in m1["code_sha256"]
    assert "dependencies" in m1
    assert "pytest" in m1 and "command" in m1
    assert "observable_hashes" in m1 and "A.y_i" in m1["observable_hashes"]
    assert "forbidden_model_inputs" in m1
    assert len(m1["manifest_core_sha256"]) == 64
    json.dumps(m1)


def test_run_m0_diagnostics_json_serializable_and_bounded():
    out = run_m0_diagnostics(n_noise_repeats=8, n_grid_repeats=2)
    json.dumps(out)
    assert out["generator_version"] == GENERATOR_VERSION
    assert out["known_dynamics_noise_stats"]["n_valid"] == 8
    assert out["known_dynamics_r_grid_diagnostic"]["n_total"] == 2 * len(ProbeConfig().r_grid)