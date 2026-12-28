"""Unit tests for C2/C3/D minimal mechanism synthesis and governance."""
from __future__ import annotations

import numpy as np

from experiments.c1_delay2_remedy import (
    adoption_decision,
    artifact_hash,
    c2_evaluation,
    d_loop,
    episode_mse,
    fit_baselines,
    fit_linear,
    rollback_drill,
    sealed_check,
    synth_for_cause,
    target_episode,
)
from experiments.c1_delay2_diag import make_episode


def test_delay_candidate_recovers_exact_coefficients():
    mech = synth_for_cause("structural_delay")
    coef = mech["coef"]
    assert mech["features"] == ("x0", "x1", "x1_lag1")
    assert np.allclose(coef[:3], [0.8, 0.5, 0.35], atol=1e-9)


def test_episode_target_shape():
    ep = make_episode("structural_delay", 120)
    assert len(target_episode(ep)) == 37  # t = 2..38


def test_c2_candidate_near_zero_error_on_validation():
    mechs = fit_baselines()
    ep = make_episode("structural_delay", 121)
    assert episode_mse(ep, "delay", mechs) < 1e-12
    assert episode_mse(ep, "m0", mechs) > 1e-3


def test_c2_evaluation_validation_has_strong_reduction():
    mechs = fit_baselines()
    out = c2_evaluation(mechs, test_seeds=range(120, 140))
    v = out["validation"]
    assert v["relative_reduction_vs_m0"] > 0.50
    assert v["bootstrap_vs_m0"]["lower_gt_zero"] is True


def test_gate_adopted_global_rejected_bad_rejected():
    mechs = fit_baselines()
    g = adoption_decision("C_gate_delay", mechs)
    gl = adoption_decision("C_global_delay", mechs)
    bad = adoption_decision("C_bad_nuisance", mechs)
    assert g["adopted"] is True
    assert gl["adopted"] is False and gl["first_failed_constraint"] == "retention_non_inferior"
    assert bad["adopted"] is False and bad["first_failed_constraint"] == "primary_min_rel_gain"


def test_gated_retention_is_exactly_unchanged():
    mechs = fit_baselines()
    g = adoption_decision("C_gate_delay", mechs)
    assert all(abs(v["relative_change"]) < 1e-12 for v in g["retention"].values())


def test_artifact_hash_is_stable_and_fit_deterministic():
    mechs = fit_baselines()
    assert artifact_hash(mechs["delay"]) == artifact_hash(synth_for_cause("structural_delay"))
    assert artifact_hash(mechs["delay"]) != artifact_hash(mechs["bad_nuisance"])


def test_rollback_drill_restores_hash():
    mechs = fit_baselines()
    out = rollback_drill(mechs, sealed_seeds=range(200, 204))
    assert out["restored"] is True
    assert out["saved_hash"] == out["current_hash_after_rollback"]


def test_d_loop_adopts_all_four_scoped_remedies():
    mechs = fit_baselines()
    out = d_loop(mechs, stream_seeds=range(200, 202))
    assert out["n_adopted"] == 4
    assert out["diagnosis_accuracy"] == 1.0
    assert out["relative_reduction"] > 0.5


def test_sealed_check_flags_bad_candidate():
    mechs = fit_baselines()
    bad = sealed_check("C_bad_nuisance", mechs, sealed_seeds=range(200, 204))
    assert bad["reproduces_expected_gain"] is False


def test_artifact_hash_depends_on_coefficients_not_only_features():
    a = synth_for_cause("structural_delay")
    b = {"features": a["features"], "coef": [0.0, 0.0, 0.0, 0.0]}
    assert artifact_hash(a) != artifact_hash(b)
