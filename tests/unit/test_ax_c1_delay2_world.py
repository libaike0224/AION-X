import json
import pytest

from experiments.ax_c1_delay2_world import (
    ALLOWED_ACTIONS,
    CAUSES,
    FORBIDDEN_AGENT_FIELDS,
    T,
    EpisodeConfig,
    build_manifest,
    generate_episode,
    intervention_outcome,
    non_ancestor_intervention_effect,
    observable_view,
    residual_ranges,
    split_for_seed,
    validate_observable,
)


def _ep(cause, seed=0, nonidentifiable=False):
    return generate_episode(
        EpisodeConfig(cause=cause, seed=seed, split=split_for_seed(seed), nonidentifiable=nonidentifiable)
    )


def test_generator_is_deterministic():
    a = _ep("structural_delay", 3)
    b = _ep("structural_delay", 3)
    assert a.observable == b.observable
    assert a.oracle == b.oracle


def test_observable_has_no_forbidden_fields():
    for cause in CAUSES:
        ep = _ep(cause, 7)
        view = observable_view(ep)
        for field in FORBIDDEN_AGENT_FIELDS:
            assert field not in view
        validate_observable(view)


def test_validate_observable_rejects_latent_labels():
    with pytest.raises(ValueError):
        validate_observable({"cause": "structural_delay", "trajectory": []})
    with pytest.raises(ValueError):
        validate_observable({"episode_id": "x", "trajectory": []})


def test_shape_and_baseline_fields():
    ep = _ep("data_shortage", 1)
    assert ep.observable["steps"] == T
    assert len(ep.observable["trajectory"]) == T
    assert all(len(row) == 3 for row in ep.observable["trajectory"])
    assert len(ep.observable["baseline_predictions"]) == T - 1
    assert ep.observable["baseline_residual_rmse"] > 0
    assert tuple(ep.observable["available_actions"]) == ALLOWED_ACTIONS


def test_failure_region_is_nonempty_and_not_in_observable():
    for cause in CAUSES:
        ep = _ep(cause, 4)
        assert len(ep.oracle["failure_region_steps"]) > 0
        assert "failure_region_steps" not in ep.observable


def test_structural_delay_positive_control():
    ep = _ep("structural_delay", 5)
    out = intervention_outcome(ep, "intervene_parent")
    assert out["late_response"] > 0.1
    assert intervention_outcome(ep, "collect_more_data")["residual_after"] == 0.4
    assert intervention_outcome(ep, "extend_optimization")["residual_after"] == 0.4
    assert intervention_outcome(ep, "shift_nuisance")["residual_after"] == 0.4


def test_data_shortage_resolved_only_by_more_data():
    ep = _ep("data_shortage", 5)
    assert intervention_outcome(ep, "collect_more_data")["residual_after"] < 0.05
    assert intervention_outcome(ep, "extend_optimization")["residual_after"] == 0.4
    assert intervention_outcome(ep, "intervene_parent")["late_response"] == 0.0


def test_optimization_failure_resolved_only_by_more_optimization():
    ep = _ep("optimization_failure", 6)
    assert intervention_outcome(ep, "extend_optimization")["residual_after"] < 0.05
    assert intervention_outcome(ep, "collect_more_data")["residual_after"] == 0.4
    assert intervention_outcome(ep, "intervene_parent")["late_response"] == 0.0


def test_distribution_shift_resolved_only_by_nuisance_probe():
    ep = _ep("distribution_shift", 8)
    assert intervention_outcome(ep, "shift_nuisance")["residual_after"] < 0.05
    assert intervention_outcome(ep, "collect_more_data")["residual_after"] == 0.4
    assert intervention_outcome(ep, "intervene_parent")["late_response"] == 0.0


def test_non_ancestor_intervention_invariant():
    for cause in CAUSES:
        ep = _ep(cause, 9)
        assert non_ancestor_intervention_effect(ep) == 0.0


def test_unidentifiable_gate_reports_equivalence_class():
    ep = _ep("structural_delay", 10, nonidentifiable=True)
    out = intervention_outcome(ep, "probe_gate")
    assert out["resolved"] is False
    assert out["cause_is_delay"] is True
    assert out["equivalence_class_size"] == 2
    assert ep.oracle["nonidentifiable"] is True
    assert len(ep.oracle["equivalence_class"]) == 2


def test_identifiable_gate_resolves_parameters():
    ep = _ep("structural_delay", 10, nonidentifiable=False)
    out = intervention_outcome(ep, "probe_gate")
    assert out["resolved"] is True
    assert out["g"] == 0.7 and out["h"] == 0.5
    assert ep.oracle["equivalence_class"] is None


def test_initial_residual_ranges_overlap_between_causes():
    ranges = residual_ranges(range(20))
    overlaps = []
    for i, a in enumerate(CAUSES):
        for b in CAUSES[i + 1 :]:
            lo = max(ranges[a][0], ranges[b][0])
            hi = min(ranges[a][1], ranges[b][1])
            if lo <= hi:
                overlaps.append((a, b))
    assert overlaps, ranges


def test_splits_are_seed_disjoint():
    dev = {s for s in range(60) if split_for_seed(s) == "dev"}
    val = {s for s in range(60) if split_for_seed(s) == "validation"}
    sealed = {s for s in range(60) if split_for_seed(s) == "sealed"}
    assert dev.isdisjoint(val) and dev.isdisjoint(sealed) and val.isdisjoint(sealed)
    assert len(dev) == len(val) == len(sealed) == 20


def test_sealed_cases_use_sealed_seed_block():
    ep = generate_episode(EpisodeConfig(cause="structural_delay", seed=40, split="sealed"))
    assert ep.config.split == "sealed"
    with pytest.raises(ValueError):
        generate_episode(EpisodeConfig(cause="structural_delay", seed=40, split="dev"))


def test_manifest_has_hashes_and_is_json_serializable():
    m1 = build_manifest(git_commit="abc123")
    m2 = build_manifest(git_commit="abc123")
    assert m1 == m2
    assert len(m1["config_sha256"]) == 64
    assert len(m1["probe_observable_sha256"]) == 64
    assert m1["generator_version"] == "c1_delay2_v1"
    json.dumps(m1)


def test_episode_json_serializable():
    ep = _ep("distribution_shift", 12)
    json.dumps(ep.observable)
    json.dumps(ep.oracle)


def test_unknown_cause_and_action_rejected():
    with pytest.raises(ValueError):
        generate_episode(EpisodeConfig(cause="not_a_cause", seed=0, split="dev"))
    ep = _ep("data_shortage", 2)
    with pytest.raises(ValueError):
        intervention_outcome(ep, "read_oracle")
