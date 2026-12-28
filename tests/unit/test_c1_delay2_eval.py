"""Unit tests for C1-DELAY-2 diagnosis agents/baselines (protocol v1.1)."""
from __future__ import annotations

import numpy as np

from experiments.c1_delay2_diag import (
    ALLOWED_ACTIONS,
    BUDGET,
    EQUIVALENCE_CLASS,
    HYPOTHESES,
    _bayes_eliminate,
    _finalize,
    bms_result,
    build_episodes,
    make_episode,
    nonidentifiable_for,
    run_method,
    score_episode,
    train_bms,
    train_residual_classifier,
)


def _post(hyp):
    return {h: (1.0 if h == hyp else 0.0) for h in HYPOTHESES}


def test_nonidentifiable_rule_frozen():
    assert nonidentifiable_for("structural_delay", 40) is True
    assert nonidentifiable_for("structural_delay", 41) is False
    assert nonidentifiable_for("data_shortage", 40) is False


def test_agent_identifies_all_causes_on_validation():
    rows = run_method("agent", build_episodes("validation"))
    assert len(rows) == 80
    assert all(r["scores"]["coverage"] == 1.0 for r in rows)
    assert all(r["scores"]["exact"] == 1.0 for r in rows)
    assert all(r["scores"]["counterfactual_brier"] == 0.0 for r in rows)
    assert max(r["result"]["n_actions"] for r in rows) <= BUDGET


def test_agent_handles_nonidentifiable_as_equivalence_class():
    ep = make_episode("structural_delay", 40)  # even seed -> nonidentifiable
    res = _bayes_eliminate(ep, "eig")
    assert res["identifiability"] == "nonidentifiable"
    assert len(res["equivalence_class"]) == 2
    assert res["exact_params"] is None


def test_agent_outputs_exact_gate_when_identifiable():
    ep = make_episode("structural_delay", 41)
    res = _bayes_eliminate(ep, "eig")
    assert res["identifiability"] == "identifiable"
    assert res["exact_params"] == {"g": 0.7, "h": 0.5}
    assert res["equivalence_class"] is None


def test_finalize_unknown_identifiability_when_both_delay_variants_survive():
    post = _post("structural_delay@identifiable")
    post["structural_delay@nonidentifiable"] = 1.0
    res = _finalize(post, (), ())
    assert res["identifiability"] == "unknown"
    assert len(res["equivalence_class"]) == 2


def test_agent_equals_eig_baseline_on_validation():
    eps = build_episodes("validation")
    a = run_method("agent", eps)
    b = run_method("B3_eig_same_space", eps)
    for ra, rb in zip(a, b):
        assert ra["result"]["cause_set"] == rb["result"]["cause_set"]
        assert ra["result"]["identifiability"] == rb["result"]["identifiability"]
        assert ra["scores"]["counterfactual_brier"] == rb["scores"]["counterfactual_brier"]


def test_residual_threshold_has_empty_cause_set():
    rows = run_method("B1_residual_threshold", build_episodes("validation")[:4])
    assert all(r["result"]["cause_set"] == [] for r in rows)
    assert all(r["scores"]["failure_region_precision"] == 1.0 for r in rows)


def test_supervised_classifier_on_dev_trains_and_predicts_four_classes():
    dev = build_episodes("dev")
    model = train_residual_classifier(dev)
    rows = run_method("B2_supervised_residual_classifier", build_episodes("validation")[:8], model=model)
    assert all(len(r["result"]["cause_set"]) == 1 for r in rows)
    assert all(r["result"]["cause_set"][0] in (
        "structural_delay", "data_shortage", "optimization_failure", "distribution_shift") for r in rows)


def test_bms_baseline_returns_single_cause():
    dev = build_episodes("dev")
    params = train_bms(dev)
    ep = build_episodes("validation")[0]
    res = bms_result(ep, params)
    assert len(res["cause_set"]) == 1


def test_score_marks_wrong_exact_on_nonidentifiable():
    ep = make_episode("structural_delay", 40)
    result = {
        "cause_set": ["structural_delay"],
        "identifiability": "identifiable",
        "equivalence_class": None,
        "exact_params": {"g": 0.7, "h": 0.5},
        "counterfactual": {}, "executed_actions": [], "n_actions": 0,
    }
    sc = score_episode(ep, result)
    assert sc["wrong_exact"] == 1.0
    assert sc["equivalence_coverage"] == 0.0


def test_counterfactual_predictions_include_only_unexecuted_actions():
    ep = make_episode("data_shortage", 43)
    res = _bayes_eliminate(ep, "eig")
    for action in res["counterfactual"]:
        assert action not in res["executed_actions"]
    assert all(a in ALLOWED_ACTIONS for a in res["counterfactual"])


def test_method_determinism():
    eps = build_episodes("validation")[:6]
    a = run_method("agent", eps)
    b = run_method("agent", eps)
    assert [r["result"]["cause_set"] for r in a] == [r["result"]["cause_set"] for r in b]


def test_eig_action_scores_finite_for_all_actions():
    from experiments.c1_delay2_diag import _eig_action

    post = {h: 1.0 / len(HYPOTHESES) for h in HYPOTHESES}
    for action in ALLOWED_ACTIONS:
        val = _eig_action(post, (), action)
        assert np.isfinite(val)


def test_equivalence_class_contents_exact():
    ep = make_episode("structural_delay", 42)
    res = _bayes_eliminate(ep, "eig")
    assert res["equivalence_class"] == [
        {"g": 0.7, "h": 0.5},
        {"g": 0.5, "h": 0.7},
    ]


def test_agent_probe_gate_distinguishes_nonidentifiable_from_delay_identifiable():
    ident = _bayes_eliminate(make_episode("structural_delay", 41), "eig")
    nonident = _bayes_eliminate(make_episode("structural_delay", 42), "eig")
    assert ident["identifiability"] != nonident["identifiability"]
    assert "probe_gate" in ident["executed_actions"]
    assert "probe_gate" in nonident["executed_actions"]


def test_action_signatures_match_the_declared_world_semantics():
    from experiments.c1_delay2_diag import _signature

    assert _signature("data_shortage", "collect_more_data") == ("residual_after", 0.02)
    assert _signature("optimization_failure", "extend_optimization") == ("residual_after", 0.02)
    assert _signature("distribution_shift", "shift_nuisance") == ("residual_after", 0.02)
    assert _signature("structural_delay@identifiable", "intervene_parent") == ("late_response", 0.35)
