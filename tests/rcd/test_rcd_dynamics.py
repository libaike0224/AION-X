import dataclasses
import numpy as np
import pytest

from rcd.world.dynamics import (
    MAX_OPERATOR_NORM, ObservableEpisode, WorldConfig, generate_episode,
    generate_oracle_episode, recommended_burn_in,
)
from rcd.world.oracle import predict_next, rmse


def test_reproducible_same_seed():
    a = generate_episode(123, WorldConfig())
    b = generate_episode(123, WorldConfig())
    np.testing.assert_array_equal(a.observations, b.observations)
    np.testing.assert_array_equal(a.intervention_mask, b.intervention_mask)


def test_different_seeds_change_trajectory():
    assert not np.array_equal(generate_episode(1).observations, generate_episode(2).observations)


def test_shapes_and_finite_values():
    ep = generate_episode(9, WorldConfig(n_nodes=5, horizon=30))
    assert ep.observations.shape == (30, 5)
    assert ep.intervention_mask.shape == (30, 5)
    assert np.isfinite(ep.observations).all()


def test_hard_intervention_replaces_target_equation_and_indices():
    cfg = WorldConfig(n_nodes=4, horizon=20, process_noise=0.0,
        intervention_node=2, intervention_value=1.25, intervention_start=5, intervention_stop=12)
    ep = generate_oracle_episode(17, cfg)
    assert ep.observable.intervention_mask[:, 2].sum() == 7
    np.testing.assert_allclose(ep.latent_states[5:12, 2], 1.25)
    assert not ep.observable.intervention_mask[:, [0, 1, 3]].any()


def test_no_intervention_means_empty_mask_and_nan_values():
    ep = generate_episode(3)
    assert not ep.intervention_mask.any()
    assert np.isnan(ep.intervention_values).all()


def test_observation_noise_stream_does_not_change_latent_world():
    a = generate_oracle_episode(42, WorldConfig(observation_noise=0.0))
    b = generate_oracle_episode(42, WorldConfig(observation_noise=0.5))
    np.testing.assert_array_equal(a.latent_states, b.latent_states)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)


@pytest.mark.parametrize("kwargs", [
    {"n_nodes": 1}, {"horizon": 1}, {"self_damping": 0.91},
    {"intervention_node": 99},
    {"intervention_node": 0, "intervention_start": 10, "intervention_stop": 5},
    {"process_noise": float("nan")}, {"observation_noise": float("inf")},
    {"coupling_scale": float("nan")}, {"intervention_start": -1},
    {"intervention_node": 0.5}, {"horizon": 3.5},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_episode(0, WorldConfig(**kwargs))


@pytest.mark.parametrize("cfg", [
    WorldConfig(coupling_scale=0.0),
    WorldConfig(self_damping=0.90),
    WorldConfig(n_nodes=8, coupling_scale=100.0, self_damping=0.0),
    WorldConfig(n_nodes=3, coupling_scale=0.01, self_damping=0.89),
])
def test_adjacency_equals_actual_off_diagonal_support_and_contract_holds(cfg):
    ep = generate_oracle_episode(92, cfg)
    offdiag = ep.coefficients - cfg.self_damping * np.eye(cfg.n_nodes)
    np.testing.assert_array_equal(ep.adjacency.astype(bool), offdiag != 0.0)
    assert np.linalg.norm(ep.coefficients, ord=2) <= MAX_OPERATOR_NORM + 1e-12


def test_learner_interface_has_no_truth_or_seed_fields():
    ep = generate_episode(7)
    assert isinstance(ep, ObservableEpisode)
    names = {f.name for f in dataclasses.fields(ep)}
    assert names == {"observations", "intervention_mask", "intervention_values"}
    for forbidden in ("seed", "latent_states", "adjacency", "coefficients"):
        assert not hasattr(ep, forbidden)


def test_oracle_predicts_intervened_and_nonintervened_transitions():
    ep = generate_oracle_episode(91, WorldConfig(
        n_nodes=4, horizon=25, burn_in=2, process_noise=0.0,
        observation_noise=0.0, intervention_node=1,
        intervention_start=7, intervention_stop=11, intervention_value=0.4))
    pred = predict_next(ep.latent_states[:-1], ep.coefficients,
        ep.observable.intervention_mask[1:], ep.observable.intervention_values[1:])
    assert rmse(pred, ep.latent_states[1:]) < 1e-12


def test_oracle_rejects_bad_shapes_and_partial_intervention_metadata():
    with pytest.raises(ValueError):
        predict_next(np.zeros((3, 4)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        predict_next(np.zeros((3, 4)), np.eye(4), intervention_mask=np.zeros((3, 4)))


def test_recommended_burn_in_scales_with_contraction():
    assert recommended_burn_in(0.90, 1e-3) == 66
    assert recommended_burn_in(0.50, 1e-3) < recommended_burn_in(0.90, 1e-3)


def test_seed_must_be_integer():
    with pytest.raises(ValueError):
        generate_episode(1.2)



def test_process_noise_stream_does_not_change_structure_or_coefficients():
    a = generate_oracle_episode(43, WorldConfig(process_noise=0.0))
    b = generate_oracle_episode(43, WorldConfig(process_noise=0.7))
    np.testing.assert_array_equal(a.adjacency, b.adjacency)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    assert not np.array_equal(a.latent_states, b.latent_states)
