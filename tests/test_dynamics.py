import numpy as np
import pytest

from rcd.world.dynamics import WorldConfig, generate_episode


def test_reproducible_same_seed():
    a = generate_episode(123, WorldConfig())
    b = generate_episode(123, WorldConfig())
    np.testing.assert_array_equal(a.observations, b.observations)
    np.testing.assert_array_equal(a.adjacency, b.adjacency)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)


def test_different_seeds_change_structure_or_trajectory():
    a = generate_episode(1)
    b = generate_episode(2)
    assert not (np.array_equal(a.adjacency, b.adjacency) and
                np.array_equal(a.observations, b.observations))


def test_shapes_and_finite_values():
    cfg = WorldConfig(n_nodes=5, horizon=30)
    ep = generate_episode(9, cfg)
    assert ep.observations.shape == (30, 5)
    assert ep.latent_states.shape == (30, 5)
    assert ep.adjacency.shape == (5, 5)
    assert ep.coefficients.shape == (5, 5)
    assert ep.intervention_mask.shape == (30, 5)
    assert np.isfinite(ep.observations).all()
    assert np.isfinite(ep.latent_states).all()


def test_intervention_replaces_target_equation():
    cfg = WorldConfig(
        n_nodes=4, horizon=20, process_noise=0.0, observation_noise=0.0,
        intervention_node=2, intervention_value=1.25,
        intervention_start=5, intervention_stop=12,
    )
    ep = generate_episode(17, cfg)
    assert ep.intervention_mask[:, 2].sum() == 7
    np.testing.assert_allclose(ep.latent_states[5:12, 2], 1.25)
    assert not ep.intervention_mask[:, [0, 1, 3]].any()


def test_no_intervention_means_empty_mask_and_nan_values():
    ep = generate_episode(3)
    assert not ep.intervention_mask.any()
    assert np.isnan(ep.intervention_values).all()


def test_independent_rng_streams_observation_noise_does_not_change_world():
    a = generate_episode(42, WorldConfig(observation_noise=0.0))
    b = generate_episode(42, WorldConfig(observation_noise=0.5))
    np.testing.assert_array_equal(a.latent_states, b.latent_states)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    assert not np.array_equal(a.observations, b.observations)


@pytest.mark.parametrize("kwargs", [
    {"n_nodes": 1}, {"horizon": 1}, {"self_damping": 1.0},
    {"intervention_node": 99},
    {"intervention_node": 0, "intervention_start": 10, "intervention_stop": 5},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_episode(0, WorldConfig(**kwargs))



def test_ground_truth_oracle_predicts_noise_free_observational_transition():
    from rcd.world.oracle import predict_next, rmse

    ep = generate_episode(91, WorldConfig(
        n_nodes=4, horizon=25, burn_in=2, process_noise=0.0,
        observation_noise=0.0,
    ))
    pred = predict_next(ep.latent_states[:-1], ep.coefficients)
    score = rmse(pred, ep.latent_states[1:])
    assert score < 1e-12


def test_coefficient_operator_is_contractive():
    ep = generate_episode(92)
    assert np.linalg.norm(ep.coefficients, ord=2) < 0.9000001


def test_oracle_rejects_bad_shapes():
    from rcd.world.oracle import predict_next
    with pytest.raises(ValueError):
        predict_next(np.zeros((3, 4)), np.zeros((3, 2)))
