"""RCD-002 generator tests: determinism, splits, oracle, controls, leakage, streams."""
from __future__ import annotations

import numpy as np
import pytest

from rcd.world.contracts import FORBIDDEN_OBSERVABLE_FIELDS, EpisodeSpec, Intervention, validate_observable
from rcd.world.controls import (expected_trajectory, irrelevant_intervention_effect,
                                irrelevant_pair, passive_true_model_mse,
                                positive_delay_control, reaches, zero_mechanism_world)
from rcd.world.linear_ar import (GENERATOR_VERSION, PARAM_REGIONS, companion_radius,
                                 make_episode, make_world, simulate)
from rcd.world.manifest import config_manifest, probe_manifest
from rcd.world.rng import STREAM_NAMES, Streams, stream_fingerprints


def test_version_and_observable_keys():
    ep = make_episode("train", "ar1", 0)
    assert ep.observable["generator_version"] == GENERATOR_VERSION
    assert not (set(ep.observable) & set(FORBIDDEN_OBSERVABLE_FIELDS))
    validate_observable(ep.observable)


def test_same_spec_is_bitwise_reproducible():
    a = make_episode("train", "ar2", 3, obs_noise=0.01)
    b = make_episode("train", "ar2", 3, obs_noise=0.01)
    assert a.observable == b.observable
    assert np.array_equal(a.oracle["true_states"], b.oracle["true_states"])
    assert np.array_equal(a.oracle["A1"], b.oracle["A1"])


def test_different_episode_index_changes_streams():
    a = make_episode("train", "ar2", 0)
    b = make_episode("train", "ar2", 1)
    assert a.observable["observations"] != b.observable["observations"]


def test_split_mechanism_mismatch_rejected():
    with pytest.raises(ValueError):
        make_episode("test", "ar1", 0)  # ar1 withheld from test region
    with pytest.raises(ValueError):
        make_episode("train", "ar2_novel", 0)


def test_parameter_regions_are_disjoint_and_stable():
    lo_train = PARAM_REGIONS["train"]["radius"][1]
    lo_val = PARAM_REGIONS["validation"]["radius"][0]
    lo_val_hi = PARAM_REGIONS["validation"]["radius"][1]
    lo_test = PARAM_REGIONS["test"]["radius"][0]
    assert lo_train < lo_val and lo_val_hi < lo_test
    for split, mech in (("train", "ar1"), ("train", "ar2"), ("validation", "ar2"),
                        ("test", "ar2_novel")):
        spec = EpisodeSpec(split=split, mechanism=mech, episode_index=0)
        w = make_world(spec)
        r = companion_radius(w.A1, w.A2)
        assert 0.0 < r < 1.0
        assert PARAM_REGIONS[split]["radius"][0] - 1e-9 <= r <= PARAM_REGIONS[split]["radius"][1] + 1e-9


def test_mechanism_topology_controls():
    ar1 = make_world(EpisodeSpec(split="train", mechanism="ar1", episode_index=0))
    ar2 = make_world(EpisodeSpec(split="train", mechanism="ar2", episode_index=0))
    novel = make_world(EpisodeSpec(split="test", mechanism="ar2_novel", episode_index=0))
    assert np.allclose(ar1.A2, 0.0)
    assert abs(ar2.A2[2, 0]) > 1e-9
    assert not np.allclose(ar2.A2, novel.A2)


def test_oracle_beats_naive_last_state_control():
    ep = make_episode("train", "ar2", 2)
    X = ep.oracle["true_states"]
    Y = np.asarray(ep.observable["observations"], dtype=float)
    true_mse = passive_true_model_mse(ep)
    naive = float(np.mean((Y[2:] - Y[1:-1]) ** 2))
    assert true_mse < naive


def test_time_mismatch_negative_control():
    ep = make_episode("train", "ar2", 4)
    aligned = passive_true_model_mse(ep)
    shuffled = passive_true_model_mse(ep, shuffle_seed=7)
    assert aligned < shuffled


def test_irrelevant_intervention_has_zero_effect():
    w = make_world(EpisodeSpec(split="train", mechanism="ar1", episode_index=0))
    ep = make_episode("train", "ar1", 0)
    node, target = irrelevant_pair(w)
    assert not reaches(w.A1, w.A2, node, target)
    assert irrelevant_intervention_effect(w, ep, node, target, delta=3.0) == 0.0


def test_positive_delay_control():
    out = positive_delay_control()
    assert out["lag2_edge_0_to_2"] is True
    assert abs(out["edge_0_to_2_value"]) > 1e-9


def test_zero_mechanism_control():
    w = make_world(EpisodeSpec(split="train", mechanism="ar1", episode_index=0))
    z = zero_mechanism_world(w)
    traj = expected_trajectory(z, np.ones(z.D), np.ones(z.D), 3)
    assert all(np.allclose(v, 0.0) for v in traj[2:])


def test_intervention_clamps_node_for_its_window():
    iv = Intervention(node=1, value=0.75, start=2, end=10)
    ep = make_episode("train", "ar2", 5, intervention=iv)
    X = ep.oracle["true_states"]
    assert np.allclose(X[3:11, 1], 0.75)
    assert ep.observable["interventions"][0]["node"] == 1


def test_intervention_start_before_lag_rejected():
    iv = Intervention(node=1, value=0.75, start=0, end=5)
    with pytest.raises(ValueError):
        make_episode("train", "ar2", 5, intervention=iv)


def test_partial_observation_shape_and_no_leak():
    ep = make_episode("train", "ar2", 6, observe_dims=(0, 2), obs_noise=0.02)
    obs = np.asarray(ep.observable["observations"])
    assert obs.shape == (60, 2)
    assert ep.observable["observe_dims"] == [0, 2]
    validate_observable(ep.observable)


def test_validate_observable_rejects_leak():
    ep = make_episode("train", "ar1", 0)
    bad = dict(ep.observable)
    bad["mechanism"] = ep.oracle["mechanism"]
    with pytest.raises(ValueError):
        validate_observable(bad)


def test_streams_are_independent_and_named():
    fps = stream_fingerprints(910000, "train", "ar2", 0)
    assert set(fps) == set(STREAM_NAMES)
    assert len(set(fps.values())) == len(STREAM_NAMES)
    s = Streams(910000, "train", "ar2", 0)
    a = s.rng("init").normal(size=3)
    b = s.rng("init").normal(size=3)
    assert not np.allclose(a, b)  # a fresh generator continues the same stream, not a reset


def test_manifest_is_deterministic_and_probe_leak_free():
    a = config_manifest()
    b = config_manifest()
    assert a == b
    assert "config_sha256" in a
    probe = probe_manifest()
    assert probe["leak_free"] is True
    assert "mechanism" not in probe["observable_keys"]
    assert "A1" in probe["oracle_keys"]
