'''Unit tests for R35/R36 fixes in experiments/ax_math_00_24_r30_pilot_v2.py (no DGP sampling).'''
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))
import ax_math_00_24_r30_pilot_v2 as pv2


def test_r35_m4b_m4c_execute_for_inactive_base_gate(monkeypatch, tmp_path):
    D = 8

    def fake_passive(D_, m, h, so, n_ep, length, seed):
        tag = -1.0 if (isinstance(seed, int) and seed == pv2.PILOT_SEEDS[0]) else 1.0
        return [{'obs': np.full((length + 1, D_), tag)} for _ in range(n_ep)]

    def fake_inter(D_, m, h, so, node, length, seed):
        # tag +1: M4b/M4c per-replicate gate active; values are irrelevant because _mask_max_t is patched
        return {'obs': np.full((length + 1, D_), 1.0), 'node': int(node)}

    def fake_gate(name, eps24, inter_obs):
        active = bool(float(eps24[0][0, 0]) > 0.0)
        return {'active': active, 'susp': [0, 1], 'clean': [2, 3, 4], 'audit': active,
                'm_susp': 2, 'n_pair_tests': 1, 'lag2_edges': [[0, 1]] if active else []}

    monkeypatch.setattr(pv2, '_sample_passive_innov', fake_passive)
    monkeypatch.setattr(pv2, '_sample_inter_innov', fake_inter)
    monkeypatch.setattr(pv2, '_run_gate', fake_gate)
    monkeypatch.setattr(pv2.nf, 'sample_passive', lambda D_, m, h, so, ph, n_ep, length, seed: [np.full((length + 1, D_), 0.0) for _ in range(n_ep)])
    monkeypatch.setattr(pv2.nf, 'sample_interventional', lambda D_, m, h, so, ph, node, length, seed: (np.zeros((length + 1, D_)), None))
    monkeypatch.setattr(pv2, '_mask_max_t', lambda passive_eps, inter_obs, susp, clean, lags=(1, 2): 5.0)
    monkeypatch.setattr(pv2, 'restricted_perm_max_abs_t', lambda *a, **k: [1.0, 2.0, 5.0])
    monkeypatch.setattr(pv2, '_fixed_x_perm_leverage', lambda *a, **k: np.array([1.0, 2.0]))
    monkeypatch.setattr(pv2, '_recursive_signflip', lambda *a, **k: np.array([1.0, 2.0]))
    monkeypatch.setattr(pv2, '_residual_block_symmetry', lambda *a, **k: {'ok': 1})
    monkeypatch.setattr(pv2, '_true_innovation_stats', lambda *a, **k: {'ok': 1})
    monkeypatch.setattr(pv2, '_lag_identity_check', lambda *a, **k: {'ok': True})

    n_mc = 2
    out = pv2.run_pilot(['N0'], 2, 2, n_mc, tmp_path / 'pilot_out.json')
    fam = out['by_family']['N0']
    assert fam['n_base_seeds_active'] == 7
    assert fam['n_base_M_eligible'] == 7 and fam['n_base_M_ineligible'] == 1
    inactive_rec = fam['by_seed'][str(pv2.PILOT_SEEDS[0])]
    active_rec = fam['by_seed'][str(pv2.PILOT_SEEDS[1])]
    assert inactive_rec['gate']['active'] is False
    assert len(inactive_rec['mc_fixed_M_records']) == 0
    assert len(inactive_rec['mc_reselect_gate_pair_max_t_records']) == n_mc
    assert len(inactive_rec['mc_gate_split_records']) == n_mc
    assert len(active_rec['mc_fixed_M_records']) == n_mc
    assert len(active_rec['mc_reselect_gate_pair_max_t_records']) == n_mc
    assert len(active_rec['mc_gate_split_records']) == n_mc
    total = len(pv2.PILOT_SEEDS) * n_mc
    assert fam['mc_counts']['mc_reselect_gate_pair_max_t']['n_planned'] == total
    assert fam['mc_counts']['mc_reselect_gate_pair_max_t']['n_executed'] == total
    assert fam['mc_counts']['mc_reselect_gate_pair_max_t']['n_skipped'] == 0
    assert fam['mc_counts']['mc_gate_split']['n_planned'] == total
    assert fam['mc_counts']['mc_gate_split']['n_executed'] == total
    assert fam['mc_counts']['mc_fixed_M']['n_planned'] == 7 * n_mc
    assert fam['mc_counts']['mc_fixed_M']['n_executed'] == 7 * n_mc
    assert fam['mc_family_reject_summary']['mc_reselect_gate_pair_max_t']['n_total'] == total
    assert fam['mc_family_reject_summary']['mc_gate_split']['n_total'] == total
    assert out['metric_naming']['is_edge_level_fwer'] is False
    assert 'full_pipeline_fwer_definition' not in out
    all_full = [r for s in fam['by_seed'].values() for r in s['mc_reselect_gate_pair_max_t_records']]
    all_split = [r for s in fam['by_seed'].values() for r in s['mc_gate_split_records']]
    assert len(all_full) == total and len(all_split) == total
    assert all(r['target_scope'] == 'conditional_on_fixed_do' for r in all_full + all_split)
    assert all(r['rejection_event'] in (None, 'pair_family_max_t_exceeds_v12_reference_threshold') for r in all_full + all_split)


def test_r35_reject_summary_invalid_conservative_sensitivity():
    records = [
        {'active': True, 'evaluable': True, 'rejected': True},
        {'active': True, 'evaluable': False, 'rejected': False},
        {'active': False, 'evaluable': False, 'rejected': False},
    ]
    s = pv2._reject_summary(records, 3.0)
    assert s['n_total'] == 3 and s['n_active'] == 2 and s['n_evaluable'] == 1 and s['n_invalid'] == 1
    assert s['n_rejected'] == 1
    assert abs(s['pair_family_exceedance_rate_unconditional'] - 1 / 3) < 1e-12
    assert s['n_rejected_possible_invalid_as_rejection'] == 2
    assert abs(s['conservative_possible_rejection_rate'] - 2 / 3) < 1e-12
    assert s['conservative_possible_wilson95'] is not None
    assert s['threshold_status'] == 'historical_unvalidated_reference_only'
    assert 'NOT edge-level FWER' in s['metric']


def test_r35_seed_grid_and_resampled_do_stream_isolation():
    g = pv2._verify_seed_grid(['N0'], 5)
    assert g['n_keys'] == 8 * 5 * 3
    assert g['n_unique'] == g['n_keys'] and g['n_collisions'] == 0
    assert g['reserved_kind14_keys'] == 8 * 5
    assert g['reserved_kind14_collisions'] == 0
    assert pv2._synth_key(11, 0, 0, 0) != pv2._synth_key(14, 0, 0, 0)


def test_r36_threshold_unavailable_and_metric_naming():
    recs = [{'active': True, 'evaluable': True, 'rejected': False}]
    s = pv2._reject_summary(recs, None, threshold_status='threshold_unavailable')
    assert s['threshold_status'] == 'threshold_unavailable'
    assert s['pair_family_exceedance_rate_unconditional'] is None
    assert s['is_edge_level_fwer'] is False
    assert 'NOT edge-level FWER' in s['metric']
    assert 'reselect_gate_pair_max_t_exceedance_rate' in s
    assert 'reselect_gate_active_rate' in s
