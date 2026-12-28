#!/usr/bin/env python3
'''AX-MATH-00.24 R30/R32 pilot v2 (draft; default DRY-RUN only).
R32/R35 fixes: SeedSequence keys+manifest+grid assert; M4b/M4c plan executed for all base_seeds x n_mc
regardless of base gate active; M4a active-base only; pair-family max-T threshold exceedance (NOT
edge-level FWER); conditional_on_fixed_do scope; conservative invalid sensitivity; full gen/lag checks.
No sampling unless --run-pilot --approve-r30-pilot; pilot seeds 810001+100*i, i=0..7.
'''
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments'))
import ax_math_00_24_statcal as S
from aionx.envs import null_families as nf
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD
from aionx.primitives.adaptive_budget_v6 import AUDIT_T
from aionx.primitives.adaptive_budget_v9 import adapt_triggered_adaptive_v9, pair_diff_lag_t
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD
from aionx.primitives.pair_diff_se import _design
from aionx.primitives.pair_diff_se_v12 import restricted_perm_max_abs_t
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP
PILOT_SEEDS = tuple(810001 + 100 * i for i in range(8))
ALL_FAMS = list(nf.SPECS.keys())
SYNTH_MASTER = 11_000_001
FORBIDDEN = set()
for _b, _n, _st in ((400001, 40, 100), (440001, 12, 100), (500001, 40, 100),
                    (530001, 40, 100), (560001, 20, 100), (560001, 20, 1000)):
    FORBIDDEN.update(_b + _st * i for i in range(_n))
FORBIDDEN.update(range(700001, 740002)); FORBIDDEN.update(range(999011, 999021))

def _sample_passive_innov(D, m, h, so, n_ep, length, seed):
    mats = nf.phase_matrices(D, 0); lam = nf._loadings_phase(D, m, h, 0)
    rng = np.random.default_rng(seed); out = []
    for _ in range(int(n_ep)):
        n_total = nf.BURN_IN + length + 1; hist = np.zeros((n_total, D))
        init = rng.normal(0.0, 0.5, (2, D)); hist[:2] = init
        u0 = float(rng.normal(0.0, 1.0)); u = u0; z_u, z_x = [], []
        for t in range(2, n_total):
            du = float(rng.normal(0.0, 1.0)); dx = rng.normal(size=D)
            z_u.append(du); z_x.append(dx); u = nf.A_LATENT * u + du
            hist[t] = lam * u + nf.BASE_NOISE * dx + mats[0] @ hist[t-1] + mats[1] @ hist[t-2]
        z_obs = rng.normal(size=(length + 1, D))
        seg = hist[nf.BURN_IN:nf.BURN_IN + length + 1]
        out.append({'obs': seg + float(so)*z_obs, 'init': init, 'u0': u0, 'z_u': np.asarray(z_u),
                    'z_x': np.asarray(z_x), 'z_obs': z_obs, 'mats': mats, 'lam': lam,
                    'sigma_obs': float(so), 'D': int(D), 'length': int(length)})
    return out

def _sample_inter_innov(D, m, h, so, node, length, seed):
    mats = nf.phase_matrices(D, 0); lam = nf._loadings_phase(D, m, h, 0)
    rng = np.random.default_rng(seed); n = length + 1
    s = rng.choice([-nf.DO_VALUE, nf.DO_VALUE], size=n); hist = np.zeros((n+2, D))
    init = rng.normal(0.0, 0.5, (2, D)); hist[:2] = init; u0 = float(rng.normal(0.0, 1.0)); u = u0
    z_u, z_x, z_obs = [], [], []; ep = np.zeros((n, D))
    for idx in range(n):
        t = 2 + idx; du = float(rng.normal(0.0, 1.0)); dx = rng.normal(size=D); dobs = rng.normal(size=D)
        z_u.append(du); z_x.append(dx); z_obs.append(dobs); u = nf.A_LATENT * u + du
        x = lam*u + nf.BASE_NOISE*dx + mats[0]@hist[t-1] + mats[1]@hist[t-2]
        x[int(node)] = s[idx]; hist[t] = x
        ep[idx] = hist[t] + float(so)*dobs; ep[idx, int(node)] = s[idx]
    return {'obs': ep, 'node': int(node), 's': s, 'init': init, 'u0': u0, 'z_u': np.asarray(z_u),
            'z_x': np.asarray(z_x), 'z_obs': np.asarray(z_obs), 'mats': mats, 'lam': lam,
            'sigma_obs': float(so), 'D': int(D), 'length': int(length)}

def _regen_passive(ep, sign):
    D, n_total, sign = ep['D'], ep['length'] + 1 + nf.BURN_IN, float(sign)
    hist = np.zeros((n_total, D)); hist[:2] = ep['init']; u = ep['u0']
    for idx, t in enumerate(range(2, n_total)):
        du, dx = sign*ep['z_u'][idx], sign*ep['z_x'][idx]; u = nf.A_LATENT*u + du
        hist[t] = ep['lam']*u + nf.BASE_NOISE*dx + ep['mats'][0]@hist[t-1] + ep['mats'][1]@hist[t-2]
    seg = hist[nf.BURN_IN:nf.BURN_IN + ep['length'] + 1]
    return seg + ep['sigma_obs']*(sign*ep['z_obs'])

def _regen_inter(ep, sign):
    D, n, sign, node = ep['D'], ep['length'] + 1, float(sign), ep['node']
    hist = np.zeros((n+2, D)); hist[:2] = ep['init']; u = ep['u0']; out = np.zeros((n, D))
    for idx in range(n):
        t = 2 + idx; du, dx, dobs = sign*ep['z_u'][idx], sign*ep['z_x'][idx], sign*ep['z_obs'][idx]
        u = nf.A_LATENT*u + du
        x = ep['lam']*u + nf.BASE_NOISE*dx + ep['mats'][0]@hist[t-1] + ep['mats'][1]@hist[t-2]
        x[node] = ep['s'][idx]; hist[t] = x; out[idx] = hist[t] + ep['sigma_obs']*dobs; out[idx, node] = ep['s'][idx]
    return out

def _mask_max_t(passive_eps, inter_obs, susp, clean, lags=(1, 2)):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean))
    if len(susp) < 2 or not clean: return float('nan')
    best = float('nan')
    for j in clean:
        ctrl = [k for k in clean if k != j]; eps = list(passive_eps) + list(inter_obs[j])
        for ix in range(len(susp)):
            for iy in range(ix+1, len(susp)):
                out = pair_diff_lag_t(eps, susp[ix], susp[iy], j, ctrl, lags=lags)
                if out is not None:
                    tv = abs(float(out[1])); best = tv if not math.isfinite(best) else max(best, tv)
    return best

def _fixed_x_perm_leverage(passive_eps, do_eps, susp, clean, n_perm, seed, mode):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean)); P = len(passive_eps)
    G = P + max(clean) + 1 if clean else P; regs = []
    for j in clean:
        ctrl = [k for k in clean if k != j]; eps = list(passive_eps) + list(do_eps[j])
        gids = list(range(P)) + [P+j]*len(do_eps[j])
        for ix in range(len(susp)):
            for iy in range(ix+1, len(susp)):
                X, y, eid = _design(eps, gids, susp[ix], susp[iy], j, ctrl, (1, 2))
                if X.shape[0] == 0: continue
                n, p = X.shape
                if n < p + 8: continue
                X0 = np.delete(X, 2, axis=1); B0 = np.linalg.pinv(X0.T @ X0)
                yhat0 = X0 @ (B0 @ (X0.T @ y)); e0 = y - yhat0
                h = np.clip(np.einsum('ij,ij->i', X0 @ B0, X0), 0.0, 0.999)
                e = e0 / (np.sqrt(1.0-h) if mode == 'lev_sqrt' else (1.0-h)); A = X.T @ X; per = []
                for g in sorted(set(int(z) for z in eid)):
                    idx = eid == g
                    per.append((int(g), X[idx].T @ yhat0[idx], X[idx].T @ e[idx], float(yhat0[idx]@yhat0[idx]),
                                float(yhat0[idx]@e[idx]), float(e[idx]@e[idx])))
                regs.append((np.linalg.pinv(A), n, p, per))
    if not regs: return np.zeros(0)
    rng = np.random.default_rng(int(seed)); Ss = (rng.integers(0, 2, size=(G, int(n_perm)))*2 - 1).astype(float)
    Tmax = np.zeros(int(n_perm))
    for Ainv, n, p, per in regs:
        bstar = np.zeros((p, int(n_perm))); yy = np.zeros(int(n_perm))
        for g, Xtyh, Xe, yh2, ye, e2 in per:
            s = Ss[g, :]; bstar += Xtyh[:, None] + Xe[:, None]*s[None, :]; yy += yh2 + e2 + 2.0*ye*s
        beta = Ainv @ bstar; rss = np.maximum(yy - np.sum(beta*bstar, axis=0), 1e-12)
        sig2 = rss / max(n-p, 1); se = np.sqrt(np.maximum(sig2*float(Ainv[2, 2]), 1e-24))
        Tmax = np.maximum(Tmax, np.abs(beta[2] / se))
    return Tmax

def _recursive_signflip(passive_win_full, inter_full, susp, clean, n_perm, seed):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean)); P = len(passive_win_full)
    G = P + max(clean) + 1 if clean else P; rng = np.random.default_rng(int(seed))
    Ss = (rng.integers(0, 2, size=(G, int(n_perm)))*2 - 1).astype(float); vals = []
    for b in range(int(n_perm)):
        p_eps = [_regen_passive(passive_win_full[i], Ss[i, b]) for i in range(P)]
        do_eps = {j: [_regen_inter(inter_full[j], Ss[P+j, b])] for j in clean}
        vals.append(_mask_max_t(p_eps, do_eps, susp, clean))
    return np.asarray(vals, float)

def _run_gate(name, eps24, inter_obs):
    D = int(nf.SPECS[name]['D'])
    res = adapt_triggered_adaptive_v9(None, eps24[:S.N_WINDOW], eps24[S.N_WINDOW:], inter_obs, obs_dim=D,
        lags=(1, 2), ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
        audit_t=float(AUDIT_T), budget=S.B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP, prune_delta=PRUNE_DELTA)
    s = np.asarray(res['s'], float); susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
    clean = [k for k in range(D) if k not in susp]; Sf = np.asarray(res['S'], dtype=bool)
    edges = [[int(i), int(j)] for i in range(D) for j in range(D) if Sf[1, i, j]]
    return {'active': bool(res['audit']) and len(susp) >= 2 and int(res.get('n_pair_tests', 0)) > 0,
            'susp': susp, 'clean': clean, 'audit': bool(res['audit']), 'm_susp': len(susp),
            'n_pair_tests': int(res.get('n_pair_tests', 0)), 'lag2_edges': edges}

def _qsum(arr):
    vals = np.asarray([float(x) for x in arr if x is not None and math.isfinite(float(x))], float)
    if vals.size == 0: return {'n_valid': 0, 'q50': None, 'q90': None, 'q95': None, 'q99': None, 'max': None}
    return {'n_valid': int(vals.size), 'q50': float(np.quantile(vals, .5)), 'q90': float(np.quantile(vals, .9)),
            'q95': float(np.quantile(vals, .95)), 'q99': float(np.quantile(vals, .99)), 'max': float(vals.max())}

def _exceed(arr, thr):
    vals = [float(x) for x in arr if x is not None and math.isfinite(float(x))]
    return None if (not vals or thr is None) else float(np.mean(np.asarray(vals) > float(thr)))

def _wilson(k, n, z=1.959963984540054):
    if n <= 0: return None
    ph = float(k)/float(n); den = 1.0 + z*z/n; ctr = (ph + z*z/(2.0*n))/den
    half = z*math.sqrt((ph*(1.0-ph) + z*z/(4.0*n))/n)/den
    return [max(0.0, ctr-half), min(1.0, ctr+half)]

def _reject_summary(records, thr, threshold_status='historical_unvalidated_reference_only'):
    total = len(records); active = sum(1 for r in records if bool(r.get('active')))
    evaluable = sum(1 for r in records if bool(r.get('active')) and bool(r.get('evaluable')))
    inactive, invalid = total-active, active-evaluable
    base = {'n_total': total, 'n_active': active, 'activation_rate': (active/total if total else None),
            'n_evaluable': evaluable, 'n_inactive': inactive, 'n_invalid': invalid,
            'metric': 'pair_family_max_t_threshold_exceedance (NOT edge-level FWER)',
            'is_edge_level_fwer': False, 'threshold_status': threshold_status}
    if thr is None:
        base.update({'n_rejected': None,
            'pair_family_exceedance_rate_unconditional': None, 'pair_family_exceedance_wilson95_unconditional': None,
            'n_rejected_possible_invalid_as_rejection': None, 'conservative_possible_rejection_rate': None,
            'conservative_possible_wilson95': None,
            'pair_family_exceedance_rate_conditional_active': None, 'pair_family_exceedance_wilson95_conditional_active': None,
            'pair_family_exceedance_rate_conditional_evaluable': None, 'pair_family_exceedance_wilson95_conditional_evaluable': None,
            'reselect_gate_pair_max_t_exceedance_rate': None, 'reselect_gate_active_rate': None,
            'definition': 'threshold_unavailable; pair-family max-T exceedance undefined; denominator is all planned MC replicates'})
        return base
    rejected = sum(1 for r in records if r.get('rejected') is True)
    possible = sum(1 for r in records if r.get('rejected') is True or (bool(r.get('active')) and not bool(r.get('evaluable'))))
    uncond = rejected/total if total else None; act_rate = active/total if total else None
    base.update({'n_rejected': rejected,
        'pair_family_exceedance_rate_unconditional': uncond,
        'pair_family_exceedance_wilson95_unconditional': _wilson(rejected, total),
        'n_rejected_possible_invalid_as_rejection': possible,
        'conservative_possible_rejection_rate': (possible/total if total else None),
        'conservative_possible_wilson95': _wilson(possible, total),
        'pair_family_exceedance_rate_conditional_active': (rejected/active if active else None),
        'pair_family_exceedance_wilson95_conditional_active': _wilson(rejected, active),
        'pair_family_exceedance_rate_conditional_evaluable': (rejected/evaluable if evaluable else None),
        'pair_family_exceedance_wilson95_conditional_evaluable': _wilson(rejected, evaluable),
        'reselect_gate_pair_max_t_exceedance_rate': uncond,
        'reselect_gate_active_rate': act_rate,
        'definition': 'exploratory exceedance relative to historical_unvalidated_reference_only v1.2 threshold; NOT calibrated error rate/FWER; pair-family max-T threshold exceedance, NOT v9 edge-level FWER; unconditional denominator = all planned MC replicates; inactive has rejected=false; active-but-invalid separate conservative possible rejection; conditional-on-active separate'})
    return base

def _synth_key(kind, f_idx, b_idx, rep, stream=0):
    return (int(SYNTH_MASTER), int(kind), int(f_idx), int(b_idx), int(rep), int(stream))

def _synth_ss(key): return np.random.SeedSequence(list(key))

def _verify_seed_grid(families, n_mc):
    seen, collisions, total = {}, [], 0
    for f_idx, _ in enumerate(families):
        for b_idx in range(len(PILOT_SEEDS)):
            for rep in range(int(n_mc)):
                for kind in (11, 12, 13):
                    k = _synth_key(kind, f_idx, b_idx, rep); total += 1
                    if k in seen: collisions.append([seen[k], list(k)])
                    else: seen[k] = list(k)
    # reserved future resampled-do stream kind=14 must be disjoint from used kinds 11-13
    used = set(seen); reserved_total, reserved_coll = 0, 0
    for f_idx, _ in enumerate(families):
        for b_idx in range(len(PILOT_SEEDS)):
            for rep in range(int(n_mc)):
                k = _synth_key(14, f_idx, b_idx, rep); reserved_total += 1
                if k in used: reserved_coll += 1
    return {'n_keys': total, 'n_unique': len(seen), 'n_collisions': len(collisions), 'collisions': collisions[:10],
            'reserved_kind14_keys': reserved_total, 'reserved_kind14_collisions': reserved_coll}

def _moments(x):
    x = np.asarray(x, float)
    if x.size < 3: return {'n': int(x.size), 'skew': None, 'excess_kurtosis': None, 'frac_above_mean': None}
    m, sd = float(x.mean()), float(x.std())
    if sd <= 1e-12: return {'n': int(x.size), 'skew': 0.0, 'excess_kurtosis': 0.0, 'frac_above_mean': None}
    z = (x-m)/sd
    return {'n': int(x.size), 'skew': float(np.mean(z**3)), 'excess_kurtosis': float(np.mean(z**4)-3.0),
            'frac_above_mean': float(np.mean(x > m))}

def _residual_block_symmetry(passive_obs, inter_obs, susp, clean, mode):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean)); P, vals = len(passive_obs), []
    for j in clean:
        ctrl = [k for k in clean if k != j]; eps = list(passive_obs) + list(inter_obs[j])
        gids = list(range(P)) + [P+j]*len(inter_obs[j])
        for ix in range(len(susp)):
            for iy in range(ix+1, len(susp)):
                X, y, eid = _design(eps, gids, susp[ix], susp[iy], j, ctrl, (1, 2))
                if X.shape[0] == 0: continue
                X0 = np.delete(X, 2, axis=1); B0 = np.linalg.pinv(X0.T @ X0)
                e0 = y - X0 @ (B0 @ (X0.T @ y)); h = np.clip(np.einsum('ij,ij->i', X0 @ B0, X0), 0.0, 0.999)
                e = e0 if mode == 'raw' else e0 / (np.sqrt(1.0-h) if mode == 'lev_sqrt' else (1.0-h))
                for g in sorted(set(int(z) for z in eid)):
                    eg = e[eid == g]
                    if eg.size > 1: vals.append(float(eg.sum()/math.sqrt(eg.size)))
    return _moments(vals)

def _true_innovation_stats(passive_win_full, inter_full):
    vals = []
    for ep in list(passive_win_full) + [inter_full[j] for j in sorted(inter_full)]:
        for key in ('z_u', 'z_x', 'z_obs'):
            z = np.asarray(ep[key], float); z = z[:, None] if z.ndim == 1 else z
            for col in range(z.shape[1]):
                zz = z[:, col]
                if zz.size > 1: vals.append(float(zz.sum()/math.sqrt(zz.size)))
    return _moments(vals)

def _lag_identity_mismatch(X, y, eid):
    bad = tot = 0
    for g in sorted(set(int(z) for z in eid)):
        idx = np.where(eid == g)[0]
        if idx.size >= 2:
            bad += int(np.sum(np.abs(X[idx[1:], 0] - y[idx[:-1]]) > 1e-8)); tot += int(idx.size - 1)
    return (bad/tot if tot else None), bad, tot

def _lag_identity_check(passive_win_obs, inter_obs, passive_win_full, inter_full, susp, clean, seed):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean)); P = len(passive_win_obs)
    G = P + max(clean) + 1 if clean else P
    signs = np.random.default_rng(int(seed)+1000003).integers(0, 2, size=G)*2 - 1
    p_reg = [_regen_passive(passive_win_full[i], signs[i]) for i in range(P)]
    do_reg_all = {j: [_regen_inter(inter_full[j], signs[P+j])] for j in clean}
    per = []; fb_t = ft_t = rb_t = rt_t = n_reg = 0
    for j in clean:
        ctrl = [k for k in clean if k != j]; eps = list(passive_win_obs)+list(inter_obs[j])
        gids = list(range(P))+[P+j]*len(inter_obs[j]); eps_r = list(p_reg)+list(do_reg_all[j])
        for ix in range(len(susp)):
            for iy in range(ix+1, len(susp)):
                a, b = susp[ix], susp[iy]; X, y, eid = _design(eps, gids, a, b, j, ctrl, (1, 2))
                if X.shape[0] == 0: continue
                n_reg += 1; X0 = np.delete(X, 2, axis=1); B0 = np.linalg.pinv(X0.T @ X0)
                yhat0 = X0 @ (B0 @ (X0.T @ y)); e0 = y - yhat0
                ystar = yhat0 + np.asarray([signs[int(g)] for g in eid], float)*e0
                ff, fb, ft = _lag_identity_mismatch(X, ystar, eid)
                Xr, yr, eidr = _design(eps_r, gids, a, b, j, ctrl, (1, 2)); rf, rb, rt = _lag_identity_mismatch(Xr, yr, eidr)
                fb_t += int(fb); ft_t += int(ft); rb_t += int(rb); rt_t += int(rt or 0)
                per.append({'j': int(j), 'a': int(a), 'b': int(b), 'n_rows': int(X.shape[0]),
                    'fixed_x_mismatch_count': int(fb), 'fixed_x_checked_pairs': int(ft), 'fixed_x_mismatch_fraction': ff,
                    'recursive_mismatch_count': int(rb), 'recursive_checked_pairs': int(rt or 0), 'recursive_mismatch_fraction': rf})
    return {'n_regressions': int(n_reg), 'n_checked_rows': int(sum(r['n_rows'] for r in per)),
        'fixed_x_mismatch_count': int(fb_t), 'fixed_x_checked_pairs': int(ft_t),
        'fixed_x_mismatch_fraction': (fb_t/ft_t if ft_t else None), 'recursive_mismatch_count': int(rb_t),
        'recursive_checked_pairs': int(rt_t), 'recursive_mismatch_fraction': (rb_t/rt_t if rt_t else None), 'per_regression': per}

def run_pilot(families, n_perm, n_recursive, n_mc, out_path):
    t0 = time.time(); n_mc = int(n_mc); grid_check = _verify_seed_grid(families, n_mc)
    if grid_check['n_collisions']: raise RuntimeError(f'synthetic MC seed grid collision: {grid_check}')
    if grid_check.get('reserved_kind14_collisions', 0): raise RuntimeError('reserved resampled-do stream kind14 collides with used keys')
    v12_thr = {}; hp = ROOT/'runs'/'ax_math_00_24_v12_calibration.json'
    if hp.exists():
        try: v12_thr = {nm: v['threshold_t'] for nm, v in json.loads(hp.read_text(encoding='utf-8')).get('by_family', {}).items()}
        except Exception: v12_thr = {}
    out = {'milestone': 'AX-MATH-00.24-R30-PILOT', 'status': 'pilot-only; NOT acceptance',
        'protocol': 'r30-pilot-v4; revised for GPT R32/R34/R35/R36; does not modify frozen v1.2',
        'threshold_status': ('historical_unvalidated_reference_only' if v12_thr else 'threshold_unavailable'),
        'v12_threshold_status_by_family': {},
        'sampling_unit_note': 'interventional episode uses S.INTER_BASE+j fixed across 8 base indices; 800 M4b/M4c records are conditional-on-these-fixed-do-trajectories passive replicates, not 800 independent random-do experiments',
        'pilot_seeds': list(PILOT_SEEDS), 'families': list(families), 'n_perm_fixed': int(n_perm),
        'n_recursive': int(n_recursive), 'n_mc': n_mc, 'synth_master': int(SYNTH_MASTER),
        'synth_seed_scheme': 'SeedSequence([master,kind,family_idx,base_idx,rep,stream]); kind=11 shared M4a/M4b, kind=12 M4c gate, kind=13 M4c test; kind=14 reserved for future resampled-do stream',
        'seed_grid_check': grid_check, 'seed_manifest': [],
        'metric_naming': {'rejection_metric': 'pair_family_max_t_threshold_exceedance', 'is_edge_level_fwer': False,
            'not_claimed': ['v9 full-pipeline edge-level FWER', 'all-lag2 FWER', 'unconditional random-do inference'],
            'detail': 'rejected per replicate means pair-diff max|t| > historical v1.2 threshold; no final selected-source pair-channel edge false-edge indicator is computed; pair-only; do episodes fixed'},
        'conditional_scope': {'M4a': 'conditional on active base gate and its selected M; fixed do',
            'M4b': 'conditional_on_fixed_do; M reselected every replicate', 'M4c': 'conditional_on_fixed_do; independent passive gate/test split'},
        'mc_plan_rule': 'M4b/M4c run for every base_idx x replicate regardless of base gate active; M4a only active base gate; count mismatch is pipeline error (fail closed)',
        'pair_channel_scope': 'pair-diff max|t| only; per-rep lag2_edges saved for audit; does NOT claim all-lag2 coverage/FWER',
        'q99_caution': 'nominal 800 MC reps/family (8 base x 100; fixed M only active base); q99 unstable; do not decide on single q99',
        'm3_scope': 'oracle conditional randomization diagnostic: fixed hist/u0/do schedule, block sign-flip of joint non-do Gaussian innovations; not unconditional general theorem',
        'v12_historical_thresholds_reference_only': v12_thr, 'by_family': {}}
    seen_keys = set()
    def make_seed(kind, f_idx, b_idx, rep, methods):
        key = _synth_key(kind, f_idx, b_idx, rep)
        if key in seen_keys: raise RuntimeError(f'duplicate synthetic seed key used: {key}')
        seen_keys.add(key); out['seed_manifest'].append({'key': list(key), 'methods': list(methods)})
        return key, _synth_ss(key)
    keys = ('observed_Tmax', 'fixed_x_raw', 'fixed_x_lev_sqrt', 'fixed_x_lev_hc3', 'recursive_oracle',
            'mc_fixed_M', 'mc_reselect_gate_pair_max_t', 'mc_gate_split')
    rejection_event_name = 'pair_family_max_t_exceeds_v12_reference_threshold'
    for f_idx, name in enumerate(families):
        sp = nf.SPECS[name]; D, m, h, so = int(sp['D']), int(sp['m']), float(sp['h']), float(sp['sigma_obs'])
        thr = v12_thr.get(name)
        thr_status = ('historical_unvalidated_reference_only' if isinstance(thr, (int, float)) else 'threshold_unavailable')
        out['v12_threshold_status_by_family'][name] = thr_status
        fam = {'D': D, 'm': m, 'h': h, 'sigma_obs': so, 'threshold_status': thr_status, 'by_seed': {}, 'n_base_seeds_total': len(PILOT_SEEDS), 'n_base_seeds_active': 0}
        fam_mc_records = {'mc_fixed_M': [], 'mc_reselect_gate_pair_max_t': [], 'mc_gate_split': []}; acc = {k: [] for k in keys}
        fam_mc_counts = {k: {'n_planned': 0, 'n_executed': 0, 'n_skipped': 0} for k in fam_mc_records}
        for b_idx, seed in enumerate(PILOT_SEEDS):
            passive_full = _sample_passive_innov(D, m, h, so, S.N_WINDOW+S.N_EXTRA, S.T_EP, seed)
            p_obs24 = [e['obs'] for e in passive_full]
            inter_full = {j: _sample_inter_innov(D, m, h, so, j, S.T_EP, S.INTER_BASE+j) for j in range(D)}
            inter_obs = {j: [inter_full[j]['obs']] for j in range(D)}
            ref_p = nf.sample_passive(D, m, h, so, 0, S.N_WINDOW+S.N_EXTRA, S.T_EP, seed=seed)
            eq_p_list = [float(np.max(np.abs(p_obs24[k]-ref_p[k]))) for k in range(len(p_obs24))]
            eq_p = max(eq_p_list) if eq_p_list else 0.0; eq_i_node = {}
            for j in range(D):
                ref_i, _ = nf.sample_interventional(D, m, h, so, 0, j, S.T_EP, seed=S.INTER_BASE+j)
                eq_i_node[str(j)] = float(np.max(np.abs(inter_obs[j][0]-ref_i)))
            eq_i = max(eq_i_node.values()) if eq_i_node else 0.0
            gate = _run_gate(name, p_obs24, inter_obs)
            active = bool(gate['active'])
            rec = {'base_seed': seed, 'gate': gate, 'sign_seed': seed+7,
                'generator_equiv_max_abs': {'passive': eq_p, 'passive_per_ep': eq_p_list, 'passive_n_eps_checked': len(eq_p_list),
                    'interventional': eq_i, 'interventional_per_node': eq_i_node, 'interventional_n_nodes_checked': len(eq_i_node)}}
            fam['by_seed'][str(seed)] = rec
            susp, clean = (gate['susp'], gate['clean']) if active else ([], [])
            if active:
                fam['n_base_seeds_active'] += 1
                p_win_f, p_win_o = passive_full[:S.N_WINDOW], p_obs24[:S.N_WINDOW]
                obs_t = _mask_max_t(p_win_o, inter_obs, susp, clean); rec['observed_Tmax'] = obs_t
                rec['observed_Tmax_exceed_v12_thr'] = (obs_t > thr if (thr is not None and obs_t is not None and math.isfinite(float(obs_t))) else None)
                acc['observed_Tmax'].append(obs_t)
                T_raw = restricted_perm_max_abs_t(p_win_o, inter_obs, susp, clean, lags=(1, 2), n_perm=int(n_perm), seed=seed+7)
                rec['fixed_x_raw'] = _qsum(T_raw); rec['fixed_x_raw_exceed_v12_thr'] = _exceed(T_raw, thr); acc['fixed_x_raw'].extend(T_raw)
                for mode, key in (('lev_sqrt', 'fixed_x_lev_sqrt'), ('lev_hc3', 'fixed_x_lev_hc3')):
                    T = _fixed_x_perm_leverage(p_win_o, inter_obs, susp, clean, int(n_perm), seed+7, mode)
                    rec[key] = _qsum(T); rec[key+'_exceed_v12_thr'] = _exceed(T, thr); acc[key].extend(T)
                T_rec = _recursive_signflip(p_win_f, inter_full, susp, clean, int(n_recursive), seed+7)
                rec['recursive_oracle'] = _qsum(T_rec); rec['recursive_oracle_exceed_v12_thr'] = _exceed(T_rec, thr); acc['recursive_oracle'].extend(T_rec)
                rec['residual_block_symmetry'] = {'raw': _residual_block_symmetry(p_win_o, inter_obs, susp, clean, 'raw'),
                    'lev_sqrt': _residual_block_symmetry(p_win_o, inter_obs, susp, clean, 'lev_sqrt'),
                    'lev_hc3': _residual_block_symmetry(p_win_o, inter_obs, susp, clean, 'lev_hc3'),
                    'true_innovation': _true_innovation_stats(p_win_f, inter_full)}
                rec['lag_identity'] = _lag_identity_check(p_win_o, inter_obs, p_win_f, inter_full, susp, clean, seed)
            # M4a/M4b/M4c: M4b/M4c ALWAYS run for all base_idx x n_mc even if base gate inactive
            mf, mfull, msplit = [], [], []
            for rep in range(n_mc):
                methods11 = ['mc_reselect_gate_pair_max_t'] + (['mc_fixed_M'] if active else [])
                k11, ss11 = make_seed(11, f_idx, b_idx, rep, methods11)
                eps = [e['obs'] for e in _sample_passive_innov(D, m, h, so, S.N_WINDOW+S.N_EXTRA, S.T_EP, ss11)]
                if active:
                    tf = _mask_max_t(eps[:S.N_WINDOW], inter_obs, susp, clean); ok = bool(tf is not None and math.isfinite(float(tf)))
                    rej = (bool(ok and float(tf) > float(thr)) if thr is not None else None)
                    mf.append({'replicate': int(rep), 'seed_key': list(k11), 'active': True, 'evaluable': ok,
                        'Tmax': (float(tf) if ok else None), 'rejected': rej, 'm_susp': len(susp),
                        'target_scope': 'conditional_on_active_base_M_and_fixed_do', 'method_condition': 'fixed_M_from_active_base_gate',
                        'rejection_event': (rejection_event_name if rej is not None else None)})
                    if ok: acc['mc_fixed_M'].append(float(tf))
                gf = _run_gate(name, eps, inter_obs); fok = False; ft = None; frej = False if thr is not None else None
                if gf['active']:
                    tv = _mask_max_t(eps[:S.N_WINDOW], inter_obs, gf['susp'], gf['clean'])
                    fok = bool(tv is not None and math.isfinite(float(tv))); ft = float(tv) if fok else None
                    frej = (bool(fok and ft > float(thr)) if thr is not None else None)
                mfull.append({'replicate': int(rep), 'seed_key': list(k11), 'gate_active': bool(gf['active']),
                    'active': bool(gf['active']), 'evaluable': fok, 'Tmax': ft, 'rejected': frej, 'm_susp': gf['m_susp'],
                    'lag2_edges': gf.get('lag2_edges', []), 'target_scope': 'conditional_on_fixed_do',
                    'method_condition': 'reselect_M_per_replicate', 'rejection_event': (rejection_event_name if frej is not None else None),
                    'invalid_reason': (None if (not gf['active'] or fok) else 'nonfinite_Tmax_or_regression_invalid')})
                if fok: acc['mc_reselect_gate_pair_max_t'].append(ft)
                k12, ss12 = make_seed(12, f_idx, b_idx, rep, ['mc_gate_split:gate'])
                eps_g = [e['obs'] for e in _sample_passive_innov(D, m, h, so, S.N_WINDOW+S.N_EXTRA, S.T_EP, ss12)]
                gg = _run_gate(name, eps_g, inter_obs); sok = False; st = None; srej = False if thr is not None else None; tk = None
                if gg['active']:
                    k13, ss13 = make_seed(13, f_idx, b_idx, rep, ['mc_gate_split:test']); tk = list(k13)
                    eps_t = [e['obs'] for e in _sample_passive_innov(D, m, h, so, S.N_WINDOW, S.T_EP, ss13)]
                    tv = _mask_max_t(eps_t, inter_obs, gg['susp'], gg['clean'])
                    sok = bool(tv is not None and math.isfinite(float(tv))); st = float(tv) if sok else None
                    srej = (bool(sok and st > float(thr)) if thr is not None else None)
                msplit.append({'replicate': int(rep), 'gate_seed_key': list(k12), 'test_seed_key': tk,
                    'gate_active': bool(gg['active']), 'active': bool(gg['active']), 'evaluable': sok,
                    'Tmax': st, 'rejected': srej, 'm_susp': gg['m_susp'], 'lag2_edges': gg.get('lag2_edges', []),
                    'target_scope': 'conditional_on_fixed_do', 'method_condition': 'independent_passive_gate_test_split',
                    'rejection_event': (rejection_event_name if srej is not None else None),
                    'invalid_reason': (None if (not gg['active'] or sok) else 'nonfinite_Tmax_or_regression_invalid')})
                if sok: acc['mc_gate_split'].append(st)
            expected_mf = n_mc if active else 0
            if len(mf) != expected_mf or len(mfull) != n_mc or len(msplit) != n_mc:
                raise RuntimeError(f'mc plan/executed mismatch {name} seed={seed}: mf={len(mf)}/{expected_mf} mfull={len(mfull)}/{n_mc} msplit={len(msplit)}/{n_mc}')
            rec['mc_fixed_M_records'] = mf; rec['mc_reselect_gate_pair_max_t_records'] = mfull; rec['mc_gate_split_records'] = msplit
            rec['mc_counts'] = {
                'mc_fixed_M': {'n_planned': expected_mf, 'n_executed': len(mf), 'n_skipped': 0, 'target_scope': 'conditional_on_active_base_M_and_fixed_do'},
                'mc_reselect_gate_pair_max_t': {'n_planned': n_mc, 'n_executed': len(mfull), 'n_skipped': 0, 'target_scope': 'conditional_on_fixed_do'},
                'mc_gate_split': {'n_planned': n_mc, 'n_executed': len(msplit), 'n_skipped': 0, 'target_scope': 'conditional_on_fixed_do'},
                'base_gate_active': active, 'base_gate_inactive_skipped_m4a_mc': (0 if active else n_mc)}
            for rk, recs in (('mc_fixed_M', mf), ('mc_reselect_gate_pair_max_t', mfull), ('mc_gate_split', msplit)):
                vals = [r['Tmax'] for r in recs if r['evaluable']]
                rec[rk] = _qsum(vals); rec[rk+'_exceed_v12_thr'] = _exceed(vals, thr)
                rec[rk+'_rates'] = _reject_summary(recs, thr, thr_status); fam_mc_records[rk].extend(recs)
                fam_mc_counts[rk]['n_planned'] += int(rec['mc_counts'][rk]['n_planned'])
                fam_mc_counts[rk]['n_executed'] += int(rec['mc_counts'][rk]['n_executed'])
                fam_mc_counts[rk]['n_skipped'] += int(rec['mc_counts'][rk]['n_skipped'])
            rec['mc_active_rate'] = {'fixed_M': 1.0, 'reselect_gate_pair_max_t': float(np.mean([r['active'] for r in mfull])),
                                     'gate_split': float(np.mean([r['active'] for r in msplit]))}
            fu = rec['mc_reselect_gate_pair_max_t_rates']['reselect_gate_pair_max_t_exceedance_rate']; fa = rec['mc_reselect_gate_pair_max_t_rates']['reselect_gate_active_rate']
            if active:
                obs_v = rec['observed_Tmax']; raw_q95 = rec['fixed_x_raw']['q95']; rec_q95 = rec['recursive_oracle']['q95']
                print(f'[pilot] {name} seed={seed} Tobs={obs_v:.3f} raw_q95={raw_q95} rec_q95={rec_q95} reselect_exceed={fu} reselect_active={fa}')
            else:
                print(f'[pilot] {name} seed={seed} base_gate=inactive (M0-M3/M4a skipped; M4b/M4c executed) reselect_exceed={fu} reselect_active={fa}')
        fam['n_base_M_eligible'] = fam['n_base_seeds_active']; fam['n_base_M_ineligible'] = len(PILOT_SEEDS) - fam['n_base_seeds_active']
        fam['mc_counts'] = {
            'mc_fixed_M': {**fam_mc_counts['mc_fixed_M'], 'n_base_M_eligible': fam['n_base_M_eligible'], 'n_base_M_ineligible': fam['n_base_M_ineligible'], 'target_scope': 'conditional_on_active_base_M_and_fixed_do'},
            'mc_reselect_gate_pair_max_t': {**fam_mc_counts['mc_reselect_gate_pair_max_t'], 'target_scope': 'conditional_on_fixed_do; M reselected every replicate'},
            'mc_gate_split': {**fam_mc_counts['mc_gate_split'], 'target_scope': 'conditional_on_fixed_do; independent passive gate/test split'}}
        if fam['mc_counts']['mc_reselect_gate_pair_max_t']['n_planned'] != len(PILOT_SEEDS)*n_mc or fam['mc_counts']['mc_reselect_gate_pair_max_t']['n_executed'] != len(PILOT_SEEDS)*n_mc:
            mm = fam['mc_counts']['mc_reselect_gate_pair_max_t']
            raise RuntimeError(f'M4b plan/executed mismatch in {name}: {mm}')
        if fam['mc_counts']['mc_gate_split']['n_executed'] != len(PILOT_SEEDS)*n_mc:
            mm = fam['mc_counts']['mc_gate_split']
            raise RuntimeError(f'M4c plan/executed mismatch in {name}: {mm}')
        if fam['mc_counts']['mc_fixed_M']['n_executed'] != fam['n_base_M_eligible']*n_mc:
            mm = fam['mc_counts']['mc_fixed_M']
            raise RuntimeError(f'M4a plan/executed mismatch in {name}: {mm}')
        for rk in fam_mc_records:
            if len(fam_mc_records[rk]) != fam['mc_counts'][rk]['n_executed']:
                raise RuntimeError(f'record count mismatch {rk} in {name}')
        fam['summary'] = {k: _qsum(acc[k]) for k in keys}
        for k in keys:
            if thr is not None: fam['summary'][k]['exceed_v12_thr'] = _exceed(acc[k], thr)
        fam['mc_family_reject_summary'] = {k: _reject_summary(v, thr, thr_status) for k, v in fam_mc_records.items()}
        fam['mc_family_exceedance_summary'] = fam['mc_family_reject_summary']
        out['by_family'][name] = fam
    out['mc_plan_assertions'] = {'all_passed': True, 'rule': 'M4b/M4c records == len(PILOT_SEEDS)*n_mc every family; M4a records == n_base_M_eligible*n_mc'}
    out['seconds'] = round(time.time()-t0, 2); outp = Path(out_path); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    sec = out['seconds']
    print(f'saved {outp} ({sec}s)'); return out

def dry_run(families, n_perm, n_recursive, n_mc):
    grid = _verify_seed_grid(families, n_mc)
    hp = ROOT/'runs'/'ax_math_00_24_v12_calibration.json'
    thr_present = hp.exists() and bool(json.loads(hp.read_text(encoding='utf-8')).get('by_family', {})) if hp.exists() else False
    dry_thr_status = ('historical_unvalidated_reference_only' if thr_present else 'threshold_unavailable')
    print(json.dumps({'mode': 'dry-run (no DGP sampled; no pilot/formal seed executed)',
        'script': 'experiments/ax_math_00_24_r30_pilot_v2.py',
        'status': 'draft revised for GPT R32/R34/R35/R36; requires GPT approval before --run-pilot',
        'pilot_seeds': list(PILOT_SEEDS), 'families': list(families),
        'methods': ['M0 observed', 'M1 fixed-X raw', 'M2 fixed-X lev_sqrt/lev_hc3', 'M3 oracle recursive sign-flip rebuilding X',
                    'M4a MC fixed M (active-base only; conditional)', 'M4b MC reselect M each rep (conditional_on_fixed_do; pair-family max-T exceedance, NOT edge FWER)', 'M4c MC independent gate/test split (conditional_on_fixed_do)', 'M5 DGP equivalence + all-regression lag identity'],
        'n_perm_fixed': int(n_perm), 'n_recursive': int(n_recursive), 'n_mc': int(n_mc),
        'synth_seed_scheme': 'SeedSequence([master,kind,f_idx,b_idx,rep,stream]); no integer offset collision',
        'seed_grid_check': grid,
        'threshold_status': dry_thr_status,
        'threshold_note': 'exceedance rates vs historical v1.2 threshold are exploratory only; NOT calibrated error rate/FWER; threshold_unavailable if file/family missing',
        'pair_family_exceedance_definition': 'pair-family max-T > historical_unvalidated_reference_only v1.2 threshold; NOT edge-level FWER; denominator = all planned MC replicates; inactive rejected=false; active-invalid separately conservative; conditional-on-active separate',
        'sampling_unit_note': 'interventional episode uses S.INTER_BASE+j fixed across 8 base indices; 800 M4b/M4c records are conditional-on-these-fixed-do-trajectories passive replicates, not 800 independent random-do experiments',
        'mc_plan_rule': 'M4b/M4c run for every base_idx x n_mc even if base gate inactive; M4a only active base gate; fail closed on count mismatch',
        'pair_channel_scope': 'pilot studies pair-diff max|t| only; does not claim all-lag2 coverage',
        'q99_caution': 'nominal 800 MC replicates/family (M4a only active base); q99 unstable; do not decide on single q99',
        'forbidden_seed_check': {'pilot_overlap': sorted(set(PILOT_SEEDS) & FORBIDDEN), 'n_forbidden_declared': len(FORBIDDEN)}},
        ensure_ascii=False, indent=2)); return 0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run-pilot', action='store_true'); ap.add_argument('--approve-r30-pilot', action='store_true')
    ap.add_argument('--families', default='all'); ap.add_argument('--n-perm', type=int, default=2000)
    ap.add_argument('--n-recursive', type=int, default=500); ap.add_argument('--n-mc', type=int, default=100)
    ap.add_argument('--out', default=str(ROOT/'runs'/'ax_math_00_24_r30_pilot.json')); a = ap.parse_args()
    fams = ALL_FAMS if a.families == 'all' else [x.strip() for x in a.families.split(',') if x.strip()]
    bad = [f for f in fams if f not in ALL_FAMS]
    if bad: raise SystemExit(f'unknown families: {bad}')
    if a.run_pilot:
        if not a.approve_r30_pilot: raise SystemExit('refuse: --run-pilot requires --approve-r30-pilot')
        if set(PILOT_SEEDS) & FORBIDDEN: raise SystemExit('refuse: pilot seed overlaps formal seeds')
        run_pilot(fams, a.n_perm, a.n_recursive, a.n_mc, a.out); return 0
    return dry_run(fams, a.n_perm, a.n_recursive, a.n_mc)

if __name__ == '__main__':
    raise SystemExit(main())