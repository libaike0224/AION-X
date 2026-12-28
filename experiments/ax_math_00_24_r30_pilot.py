#!/usr/bin/env python3
"""AX-MATH-00.24 R30 root-cause pilot (draft; default DRY-RUN only).

仅用于 GPT R30 的最小机制判别实验，不用于验收，不写正式阈值。
默认不采样随机数；只有同时传 `--run-pilot --approve-r30-pilot` 才允许使用
明确标注的 synthetic/pilot 种子 `810001+100*i, i=0..7`。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_24_statcal as S  # noqa: E402
from aionx.envs import null_families as nf  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import AUDIT_T  # noqa: E402
from aionx.primitives.adaptive_budget_v9 import (  # noqa: E402
    adapt_triggered_adaptive_v9,
    pair_diff_lag_t,
)
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.primitives.pair_diff_se import _design  # noqa: E402
from aionx.primitives.pair_diff_se_v12 import restricted_perm_max_abs_t  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402

PILOT_SEEDS = tuple(810001 + 100 * i for i in range(8))
ALL_FAMS = list(nf.SPECS.keys())
FORBIDDEN = set()
for _base, _n, _step in ((400001, 40, 100), (440001, 12, 100), (500001, 40, 100),
                         (530001, 40, 100), (560001, 20, 100), (560001, 20, 1000)):
    FORBIDDEN.update(_base + _step * i for i in range(_n))
FORBIDDEN.update(range(700001, 740002))
FORBIDDEN.update(range(999011, 999021))


def _sample_passive_innov(D, m, h, so, n_ep, length, seed):
    mats = nf.phase_matrices(D, 0)
    lam = nf._loadings_phase(D, m, h, 0)
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(int(n_ep)):
        n_total = nf.BURN_IN + length + 1
        hist = np.zeros((n_total, D))
        init = rng.normal(0.0, 0.5, (2, D))
        hist[:2] = init
        u0 = float(rng.normal(0.0, 1.0))
        u = u0
        z_u, z_x = [], []
        for t in range(2, n_total):
            du = float(rng.normal(0.0, 1.0))
            dx = rng.normal(size=D)
            z_u.append(du)
            z_x.append(dx)
            u = nf.A_LATENT * u + du
            hist[t] = lam * u + nf.BASE_NOISE * dx + mats[0] @ hist[t - 1] + mats[1] @ hist[t - 2]
        z_obs = rng.normal(size=(length + 1, D))
        seg = hist[nf.BURN_IN:nf.BURN_IN + length + 1]
        out.append({"obs": seg + float(so) * z_obs, "init": init, "u0": u0,
                    "z_u": np.asarray(z_u), "z_x": np.asarray(z_x), "z_obs": z_obs,
                    "mats": mats, "lam": lam, "sigma_obs": float(so),
                    "D": int(D), "length": int(length)})
    return out


def _sample_inter_innov(D, m, h, so, node, length, seed):
    mats = nf.phase_matrices(D, 0)
    lam = nf._loadings_phase(D, m, h, 0)
    rng = np.random.default_rng(int(seed))
    s = rng.choice([-nf.DO_VALUE, nf.DO_VALUE], size=length + 1)
    n = length + 1
    hist = np.zeros((n + 2, D))
    init = rng.normal(0.0, 0.5, (2, D))
    hist[:2] = init
    u0 = float(rng.normal(0.0, 1.0))
    u = u0
    z_u, z_x, z_obs = [], [], []
    ep = np.zeros((n, D))
    for idx in range(n):
        t = 2 + idx
        du = float(rng.normal(0.0, 1.0))
        dx = rng.normal(size=D)
        dobs = rng.normal(size=D)
        z_u.append(du); z_x.append(dx); z_obs.append(dobs)
        u = nf.A_LATENT * u + du
        x = lam * u + nf.BASE_NOISE * dx + mats[0] @ hist[t - 1] + mats[1] @ hist[t - 2]
        x[int(node)] = s[idx]
        hist[t] = x
        ep[idx] = hist[t] + float(so) * dobs
        ep[idx, int(node)] = s[idx]
    return {"obs": ep, "node": int(node), "s": s, "init": init, "u0": u0,
            "z_u": np.asarray(z_u), "z_x": np.asarray(z_x), "z_obs": np.asarray(z_obs),
            "mats": mats, "lam": lam, "sigma_obs": float(so), "D": int(D), "length": int(length)}


def _regen_passive(ep, sign):
    D, n_total, sign = ep["D"], ep["length"] + 1 + nf.BURN_IN, float(sign)
    hist = np.zeros((n_total, D))
    hist[:2] = ep["init"]
    u = ep["u0"]
    for idx, t in enumerate(range(2, n_total)):
        du, dx = sign * ep["z_u"][idx], sign * ep["z_x"][idx]
        u = nf.A_LATENT * u + du
        hist[t] = (ep["lam"] * u + nf.BASE_NOISE * dx
                   + ep["mats"][0] @ hist[t - 1] + ep["mats"][1] @ hist[t - 2])
    seg = hist[nf.BURN_IN:nf.BURN_IN + ep["length"] + 1]
    return seg + ep["sigma_obs"] * (sign * ep["z_obs"])


def _regen_inter(ep, sign):
    D, n, sign, node = ep["D"], ep["length"] + 1, float(sign), ep["node"]
    hist = np.zeros((n + 2, D))
    hist[:2] = ep["init"]
    u = ep["u0"]
    out = np.zeros((n, D))
    for idx in range(n):
        t = 2 + idx
        du, dx, dobs = sign * ep["z_u"][idx], sign * ep["z_x"][idx], sign * ep["z_obs"][idx]
        u = nf.A_LATENT * u + du
        x = ep["lam"] * u + nf.BASE_NOISE * dx + ep["mats"][0] @ hist[t - 1] + ep["mats"][1] @ hist[t - 2]
        x[node] = ep["s"][idx]
        hist[t] = x
        out[idx] = hist[t] + ep["sigma_obs"] * dobs
        out[idx, node] = ep["s"][idx]
    return out


def _mask_max_t(passive_eps, inter_obs, susp, clean, lags=(1, 2)):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean))
    if len(susp) < 2 or not clean:
        return float("nan")
    best = float("nan")
    for j in clean:
        ctrl = [k for k in clean if k != j]
        eps = list(passive_eps) + list(inter_obs[j])
        for ix in range(len(susp)):
            for iy in range(ix + 1, len(susp)):
                out = pair_diff_lag_t(eps, susp[ix], susp[iy], j, ctrl, lags=lags)
                if out is not None:
                    tv = abs(float(out[1]))
                    best = tv if not math.isfinite(best) else max(best, tv)
    return best


def _fixed_x_perm_leverage(passive_eps, do_eps, susp, clean, n_perm, seed, mode):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean))
    P = len(passive_eps)
    G = P + max(clean) + 1 if clean else P
    regs = []
    for j in clean:
        ctrl = [k for k in clean if k != j]
        eps = list(passive_eps) + list(do_eps[j])
        gids = list(range(P)) + [P + j] * len(do_eps[j])
        for ix in range(len(susp)):
            for iy in range(ix + 1, len(susp)):
                X, y, eid = _design(eps, gids, susp[ix], susp[iy], j, ctrl, (1, 2))
                if X.shape[0] == 0:
                    continue
                n, p = X.shape
                if n < p + 8:
                    continue
                X0 = np.delete(X, 2, axis=1)
                B0 = np.linalg.pinv(X0.T @ X0)
                yhat0 = X0 @ (B0 @ (X0.T @ y))
                e0 = y - yhat0
                h = np.clip(np.einsum("ij,ij->i", X0 @ B0, X0), 0.0, 0.999)
                e = e0 / (np.sqrt(1.0 - h) if mode == "lev_sqrt" else (1.0 - h))
                A = X.T @ X
                per = []
                for g in sorted(set(int(z) for z in eid)):
                    idx = eid == g
                    per.append((int(g), X[idx].T @ yhat0[idx], X[idx].T @ e[idx],
                                float(yhat0[idx] @ yhat0[idx]), float(yhat0[idx] @ e[idx]),
                                float(e[idx] @ e[idx])))
                regs.append((np.linalg.pinv(A), n, p, per))
    if not regs:
        return np.zeros(0)
    rng = np.random.default_rng(int(seed))
    Ss = (rng.integers(0, 2, size=(G, int(n_perm))) * 2 - 1).astype(float)
    Tmax = np.zeros(int(n_perm))
    for Ainv, n, p, per in regs:
        bstar = np.zeros((p, int(n_perm)))
        yy = np.zeros(int(n_perm))
        for g, Xtyh, Xe, yh2, ye, e2 in per:
            s = Ss[g, :]
            bstar += Xtyh[:, None] + Xe[:, None] * s[None, :]
            yy += yh2 + e2 + 2.0 * ye * s
        beta = Ainv @ bstar
        rss = np.maximum(yy - np.sum(beta * bstar, axis=0), 1e-12)
        sig2 = rss / max(n - p, 1)
        se = np.sqrt(np.maximum(sig2 * float(Ainv[2, 2]), 1e-24))
        Tmax = np.maximum(Tmax, np.abs(beta[2] / se))
    return Tmax


def _recursive_signflip(passive_win_full, inter_full, susp, clean, n_perm, seed):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean))
    P = len(passive_win_full)
    G = P + max(clean) + 1 if clean else P
    rng = np.random.default_rng(int(seed))
    Ss = (rng.integers(0, 2, size=(G, int(n_perm))) * 2 - 1).astype(float)
    vals = []
    for b in range(int(n_perm)):
        p_eps = [_regen_passive(passive_win_full[i], Ss[i, b]) for i in range(P)]
        do_eps = {j: [_regen_inter(inter_full[j], Ss[P + j, b])] for j in clean}
        vals.append(_mask_max_t(p_eps, do_eps, susp, clean))
    return np.asarray(vals, float)


def _run_gate(name, eps24, inter_obs):
    D = int(nf.SPECS[name]["D"])
    res = adapt_triggered_adaptive_v9(
        None, eps24[:S.N_WINDOW], eps24[S.N_WINDOW:], inter_obs, obs_dim=D, lags=(1, 2),
        ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
        audit_threshold=AUDIT_THRESHOLD, audit_t=float(AUDIT_T), budget=S.B0,
        ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP, prune_delta=PRUNE_DELTA)
    s = np.asarray(res["s"], float)
    susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
    clean = [k for k in range(D) if k not in susp]
    return {"active": bool(res["audit"]) and len(susp) >= 2 and int(res.get("n_pair_tests", 0)) > 0,
            "susp": susp, "clean": clean, "audit": bool(res["audit"]),
            "m_susp": len(susp), "n_pair_tests": int(res.get("n_pair_tests", 0))}


def _qsum(arr):
    vals = np.asarray([float(x) for x in arr if x is not None and math.isfinite(float(x))], float)
    if vals.size == 0:
        return {"n": 0, "q50": None, "q90": None, "q95": None, "q99": None, "max": None}
    return {"n": int(vals.size), "q50": float(np.quantile(vals, .5)),
            "q90": float(np.quantile(vals, .9)), "q95": float(np.quantile(vals, .95)),
            "q99": float(np.quantile(vals, .99)), "max": float(vals.max())}


def _exceed(arr, thr):
    vals = [float(x) for x in arr if x is not None and math.isfinite(float(x))]
    return None if (not vals or thr is None) else float(np.mean(np.asarray(vals) > float(thr)))


def _synth_seed(kind, f_idx, b_idx, rep, extra=0):
    """Pilot-only synthetic MC seed range; disjoint from formal seeds."""
    return int(1_000_000 + 100_000 * kind + 10_000 * f_idx + 100 * b_idx + 20 * rep + extra)


def _moments(x):
    x = np.asarray(x, float)
    if x.size < 3:
        return {"n": int(x.size), "skew": None, "excess_kurtosis": None, "frac_above_mean": None}
    m, sd = float(x.mean()), float(x.std())
    if sd <= 1e-12:
        return {"n": int(x.size), "skew": 0.0, "excess_kurtosis": 0.0, "frac_above_mean": None}
    z = (x - m) / sd
    return {"n": int(x.size), "skew": float(np.mean(z ** 3)),
            "excess_kurtosis": float(np.mean(z ** 4) - 3.0),
            "frac_above_mean": float(np.mean(x > m))}


def _residual_block_symmetry(passive_obs, inter_obs, susp, clean, mode):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean))
    P, vals = len(passive_obs), []
    for j in clean:
        ctrl = [k for k in clean if k != j]
        eps = list(passive_obs) + list(inter_obs[j])
        gids = list(range(P)) + [P + j] * len(inter_obs[j])
        for ix in range(len(susp)):
            for iy in range(ix + 1, len(susp)):
                X, y, eid = _design(eps, gids, susp[ix], susp[iy], j, ctrl, (1, 2))
                if X.shape[0] == 0:
                    continue
                X0 = np.delete(X, 2, axis=1)
                B0 = np.linalg.pinv(X0.T @ X0)
                e0 = y - X0 @ (B0 @ (X0.T @ y))
                h = np.clip(np.einsum("ij,ij->i", X0 @ B0, X0), 0.0, 0.999)
                e = e0 if mode == "raw" else e0 / (np.sqrt(1.0 - h) if mode == "lev_sqrt" else (1.0 - h))
                for g in sorted(set(int(z) for z in eid)):
                    eg = e[eid == g]
                    if eg.size > 1:
                        vals.append(float(eg.sum() / math.sqrt(eg.size)))
    return _moments(vals)


def _true_innovation_stats(passive_win_full, inter_full):
    vals = []
    for ep in list(passive_win_full) + [inter_full[j] for j in sorted(inter_full)]:
        for key in ("z_u", "z_x", "z_obs"):
            z = np.asarray(ep[key], float)
            z = z[:, None] if z.ndim == 1 else z
            for col in range(z.shape[1]):
                zz = z[:, col]
                if zz.size > 1:
                    vals.append(float(zz.sum() / math.sqrt(zz.size)))
    return _moments(vals)


def _lag_identity_mismatch(X, y, eid):
    bad = tot = 0
    for g in sorted(set(int(z) for z in eid)):
        idx = np.where(eid == g)[0]
        if idx.size >= 2:
            bad += int(np.sum(np.abs(X[idx[1:], 0] - y[idx[:-1]]) > 1e-8))
            tot += int(idx.size - 1)
    return (bad / tot if tot else None), bad, tot


def _lag_identity_check(passive_win_obs, inter_obs, passive_win_full, inter_full, susp, clean, seed):
    susp, clean = sorted(map(int, susp)), sorted(map(int, clean))
    j, a, b = clean[0], susp[0], susp[1]
    ctrl = [k for k in clean if k != j]
    P = len(passive_win_obs)
    eps = list(passive_win_obs) + list(inter_obs[j])
    gids = list(range(P)) + [P + j] * len(inter_obs[j])
    X, y, eid = _design(eps, gids, a, b, j, ctrl, (1, 2))
    if X.shape[0] == 0:
        return {"n_rows": 0, "fixed_x_mismatch_fraction": None, "recursive_mismatch_fraction": None}
    X0 = np.delete(X, 2, axis=1)
    B0 = np.linalg.pinv(X0.T @ X0)
    yhat0 = X0 @ (B0 @ (X0.T @ y))
    e0 = y - yhat0
    G = P + max(clean) + 1
    signs = np.random.default_rng(int(seed) + 1000003).integers(0, 2, size=G) * 2 - 1
    ystar = yhat0 + np.asarray([signs[int(g)] for g in eid], float) * e0
    fixed_frac, fixed_bad, checked = _lag_identity_mismatch(X, ystar, eid)
    p_reg = [_regen_passive(passive_win_full[i], signs[i]) for i in range(P)]
    do_reg = [_regen_inter(inter_full[j], signs[P + j])]
    Xr, yr, eidr = _design(list(p_reg) + do_reg, gids, a, b, j, ctrl, (1, 2))
    rec_frac, rec_bad, _ = _lag_identity_mismatch(Xr, yr, eidr)
    return {"n_rows": int(X.shape[0]), "fixed_x_mismatch_fraction": fixed_frac,
            "fixed_x_mismatch_count": fixed_bad, "recursive_mismatch_fraction": rec_frac,
            "recursive_mismatch_count": rec_bad, "checked_lag_pairs": checked}


def run_pilot(families, n_perm, n_recursive, n_mc, out_path):
    t0 = time.time()
    v12_thr = {}
    hp = ROOT / "runs" / "ax_math_00_24_v12_calibration.json"
    if hp.exists():
        try:
            v12_thr = {nm: v["threshold_t"] for nm, v in
                       json.loads(hp.read_text(encoding="utf-8")).get("by_family", {}).items()}
        except Exception:
            v12_thr = {}
    out = {"milestone": "AX-MATH-00.24-R30-PILOT", "status": "pilot-only; NOT acceptance",
           "protocol": "r30-pilot-draft; does not modify frozen v1.2",
           "pilot_seeds": list(PILOT_SEEDS), "families": list(families),
           "n_perm_fixed": int(n_perm), "n_recursive": int(n_recursive), "n_mc": int(n_mc),
           "v12_historical_thresholds_reference_only": v12_thr, "by_family": {}}
    keys = ("observed_Tmax", "fixed_x_raw", "fixed_x_lev_sqrt", "fixed_x_lev_hc3",
            "recursive_oracle", "mc_fixed_M", "mc_full_pipeline", "mc_gate_split")
    for f_idx, name in enumerate(families):
        sp = nf.SPECS[name]
        D, m, h, so = int(sp["D"]), int(sp["m"]), float(sp["h"]), float(sp["sigma_obs"])
        fam = {"D": D, "m": m, "h": h, "sigma_obs": so, "by_seed": {}}
        acc = {k: [] for k in keys}
        for b_idx, seed in enumerate(PILOT_SEEDS):
            passive_full = _sample_passive_innov(D, m, h, so, S.N_WINDOW + S.N_EXTRA, S.T_EP, seed)
            p_obs24 = [e["obs"] for e in passive_full]
            inter_full = {j: _sample_inter_innov(D, m, h, so, j, S.T_EP, S.INTER_BASE + j) for j in range(D)}
            inter_obs = {j: [inter_full[j]["obs"]] for j in range(D)}
            eq_p = float(np.max(np.abs(p_obs24[0] - nf.sample_passive(D, m, h, so, 0, 1, S.T_EP, seed=seed)[0])))
            eq_i = float(np.max(np.abs(inter_obs[0][0] - nf.sample_interventional(D, m, h, so, 0, 0, S.T_EP, seed=S.INTER_BASE)[0])))
            gate = _run_gate(name, p_obs24, inter_obs)
            rec = {"base_seed": seed, "gate": gate, "sign_seed": seed + 7,
                   "generator_equiv_max_abs": {"passive": eq_p, "inter0": eq_i}}
            if not gate["active"]:
                fam["by_seed"][str(seed)] = rec
                continue
            susp, clean = gate["susp"], gate["clean"]
            p_win_f, p_win_o = passive_full[:S.N_WINDOW], p_obs24[:S.N_WINDOW]
            obs_t = _mask_max_t(p_win_o, inter_obs, susp, clean)
            rec["observed_Tmax"] = obs_t
            acc["observed_Tmax"].append(obs_t)
            T_raw = restricted_perm_max_abs_t(p_win_o, inter_obs, susp, clean, lags=(1, 2),
                                              n_perm=int(n_perm), seed=seed + 7)
            rec["fixed_x_raw"] = _qsum(T_raw)
            rec["fixed_x_raw_exceed_v12_thr"] = _exceed(T_raw, v12_thr.get(name))
            acc["fixed_x_raw"].extend(T_raw)
            for mode, key in (("lev_sqrt", "fixed_x_lev_sqrt"), ("lev_hc3", "fixed_x_lev_hc3")):
                T = _fixed_x_perm_leverage(p_win_o, inter_obs, susp, clean, int(n_perm), seed + 7, mode)
                rec[key] = _qsum(T)
                rec[key + "_exceed_v12_thr"] = _exceed(T, v12_thr.get(name))
                acc[key].extend(T)
            T_rec = _recursive_signflip(p_win_f, inter_full, susp, clean, int(n_recursive), seed + 7)
            rec["recursive_oracle"] = _qsum(T_rec)
            rec["recursive_oracle_exceed_v12_thr"] = _exceed(T_rec, v12_thr.get(name))
            acc["recursive_oracle"].extend(T_rec)
            mc_fixed, mc_full, mc_split = [], [], []
            for rep in range(int(n_mc)):
                eps_obs = [e["obs"] for e in _sample_passive_innov(D, m, h, so, S.N_WINDOW + S.N_EXTRA,
                                                                    S.T_EP, _synth_seed(11, f_idx, b_idx, rep))]
                t = _mask_max_t(eps_obs[:S.N_WINDOW], inter_obs, susp, clean)
                mc_fixed.append(t)
                if t is not None and math.isfinite(float(t)):
                    acc["mc_fixed_M"].append(float(t))
                gf = _run_gate(name, eps_obs, inter_obs)
                if gf["active"]:
                    t = _mask_max_t(eps_obs[:S.N_WINDOW], inter_obs, gf["susp"], gf["clean"])
                    mc_full.append(t)
                    if t is not None and math.isfinite(float(t)):
                        acc["mc_full_pipeline"].append(float(t))
                else:
                    mc_full.append(None)
                eps_g = [e["obs"] for e in _sample_passive_innov(D, m, h, so, S.N_WINDOW + S.N_EXTRA,
                                                                  S.T_EP, _synth_seed(12, f_idx, b_idx, rep))]
                gg = _run_gate(name, eps_g, inter_obs)
                if gg["active"]:
                    eps_t = [e["obs"] for e in _sample_passive_innov(D, m, h, so, S.N_WINDOW,
                                                                      S.T_EP, _synth_seed(13, f_idx, b_idx, rep))]
                    t = _mask_max_t(eps_t, inter_obs, gg["susp"], gg["clean"])
                    mc_split.append(t)
                    if t is not None and math.isfinite(float(t)):
                        acc["mc_gate_split"].append(float(t))
                else:
                    mc_split.append(None)
            for key, arr in (("mc_fixed_M", mc_fixed), ("mc_full_pipeline", mc_full), ("mc_gate_split", mc_split)):
                rec[key] = _qsum(arr)
                rec[key + "_exceed_v12_thr"] = _exceed(arr, v12_thr.get(name))
            rec["mc_active_rate"] = {
                "fixed_M": 1.0,
                "full_pipeline": float(np.mean([x is not None for x in mc_full])),
                "gate_split": float(np.mean([x is not None for x in mc_split])),
            }
            rec["residual_block_symmetry"] = {
                "raw": _residual_block_symmetry(p_win_o, inter_obs, susp, clean, "raw"),
                "lev_sqrt": _residual_block_symmetry(p_win_o, inter_obs, susp, clean, "lev_sqrt"),
                "lev_hc3": _residual_block_symmetry(p_win_o, inter_obs, susp, clean, "lev_hc3"),
                "true_innovation": _true_innovation_stats(p_win_f, inter_full),
            }
            rec["lag_identity"] = _lag_identity_check(p_win_o, inter_obs, p_win_f, inter_full, susp, clean, seed)
            fam["by_seed"][str(seed)] = rec
            print(f"[pilot] {name} seed={seed} Tobs={obs_t:.3f} raw_q95={rec['fixed_x_raw']['q95']} "
                  f"rec_q95={rec['recursive_oracle']['q95']}")
        fam["summary"] = {k: _qsum(acc[k]) for k in keys}
        for k in keys:
            if v12_thr.get(name) is not None:
                fam["summary"][k]["exceed_v12_thr"] = _exceed(acc[k], v12_thr[name])
        out["by_family"][name] = fam
    out["seconds"] = round(time.time() - t0, 2)
    outp = Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {outp} ({out['seconds']}s)")
    return out


def dry_run(families, n_perm, n_recursive, n_mc):
    print(json.dumps({
        "mode": "dry-run (no DGP sampled; no pilot/formal seed executed)",
        "script": "experiments/ax_math_00_24_r30_pilot.py",
        "status": "draft; requires GPT/DeepSeek approval before --run-pilot",
        "pilot_seeds": list(PILOT_SEEDS), "families": list(families),
        "methods": ["M0 observed", "M1 fixed-X raw", "M2 fixed-X lev_sqrt/lev_hc3",
                    "M3 oracle recursive sign-flip rebuilding X", "M4a MC fixed M",
                    "M4b MC full-pipeline reselect M", "M4c MC independent gate/test split",
                    "M5 DGP equivalence + lag identity"],
        "n_perm_fixed": int(n_perm), "n_recursive": int(n_recursive), "n_mc": int(n_mc),
        "forbidden_seed_check": {"pilot_overlap": sorted(set(PILOT_SEEDS) & FORBIDDEN),
                                 "n_forbidden_declared": len(FORBIDDEN)},
    }, ensure_ascii=False, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-pilot", action="store_true")
    ap.add_argument("--approve-r30-pilot", action="store_true")
    ap.add_argument("--families", default="all")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-recursive", type=int, default=500)
    ap.add_argument("--n-mc", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "runs" / "ax_math_00_24_r30_pilot.json"))
    a = ap.parse_args()
    fams = ALL_FAMS if a.families == "all" else [x.strip() for x in a.families.split(",") if x.strip()]
    bad = [f for f in fams if f not in ALL_FAMS]
    if bad:
        raise SystemExit(f"unknown families: {bad}")
    if a.run_pilot:
        if not a.approve_r30_pilot:
            raise SystemExit("refuse: --run-pilot requires --approve-r30-pilot")
        if set(PILOT_SEEDS) & FORBIDDEN:
            raise SystemExit("refuse: pilot seed overlaps formal seeds")
        run_pilot(fams, a.n_perm, a.n_recursive, a.n_mc, a.out)
        return 0
    return dry_run(fams, a.n_perm, a.n_recursive, a.n_mc)


if __name__ == "__main__":
    raise SystemExit(main())
