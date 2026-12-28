"""AX-MATH-00.24-DIAG-01 slow independent CPU FP64 oracle.

Independence contract (GPT blocker B1):
  * This module MUST NOT import `aionx.primitives.pair_diff_se`,
    `aionx.primitives.pair_diff_se_v12` or `adaptive_budget_v9` and MUST NOT
    reuse their sufficient-statistics closed forms or intermediate arrays.
  * Design matrix rows are built independently with explicit Python loops
    following the v9 `pair_diff_lag_t` formula:
        y(t) = x_a(t) - x_b(t)
        X row = [d(t-1), x_j(t-d) for d in lags, x_c(t-d) for c in ctrl, for d in lags, 1]
        rows t = mx .. T-1 with mx = max(lags, 2); target column k = 1 + lags.index(lags[-1])
  * Each permutation explicitly constructs y* = X0 @ gamma + s_g * e0 and refits
    the full model by explicit least squares; no closed-form sufficient statistics.
  * All candidate constants (rcond, rss_tol_rel) are explicit call arguments and
    are NOT frozen defaults: callers must pass them from
    `protocol/candidate_constants.json`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass
class RegressionDesign:
    X: np.ndarray
    y: np.ndarray
    eid: np.ndarray
    k: int
    n: int
    p: int


def build_design_independent(
    episodes: Sequence[np.ndarray],
    gids: Sequence[int],
    a: int,
    b: int,
    j: int,
    ctrl_nodes: Sequence[int],
    lags: Sequence[int] = (1, 2),
) -> RegressionDesign:
    """Build X, y, eid row-by-row from raw episodes without importing library design code."""
    a, b, j = int(a), int(b), int(j)
    lags_t = tuple(int(d) for d in lags)
    ctrl = [int(c) for c in ctrl_nodes]
    mx = max(max(lags_t), 2)
    k = 1 + lags_t.index(lags_t[-1])
    rows: list[list[float]] = []
    ys: list[float] = []
    es: list[int] = []
    for ep, gid in zip(episodes, gids):
        e = np.asarray(ep, dtype=np.float64)
        T = int(e.shape[0])
        if T <= mx:
            continue
        for t in range(mx, T):
            row = [float(e[t - 1, a] - e[t - 1, b])]
            for d in lags_t:
                row.append(float(e[t - d, j]))
            for c in ctrl:
                for d in lags_t:
                    row.append(float(e[t - d, c]))
            row.append(1.0)
            rows.append(row)
            ys.append(float(e[t, a] - e[t, b]))
            es.append(int(gid))
    if not rows:
        return RegressionDesign(np.zeros((0, 0)), np.zeros(0), np.zeros(0, dtype=int), k, 0, 0)
    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    eid = np.asarray(es, dtype=np.int64)
    return RegressionDesign(X=X, y=y, eid=eid, k=k, n=int(X.shape[0]), p=int(X.shape[1]))


def restricted_fit_lstsq(X: np.ndarray, y: np.ndarray, k: int, rcond: float) -> tuple[np.ndarray, np.ndarray]:
    """Restricted model X0 = X without column k. Explicit lstsq with explicit rcond."""
    if rcond is None or not np.isfinite(rcond):
        raise ValueError("rcond must be an explicit finite candidate value (not None)")
    X0 = np.delete(X, int(k), axis=1)
    gamma, _res, _rank, _sv = np.linalg.lstsq(X0, y, rcond=float(rcond))
    e0 = y - X0 @ gamma
    return gamma, e0


def full_model_t_lstsq(X: np.ndarray, y: np.ndarray, k: int, rcond: float) -> dict:
    """Full-model OLS via explicit lstsq; SE via explicit pinv rcond; df = max(n-p,1)."""
    if rcond is None or not np.isfinite(rcond):
        raise ValueError("rcond must be explicit (not None)")
    n, p = int(X.shape[0]), int(X.shape[1])
    beta, _res, rank, sv = np.linalg.lstsq(X, y, rcond=float(rcond))
    resid = y - X @ beta
    rss = float(resid @ resid)
    sig2 = rss / max(n - p, 1)
    XtX_inv = np.linalg.pinv(X.T @ X, rcond=float(rcond))
    se = float(np.sqrt(max(sig2 * float(XtX_inv[int(k), int(k)]), 0.0)))
    t = float(beta[int(k)] / se) if se > 0.0 else float("nan")
    return {
        "beta": beta, "rss": rss, "sig2": sig2, "se": se, "t": t,
        "df": max(n - p, 1), "rank": int(rank), "sv": sv,
        "n_minus_rank": int(n - int(rank)),
    }


def classify_rss(rss_raw: float, yy_scale: float, tol_rel: float) -> str:
    """Scale-relative RSS policy (GPT B2). Returns 'ok' | 'floor_triggered' | 'bad_negative'."""
    if tol_rel is None or not np.isfinite(tol_rel) or tol_rel <= 0:
        raise ValueError("tol_rel must be an explicit positive candidate value (not None)")
    scale = max(float(yy_scale), 1e-300)
    if rss_raw < -float(tol_rel) * scale:
        return "bad_negative"
    if rss_raw < float(tol_rel) * scale:
        return "floor_triggered"
    return "ok"


def _sign_matrix(n_blocks: int, n_perm: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    S = rng.integers(0, 2, size=(int(n_blocks), int(n_perm))) * 2 - 1
    return S.astype(np.float64)


def oracle_permutation_max_abs_t(
    passive_eps: Sequence[np.ndarray],
    do_eps: dict,
    susp: Iterable[int],
    clean_nodes: Iterable[int],
    n_perm: int,
    seed: int,
    lags: Sequence[int] = (1, 2),
    rcond: float | None = None,
    rss_tol_rel: float | None = None,
    return_details: bool = False,
) -> dict:
    """Slow oracle: explicit y* construction + explicit full refit for every permutation.

    Block ids: passive episodes 0..P-1; all do(j) episodes share gid P+j.
    Sign matrix S has shape (G, n_perm) with G = P + max(clean)+1 (or P if no clean).
    """
    if rcond is None or rss_tol_rel is None:
        raise ValueError("rcond and rss_tol_rel are candidate constants; pass them explicitly")
    susp_s = sorted(int(x) for x in susp)
    clean_s = sorted(int(x) for x in clean_nodes)
    passive_list = list(passive_eps)
    P = len(passive_list)
    G = P + max(clean_s) + 1 if clean_s else P
    lags_t = tuple(int(d) for d in lags)

    regs = []
    for j in clean_s:
        ctrl = [c for c in clean_s if c != j]
        eps = passive_list + list(do_eps[j])
        gids = list(range(P)) + [P + j] * len(do_eps[j])
        for x in range(len(susp_s)):
            for y in range(x + 1, len(susp_s)):
                a, b = susp_s[x], susp_s[y]
                d = build_design_independent(eps, gids, a, b, j, ctrl, lags_t)
                if d.n < d.p + 8:
                    continue
                gamma, e0 = restricted_fit_lstsq(d.X, d.y, d.k, rcond=float(rcond))
                X0 = np.delete(d.X, d.k, axis=1)
                regs.append({"j": j, "a": a, "b": b, "d": d, "X0": X0, "gamma": gamma, "e0": e0})

    if not regs:
        return {"Tmax": np.zeros(0), "status": "no_regressions", "regressions": []}

    S = _sign_matrix(G, int(n_perm), int(seed))
    Tmax = np.zeros(int(n_perm), dtype=np.float64)
    floor_mask = np.zeros(int(n_perm), dtype=bool)
    rss_flags = {"ok": 0, "floor_triggered": 0, "bad_negative": 0}
    nonfinite = 0
    details = [] if return_details else None
    for reg in regs:
        d: RegressionDesign = reg["d"]
        X0 = reg["X0"]
        yhat0 = X0 @ reg["gamma"]
        e0 = reg["e0"]
        s_row = S[d.eid]                      # (n, n_perm)
        ystar = yhat0[:, None] + s_row * e0[:, None]
        kk, n, p = d.k, d.n, d.p
        for bi in range(int(n_perm)):
            yb = ystar[:, bi]
            yy_scale = float(yb @ yb)
            resid_rank, _rr, _rk, _sv = np.linalg.lstsq(d.X, yb, rcond=float(rcond))
            resid_raw = yb - d.X @ resid_rank
            rss_raw = float(resid_raw @ resid_raw)
            flag = classify_rss(rss_raw, yy_scale, float(rss_tol_rel))
            rss_flags[flag] += 1
            if flag == "bad_negative":
                raise FloatingPointError(
                    f"negative RSS beyond scale tolerance: rss_raw={rss_raw}, yy_scale={yy_scale}, "
                    f"tol_rel={rss_tol_rel}, seed={seed}, perm={bi}, reg=({reg['j']},{reg['a']},{reg['b']})"
                )
            out = full_model_t_lstsq(d.X, yb, kk, rcond=float(rcond))
            val = abs(float(out["t"])) if np.isfinite(out["t"]) else float("nan")
            if not np.isfinite(val):
                nonfinite += 1
            if flag == "floor_triggered":
                # keep raw value in Tmax_flagged; do NOT silently overwrite; mark permutation invalid
                if np.isfinite(val):
                    Tmax[bi] = max(Tmax[bi], val)
                floor_mask[bi] = True
                continue
            if np.isfinite(val):
                Tmax[bi] = max(Tmax[bi], val)
        if return_details:
            details.append({
                "j": reg["j"], "a": reg["a"], "b": reg["b"],
                "n": d.n, "p": d.p, "k": kk,
                "max_abs_e0_orth": float(np.max(np.abs(X0.T @ e0))) if X0.size else None,
            })
    return {
        "Tmax": Tmax,
        "floor_mask": floor_mask,
        "n_floor_perms": int(floor_mask.sum()),
        "n_nonfinite_t": int(nonfinite),
        "status": "ok" if (not floor_mask.any() and nonfinite == 0) else "flagged_present",
        "rss_flags": rss_flags,
        "q95": float(np.quantile(Tmax, 0.95)) if (Tmax.size and not floor_mask.any()) else None,
        "regressions": details if details is not None else len(regs),
    }
