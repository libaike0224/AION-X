#!/usr/bin/env python3
"""AX-MATH-00.8 主动干预消歧实验（EBCEA-0.1）在 H8 混杂基准上的对照。

协议：docs/ax_math_00_8_protocol.md（预注册）
输出：runs/ax_math_00_8_results.json
用法：python experiments/ax_math_00_8_active.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.baselines.metrics import episode_nmse  # noqa: E402
from aionx.envs.sparse_confounded import (A_LATENT, CONFOUNDED_PAIRS, D, LAGS, RHO,  # noqa: E402
                                          build_graph_H8, sample_confounded_episodes,
                                          sample_interventional_episode, truth_mask)
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import (audit_edges, refit_with_structure,  # noqa: E402
                                          residual_autocorr, select_nodes_to_probe)

# ---- 预注册设定（docs/ax_math_00_8_protocol.md）----
NOISE = 0.1
T_EP = 200
START = 1
A_SEEDS = (101, 201, 301)
PRIMARY_A_SEED = 101
N_TRAIN = 16
N_TEST = 8
TEST_SEED = 103
INTER_SEED_BASE = 500
AUDIT_THRESHOLD = 10.0
BUDGET = 2
RANDOM_SEEDS = (0, 1, 2)
RHO_SENS = 0.001


def metrics(S, T):
    S = np.asarray(S, bool)
    T = np.asarray(T, bool)
    tp = int((S & T).sum())
    p = tp / int(S.sum()) if int(S.sum()) > 0 else 0.0
    r = tp / int(T.sum())
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": float(p), "recall": float(r), "f1": float(f1), "n_edges": int(S.sum()),
            "tp": tp, "fp": int((S & ~T).sum()), "fn": int((~S & T).sum())}


def _edges(S):
    return [[int(d), int(i), int(j)] for d, i, j in np.argwhere(S)]


def run_seed_pipeline(A1, S_true, seed, budget=BUDGET, threshold=AUDIT_THRESHOLD,
                      rng_seeds=RANDOM_SEEDS, with_predictive=False, verbose=True):
    passive = sample_confounded_episodes(A1, N_TRAIN, T_EP, NOISE, seed=seed)
    L = EBCELearner(D, lags=LAGS)
    L.fit(passive)
    ac = residual_autocorr(L, passive)
    top_nodes = select_nodes_to_probe(ac, budget)
    inter = {j: [sample_interventional_episode(A1, j, T_EP, NOISE, seed=INTER_SEED_BASE + j)[0]]
             for j in range(D)}
    S_all, log_all = audit_edges(L, inter, threshold=threshold)
    S_act, log_act = audit_edges(L, {j: inter[j] for j in top_nodes}, threshold=threshold)

    rand = []
    for rs in rng_seeds:
        nodes = sorted(np.random.default_rng(rs).choice(D, size=budget, replace=False).tolist())
        S_r, _ = audit_edges(L, {j: inter[j] for j in nodes}, threshold=threshold)
        rand.append({"nodes": nodes, **metrics(S_r, S_true)})

    true_deltas = [log_all[(0, i, j)] for i in range(D) for j in range(D)
                   if i != j and S_true[0, i, j]]
    nonedge_deltas = [log_all[(0, i, j)] for i in range(D) for j in range(D)
                      if i != j and not S_true[0, i, j]]
    out = {
        "passive": metrics(L.S, S_true),
        "residual_autocorr": [float(x) for x in ac],
        "top_nodes": [int(j) for j in top_nodes],
        "audit_all": metrics(S_all, S_true),
        "active_budget": metrics(S_act, S_true),
        "random_budget": rand,
        "audit_changes": {
            "removed": _edges(L.S & ~S_all), "added": _edges(S_all & ~L.S),
        },
        "audit_log_summary": {"min_true_delta": float(min(true_deltas)),
                              "max_nonedge_delta": float(max(nonedge_deltas))},
    }
    if with_predictive:
        te = sample_confounded_episodes(A1, N_TEST, T_EP, NOISE, seed=TEST_SEED)
        causal = refit_with_structure(L, S_all, passive)
        out["predictive_nmse"] = {
            "passive_confounded_model": float(episode_nmse(L.predict_episodes(te), te, START, NOISE)[0]),
            "causal_model_audit_all": float(episode_nmse(causal.predict_episodes(te), te, START, NOISE)[0]),
        }
    if verbose:
        print(f"[seed {seed}] passive P={out['passive']['precision']:.3f} R={out['passive']['recall']:.3f} "
              f"FP={out['passive']['fp']} FN={out['passive']['fn']} | top{len(top_nodes)}={top_nodes} "
              f"| audit_all P={out['audit_all']['precision']:.3f} R={out['audit_all']['recall']:.3f} "
              f"| active P={out['active_budget']['precision']:.3f} R={out['active_budget']['recall']:.3f} "
              f"| random F1s={[round(r['f1'], 3) for r in rand]} "
              f"| audit Δ: true_min={out['audit_log_summary']['min_true_delta']:.1f} "
              f"nonedge_max={out['audit_log_summary']['max_nonedge_delta']:.1f}")
    return out


def run_experiment(verbose: bool = True) -> dict:
    t0 = time.time()
    A1 = build_graph_H8()
    S_true = truth_mask(A1)
    out = {
        "milestone": "AX-MATH-00.8",
        "hyper": {"D": D, "lags": list(LAGS), "noise": NOISE, "T_ep": T_EP, "eval_start": START,
                  "A_seeds": list(A_SEEDS), "primary_A_seed": PRIMARY_A_SEED,
                  "n_train": N_TRAIN, "n_test": N_TEST, "test_seed": TEST_SEED,
                  "inter_seed_base": INTER_SEED_BASE, "audit_threshold": AUDIT_THRESHOLD,
                  "budget": BUDGET, "random_seeds": list(RANDOM_SEEDS),
                  "rho": RHO, "a_latent": A_LATENT, "pairs": [list(p) for p in CONFOUNDED_PAIRS]},
        "truth": {"n_edges": int(S_true.sum()), "edges": _edges(S_true)},
        "by_seed": {},
        "sensitivity_rho0": {},
    }
    for sd in A_SEEDS:
        out["by_seed"][str(sd)] = run_seed_pipeline(
            A1, S_true, sd, with_predictive=(sd == PRIMARY_A_SEED), verbose=verbose)
    for sd in A_SEEDS:
        passive = sample_confounded_episodes(A1, N_TRAIN, T_EP, NOISE, seed=sd, rho=RHO_SENS)
        L = EBCELearner(D, lags=LAGS)
        L.fit(passive)
        out["sensitivity_rho0"][str(sd)] = metrics(L.S, S_true)
    if verbose:
        print("sensitivity rho=0.001:", {k: (round(v['precision'], 3), round(v['recall'], 3), v['fp'], v['fn'])
                                          for k, v in out["sensitivity_rho0"].items()})
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    res = run_experiment(verbose=True)
    p = ROOT / "runs" / "ax_math_00_8_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {p}（总耗时 {res['seconds']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())