#!/usr/bin/env python3
"""AX-MATH-00.12 预算受限的主动干预选题（RCS-0.1）在 H8 混杂基准上的对照实验。

协议：docs/ax_math_00_12_protocol.md（预注册）
输出：runs/ax_math_00_12_results.json
用法：python experiments/ax_math_00_12_select.py
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.envs.sparse_confounded import (A_LATENT, CONFOUNDED_PAIRS, D, LAGS, RHO,  # noqa: E402
                                          build_graph_H8, sample_confounded_episodes,
                                          sample_interventional_episode, truth_mask)
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import (AUDIT_THRESHOLD, audit_edges, edge_margins,  # noqa: E402
                                          residual_autocorr, suspicion_scores)
from aionx.primitives.rcs import (AC_TAU, COV_BONUS, TEMP, risk_coverage_scores,  # noqa: E402
                                  select_probes)

# ---- 预注册设定（docs/ax_math_00_12_protocol.md）----
NOISE = 0.1
T_EP = 200
N_TRAIN = 16
BUDGET = 2
THRESHOLD = AUDIT_THRESHOLD            # 10.0，与 00.8 相同
CANON_SEEDS = (101, 201, 301)
CANON_INTER_BASE = 500                 # 与 00.8 相同的干预种子 500+j（可比）
DEV_SEEDS = tuple(range(101, 2602, 100))        # 26 个开发/校准种子
DEV_INTER_BASE = 5000                  # 5000 + 100·idx + j
HOLDOUT_SEEDS = tuple(range(3001, 14002, 1000))  # 12 个从未看过的留出种子
HOLDOUT_INTER_BASE = 8000              # 8000 + 100·idx + j
ARMS = ("PASSIVE", "RCS_B2", "AC_B2", "SUS_B2", "NOCOV_B2", "NOAC_B2", "COVONLY_B2",
        "RANDOM_B2", "BEST_B2")


def metrics(S, T):
    S = np.asarray(S, bool)
    T = np.asarray(T, bool)
    tp = int((S & T).sum())
    p = tp / int(S.sum()) if int(S.sum()) > 0 else 0.0
    r = tp / int(T.sum())
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": float(p), "recall": float(r), "f1": float(f1), "n_edges": int(S.sum()),
            "tp": tp, "fp": int((S & ~T).sum()), "fn": int((~S & T).sum())}


def _arms_score(learner, ac, margins, sus):
    """返回各选题臂的分数向量（只有 RCS 与消融用 rc 计分器；AC/SUS 是 00.8 的基线规则）。"""
    return {
        "RCS_B2": risk_coverage_scores(learner, ac, margins, AC_TAU, COV_BONUS, TEMP),
        "AC_B2": np.asarray(ac, float),
        "SUS_B2": np.asarray(sus, float),
        "NOCOV_B2": risk_coverage_scores(learner, ac, margins, AC_TAU, COV_BONUS, TEMP, use_cov=False),
        "NOAC_B2": risk_coverage_scores(learner, ac, margins, AC_TAU, COV_BONUS, TEMP, use_ac=False),
        "COVONLY_B2": risk_coverage_scores(learner, ac, margins, AC_TAU, COV_BONUS, TEMP, use_risk=False),
    }


def _audit(learner, inter, nodes):
    sub = {int(j): inter[int(j)] for j in nodes}
    return audit_edges(learner, sub, threshold=THRESHOLD)


def run_seed(seed, idx, inter_base, inter_step, S_true, verbose=True):
    A1 = build_graph_H8()
    passive = sample_confounded_episodes(A1, N_TRAIN, T_EP, NOISE, seed=seed)
    L = EBCELearner(D, lags=LAGS)
    L.fit(passive)
    ac = residual_autocorr(L, passive)
    margins = edge_margins(L, passive)
    sus = suspicion_scores(L, margins)
    inter = {j: [sample_interventional_episode(A1, j, T_EP, NOISE,
                                               seed=inter_base + inter_step * idx + j)[0]]
             for j in range(D)}
    scores = _arms_score(L, ac, margins, sus)
    arms = {"PASSIVE": {**metrics(L.S, S_true), "intervention_episodes": 0}}
    picks = {}
    for arm in ("RCS_B2", "AC_B2", "SUS_B2", "NOCOV_B2", "NOAC_B2", "COVONLY_B2"):
        nodes = select_probes(scores[arm], BUDGET)
        S_new, _ = _audit(L, inter, nodes)
        arms[arm] = {**metrics(S_new, S_true), "intervention_episodes": int(BUDGET)}
        picks[arm] = [int(j) for j in nodes]

    # RANDOM_B2：对全部 C(8,2)=28 个节点对取 F1 的精确均值（确定性，不是三次抽样）
    pair_f1 = []
    best_pair, best_f1 = None, -1.0
    for a, b in itertools.combinations(range(D), 2):
        S_pair, _ = _audit(L, inter, (a, b))
        m = metrics(S_pair, S_true)
        pair_f1.append(m["f1"])
        if m["f1"] > best_f1 + 1e-12:
            best_f1, best_pair = m["f1"], [int(a), int(b)]
    arms["RANDOM_B2"] = {"f1": float(np.mean(pair_f1)), "intervention_episodes": int(BUDGET),
                         "n_pairs": len(pair_f1), "f1_min": float(min(pair_f1)),
                         "f1_max": float(max(pair_f1))}
    arms["BEST_B2"] = {"f1": float(best_f1), "intervention_episodes": int(BUDGET), "pair": best_pair}

    out = {"seed": int(seed), "arms": arms, "picks": picks,
           "passive": metrics(L.S, S_true),
           "residual_autocorr": [round(float(x), 4) for x in ac],
           "suspicion": [round(float(x), 4) for x in sus],
           "scores_rcs": [round(float(x), 4) for x in scores["RCS_B2"]],
           "finite": bool(all(np.isfinite(a) for a in ac) and all(np.isfinite(a) for a in sus)
                          and all(np.isfinite(a) for a in scores["RCS_B2"]))}
    if verbose:
        print(f"[seed {seed}] passive={out['passive']['f1']:.4f} | RCS picks={picks['RCS_B2']} F1={arms['RCS_B2']['f1']:.4f} "
              f"| AC={arms['AC_B2']['f1']:.4f} SUS={arms['SUS_B2']['f1']:.4f} RAND={arms['RANDOM_B2']['f1']:.4f} "
              f"BEST={arms['BEST_B2']['f1']:.4f} {best_pair}")
    return out


def _mean(vals):
    return float(np.mean(vals)) if vals else 0.0


def summarize(by_seed):
    seeds = list(by_seed)
    means = {arm: _mean([by_seed[s]["arms"][arm]["f1"] for s in seeds]) for arm in ARMS}
    prec = {arm: _mean([by_seed[s]["arms"][arm]["precision"] for s in seeds])
            for arm in ARMS if "precision" in by_seed[seeds[0]]["arms"][arm]}
    rec = {arm: _mean([by_seed[s]["arms"][arm]["recall"] for s in seeds])
           for arm in ARMS if "recall" in by_seed[seeds[0]]["arms"][arm]}
    diffs = {f"rcs_minus_{k.lower().replace('_b2', '')}": means["RCS_B2"] - means[k]
             for k in ("AC_B2", "SUS_B2", "NOCOV_B2", "NOAC_B2", "COVONLY_B2", "RANDOM_B2", "BEST_B2")}
    ge_random = int(sum(1 for s in seeds if by_seed[s]["arms"]["RCS_B2"]["f1"] >= by_seed[s]["arms"]["RANDOM_B2"]["f1"] - 1e-12))
    eq_best = int(sum(1 for s in seeds if by_seed[s]["arms"]["RCS_B2"]["f1"] >= by_seed[s]["arms"]["BEST_B2"]["f1"] - 1e-12))
    return {"n_seeds": len(seeds), "mean_f1": means, "mean_precision": prec, "mean_recall": rec,
            "diffs": diffs, "n_rcs_ge_random": ge_random, "n_rcs_eq_best": eq_best}


def run_experiment(verbose: bool = True) -> dict:
    t0 = time.time()
    A1 = build_graph_H8()
    S_true = truth_mask(A1)
    out = {
        "milestone": "AX-MATH-00.12",
        "hyper": {"D": D, "lags": list(LAGS), "noise": NOISE, "T_ep": T_EP, "n_train": N_TRAIN,
                  "budget": BUDGET, "audit_threshold": THRESHOLD, "ac_tau": AC_TAU,
                  "cov_bonus": COV_BONUS, "temp": TEMP,
                  "canon_seeds": list(CANON_SEEDS), "canon_inter_base": CANON_INTER_BASE,
                  "dev_seeds": list(DEV_SEEDS), "dev_inter_base": DEV_INTER_BASE,
                  "holdout_seeds": list(HOLDOUT_SEEDS), "holdout_inter_base": HOLDOUT_INTER_BASE,
                  "rho": RHO, "a_latent": A_LATENT, "pairs": [list(p) for p in CONFOUNDED_PAIRS],
                  "arms": list(ARMS)},
        "truth": {"n_edges": int(S_true.sum()),
                  "edges": [[int(d), int(i), int(j)] for d, i, j in np.argwhere(S_true)]},
        "by_canon": {}, "by_dev": {}, "by_holdout": {},
    }
    if verbose:
        print("== canonical（00.8 同一干预种子 500+j）==")
    for sd in CANON_SEEDS:
        out["by_canon"][str(sd)] = run_seed(sd, 0, CANON_INTER_BASE, 0, S_true, verbose)
    if verbose:
        print("== dev（26 seeds，干预种子 5000+100·idx+j）==")
    for idx, sd in enumerate(DEV_SEEDS):
        out["by_dev"][str(sd)] = run_seed(sd, idx, DEV_INTER_BASE, 100, S_true, verbose)
    if verbose:
        print("== holdout（12 seeds，干预种子 8000+100·idx+j）==")
    for idx, sd in enumerate(HOLDOUT_SEEDS):
        out["by_holdout"][str(sd)] = run_seed(sd, idx, HOLDOUT_INTER_BASE, 100, S_true, verbose)
    out["summary"] = {"canon": summarize(out["by_canon"]), "dev": summarize(out["by_dev"]),
                      "holdout": summarize(out["by_holdout"])}
    out["seconds"] = round(time.time() - t0, 1)
    if verbose:
        for k, s in out["summary"].items():
            print(f"-- {k}: mean F1 " + "  ".join(f"{a}={s['mean_f1'][a]:.4f}" for a in ARMS))
            print(f"   diffs: " + "  ".join(f"{k2}={v:+.4f}" for k2, v in s["diffs"].items())
                  + f" | rcs>=rand: {s['n_rcs_ge_random']}/{s['n_seeds']} | rcs==best: {s['n_rcs_eq_best']}/{s['n_seeds']}")
    return out


def main() -> int:
    res = run_experiment(verbose=True)
    p = ROOT / "runs" / "ax_math_00_12_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {p}（总耗时 {res['seconds']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())