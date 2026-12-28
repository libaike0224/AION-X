#!/usr/bin/env python3
"""AX-MATH-00.9 预算账本实验：等总步数下「主动干预审计」vs「追加被动数据」vs「极限被动数据」（H8 混杂基准）。

协议：docs/ax_math_00_9_protocol.md（预注册）
输出：runs/ax_math_00_9_results.json
用法：python experiments/ax_math_00_9_budget.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.envs.sparse_confounded import (A_LATENT, CONFOUNDED_PAIRS, D, LAGS, RHO,  # noqa: E402
                                          build_graph_H8, sample_confounded_episodes,
                                          sample_interventional_episode, truth_mask)
from aionx.primitives.budget_ledger import BudgetLedger, nested_prefix_equal  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import (audit_edges, residual_autocorr,  # noqa: E402
                                          select_nodes_to_probe)

# ---- 预注册设定（docs/ax_math_00_9_protocol.md）----
NOISE = 0.1
T_EP = 200
A_SEEDS = (101, 201, 301)
PRIMARY_A_SEED = 101
N_TRAIN = 16            # 基础被动回合数（与 00.8 相同）
EXTRA_SMALL = 2         # B=2 臂对应的额外回合数（2 条干预回合 ↔ 2 条被动回合）
EXTRA_EQUAL = 8         # B=8 全审计对应的额外被动回合数（8 条干预回合 ↔ 8 条被动回合）
N_EXTREME = 64          # 极限被动臂：64 回合 = 12800 步 = 基线 4 倍
INTER_SEED_BASE = 500
AUDIT_THRESHOLD = 10.0
BUDGET = 2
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


def run_seed(A1, S_true, seed, verbose=True):
    """一个被动种子上的全部预算臂。所有臂都从同一批 16 条被动回合出发（嵌套采样）。"""
    p16 = sample_confounded_episodes(A1, N_TRAIN, T_EP, NOISE, seed=seed)
    p18 = sample_confounded_episodes(A1, N_TRAIN + EXTRA_SMALL, T_EP, NOISE, seed=seed)
    p24 = sample_confounded_episodes(A1, N_TRAIN + EXTRA_EQUAL, T_EP, NOISE, seed=seed)
    p64 = sample_confounded_episodes(A1, N_EXTREME, T_EP, NOISE, seed=seed)
    nested = {
        "P16_in_P18": nested_prefix_equal(p18, p16, N_TRAIN),
        "P16_in_P24": nested_prefix_equal(p24, p16, N_TRAIN),
        "P16_in_P64": nested_prefix_equal(p64, p16, N_TRAIN),
    }

    # 被动臂：EBECE 直接拟合
    L16 = EBCELearner(D, lags=LAGS)
    L16.fit(p16)
    L18 = EBCELearner(D, lags=LAGS)
    L18.fit(p18)
    L24 = EBCELearner(D, lags=LAGS)
    L24.fit(p24)
    L64 = EBCELearner(D, lags=LAGS)
    L64.fit(p64)

    # 主动臂：00.8 的两条流程（同一批 16 条被动回合 + 干预回合）
    ac = residual_autocorr(L16, p16)
    top = select_nodes_to_probe(ac, BUDGET)
    inter = {j: [sample_interventional_episode(A1, j, T_EP, NOISE, seed=INTER_SEED_BASE + j)[0]]
             for j in range(D)}
    S_b8, log_b8 = audit_edges(L16, inter, threshold=AUDIT_THRESHOLD)
    S_b2, _ = audit_edges(L16, {j: inter[j] for j in top}, threshold=AUDIT_THRESHOLD)

    # 消融臂：16 条被动 + 8 条干预回合，直接当普通回合喂给 EBECE（不用审计机制）
    pooled = list(p16) + [inter[j][0] for j in range(D)]
    L_pool = EBCELearner(D, lags=LAGS)
    L_pool.fit(pooled)

    arm_structs = {"P16": L16.S, "P18": L18.S, "P24": L24.S, "P64": L64.S,
                   "B2": S_b2, "B8": S_b8, "POOL": L_pool.S}

    # 预算账本：逐臂登记实际使用的回合
    ledger = BudgetLedger()
    ledger.add("P16", p16)
    ledger.add("P18", p18)
    ledger.add("B2", list(p16) + [inter[j][0] for j in top])
    ledger.add("P24", p24)
    ledger.add("B8", list(p16) + [inter[j][0] for j in range(D)])
    ledger.add("POOL", pooled)
    ledger.add("P64", p64)

    true_deltas = [log_b8[(0, i, j)] for i in range(D) for j in range(D)
                   if i != j and S_true[0, i, j]]
    nonedge_deltas = [log_b8[(0, i, j)] for i in range(D) for j in range(D)
                      if i != j and not S_true[0, i, j]]

    out = {
        "arms": {k: metrics(v, S_true) for k, v in arm_structs.items()},
        "top_nodes": [int(j) for j in top],
        "residual_autocorr": [float(x) for x in ac],
        "nested": nested,
        "budget": ledger.snapshot(),
        "equal_budget_3600": ledger.arms_at((N_TRAIN + EXTRA_SMALL) * T_EP),
        "equal_budget_4800": ledger.arms_at((N_TRAIN + EXTRA_EQUAL) * T_EP),
        "audit_log_summary_B8": {"min_true_delta": float(min(true_deltas)),
                                 "max_nonedge_delta": float(max(nonedge_deltas))},
    }
    if verbose:
        a = out["arms"]
        print(f"[seed {seed}] " + " | ".join(
            f"{k}:F1={a[k]['f1']:.3f}(FP{a[k]['fp']},FN{a[k]['fn']})" for k in
            ("P16", "P18", "B2", "P24", "B8", "POOL", "P64"))
            + f" | top2={out['top_nodes']} | steps={out['budget']['steps']}")
    return out


def run_experiment(verbose: bool = True) -> dict:
    t0 = time.time()
    A1 = build_graph_H8()
    S_true = truth_mask(A1)
    out = {
        "milestone": "AX-MATH-00.9",
        "hyper": {"D": D, "lags": list(LAGS), "noise": NOISE, "T_ep": T_EP,
                  "A_seeds": list(A_SEEDS), "primary_A_seed": PRIMARY_A_SEED,
                  "n_train": N_TRAIN, "extra_small": EXTRA_SMALL, "extra_equal": EXTRA_EQUAL,
                  "n_extreme": N_EXTREME, "inter_seed_base": INTER_SEED_BASE,
                  "audit_threshold": AUDIT_THRESHOLD, "budget": BUDGET,
                  "rho": RHO, "a_latent": A_LATENT, "pairs": [list(p) for p in CONFOUNDED_PAIRS]},
        "truth": {"n_edges": int(S_true.sum()), "edges": _edges(S_true)},
        "by_seed": {},
        "sensitivity_rho0": {},
    }
    for sd in A_SEEDS:
        out["by_seed"][str(sd)] = run_seed(A1, S_true, sd, verbose=verbose)
    for sd in A_SEEDS:
        row = {}
        for tag, n_ep in (("P16", N_TRAIN), ("P24", N_TRAIN + EXTRA_EQUAL), ("P64", N_EXTREME)):
            eps = sample_confounded_episodes(A1, n_ep, T_EP, NOISE, seed=sd, rho=RHO_SENS)
            L = EBCELearner(D, lags=LAGS)
            L.fit(eps)
            row[tag] = metrics(L.S, S_true)
        out["sensitivity_rho0"][str(sd)] = row
    if verbose:
        print("sensitivity rho=0.001:", {k: {t: round(v[t]["f1"], 4) for t in v}
                                          for k, v in out["sensitivity_rho0"].items()})
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    res = run_experiment(verbose=True)
    p = ROOT / "runs" / "ax_math_00_9_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {p}（总耗时 {res['seconds']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())