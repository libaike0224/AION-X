#!/usr/bin/env python3
"""AX-MATH-00.7 新计算原语 v3（EBCE-0.1 证据驱动因果边）实验：稀疏可切换系统上的结构发现 + 切换适应。

协议：docs/ax_math_00_7_protocol.md（预注册）
输出：runs/ax_math_00_7_results.json
用法：python experiments/ax_math_00_7_ebce.py
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.baselines.gate_ar import GateARLearner  # noqa: E402
from aionx.baselines.metrics import episode_nmse  # noqa: E402
from aionx.envs.sparse_dyn import (D, build_graph_A, build_graph_B,  # noqa: E402
                                   graph_to_mask, sample_episodes, spectral_radius)
from aionx.primitives.ebce import DenseAR, EBCELearner, OracleAR  # noqa: E402

# ---- 预注册设定（docs/ax_math_00_7_protocol.md）----
NOISE = 0.1
T_EP = 200
START = 2
A_SEEDS = (101, 201, 301)
PRIMARY_A_SEED = 101
B_SEEDS = (102, 202, 302)
N_TRAIN_A = 16
N_TRAIN_B = 1
N_TEST = 8
TEST_A_SEED, TEST_B_SEED = 103, 104
RIDGE = 1e-6
GATE_LAM = 0.02
GATE_LR = 5e-3
GATE_TEMP = 1.0
GATE_SEED = 0
GATE_EPOCHS_A = 800
GATE_EPOCHS_B = 500
ADAPT_STEPS = (50, 100, 200)
SENS_NB = (1, 2, 4)
SENS_SEED = 102
KINDS = ("dense_ar", "gate_ar", "ebce")


def nmse(learner, eps):
    return float(episode_nmse(learner.predict_episodes(eps), eps, START, NOISE)[0])


def graph_metrics(S, T):
    S = np.asarray(S, bool)
    T = np.asarray(T, bool)
    tp = int((S & T).sum())
    p = tp / int(S.sum()) if int(S.sum()) > 0 else 0.0
    r = tp / int(T.sum())
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": float(p), "recall": float(r), "f1": float(f1), "n_edges": int(S.sum()),
            "tp": tp, "fp": int((S & ~T).sum()), "fn": int((~S & T).sum())}


def run_experiment(verbose: bool = True) -> dict:
    t_all = time.time()
    A1A, A2A = build_graph_A()
    A1B, A2B = build_graph_B()
    SA, SB = graph_to_mask(A1A, A2A), graph_to_mask(A1B, A2B)
    teA = sample_episodes(A1A, A2A, N_TEST, T_EP, NOISE, seed=TEST_A_SEED)
    teB = sample_episodes(A1B, A2B, N_TEST, T_EP, NOISE, seed=TEST_B_SEED)
    trA = {s: sample_episodes(A1A, A2A, N_TRAIN_A, T_EP, NOISE, seed=s) for s in A_SEEDS}
    trB = {s: sample_episodes(A1B, A2B, N_TRAIN_B, T_EP, NOISE, seed=s) for s in B_SEEDS}

    out = {
        "milestone": "AX-MATH-00.7",
        "hyper": {"D": D, "noise": NOISE, "T_ep": T_EP, "eval_start": START,
                  "A_seeds": list(A_SEEDS), "primary_A_seed": PRIMARY_A_SEED, "B_seeds": list(B_SEEDS),
                  "n_train_A": N_TRAIN_A, "n_train_B": N_TRAIN_B, "n_test": N_TEST,
                  "test_A_seed": TEST_A_SEED, "test_B_seed": TEST_B_SEED, "ridge": RIDGE,
                  "gate_lam": GATE_LAM, "gate_lr": GATE_LR, "gate_temp": GATE_TEMP, "gate_seed": GATE_SEED,
                  "gate_epochs_A": GATE_EPOCHS_A, "gate_epochs_B": GATE_EPOCHS_B,
                  "adapt_steps": list(ADAPT_STEPS), "sens_nB": list(SENS_NB), "sens_seed": SENS_SEED,
                  "rho_A": spectral_radius(A1A, A2A), "rho_B": spectral_radius(A1B, A2B)},
        "truth": {"n_edges_A": int(SA.sum()), "n_edges_B": int(SB.sum()),
                  "shared": int((SA & SB).sum()), "A_only": int((SA & ~SB).sum()),
                  "B_only": int((~SA & SB).sum())},
    }

    # 1) H4a: 结构发现稳定性（三个 A 训练种子）
    recovery = {}
    base = None
    for s in A_SEEDS:
        L = EBCELearner(D, ridge=RIDGE)
        assert int(L.S.sum()) == 0
        L.fit(trA[s], reset_structure=True)
        recovery[str(s)] = {**graph_metrics(L.S, SA), "moves": len(L.moves), "nmse_A": nmse(L, teA)}
        if s == PRIMARY_A_SEED:
            base = L
        if verbose:
            m = recovery[str(s)]
            print(f"[recovery A seed={s}] P={m['precision']:.2f} R={m['recall']:.2f} edges={m['n_edges']} "
                  f"nmse_A={m['nmse_A']:.3f} moves={m['moves']}")
    out["recovery_A_by_seed"] = recovery
    out["edge_init_empty"] = True

    # 2) 主试验：3 个 B 种子
    learners = {}
    for kind in KINDS:
        learners[kind] = {"trials": {}}
    learners["oracle"] = {"trials": {}}

    a_before_ebce = recovery[str(PRIMARY_A_SEED)]["nmse_A"]
    dA = DenseAR(D, ridge=RIDGE)
    dA.fit(trA[PRIMARY_A_SEED])
    a_before_dense = nmse(dA, teA)
    gA = GateARLearner(D, lam=GATE_LAM, lr=GATE_LR, temp=GATE_TEMP, seed=GATE_SEED)
    gA.fit(trA[PRIMARY_A_SEED], GATE_EPOCHS_A)
    a_before_gate = nmse(gA, teA)
    gate_init = gA.gate_init_mean
    gate_after_A = gA.gate_stats()
    oA = OracleAR(SA, ridge=RIDGE)
    oA.fit(trA[PRIMARY_A_SEED])
    a_before_oracle = nmse(oA, teA)
    learners["ebce"]["params"] = base.param_count()
    learners["dense_ar"]["params"] = dA.param_count()
    learners["gate_ar"]["params"] = gA.param_count()
    learners["oracle"]["params"] = oA.param_count()

    for bs in B_SEEDS:
        # ebce
        Lb = copy.deepcopy(base)
        Lb.moves = []
        Lb.fit(trB[bs])
        nmse_b = nmse(Lb, teB)
        nmse_a_after = nmse(Lb, teA)
        ops = [m[1] for m in Lb.moves]
        learners["ebce"]["trials"][str(bs)] = {
            "nmse_A_before": a_before_ebce, "nmse_B_final": nmse_b, "nmse_A_after": nmse_a_after,
            "forgetting": nmse_a_after - a_before_ebce, "params_after": Lb.param_count(),
            "graph_B": graph_metrics(Lb.S, SB), "moves_B": len(Lb.moves),
            "moves_B_add": ops.count("add"), "moves_B_remove": ops.count("remove"),
        }
        # dense
        d = copy.deepcopy(dA)
        d.fit(trB[bs])
        db = nmse(d, teB)
        da_after = nmse(d, teA)
        learners["dense_ar"]["trials"][str(bs)] = {
            "nmse_A_before": a_before_dense, "nmse_B_final": db, "nmse_A_after": da_after,
            "forgetting": da_after - a_before_dense, "params_after": d.param_count(),
        }
        # gate（新建同 seed 学习器重训 A → 续训 B，避免 deepcopy 优化器）
        g = GateARLearner(D, lam=GATE_LAM, lr=GATE_LR, temp=GATE_TEMP, seed=GATE_SEED)
        g.fit(trA[PRIMARY_A_SEED], GATE_EPOCHS_A)
        assert abs(nmse(g, teA) - a_before_gate) < 1e-12
        g.fit(trB[bs], GATE_EPOCHS_B)
        gb = nmse(g, teB)
        ga_after = nmse(g, teA)
        learners["gate_ar"]["trials"][str(bs)] = {
            "nmse_A_before": a_before_gate, "nmse_B_final": gb, "nmse_A_after": ga_after,
            "forgetting": ga_after - a_before_gate, "gate_after_A": gate_after_A,
            "gate_after_B": g.gate_stats(),
        }
        # oracle (上界参考)
        oB = OracleAR(SB, ridge=RIDGE)
        oB.fit(trB[bs])
        learners["oracle"]["trials"][str(bs)] = {
            "nmse_A_before": a_before_oracle, "nmse_B_final": nmse(oB, teB),
        }
        if verbose:
            print(f"[B seed={bs}] ebce B={nmse_b:.3f} forget={nmse_a_after - a_before_ebce:+.3f} "
                  f"(B graph P={graph_metrics(Lb.S, SB)['precision']:.2f} R={graph_metrics(Lb.S, SB)['recall']:.2f}, "
                  f"+{ops.count('add')}/-{ops.count('remove')}) | dense B={db:.3f} forget={da_after - a_before_dense:+.3f} "
                  f"| gate B={gb:.3f} forget={ga_after - a_before_gate:+.3f} | oracle B={nmse(oB, teB):.3f}")
    learners["gate_ar"]["gate_init_mean"] = gate_init
    out["learners"] = learners

    # 3) 适应曲线（B 种子 102，部分回合步数）
    epB = trB[SENS_SEED][0]
    curve = {"ebce": [], "dense_ar": []}
    for steps in ADAPT_STEPS:
        sub = [epB[:steps + 1]]
        Le = copy.deepcopy(base)
        Le.fit(sub)
        curve["ebce"].append([int(steps), nmse(Le, teB)])
        Ld = copy.deepcopy(dA)
        Ld.fit(sub)
        curve["dense_ar"].append([int(steps), nmse(Ld, teB)])
    out["adapt_curve_seed102"] = curve

    # 4) 数据量敏感性（B 种子 102）
    sens = {"ebce": {}, "dense_ar": {}}
    for nb in SENS_NB:
        trn = sample_episodes(A1B, A2B, nb, T_EP, NOISE, seed=SENS_SEED)
        Le = copy.deepcopy(base)
        Le.fit(trn)
        sens["ebce"][str(nb)] = nmse(Le, teB)
        Ld = copy.deepcopy(dA)
        Ld.fit(trn)
        sens["dense_ar"][str(nb)] = nmse(Ld, teB)
    out["sensitivity_nB_seed102"] = sens

    out["seconds"] = round(time.time() - t_all, 1)
    return out


def main() -> int:
    res = run_experiment(verbose=True)
    p = ROOT / "runs" / "ax_math_00_7_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {p}（总耗时 {res['seconds']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())