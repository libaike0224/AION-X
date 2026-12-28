#!/usr/bin/env python3
"""AX-MATH-00.5 原理验收：反例与混淆检验。

Part A：00.4 任务上补跑两个非自适应固定对照（always_probe / fixed_cycle_pm），与 00.4 的三策略同场比较；
Part B：RGC-0.1 的稳健性反例搜索（oscillator，seed ∈ {1,2,3}，joint vs frozen）。

协议：docs/ax_math_00_5_protocol.md
输出：runs/ax_math_00_5_results.json
用法：python experiments/ax_math_00_5_falsification.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_4_active as a04  # noqa: E402
from aionx.baselines import make_benchmark_system, sample_episodes  # noqa: E402
from aionx.baselines.metrics import episode_nmse  # noqa: E402
from aionx.primitives import RelationalGraphModel  # noqa: E402

FIVE_STRATEGIES = ("passive", "random", "active", "always_probe", "fixed_cycle_pm")
RGC_SEEDS = (1, 2, 3)


def part_a(verbose: bool = True) -> dict:
    out = {"strategies": {}}
    test_sets = {}
    for i, th in enumerate(a04.TRUTHS):
        test_sets[tuple(th)] = a04.sample_test_episodes(th, seed=a04.TEST_SEED + i)

    for strategy in FIVE_STRATEGIES:
        runs = []
        for th in a04.TRUTHS:
            for seed in a04.SEEDS:
                r = a04.run_one(th, strategy, seed, a04.STEPS)
                r["test_nmse"] = round(a04.nmse_one_step(r["map_theta"], test_sets[tuple(th)]), 4)
                runs.append(r)
        s = a04.summarize(runs)
        s["test_nmse_mean"] = round(float(np.mean([r["test_nmse"] for r in runs])), 4)
        out["strategies"][strategy] = {"summary": s, "runs": runs}
        if verbose:
            print(f"[A {strategy:15s}] acc={s['map_accuracy']:.2f} p_true={s['p_true_mean']:.3f} "
                  f"reached095={s['n_reached_095']}/{s['n_runs']} steps095={s['mean_steps_to_095']} "
                  f"probes={s['n_probes_mean']} testNMSE={s['test_nmse_mean']:.3f}")
    return out


def part_b(verbose: bool = True) -> dict:
    si = make_benchmark_system("oscillator", 101, noise_std=0.01, dt=0.05)
    tr, _ = sample_episodes("oscillator", si["params"], 24, 300, 0.01, 0.05, 101 + 999)
    va, _ = sample_episodes("oscillator", si["params"], 8, 300, 0.01, 0.05, 101 + 1499)
    te, _ = sample_episodes("oscillator", si["params"], 8, 300, 0.01, 0.05, 101 + 1999)
    out = {}
    for seed in RGC_SEEDS:
        t0 = time.time()
        mj = RelationalGraphModel(hidden=48, seed=seed, init_density=0.25, lr=5e-3)
        mj.fit_joint(tr, va, rounds=12, epochs_per_round=60, prune_k=4, grow_k=4,
                     prune_tol=1e-4, grow_margin=1e-3, grow_mag=0.05)
        nmse_j, _ = episode_nmse(mj.predict_episodes(te), te, 16, 0.01)
        mf = RelationalGraphModel(hidden=48, seed=seed, init_density=0.25, lr=5e-3)
        mf.fit_frozen(tr, epochs=720)
        nmse_f, _ = episode_nmse(mf.predict_episodes(te), te, 16, 0.01)
        acc = sum(1 for e in mj.edit_log if e["accepted"])
        out[str(seed)] = {
            "joint_nmse": round(float(nmse_j), 4),
            "frozen_nmse": round(float(nmse_f), 4),
            "delta": round(float(nmse_j - nmse_f), 4),
            "n_edges_init": int(mj._init_edges),
            "n_edges_final": int(mj.cell.n_edges()),
            "n_edits": len(mj.edit_log),
            "n_accepted": int(acc),
            "seconds": round(time.time() - t0, 1),
        }
        if verbose:
            print(f"[B seed={seed}] joint={nmse_j:.4f} frozen={nmse_f:.4f} Δ={nmse_j - nmse_f:+.4f} "
                  f"(edits={len(mj.edit_log)}, accepted={acc}, {out[str(seed)]['seconds']}s)")
    return out


def main() -> int:
    t0 = time.time()
    results = {"milestone": "AX-MATH-00.5", "part_a": part_a(), "part_b": part_b()}
    results["total_seconds"] = round(time.time() - t0, 1)
    p = ROOT / "runs" / "ax_math_00_5_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {p} (总耗时 {results['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())