#!/usr/bin/env python3
"""AX-MATH-00.4 主动实验机制对照实验（passive / random / active）。

协议：docs/ax_math_00_4_protocol.md（预注册）
输出：runs/ax_math_00_4_results.json
用法：python experiments/ax_math_00_4_active.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.active import ActiveExperimenter, HypothesisGrid, run_session  # noqa: E402
from aionx.envs.env import DynamicalEnv  # noqa: E402
from aionx.envs.integrators import rk4_step  # noqa: E402
from aionx.envs.learner_view import LearnerView  # noqa: E402
from aionx.envs.systems import SYSTEMS  # noqa: E402

# ---- 预注册设定 ----
DT = 0.2
NOISE = 0.02
STEPS = 30
STEPS_EXPLORATORY = 15
X0 = (0.15, 0.0)
TRUTHS = [(1.1, 0.10), (1.4, 0.15), (1.7, 0.20), (1.3, 0.25), (1.9, 0.20)]
SEEDS = [1000, 1001, 1002]
STRATEGIES = ("passive", "random", "active")
N_TEST_EP, TEST_LEN, TEST_SEED = 8, 50, 5000

SYS = SYSTEMS["oscillator"]


def sample_test_episodes(theta, seed=TEST_SEED, n_ep=N_TEST_EP, length=TEST_LEN):
    """同隐藏系统、未见初值的被动测试回合（只给评价层用）。"""
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in SYS.x0_bounds])
        env = DynamicalEnv("oscillator", theta, x0, dt=DT, noise_std=NOISE,
                           observe_dims=(0, 1), seed=int(rng.integers(0, 2 ** 63 - 1)))
        obs = env.reset()
        ys = [obs.y.copy()]
        for _ in range(length):
            ys.append(env.step().observation.y.copy())
        eps.append(np.stack(ys))
    return eps


def nmse_one_step(theta_model, episodes) -> float:
    """用 theta_model 做一步预测（从带噪观测 y_t 预测 y_{t+1}），NMSE = 每维 MSE / σ²。"""
    errs = []
    for Y in episodes:
        for t in range(len(Y) - 1):
            pred = rk4_step(SYS.drift, Y[t], np.asarray(theta_model, dtype=float), 0.0,
                            SYS.control_matrix, DT)
            errs.append(float(((pred - Y[t + 1]) ** 2).mean()))
    return float(np.mean(errs) / NOISE ** 2)


def run_one(theta, strategy, seed, steps=STEPS):
    env = DynamicalEnv("oscillator", theta, np.array(X0), dt=DT, noise_std=NOISE,
                       observe_dims=(0, 1), seed=seed)
    view = LearnerView(env)
    hyp = HypothesisGrid(DT)
    exp = ActiveExperimenter(hyp, NOISE)
    rng = np.random.default_rng(seed + 7)
    hist = run_session(view, exp, steps, strategy=strategy, rng=rng)
    k = hyp.index_of(theta)
    post = exp.posterior()
    p_hist = hist["posteriors"][:, k]
    reached = np.flatnonzero(p_hist >= 0.95)
    return {
        "truth": [float(v) for v in theta],
        "seed": int(seed),
        "strategy": strategy,
        "map_theta": [float(v) for v in hyp.grid[exp.map_index()]],
        "correct": bool(exp.map_index() == k),
        "p_true": float(post[k]),
        "reached_095": bool(reached.size > 0),
        "steps_to_095": int(reached[0] + 1) if reached.size else None,
        "n_probes": int(sum(a is not None for a in hist["actions"])),
        "actions": hist["actions"],
    }


def summarize(runs):
    acc = float(np.mean([r["correct"] for r in runs]))
    pt = float(np.mean([r["p_true"] for r in runs]))
    reached = [r for r in runs if r["reached_095"]]
    return {
        "n_runs": len(runs),
        "map_accuracy": round(acc, 4),
        "p_true_mean": round(pt, 4),
        "n_reached_095": len(reached),
        "mean_steps_to_095": round(float(np.mean([r["steps_to_095"] for r in reached])), 2) if reached else None,
        "n_probes_mean": round(float(np.mean([r["n_probes"] for r in runs])), 2),
    }


def run_experiment(verbose: bool = True) -> dict:
    out = {
        "milestone": "AX-MATH-00.4",
        "hyper": {"dt": DT, "noise_std": NOISE, "steps": STEPS,
                  "steps_exploratory": STEPS_EXPLORATORY, "x0": list(X0),
                  "truths": [list(t) for t in TRUTHS], "seeds": SEEDS,
                  "hypotheses": HypothesisGrid(DT).n,
                  "action_space": "noop + do(x<-u) u in {-1,-0.5,0,0.5,1}"},
        "oracle_test_nmse": {}, "strategies": {}, "exploratory_B15": {},
    }
    test_sets, oracle_nmse = {}, {}
    for i, th in enumerate(TRUTHS):
        eps = sample_test_episodes(th, seed=TEST_SEED + i)
        test_sets[tuple(th)] = eps
        oracle_nmse[tuple(th)] = nmse_one_step(th, eps)
        out["oracle_test_nmse"][str(th)] = round(oracle_nmse[tuple(th)], 4)
    if verbose:
        print("[oracle] test NMSE floor:", out["oracle_test_nmse"])

    for strategy in STRATEGIES:
        runs = []
        for th in TRUTHS:
            for seed in SEEDS:
                r = run_one(th, strategy, seed, STEPS)
                r["test_nmse"] = round(nmse_one_step(r["map_theta"], test_sets[tuple(th)]), 4)
                runs.append(r)
        s = summarize(runs)
        s["test_nmse_mean"] = round(float(np.mean([r["test_nmse"] for r in runs])), 4)
        out["strategies"][strategy] = {"summary": s, "runs": runs}
        if verbose:
            print(f"[{strategy:8s}] acc={s['map_accuracy']:.2f} p_true={s['p_true_mean']:.3f} "
                  f"reached095={s['n_reached_095']}/{s['n_runs']} steps095={s['mean_steps_to_095']} "
                  f"probes={s['n_probes_mean']} testNMSE={s['test_nmse_mean']:.3f}")

    # 探索性：B=15
    for strategy in STRATEGIES:
        runs = [run_one(th, strategy, seed, STEPS_EXPLORATORY) for th in TRUTHS for seed in SEEDS]
        out["exploratory_B15"][strategy] = summarize(runs)
        if verbose:
            s = out["exploratory_B15"][strategy]
            print(f"[B=15 {strategy:8s}] acc={s['map_accuracy']:.2f} p_true={s['p_true_mean']:.3f} "
                  f"reached095={s['n_reached_095']}/{s['n_runs']}")
    return out


def main() -> int:
    t0 = time.time()
    results = run_experiment(verbose=True)
    results["total_seconds"] = round(time.time() - t0, 1)
    out_path = ROOT / "runs" / "ax_math_00_4_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {out_path}  (总耗时 {results['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())