#!/usr/bin/env python3
"""AX-MATH-00.2 固定结构基线对照实验。

协议：docs/ax_math_00_2_protocol.md
输出：runs/ax_math_00_2_results.json
用法：python experiments/ax_math_00_2_baselines.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.baselines import (  # noqa: E402
    GRUBaseline, LinearAR, Persistence, make_benchmark_system, sample_episodes,
)
from aionx.baselines.metrics import episode_nmse, oracle_predictions  # noqa: E402

# ---- 预注册超参（见 docs/ax_math_00_2_protocol.md，验收时不得修改）----
NOISE_STD = 0.01
EVAL_START = 16
AR_ORDER = 16
GRU_HIDDEN = 64
GRU_EPOCHS = 1200
GRU_LR = 5e-3
GRU_SEED = 0
N_TRAIN, N_TEST, EP_LEN = 24, 8, 300

BENCHMARK = {
    "oscillator": {"seed": 101, "dt": 0.05, "observed_dims": [0]},
    "pendulum": {"seed": 102, "dt": 0.05, "observed_dims": [0]},
    "lorenz": {"seed": 103, "dt": 0.01, "observed_dims": [0, 1]},
}


def run_benchmark(verbose: bool = True) -> dict:
    out = {
        "milestone": "AX-MATH-00.2",
        "noise_std": NOISE_STD,
        "eval_start": EVAL_START,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "episode_length": EP_LEN,
        "hyper": {"ar_order": AR_ORDER, "gru_hidden": GRU_HIDDEN,
                  "gru_epochs": GRU_EPOCHS, "gru_lr": GRU_LR, "gru_seed": GRU_SEED},
        "families": {},
    }
    for fam, cfg in BENCHMARK.items():
        t_fam = time.time()
        si = make_benchmark_system(fam, cfg["seed"], noise_std=NOISE_STD, dt=cfg["dt"])
        tr, _ = sample_episodes(fam, si["params"], N_TRAIN, EP_LEN, NOISE_STD,
                                cfg["dt"], cfg["seed"] + 999)
        te, st = sample_episodes(fam, si["params"], N_TEST, EP_LEN, NOISE_STD,
                                 cfg["dt"], cfg["seed"] + 1999)

        fam_res = {
            "params": [float(p) for p in si["params"]],
            "dt": cfg["dt"],
            "observed_dims": cfg["observed_dims"],
            "models": {},
        }

        # oracle：真实下一状态 → 标定噪声地板
        nmse_or, per_or = episode_nmse(oracle_predictions(st, cfg["observed_dims"]),
                                       te, EVAL_START, NOISE_STD)
        fam_res["models"]["oracle"] = {"nmse": round(nmse_or, 4),
                                       "per_episode_mse": [round(v, 10) for v in per_or]}
        # 经验噪声方差（观测与真实状态之差的方差，应 ≈ σ²）
        resid = []
        for Y, X in zip(te, st):
            resid.append(np.mean((Y[:, cfg["observed_dims"]] - X[:, cfg["observed_dims"]]) ** 2))
        fam_res["empirical_noise_var"] = float(np.mean(resid))
        if verbose:
            print(f"[{fam}] oracle nmse={nmse_or:.3f}  empirical_var={fam_res['empirical_noise_var']:.2e}")

        for model in (Persistence(), LinearAR(AR_ORDER),
                      GRUBaseline(hidden=GRU_HIDDEN, epochs=GRU_EPOCHS,
                                  lr=GRU_LR, seed=GRU_SEED)):
            t0 = time.time()
            model.fit(tr)
            preds = model.predict_episodes(te)
            nmse, per = episode_nmse(preds, te, EVAL_START, NOISE_STD)
            elapsed = time.time() - t0
            entry = {"nmse": round(nmse, 4),
                     "per_episode_mse": [round(v, 10) for v in per],
                     "fit_predict_seconds": round(elapsed, 2)}
            if hasattr(model, "final_train_loss"):
                entry["final_train_loss"] = round(model.final_train_loss, 6)
            fam_res["models"][model.name] = entry
            if verbose:
                print(f"  {model.name:16s} nmse={nmse:.3f}  ({elapsed:.1f}s)")
        fam_res["family_seconds"] = round(time.time() - t_fam, 1)
        out["families"][fam] = fam_res
    return out


def main() -> int:
    t0 = time.time()
    results = run_benchmark(verbose=True)
    results["total_seconds"] = round(time.time() - t0, 1)
    out_path = ROOT / "runs" / "ax_math_00_2_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {out_path}  (总耗时 {results['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())