#!/usr/bin/env python3
"""AX-MATH-00.3 新计算原语（RGC-0.1）对照实验。

协议：docs/ax_math_00_3_protocol.md（预注册，验收时不得修改）
输出：runs/ax_math_00_3_results.json + runs/ax_math_00_3_edit_logs.json
用法：python experiments/ax_math_00_3_primitives.py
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
from aionx.primitives import RelationalGraphModel  # noqa: E402

# ---- 预注册超参（docs/ax_math_00_3_protocol.md，验收时不得修改）----
NOISE_STD = 0.01
EVAL_START = 16
N_TRAIN, N_VAL, N_TEST, EP_LEN = 24, 8, 8, 300

AR_ORDER = 16
GRU_HIDDEN, GRU_EPOCHS, GRU_LR, GRU_SEED = 64, 1200, 5e-3, 0

RGC_HIDDEN = 48
RGC_INIT_DENSITY = 0.25
RGC_LR = 5e-3
RGC_ROUNDS = 12
RGC_EPOCHS_PER_ROUND = 60
RGC_TOTAL_EPOCHS = RGC_ROUNDS * RGC_EPOCHS_PER_ROUND      # = 720（joint 与 frozen 共用）
RGC_PRUNE_K = 4
RGC_GROW_K = 4
RGC_PRUNE_TOL = 1e-4
RGC_GROW_MARGIN = 1e-3
RGC_GROW_MAG = 0.05
RGC_SEED = 0

BENCHMARK = {
    "oscillator": {"seed": 101, "dt": 0.05, "observed_dims": [0]},
    "pendulum": {"seed": 102, "dt": 0.05, "observed_dims": [0]},
    "lorenz": {"seed": 103, "dt": 0.01, "observed_dims": [0, 1]},
}


def _edit_summary(edit_log):
    acc = [e for e in edit_log if e["accepted"]]
    return {
        "n_edits": len(edit_log),
        "n_accepted": len(acc),
        "prune_proposed": sum(1 for e in edit_log if e["op"] == "prune"),
        "prune_accepted": sum(1 for e in acc if e["op"] == "prune"),
        "grow_proposed": sum(1 for e in edit_log if e["op"] == "grow"),
        "grow_accepted": sum(1 for e in acc if e["op"] == "grow"),
    }


def run_benchmark(verbose: bool = True, save_edit_logs: bool = True) -> dict:
    out = {
        "milestone": "AX-MATH-00.3",
        "noise_std": NOISE_STD,
        "eval_start": EVAL_START,
        "n_train": N_TRAIN, "n_val": N_VAL, "n_test": N_TEST, "episode_length": EP_LEN,
        "hyper": {
            "ar_order": AR_ORDER,
            "gru_hidden": GRU_HIDDEN, "gru_epochs": GRU_EPOCHS, "gru_lr": GRU_LR, "gru_seed": GRU_SEED,
            "rgc_hidden": RGC_HIDDEN, "rgc_init_density": RGC_INIT_DENSITY, "rgc_lr": RGC_LR,
            "rgc_rounds": RGC_ROUNDS, "rgc_epochs_per_round": RGC_EPOCHS_PER_ROUND,
            "rgc_total_epochs": RGC_TOTAL_EPOCHS,
            "rgc_prune_k": RGC_PRUNE_K, "rgc_grow_k": RGC_GROW_K,
            "rgc_prune_tol": RGC_PRUNE_TOL, "rgc_grow_margin": RGC_GROW_MARGIN,
            "rgc_grow_mag": RGC_GROW_MAG, "rgc_seed": RGC_SEED,
        },
        "families": {},
    }
    edit_logs = {}
    for fam, cfg in BENCHMARK.items():
        t_fam = time.time()
        si = make_benchmark_system(fam, cfg["seed"], noise_std=NOISE_STD, dt=cfg["dt"])
        tr, _ = sample_episodes(fam, si["params"], N_TRAIN, EP_LEN, NOISE_STD, cfg["dt"], cfg["seed"] + 999)
        va, _ = sample_episodes(fam, si["params"], N_VAL, EP_LEN, NOISE_STD, cfg["dt"], cfg["seed"] + 1499)
        te, st = sample_episodes(fam, si["params"], N_TEST, EP_LEN, NOISE_STD, cfg["dt"], cfg["seed"] + 1999)

        fam_res = {"params": [float(p) for p in si["params"]], "dt": cfg["dt"],
                   "observed_dims": cfg["observed_dims"], "models": {}}

        nmse_or, per_or = episode_nmse(oracle_predictions(st, cfg["observed_dims"]),
                                       te, EVAL_START, NOISE_STD)
        fam_res["models"]["oracle"] = {"nmse": round(nmse_or, 4),
                                       "per_episode_mse": [round(v, 10) for v in per_or]}
        if verbose:
            print(f"[{fam}] oracle nmse={nmse_or:.3f}")

        # 传统基线（按 00.2 预注册设定，当场重跑，同一 tr / te）
        for model in (Persistence(), LinearAR(AR_ORDER),
                      GRUBaseline(hidden=GRU_HIDDEN, epochs=GRU_EPOCHS, lr=GRU_LR, seed=GRU_SEED)):
            t0 = time.time()
            model.fit(tr)
            nmse, per = episode_nmse(model.predict_episodes(te), te, EVAL_START, NOISE_STD)
            elapsed = time.time() - t0
            entry = {"nmse": round(nmse, 4), "nmse_exact": float(nmse),
                     "per_episode_mse": [round(v, 10) for v in per],
                     "fit_predict_seconds": round(elapsed, 2)}
            if hasattr(model, "final_train_loss"):
                entry["final_train_loss"] = round(model.final_train_loss, 6)
            fam_res["models"][model.name] = entry
            if verbose:
                print(f"  {model.name:16s} nmse={nmse:.3f}  ({elapsed:.1f}s)")

        # RGC-0.1 原语：joint（联合更新）与 frozen（固定结构消融）
        for tag, mode in (("rgc01_joint", "joint"), ("rgc01_frozen", "frozen")):
            m = RelationalGraphModel(hidden=RGC_HIDDEN, seed=RGC_SEED,
                                     init_density=RGC_INIT_DENSITY, lr=RGC_LR)
            t0 = time.time()
            if mode == "joint":
                m.fit_joint(tr, va, rounds=RGC_ROUNDS, epochs_per_round=RGC_EPOCHS_PER_ROUND,
                            prune_k=RGC_PRUNE_K, grow_k=RGC_GROW_K,
                            prune_tol=RGC_PRUNE_TOL, grow_margin=RGC_GROW_MARGIN,
                            grow_mag=RGC_GROW_MAG)
            else:
                m.fit_frozen(tr, epochs=RGC_TOTAL_EPOCHS)
            nmse, per = episode_nmse(m.predict_episodes(te), te, EVAL_START, NOISE_STD)
            elapsed = time.time() - t0
            entry = {
                "nmse": round(nmse, 4), "nmse_exact": float(nmse),
                "per_episode_mse": [round(v, 10) for v in per],
                "fit_predict_seconds": round(elapsed, 2),
                "final_train_loss": round(float(m.final_train_loss), 6),
                "epochs_total": RGC_TOTAL_EPOCHS,
                "n_edges_init": int(m._init_edges),
                "n_edges_final": int(m.cell.n_edges()),
                "init_mask_sha": m._init_mask_sha,
                "edit_summary": _edit_summary(m.edit_log),
            }
            if mode == "joint":
                entry["final_val_loss"] = round(float(m.final_val_loss), 6)
            fam_res["models"][tag] = entry
            edit_logs.setdefault(fam, {})[tag] = m.edit_log
            if verbose:
                print(f"  {tag:16s} nmse={nmse:.3f}  edges {entry['n_edges_init']}→{entry['n_edges_final']}  "
                      f"edits={entry['edit_summary']['n_edits']} accepted={entry['edit_summary']['n_accepted']}  ({elapsed:.1f}s)")

        fam_res["family_seconds"] = round(time.time() - t_fam, 1)
        out["families"][fam] = fam_res

    if save_edit_logs:
        p = ROOT / "runs" / "ax_math_00_3_edit_logs.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(edit_logs, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main() -> int:
    t0 = time.time()
    results = run_benchmark(verbose=True)
    results["total_seconds"] = round(time.time() - t0, 1)
    out_path = ROOT / "runs" / "ax_math_00_3_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {out_path}  (总耗时 {results['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())