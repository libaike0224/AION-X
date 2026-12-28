#!/usr/bin/env python3
"""AX-MATH-00.24-STATCAL 第一阶段：null 族 N0–N7 上的完整流水线（估计量 A=IID-OLS + 固定阈值 3.9）。

冻结协议：docs/ax_math_00_24_statcal_protocol.md（v1.0）。
本脚本只跑第一阶段主判定（null dev 400001+100*i, i=0..39），不跑 holdout、不跑功效集、不跑 B/C/D 估计量。
所有数字均为真实运行结果；若某族激活率<50%，按协议记为「未激活」，不进 FWER 分母。

用法：
    python experiments/ax_math_00_24_statcal.py --stage dev --workers 2
    python experiments/ax_math_00_24_statcal.py --stage smoke --seeds 1,2,3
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

from aionx.envs import null_families as nf  # noqa: E402
from aionx.primitives.adaptive_budget_v9 import adapt_triggered_adaptive_v9  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import AUDIT_T  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402

T_EP = 200
N_WINDOW = 16
N_EXTRA = 8
B0 = 2
INTER_BASE = 1500

DEV_SEEDS = tuple(400001 + 100 * i for i in range(40))
HOLDOUT_SEEDS = tuple(420001 + 1000 * i for i in range(20))
CANON_SEEDS = (501, 502, 503)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _inter_dict(D: int, m: int, h: float, so: float):
    return {j: [nf.sample_interventional(D, m, h, so, 0, j, T_EP, seed=INTER_BASE + j)[0]]
            for j in range(D)}


def run_seed(name: str, seed: int, audit_t: float = AUDIT_T) -> dict:
    sp = nf.SPECS[name]
    D, m, h, so = int(sp["D"]), int(sp["m"]), float(sp["h"]), float(sp["sigma_obs"])
    eps = nf.sample_passive(D, m, h, so, 0, N_WINDOW + N_EXTRA, T_EP, seed=int(seed))
    inter = _inter_dict(D, m, h, so)
    res = adapt_triggered_adaptive_v9(
        None, eps[:N_WINDOW], eps[N_WINDOW:], inter, obs_dim=D, lags=(1, 2),
        ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
        audit_threshold=AUDIT_THRESHOLD, audit_t=float(audit_t), budget=B0,
        ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP, prune_delta=PRUNE_DELTA)
    S = np.asarray(res["S"], bool)
    lag2_edges = [[int(i), int(j)] for i, j in zip(*np.nonzero(S[1]))]
    s = np.asarray(res["s"], float)
    susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
    active = bool(res["audit"]) and int(res.get("n_pair_tests", 0)) > 0
    return {
        "seed": int(seed), "audit": bool(res["audit"]), "stage": res.get("stage"),
        "s": [round(float(x), 4) for x in s], "max_s": round(float(res.get("max_s", 0.0)), 4),
        "susp": susp, "m_susp": len(susp),
        "n_pair_tests": int(res.get("n_pair_tests", 0)),
        "max_abs_pair_t": round(float(res.get("max_abs_pair_t", 0.0)), 4),
        "active": active,
        "lag2_edges": lag2_edges, "fp_run": int(bool(lag2_edges)),
        "n_intervention": int(res.get("n_intervention", 0)),
    }


def summarize(records: list) -> dict:
    n = len(records)
    act = [r for r in records if r["active"]]
    na = len(act)
    fp = sum(r["fp_run"] for r in act)
    lo, hi = wilson(fp, na)
    lo_all, hi_all = wilson(sum(r["fp_run"] for r in records), n)
    return {
        "n_seeds": n, "gate_open": sum(1 for r in records if r["audit"]),
        "n_active": na, "activation_rate": (na / n if n else 0.0),
        "fp_runs_active": int(fp),
        "fwer_active_point": (fp / na if na else None),
        "fwer_active_wilson95": [lo, hi] if na else None,
        "fp_runs_all": int(sum(r["fp_run"] for r in records)),
        "fwer_all_point": (sum(r["fp_run"] for r in records) / n if n else None),
        "fwer_all_wilson95": [lo_all, hi_all],
        "mean_max_abs_pair_t": (float(np.mean([r["max_abs_pair_t"] for r in records])) if n else 0.0),
        "max_max_abs_pair_t": (float(np.max([r["max_abs_pair_t"] for r in records])) if n else 0.0),
    }


def _worker(args):
    name, seed = args
    return name, seed, run_seed(name, seed)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=["smoke", "dev", "holdout"])
    ap.add_argument("--seeds", default=None, help="comma list for smoke override")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--families", default=",".join(nf.SPECS.keys()))
    a = ap.parse_args()
    fams = [x for x in a.families.split(",") if x]
    if a.stage == "smoke":
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else [501, 502, 503]
    elif a.stage == "dev":
        seeds = list(DEV_SEEDS)
    else:
        seeds = list(HOLDOUT_SEEDS)
    tasks = [(nm, int(sd)) for nm in fams for sd in seeds]
    started = time.time()
    results = {nm: [] for nm in fams}
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(a.workers)) as ex:
            for nm, sd, rec in ex.map(_worker, tasks):
                results[nm].append(rec)
    else:
        for nm, sd in tasks:
            results[nm].append(run_seed(nm, sd))
    out = {"milestone": "AX-MATH-00.24-STATCAL", "stage": a.stage, "phase": 0,
           "estimator": "A=IID-OLS", "t_threshold": float(AUDIT_T),
           "specs": nf.SPECS, "seeds": seeds, "by_family": {},
           "seconds": round(time.time() - started, 2)}
    for nm in fams:
        recs = sorted(results[nm], key=lambda r: r["seed"])
        out["by_family"][nm] = {"summary": summarize(recs), "runs": recs}
    outp = Path(a.out) if a.out else ROOT / "runs" / f"ax_math_00_24_statcal_{a.stage}.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for nm in fams:
        su = out["by_family"][nm]["summary"]
        print(f"{nm}: n={su['n_seeds']} gate={su['gate_open']} active={su['n_active']} "
              f"({su['activation_rate']:.2f}) fp_runs={su['fp_runs_active']} "
              f"FWER(active)={su['fwer_active_point']} CI={su['fwer_active_wilson95']} "
              f"max|t|mean={su['mean_max_abs_pair_t']:.2f}")
    print(f"saved: {outp} ({out['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
