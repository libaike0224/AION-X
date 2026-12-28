#!/usr/bin/env python3
"""AX-MATH-00.24-STATCAL v1.2 驱动：三段互斥种子 + 按 family 分层阈值 + 受限 Freedman–Lane 置换。

协议 v1.2（docs/ax_math_00_24_statcal_protocol_v1.2.md）：
  calibration   500001+100i (40/family)：只估阈值（8 族各一套）
  validation-dev 530001+100i (40/family)：只用阈值验工程门槛
  holdout       560001+1000i (20/family)：只跑一次（需负责人批准）
所有 run 记录 seed / family / susp(M) / |M| / active / lag2 假边 / max|t| / 阈值。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_24_statcal as S  # noqa: E402
from aionx.envs import null_families as nf  # noqa: E402
from aionx.primitives.pair_diff_se_v12 import restricted_perm_max_abs_t  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import AUDIT_T  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402
from aionx.primitives.adaptive_budget_v9 import adapt_triggered_adaptive_v9  # noqa: E402

CAL_SEEDS = tuple(500001 + 100 * i for i in range(40))
VAL_SEEDS = tuple(530001 + 100 * i for i in range(40))
HOLD_SEEDS = tuple(560001 + 1000 * i for i in range(20))
N_PERM = 2000
FAMS = list(nf.SPECS.keys())


def _pipeline(name, seed, audit_t, return_raw=False):
    sp = nf.SPECS[name]
    D, m, h, so = int(sp["D"]), int(sp["m"]), float(sp["h"]), float(sp["sigma_obs"])
    eps = nf.sample_passive(D, m, h, so, 0, S.N_WINDOW + S.N_EXTRA, S.T_EP, seed=int(seed))
    inter = S._inter_dict(D, m, h, so)
    res = adapt_triggered_adaptive_v9(
        None, eps[:S.N_WINDOW], eps[S.N_WINDOW:], inter, obs_dim=D, lags=(1, 2),
        ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
        audit_threshold=AUDIT_THRESHOLD, audit_t=float(audit_t), budget=S.B0,
        ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP, prune_delta=PRUNE_DELTA)
    if return_raw:
        return res, eps, inter, D
    Sfin = np.asarray(res["S"], bool)
    lag2 = [[int(i), int(j)] for i, j in zip(*np.nonzero(Sfin[1]))]
    s = np.asarray(res["s"], float)
    susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
    active = bool(res["audit"]) and int(res.get("n_pair_tests", 0)) > 0
    return {"seed": int(seed), "family": name, "audit": bool(res["audit"]), "active": active,
            "susp": susp, "m_susp": len(susp),
            "n_pair_tests": int(res.get("n_pair_tests", 0)),
            "lag2_edges": lag2, "fp_run": int(bool(lag2)),
            "max_abs_pair_t": round(float(res.get("max_abs_pair_t", 0.0)), 4)}


def _label(stage, name, seed):
    return f"{stage}|{name}|{seed}"


def _work(args):
    stage, name, seed, audit_t = args
    if stage == "calibration":
        res, eps, inter, D = _pipeline(name, seed, audit_t, return_raw=True)
        s = np.asarray(res["s"], float)
        susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
        active = bool(res["audit"]) and len(susp) >= 2 and int(res.get("n_pair_tests", 0)) > 0
        rec = {"seed": int(seed), "active": active, "susp": susp, "m_susp": len(susp),
               "n_perm": int(N_PERM), "perm_seed": int(seed) + 7}
        if active:
            clean = [k for k in range(D) if k not in susp]
            T = restricted_perm_max_abs_t(eps[:S.N_WINDOW], inter, susp, clean, lags=(1, 2),
                                          n_perm=N_PERM, seed=int(seed) + 7)
            rec["T"] = [float(x) for x in T]
            rec["n_T"] = int(T.size)
        return _label(stage, name, seed), rec
    rec = _pipeline(name, seed, audit_t)
    rec["t_threshold_used"] = float(audit_t)
    return _label(stage, name, seed), rec


def _run_tasks(stage, tasks, workers):
    out = {}
    started = time.time()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for lab, rec in ex.map(_work, tasks, chunksize=1):
                out[lab] = rec
    else:
        for t in tasks:
            lab, rec = _work(t)
            out[lab] = rec
    out["_seconds"] = round(time.time() - started, 2)
    return out


def do_calibration(workers=2):
    tasks = [( ("calibration"), nm, int(sd), float(AUDIT_T)) for nm in FAMS for sd in CAL_SEEDS]
    res = _run_tasks("calibration", tasks, workers)
    elapsed = res.pop("_seconds")
    out = {"milestone": "AX-MATH-00.24-STATCAL", "stage": "calibration", "protocol": "v1.2",
           "perm": "restricted-Freedman-Lane episode-block sign-flip", "n_perm": N_PERM,
           "seeds": list(CAL_SEEDS), "quantile_method": "numpy linear (np.quantile(T,0.95))",
           "by_family": {}, "seconds": elapsed}
    for nm in FAMS:
        recs = []
        T_pool = []
        for sd in CAL_SEEDS:
            rec = res[_label("calibration", nm, int(sd))]
            if rec.get("active") and "T" in rec:
                T_pool.append(np.asarray(rec["T"], float))
            rec = {k: v for k, v in rec.items() if k != "T"}
            recs.append(rec)
        Tall = np.concatenate(T_pool) if T_pool else np.zeros(0)
        thr = float(np.quantile(Tall, 0.95)) if Tall.size else None
        out["by_family"][nm] = {
            "n_seeds": len(recs), "n_active_as_perm": len(T_pool),
            "n_perm_total": int(Tall.size), "threshold_t": thr,
            "perm_q50": float(np.quantile(Tall, 0.5)) if Tall.size else None,
            "perm_q95": thr,
            "perm_q99": float(np.quantile(Tall, 0.99)) if Tall.size else None,
            "perm_max": float(Tall.max()) if Tall.size else None,
            "m_susp_dist": {str(k): sum(1 for r in recs if r["m_susp"] == k)
                            for k in sorted(set(r["m_susp"] for r in recs))},
            "runs": recs,
        }
        print(f"CAL {nm}: active_perm={len(T_pool)} thr={thr} m_dist={out['by_family'][nm]['m_susp_dist']}")
    outp = ROOT / "runs" / "ax_math_00_24_v12_calibration.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {outp} ({elapsed}s)")
    return out


def do_eval(stage, workers=2):
    assert stage in ("validation-dev", "holdout")
    cal = json.loads((ROOT / "runs" / "ax_math_00_24_v12_calibration.json").read_text())
    thr = {nm: cal["by_family"][nm]["threshold_t"] for nm in FAMS}
    seeds = VAL_SEEDS if stage == "validation-dev" else HOLD_SEEDS
    tasks = [((stage), nm, int(sd), float(thr[nm])) for nm in FAMS for sd in seeds]
    res = _run_tasks(stage, tasks, workers)
    elapsed = res.pop("_seconds")
    out = {"milestone": "AX-MATH-00.24-STATCAL", "stage": stage, "protocol": "v1.2",
           "thresholds": thr,
           "seeds": list(seeds), "by_family": {}, "seconds": elapsed}
    for nm in FAMS:
        recs = [res[_label(stage, nm, int(sd))] for sd in seeds]
        act = [r for r in recs if r["active"]]
        fp = sum(r["fp_run"] for r in act)
        lo, hi = S.wilson(fp, len(act))
        out["by_family"][nm] = {
            "n_seeds": len(recs), "n_active": len(act),
            "activation_rate": len(act) / len(recs),
            "fp_runs": int(fp), "fwer_point": (fp / len(act) if act else None),
            "wilson95": [lo, hi],
            "m_susp_dist": {str(k): sum(1 for r in recs if r["m_susp"] == k)
                            for k in sorted(set(r["m_susp"] for r in recs))},
            "runs": recs,
        }
        print(f"{stage} {nm}: n={len(recs)} active={len(act)} fp={fp} "
              f"FWER={out['by_family'][nm]['fwer_point']} CI=[{lo:.3f},{hi:.3f}] "
              f"m_dist={out['by_family'][nm]['m_susp_dist']}")
    fn = "ax_math_00_24_v12_validation_dev.json" if stage == "validation-dev" else "ax_math_00_24_v12_holdout.json"
    outp = ROOT / "runs" / fn
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {outp} ({elapsed}s)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "calibration", "validation-dev", "holdout"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "smoke":
        # 实现自检：只用 pilot 种子 400001（已被降级为 exploratory），不碰 v1.2 新种子
        res, eps, inter, D = _pipeline("N2", 400001, AUDIT_T, return_raw=True)
        s = np.asarray(res["s"], float)
        susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
        clean = [k for k in range(D) if k not in susp]
        T1 = restricted_perm_max_abs_t(eps[:S.N_WINDOW], inter, susp, clean, lags=(1, 2), n_perm=50, seed=123)
        T2 = restricted_perm_max_abs_t(eps[:S.N_WINDOW], inter, susp, clean, lags=(1, 2), n_perm=50, seed=123)
        print("susp", susp, "Tlen", T1.size, "max", float(T1.max()) if T1.size else None,
              "deterministic", bool(np.array_equal(T1, T2)))
        print("finite", bool(np.all(np.isfinite(T1))))
        return 0
    if a.stage == "calibration":
        do_calibration(a.workers)
        return 0
    do_eval(a.stage, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
