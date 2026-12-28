#!/usr/bin/env python3
"""AX-MATH-00.24-STATCAL 校准阶段（协议 v1.0 §5）：max-T sign-flip 置换重校准 + dev 验证。

- 对 m ∈ {2,3,4,6}（N0..N3）在 null dev 种子（400001+100i, i<40）上，用完整流水线的真实设计
  （passive window=eps[:16] + 各干净源 j 的 do(j) 回合），对每个 run 做 B=2000 次 episode-block
  sign-flip 置换，取 family max |t*|，合并 40 个 run 的 80000 个值，取 95% 分位作为 t_m。
- 然后用 t_m 重跑 dev 流水线（audit_t=t_m），统计 family-wise 假边率（协议 §6.1：dev 点估计 ≤0.05
  且 Wilson 95% 上限 ≤0.15）。
- 输出 runs/ax_math_00_24_statcal_calibration.json。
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

import ax_math_00_24_statcal as S  # noqa: E402
from aionx.primitives import pair_diff_se as pdse  # noqa: E402
from aionx.envs import null_families as nf  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import CC_THRESHOLD  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import AUDIT_T  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402
from aionx.primitives.adaptive_budget_v9 import adapt_triggered_adaptive_v9  # noqa: E402

DEV_SEEDS = S.DEV_SEEDS
N_PERM = 2000
FAM_BY_M = {2: "N0", 3: "N1", 4: "N2", 6: "N3"}


def _pipeline(name: str, seed: int, audit_t: float, return_raw: bool = False):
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
    return {"seed": int(seed), "audit": bool(res["audit"]), "active": bool(res["audit"]) and int(res.get("n_pair_tests", 0)) > 0,
            "lag2_edges": lag2, "fp_run": int(bool(lag2)),
            "max_abs_pair_t": round(float(res.get("max_abs_pair_t", 0.0)), 4)}


def main() -> int:
    started = time.time()
    out = {"milestone": "AX-MATH-00.24-STATCAL", "stage": "calibration",
           "n_perm": N_PERM, "by_m": {}}
    for m, fam in FAM_BY_M.items():
        T_pool = []
        act_runs = 0
        for seed in DEV_SEEDS:
            res, eps, inter, D = _pipeline(fam, int(seed), AUDIT_T, return_raw=True)
            s = np.asarray(res["s"], float)
            susp = sorted(int(k) for k in range(D) if float(s[k]) >= float(AC_TAU))
            if not (res["audit"] and len(susp) >= 2 and int(res.get("n_pair_tests", 0)) > 0):
                continue
            clean = [k for k in range(D) if k not in susp]
            T = pdse.perm_max_abs_t(eps[:S.N_WINDOW], inter, susp, clean, lags=(1, 2),
                                    n_perm=N_PERM, seed=int(seed) + 7)
            if T.size:
                T_pool.append(T)
                act_runs += 1
        if not T_pool:
            print(f"m={m}: no active runs"); continue
        Tall = np.concatenate(T_pool)
        thr = float(np.quantile(Tall, 0.95))
        ver = [_pipeline(fam, int(sd), thr) for sd in DEV_SEEDS]
        n_act = sum(1 for r in ver if r["active"])
        fp = sum(r["fp_run"] for r in ver if r["active"])
        lo, hi = S.wilson(fp, n_act)
        out["by_m"][str(m)] = {
            "family": fam, "n_runs_active_perm": act_runs, "n_perm_total": int(Tall.size),
            "perm_q50": float(np.quantile(Tall, 0.5)), "perm_q95": thr,
            "perm_q99": float(np.quantile(Tall, 0.99)), "perm_max": float(Tall.max()),
            "threshold_t_m": thr,
            "dev_verify": {"n": len(DEV_SEEDS), "n_active": n_act,
                           "fp_runs": int(fp), "fwer_point": (fp / n_act if n_act else None),
                           "wilson95": [lo, hi]},
            "dev_runs": ver,
        }
        print(f"m={m} ({fam}): thr={thr:.4f} (q50={out['by_m'][str(m)]['perm_q50']:.2f}) | "
              f"dev verify active={n_act} fp={fp} fwer={out['by_m'][str(m)]['dev_verify']['fwer_point']} CI=[{lo:.3f},{hi:.3f}]")
    out["seconds"] = round(time.time() - started, 2)
    outp = ROOT / "runs" / "ax_math_00_24_statcal_calibration.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {outp} ({out['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
