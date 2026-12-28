#!/usr/bin/env python3
"""AX-MATH-00.24-STATCAL holdout 复核（协议 v1.1 §A4，只跑一次）。

按校准得到的 t_m 阈值（runs/ax_math_00_24_statcal_calibration.json），在 null holdout
（420001+1000i, i<20）上对 N0–N7 全族重跑完整流水线（audit_t=t_m，按族对应 m）。
输出 runs/ax_math_00_24_statcal_holdout.json。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import ax_math_00_24_statcal as S  # noqa: E402
from aionx.envs import null_families as nf  # noqa: E402

HOLDOUT_SEEDS = tuple(420001 + 1000 * i for i in range(20))


def main() -> int:
    cal = json.loads((ROOT / "runs" / "ax_math_00_24_statcal_calibration.json").read_text())
    thr = {int(k): float(v["threshold_t_m"]) for k, v in cal["by_m"].items()}
    started = time.time()
    out = {"milestone": "AX-MATH-00.24-STATCAL", "stage": "holdout", "thresholds": thr, "by_family": {}}
    for nm, sp in nf.SPECS.items():
        m = int(sp["m"])
        t = thr[m]
        recs = [S.run_seed(nm, int(sd), audit_t=t) for sd in HOLDOUT_SEEDS]
        su = S.summarize(recs)
        su["t_threshold_used"] = t
        out["by_family"][nm] = {"summary": su, "runs": recs}
        print(f"{nm} (m={m}, thr={t:.3f}): n={su['n_seeds']} active={su['n_active']} fp={su['fp_runs_active']} "
              f"FWER={su['fwer_active_point']} CI={su['fwer_active_wilson95']} max|t|mean={su['mean_max_abs_pair_t']:.2f}")
    out["seconds"] = round(time.time() - started, 2)
    outp = ROOT / "runs" / "ax_math_00_24_statcal_holdout.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", outp, out["seconds"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
