#!/usr/bin/env python3
"""AX-MATH-00.10 实验：变化触发的主动审计（CTAA-0.1）在混杂开关切换流上的预算对照。

协议：docs/ax_math_00_10_protocol.md（预注册）
基准：H10 三阶段切换（P1 混杂开 → P2 混杂关 → P3 混杂开，结构每阶段都变）
三条策略臂（每阶段同样花 24 回合 = 4800 步，总 72 回合 = 14400 步）：
  - PASSIVE   ：24 条被动回合（16 窗口 + 8 追加，暖启动 EBCE）；
  - ALWAYS    ：16 条被动 + 8 条干预回合全节点审计（00.8 EBCEA-0.1，阈值 10.0）；
  - TRIGGERED ：16 条被动窗口 → 残差自相关门（阈值 0.15）→ 门开则 8 条干预审计，门不开则 8 条追加被动。
输出：runs/ax_math_00_10_results.json
用法：python experiments/ax_math_00_10_switch.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.envs.switching_confounded import (D, LAGS, PHASE_NAMES, phase_graph,  # noqa: E402
                                              sample_phase_interventional, sample_phase_passive,
                                              truth_mask)
from aionx.primitives.budget_ledger import BudgetLedger  # noqa: E402
from aionx.primitives.change_audit import (AC_THRESHOLD, AUDIT_THRESHOLD,  # noqa: E402
                                          adapt_triggered, confound_trigger)
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import audit_edges, refit_with_structure  # noqa: E402

# ---- 预注册设定（docs/ax_math_00_10_protocol.md）----
NOISE = 0.1
T_EP = 200
A_SEEDS = (101, 201, 301)
PRIMARY_A_SEED = 101
N_WINDOW = 16           # 每阶段切换后的被动窗口（三臂共用）
N_EXTRA = 8             # 追加预算：8 条干预回合 或 8 条被动回合
INTER_SEED_BASE = 500   # P1 干预种子 500+j 与 00.8 完全一致（跨里程碑基准可比）
HELD_SEED_BASE = 900    # held-out 预测回合种子（每阶段 900 + 100*pi）
PHASE_OFFSET = 1000     # 阶段 pi 的被动种子 = seed + PHASE_OFFSET*pi（P1 = seed，与 00.8 一致）
ARMS = ("PASSIVE", "ALWAYS", "TRIGGERED")


def metrics(S, T) -> dict:
    S = np.asarray(S, bool)
    T = np.asarray(T, bool)
    tp = int((S & T).sum())
    p = tp / int(S.sum()) if int(S.sum()) > 0 else 0.0
    r = tp / int(T.sum())
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": float(p), "recall": float(r), "f1": float(f1),
            "n_edges": int(S.sum()), "tp": tp,
            "fp": int((S & ~T).sum()), "fn": int((~S & T).sum())}


def heldout_nmse(S, episodes) -> float:
    """给定结构 S，在给定被动回合上闭式重估权重，再在 held-out 回合上算 pooled NMSE。"""
    base = EBCELearner(D, lags=LAGS)
    model = refit_with_structure(base, S, episodes)
    num = 0.0
    den = 0.0
    for e in episodes:
        e = np.asarray(e, float)
        pred = model.predict_episodes([e])[0]
        num += float(np.nansum((e[1:] - pred[1:]) ** 2))
        den += float(np.sum(e[1:] ** 2))
    return float(num / den)


def _audit_log_summary(log, S_true) -> dict:
    if log is None:
        return {}
    true_d = [log[(0, i, j)] for i in range(D) for j in range(D)
              if i != j and bool(S_true[0, i, j])]
    non_d = [log[(0, i, j)] for i in range(D) for j in range(D)
             if i != j and not bool(S_true[0, i, j])]
    return {"min_true_delta": float(min(true_d)), "max_nonedge_delta": float(max(non_d)),
            "n_entries": int(len(log))}


def run_seed(seed: int, verbose: bool = True) -> dict:
    """一个被动种子上的三阶段 × 三策略臂。"""
    # ---------- 预先生成每阶段数据（三臂共用同一批被动窗口/追加/干预/held-out） ----------
    data = []
    for pi, pname in enumerate(PHASE_NAMES):
        eps24 = sample_phase_passive(pi, N_WINDOW + N_EXTRA, T_EP, NOISE,
                                     seed=seed + PHASE_OFFSET * pi)
        passive = eps24[:N_WINDOW]
        extra = eps24[N_WINDOW:]
        inter = {j: [sample_phase_interventional(pi, j, T_EP, NOISE,
                                                 seed=INTER_SEED_BASE + 100 * pi + j)[0]]
                 for j in range(D)}
        held = sample_phase_passive(pi, 8, T_EP, NOISE, seed=HELD_SEED_BASE + 100 * pi)
        data.append({"name": pname, "eps24": eps24, "passive": passive, "extra": extra,
                     "inter": inter, "held": held, "S_true": truth_mask(phase_graph(pi))})

    arms_out = {a: {} for a in ARMS}
    ac_max_out = {a: [] for a in ARMS}
    decisions = {a: [] for a in ARMS}
    ledger = BudgetLedger()

    for arm in ARMS:
        S_prev = None
        for ph in data:
            pname, passive, extra, inter = ph["name"], ph["passive"], ph["extra"], ph["inter"]
            L = EBCELearner(D, lags=LAGS)
            if S_prev is not None:
                L.S = np.array(S_prev, dtype=bool)
            L.fit(passive)
            _, ac = confound_trigger(L, passive, ac_threshold=AC_THRESHOLD)
            ac_max_out[arm].append(float(np.max(ac)))
            audit_log = None
            if arm == "PASSIVE":
                L.fit(list(passive) + list(extra))
                S_final = np.array(L.S, dtype=bool)
                used, n_inter, fired = "passive", 0, False
                used_eps = ph["eps24"]
            elif arm == "ALWAYS":
                S_final, log = audit_edges(L, inter, threshold=AUDIT_THRESHOLD)
                S_final = np.array(S_final, dtype=bool)
                audit_log = log
                used, n_inter, fired = "intervention", len(inter), True
                used_eps = list(passive) + [inter[j][0] for j in range(D)]
            else:  # TRIGGERED
                res = adapt_triggered(S_prev, passive, extra, inter, D, lags=LAGS,
                                      ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD)
                S_final = np.array(res["S"], dtype=bool)
                fired, used, n_inter = bool(res["audit"]), res["used"], int(res["n_intervention"])
                if used == "intervention":
                    audit_log = {tuple(int(x) for x in k.split(",")): v for k, v in res["audit_log"].items()}
                    used_eps = list(passive) + [inter[j][0] for j in range(D)]
                else:
                    used_eps = list(passive) + list(extra)
            S_prev = S_final.copy()
            m = metrics(S_final, ph["S_true"])
            m.update({"audit": fired, "used": used, "n_intervention": n_inter,
                      "max_ac": float(ac_max_out[arm][-1]),
                      "audit_log_summary": _audit_log_summary(audit_log, ph["S_true"]),
                      "nmse_heldout": heldout_nmse(S_final, ph["eps24"])})
            arms_out[arm][pname] = m
            decisions[arm].append(fired)
            ledger.add(f"{arm}:{pname}", used_eps)
        if verbose:
            print(f"[seed {seed}] {arm:9s} " + " | ".join(
                f"{p}:F1={arms_out[arm][p]['f1']:.3f}"
                f"(FP{arms_out[arm][p]['fp']},FN{arms_out[arm][p]['fn']})"
                f"{'*' if arms_out[arm][p]['audit'] else ''}" for p in PHASE_NAMES))

    snap = ledger.snapshot()
    per_phase = {p: {a: int(snap["steps"][f"{a}:{p}"]) for a in ARMS} for p in PHASE_NAMES}
    total_steps = {a: int(sum(snap["steps"][f"{a}:{p}"] for p in PHASE_NAMES)) for a in ARMS}
    n_inter = {a: int(sum(arms_out[a][p]["n_intervention"] for p in PHASE_NAMES)) for a in ARMS}
    n_passive = {a: int(snap["episodes"][f"{a}:P1"] + snap["episodes"][f"{a}:P2"]
                        + snap["episodes"][f"{a}:P3"] - n_inter[a]) for a in ARMS}
    finite = bool(all(np.isfinite(arms_out[a][p]["f1"])
                      and np.isfinite(arms_out[a][p]["nmse_heldout"])
                      for a in ARMS for p in PHASE_NAMES))
    return {
        "arms": arms_out,
        "decisions": decisions,
        "ac_max": ac_max_out,
        "budget": snap,
        "budget_checks": {
            "steps_per_phase": per_phase,
            "steps_equal_per_phase": bool(all(len(set(v.values())) == 1 for v in per_phase.values())),
            "total_steps": total_steps,
            "steps_equal_total": bool(len(set(total_steps.values())) == 1),
            "intervention_episodes": n_inter,
            "passive_episodes": n_passive,
            "expected_steps_per_phase": (N_WINDOW + N_EXTRA) * T_EP,
        },
        "finite": finite,
    }


def run_experiment(verbose: bool = True) -> dict:
    started = time.time()
    by_seed = {}
    for seed in A_SEEDS:
        by_seed[str(seed)] = run_seed(seed, verbose=verbose)
    out = {
        "milestone": "AX-MATH-00.10",
        "kind": "ctaa_switch_experiment",
        "hyper": {
            "noise_std": NOISE, "t_ep": T_EP, "n_window": N_WINDOW, "n_extra": N_EXTRA,
            "a_seeds": list(A_SEEDS), "phase_offset": PHASE_OFFSET,
            "inter_seed_base": INTER_SEED_BASE, "held_seed_base": HELD_SEED_BASE,
            "ac_threshold": AC_THRESHOLD, "audit_threshold": AUDIT_THRESHOLD,
            "phases": list(PHASE_NAMES), "arms": list(ARMS),
            "d": D, "lags": list(LAGS),
        },
        "by_seed": by_seed,
        "seconds": round(time.time() - started, 2),
    }
    return out


def main() -> int:
    res = run_experiment(verbose=True)
    out = ROOT / "runs" / "ax_math_00_10_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入: {out}  ({res['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())