#!/usr/bin/env python3
"""AX-MATH-00.13 实验：预算受限的在线持续学习（BL-STREAM）
= 00.11 流式切换闭环（OCD-0.1 在线检测 + 16 被动窗口 + CTAA-0.1 残差自相关门）× 00.12 RCS-0.1（B=2 选题）。

协议：docs/ax_math_00_13_protocol.md（预注册）
六条臂（每种子、三阶段 P1/P2/P3）：
  - NO_ADAPT       ：结构停在 P1 适配结果（消融对照）；
  - ORACLE_CTAA    ：边界已知 + 全节点审计 B=8（00.11 参照上界）；
  - STREAM_CTAA    ：流式 + 全节点审计 B=8（00.11 基准，逐位对齐存档）；
  - ORACLE_RCS_B2  ：边界已知 + RCS-0.1 预算 B=2（分离「在线检测成本」与「选题预算成本」）；
  - STREAM_RCS_B2  ：流式 + RCS-0.1 预算 B=2（本里程碑主臂：预算受限的在线持续学习）；
  - STREAM_FIRST_B2：流式 + 固定选前两列 [0,1]（预算同为 2，但没有选题能力：证明「选哪两列」重要）。
三套种子：canon（3 个设计种子 101/201/301，设计探索公开用）/ dev（26 个，10001..12501）/
holdout（12 个，20001..31001，协议冻结前从未运行）。
输出：runs/ax_math_00_13_results.json
用法：python experiments/ax_math_00_13_stream_budget.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_11_stream as s11  # noqa: E402  （复用 metrics / scan_monitor / scan_detection / _inter_dict）
from aionx.envs.switching_confounded import (D, LAGS, PHASE_NAMES, phase_graph,  # noqa: E402
                                             sample_phase_passive, truth_mask)
from aionx.primitives.budget_ledger import BudgetLedger  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD, adapt_triggered  # noqa: E402
from aionx.primitives.change_audit_budget import (BUDGET, adapt_triggered_budget,  # noqa: E402
                                                  all_nodes_selector, first_nodes_selector)
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.ebce_active import audit_edges  # noqa: E402
from aionx.primitives.online_change import ALPHA, LOG_THRESHOLD, EWMAChangeDetector  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402

# ---- 预注册设定（docs/ax_math_00_13_protocol.md）----
NOISE = 0.1
T_EP = 200
N_WINDOW = 16
N_EXTRA = 8
PHASE_OFFSET = 1000
MONITOR_OFFSET = 3000
N_MONITOR = 16
ORACLE_INTER_BASE = 500
STREAM_INTER_BASE = 1500
STREAM_POOL = 48
DT_ALPHA = ALPHA
DT_THRESHOLD = LOG_THRESHOLD

CANON_SEEDS = (101, 201, 301)
DEV_SEEDS = tuple(range(10001, 12602, 100))
HOLDOUT_SEEDS = tuple(range(20001, 32002, 1000))

ARMS = ("NO_ADAPT", "ORACLE_CTAA", "STREAM_CTAA", "ORACLE_RCS_B2", "STREAM_RCS_B2",
        "STREAM_FIRST_B2")
STREAM_ARMS = ("STREAM_CTAA", "STREAM_RCS_B2", "STREAM_FIRST_B2")


def _rec(m: dict, res: dict) -> dict:
    out = dict(m)
    out.update({"audit": bool(res["audit"]), "used": res["used"],
                "n_intervention": int(res["n_intervention"]), "max_ac": float(res["max_ac"]),
                "picks": [int(x) for x in res.get("picks", [])]})
    return out


def _sum_stream(arm, sres, ledger) -> dict:
    """把一条流式臂的 stream 记录汇总成 00.11 风格结构（附加 picks 与预算账本）。"""
    det = sres["detections"]
    ad = sres["adaptations"]
    snap = ledger.snapshot()
    inter = int(sres["intervention_episodes"])
    total = int(sum(snap["steps"][f"{arm}:{p}"] for p in PHASE_NAMES))
    passive = int(sum(snap["episodes"][f"{arm}:{p}"] for p in PHASE_NAMES) - inter)
    return {"detections": det, "adaptations": ad, "monitor": sres["monitor"],
            "decisions": sres["decisions"], "intervention_episodes": inter,
            "post_switch_steps": sres["post_switch_steps"], "s0_P1": float(sres["s0_P1"]),
            "total_steps": total, "passive_episodes": passive,
            "budget_steps": {f"{arm}:{p}": int(snap["steps"][f"{arm}:{p}"]) for p in PHASE_NAMES},
            "budget_episodes": {f"{arm}:{p}": int(snap["episodes"][f"{arm}:{p}"]) for p in PHASE_NAMES}}


def _stream_arm(seed: int, arm: str, ledger: BudgetLedger, budget: int, selector) -> tuple:
    """跑一条流式臂（STREAM_CTAA / STREAM_RCS_B2 / STREAM_FIRST_B2，结构与 00.11 完全一致）。"""
    arm_metrics = {}
    infos = {}
    # --- P1：热身 16 条被动回合 + 一次触发式决策（种子与 00.11 相同） ---
    eps1 = sample_phase_passive(0, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed)
    inter1 = s11._inter_dict(0, STREAM_INTER_BASE)
    r1 = adapt_triggered_budget(None, eps1[:N_WINDOW], eps1[N_WINDOW:], inter1, D, lags=LAGS,
                                ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                budget=budget, selector=selector)
    S_cur = np.array(r1["S"], bool)
    L_cur = r1["learner"]
    arm_metrics["P1"] = _rec(s11.metrics(S_cur, truth_mask(phase_graph(0))), r1)
    picks1 = r1["picks"] if r1["audit"] else []
    used1 = list(eps1[:N_WINDOW]) + ([inter1[j][0] for j in picks1] if r1["audit"] else list(eps1[N_WINDOW:]))
    ledger.add(f"{arm}:P1", used1)
    S1 = S_cur.copy()
    infos["P1"] = {"window": list(eps1[:N_WINDOW]), "extra": list(eps1[N_WINDOW:]),
                   "inter": inter1, "start": 0, "S_prev": None}

    # --- 检测器在 P1 适配完成后武装，P1 平稳监测 16 条 ---
    detector = EWMAChangeDetector(alpha=DT_ALPHA, log_threshold=DT_THRESHOLD)
    base1 = s11._baseline_losses(L_cur, eps1[:N_WINDOW])
    s0_1 = detector.calibrate(base1)
    mon1 = sample_phase_passive(0, N_MONITOR, T_EP, NOISE, seed=seed + MONITOR_OFFSET)
    monitor_records = {"P1": s11.scan_monitor(detector, L_cur, mon1, base1)}
    detections, adaptations, decisions = {}, {}, [bool(r1["audit"])]
    inter_total = int(r1["n_intervention"])
    post_switch_steps = {}
    S_prev = S_cur

    for pi in (1, 2):
        pname = PHASE_NAMES[pi]
        eps_stream = sample_phase_passive(pi, STREAM_POOL, T_EP, NOISE, seed=seed + PHASE_OFFSET * pi)
        det = s11.scan_detection(detector, L_cur, eps_stream)
        detections[pname] = det
        if det["detected"]:
            start = det["episode_index"] + 1
            window = eps_stream[start:start + N_WINDOW]
            extra = eps_stream[start + N_WINDOW:start + N_WINDOW + N_EXTRA]
            inter = s11._inter_dict(pi, STREAM_INTER_BASE)
            infos[pname] = {"window": list(window), "extra": list(extra), "inter": inter,
                            "start": int(start), "S_prev": np.array(S_prev, bool).copy()}
            rr = adapt_triggered_budget(S_prev, window, extra, inter, D, lags=LAGS,
                                        ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                        budget=budget, selector=selector)
            S_new = np.array(rr["S"], bool)
            S_prev = S_new.copy()
            L_cur = rr["learner"]
            arm_metrics[pname] = _rec(s11.metrics(S_new, truth_mask(phase_graph(pi))), rr)
            decisions.append(bool(rr["audit"]))
            inter_total += int(rr["n_intervention"])
            fired = bool(rr["audit"])
            picks = rr["picks"] if fired else []
            step_eq = int(start + N_WINDOW + (len(picks) if fired else N_EXTRA))
            post_switch_steps[pname] = step_eq * T_EP
            resume = start + N_WINDOW + (0 if fired else N_EXTRA)
            used_eps = list(eps_stream[:start]) + list(window) + (
                [inter[j][0] for j in picks] if fired else list(extra))
            ledger.add(f"{arm}:{pname}", used_eps)
            adaptations[pname] = {
                "start_episode": int(start), "fired": fired,
                "n_intervention": int(rr["n_intervention"]), "max_ac": float(rr["max_ac"]),
                "picks": [int(x) for x in picks],
                "post_switch_steps": post_switch_steps[pname],
                "step_equivalents": step_eq,
                "consumed_passive_stream_episodes": int(resume),
                "exact_flow_detected_step": det["raw_steps"],
            }
            base_eps = window if fired else (list(window) + list(extra))
            base = s11._baseline_losses(L_cur, base_eps)
            detector.calibrate(base)
            mon = eps_stream[resume:resume + N_MONITOR]
            monitor_records[pname] = s11.scan_monitor(detector, L_cur, mon, base)
        else:
            arm_metrics[pname] = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                                  "fp": 15, "fn": 15, "n_edges": 15, "tp": 0,
                                  "audit": False, "used": "none", "n_intervention": 0,
                                  "max_ac": 0.0, "picks": [], "detected": False}
            decisions.append(False)
            post_switch_steps[pname] = None
    sres = {"detections": detections, "adaptations": adaptations, "monitor": monitor_records,
            "decisions": decisions, "intervention_episodes": int(inter_total),
            "post_switch_steps": post_switch_steps, "s0_P1": float(s0_1)}
    return arm_metrics, sres, S1, infos


def _pair_bound(info: dict, truth) -> dict:
    """诊断（非假设）：在 P3 流式窗口上穷举 C(8,2)=28 个源列对，给出 B=2 选题的上界与随机期望。

    暖启动结构 = 该流式臂 P3 适配前的 S_prev（与 STREAM_RCS_B2 实际所用完全相同）；同一窗口/干预回合。
    """
    learner = EBCELearner(D, lags=LAGS)
    if info["S_prev"] is not None:
        learner.S = np.array(info["S_prev"], bool)
    learner.fit(list(info["window"]))
    base = s11.metrics(learner.S, truth)["f1"]
    f1s = {}
    for a, b in combinations(range(D), 2):
        S2, _ = audit_edges(learner, {a: list(info["inter"][a]), b: list(info["inter"][b])})
        f1s[f"{a},{b}"] = float(s11.metrics(S2, truth)["f1"])
    best_pair = max(f1s.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return {"passive_f1": float(base), "best_pair": best_pair,
            "best_f1": float(f1s[best_pair]), "mean_f1": float(np.mean(list(f1s.values()))),
            "n_pairs": len(f1s)}


def run_seed(seed: int, verbose: bool = False) -> dict:
    ledger = BudgetLedger()
    arms = {a: {} for a in ARMS}
    streams = {}

    # ================= 1) ORACLE_CTAA：边界已知 + 全节点审计 B=8（00.11 参照上界） =================
    S_prev = None
    oracle_decisions, oracle_ac = [], []
    for pi, pname in enumerate(PHASE_NAMES):
        eps24 = sample_phase_passive(pi, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed + PHASE_OFFSET * pi)
        window, extra = eps24[:N_WINDOW], eps24[N_WINDOW:]
        inter = s11._inter_dict(pi, ORACLE_INTER_BASE)
        res = adapt_triggered(S_prev, window, extra, inter, D, lags=LAGS,
                              ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD)
        S_new = np.array(res["S"], bool)
        S_prev = S_new.copy()
        m = _rec(s11.metrics(S_new, truth_mask(phase_graph(pi))), res)
        m["picks"] = list(range(D)) if res["audit"] else []
        arms["ORACLE_CTAA"][pname] = m
        oracle_decisions.append(bool(res["audit"]))
        oracle_ac.append(float(res["max_ac"]))
        used_eps = list(window) + ([inter[j][0] for j in range(D)] if res["audit"] else list(extra))
        ledger.add(f"ORACLE_CTAA:{pname}", used_eps)

    # ================= 2) ORACLE_RCS_B2：边界已知 + RCS-0.1 预算 B=2 =================
    S_prev = None
    for pi, pname in enumerate(PHASE_NAMES):
        eps24 = sample_phase_passive(pi, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed + PHASE_OFFSET * pi)
        window, extra = eps24[:N_WINDOW], eps24[N_WINDOW:]
        inter = s11._inter_dict(pi, ORACLE_INTER_BASE)
        res = adapt_triggered_budget(S_prev, window, extra, inter, D, lags=LAGS,
                                     ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                     budget=BUDGET, selector=None)
        S_new = np.array(res["S"], bool)
        S_prev = S_new.copy()
        arms["ORACLE_RCS_B2"][pname] = _rec(s11.metrics(S_new, truth_mask(phase_graph(pi))), res)
        picks = res["picks"] if res["audit"] else []
        used_eps = list(window) + ([inter[j][0] for j in picks] if res["audit"] else list(extra))
        ledger.add(f"ORACLE_RCS_B2:{pname}", used_eps)

    # ================= 3) 三条流式臂 =================
    arm_metrics_ctaa, sres_ctaa, S1, _ = _stream_arm(seed, "STREAM_CTAA", ledger, D, all_nodes_selector)
    arms["STREAM_CTAA"] = arm_metrics_ctaa
    streams["STREAM_CTAA"] = _sum_stream("STREAM_CTAA", sres_ctaa, ledger)

    arm_metrics_rcs, sres_rcs, _, infos_rcs = _stream_arm(seed, "STREAM_RCS_B2", ledger, BUDGET, None)
    arms["STREAM_RCS_B2"] = arm_metrics_rcs
    streams["STREAM_RCS_B2"] = _sum_stream("STREAM_RCS_B2", sres_rcs, ledger)

    arm_metrics_first, sres_first, _, _ = _stream_arm(seed, "STREAM_FIRST_B2", ledger, BUDGET,
                                                      first_nodes_selector)
    arms["STREAM_FIRST_B2"] = arm_metrics_first
    streams["STREAM_FIRST_B2"] = _sum_stream("STREAM_FIRST_B2", sres_first, ledger)

    # 诊断（非假设）：P1 / P3 流式窗口上 B=2 的 28 对穷举上界（与 STREAM_RCS_B2 同窗口/同结构暖启动）
    pair_bound = {"P1": _pair_bound(infos_rcs["P1"], truth_mask(phase_graph(0)))}
    if "P3" in infos_rcs:
        pair_bound["P3"] = _pair_bound(infos_rcs["P3"], truth_mask(phase_graph(2)))

    # ================= 4) NO_ADAPT：结构停在 STREAM_CTAA 的 P1 适配结果 =================
    for pi, pname in enumerate(PHASE_NAMES):
        m = s11.metrics(S1, truth_mask(phase_graph(pi)))
        m.update({"audit": False, "used": "none", "n_intervention": 0, "max_ac": 0.0, "picks": []})
        arms["NO_ADAPT"][pname] = m

    snap = ledger.snapshot()
    oracle_total = int(sum(snap["steps"][f"ORACLE_CTAA:{p}"] for p in PHASE_NAMES))
    streams["ORACLE_CTAA"] = {
        "decisions": oracle_decisions, "ac": oracle_ac,
        "intervention_episodes": int(sum(arms["ORACLE_CTAA"][p]["n_intervention"] for p in PHASE_NAMES)),
        "passive_episodes": int(sum(snap["episodes"][f"ORACLE_CTAA:{p}"] for p in PHASE_NAMES)
                                - sum(arms["ORACLE_CTAA"][p]["n_intervention"] for p in PHASE_NAMES)),
        "total_steps": oracle_total,
        "budget_steps": {f"ORACLE_CTAA:{p}": int(snap["steps"][f"ORACLE_CTAA:{p}"]) for p in PHASE_NAMES},
        "budget_episodes": {f"ORACLE_CTAA:{p}": int(snap["episodes"][f"ORACLE_CTAA:{p}"]) for p in PHASE_NAMES}}
    streams["ORACLE_RCS_B2"] = {
        "decisions": [bool(arms["ORACLE_RCS_B2"][p]["audit"]) for p in PHASE_NAMES],
        "ac": [float(arms["ORACLE_RCS_B2"][p]["max_ac"]) for p in PHASE_NAMES],
        "intervention_episodes": int(sum(arms["ORACLE_RCS_B2"][p]["n_intervention"] for p in PHASE_NAMES)),
        "passive_episodes": int(sum(snap["episodes"][f"ORACLE_RCS_B2:{p}"] for p in PHASE_NAMES)
                                - sum(arms["ORACLE_RCS_B2"][p]["n_intervention"] for p in PHASE_NAMES)),
        "total_steps": int(sum(snap["steps"][f"ORACLE_RCS_B2:{p}"] for p in PHASE_NAMES)),
        "budget_steps": {f"ORACLE_RCS_B2:{p}": int(snap["steps"][f"ORACLE_RCS_B2:{p}"]) for p in PHASE_NAMES},
        "budget_episodes": {f"ORACLE_RCS_B2:{p}": int(snap["episodes"][f"ORACLE_RCS_B2:{p}"]) for p in PHASE_NAMES}}

    finite = bool(all(np.isfinite(arms[a][p][k]) for a in ARMS for p in PHASE_NAMES
                      for k in ("precision", "recall", "f1"))
                  and all(np.isfinite(v) for v in streams["STREAM_RCS_B2"]["post_switch_steps"].values()
                          if v is not None)
                  and all(np.isfinite(r["max_abs_z"]) for r in streams["STREAM_RCS_B2"]["monitor"].values()))
    out = {"arms": arms, "streams": streams, "pair_bound": pair_bound, "finite": finite}
    if verbose:
        print(f"[seed {seed}] " + " | ".join(
            f"{arm}:P3 F1={arms[arm]['P3']['f1']:.3f} picks={arms[arm]['P3']['picks']}"
            for arm in ("STREAM_CTAA", "STREAM_RCS_B2", "STREAM_FIRST_B2")))
    return out


def _summarize(by_seed: dict, seeds) -> dict:
    seeds_s = [str(s) for s in seeds]
    mean_f1, perfect, inter, total = {}, {}, {}, {}
    for arm in ARMS:
        mean_f1[arm] = {p: float(np.mean([by_seed[s]["arms"][arm][p]["f1"] for s in seeds_s]))
                        for p in PHASE_NAMES}
        perfect[arm] = {p: int(sum(1 for s in seeds_s
                                   if by_seed[s]["arms"][arm][p]["precision"] == 1.0
                                   and by_seed[s]["arms"][arm][p]["recall"] == 1.0))
                        for p in PHASE_NAMES}
        inter[arm] = float(np.mean([sum(by_seed[s]["arms"][arm][p]["n_intervention"]
                                        for p in PHASE_NAMES) for s in seeds_s]))
        if arm == "NO_ADAPT":
            total[arm] = 0.0
        else:
            total[arm] = float(np.mean([by_seed[s]["streams"][arm]["total_steps"] for s in seeds_s]))
    diffs = {}
    for arm in ARMS:
        if arm in ("STREAM_CTAA", "NO_ADAPT"):
            continue
        diffs[arm] = {p: mean_f1[arm][p] - mean_f1["STREAM_CTAA"][p] for p in PHASE_NAMES}
    return {"n_seeds": len(seeds), "mean_f1": mean_f1, "perfect": perfect,
            "intervention_episodes": inter, "total_steps": total, "diffs_vs_STREAM_CTAA": diffs}


def run_experiment(seeds=None, verbose: bool = False) -> dict:
    started = time.time()
    by_canon, by_dev, by_holdout = {}, {}, {}
    sd_canon = seeds["canon"] if seeds else CANON_SEEDS
    sd_dev = seeds["dev"] if seeds else DEV_SEEDS
    sd_holdout = seeds["holdout"] if seeds else HOLDOUT_SEEDS
    for name, sd_list, bucket in (("canon", sd_canon, by_canon), ("dev", sd_dev, by_dev),
                                  ("holdout", sd_holdout, by_holdout)):
        for sd in sd_list:
            bucket[str(sd)] = run_seed(int(sd), verbose=verbose)
    return {
        "milestone": "AX-MATH-00.13",
        "kind": "budget_streamed_continual_learning",
        "hyper": {
            "noise": NOISE, "T_ep": T_EP, "n_window": N_WINDOW, "n_extra": N_EXTRA,
            "budget": BUDGET, "phase_offset": PHASE_OFFSET, "monitor_offset": MONITOR_OFFSET,
            "n_monitor": N_MONITOR, "oracle_inter_base": ORACLE_INTER_BASE,
            "stream_inter_base": STREAM_INTER_BASE, "stream_pool": STREAM_POOL,
            "dt_alpha": DT_ALPHA, "dt_threshold": DT_THRESHOLD,
            "ac_threshold": AC_THRESHOLD, "audit_threshold": AUDIT_THRESHOLD,
            "ac_tau": AC_TAU, "cov_bonus": COV_BONUS, "temp": TEMP,
            "canon_seeds": list(CANON_SEEDS), "dev_seeds": list(DEV_SEEDS),
            "holdout_seeds": list(HOLDOUT_SEEDS),
            "phases": list(PHASE_NAMES), "arms": list(ARMS), "D": D, "lags": list(LAGS),
        },
        "by_canon": by_canon, "by_dev": by_dev, "by_holdout": by_holdout,
        "summary": {"canon": _summarize(by_canon, sd_canon),
                    "dev": _summarize(by_dev, sd_dev),
                    "holdout": _summarize(by_holdout, sd_holdout)},
        "seconds": round(time.time() - started, 2),
    }


def main() -> int:
    res = run_experiment(verbose=False)
    out = ROOT / "runs" / "ax_math_00_13_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in res["summary"].items():
        print(f"== {k} (n={v['n_seeds']}) ==")
        for arm in ARMS:
            print(f"  {arm:16s} " + " | ".join(
                f"{p}: {v['mean_f1'][arm][p]:.4f} (perfect {v['perfect'][arm][p]}/{v['n_seeds']})"
                for p in PHASE_NAMES) + f" | inter={v['intervention_episodes'][arm]:.1f} total_steps={v['total_steps'][arm]:.0f}")
    print(f"\n写入: {out}  ({res['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())