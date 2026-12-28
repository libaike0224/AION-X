#!/usr/bin/env python3
"""AX-MATH-00.15 实验：ABP-0.2 + EFP-0.1 —— 停止判据收严 + 扩张补齐疑点列 + 证据地板剪枝（CTAA-0.4）。

= 00.14 ABP-0.1（门 → 第一轮 RCS B0=2 → 干净父边认证 → 沉默则扩张剩余干净列）
  + 停止判据条件 (ii)（T_high 不许有「源列未审计」的已接受入边）
  + 扩张集合补「疑点列」（带着指向 T_high 的未审计已接受边的源列，如混杂列 6/7 的 6→7）
  + 可选 EFP-0.1（`prune_delta`：对未审计列迭代删除被动 BIC 余量 < δ 的交叉边，δ=0 关闭）。

协议：docs/ax_math_00_15_protocol.md（预注册）
七条臂（每种子、三阶段 P1/P2/P3）：
  - NO_ADAPT        ：结构停在 P1 适配结果（消融对照）；
  - STREAM_CTAA     ：流式 + 全节点审计 B=8（00.11 基准，逐位对齐存档）；
  - STREAM_RCS_B2   ：流式 + RCS-0.1 固定 B=2（00.13 主臂）；
  - STREAM_ABP      ：流式 + ABP-0.1（00.14 主臂，连续性对照）；
  - STREAM_ABP2     ：流式 + ABP-0.2（δ=0，不用 EFP：消融）；
  - STREAM_ABP2_EFP ：流式 + ABP-0.2 + EFP-0.1（δ=10.0，**本里程碑主臂**）；
  - ORACLE_ABP2_EFP ：边界已知 + ABP-0.2 + EFP-0.1（分离在线检测成本）。
三套种子：canon 101/201/301（设计集）/ dev 60001..62501 步长 100（26 个，全新）/
holdout 70001..81001 步长 1000（12 个，全新，协议冻结前从未运行）。
输出：runs/ax_math_00_15_results.json
用法：python experiments/ax_math_00_15_abp2_efp.py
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

import ax_math_00_11_stream as s11  # noqa: E402
from aionx.envs.switching_confounded import (D, LAGS, PHASE_NAMES, phase_graph,  # noqa: E402
                                             sample_phase_passive, truth_mask)
from aionx.primitives.adaptive_budget import adapt_triggered_adaptive  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import (PRUNE_DELTA, adapt_triggered_adaptive_v2)  # noqa: E402
from aionx.primitives.budget_ledger import BudgetLedger  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.primitives.change_audit_budget import (BUDGET, adapt_triggered_budget,  # noqa: E402
                                                  all_nodes_selector)
from aionx.primitives.online_change import ALPHA, LOG_THRESHOLD, EWMAChangeDetector  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402

# ---- 预注册设定（docs/ax_math_00_15_protocol.md）----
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
B0 = 2

CANON_SEEDS = (101, 201, 301)
DEV_SEEDS = tuple(60001 + 100 * i for i in range(26))
HOLDOUT_SEEDS = tuple(70001 + 1000 * i for i in range(12))

ARMS = ("NO_ADAPT", "STREAM_CTAA", "STREAM_RCS_B2", "STREAM_ABP", "STREAM_ABP2",
        "STREAM_ABP2_EFP", "ORACLE_ABP2_EFP")
STREAM_ARMS = ("STREAM_CTAA", "STREAM_RCS_B2", "STREAM_ABP", "STREAM_ABP2", "STREAM_ABP2_EFP")
V2_ARMS = ("STREAM_ABP2", "STREAM_ABP2_EFP", "ORACLE_ABP2_EFP")
PHASES = ("P1", "P2", "P3")


def _rec(m: dict, res: dict) -> dict:
    out = dict(m)
    out.update({"audit": bool(res["audit"]), "used": res["used"],
                "n_intervention": int(res["n_intervention"]), "max_ac": float(res["max_ac"]),
                "picks": [int(x) for x in res.get("picks", [])]})
    if "stage" in res:
        out.update({"stage": res["stage"],
                    "picks_round1": [int(x) for x in res.get("picks_round1", [])],
                    "picks_expanded": [int(x) for x in res.get("picks_expanded", [])],
                    "certified_round1": res.get("certified_round1"),
                    "additions_high_ac": int(res.get("additions_high_ac", 0)),
                    "ac": [float(x) for x in res.get("ac", [])]})
    return out


def _rec_v2(m: dict, res: dict) -> dict:
    out = _rec(m, res)
    out.update({"unverified_round1": res.get("unverified_round1", []),
                "doubt_cols": [int(x) for x in res.get("doubt_cols", [])],
                "n_pruned": int(res.get("n_pruned", 0))})
    return out


def _sum_stream(arm, sres, ledger) -> dict:
    snap = ledger.snapshot()
    inter = int(sres["intervention_episodes"])
    total = int(sum(snap["steps"][f"{arm}:{p}"] for p in PHASE_NAMES))
    passive = int(sum(snap["episodes"][f"{arm}:{p}"] for p in PHASE_NAMES) - inter)
    return {"detections": sres["detections"], "adaptations": sres["adaptations"],
            "monitor": sres["monitor"], "decisions": sres["decisions"],
            "intervention_episodes": inter, "post_switch_steps": sres["post_switch_steps"],
            "s0_P1": float(sres["s0_P1"]), "total_steps": total, "passive_episodes": passive,
            "budget_steps": {f"{arm}:{p}": int(snap["steps"][f"{arm}:{p}"]) for p in PHASE_NAMES},
            "budget_episodes": {f"{arm}:{p}": int(snap["episodes"][f"{arm}:{p}"]) for p in PHASE_NAMES}}


def _run_adapter(arm: str, prev_S, window, extra, inter):
    """按臂名调用对应原语（同一套常数）。返回 (res, is_v2)。"""
    if arm == "STREAM_CTAA":
        return adapt_triggered_budget(prev_S, window, extra, inter, D, lags=LAGS,
                                      ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                      budget=D, selector=all_nodes_selector), False
    if arm == "STREAM_RCS_B2":
        return adapt_triggered_budget(prev_S, window, extra, inter, D, lags=LAGS,
                                      ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                      budget=BUDGET, selector=None), False
    if arm == "STREAM_ABP":
        return adapt_triggered_adaptive(prev_S, window, extra, inter, D, lags=LAGS,
                                        ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                        budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP), True
    if arm == "STREAM_ABP2":
        return adapt_triggered_adaptive_v2(prev_S, window, extra, inter, D, lags=LAGS,
                                           ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=0.0), True
    if arm in ("STREAM_ABP2_EFP", "ORACLE_ABP2_EFP"):
        return adapt_triggered_adaptive_v2(prev_S, window, extra, inter, D, lags=LAGS,
                                           ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=PRUNE_DELTA), True
    raise ValueError(arm)


def _stream_arm(seed: int, arm: str, ledger: BudgetLedger) -> tuple:
    arm_metrics = {}
    eps1 = sample_phase_passive(0, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed)
    inter1 = s11._inter_dict(0, STREAM_INTER_BASE)
    r1, is_v2 = _run_adapter(arm, None, eps1[:N_WINDOW], eps1[N_WINDOW:], inter1)
    S_cur = np.array(r1["S"], bool)
    L_cur = r1["learner"]
    arm_metrics["P1"] = (_rec_v2 if is_v2 else _rec)(s11.metrics(S_cur, truth_mask(phase_graph(0))), r1)
    picks1 = r1["picks"] if r1["audit"] else []
    used1 = list(eps1[:N_WINDOW]) + ([inter1[j][0] for j in picks1] if r1["audit"] else list(eps1[N_WINDOW:]))
    ledger.add(f"{arm}:P1", used1)
    S1 = S_cur.copy()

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
            rr, is_v2 = _run_adapter(arm, S_prev, window, extra, inter)
            S_new = np.array(rr["S"], bool)
            S_prev = S_new.copy()
            L_cur = rr["learner"]
            arm_metrics[pname] = (_rec_v2 if is_v2 else _rec)(s11.metrics(S_new, truth_mask(phase_graph(pi))), rr)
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
                "stage": rr.get("stage"), "picks_round1": [int(x) for x in rr.get("picks_round1", [])],
                "picks_expanded": [int(x) for x in rr.get("picks_expanded", [])],
                "certified_round1": rr.get("certified_round1"),
                "unverified_round1": rr.get("unverified_round1"),
                "doubt_cols": rr.get("doubt_cols"),
                "n_pruned": int(rr.get("n_pruned", 0)),
                "post_switch_steps": post_switch_steps[pname],
                "step_equivalents": int(step_eq),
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
    return arm_metrics, sres, S1


def run_seed(seed: int, verbose: bool = False) -> dict:
    ledger = BudgetLedger()
    arms = {a: {} for a in ARMS}
    streams = {}

    # ================= 1) ORACLE_ABP2_EFP（边界已知 + ABP-0.2 + EFP-0.1） =================
    S_prev = None
    for pi, pname in enumerate(PHASE_NAMES):
        eps24 = sample_phase_passive(pi, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed + PHASE_OFFSET * pi)
        window, extra = eps24[:N_WINDOW], eps24[N_WINDOW:]
        inter = s11._inter_dict(pi, ORACLE_INTER_BASE)
        res, _ = _run_adapter("ORACLE_ABP2_EFP", S_prev, window, extra, inter)
        S_new = np.array(res["S"], bool)
        S_prev = S_new.copy()
        arms["ORACLE_ABP2_EFP"][pname] = _rec_v2(s11.metrics(S_new, truth_mask(phase_graph(pi))), res)
        picks = res["picks"] if res["audit"] else []
        used_eps = list(window) + ([inter[j][0] for j in picks] if res["audit"] else list(extra))
        ledger.add(f"ORACLE_ABP2_EFP:{pname}", used_eps)

    # ================= 2) 五条流式臂 =================
    S1_ctaa = None
    for arm in STREAM_ARMS:
        am, sr, S1 = _stream_arm(seed, arm, ledger)
        arms[arm] = am
        streams[arm] = _sum_stream(arm, sr, ledger)
        if arm == "STREAM_CTAA":
            S1_ctaa = S1

    # ================= 3) NO_ADAPT（结构停在 STREAM_CTAA 的 P1 适配结果） =================
    for pi, pname in enumerate(PHASE_NAMES):
        m = s11.metrics(S1_ctaa, truth_mask(phase_graph(pi)))
        m.update({"audit": False, "used": "none", "n_intervention": 0, "max_ac": 0.0, "picks": []})
        arms["NO_ADAPT"][pname] = m

    snap = ledger.snapshot()
    a = "ORACLE_ABP2_EFP"
    streams[a] = {
        "decisions": [bool(arms[a][p]["audit"]) for p in PHASE_NAMES],
        "ac": [float(arms[a][p]["max_ac"]) for p in PHASE_NAMES],
        "intervention_episodes": int(sum(arms[a][p]["n_intervention"] for p in PHASE_NAMES)),
        "passive_episodes": int(sum(snap["episodes"][f"{a}:{p}"] for p in PHASE_NAMES)
                                - sum(arms[a][p]["n_intervention"] for p in PHASE_NAMES)),
        "total_steps": int(sum(snap["steps"][f"{a}:{p}"] for p in PHASE_NAMES)),
        "budget_steps": {f"{a}:{p}": int(snap["steps"][f"{a}:{p}"]) for p in PHASE_NAMES},
        "budget_episodes": {f"{a}:{p}": int(snap["episodes"][f"{a}:{p}"]) for p in PHASE_NAMES}}

    finite = bool(all(np.isfinite(arms[x][p][k]) for x in ARMS for p in PHASE_NAMES
                      for k in ("precision", "recall", "f1"))
                  and all(np.isfinite(v) for v in streams["STREAM_ABP2_EFP"]["post_switch_steps"].values()
                          if v is not None)
                  and all(np.isfinite(r["max_abs_z"]) for r in streams["STREAM_ABP2_EFP"]["monitor"].values()))
    out = {"arms": arms, "streams": streams, "finite": finite}
    if verbose:
        print(f"[seed {seed}] " + " | ".join(
            f"{x}:P3 F1={arms[x]['P3']['f1']:.3f} inter={arms[x]['P3']['n_intervention']}"
            for x in ("STREAM_CTAA", "STREAM_RCS_B2", "STREAM_ABP", "STREAM_ABP2", "STREAM_ABP2_EFP")))
    return out


def _stage_counts(by_seed: dict, seeds, arm: str, phase: str) -> dict:
    out = {"round1": 0, "passive": 0, "expanded": 0, "none": 0}
    for s in seeds:
        st = by_seed[str(s)]["arms"][arm][phase].get("stage")
        out[st if st in out else "none"] += 1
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
    stage_counts = {arm: {p: _stage_counts(by_seed, seeds, arm, p) for p in PHASE_NAMES}
                    for arm in ("STREAM_ABP",) + V2_ARMS}
    inter_phase = {arm: {p: float(np.mean([by_seed[s]["arms"][arm][p]["n_intervention"]
                                           for s in seeds_s])) for p in PHASE_NAMES}
                   for arm in ("STREAM_ABP",) + V2_ARMS}
    pruned = {p: float(np.mean([by_seed[s]["arms"]["STREAM_ABP2_EFP"][p].get("n_pruned", 0)
                                for s in seeds_s])) for p in PHASE_NAMES}
    return {"n_seeds": len(seeds), "mean_f1": mean_f1, "perfect": perfect,
            "intervention_episodes": inter, "total_steps": total,
            "abp_stage_counts": stage_counts, "abp_mean_intervention_by_phase": inter_phase,
            "efp_mean_pruned_by_phase": pruned}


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
        "milestone": "AX-MATH-00.15",
        "kind": "abp2_efp_stop_criterion_and_evidence_floor_pruning",
        "hyper": {
            "noise": NOISE, "T_ep": T_EP, "n_window": N_WINDOW, "n_extra": N_EXTRA,
            "budget": BUDGET, "b0": B0, "prune_delta": PRUNE_DELTA, "phase_offset": PHASE_OFFSET,
            "monitor_offset": MONITOR_OFFSET, "n_monitor": N_MONITOR,
            "oracle_inter_base": ORACLE_INTER_BASE, "stream_inter_base": STREAM_INTER_BASE,
            "stream_pool": STREAM_POOL, "dt_alpha": DT_ALPHA, "dt_threshold": DT_THRESHOLD,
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
    out = ROOT / "runs" / "ax_math_00_15_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in res["summary"].items():
        print(f"== {k} (n={v['n_seeds']}) ==")
        for arm in ARMS:
            print(f"  {arm:18s} " + " | ".join(
                f"{p}: {v['mean_f1'][arm][p]:.4f} (perfect {v['perfect'][arm][p]}/{v['n_seeds']})"
                for p in PHASE_NAMES) + f" | inter={v['intervention_episodes'][arm]:.1f} total_steps={v['total_steps'][arm]:.0f}")
        print(f"  ABP2_EFP stage counts: {v['abp_stage_counts']['STREAM_ABP2_EFP']} inter/phase {v['abp_mean_intervention_by_phase']['STREAM_ABP2_EFP']} pruned {v['efp_mean_pruned_by_phase']}")
    print(f"\n写入: {out}  ({res['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())