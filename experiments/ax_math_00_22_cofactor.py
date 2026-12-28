#!/usr/bin/env python3
"""AX-MATH-00.22 实验：审计器 v5（v4 + 共因子对差分通道：被同一潜变量混杂的一对可疑节点的深滞后边审计）
+ ABP-0.2L_g2 在压力族 C1/C2/C3 上的对照。

压力族（aionx/envs/stress_confounded.py）不变：C1 双混杂对 D=12 4 阶段；C2 循环切换 D=8 4 阶段；
C3 二阶滞后 L=2 + D=8 3 阶段（lag1 0.40 + lag2 0.25，真值无 lag2 自环，lag1 自环 0.5 全节点）。

五条臂（每种子、每阶段）：
    - NO_ADAPT                   ：结构停在 STREAM_CTAA 的 P1 适配结果（消融对照）；
    - STREAM_CTAA                ：流式 OCD-0.1 + 全节点审计 v1（预算 B=D）；
    - STREAM_ABP2_EFP_GATE2      ：门 v2 + 审计器 v1（00.17 主臂，参照）；
    - STREAM_ABP2_EFP_GATE2_AUD2 ：门 v2 + 审计器 v2（00.18 主臂，本里程碑对照）；
    - STREAM_ABP2_EFP_GATE2_AUD3 ：门 v2 + 审计器 v3（00.19 主臂，本里程碑对照）；
    - STREAM_ABP2_EFP_GATE2_AUD4 ：门 v2 + 审计器 v4（00.20 主臂，本里程碑对照）；
    - STREAM_ABP2_EFP_GATE2_AUD5 ：门 v2 + 审计器 v5（**本里程碑主臂**：v4 + 共因子对差分通道，
      仅 L=2 且恰 2 个高可疑度节点时启用，对干净源列 j 的 lag2 边用 d(t)=x_a(t)−x_b(t) 回归判决，
      被动窗口与 do(j) 回合合并估计）。

种子：canon 101/201/301（设计集）；dev = 154001 + 100*i, i<12（154001..155101，全新）；
      holdout = 180001 + 1000*i, i<8（180001..187001，8 个，协议冻结前从未运行）。
输出：runs/ax_math_00_22_results.json
用法：python experiments/ax_math_00_22_cofactor.py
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
from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives.adaptive_budget_v5 import (AUDIT_T, adapt_triggered_adaptive_v5)  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import adapt_triggered_adaptive_v6  # noqa: E402
from aionx.primitives.adaptive_budget_v7 import adapt_triggered_adaptive_v7  # noqa: E402
from aionx.primitives.adaptive_budget_v8 import adapt_triggered_adaptive_v8  # noqa: E402
from aionx.primitives.adaptive_budget_v2 import PRUNE_DELTA  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import (CC_THRESHOLD, adapt_triggered_adaptive_v4,  # noqa: E402
                                                confound_trigger_v2)
from aionx.primitives.adaptive_budget_v3 import adapt_triggered_adaptive_v3  # noqa: E402
from aionx.primitives.budget_ledger import BudgetLedger  # noqa: E402
from aionx.primitives.change_audit import AC_THRESHOLD, AUDIT_THRESHOLD  # noqa: E402
from aionx.primitives.change_audit_budget import (BUDGET, adapt_triggered_budget,  # noqa: E402
                                                  all_nodes_selector)
from aionx.primitives.online_change import ALPHA, LOG_THRESHOLD, EWMAChangeDetector  # noqa: E402
from aionx.primitives.rcs import AC_TAU, COV_BONUS, TEMP  # noqa: E402

# ---- 预注册设定（docs/ax_math_00_16_protocol.md）----
NOISE = 0.1
T_EP = 200
N_WINDOW = 16
N_EXTRA = 8
PHASE_OFFSET = 1000
MONITOR_OFFSET = 3000
N_MONITOR = 16
STREAM_INTER_BASE = 1500
STREAM_POOL = 48
DT_ALPHA = ALPHA
DT_THRESHOLD = LOG_THRESHOLD
B0 = 2

CANON_SEEDS = (101, 201, 301)
DEV_SEEDS = tuple(154001 + 100 * i for i in range(12))
HOLDOUT_SEEDS = tuple(180001 + 1000 * i for i in range(8))

ARMS = ("NO_ADAPT", "STREAM_CTAA", "STREAM_ABP2_EFP_GATE2", "STREAM_ABP2_EFP_GATE2_AUD2",
        "STREAM_ABP2_EFP_GATE2_AUD3", "STREAM_ABP2_EFP_GATE2_AUD4", "STREAM_ABP2_EFP_GATE2_AUD5")
STREAM_ARMS = ("STREAM_CTAA", "STREAM_ABP2_EFP_GATE2", "STREAM_ABP2_EFP_GATE2_AUD2",
               "STREAM_ABP2_EFP_GATE2_AUD3", "STREAM_ABP2_EFP_GATE2_AUD4",
               "STREAM_ABP2_EFP_GATE2_AUD5")
MAIN = "STREAM_ABP2_EFP_GATE2_AUD5"
PREV_MAIN = "STREAM_ABP2_EFP_GATE2_AUD4"


def _one_step_losses(learner, episode) -> np.ndarray:
    """滞后感知的一步预测均方误差：只统计 t ≥ max(lags) 的可预测时刻。
    L=1 时与 ax_math_00_11_stream.one_step_losses 逐位相同；L=2 时跳过前 2 个时刻（预测为 NaN）。"""
    e = np.asarray(episode, dtype=float)
    pred = learner.predict_episodes([e])[0]
    m = max(int(d) for d in learner.lags)
    return np.mean((e[m:] - pred[m:]) ** 2, axis=1)


def _baseline_losses(learner, episodes) -> np.ndarray:
    return np.concatenate([_one_step_losses(learner, e) for e in episodes])


def _scan_monitor(detector, learner, episodes, baseline_losses) -> dict:
    alarms = 0
    max_abs_z = 0.0
    n_steps = 0
    for e in episodes:
        for l in _one_step_losses(learner, e):
            n_steps += 1
            if detector.step(l):
                alarms += 1
                detector.calibrate(baseline_losses)
                max_abs_z = max(max_abs_z, abs(detector.last_z))
            max_abs_z = max(max_abs_z, abs(detector.last_z))
    return {"false_alarms": int(alarms), "max_abs_z": float(max_abs_z), "n_steps": int(n_steps)}


def _scan_detection(detector, learner, episodes) -> dict:
    for ei, e in enumerate(episodes):
        for ti, l in enumerate(_one_step_losses(learner, e)):
            if detector.step(l):
                return {"detected": True, "episode_index": int(ei),
                        "step_in_episode": int(ti + max(int(d) for d in learner.lags)),
                        "raw_steps": int(ei * T_EP + ti + max(int(d) for d in learner.lags)),
                        "trigger_z": float(detector.last_z), "max_steps_allowed": int(STREAM_POOL * T_EP)}
    return {"detected": False, "episode_index": None, "step_in_episode": None,
            "raw_steps": None, "trigger_z": None, "max_steps_allowed": int(STREAM_POOL * T_EP)}


def _inter_dict(nm: str, pi: int, base: int) -> dict:
    D = sc.obs_dim(nm)
    return {j: [sc.sample_interventional(nm, pi, j, T_EP, NOISE,
                                         seed=base + 100 * pi + j)[0]] for j in range(D)}


def _edge_diff(S, T) -> dict:
    S = np.asarray(S, bool); T = np.asarray(T, bool)
    fp = [[int(d), int(i), int(j)] for d, i, j in zip(*np.nonzero(S & ~T))]
    fn = [[int(d), int(i), int(j)] for d, i, j in zip(*np.nonzero(~S & T))]
    return {"fp_edges": fp, "fn_edges": fn}


def _rec(m: dict, res: dict, edges=None) -> dict:
    out = dict(m)
    if edges is not None:
        out.update(_edge_diff(*edges))
    out.update({"audit": bool(res["audit"]), "used": res["used"],
                "n_intervention": int(res["n_intervention"]), "max_ac": float(res["max_ac"]),
                "picks": [int(x) for x in res.get("picks", [])],
                "ac": [float(x) for x in res.get("ac", [])],
                "s": [float(x) for x in res.get("s", res.get("ac", []))],
                "cc": [float(x) for x in res.get("cc", [])],
                "max_s": float(res.get("max_s", res["max_ac"])),
                "max_t_iv": float(res.get("max_t_iv", 0.0)),
                "n_iv_tests": int(res.get("n_iv_tests", 0)),
                "max_abs_own_t": float(res.get("max_abs_own_t", 0.0)),
                "n_self_tests": int(res.get("n_self_tests", 0)),
                "n_self_removed": int(res.get("n_self_removed", 0)),
                "n_self_added": int(res.get("n_self_added", 0)),
                "coverage_forced": bool(res.get("coverage_forced", False)),
                "n_pair_tests": int(res.get("n_pair_tests", 0)),
                "max_abs_pair_t": float(res.get("max_abs_pair_t", 0.0)),
                "pair_nodes": [int(x) for x in res.get("pair_nodes", [])],
                "self_loop_decisions": res.get("self_loop_decisions", {}),
                "audit_log": res.get("audit_log") or {}})
    if "stage" in res:
        out.update({"stage": res["stage"],
                    "picks_round1": [int(x) for x in res.get("picks_round1", [])],
                    "picks_expanded": [int(x) for x in res.get("picks_expanded", [])],
                    "certified_round1": res.get("certified_round1"),
                    "additions_high_ac": int(res.get("additions_high_ac", 0)),
                    "unverified_round1": res.get("unverified_round1", []),
                    "doubt_cols": [int(x) for x in res.get("doubt_cols", [])],
                    "n_pruned": int(res.get("n_pruned", 0))})
    return out


def _sum_stream(arm: str, sres: dict, ledger: BudgetLedger, phases: tuple) -> dict:
    snap = ledger.snapshot()
    inter = int(sres["intervention_episodes"])
    total = int(sum(snap["steps"][f"{arm}:{p}"] for p in phases))
    passive = int(sum(snap["episodes"][f"{arm}:{p}"] for p in phases) - inter)
    return {"detections": sres["detections"], "adaptations": sres["adaptations"],
            "monitor": sres["monitor"], "decisions": sres["decisions"],
            "intervention_episodes": inter, "post_switch_steps": sres["post_switch_steps"],
            "s0_P1": float(sres["s0_P1"]), "total_steps": total, "passive_episodes": passive,
            "budget_steps": {f"{arm}:{p}": int(snap["steps"][f"{arm}:{p}"]) for p in phases},
            "budget_episodes": {f"{arm}:{p}": int(snap["episodes"][f"{arm}:{p}"]) for p in phases}}


def _run_adapter(nm: str, arm: str, prev_S, window, extra, inter):
    """按臂名调用对应原语（同一套常数；滞后数按 spec 取）。返回 (res, is_v3)。"""
    D = sc.obs_dim(nm)
    lags = sc.lags_of(nm)
    if arm == "STREAM_CTAA":
        return adapt_triggered_budget(prev_S, window, extra, inter, D, lags=lags,
                                      ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD,
                                      budget=D, selector=all_nodes_selector), False
    if arm == "STREAM_ABP2_EFP_GATE2":
        return adapt_triggered_adaptive_v4(prev_S, window, extra, inter, D, lags=lags,
                                           ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
                                           audit_threshold=AUDIT_THRESHOLD,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=PRUNE_DELTA), True
    if arm == "STREAM_ABP2_EFP_GATE2_AUD2":
        return adapt_triggered_adaptive_v5(prev_S, window, extra, inter, D, lags=lags,
                                           ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
                                           audit_threshold=AUDIT_THRESHOLD, audit_t=AUDIT_T,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=PRUNE_DELTA), True
    if arm == "STREAM_ABP2_EFP_GATE2_AUD3":
        return adapt_triggered_adaptive_v6(prev_S, window, extra, inter, D, lags=lags,
                                           ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
                                           audit_threshold=AUDIT_THRESHOLD, audit_t=AUDIT_T,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=PRUNE_DELTA), True
    if arm == "STREAM_ABP2_EFP_GATE2_AUD4":
        return adapt_triggered_adaptive_v7(prev_S, window, extra, inter, D, lags=lags,
                                           ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
                                           audit_threshold=AUDIT_THRESHOLD, audit_t=AUDIT_T,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=PRUNE_DELTA), True
    if arm == "STREAM_ABP2_EFP_GATE2_AUD5":
        return adapt_triggered_adaptive_v8(prev_S, window, extra, inter, D, lags=lags,
                                           ac_threshold=AC_THRESHOLD, cc_threshold=CC_THRESHOLD,
                                           audit_threshold=AUDIT_THRESHOLD, audit_t=AUDIT_T,
                                           budget=B0, ac_tau=AC_TAU, cov_bonus=COV_BONUS, temp=TEMP,
                                           prune_delta=PRUNE_DELTA), True
    raise ValueError(arm)


def _stream_arm(nm: str, seed: int, arm: str, ledger: BudgetLedger) -> tuple:
    D = sc.obs_dim(nm)
    phases = sc.phase_names(nm)
    arm_metrics = {}
    eps1 = sc.sample_passive(nm, 0, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed)
    inter1 = _inter_dict(nm, 0, STREAM_INTER_BASE)
    r1, is_v3 = _run_adapter(nm, arm, None, eps1[:N_WINDOW], eps1[N_WINDOW:], inter1)
    S_cur = np.array(r1["S"], bool)
    L_cur = r1["learner"]
    arm_metrics[phases[0]] = _rec(s11.metrics(S_cur, sc.truth_mask(nm, 0)), r1, (S_cur, sc.truth_mask(nm, 0)))
    picks1 = r1["picks"] if r1["audit"] else []
    used1 = list(eps1[:N_WINDOW]) + ([inter1[j][0] for j in picks1] if r1["audit"] else list(eps1[N_WINDOW:]))
    ledger.add(f"{arm}:{phases[0]}", used1)
    S1 = S_cur.copy()

    detector = EWMAChangeDetector(alpha=DT_ALPHA, log_threshold=DT_THRESHOLD)
    base1 = _baseline_losses(L_cur, eps1[:N_WINDOW])
    s0_1 = detector.calibrate(base1)
    mon1 = sc.sample_passive(nm, 0, N_MONITOR, T_EP, NOISE, seed=seed + MONITOR_OFFSET)
    monitor_records = {phases[0]: _scan_monitor(detector, L_cur, mon1, base1)}
    detections, adaptations, decisions = {}, {}, [bool(r1["audit"])]
    inter_total = int(r1["n_intervention"])
    post_switch_steps = {}
    S_prev = S_cur

    for pi in range(1, len(phases)):
        pname = phases[pi]
        eps_stream = sc.sample_passive(nm, pi, STREAM_POOL, T_EP, NOISE, seed=seed + PHASE_OFFSET * pi)
        det = _scan_detection(detector, L_cur, eps_stream)
        detections[pname] = det
        if det["detected"]:
            start = det["episode_index"] + 1
            window = eps_stream[start:start + N_WINDOW]
            extra = eps_stream[start + N_WINDOW:start + N_WINDOW + N_EXTRA]
            inter = _inter_dict(nm, pi, STREAM_INTER_BASE)
            rr, is_v3 = _run_adapter(nm, arm, S_prev, window, extra, inter)
            S_new = np.array(rr["S"], bool)
            S_prev = S_new.copy()
            L_cur = rr["learner"]
            arm_metrics[pname] = _rec(s11.metrics(S_new, sc.truth_mask(nm, pi)), rr, (S_new, sc.truth_mask(nm, pi)))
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
                "max_s": float(rr.get("max_s", rr["max_ac"])),
                "max_t_iv": float(rr.get("max_t_iv", 0.0)),
                "max_abs_own_t": float(rr.get("max_abs_own_t", 0.0)),
                "n_self_removed": int(rr.get("n_self_removed", 0)),
                "n_self_added": int(rr.get("n_self_added", 0)),
                "coverage_forced": bool(rr.get("coverage_forced", False)),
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
            base = _baseline_losses(L_cur, base_eps)
            detector.calibrate(base)
            mon = eps_stream[resume:resume + N_MONITOR]
            monitor_records[pname] = _scan_monitor(detector, L_cur, mon, base)
        else:
            # 未检测到切换：沿用旧模型/旧结构评估新阶段真值（如实记录未检测，不冒充适配）
            m = s11.metrics(S_prev, sc.truth_mask(nm, pi))
            m.update({"audit": False, "used": "none", "n_intervention": 0,
                      "max_ac": 0.0, "picks": [], "detected": False,
                      "s": [], "cc": [], "max_s": 0.0})
            arm_metrics[pname] = m
            ledger.add(f"{arm}:{pname}", [])
            decisions.append(False)
            post_switch_steps[pname] = None
    sres = {"detections": detections, "adaptations": adaptations, "monitor": monitor_records,
            "decisions": decisions, "intervention_episodes": int(inter_total),
            "post_switch_steps": post_switch_steps, "s0_P1": float(s0_1)}
    return arm_metrics, sres, S1


def run_spec_seed(nm: str, seed: int, verbose: bool = False) -> dict:
    phases = sc.phase_names(nm)
    ledger = BudgetLedger()
    arms = {a: {} for a in ARMS}
    streams = {}
    S1_ctaa = None
    for arm in STREAM_ARMS:
        am, sr, S1 = _stream_arm(nm, seed, arm, ledger)
        arms[arm] = am
        streams[arm] = _sum_stream(arm, sr, ledger, phases)
        if arm == "STREAM_CTAA":
            S1_ctaa = S1
    for pi, pname in enumerate(phases):
        m = s11.metrics(S1_ctaa, sc.truth_mask(nm, pi))
        m.update({"audit": False, "used": "none", "n_intervention": 0, "max_ac": 0.0, "picks": []})
        arms["NO_ADAPT"][pname] = m
    finite = bool(all(np.isfinite(arms[x][p][k]) for x in ARMS for p in phases
                      for k in ("precision", "recall", "f1"))
                  and all(np.isfinite(v) for v in streams[MAIN]["post_switch_steps"].values()
                          if v is not None)
                  and all(np.isfinite(r["max_abs_z"]) for r in streams[MAIN]["monitor"].values()))
    out = {"arms": arms, "streams": streams, "finite": finite}
    if verbose:
        print(f"[{nm} seed {seed}] " + " | ".join(
            f"{p}: ABP2_EFP F1={arms[MAIN][p]['f1']:.3f}({arms[MAIN][p]['fp']},{arms[MAIN][p]['fn']})"
            f" stage={arms[MAIN][p].get('stage')} inter={arms[MAIN][p]['n_intervention']}"
            f" | CTAA={arms['STREAM_CTAA'][p]['f1']:.3f} AUD2={arms[PREV_MAIN][p]['f1']:.3f}"
            for p in phases))
    return out


def _stage_counts(by_seed: dict, seeds, arm: str, phase: str) -> dict:
    out = {"round1": 0, "passive": 0, "expanded": 0, "none": 0}
    for s in seeds:
        st = by_seed[str(s)]["arms"][arm][phase].get("stage")
        out[st if st in out else "none"] += 1
    return out


def _summarize(by_seed: dict, seeds, phases: tuple) -> dict:
    seeds_s = [str(s) for s in seeds]
    mean_f1, perfect, inter, total = {}, {}, {}, {}
    for arm in ARMS:
        mean_f1[arm] = {p: float(np.mean([by_seed[s]["arms"][arm][p]["f1"] for s in seeds_s])) for p in phases}
        perfect[arm] = {p: int(sum(1 for s in seeds_s
                                   if by_seed[s]["arms"][arm][p]["precision"] == 1.0
                                   and by_seed[s]["arms"][arm][p]["recall"] == 1.0)) for p in phases}
        inter[arm] = float(np.mean([sum(by_seed[s]["arms"][arm][p]["n_intervention"]
                                        for p in phases) for s in seeds_s]))
        if arm == "NO_ADAPT":
            total[arm] = 0.0
        else:
            total[arm] = float(np.mean([by_seed[s]["streams"][arm]["total_steps"] for s in seeds_s]))
    return {"n_seeds": len(seeds), "mean_f1": mean_f1, "perfect": perfect,
            "intervention_episodes": inter, "total_steps": total,
            "main_stage_counts": {p: _stage_counts(by_seed, seeds, MAIN, p) for p in phases},
            "main_mean_intervention_by_phase": {
                p: float(np.mean([by_seed[s]["arms"][MAIN][p]["n_intervention"] for s in seeds_s]))
                for p in phases},
            "main_efp_mean_pruned_by_phase": {
                p: float(np.mean([by_seed[s]["arms"][MAIN][p].get("n_pruned", 0) for s in seeds_s]))
                for p in phases},
            "main_mean_max_s_by_phase": {
                p: float(np.mean([by_seed[s]["arms"][MAIN][p].get("max_s", 0.0) for s in seeds_s]))
                for p in phases},
            "main_gate_open_by_phase": {
                p: int(sum(1 for s in seeds_s if by_seed[s]["arms"][MAIN][p].get("audit")))
                for p in phases},
            "main_pair_tests_by_phase": {
                p: float(np.mean([by_seed[s]["arms"][MAIN][p].get("n_pair_tests", 0) for s in seeds_s]))
                for p in phases},
            "main_max_pair_t_by_phase": {
                p: float(np.mean([by_seed[s]["arms"][MAIN][p].get("max_abs_pair_t", 0.0) for s in seeds_s]))
                for p in phases}}


def run_experiment(seeds=None, verbose: bool = False) -> dict:
    started = time.time()
    out = {"milestone": "AX-MATH-00.22",
           "kind": "auditor_v5_cofactor_pair_difference_channel_on_stress_family",
           "hyper": {
               "noise": NOISE, "T_ep": T_EP, "n_window": N_WINDOW, "n_extra": N_EXTRA,
               "budget": BUDGET, "b0": B0, "prune_delta": PRUNE_DELTA, "cc_threshold": CC_THRESHOLD,
               "audit_t": AUDIT_T, "phase_offset": PHASE_OFFSET,
               "monitor_offset": MONITOR_OFFSET, "n_monitor": N_MONITOR,
               "stream_inter_base": STREAM_INTER_BASE, "stream_pool": STREAM_POOL,
               "dt_alpha": DT_ALPHA, "dt_threshold": DT_THRESHOLD,
               "ac_threshold": AC_THRESHOLD, "audit_threshold": AUDIT_THRESHOLD,
               "ac_tau": AC_TAU, "cov_bonus": COV_BONUS, "temp": TEMP,
               "canon_seeds": list(CANON_SEEDS), "dev_seeds": list(DEV_SEEDS),
               "holdout_seeds": list(HOLDOUT_SEEDS),
               "specs": list(sc.SPEC_NAMES), "arms": list(ARMS),
               "spec_meta": {nm: {"D": sc.obs_dim(nm), "lags": list(sc.lags_of(nm)),
                                  "pairs": [list(p) for p in sc.spec(nm)["pairs"]],
                                  "phases": list(sc.phase_names(nm)),
                                  "rho": [sc.phase_rho(nm, p) for p in sc.phase_names(nm)],
                                  "n_edges": [int(sc.truth_mask(nm, p).sum()) for p in sc.phase_names(nm)]}
                             for nm in sc.SPEC_NAMES},
           },
           "by_spec": {}}
    sd_canon = seeds["canon"] if seeds else CANON_SEEDS
    sd_dev = seeds["dev"] if seeds else DEV_SEEDS
    sd_hold = seeds["holdout"] if seeds else HOLDOUT_SEEDS
    for nm in sc.SPEC_NAMES:
        phases = sc.phase_names(nm)
        bucket = {"by_canon": {}, "by_dev": {}, "by_holdout": {}}
        for name, sd_list, key in (("canon", sd_canon, "by_canon"), ("dev", sd_dev, "by_dev"),
                                   ("holdout", sd_hold, "by_holdout")):
            for sd in sd_list:
                if not sd_list:
                    continue
                bucket[key][str(sd)] = run_spec_seed(nm, int(sd), verbose=verbose)
        bucket["summary"] = {
            "canon": _summarize(bucket["by_canon"], sd_canon, phases),
            "dev": _summarize(bucket["by_dev"], sd_dev, phases),
            "holdout": _summarize(bucket["by_holdout"], sd_hold, phases),
        }
        out["by_spec"][nm] = bucket
    out["seconds"] = round(time.time() - started, 2)
    return out


def main() -> int:
    res = run_experiment(verbose=False)
    out = ROOT / "runs" / "ax_math_00_22_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for nm in sc.SPEC_NAMES:
        b = res["by_spec"][nm]
        phases = sc.phase_names(nm)
        print(f"===== {nm} ({sc.spec(nm)['desc']}) =====")
        for k in ("canon", "dev", "holdout"):
            v = b["summary"][k]
            print(f"  -- {k} (n={v['n_seeds']}) --")
            for arm in ARMS:
                print(f"    {arm:17s} " + " | ".join(
                    f"{p}: {v['mean_f1'][arm][p]:.4f} (perfect {v['perfect'][arm][p]}/{v['n_seeds']})"
                    for p in phases) + f" | inter={v['intervention_episodes'][arm]:.1f} steps={v['total_steps'][arm]:.0f}")
            print(f"    {MAIN} stage: {v['main_stage_counts']} inter/phase { {k: round(x,2) for k,x in v['main_mean_intervention_by_phase'].items()} } max_s { {k: round(x,3) for k,x in v['main_mean_max_s_by_phase'].items()} } gate_open {v['main_gate_open_by_phase']}")
    print(f"\n写入: {out}  ({res['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())