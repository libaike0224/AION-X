#!/usr/bin/env python3
"""AX-MATH-00.11 实验：在线切换检测（OCD-0.1）+ 触发式主动审计（CTAA-0.1）的流式闭环。

协议：docs/ax_math_00_11_protocol.md（预注册）
基准：把 00.10 的三阶段切换流（P1 混杂开 → P2 混杂关 → P3 混杂开）变成真正的流式数据：
  阶段边界不再告诉学习器，学习器用一步预测误差的 EWMA 对数比值（双侧，阈值 0.8）在线检测切换。
三条对照臂：
  - ORACLE_CTAA ：00.10 的 TRIGGERED（边界已知，16+8 回合/阶段，总 14400 步）——参照上界；
  - STREAM_CTAA ：OCD-0.1 在线检测 → 下一条回合起取 16 条被动窗口 → CTAA-0.1 决策（审计或追加被动）；
  - NO_ADAPT    ：完成 P1 后不再适配（结构停在 S1）——消融对照。
每个阶段适配完成后还有 16 条平稳被动回合用于监测误报（P1/P2/P3 各 3200 步）。
输出：runs/ax_math_00_11_results.json
用法：python experiments/ax_math_00_11_stream.py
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
                                          adapt_triggered)
from aionx.primitives.online_change import (ALPHA, LOG_THRESHOLD, EWMAChangeDetector,  # noqa: E402
                                            one_step_losses)

# ---- 预注册设定（docs/ax_math_00_11_protocol.md）----
NOISE = 0.1
T_EP = 200
A_SEEDS = (101, 201, 301)
PRIMARY_A_SEED = 101
N_WINDOW = 16
N_EXTRA = 8
PHASE_OFFSET = 1000          # 阶段 pi 的被动流种子 = seed + 1000*pi（与 00.10 相同）
MONITOR_OFFSET = 3000        # 平稳监回合种子 = seed + 3000 + 100*pi
N_MONITOR = 16               # 每阶段监测 16 条平稳被动回合（3200 步）
ORACLE_INTER_BASE = 500      # 00.10 原种子：500 + 100*pi + j
STREAM_INTER_BASE = 1500     # 流式臂用独立的新干预种子：1500 + 100*pi + j（不复用 00.10 的干预数据）
STREAM_POOL = 48             # 每个切换阶段预备 48 条被动流回合（检测 + 适配 + 监测用）
DT_ALPHA = ALPHA
DT_THRESHOLD = LOG_THRESHOLD
ARMS = ("ORACLE_CTAA", "STREAM_CTAA", "NO_ADAPT")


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


def _baseline_losses(learner, episodes) -> np.ndarray:
    return np.concatenate([one_step_losses(learner, e) for e in episodes])


def scan_monitor(detector: EWMAChangeDetector, learner, episodes, baseline_losses) -> dict:
    """在平稳监测回合上喂每一步：统计误报次数与 max |z|；误报后重新校准以便继续计数。"""
    alarms = 0
    max_abs_z = 0.0
    n_steps = 0
    for e in episodes:
        for l in one_step_losses(learner, e):
            n_steps += 1
            if detector.step(l):
                alarms += 1
                detector.calibrate(baseline_losses)   # 重新武装，继续监测
                max_abs_z = max(max_abs_z, abs(detector.last_z))
            max_abs_z = max(max_abs_z, abs(detector.last_z))
    return {"false_alarms": int(alarms), "max_abs_z": float(max_abs_z), "n_steps": int(n_steps)}


def scan_detection(detector: EWMAChangeDetector, learner, episodes) -> dict:
    """逐回合逐时刻喂入预测损失，发现 |z|>阈值即返回检测信息（确定性的）。"""
    for ei, e in enumerate(episodes):
        for ti, l in enumerate(one_step_losses(learner, e)):
            if detector.step(l):
                return {"detected": True, "episode_index": int(ei),
                        "step_in_episode": int(ti + 1),
                        "raw_steps": int(ei * T_EP + ti + 1),
                        "trigger_z": float(detector.last_z), "max_steps_allowed": int(STREAM_POOL * T_EP)}
    return {"detected": False, "episode_index": None, "step_in_episode": None,
            "raw_steps": None, "trigger_z": None, "max_steps_allowed": int(STREAM_POOL * T_EP)}


def _inter_dict(pi: int, base: int) -> dict:
    return {j: [sample_phase_interventional(pi, j, T_EP, NOISE,
                                            seed=base + 100 * pi + j)[0]] for j in range(D)}


def run_seed(seed: int, verbose: bool = True) -> dict:
    ledger = BudgetLedger()
    arms = {a: {} for a in ARMS}

    # ================= 1) ORACLE_CTAA：00.10 的 TRIGGERED（边界已知） =================
    S_prev = None
    oracle_decisions = []
    oracle_ac = []
    for pi, pname in enumerate(PHASE_NAMES):
        eps24 = sample_phase_passive(pi, N_WINDOW + N_EXTRA, T_EP, NOISE,
                                     seed=seed + PHASE_OFFSET * pi)
        window, extra = eps24[:N_WINDOW], eps24[N_WINDOW:]
        inter = _inter_dict(pi, ORACLE_INTER_BASE)
        res = adapt_triggered(S_prev, window, extra, inter, D, lags=LAGS,
                              ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD)
        S_new = np.array(res["S"], bool)
        S_prev = S_new.copy()
        m = metrics(S_new, truth_mask(phase_graph(pi)))
        m.update({"audit": bool(res["audit"]), "used": res["used"],
                  "n_intervention": int(res["n_intervention"]), "max_ac": float(res["max_ac"])})
        arms["ORACLE_CTAA"][pname] = m
        oracle_decisions.append(bool(res["audit"]))
        oracle_ac.append(float(res["max_ac"]))
        used_eps = list(window) + ([inter[j][0] for j in range(D)] if res["audit"] else list(extra))
        ledger.add(f"ORACLE_CTAA:{pname}", used_eps)

    # ================= 2) STREAM_CTAA：OCD-0.1 在线检测 + CTAA-0.1 =================
    # --- 初始阶段 P1（流开始前 16 条热身 + CTAA 决策；与 00.10 P1 相同数据/种子） ---
    eps1 = sample_phase_passive(0, N_WINDOW + N_EXTRA, T_EP, NOISE, seed=seed)
    inter1 = _inter_dict(0, STREAM_INTER_BASE)
    r1 = adapt_triggered(None, eps1[:N_WINDOW], eps1[N_WINDOW:], inter1, D, lags=LAGS,
                         ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD)
    S_stream = np.array(r1["S"], bool)
    L_stream = r1["learner"]
    p1m = metrics(S_stream, truth_mask(phase_graph(0)))
    p1m.update({"audit": bool(r1["audit"]), "used": r1["used"],
                "n_intervention": int(r1["n_intervention"]), "max_ac": float(r1["max_ac"])})
    arms["STREAM_CTAA"]["P1"] = p1m
    ledger.add("STREAM_CTAA:P1", list(eps1[:N_WINDOW]) + [inter1[j][0] for j in range(D)])

    S1 = S_stream.copy()   # NO_ADAPT 也用它
    # --- 检测器在 P1 适配完成后武装 ---
    detector = EWMAChangeDetector(alpha=DT_ALPHA, log_threshold=DT_THRESHOLD)
    base1 = _baseline_losses(L_stream, eps1[:N_WINDOW])
    s0_1 = detector.calibrate(base1)
    monitor_info = {}
    mon1 = sample_phase_passive(0, N_MONITOR, T_EP, NOISE, seed=seed + MONITOR_OFFSET)
    monitor_info["P1"] = scan_monitor(detector, L_stream, mon1, base1)
    detections, adaptations, monitor_records = {}, {}, {"P1": monitor_info["P1"]}
    stream_decisions = [bool(r1["audit"])]
    stream_intervention_eps = int(r1["n_intervention"])
    post_switch_steps = {}
    S_prev_stream = S_stream

    for pi in (1, 2):
        pname = PHASE_NAMES[pi]
        eps_stream = sample_phase_passive(pi, STREAM_POOL, T_EP, NOISE,
                                          seed=seed + PHASE_OFFSET * pi)
        det = scan_detection(detector, L_stream, eps_stream)
        detections[pname] = det
        if det["detected"]:
            start = det["episode_index"] + 1
            window = eps_stream[start:start + N_WINDOW]
            extra = eps_stream[start + N_WINDOW:start + N_WINDOW + N_EXTRA]
            inter = _inter_dict(pi, STREAM_INTER_BASE)
            rr = adapt_triggered(S_prev_stream, window, extra, inter, D, lags=LAGS,
                                 ac_threshold=AC_THRESHOLD, audit_threshold=AUDIT_THRESHOLD)
            S_new = np.array(rr["S"], bool)
            S_prev_stream = S_new.copy()
            L_stream = rr["learner"]
            m = metrics(S_new, truth_mask(phase_graph(pi)))
            m.update({"audit": bool(rr["audit"]), "used": rr["used"],
                      "n_intervention": int(rr["n_intervention"]), "max_ac": float(rr["max_ac"])})
            arms["STREAM_CTAA"][pname] = m
            stream_decisions.append(bool(rr["audit"]))
            stream_intervention_eps += int(rr["n_intervention"])
            post_switch_steps[pname] = int((start + N_WINDOW + N_EXTRA) * T_EP)
            fired = bool(rr["audit"])
            resume = start + N_WINDOW + (0 if fired else N_EXTRA)
            used_eps = list(eps_stream[:start]) + list(window) + (
                [inter[j][0] for j in range(D)] if fired else list(extra))
            ledger.add(f"STREAM_CTAA:{pname}", used_eps)
            adaptations[pname] = {
                "start_episode": int(start), "fired": fired,
                "n_intervention": int(rr["n_intervention"]), "max_ac": float(rr["max_ac"]),
                "post_switch_steps": post_switch_steps[pname],
                "step_equivalents": int(start + N_WINDOW + N_EXTRA),
                "consumed_passive_stream_episodes": int(resume),
                "exact_flow_detected_step": det["raw_steps"],
            }
            # --- 适配完成：重新校准检测器 + 平稳监测 16 条回合 ---
            base_eps = window if fired else (list(window) + list(extra))
            base = _baseline_losses(L_stream, base_eps)
            detector.calibrate(base)
            mon = eps_stream[resume:resume + N_MONITOR]
            monitor_records[pname] = scan_monitor(detector, L_stream, mon, base)
        else:
            arms["STREAM_CTAA"][pname] = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                                          "fp": 15, "fn": 15, "n_edges": 15, "tp": 0,
                                          "audit": False, "used": "none", "n_intervention": 0,
                                          "max_ac": 0.0, "detected": False}
            stream_decisions.append(False)
            post_switch_steps[pname] = None

    # ================= 3) NO_ADAPT：结构停在 S1（P1 适配结果） =================
    for pi, pname in enumerate(PHASE_NAMES):
        m = metrics(S1, truth_mask(phase_graph(pi)))
        m.update({"audit": False, "used": "none", "n_intervention": 0, "max_ac": 0.0})
        arms["NO_ADAPT"][pname] = m

    # ================= 汇总 =================
    snap = ledger.snapshot()
    oracle_total = int(sum(snap["steps"][f"ORACLE_CTAA:{p}"] for p in PHASE_NAMES))
    stream_total = int(sum(snap["steps"][f"STREAM_CTAA:{p}"] for p in PHASE_NAMES))
    stream_passive_eps = int(snap["episodes"]["STREAM_CTAA:P1"] + snap["episodes"]["STREAM_CTAA:P2"]
                             + snap["episodes"]["STREAM_CTAA:P3"] - stream_intervention_eps)
    finite = bool(all(np.isfinite(arms[a][p][k]) for a in ARMS for p in PHASE_NAMES
                      for k in ("precision", "recall", "f1"))
                  and all(np.isfinite(v) for v in post_switch_steps.values() if v is not None)
                  and all(np.isfinite(r["max_abs_z"]) for r in monitor_records.values()))
    out = {
        "arms": arms,
        "stream": {
            "detections": detections,
            "adaptations": adaptations,
            "monitor": monitor_records,
            "decisions": stream_decisions,
            "intervention_episodes": int(stream_intervention_eps),
            "post_switch_steps": post_switch_steps,
            "s0_P1": float(s0_1),
            "total_steps": stream_total,
            "oracle_total_steps": oracle_total,
            "overhead_steps": int(stream_total - oracle_total),
            "passive_episodes": stream_passive_eps,
            "budget_steps": snap["steps"],
            "budget_episodes": snap["episodes"],
        },
        "oracle": {"decisions": oracle_decisions, "ac": oracle_ac,
                   "intervention_episodes": int(sum(arms["ORACLE_CTAA"][p]["n_intervention"] for p in PHASE_NAMES)),
                   "passive_episodes": int(sum(snap["episodes"][f"ORACLE_CTAA:{p}"] for p in PHASE_NAMES)
                                           - sum(arms["ORACLE_CTAA"][p]["n_intervention"] for p in PHASE_NAMES)),
                   "total_steps": oracle_total,
                   "budget_steps": {p: int(snap["steps"][f"ORACLE_CTAA:{p}"]) for p in PHASE_NAMES},
                   "budget_episodes": {p: int(snap["episodes"][f"ORACLE_CTAA:{p}"]) for p in PHASE_NAMES}},
        "finite": finite,
    }
    if verbose:
        print(f"[seed {seed}] STREAM det P2={detections['P2']['raw_steps']} P3={detections['P3']['raw_steps']} "
              f"| dec={stream_decisions} | inter={stream_intervention_eps} | total_steps={stream_total} "
              f"(oracle {oracle_total}) | monitor_alarms="
              f"{[monitor_records[p]['false_alarms'] for p in PHASE_NAMES]} "
              f"max|z|={[round(monitor_records[p]['max_abs_z'], 3) for p in PHASE_NAMES]}")
        for arm in ARMS:
            print(f"  {arm:11s} " + " | ".join(
                f"{p}:F1={arms[arm][p]['f1']:.3f}({arms[arm][p]['fp']},{arms[arm][p]['fn']})"
                for p in PHASE_NAMES))
    return out


def run_experiment(verbose: bool = True) -> dict:
    started = time.time()
    by_seed = {}
    for seed in A_SEEDS:
        by_seed[str(seed)] = run_seed(seed, verbose=verbose)
    return {
        "milestone": "AX-MATH-00.11",
        "kind": "ocd_ctaa_stream_experiment",
        "hyper": {
            "noise_std": NOISE, "t_ep": T_EP, "n_window": N_WINDOW, "n_extra": N_EXTRA,
            "a_seeds": list(A_SEEDS), "phase_offset": PHASE_OFFSET, "monitor_offset": MONITOR_OFFSET,
            "n_monitor": N_MONITOR, "oracle_inter_base": ORACLE_INTER_BASE,
            "stream_inter_base": STREAM_INTER_BASE, "stream_pool": STREAM_POOL,
            "dt_alpha": DT_ALPHA, "dt_threshold": DT_THRESHOLD,
            "ac_threshold": AC_THRESHOLD, "audit_threshold": AUDIT_THRESHOLD,
            "phases": list(PHASE_NAMES), "arms": list(ARMS), "d": D, "lags": list(LAGS),
        },
        "by_seed": by_seed,
        "seconds": round(time.time() - started, 2),
    }


def main() -> int:
    res = run_experiment(verbose=True)
    out = ROOT / "runs" / "ax_math_00_11_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入: {out}  ({res['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())