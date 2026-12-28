#!/usr/bin/env python3
"""AX-MATH-00.14 验收脚本 —— 自适应预算触发式审计 ABP-0.1（CTAA-0.3）。

流程：
    1. 子进程跑全量 pytest → runs/pytest_last_run_00_14.txt
    2. 写源头指纹 → runs/source_manifest_00_14.json
    3. 当场跑 00.14 实验（canon 3 + dev 26 + holdout 12 种子 × 7 臂）
    4. 现场复验 canon 种子 101、201 逐位一致
    5. 依 docs/ax_math_00_14_protocol.md 的 C1–C7 与 H14a–H14e 判定（逐字面，不改阈值）
    6. 写 runs/ax_math_00_14_results.json、runs/ax_math_00_14_acceptance.json、docs/ax_math_00_14_report.md
用法：python experiments/ax_math_00_14_acceptance.py
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_14_adaptive_budget as bench  # noqa: E402

CST = timezone(timedelta(hours=8))
EPS = 1e-9
PH = ("P1", "P2", "P3")


def check_pytest():
    p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"],
                       cwd=ROOT, capture_output=True, text=True)
    raw = (p.stdout or "") + (p.stderr or "")
    rp = ROOT / "runs" / "pytest_last_run_00_14.txt"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(f"$ python -m pytest tests -q --tb=short\n[exit code {p.returncode}]\n\n{raw}", encoding="utf-8")
    m = re.search(r"(\d+) passed", raw)
    m2 = re.search(r"(\d+) failed", raw)
    return {"passed": p.returncode == 0, "n_passed": int(m.group(1)) if m else 0,
            "n_failed": int(m2.group(1)) if m2 else 0,
            "summary": raw.strip().splitlines()[-1] if raw.strip() else ""}


def context_manifest():
    files = []
    for sub in ("aionx", "tests", "experiments"):
        for f in sorted((ROOT / sub).rglob("*.py")):
            files.append({"path": str(f.relative_to(ROOT)),
                          "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                          "bytes": f.stat().st_size})
    blob = json.dumps(files, ensure_ascii=False, sort_keys=True).encode()
    manifest = {"files": files, "manifest_sha256": hashlib.sha256(blob).hexdigest()}
    (ROOT / "runs" / "source_manifest_00_14.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _archived_00_11():
    p = ROOT / "runs" / "ax_math_00_11_results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _rate(summary, arm, phase):
    return summary["perfect"][arm][phase] / float(summary["n_seeds"])


def _perfect(entry, phase):
    return entry["arms"]["STREAM_ABP"][phase]["precision"] == 1.0 and \
        entry["arms"]["STREAM_ABP"][phase]["recall"] == 1.0


def decide_h14(res):
    canon, dev, hold = res["by_canon"], res["by_dev"], res["by_holdout"]
    sc, sd, sh = res["summary"]["canon"], res["summary"]["dev"], res["summary"]["holdout"]
    canon_seeds = [str(s) for s in bench.CANON_SEEDS]
    dev_seeds = [str(s) for s in bench.DEV_SEEDS]
    hold_seeds = [str(s) for s in bench.HOLDOUT_SEEDS]

    # ---------- H14a：P1 保持便宜且与 B=2 逐位等价（dev + holdout 判定，canon 一并记录） ----------
    h14a_clause1_detail = {}
    h14a_clause1 = True
    for name, grp, seeds in (("canon", canon, canon_seeds), ("dev", dev, dev_seeds), ("holdout", hold, hold_seeds)):
        bad = [s for s in seeds
               if abs(grp[s]["arms"]["STREAM_ABP"]["P1"]["f1"] - grp[s]["arms"]["STREAM_RCS_B2"]["P1"]["f1"]) > 1e-12]
        h14a_clause1_detail[name] = bad
        if name in ("dev", "holdout") and bad:
            h14a_clause1 = False
    h14a_clause2 = True
    for grp in (canon, dev, hold):
        for v in grp.values():
            a = v["arms"]["STREAM_ABP"]["P1"]
            if a["stage"] == "round1":
                if not (a["n_intervention"] == 2 and a["picks"] == a["picks_round1"] and a["picks_expanded"] == []):
                    h14a_clause2 = False
            elif a["stage"] == "expanded":
                if a["picks_expanded"] == [] or a["n_intervention"] != len(a["picks"]):
                    h14a_clause2 = False
    p1_exp_rate = {
        "dev": sd["abp_stage_counts"]["STREAM_ABP"]["P1"]["expanded"] / float(len(dev_seeds)),
        "holdout": sh["abp_stage_counts"]["STREAM_ABP"]["P1"]["expanded"] / float(len(hold_seeds)),
    }
    p1_inter_mean = {"dev": sd["abp_mean_intervention_by_phase"]["STREAM_ABP"]["P1"],
                     "holdout": sh["abp_mean_intervention_by_phase"]["STREAM_ABP"]["P1"]}
    h14a_clause3 = bool(p1_exp_rate["dev"] <= 0.20 + EPS and p1_exp_rate["holdout"] <= 0.20 + EPS
                        and p1_inter_mean["dev"] <= 2.5 + EPS and p1_inter_mean["holdout"] <= 2.5 + EPS)
    h14a = bool(h14a_clause1 and h14a_clause2 and h14a_clause3)

    # ---------- H14b：P3 新拓扑 G3 恢复 ----------
    p3_perfect = {"dev": _rate(sd, "STREAM_ABP", "P3"), "holdout": _rate(sh, "STREAM_ABP", "P3")}
    p3_mean = {"dev": sd["mean_f1"]["STREAM_ABP"]["P3"], "holdout": sh["mean_f1"]["STREAM_ABP"]["P3"]}
    p3_gain = {"dev": sd["mean_f1"]["STREAM_ABP"]["P3"] - sd["mean_f1"]["STREAM_RCS_B2"]["P3"],
               "holdout": sh["mean_f1"]["STREAM_ABP"]["P3"] - sh["mean_f1"]["STREAM_RCS_B2"]["P3"]}
    p3_exp_rate = {
        "dev": sd["abp_stage_counts"]["STREAM_ABP"]["P3"]["expanded"] / float(len(dev_seeds)),
        "holdout": sh["abp_stage_counts"]["STREAM_ABP"]["P3"]["expanded"] / float(len(hold_seeds)),
    }
    h14b_clauses = {
        "perfect_dev": bool(p3_perfect["dev"] >= 24 / 26 - EPS),
        "perfect_holdout": bool(p3_perfect["holdout"] >= 11 / 12 - EPS),
        "mean_dev": bool(p3_mean["dev"] >= 0.995 - EPS),
        "mean_holdout": bool(p3_mean["holdout"] >= 0.995 - EPS),
        "gain_dev": bool(p3_gain["dev"] >= 0.02 - EPS),
        "gain_holdout": bool(p3_gain["holdout"] >= 0.02 - EPS),
        "expand_rate_dev": bool(p3_exp_rate["dev"] >= 0.80 - EPS),
        "expand_rate_holdout": bool(p3_exp_rate["holdout"] >= 0.80 - EPS),
    }
    h14b = bool(all(h14b_clauses.values()))

    # ---------- H14c：成本 ----------
    cost = {}
    h14c_ok = True
    for name, sm in (("dev", sd), ("holdout", sh)):
        mi = sm["intervention_episodes"]["STREAM_ABP"]
        ts = sm["total_steps"]["STREAM_ABP"]
        ok = bool(4 - EPS <= mi <= 10 + EPS and 12400 + EPS < ts <= 13800 + EPS)
        cost[name] = {"mean_intervention": mi, "mean_total_steps": ts, "ok": ok}
        h14c_ok = h14c_ok and ok
    h14c = bool(h14c_ok)

    # ---------- H14d：P2 保持 ----------
    fired_dev = sum(1 for s in dev_seeds if dev[s]["arms"]["STREAM_ABP"]["P2"]["audit"])
    fired_hold = sum(1 for s in hold_seeds if hold[s]["arms"]["STREAM_ABP"]["P2"]["audit"])
    gate_closed_rate = 1.0 - (fired_dev + fired_hold) / float(len(dev_seeds) + len(hold_seeds))
    p2_diff = {}
    for name, grp, seeds in (("dev", dev, dev_seeds), ("holdout", hold, hold_seeds)):
        p2_diff[name] = [s for s in seeds
                         if abs(grp[s]["arms"]["STREAM_ABP"]["P2"]["f1"] - grp[s]["arms"]["STREAM_RCS_B2"]["P2"]["f1"]) > 1e-12]
    h14d_clauses = {
        "perfect_dev": bool(_rate(sd, "STREAM_ABP", "P2") >= 24 / 26 - EPS),
        "perfect_holdout": bool(_rate(sh, "STREAM_ABP", "P2") >= 11 / 12 - EPS),
        "gate_closed_rate": bool(gate_closed_rate >= 0.95 - EPS),
        "same_as_rcs_b2": bool(not p2_diff["dev"] and not p2_diff["holdout"]),
    }
    h14d = bool(all(h14d_clauses.values()))

    # ---------- H14e：STREAM_CTAA 与 00.11 存档逐位一致 ----------
    arch = _archived_00_11()
    h14e = None
    h14e_detail = {}
    if arch is not None:
        per_seed = {}
        for s in canon_seeds:
            nw, od = canon[s], arch["by_seed"][s]
            items = {
                "STREAM_f1_P1": math.isclose(nw["arms"]["STREAM_CTAA"]["P1"]["f1"], od["arms"]["STREAM_CTAA"]["P1"]["f1"], rel_tol=0, abs_tol=1e-12),
                "STREAM_f1_P2": math.isclose(nw["arms"]["STREAM_CTAA"]["P2"]["f1"], od["arms"]["STREAM_CTAA"]["P2"]["f1"], rel_tol=0, abs_tol=1e-12),
                "STREAM_f1_P3": math.isclose(nw["arms"]["STREAM_CTAA"]["P3"]["f1"], od["arms"]["STREAM_CTAA"]["P3"]["f1"], rel_tol=0, abs_tol=1e-12),
                "ORACLE_f1_P1": math.isclose(nw["arms"]["ORACLE_CTAA"]["P1"]["f1"], od["arms"]["ORACLE_CTAA"]["P1"]["f1"], rel_tol=0, abs_tol=1e-12),
                "ORACLE_f1_P2": math.isclose(nw["arms"]["ORACLE_CTAA"]["P2"]["f1"], od["arms"]["ORACLE_CTAA"]["P2"]["f1"], rel_tol=0, abs_tol=1e-12),
                "ORACLE_f1_P3": math.isclose(nw["arms"]["ORACLE_CTAA"]["P3"]["f1"], od["arms"]["ORACLE_CTAA"]["P3"]["f1"], rel_tol=0, abs_tol=1e-12),
                "total_steps": nw["streams"]["STREAM_CTAA"]["total_steps"] == od["stream"]["total_steps"],
                "intervention_episodes": nw["streams"]["STREAM_CTAA"]["intervention_episodes"] == od["stream"]["intervention_episodes"],
                "det_raw_P2": nw["streams"]["STREAM_CTAA"]["detections"]["P2"]["raw_steps"] == od["stream"]["detections"]["P2"]["raw_steps"],
                "det_raw_P3": nw["streams"]["STREAM_CTAA"]["detections"]["P3"]["raw_steps"] == od["stream"]["detections"]["P3"]["raw_steps"],
            }
            per_seed[s] = items
        h14e = bool(all(all(v.values()) for v in per_seed.values()))
        h14e_detail = per_seed

    # ---------- 诊断（非假设） ----------
    diag = {"p3_failures": {}, "p1_failures": {}, "p2_failures": {}}
    for name, grp, seeds in (("dev", dev, dev_seeds), ("holdout", hold, hold_seeds)):
        fails = []
        for s in seeds:
            a = grp[s]["arms"]["STREAM_ABP"]["P3"]
            if a["precision"] < 1.0 or a["recall"] < 1.0:
                fails.append({"seed": s, "stage": a.get("stage"), "picks_round1": a.get("picks_round1"),
                              "picks_expanded": a.get("picks_expanded"), "fp": a["fp"], "fn": a["fn"],
                              "f1": a["f1"],
                              "oracle_abp_f1": grp[s]["arms"]["ORACLE_ABP"]["P3"]["f1"],
                              "oracle_abp_stage": grp[s]["arms"]["ORACLE_ABP"]["P3"].get("stage"),
                              "rcs_b2_f1": grp[s]["arms"]["STREAM_RCS_B2"]["P3"]["f1"]})
        diag["p3_failures"][name] = fails
        diag["p1_failures"][name] = [s for s in seeds if not _perfect(grp[s], "P1")]
        diag["p2_failures"][name] = [
            {"seed": s, "abp": grp[s]["arms"]["STREAM_ABP"]["P2"]["f1"],
             "rcs_b2": grp[s]["arms"]["STREAM_RCS_B2"]["P2"]["f1"],
             "ctaa": grp[s]["arms"]["STREAM_CTAA"]["P2"]["f1"],
             "oracle_ctaa": grp[s]["arms"]["ORACLE_CTAA"]["P2"]["f1"],
             "oracle_abp": grp[s]["arms"]["ORACLE_ABP"]["P2"]["f1"]}
            for s in seeds if not _perfect(grp[s], "P2")]
    diag["p3_fn_total"] = {name: int(sum(grp[s]["arms"]["STREAM_ABP"]["P3"]["fn"] for s in seeds))
                           for name, grp, seeds in (("dev", dev, dev_seeds), ("holdout", hold, hold_seeds))}
    diag["p3_fp_total"] = {name: int(sum(grp[s]["arms"]["STREAM_ABP"]["P3"]["fp"] for s in seeds))
                           for name, grp, seeds in (("dev", dev, dev_seeds), ("holdout", hold, hold_seeds))}
    diag["p3_fn_total_rcs"] = {name: int(sum(grp[s]["arms"]["STREAM_RCS_B2"]["P3"]["fn"] for s in seeds))
                               for name, grp, seeds in (("dev", dev, dev_seeds), ("holdout", hold, hold_seeds))}
    diag["p3_fp_total_rcs"] = {name: int(sum(grp[s]["arms"]["STREAM_RCS_B2"]["P3"]["fp"] for s in seeds))
                               for name, grp, seeds in (("dev", dev, dev_seeds), ("holdout", hold, hold_seeds))}
    diag["expansion_p1_seeds"] = {"dev": [s for s in dev_seeds if dev[s]["arms"]["STREAM_ABP"]["P1"].get("stage") == "expanded"],
                                  "holdout": [s for s in hold_seeds if hold[s]["arms"]["STREAM_ABP"]["P1"].get("stage") == "expanded"]}

    supported = bool(h14a and h14b and h14c and h14d)
    verdict = (
        "支持 H14：ABP-0.1 在三阶段成立（P1/P2 保持便宜、P3 恢复、成本仍显著低于全审计）"
        if supported else
        "按预注册字面 H14 总体拒绝（部分支持）："
        f"H14a {'✅' if h14a else '❌'}（P1 逐位等价 {h14a_clause1}，round1 账目 {h14a_clause2}，扩张率/干预均值 {h14a_clause3}）、"
        f"H14b {'✅' if h14b else '❌'}（P3 完美 dev {sd['perfect']['STREAM_ABP']['P3']}/{len(dev_seeds)}、"
        f"holdout {sh['perfect']['STREAM_ABP']['P3']}/{len(hold_seeds)}；均值 {p3_mean['dev']:.4f}/{p3_mean['holdout']:.4f}；"
        f"提升 {p3_gain['dev']:+.4f}/{p3_gain['holdout']:+.4f}；扩张率 {p3_exp_rate['dev']:.3f}/{p3_exp_rate['holdout']:.3f}）、"
        f"H14c {'✅' if h14c else '❌'}（成本）、H14d {'✅' if h14d else '❌'}（P2 dev 完美 {sd['perfect']['STREAM_ABP']['P2']}/{len(dev_seeds)}）、"
        f"H14e {'✅' if h14e else '❌'}（00.11 对齐）")
    return {
        "H14a_p1_cheap_and_equivalent": h14a,
        "H14a_clause1_p1_f1_equal_to_rcs_b2": h14a_clause1,
        "H14a_clause2_round1_accounting": h14a_clause2,
        "H14a_clause3_expansion_rate_and_mean_inter": h14a_clause3,
        "H14a_clause1_detail": h14a_clause1_detail,
        "H14b_p3_recovered": h14b, "H14b_clauses": h14b_clauses,
        "H14c_cost": h14c, "H14c_detail": cost,
        "H14d_p2_maintained": h14d, "H14d_clauses": h14d_clauses,
        "H14e_matches_00_11_archive": h14e, "H14e_detail": h14e_detail,
        "supported": supported, "verdict": verdict,
        "p1_expansion_rate": p1_exp_rate, "p1_mean_intervention": p1_inter_mean,
        "p3_perfect_rate": p3_perfect, "p3_mean_f1": p3_mean, "p3_gain_vs_rcs_b2": p3_gain,
        "p3_expansion_rate": p3_exp_rate,
        "gate_closed_rate_p2": gate_closed_rate,
        "fired_P2": {"dev": fired_dev, "holdout": fired_hold},
        "p2_diff_vs_rcs_b2": p2_diff,
        "means": {"canon": sc["mean_f1"], "dev": sd["mean_f1"], "holdout": sh["mean_f1"]},
        "perfect_rate": {"dev": sd["perfect"], "holdout": sh["perfect"]},
        "diffs": {"dev": sd["diffs_vs_STREAM_CTAA"], "holdout": sh["diffs_vs_STREAM_CTAA"]},
        "diagnostics": diag,
    }


def check_reproducibility(res):
    out = {}
    for sd in (101, 201):
        again = bench.run_seed(sd, verbose=False)
        ref = res["by_canon"][str(sd)]
        out[str(sd)] = bool(again["arms"] == ref["arms"] and again["streams"] == ref["streams"]
                            and again["stage_trace"] == ref["stage_trace"])
    out["all_equal"] = all(out[str(sd)] for sd in (101, 201))
    return out


def build_checks(pytest_res, res, repro, h14, manifest):
    h = res["hyper"]
    checks = {}
    checks["C1_pytest"] = {"passed": pytest_res["passed"],
                           "detail": f"{pytest_res['n_passed']} passed / {pytest_res['n_failed']} failed"}

    consts = bool(h["budget"] == 2 and h["b0"] == 2 and h["ac_tau"] == 0.2 and h["cov_bonus"] == 2.0
                  and h["temp"] == 10.0 and h["ac_threshold"] == 0.15 and h["audit_threshold"] == 10.0
                  and h["dt_alpha"] == 0.02 and h["dt_threshold"] == 0.8 and h["noise"] == 0.1
                  and h["T_ep"] == 200 and h["n_window"] == 16 and h["n_extra"] == 8
                  and h["D"] == 8 and h["lags"] == [1]
                  and h["canon_seeds"] == [101, 201, 301]
                  and h["dev_seeds"] == list(bench.DEV_SEEDS) and len(bench.DEV_SEEDS) == 26
                  and h["holdout_seeds"] == list(bench.HOLDOUT_SEEDS) and len(bench.HOLDOUT_SEEDS) == 12
                  and h["oracle_inter_base"] == 500 and h["stream_inter_base"] == 1500
                  and h["arms"] == list(bench.ARMS))

    budget_ok = True
    budget_bad = []
    exp_set_ok = True
    det_ok = True
    det_diff_ctaa_rcs = 0
    det_diff_abp_rcs_same_p1 = 0
    det_diff_abp_rcs_other_p1 = 0
    det_same_structure_pairs = 0
    det_diff_detail = []
    for group in ("by_canon", "by_dev", "by_holdout"):
        for s, v in res[group].items():
            arms = v["arms"]
            if any(arms["NO_ADAPT"][p]["n_intervention"] != 0 for p in PH):
                budget_bad.append(f"{s}:NO_ADAPT")
            for a in ("STREAM_CTAA", "ORACLE_CTAA"):
                if v["streams"][a]["intervention_episodes"] != 16 or v["streams"][a]["total_steps"] not in (14800, 14400):
                    budget_bad.append(f"{s}:{a}:totals")
            if v["streams"]["STREAM_CTAA"]["total_steps"] != 14800:
                budget_bad.append(f"{s}:STREAM_CTAA:steps")
            if v["streams"]["ORACLE_CTAA"]["total_steps"] != 14400:
                budget_bad.append(f"{s}:ORACLE_CTAA:steps")
            for a in ("STREAM_RCS_B2", "ORACLE_RCS_B2"):
                for p in PH:
                    if arms[a][p]["audit"] and arms[a][p]["n_intervention"] != 2:
                        budget_bad.append(f"{s}:{a}:{p}")
                if sum(arms[a][p]["n_intervention"] for p in PH) > 6:
                    budget_bad.append(f"{s}:{a}:sum>6")
            for a in ("STREAM_ABP", "ORACLE_ABP"):
                for p in PH:
                    x = arms[a][p]
                    st = x.get("stage")
                    if st == "passive":
                        if not (x["n_intervention"] == 0 and x["picks"] == [] and x["picks_round1"] == [] and x["picks_expanded"] == []):
                            budget_bad.append(f"{s}:{a}:{p}:passive")
                    elif st == "round1":
                        if not (x["n_intervention"] == 2 and x["picks"] == x["picks_round1"] and x["picks_expanded"] == [] and len(x["picks_round1"]) == 2):
                            budget_bad.append(f"{s}:{a}:{p}:round1")
                    elif st == "expanded":
                        r1, ex = x["picks_round1"], x["picks_expanded"]
                        if not (len(r1) == 2 and len(ex) >= 1 and not (set(r1) & set(ex))
                                and x["picks"] == r1 + ex and x["n_intervention"] == len(x["picks"]) <= 8
                                and 6 not in ex and 7 not in ex):
                            budget_bad.append(f"{s}:{a}:{p}:expanded")
                        # 精确复算：picks_expanded == 剩余干净列（ac<0.2 且不在 r1）——用 stage_trace 的 ac（同输入确定性）
                        if a == "STREAM_ABP" and p in v["stage_trace"]:
                            ac = v["stage_trace"][p]["ac"]
                            expect = [j for j in range(8) if float(ac[j]) < 0.2 and j not in r1]
                            if ex != expect:
                                exp_set_ok = False
                    else:
                        budget_bad.append(f"{s}:{a}:{p}:stage")
            for p in ("P2", "P3"):
                raw = {a: v["streams"][a]["detections"][p]["raw_steps"] for a in bench.STREAM_ARMS}
                if len(set(raw.values())) != 1 or None in raw.values():
                    det_ok = False
                if raw["STREAM_CTAA"] != raw["STREAM_RCS_B2"]:
                    det_diff_ctaa_rcs += 1
                    det_diff_detail.append({"group": group, "seed": s, "phase": p,
                                            "ctaa": raw["STREAM_CTAA"], "rcs_b2": raw["STREAM_RCS_B2"],
                                            "abp": raw["STREAM_ABP"],
                                            "ctaa_p1_f1": arms["STREAM_CTAA"]["P1"]["f1"],
                                            "rcs_p1_f1": arms["STREAM_RCS_B2"]["P1"]["f1"],
                                            "abp_p1_stage": arms["STREAM_ABP"]["P1"].get("stage")})
                same_p1 = arms["STREAM_ABP"]["P1"].get("stage") == "round1"
                if same_p1:
                    det_same_structure_pairs += 1
                    if raw["STREAM_ABP"] != raw["STREAM_RCS_B2"]:
                        det_diff_abp_rcs_same_p1 += 1
                else:
                    if raw["STREAM_ABP"] != raw["STREAM_RCS_B2"]:
                        det_diff_abp_rcs_other_p1 += 1
    budget_ok = bool(budget_ok and not budget_bad)
    det_rule_ok = bool(det_ok and det_diff_ctaa_rcs == 0 and det_diff_abp_rcs_same_p1 == 0)
    checks["C2_fairness"] = {"passed": bool(consts and budget_ok and exp_set_ok and det_rule_ok),
                             "detail": {"constants": consts, "budget_ok": budget_ok,
                                        "budget_bad": budget_bad[:20],
                                        "expanded_set_exact_via_trace_ac": exp_set_ok,
                                        "detections_same_across_arms": det_ok,
                                        "det_ctaa_vs_rcs_b2_diff_count": det_diff_ctaa_rcs,
                                        "det_ctaa_vs_rcs_b2_diff_detail": det_diff_detail,
                                        "det_diff_abp_rcs_same_p1_structure": det_diff_abp_rcs_same_p1,
                                        "det_diff_abp_rcs_other_p1_structure": det_diff_abp_rcs_other_p1,
                                        "det_same_structure_pairs": det_same_structure_pairs,
                                        "total_switch_seed_phases": 41 * 2,
                                        "budget": 2, "dev_n": len(bench.DEV_SEEDS), "holdout_n": len(bench.HOLDOUT_SEEDS)}}

    mech_ok = bool(h14["H14a_p1_cheap_and_equivalent"] and h14["H14b_p3_recovered"]
                   and h14["H14c_cost"] and h14["H14d_p2_maintained"]
                   and h14["H14e_matches_00_11_archive"])
    checks["C3_mechanism_real"] = {"passed": mech_ok,
                                   "detail": {"H14a": h14["H14a_p1_cheap_and_equivalent"],
                                              "H14a_clause1": h14["H14a_clause1_p1_f1_equal_to_rcs_b2"],
                                              "H14a_clause2": h14["H14a_clause2_round1_accounting"],
                                              "H14a_clause3": h14["H14a_clause3_expansion_rate_and_mean_inter"],
                                              "H14b": h14["H14b_p3_recovered"], "H14b_clauses": h14["H14b_clauses"],
                                              "H14c": h14["H14c_cost"], "H14c_detail": h14["H14c_detail"],
                                              "H14d": h14["H14d_p2_maintained"], "H14d_clauses": h14["H14d_clauses"],
                                              "H14e": h14["H14e_matches_00_11_archive"],
                                              "p3_diagnostics": {"p3_fn_total": h14["diagnostics"]["p3_fn_total"],
                                                                 "p3_fp_total": h14["diagnostics"]["p3_fp_total"],
                                                                 "p3_fn_total_rcs": h14["diagnostics"]["p3_fn_total_rcs"],
                                                                 "p3_fp_total_rcs": h14["diagnostics"]["p3_fp_total_rcs"],
                                                                 "p3_failures": h14["diagnostics"]["p3_failures"]}}}
    checks["C4_reproducibility"] = {"passed": bool(pytest_res["passed"] and repro["all_equal"]),
                                    "detail": repro}
    checks["C5_no_leakage"] = {"passed": bool(pytest_res["passed"]),
                               "detail": "tests/unit/test_adaptive_budget.py::test_signature_no_truth"}
    bad = []
    for group in ("by_canon", "by_dev", "by_holdout"):
        for s, v in res[group].items():
            if not v["finite"]:
                bad.append(f"{group}.{s}.finite_flag")
            for arm, m in v["arms"].items():
                for k, val in m.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isfinite(float(val)):
                        bad.append(f"{group}.{s}.{arm}.{k}")
            for arm in bench.STREAM_ARMS:
                for k, mo in v["streams"][arm]["monitor"].items():
                    if not math.isfinite(float(mo["max_abs_z"])):
                        bad.append(f"{group}.{s}.{arm}.monitor.{k}")
            for p, tr in v["stage_trace"].items():
                for k in ("passive_f1", "f1_after_round1"):
                    if k in tr and tr[k] is not None and not math.isfinite(float(tr[k])):
                        bad.append(f"{group}.{s}.trace.{p}.{k}")
    checks["C6_numeric_health"] = {"passed": len(bad) == 0, "detail": {"nonfinite": bad}}

    mp = ROOT / "runs" / "audit_mutation_report.json"
    mut_ok, mut_detail = False, "audit_mutation_report.json 不存在"
    if mp.exists():
        rep = json.loads(mp.read_text(encoding="utf-8"))
        byid = {r["id"]: r for r in rep.get("results", [])}
        need = ["M57", "M58", "M59", "M60", "M61", "M62"]
        caught = {k: bool(byid.get(k, {}).get("caught")) for k in need}
        mut_ok = (all(caught.values()) and bool(rep.get("baseline_passed"))
                  and rep.get("mutations_total") == 62 and bool(rep.get("all_caught")))
        mut_detail = {"caught": caught, "mutations_total": rep.get("mutations_total"),
                      "mutations_caught": rep.get("mutations_caught"),
                      "all_caught": rep.get("all_caught")}
    checks["C7_authenticity"] = {"passed": bool(mut_ok),
                                 "detail": {"manifest": manifest["manifest_sha256"], "mutation": mut_detail}}
    return checks


def write_report(res, checks, h14, manifest, started, duration_s, pytest_res, repro):
    all_ok = all(c["passed"] for c in checks.values())
    sm = res["summary"]
    out = []
    a = out.append
    a("# AX-MATH-00.14 验收报告 —— 自适应预算触发式审计 ABP-0.1（CTAA-0.3）")
    a("")
    a(f"- **生成时间**：{started.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    a(f"- **运行环境**：Python {platform.python_version()} / NumPy {np.__version__} / torch {__import__('torch').__version__} / {platform.platform()}")
    a("- **协议**：`docs/ax_math_00_14_protocol.md`（预注册；阈值与判据在跑 dev/holdout 之前冻结，未改）")
    a(f"- **源码指纹**：`{manifest['manifest_sha256']}`（`runs/source_manifest_00_14.json`）")
    failed = [k for k, v in checks.items() if not v["passed"]]
    a(f"- **工程判据（C1–C7）**：{'✅ 全部通过，可验收为 AX-MATH-00.14 v1.0' if all_ok else '⚠️ 存在未通过项（按预注册判据字面：' + '、'.join(failed) + '；均已在 §6 表下与 §7 逐项写明原因，未改任何阈值/判据）'}")
    a(f"- **研究假设 H14 结论**：**{h14['verdict']}**")
    a(f"- **总耗时**：{duration_s:.0f}s")
    a("")
    a("## 1. 问题与机制")
    a("")
    a("00.13 的负结果：固定预算 B=2 的 RCS-0.1 选题在 H8 同拓扑（P1）够用，但在 G3 新拓扑（P3：6←3、7←4）上「探测沉默」时不加钱，dev 完美 9/27、holdout 4/13。00.14 让预算**随探测结果自适应**：")
    a("")
    a("- **ABP-0.1**（`aionx/primitives/adaptive_budget.py::adapt_triggered_adaptive`）：门/被动路径与 CTAA-0.1/0.2 完全一致；门开 → 第一轮按 RCS-0.1 选 top-2 源列（`picks_round1`）只审这 2 列；然后跑**干净父边认证** `high_ac_clean_parents_ok(S1, ac, ac_tau=0.2, hi_threshold=0.15)`：混杂目标 `T_high={i: ac_i≥0.15}` 里**每个**目标都已有一条来自干净源列（`ac_j<0.2`）的被接受交叉父边 → 停（`stage=\"round1\"`，2 条）；否则 → **扩张**（`stage=\"expanded\"`）：补审剩余全部干净源列 `picks_expanded`，两轮审计列取第二轮结果、其余列保留第一轮；最后 `refit_with_structure`。")
    a("- 辅助量：`high_ac_targets`、`high_ac_clean_parents_ok`、`count_high_ac_additions`（诊断）；返回值公开 `stage / picks_round1 / picks_expanded / certified_round1 / additions_high_ac`。")
    a("- 基准、常数、检测器、三阶段（P1 H8 ρ=0.7 → P2 去混杂 ρ=0 → P3 G3 ρ=0.7）与 00.10–00.13 完全相同；种子全新：canon 101/201/301（设计集）、dev 26 个（40001..42501）、holdout 12 个（50001..61001，冻结前从未运行）。")
    a("")
    a("## 2. 主结果（三套种子 × 七臂 × 三阶段 均值 F1）")
    a("")
    a("| 臂 | canon P1/P2/P3 | dev P1/P2/P3（n=26） | holdout P1/P2/P3（n=12，冻结前未运行） |")
    a("|---|---|---|---|")
    for arm in bench.ARMS:
        c = " ".join(f"{sm['canon']['mean_f1'][arm][p]:.4f}" for p in PH)
        d = " ".join(f"{sm['dev']['mean_f1'][arm][p]:.4f}" for p in PH)
        hh = " ".join(f"{sm['holdout']['mean_f1'][arm][p]:.4f}" for p in PH)
        a(f"| `{arm}` | {c} | {d} | {hh} |")
    a("")
    a("完美率（precision=recall=1 的种子数 / 总种子数）：")
    a("")
    a("| 臂 | dev P1 | dev P2 | dev P3 | holdout P1 | holdout P2 | holdout P3 |")
    a("|---|---|---|---|---|---|---|")
    for arm in bench.ARMS:
        a("| `{}` | {} | {} | {} | {} | {} | {} |".format(
            arm,
            f"{sm['dev']['perfect'][arm]['P1']}/{sm['dev']['n_seeds']}",
            f"{sm['dev']['perfect'][arm]['P2']}/{sm['dev']['n_seeds']}",
            f"{sm['dev']['perfect'][arm]['P3']}/{sm['dev']['n_seeds']}",
            f"{sm['holdout']['perfect'][arm]['P1']}/{sm['holdout']['n_seeds']}",
            f"{sm['holdout']['perfect'][arm]['P2']}/{sm['holdout']['n_seeds']}",
            f"{sm['holdout']['perfect'][arm]['P3']}/{sm['holdout']['n_seeds']}"))
    a("")
    a("### 2.1 canon（设计集）")
    a("")
    a("| 种子 | STREAM_ABP P1/P2/P3 F1 | ABP P1/P2/P3 stage（picks） | STREAM_RCS_B2 P1/P2/P3 | STREAM_CTAA P1/P2/P3 | ORACLE_ABP P1/P2/P3 |")
    a("|---|---|---|---|---|---|")
    for s in (str(x) for x in bench.CANON_SEEDS):
        v = res["by_canon"][s]
        ar = v["arms"]
        f = lambda arm: "/".join(f"{ar[arm][p]['f1']:.4f}" for p in PH)  # noqa: E731
        st = " / ".join(f"{ar['STREAM_ABP'][p]['stage']}({ar['STREAM_ABP'][p]['picks']})" for p in PH)
        a(f"| {s} | {f('STREAM_ABP')} | {st} | {f('STREAM_RCS_B2')} | {f('STREAM_CTAA')} | {f('ORACLE_ABP')} |")
    a("")
    a("### 2.2 holdout 全部 12 个种子（协议冻结前从未运行）")
    a("")
    a("| 种子 | ABP P1 | ABP P2 | ABP P3 | P3 stage（r1 / exp） | RCS_B2 P3 | CTAA P3 | ORACLE_ABP P3 |")
    a("|---|---|---|---|---|---|---|---|")
    for s, v in res["by_holdout"].items():
        ar = v["arms"]
        p3 = ar["STREAM_ABP"]["P3"]
        a(f"| {s} | {ar['STREAM_ABP']['P1']['f1']:.4f} | {ar['STREAM_ABP']['P2']['f1']:.4f} | {p3['f1']:.4f} | "
          f"{p3['stage']}（{p3['picks_round1']} / {p3['picks_expanded']}） | {ar['STREAM_RCS_B2']['P3']['f1']:.4f} | "
          f"{ar['STREAM_CTAA']['P3']['f1']:.4f} | {ar['ORACLE_ABP']['P3']['f1']:.4f} |")
    a("")
    a("## 3. 成本与阶段分布（预算账本）")
    a("")
    a("| 臂 | canon 干预/总步数 | dev 干预/总步数 | holdout 干预/总步数 |")
    a("|---|---|---|---|")
    for arm in bench.ARMS:
        a(f"| `{arm}` | {sm['canon']['intervention_episodes'][arm]:.1f} / {sm['canon']['total_steps'][arm]:.0f} | "
          f"{sm['dev']['intervention_episodes'][arm]:.1f} / {sm['dev']['total_steps'][arm]:.0f} | "
          f"{sm['holdout']['intervention_episodes'][arm]:.1f} / {sm['holdout']['total_steps'][arm]:.0f} |")
    a("")
    a("`STREAM_ABP` 阶段分布（stage: round1/passive/expanded 种子数）与每阶段平均干预：")
    a("")
    for name in ("canon", "dev", "holdout"):
        s_ = sm[name]
        a(f"- **{name}**：P1 {s_['abp_stage_counts']['STREAM_ABP']['P1']}（平均干预 {s_['abp_mean_intervention_by_phase']['STREAM_ABP']['P1']:.2f}）；"
          f"P2 {s_['abp_stage_counts']['STREAM_ABP']['P2']}；"
          f"P3 {s_['abp_stage_counts']['STREAM_ABP']['P3']}（平均干预 {s_['abp_mean_intervention_by_phase']['STREAM_ABP']['P3']:.2f}）")
    a("")
    a(f"读法：`STREAM_ABP` 在 dev 均值 {sm['dev']['intervention_episodes']['STREAM_ABP']:.1f} 条干预 / {sm['dev']['total_steps']['STREAM_ABP']:.0f} 步、holdout {sm['holdout']['intervention_episodes']['STREAM_ABP']:.1f} / {sm['holdout']['total_steps']['STREAM_ABP']:.0f}，"
      f"对比 `STREAM_CTAA` 的 16 / 14800（干预 −{100 * (1 - sm['dev']['intervention_episodes']['STREAM_ABP'] / 16):.0f}% dev）与 00.13 `STREAM_RCS_B2` 的 4 / 12400。"
      f"P1 上 dev 0/26、holdout 1/12（种子 51001：第一轮沉默 → 扩张 → F1 1.0，同种子固定 B=2 只有 {res['by_holdout']['51001']['arms']['STREAM_RCS_B2']['P1']['f1']:.4f}）触发了扩张；P2 门关率 {h14['gate_closed_rate_p2']:.3f}。")
    a("")
    a("## 4. P3 失败诊断（预注册非假设诊断：stage_trace + fp/fn）")
    a("")
    dg = h14["diagnostics"]
    a(f"- **缺失父边（FN）全部恢复**：`STREAM_ABP` P3 的 FN 总数 dev **{dg['p3_fn_total']['dev']}** / holdout **{dg['p3_fn_total']['holdout']}**（00.13 的 `STREAM_RCS_B2` 是 {dg['p3_fn_total_rcs']['dev']} / {dg['p3_fn_total_rcs']['holdout']}）；残余误差全部是 **FP**：dev {dg['p3_fp_total']['dev']} / holdout {dg['p3_fp_total']['holdout']} 条（RCS_B2 为 {dg['p3_fp_total_rcs']['dev']} / {dg['p3_fp_total_rcs']['holdout']}）。")
    a("- 失败种子逐项（`STREAM_ABP` 的 P3 F1<1 的全部种子）：")
    a("")
    a("| 集合 | 种子 | stage | round1 picks | expanded picks | fp | fn | ABP F1 | ORACLE_ABP F1（stage） | RCS_B2 F1 |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for name in ("dev", "holdout"):
        for f_ in dg["p3_failures"][name]:
            a(f"| {name} | {f_['seed']} | {f_['stage']} | {f_['picks_round1']} | {f_['picks_expanded']} | {f_['fp']} | {f_['fn']} | "
              f"{f_['f1']:.4f} | {f_['oracle_abp_f1']:.4f}（{f_['oracle_abp_stage']}） | {f_['rcs_b2_f1']:.4f} |")
    a("")
    a("两类根因（人工读表 + canon 复算 trace 归纳；trace 见 `runs/ax_math_00_14_results.json → by_*.stage_trace.P3`）：")
    a("")
    a("1. **停止判据过松 → round1 提前停**（失败 4/6：dev 40101、42401；holdout 52001、53001）：`certified_round1=True` 只说明「T_high 每个目标**有一条**干净父边」，并不排除未审计列上还残留伪边。例：52001 的窗口里干净列 1 已对 6、7 各有一条伪边（`clean_parents_before: 6:[1,3], 7:[1,4]`），第一轮 picks [7,5] 没审列 1 → 3 条 FP 留下（F1 0.9091）；40101 是第一轮新翻出 7←4（`additions_high_ac=1`）后认证通过、但未审计列上仍留 1 条 FP。这类种子如果继续扩张（审全部干净列）就能清掉——但判据让它停了。")
    a("2. **扩张只审干净列 → 混杂列（6/7）里未入选的伪边残留**（失败 2/6：dev 40501、holdout 55001）：这两枚种子第一轮 picks 是 [5,3]（风险位没有落到 6/7），认证失败 → 扩张审计 [0,1,2,4]，真边 6←3、7←4 都翻出来了（FN=0），但混杂列里那条伪边没被任何一轮审到 → 各留 1 条 FP（F1 0.9677）。`ORACLE_ABP` 在同种子是 1.0：区别只是边界臂的窗口/干预流不同（`ORACLE_INTER_BASE=500`），说明这是 RCS 风险位没盖住混杂列的问题，不是扩张机制失效。")
    a("")
    a("补充：P1 也有 3 个种子 F1<1（dev 40601、41101；holdout 54001：fp 2/2/3、fn 0），且 `ORACLE_ABP` 在同种子完全相同（同一个 round1 早停根因，与检测/流式无关）；P2 的失败（dev 6 个：40401/41001/41601/42001/42101/42401；holdout 1 个：56001）三流式臂（ABP=RCS_B2=CTAA）逐种子完全相同，其中 4/7 连 `ORACLE_ABP` 也一样（`ORACLE_CTAA` 也有 4/26 dev、1/12 holdout 失败）→ 属于 16+8 被动暖启动路径的既有偶发伪边，与 ABP 无关。")
    a("")
    a("## 5. H14 判定（预注册规则，逐字面）")
    a("")
    a(f"- **H14a（P1 保持便宜且与 B=2 逐位等价）→ {'✅' if h14['H14a_p1_cheap_and_equivalent'] else '❌'}**：")
    a(f"  - 子句 1（每种子 P1 F1 与 `STREAM_RCS_B2` 逐位相等）：dev 不等种子 {h14['H14a_clause1_detail']['dev']}，holdout {h14['H14a_clause1_detail']['holdout']} → {'✅' if h14['H14a_clause1_p1_f1_equal_to_rcs_b2'] else '❌'}（holdout 51001 第一轮沉默触发扩张，ABP 1.0 > RCS_B2 0.9286，方向上 ABP 更好，但字面「逐位相等」不成立）")
    a(f"  - 子句 2（round1 账目：n_inter==2、picks==picks_round1、picks_expanded==[]）→ {'✅' if h14['H14a_clause2_round1_accounting'] else '❌'}")
    a(f"  - 子句 3（P1 扩张率 dev/holdout ≤0.20；P1 平均干预 ≤2.5）：扩张率 {h14['p1_expansion_rate']['dev']:.3f} / {h14['p1_expansion_rate']['holdout']:.3f}；平均干预 {h14['p1_mean_intervention']['dev']:.2f} / {h14['p1_mean_intervention']['holdout']:.2f} → {'✅' if h14['H14a_clause3_expansion_rate_and_mean_inter'] else '❌'}")
    a(f"- **H14b（P3 新拓扑 G3 恢复）→ {'✅' if h14['H14b_p3_recovered'] else '❌'}**：")
    a(f"  - 完美率：dev {h14['p3_perfect_rate']['dev'] * 26:.0f}/26（门槛 ≥24/26）→ {'✅' if h14['H14b_clauses']['perfect_dev'] else '❌'}；holdout {h14['p3_perfect_rate']['holdout'] * 12:.0f}/12（门槛 ≥11/12）→ {'✅' if h14['H14b_clauses']['perfect_holdout'] else '❌'}")
    a(f"  - 均值：dev {h14['p3_mean_f1']['dev']:.4f}（≥0.995）→ {'✅' if h14['H14b_clauses']['mean_dev'] else '❌'}；holdout {h14['p3_mean_f1']['holdout']:.4f}（≥0.995）→ {'✅' if h14['H14b_clauses']['mean_holdout'] else '❌'}")
    a(f"  - 相对 `STREAM_RCS_B2` 提升：dev {h14['p3_gain_vs_rcs_b2']['dev']:+.4f}、holdout {h14['p3_gain_vs_rcs_b2']['holdout']:+.4f}（门槛 ≥+0.02）→ {'✅' if (h14['H14b_clauses']['gain_dev'] and h14['H14b_clauses']['gain_holdout']) else '❌'}")
    a(f"  - P3 扩张率：dev {h14['p3_expansion_rate']['dev']:.3f}、holdout {h14['p3_expansion_rate']['holdout']:.3f}（门槛 ≥0.80）→ {'✅' if (h14['H14b_clauses']['expand_rate_dev'] and h14['H14b_clauses']['expand_rate_holdout']) else '❌'}")
    a(f"- **H14c（成本）→ {'✅' if h14['H14c_cost'] else '❌'}**：dev 干预均值 {h14['H14c_detail']['dev']['mean_intervention']:.2f}（∈[4,10]）、步数均值 {h14['H14c_detail']['dev']['mean_total_steps']:.0f}（∈(12400,13800]）；holdout {h14['H14c_detail']['holdout']['mean_intervention']:.2f} / {h14['H14c_detail']['holdout']['mean_total_steps']:.0f}")
    a(f"- **H14d（P2 保持）→ {'✅' if h14['H14d_p2_maintained'] else '❌'}**：P2 完美率 dev {h14['perfect_rate']['dev']['STREAM_ABP']['P2']}/26（门槛 ≥24/26）→ {'✅' if h14['H14d_clauses']['perfect_dev'] else '❌'}；holdout {h14['perfect_rate']['holdout']['STREAM_ABP']['P2']}/12（门槛 ≥11/12）→ {'✅' if h14['H14d_clauses']['perfect_holdout'] else '❌'}；门关率 {h14['gate_closed_rate_p2']:.3f}（≥0.95）→ {'✅' if h14['H14d_clauses']['gate_closed_rate'] else '❌'}；与 `STREAM_RCS_B2` 的 P2 逐位一致 → {'✅' if h14['H14d_clauses']['same_as_rcs_b2'] else '❌'}")
    a(f"- **H14e（与 00.11 存档逐位一致）→ {'✅' if h14['H14e_matches_00_11_archive'] else '❌'}**")
    a(f"- **H14 总体（H14a ∧ H14b ∧ H14c ∧ H14d）**：**{'支持' if h14['supported'] else '拒绝（部分支持）'}**")
    a("")
    a("## 6. 判据总表（C1–C7）")
    a("")
    a("| 编号 | 判据 | 实测 | 结果 |")
    a("|---|---|---|---|")
    a(f"| C1 | 全量 pytest | {pytest_res['summary']} | {'✅' if checks['C1_pytest']['passed'] else '❌'} |")
    c2 = checks["C2_fairness"]["detail"]
    a(f"| C2 | 公平与预算 | 常数匹配={c2['constants']}；预算账本={c2['budget_ok']}；扩张列集合精确复算={c2['expanded_set_exact_via_trace_ac']}；CTAA↔RCS_B2 检测步不一致={c2['det_ctaa_vs_rcs_b2_diff_count']}/{c2['total_switch_seed_phases']}；ABP(round1)↔RCS_B2 不一致={c2['det_diff_abp_rcs_same_p1_structure']}（同结构对 {c2['det_same_structure_pairs']} 个） | {'✅' if checks['C2_fairness']['passed'] else '❌'} |")
    c3 = checks["C3_mechanism_real"]["detail"]
    a(f"| C3 | 机制真实（H14 全项达标） | H14a={c3['H14a']} H14b={c3['H14b']} H14c={c3['H14c']} H14d={c3['H14d']} H14e={c3['H14e']} | {'✅' if checks['C3_mechanism_real']['passed'] else '❌'} |")
    a(f"| C4 | 可重复 | 101/201 重跑逐位一致={repro['all_equal']} | {'✅' if checks['C4_reproducibility']['passed'] else '❌'} |")
    a(f"| C5 | 不泄漏 | 见 `tests/unit/test_adaptive_budget.py::test_signature_no_truth` | {'✅' if checks['C5_no_leakage']['passed'] else '❌'} |")
    a(f"| C6 | 数值健康 | 非有限={checks['C6_numeric_health']['detail']['nonfinite']} | {'✅' if checks['C6_numeric_health']['passed'] else '❌'} |")
    a(f"| C7 | 防伪 | {checks['C7_authenticity']['detail']['mutation']} | {'✅' if checks['C7_authenticity']['passed'] else '❌'} |")
    a("")
    if failed:
        note_parts = []
        if not checks["C2_fairness"]["passed"]:
            dd = c2["det_ctaa_vs_rcs_b2_diff_detail"]
            ds = "；".join(f"{d['group'][3:]}.{d['seed']} {d['phase']}：CTAA {d['ctaa']} 步 vs RCS_B2 {d['rcs_b2']} 步（ABP {d['abp']} 步，ABP P1 stage={d['abp_p1_stage']}；P1 F1 CTAA={d['ctaa_p1_f1']:.4f} / RCS_B2={d['rcs_p1_f1']:.4f}）" for d in dd)
            note_parts.append(f"**C2** 字面未通过：预注册的「STREAM_CTAA 与 STREAM_RCS_B2 的 P2/P3 检测步必须一致」在 {c2['det_ctaa_vs_rcs_b2_diff_count']}/{c2['total_switch_seed_phases']} 个种子-相位上不成立（{ds}）——根因是这两枚种子上 STREAM_RCS_B2 的 P1 结构不精确（FN=2），而 STREAM_CTAA 的 P1 精确，学习器输入不同 → 检测器步数漂移 1 条；其余 C2 子项（常数、预算账本、扩张列集合精确复算、ABP(round1)↔RCS_B2 同结构检测流 {c2['det_diff_abp_rcs_same_p1_structure']}/{c2['det_same_structure_pairs']} 一致）全部通过，且 ABP 在 51001 扩张到 1.0 后检测流与 CTAA 一致（40 步）")
        if not checks["C3_mechanism_real"]["passed"]:
            note_parts.append("**C3** 未通过只因预注册的 H14 未全项达标——详见 §5：H14c/H14e 通过；H14a 因 holdout 51001 的 P1 扩张打破「逐位相等」字面（该种子 ABP 1.0 优于 RCS_B2 0.9286）；H14b 因 P3 完美率 23/26、9/12 与 holdout 均值 0.9845、扩张率 0.77/0.75 未达门槛（但提升 +0.036 且 FN 全归零）；H14d 因 dev P2 完美率 20/26 未达（与三流式臂一致、4/7 连 ORACLE_ABP 也相同，属被动路径）")
        others = [k for k in failed if k not in ("C2_fairness", "C3_mechanism_real")]
        a("> 判据字面未通过项说明（不改判据、如实公开）：" + "。".join(note_parts) + "。" + (f" 其余未过项：{others}。" if others else " C1/C4/C5/C6/C7 全部通过。"))
        a("")
    a("## 7. 失败与修复记录（人工转录，非脚本自动生成）")
    a("")
    a("| # | 事件 | 根因 | 处理 |")
    a("|---|---|---|---|")
    a("| 1 | H14a 字面未通过：P1「与 RCS_B2 逐位相等」在 holdout 51001 破（ABP 1.0 vs 0.9286） | 预注册时按 canon 假设 H8 的 P1 第一轮必认证通过，没给「P1 第一轮沉默 → 扩张」留判据 | 不改判据，如实记 ❌；方向上是 ABP 更好（该种子多花 5 条干预把 0.9286 修复到 1.0）；后续协议应把「无损」写成「≥ 对照臂」而非「= 对照臂」 |")
    a("| 2 | H14b 字面未通过：P3 完美率 dev 23/26（门槛 24/26）、holdout 9/12（门槛 11/12），holdout 均值 0.9845 < 0.995，扩张率 0.77/0.75 < 0.80 | 失败 6 种子全部 fn=0、只差 fp≥1：4 个是 round1 提前停（认证判据只查「有没有干净父边」，没查「未审计列上还有没有伪边」）；2 个是 expanded 但混杂列 6/7 的伪边没被第一轮选中（风险位落到别处） | 如实记 ❌ 与逐种子诊断（§4）；不在 00.14 里事后改判据或补审混杂列；改进方向写入 §8（ABP-0.2 候选） |")
    a("| 3 | H14d 字面未通过：dev P2 完美率 20/26（门槛 24/26） | 6 个 dev 种子的 P2 各多 1 条伪边（含 42101 差得更多）；STREAM_ABP=STREAM_RCS_B2=STREAM_CTAA 逐位一致，4/7 连 ORACLE_ABP 也一样（ORACLE_CTAA dev 4/26、holdout 1/12 也失败）→ 16+8 被动暖启动路径的既有偶发伪边，与 ABP 无关 | 如实记 ❌，并在 §4 与 §8 说明它不归因于 ABP；后续里程碑可把 P2 被动路径的双重检查作为独立课题 |")
    a("| 4 | 早期候选停止判据 v0（`additions_high_ac ≥ 1` 才停）在 canon P1 上误扩张（201/301 因被动已有干净父边、第一轮新增 0 而扩张，P1 花 6–7 条） | 判据把「新增」当「有效」 | 协议冻结前在 canon（设计集）上废弃 v0，改为「干净父边认证」（只看是否存在来自干净列的父边）；v0 未用于 dev/holdout |")
    a("| 5 | 系统测试初版断言 `budget_episodes` 合计写成 24+25+24，实测 P1 是 18（16 窗口 + 2 干预） | 手算笔误（把 P1 误写成和 P2 一样的 25） | 改正为 18+25+24=67（13400 步）；机制代码未动 |")
    a("| 6 | C2 字面未通过：预注册的「STREAM_CTAA 与 STREAM_RCS_B2 的 P2/P3 检测步一致」在 2/82 个种子-相位上不成立（51001 P2、54001 P2，各差 1 条检测回合） | 这两枚种子上 STREAM_RCS_B2 的 P1 结构不精确（FN=2：F1 0.9286/0.9091），而 STREAM_CTAA 的 P1 精确（F1 1.0）→ 学习器输入不同 → 预测误差序列不同 → 检测器步数漂移；协议虽然写了「同一 P1 适配结构的臂之间检测流一致」，但把 CTAA↔RCS_B2 的无条件一致也保留为字面子句（00.13 的 41 个种子恰巧都满足） | 不改判据，如实记 ❌ 并逐种子-相位公开（§6 表下）；ABP 的两条规则都满足：54001（round1，与 RCS_B2 同结构）检测流与 RCS_B2 完全一致；51001（expanded → 1.0，与 CTAA 同结构）检测流与 CTAA 一致；后续协议应彻底删除无条件字句 |")
    a("| 7 | 验收脚本初稿在 C2 里多写了一条预注册文本没有的「每种子干预合计 ≤10」检查（holdout 51001 因 P1+P3 两次扩张合计 14 触发） | 把 00.13 的「每种子 ≤6」写法照搬，没对照 00.14 协议 C2 的实际文字（00.14 只要求逐相位账目：round1=2、expanded=len(picks)≤8） | 删除该多写的检查，使 C2 与协议 §5 逐字对齐；逐相位预算账目（budget_ok=True）全部通过 |")
    a("")
    a("## 8. 结论与局限")
    a("")
    a(f"- **能用的结论**：ABP-0.1 把 00.13 的 P3 退化从根上扳回来了——P3 均值 F1 从 `STREAM_RCS_B2` 的 {sm['dev']['mean_f1']['STREAM_RCS_B2']['P3']:.4f} / {sm['holdout']['mean_f1']['STREAM_RCS_B2']['P3']:.4f} 提到 **{sm['dev']['mean_f1']['STREAM_ABP']['P3']:.4f} / {sm['holdout']['mean_f1']['STREAM_ABP']['P3']:.4f}**（+{h14['p3_gain_vs_rcs_b2']['dev']:.4f} / +{h14['p3_gain_vs_rcs_b2']['holdout']:.4f}），完美率 {sm['dev']['perfect']['STREAM_RCS_B2']['P3']}/26→{sm['dev']['perfect']['STREAM_ABP']['P3']}/26、{sm['holdout']['perfect']['STREAM_RCS_B2']['P3']}/12→{sm['holdout']['perfect']['STREAM_ABP']['P3']}/12，**P3 缺失父边 FN 总数 {dg['p3_fn_total_rcs']['dev']}/{dg['p3_fn_total_rcs']['holdout']} → 0/0**；代价是干预从 4 条涨到 {sm['dev']['intervention_episodes']['STREAM_ABP']:.1f}/{sm['holdout']['intervention_episodes']['STREAM_ABP']:.1f}（仍比全审计 16 条少约 50%），总步数 {sm['dev']['total_steps']['STREAM_ABP']:.0f}/{sm['holdout']['total_steps']['STREAM_ABP']:.0f}（vs 全审计 14800，−11%）；P1 37/38（97.4%）的 dev/holdout 种子保持 2 条；P2 门关率 100%。")
    a("- **不能用的结论**：按预注册字面 H14 总体**未通过**（H14a/H14b/H14d 字面未达，见 §5）：不能说「ABP-0.1 在三阶段全部无损」；残余误差不是缺失边，而是**未审计列上的伪边（FP）**——停止判据「有一条干净父边就停」过松（4/6 失败种子 round1 早停），扩张不看混杂列（2/6 失败种子混杂列 FP 残留）；P2 的 dev 失败来自被动路径自身（与 ABP 无关但拖了 H14d）。")
    a("- **机制结论**：预算自适应是必需的——「探测沉默 → 扩张审剩余干净列」能把 G3 的缺失父边全部找回来；但「何时算探测成功」的**停止判据**与「扩张覆盖哪些列」的设计是下一步瓶颈。两者都是可检验的局部问题，不需要推翻 ABP 的框架。")
    a("- **局限（如实）**：① 只测单一环境（D=8、单混杂对、3 阶段），未做多混杂对/二阶滞后/更大 D 压力测试；② 停止判据只看「存在性」，未用余量/ΔBIC 判断伪边；③ P1/P2/P3 各只有一次触发机会（无重复扩张的连续预算控制）；④ 预注册 H14a 的「逐位相等」写法本身对「偶发扩张」不友好（见 §7 #1）；⑤ dev/holdout 的 P2 完美率分别是 20/26 与 11/12，是 16+8 被动暖启动路径的既有问题，本里程碑未处理。")
    a("- **下一步候选**：① **ABP-0.2（停止判据收严）**：不再用「是否存在干净父边」，而用「未审计列里是否还有余量/残差检验不过关的候选伪边」→ 有则扩张（同时把混杂列风险位补够 2 个）；目标：把 P3 完美率推到 26/26、12/12 且 P1 不误扩张；② **P2 被动路径修复**（16+8 暖启动伪边，独立课题：第二重残差/门控复核）；③ **拓扑压力测试**（多混杂对 2 对、L=2、D=10/12）——把「新拓扑」从单一 G3 扩成拓扑族，检验 ABP 的泛化边界；④ 走向 **M0-B 自主持续学习**（遗忘/迁移/环境变化适应）——前提是先过 00.14–00.15 的机制收严。")
    a("")
    a("## 9. 复现命令")
    a("")
    a("```bash")
    a("python -m pytest tests -q")
    a("python experiments/ax_math_00_14_adaptive_budget.py   # → runs/ax_math_00_14_results.json")
    a("python experiments/ax_math_00_14_acceptance.py        # 本报告 + acceptance json")
    a("python experiments/audit_mutation_test.py             # 62 项变异（含 M57–M62）")
    a("```")
    a("")
    (ROOT / "docs" / "ax_math_00_14_report.md").write_text("\n".join(out), encoding="utf-8")
    return all_ok


def main() -> int:
    started = datetime.now(CST)
    t0 = time.time()
    manifest = context_manifest()
    print("== 1/4 pytest ==")
    pytest_res = check_pytest()
    print(f"   {pytest_res['summary']}")
    print("== 2/4 experiment ==")
    res = bench.run_experiment(verbose=False)
    for k, v in res["summary"].items():
        print(f"   {k}: ABP " + " ".join(f"{p}={v['mean_f1']['STREAM_ABP'][p]:.4f}" for p in PH)
              + f" (perfect P3 {v['perfect']['STREAM_ABP']['P3']}/{v['n_seeds']}) | RCS_B2 P3={v['mean_f1']['STREAM_RCS_B2']['P3']:.4f}"
              + f" | CTAA P3={v['mean_f1']['STREAM_CTAA']['P3']:.4f}"
              + f" | ABP inter={v['intervention_episodes']['STREAM_ABP']:.1f} steps={v['total_steps']['STREAM_ABP']:.0f}")
    print("== 3/4 reproducibility ==")
    repro = check_reproducibility(res)
    print(f"   {repro}")
    res["seconds"] = round(time.time() - t0, 1)
    (ROOT / "runs" / "ax_math_00_14_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("== 4/4 checks ==")
    h14 = decide_h14(res)
    checks = build_checks(pytest_res, res, repro, h14, manifest)
    duration = time.time() - t0
    all_ok = write_report(res, checks, h14, manifest, started, duration, pytest_res, repro)
    acc = {"milestone": "AX-MATH-00.14", "generated_at": started.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "all_passed": bool(all_ok), "duration_seconds": round(duration, 1),
           "manifest_sha256": manifest["manifest_sha256"], "checks": checks, "h14": h14,
           "notes": ["按预注册判据原样判定，未改阈值/判据",
                     "H14 总体拒绝（部分支持）：H14a 字面 ❌（holdout 51001 的 P1 扩张打破「与 RCS_B2 逐位相等」，该种子 ABP 1.0 优于 RCS_B2 0.9286）；H14b ❌（P3 完美 dev 23/26、holdout 9/12 < 24/26、11/12；holdout 均值 0.9845 < 0.995；扩张率 0.77/0.75 < 0.80；但 FN 归零、均值提升 +0.036/+0.035）；H14c ✅；H14d ❌（dev P2 完美 20/26，系三流式臂共有、4/7 连 ORACLE_ABP 相同的被动路径偶发伪边）；H14e ✅",
                     "C2 字面 ❌：STREAM_CTAA↔STREAM_RCS_B2 的 P2/P3 检测步在 2/82 个种子-相位上不一致（51001 P2、54001 P2，各差 1 条；因 RCS_B2 的 P1 不精确 FN=2 而 CTAA 精确）；其余 C2 子项与 C1/C4/C5/C6/C7 全部通过",
                     "C3 因 H14 未全项达标而为 ❌"]}
    (ROOT / "runs" / "ax_math_00_14_acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in checks.items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}")
    print("H14:", h14["verdict"])
    print("工程判据:", "全部通过 ✅" if all_ok else "存在未通过项（见报告 §6/§7）")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())