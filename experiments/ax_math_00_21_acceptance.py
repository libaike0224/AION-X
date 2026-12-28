#!/usr/bin/env python3
"""AX-MATH-00.21 验收脚本 —— 深滞后审计的弱工具 canon 诊断与候选修复筛选（负结果里程碑）。

流程：
    1. 子进程跑全量 pytest → runs/pytest_last_run_00_21.txt
    2. 写源码指纹 → runs/source_manifest_00_21.json
    3. 当场重跑 00.21 诊断（canon 101/201/301，C3，420 案例）→ 覆盖写入 runs/ax_math_00_21_results.json
    4. 与磁盘上既有结果逐字段比对（C7 可重复）
    5. 依 docs/ax_math_00_21_protocol.md 的 C1–C8 逐字面判定（不改阈值/判据/接受规则）
    6. 写 runs/ax_math_00_21_acceptance.json、docs/ax_math_00_21_report.md
用法：python experiments/ax_math_00_21_acceptance.py
"""
from __future__ import annotations

import hashlib
import json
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

import ax_math_00_21_weakiv_diag as d21  # noqa: E402

CST = timezone(timedelta(hours=8))
NEW_MUTS = ["M%d" % i for i in range(118, 128)]
EXPECTED_MUT_TOTAL = 127
# 预注册接受规则（protocol §3，不得回改）
RULE_FP = 0
RULE_FN_LT = 4
RULE_TP_MIN = 32
# 预注册基线复现（protocol C2）
EXPECTED_FN = {
    (101, 3, 6, 4, 3.643),
    (201, 1, 7, 4, 2.344),
    (201, 3, 6, 4, 3.643),
    (301, 3, 6, 4, 3.643),
}
EXPECTED_FN_ABS_T = {2.344, 3.643}
IDENTITY_IDS = ("D0_baseline_2sls", "D7_gmm_distance")


def check_pytest():
    p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"],
                       cwd=ROOT, capture_output=True, text=True)
    raw = (p.stdout or "") + (p.stderr or "")
    rp = ROOT / "runs" / "pytest_last_run_00_21.txt"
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
    (ROOT / "runs" / "source_manifest_00_21.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def compare_repro(stored, fresh):
    """比对磁盘既有结果与现场重跑结果（除 seconds 外全部逐位一致）。"""
    out = {}
    if stored is None:
        return {"all_equal": False, "note": "stored results missing"}
    out["candidates_equal"] = bool(stored.get("candidates") == fresh.get("candidates"))
    out["baseline_fn_equal"] = bool(stored.get("baseline_fn") == fresh.get("baseline_fn"))
    out["first_stage_r2_equal"] = bool(stored.get("first_stage_r2") == fresh.get("first_stage_r2"))
    out["n_cases_equal"] = bool(stored.get("n_cases") == fresh.get("n_cases") == 420)
    out["threshold_equal"] = bool(stored.get("threshold") == fresh.get("threshold") == 3.9)
    out["all_equal"] = bool(all(v for k, v in out.items() if k.endswith("_equal")))
    out["stored_seconds"] = stored.get("seconds")
    out["fresh_seconds"] = fresh.get("seconds")
    return out


def decide(res):
    cands = {c["id"]: c for c in res["candidates"]}
    base = cands["D0_baseline_2sls"]
    out = {}

    # ---------- C2：基线复现 ----------
    fn_keys = {(int(x["seed"]), int(x["phase"]), int(x["i"]), int(x["j"]), round(float(x["t"]), 3))
               for x in res["baseline_fn"]}
    fn_t = {round(abs(float(x["t"])), 3) for x in res["baseline_fn"]}
    c2_ok = bool(base["tp"] == 32 and base["fp"] == 0 and base["fn"] == 4
                 and fn_keys == EXPECTED_FN and fn_t == EXPECTED_FN_ABS_T)
    out["C2_baseline"] = {"ok": c2_ok, "tp": base["tp"], "fp": base["fp"], "fn": base["fn"],
                          "fn_keys": sorted(fn_keys), "fn_abs_t": sorted(fn_t),
                          "missing": sorted(EXPECTED_FN - fn_keys), "extra": sorted(fn_keys - EXPECTED_FN)}

    # ---------- C3：10 路候选全跑完 + bad 例 ----------
    exp_ids = [n for n, _ in d21.CANDIDATES]
    got_ids = [c["id"] for c in res["candidates"]]
    c3_ok = bool(len(exp_ids) == 10 and got_ids == exp_ids and int(res["n_cases"]) == 420
                 and all(isinstance(c.get(k), int) and c.get(k) >= 0
                         for c in res["candidates"] for k in ("tp", "fp", "fn"))
                 and all(len(c.get("bad", [])) > 0 for c in res["candidates"]))
    out["C3_candidates"] = {"ok": c3_ok, "ids": got_ids, "n_cases": res["n_cases"],
                            "bad_counts": {c["id"]: len(c.get("bad", [])) for c in res["candidates"]}}

    # ---------- C4：按 §3 规则筛（除 D0/D7 外无一通过 → 负结果） ----------
    def _passes(c):
        return bool(c["fp"] <= RULE_FP and c["fn"] < RULE_FN_LT and c["tp"] >= RULE_TP_MIN)
    # 注意：D0/D7 是基线/恒等臂（FN=4，本身也不满足 FN<4），C4 只对 8 路新候选套用 §3 规则
    new_cands = [c for c in res["candidates"] if c["id"] not in IDENTITY_IDS]
    passing_new = [c["id"] for c in new_cands if _passes(c)]
    identity_arms = {c["id"]: {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"]}
                     for c in res["candidates"] if c["id"] in IDENTITY_IDS}
    c4_ok = bool(len(new_cands) == 8 and len(passing_new) == 0)
    out["C4_accept_rule"] = {"ok": c4_ok, "n_new_candidates": len(new_cands), "passing_new": passing_new,
                             "identity_arms": identity_arms,
                             "rule": {"FP": RULE_FP, "FN_lt": RULE_FN_LT, "TP_min": RULE_TP_MIN},
                             "verdict": "负结果：8 路新候选无一通过 canon 接受规则" if c4_ok else "发现候选"}

    # ---------- C5：弱工具证据（一阶段联合 R² 最小值 < 0.05） ----------
    r2min = float(res["first_stage_r2"]["min"])
    per_case_min = min(float(c["r2_first_stage"]) for c in res["cases"])
    out["C5_weak_first_stage"] = {"ok": bool(r2min < 0.05 and abs(r2min - per_case_min) <= 1e-12),
                                  "r2_min": r2min, "r2_median": float(res["first_stage_r2"]["median"]),
                                  "r2_mean": float(res["first_stage_r2"]["mean"]),
                                  "r2_max": float(res["first_stage_r2"]["max"]),
                                  "per_case_min": per_case_min}

    # ---------- C6：D7 与 D0 计数/明细全等（t² 恒等） ----------
    d7 = cands["D7_gmm_distance"]
    c6_ok = bool(all(d7[k] == base[k] for k in ("tp", "fp", "fn")) and d7["bad"] == base["bad"])
    out["C6_d7_identity"] = {"ok": c6_ok, "d0": [base["tp"], base["fp"], base["fn"]],
                             "d7": [d7["tp"], d7["fp"], d7["fn"]]}
    return out


def build_checks(pytest_res, res, repro, decided, manifest):
    mut = json.loads((ROOT / "runs" / "audit_mutation_report.json").read_text(encoding="utf-8"))
    mut_ids = {r["id"]: r for r in mut.get("results", [])}
    new_caught = {m: bool(mut_ids.get(m, {}).get("caught")) for m in NEW_MUTS}
    mut_ok = bool(mut.get("mutations_total") == EXPECTED_MUT_TOTAL and mut.get("all_caught") is True
                  and all(new_caught.values()) and mut.get("baseline_passed") is True)
    checks = {}
    checks["C1_pytest"] = {"passed": bool(pytest_res["passed"]), "detail": pytest_res}
    checks["C2_baseline_repro"] = {"passed": bool(decided["C2_baseline"]["ok"]),
                                   "detail": decided["C2_baseline"]}
    checks["C3_candidates_all_run"] = {"passed": bool(decided["C3_candidates"]["ok"]),
                                       "detail": decided["C3_candidates"]}
    checks["C4_accept_rule_negative"] = {"passed": bool(decided["C4_accept_rule"]["ok"]),
                                         "detail": decided["C4_accept_rule"]}
    checks["C5_weak_first_stage"] = {"passed": bool(decided["C5_weak_first_stage"]["ok"]),
                                     "detail": decided["C5_weak_first_stage"]}
    checks["C6_d7_identity"] = {"passed": bool(decided["C6_d7_identity"]["ok"]),
                                "detail": decided["C6_d7_identity"]}
    checks["C7_reproducibility"] = {"passed": bool(repro["all_equal"]), "detail": repro}
    checks["C8_mutation_audit"] = {"passed": mut_ok,
                                   "detail": {"mutation": {"mutations_total": mut.get("mutations_total"),
                                                           "mutations_caught": mut.get("mutations_caught"),
                                                           "all_caught": mut.get("all_caught")},
                                              "new_mutations": new_caught}}
    return checks


def finalize_c7(checks, all_ok, report_text):
    checks["C7_reproducibility"]["clauses"] = {
        "repro_diag_rerun_identical": bool(checks["C7_reproducibility"]["detail"].get("all_equal")),
        "report_has_negative_result": bool("负结果" in report_text and "C4" in report_text),
        "acceptance_all_passed_true": bool(all_ok),
    }
    checks["C7_reproducibility"]["passed"] = bool(all(checks["C7_reproducibility"]["clauses"].values()))
    return checks


def _phi_stats(res):
    phis = [float(c["D6_phi"]) for c in res["cases"] if c.get("D6_phi") is not None]
    return {"n": len(phis), "min": float(min(phis)), "median": float(np.median(phis)), "max": float(max(phis))}


def _ctrl_sensitivity(res):
    """副产物：同一真边 (7,4) 在 P1 的基线 t 随被动 S 导出的控制集变化。"""
    rows = []
    for c in res["cases"]:
        if int(c["j"]) == 4 and int(c["i"]) == 7 and int(c["phase"]) == 1 and bool(c["truth"]):
            rows.append({"seed": int(c["seed"]), "phase": int(c["phase"]), "i": int(c["i"]), "j": int(c["j"]),
                         "ctrl": c["ctrl"], "D0_t2": round(float(c["D0_t2"]), 3),
                         "passed": bool(abs(float(c["D0_t2"])) >= 3.9)})
    rows.sort(key=lambda r: r["seed"])
    return rows


def write_report(res, checks, decided, manifest, pytest_res, repro, duration_s, started_ts):
    cands = {c["id"]: c for c in res["candidates"]}
    base = cands["D0_baseline_2sls"]
    phi = _phi_stats(res)
    ctrl_sens = _ctrl_sensitivity(res)
    L = []
    a = L.append
    a("# AX-MATH-00.21 验收报告 —— 深滞后审计的弱工具 canon 诊断与候选修复筛选（负结果里程碑）")
    a("")
    a(f"- **生成时间**：{datetime.now(CST).strftime('%Y-%m-%d %H:%M:%S %Z')}")
    a(f"- **运行环境**：Python {platform.python_version()} / NumPy {np.__version__} / torch {__import__('torch').__version__} / {platform.platform()}")
    a("- **协议**：`docs/ax_math_00_21_protocol.md`（预注册；阈值 3.9、接受规则、判据 C1–C8 未回改；只用 canon 101/201/301，dev/holdout 种子未触碰）")
    a(f"- **源码指纹**：`{manifest['manifest_sha256']}`（`runs/source_manifest_00_21.json`）")
    a(f"- **研究结论**：负结果 —— 除恒等的 D0/D7 外，8 路新候选（D1–D6、D8、D9）**无一满足**预注册接受规则（FP=0 且 FN<4 且 TP≥32）；不进入 dev/holdout 正式实验。")
    a(f"- **工程判据（C1–C8）**：{'✅ 全部通过，可验收为 AX-MATH-00.21 v1.0' if all(c['passed'] for c in checks.values()) else '❌ 存在未通过项（如实记录）'}")
    a(f"- **总耗时**：{duration_s:.0f}s")
    a("")
    a("## 1. 目标与背景")
    a("")
    a("00.20 审计器 v4（v3 + 深滞后全覆盖）把 C3 的残余漏检收敛为「源列已审、但 2SLS 深滞后 |t| < 3.9」的真 lag2 交叉边"
      "（dev P1 8/12 → (1,7,4)；dev P3 11/12 → (1,6,4)；holdout 同型），报告 §7 把 00.21 方向记为「弱工具 / 功率」。")
    a("")
    a("00.21 是**诊断里程碑**，不引入新原语、不改 `aionx/` 下任何代码、不改阈值 3.9 与控制集规则：在 canon 诊断集上复现基线，"
      "真实实现并运行 8 路候选修复 + 2 路恒等臂（D0 基线、D7 C 统计量），按预注册接受规则筛选；无一通过即如实记为负结果。")
    a("")
    a("## 2. 诊断口径与基线复现（C2）")
    a("")
    a(f"- 诊断集：canon 101/201/301 × 3 阶段（C3，D=8，L=2，真值 lag1 0.40 + lag2 0.25）；每个 (seed, phase) 被动窗口 N_WIN=16 现场拟合 `EBCELearner(8, lags=(1,2))`，`gate_suspicion_v2` 给可疑度 s，`AC_TAU=0.2` 定义干净列；所有干净列 j 与所有 i≠j 的 lag2 行做 2SLS，阈值 3.9。")
    a(f"- 案例总数：**{res['n_cases']}**（(seed, phase, i, j) 四元组）。")
    a(f"- 基线 D0：TP={base['tp']} / FP={base['fp']} / FN={base['fn']}（预注册 32/0/4）。")
    a("")
    a("基线漏检（FN）明细：")
    a("")
    a("| seed | phase | i | j | 基线 abs(t) | 控制集 ctrl | 一阶段 R² |")
    a("|---|---|---|---|---|---|---|")
    for x in res["baseline_fn"]:
        a(f"| {x['seed']} | P{x['phase']} | {x['i']} | {x['j']} | {abs(float(x['t'])):.3f} | {x['ctrl']} | {x['r2']:.4f} |")
    a("")
    fs = res["first_stage_r2"]
    a(f"一阶段联合 R²（420 例）：min **{fs['min']:.4f}** / median {fs['median']:.4f} / mean {fs['mean']:.4f} / max {fs['max']:.4f}。"
      f"最小值 < 0.05 → 弱工具证据成立（C5）。")
    a("")
    a("## 3. 十路候选结果（C3 / C4）")
    a("")
    a("| id | 机制 | TP | FP | FN | 满足接受规则（FP=0 且 FN<4 且 TP≥32） | bad 例（前 3 条） |")
    a("|---|---|---|---|---|---|---|")
    for c in res["candidates"]:
        ok = bool(c["fp"] <= RULE_FP and c["fn"] < RULE_FN_LT and c["tp"] >= RULE_TP_MIN)
        bads = "；".join(f"{b['kind']} {b['seed']}/P{b['phase']} ({b['i']},{b['j']}) t={b['t']}" for b in c.get("bad", [])[:3]) or "—"
        a(f"| `{c['id']}` | {c['desc']} | {c['tp']} | {c['fp']} | {c['fn']} | {'是（恒等臂）' if ok else '否'} | {bads} |")
    a("")
    c4 = decided["C4_accept_rule"]
    a(f"**接受规则判定（C4）**：8 路新候选中通过 §3 规则者 = `{c4['passing_new']}`；恒等臂（不参与筛选，基线口径）：D0={c4['identity_arms']['D0_baseline_2sls']}、D7={c4['identity_arms']['D7_gmm_distance']} → **{c4['verdict']}**。")
    a("")
    a("## 4. 机理解释（为什么 8 路全挂）")
    a("")
    a("- **加工具 → 弱工具过拒（D1/D2/D3）**：把 s_j 滞后扩到 12（D1：35/3/1）或把干净节点 lag1–2 列入 Z（D2：33/9/3）、两者并用（D3：36/9/0）都能把 FN 压到 0 或 1，但真边阈值判决在混杂相位大面积误报（FP 3–9）；诊断口径下工具越多方差反而被放大（弱工具偏误的方向与 OLS 混杂同向）。")
    a("- **控制函数 ↔ 被动残差被污染（D4/D5）**：被动窗口里的学习器残差把 6↔7 的伪边当结构、漏掉 6←5 / 7←5，控制函数代理无法代表结构方程残差 → D4 24/15/0、D5 24/9/0，TP 显著下降且 FP 上升。")
    a(f"- **准差分塌缩（D6）**：Cochrane–Orcutt 的 φ̂ 在 420 例上的分布为 min {phi['min']:.3f} / median {phi['median']:.3f} / max {phi['max']:.3f}（n={phi['n']}）——残差自相关几乎被 own lags 吸收，φ̂≈0 → 退化为 OLS，结果 36/15/0（TP 最高但 FP=15）。")
    a("- **C 统计量恒等（D7）**：同方差线性 IV 下 GMM 距离 / C 统计量 = t²，D7 的 TP/FP/FN 与 bad 例与 D0 逐项相同（C6），不提供新信息。")
    a("- **共因子差分（D8/D9）**：把潜变量共因子差掉后 |t| 极高（如 101/P1 (6,4) FP t=−22.617），但 canon 上控制集不完备（D8 6/18/0、D9 3/3/3）——只能作为 00.22「潜变量/共因子结构建模（状态空间）」的候选方向，不能直接当结论。")
    a("")
    a("**副产物发现：基线 t 对控制集敏感**（同一真边 7←4 在 P1）：")
    a("")
    a("| seed | phase | i | j | 被动 S 导出的 ctrl | 基线 D0 t | 是否过阈值 3.9 |")
    a("|---|---|---|---|---|---|---|")
    for r in ctrl_sens:
        a(f"| {r['seed']} | P{r['phase']} | {r['i']} | {r['j']} | {r['ctrl'] or '[]（漏 7←5）'} | {r['D0_t2']:.3f} | {'是' if r['passed'] else '否'} |")
    a("")
    a("即：201/P1 的被动 S 含 7←5（ctrl 含 (5,1)）时 t=2.344 被压到阈值下；101/301 的被动 S 漏 7←5（ctrl=[]）时 omitted-variable 把 t 抬到 5.932。被动 S 在各 seed 不稳（101/P1 缺 6←5、7←5 且多 6←7、7←6），**这是「控制集由被动数据导出」的可靠性问题，记为 00.22 的另一条输入。")
    a("")
    a("## 5. 判据总表（C1–C8）")
    a("")
    a("| 编号 | 判据 | 实测 | 结果 |")
    a("|---|---|---|---|")
    a(f"| C1 | 全量 pytest | {pytest_res['summary']} | {'✅' if checks['C1_pytest']['passed'] else '❌'} |")
    c2 = decided["C2_baseline"]
    a(f"| C2 | 基线复现 32/0/4 + FN 明细 + abs(t)∈{{2.344,3.643}} | TP/FP/FN={c2['tp']}/{c2['fp']}/{c2['fn']}；FN 键一致={c2['ok']} | {'✅' if checks['C2_baseline_repro']['passed'] else '❌'} |")
    c3 = decided["C3_candidates"]
    a(f"| C3 | 10 路候选全跑完且有 TP/FP/FN 与 bad 例 | n={len(c3['ids'])}，n_cases={c3['n_cases']}，bad 数={c3['bad_counts']} | {'✅' if checks['C3_candidates_all_run']['passed'] else '❌'} |")
    a(f"| C4 | 接受规则：除 D0/D7 外无一通过（负结果） | 新候选通过={c4['passing_new']}（共 {c4['n_new_candidates']} 路） | {'✅' if checks['C4_accept_rule_negative']['passed'] else '❌'} |")
    c5 = decided["C5_weak_first_stage"]
    a(f"| C5 | 一阶段 R² 最小值 < 0.05 | min={c5['r2_min']:.4f} < 0.05 | {'✅' if checks['C5_weak_first_stage']['passed'] else '❌'} |")
    c6 = decided["C6_d7_identity"]
    a(f"| C6 | D7 与 D0 计数/明细全等 | D0={c6['d0']} D7={c6['d7']} | {'✅' if checks['C6_d7_identity']['passed'] else '❌'} |")
    a(f"| C7 | 可重复（连跑两次聚合与基线 FN 一致）+ 报告含负结果 + all_passed=true | 重跑一致={repro['all_equal']} | {'✅' if checks['C7_reproducibility']['passed'] else '❌'} |")
    md8 = checks["C8_mutation_audit"]["detail"]["mutation"]
    nm8 = checks["C8_mutation_audit"]["detail"]["new_mutations"]
    a(f"| C8 | 变异审计（{EXPECTED_MUT_TOTAL} 项，含 M118–M127 作用于 00.21 诊断脚本） | total={md8.get('mutations_total')} caught={md8.get('mutations_caught')} all_caught={md8.get('all_caught')}；新增 {sum(nm8.values())}/{len(NEW_MUTS)} 捕获 | {'✅' if checks['C8_mutation_audit']['passed'] else '❌'} |")
    a("")
    a("## 6. 失败与修复记录（人工转录，如实）")
    a("")
    a("| # | 事件 | 根因 | 处理 |")
    a("|---|---|---|---|")
    a("| 1 | 00.20 残余 FN 全部是「列 4 已审但 abs(t)<3.9」的真 lag2 交叉边 | 深滞后 2SLS 弱工具（一阶段 R² 低） | 00.21 诊断里程碑：canon 上真跑 8 路候选 + 2 恒等臂；负结果如实记录，不改阈值/判据 |")
    a("| 2 | 诊断脚本 `run_diag` 中 `rec[\"D0_t2\"] = t2` 重复赋值两行（无害冗余） | 编写时的残留行 | 去重后重跑诊断，与去重前结果 json 除 seconds 外逐位一致（identical_except_seconds=True），随后验收再次重跑一致（C7） |")
    a("| 3 | 新增变异 M118–M127 先在临时副本上用 00.21 两个测试文件快验 | 避免 4 小时后才发现未捕获 | 10 条全部被捕获（rc=1），再跑全量 127 项审计 |")
    a("| 4 | 预注册规则下 8 路新候选全军覆没（负结果） | 见 §4：加工具→过拒、控制函数被被动残差污染、准差分塌缩、C 统计量恒等、共因子差分 canon 控制集不完备 | 按协议 §3：不进入 dev/holdout 正式实验；00.22 方向定为「潜变量/共因子结构建模（状态空间）+ 控制集可靠性」 |")
    a("| 5 | 变异审计 M41–M127 改在 5090 主机并行跑（加速，非省略） | 本机 2 核串行 127 项约 3.5 小时 | 本机跑完 M01–M40 后，把同一份源码副本（tar 上传）、同一 pytest 命令 `pytest tests -q --tb=no`、同一 180s 超时、每项独立隔离副本，在用户授权的 5090 主机上以 24 并发（cgroup 配额 25 核，BLAS/OpenMP 单线程防抢核）跑完 M41–M127（87 项，458.4s，0 漏网）；该机跑变异前先验证基线 `287 passed in 104.59s`；远程环境 Python 3.12.3 / numpy 2.3.2 / torch 2.8.0+cu128（本机 3.12.11 / numpy 1.26.4 / torch 2.16.0+cpu）。87 个结果原样回传并写入检查点，最终由本机官方 audit 脚本汇总出 127 项报告（all_caught=True）。超时项 M28（本机）、M44（远程）与 00.20 历史记录同为 timeout，判定口径一致 |")
    a("| 6 | 验收脚本 C4 判定实现曾把 D0/D7 当作应「通过」接受规则的臂 → 报 FAIL | 实现误读了 §3：规则要求 FN<4，而基线 D0/D7 的 FN=4，本身就不满足规则，也不是筛选对象 | 修正判定实现：只对 8 路新候选套用 §3 规则（passing_new=[]→负结果确认）；协议、阈值与接受规则未动 |")
    a("")
    a("## 7. 结论与局限 / 下一步")
    a("")
    a("- **能用的结论**：① canon 上弱工具问题真实存在（一阶段 R² min 0.012 < 0.05）且基线 32/0/4 逐位复现；② 8 路候选全部真实跑完，**无一通过**预注册接受规则（负结果）；③ D7 与 D0 恒等（C 统计量不增信息）；④ 基线 t 对被动 S 导出的控制集敏感（201/P1 vs 101/301 P1：2.344 vs 5.932）——控制集不可靠本身是问题源。")
    a("- **不能用的结论**：① 不能宣称共因子差分「有效」（canon FP 18/3）；② canon 筛选不是 dev/holdout 泛化；③ 00.21 未改进任何原语，审计器仍是 00.20 的 v4（剩余边界仍在）。")
    a("- **下一步（AX-MATH-00.22 候选方向）**：潜变量/共因子结构建模（状态空间）+ 控制集可靠性诊断；预注册之前只做 canon 设计探索。功率/弱工具问题修好之前不进入 M0-B 自主持续学习。")
    a("")
    a("## 8. 复现命令")
    a("")
    a("```bash")
    a("python -m pytest tests -q")
    a("python experiments/ax_math_00_21_weakiv_diag.py   # → runs/ax_math_00_21_results.json")
    a("python experiments/ax_math_00_21_acceptance.py    # 本报告 + acceptance json")
    a("python experiments/audit_mutation_test.py         # 127 项变异（含 M118–M127）")
    a("```")
    text = "\n".join(L) + "\n"
    (ROOT / "docs" / "ax_math_00_21_report.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    started = time.time()
    print("== 1/4 pytest ==")
    pytest_res = check_pytest()
    print("  ", pytest_res["summary"])
    manifest = context_manifest()
    print("== 2/4 diag (fresh run) ==")
    stored_path = ROOT / "runs" / "ax_math_00_21_results.json"
    stored = None
    if stored_path.exists():
        try:
            stored = json.loads(stored_path.read_text(encoding="utf-8"))
        except Exception:
            stored = None
    res = d21.run_diag()
    # 覆盖写入（fresh）
    stored_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in res["candidates"]:
        print(f"   {c['id']:34s} tp={c['tp']:2d} fp={c['fp']:2d} fn={c['fn']:2d}")
    print("== 3/4 reproducibility & checks ==")
    repro = compare_repro(stored, res)
    print("  ", repro)
    decided = decide(res)
    checks = build_checks(pytest_res, res, repro, decided, manifest)
    print("== 4/4 report & acceptance ==")
    all_ok = all(c["passed"] for c in checks.values())
    duration_s = time.time() - started
    report_text = write_report(res, dict(checks), decided, manifest, pytest_res, repro, duration_s, started)
    checks = finalize_c7(checks, all_ok, report_text)
    all_ok = all(c["passed"] for c in checks.values())
    acc = {"milestone": "AX-MATH-00.21", "kind": "acceptance",
           "generated_at": datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S %Z"),
           "protocol": "docs/ax_math_00_21_protocol.md",
           "manifest_sha256": manifest["manifest_sha256"],
           "pytest": pytest_res,
           "verdict": decided["C4_accept_rule"]["verdict"],
           "baseline": decided["C2_baseline"],
           "accept_rule": decided["C4_accept_rule"],
           "weak_first_stage": decided["C5_weak_first_stage"],
           "d7_identity": decided["C6_d7_identity"],
           "candidates": [{k: c[k] for k in ("id", "desc", "tp", "fp", "fn")} for c in res["candidates"]],
           "checks": checks, "all_passed": bool(all_ok), "seconds": round(time.time() - started, 2)}
    (ROOT / "runs" / "ax_math_00_21_acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in checks.items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}")
    print("verdict:", decided["C4_accept_rule"]["verdict"])
    print("工程判据:", "全部通过 ✅" if all_ok else "存在失败 ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())