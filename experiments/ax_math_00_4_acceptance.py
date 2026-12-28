#!/usr/bin/env python3
"""AX-MATH-00.4 验收脚本（主动实验机制）。

流程：
    1. 子进程跑全量 pytest → runs/pytest_last_run_00_4.txt
    2. 当场跑 00.4 实验（三策略 × 5 真值 × 3 种子）
    3. 当场复验 active 会话可重复性（同 seed 两次，动作/后验逐位一致）
    4. 依 docs/ax_math_00_4_protocol.md 的 C1–C8 判据判定 + H2 研究判定
    5. 写 runs/ax_math_00_4_results.json、runs/ax_math_00_4_acceptance.json、
       runs/source_manifest_00_4.json、docs/ax_math_00_4_report.md
用法：python experiments/ax_math_00_4_acceptance.py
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
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_4_active as bench  # noqa: E402
from aionx.active import ActiveExperimenter, HypothesisGrid, run_session  # noqa: E402
from aionx.envs.env import DynamicalEnv  # noqa: E402
from aionx.envs.learner_view import LearnerView  # noqa: E402

CST = timezone(timedelta(hours=8))


def check_pytest():
    p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"],
                       cwd=ROOT, capture_output=True, text=True)
    raw = (p.stdout or "") + (p.stderr or "")
    rp = ROOT / "runs" / "pytest_last_run_00_4.txt"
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
    (ROOT / "runs" / "source_manifest_00_4.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def check_reproducibility():
    """同 seed 两次 active 会话 → 动作序列与终态 logw 逐位一致。"""
    outs = []
    for _ in range(2):
        env = DynamicalEnv("oscillator", (1.4, 0.15), np.array(bench.X0), dt=bench.DT,
                           noise_std=bench.NOISE, observe_dims=(0, 1), seed=1000)
        view = LearnerView(env)
        hyp = HypothesisGrid(bench.DT)
        exp = ActiveExperimenter(hyp, bench.NOISE)
        rng = np.random.default_rng(1000 + 7)
        hist = run_session(view, exp, bench.STEPS, strategy="active", rng=rng)
        outs.append((hist["actions"], exp.logw.copy(), hist["posteriors"].copy()))
    same = (outs[0][0] == outs[1][0]) and np.array_equal(outs[0][1], outs[1][1]) \
           and np.array_equal(outs[0][2], outs[1][2])
    return bool(same)


def build_checks(pytest_res, bench_res, repro_ok):
    st = bench_res["strategies"]
    checks = {}
    checks["C1_pytest"] = {"passed": pytest_res["passed"],
                           "detail": f"{pytest_res['n_passed']} passed / {pytest_res['n_failed']} failed"}

    s_pass, s_rand, s_act = st["passive"]["summary"], st["random"]["summary"], st["active"]["summary"]
    checks["C2_scenario_nontrivial"] = {
        "passed": bool(s_pass["map_accuracy"] <= 0.30),
        "detail": {"passive_map_accuracy": s_pass["map_accuracy"]},
        "rule": "passive MAP 正确率 ≤ 0.30（被动观测下不可辨识）",
    }
    checks["C3_active_effective"] = {
        "passed": bool(s_act["map_accuracy"] >= 0.80 and s_act["map_accuracy"] >= s_rand["map_accuracy"] + 0.10),
        "detail": {"active_map_accuracy": s_act["map_accuracy"], "random_map_accuracy": s_rand["map_accuracy"]},
        "rule": "active MAP 正确率 ≥ 0.80 且 ≥ random + 0.10",
    }
    checks["C4_active_info_efficiency"] = {
        "passed": bool(s_act["p_true_mean"] > s_rand["p_true_mean"]
                       and s_act["n_reached_095"] >= s_rand["n_reached_095"]),
        "detail": {"p_true_active": s_act["p_true_mean"], "p_true_random": s_rand["p_true_mean"],
                   "n_reached_095_active": s_act["n_reached_095"], "n_reached_095_random": s_rand["n_reached_095"],
                   "steps_to_095_active": s_act["mean_steps_to_095"]},
        "rule": "mean p_true(active) > mean p_true(random) 且 reached095 数 active ≥ random",
    }
    checks["C5_reproducibility"] = {
        "passed": bool(pytest_res["passed"] and repro_ok),
        "detail": {"same_seed_active_session_bitwise_identical": bool(repro_ok)},
    }
    checks["C6_no_leakage"] = {
        "passed": bool(pytest_res["passed"]),
        "detail": "tests/system/test_active_session.py::test_learner_view_has_no_hidden_access（只通过 LearnerView 交互）",
    }
    finite = True
    bad = []
    for s, d in st.items():
        for k, v in d["summary"].items():
            if isinstance(v, float) and not math.isfinite(v):
                finite = False
                bad.append(f"{s}.{k}")
        for r in d["runs"]:
            if not math.isfinite(r["test_nmse"]) or not math.isfinite(r["p_true"]):
                finite = False
                bad.append(f"{s}/run")
    checks["C8_numeric_health"] = {"passed": bool(finite), "detail": {"nonfinite": bad}}

    mp = ROOT / "runs" / "audit_mutation_report.json"
    mut_ok, mut_detail = False, "audit_mutation_report.json 不存在"
    if mp.exists():
        rep = json.loads(mp.read_text(encoding="utf-8"))
        by = {r["id"]: r for r in rep.get("results", [])}
        need = ["M19", "M20", "M21", "M22"]
        caught = {k: bool(by.get(k, {}).get("caught")) for k in need}
        mut_ok = all(caught.values()) and bool(rep.get("baseline_passed"))
        mut_detail = {"caught": caught, "mutations_total": rep.get("mutations_total"),
                      "all_caught": rep.get("all_caught")}
    checks["C7_authenticity"] = {"passed": bool(mut_ok),
                                 "detail": {"manifest": "runs/source_manifest_00_4.json", "mutation": mut_detail}}
    return checks


def h2_verdict(checks):
    ok = checks["C3_active_effective"]["passed"] and checks["C4_active_info_efficiency"]["passed"]
    return {"supported": bool(ok), "verdict": "支持 H2：有限预算下主动干预比随机/被动更能区分规律" if ok
            else "不支持 H2（如实报告）"}


def write_report(bench_res, checks, manifest, started, duration_s, pytest_res, repro_ok, h2):
    all_ok = all(c["passed"] for c in checks.values())
    stamp = started.strftime("%Y-%m-%d %H:%M:%S %Z")
    st = bench_res["strategies"]
    ex = bench_res["exploratory_B15"]

    def g(c):
        return "✅" if checks[c]["passed"] else "❌"

    L = []
    L.append("# AX-MATH-00.4 验收测试报告 —— 主动实验机制（期望信息增益驱动的干预选择）")
    L.append("")
    L.append(f"- **里程碑**：AX-MATH-00.4 主动实验机制")
    L.append(f"- **生成时间**：{stamp}")
    L.append(f"- **运行环境**：Python {platform.python_version()} / NumPy {np.__version__} / {platform.platform()}")
    L.append(f"- **协议**：`docs/ax_math_00_4_protocol.md`（预注册）")
    L.append(f"- **源码指纹**：`{manifest['manifest_sha256']}`（`runs/source_manifest_00_4.json`）")
    L.append(f"- **工程验收结论**：{'✅ 全部通过，可验收为 AX-MATH-00.4 v1.0' if all_ok else '❌ 存在未通过项'}")
    L.append(f"- **研究假设 H2 结论**：{h2['verdict']}")
    L.append(f"- **总耗时**：{duration_s:.0f}s")
    L.append("")
    L.append("## 1. 判据总表（C1–C8）")
    L.append("")
    L.append("| 编号 | 判据 | 规则 | 实测 | 结果 |")
    L.append("|---|---|---|---|---|")
    L.append(f"| C1 | 全量 pytest | 0 failed | {pytest_res['summary']} | {g('C1_pytest')} |")
    c2 = checks["C2_scenario_nontrivial"]
    L.append(f"| C2 | 场景非平凡 | passive MAP ≤ 0.30 | passive={c2['detail']['passive_map_accuracy']:.2f} | {g('C2_scenario_nontrivial')} |")
    c3 = checks["C3_active_effective"]
    L.append(f"| C3 | 主动机制有效 | active ≥ 0.80 且 ≥ random+0.10 | active={c3['detail']['active_map_accuracy']:.2f}, random={c3['detail']['random_map_accuracy']:.2f} | {g('C3_active_effective')} |")
    c4 = checks["C4_active_info_efficiency"]
    L.append(f"| C4 | 主动信息效率 | p_true active > random；reached095 active ≥ random | p_true {c4['detail']['p_true_active']:.3f} vs {c4['detail']['p_true_random']:.3f}；reached {c4['detail']['n_reached_095_active']} vs {c4['detail']['n_reached_095_random']}；active 平均 {c4['detail']['steps_to_095_active']} 步 | {g('C4_active_info_efficiency')} |")
    L.append(f"| C5 | 可重复性 | 同 seed 两会话逐位一致 | {repro_ok} | {g('C5_reproducibility')} |")
    L.append(f"| C6 | 不泄漏 | 只通过 LearnerView 交互 | 见 pytest | {g('C6_no_leakage')} |")
    L.append(f"| C7 | 防伪 | 当次写盘 + manifest + M19–M22 全捕获 | {checks['C7_authenticity']['detail']['mutation']} | {g('C7_authenticity')} |")
    L.append(f"| C8 | 数值健康 | 全部有限 | 非有限: {checks['C8_numeric_health']['detail']['nonfinite']} | {g('C8_numeric_health')} |")
    L.append("")
    L.append("## 2. 主结果（B = 30 步预算，5 组真值 × 3 噪声种子 = 15 次运行/策略）")
    L.append("")
    L.append("| 策略 | MAP 正确率 | p_true 均值 | 达 p_true≥0.95 次数 | 平均达成步数 | 平均干预次数 | 用 MAP 规律预测测试 NMSE |")
    L.append("|---|---|---|---|---|---|---|")
    for s in ("passive", "random", "active"):
        sm = st[s]["summary"]
        L.append(f"| {s} | {sm['map_accuracy']:.2f} | {sm['p_true_mean']:.3f} | {sm['n_reached_095']}/{sm['n_runs']} | "
                 f"{sm['mean_steps_to_095'] if sm['mean_steps_to_095'] is not None else '—'} | {sm['n_probes_mean']} | {sm['test_nmse_mean']:.3f} |")
    L.append("")
    L.append(f"- oracle（真 θ）一步预测测试 NMSE 地板：" + ", ".join(f"{k}={v}" for k, v in bench_res["oracle_test_nmse"].items()))
    L.append("- 测试集：每组真值 8 个未见初值（x0 ~ U(x0_bounds)）的 50 步被动回合，σ=0.02。")
    L.append("")
    L.append("## 3. 探索性结果（B = 15 步，非判据）")
    L.append("")
    L.append("| 策略 | MAP 正确率 | p_true 均值 | 达 p_true≥0.95 次数 |")
    L.append("|---|---|---|---|")
    for s in ("passive", "random", "active"):
        sm = ex[s]
        L.append(f"| {s} | {sm['map_accuracy']:.2f} | {sm['p_true_mean']:.3f} | {sm['n_reached_095']}/{sm['n_runs']} |")
    L.append("")
    L.append("## 4. 研究假设 H2 判定")
    L.append("")
    L.append("- H2：在有限交互预算下，主动选择干预比随机干预/被动观测更能区分候选规律。")
    L.append(f"- 预注册判定规则：C3 与 C4 同时成立 → 支持 H2。")
    L.append(f"- **判定：{h2['verdict']}**")
    L.append("")
    L.append("## 5. 失败与修复记录（人工转录，非脚本自动生成）")
    L.append("")
    L.append("| # | 事件 | 根因 | 处理 |")
    L.append("|---|---|---|---|")
    L.append("| 1 | 初版设定 dt=0.01、σ=0.02 时 passive/random/active 正确率全 0 | 一步残差里与 θ 相关的信号 ~ dt² 被噪声淹没，三策略都无信息 | 交互步长改 dt=0.2（粗粒度交互），重新校准 |")
    L.append("| 2 | dt=0.2 时初版 active 规则（对当前步动作算下一步预测方差）正确率 0，p_true 与 passive 完全相同 | `do(x←u)` 在 t+1 步之后才影响演化；单步贪心对 6 个动作打分全部打平（0.00088），总是落到 noop | 主动规则改为：行动后状态 μ_a 处下一步观测的后验预测方差（实测后生效） |")
    L.append("| 3 | 新增单元测试 3 条失败（单次观测后验质量 0.06 / 0.02，断言写成 >0.5） | 相邻网格点预测差只有 ~1σ 量级，单次观测不足以坍缩 | 改为真实性质断言：MAP 正确、质量高于均匀先验、重复观测单调增长 |")
    L.append("| 4 | 单调增长断言首跑失败（cur == prev） | 循环基线取错：拿已更新后的 w[k] 当 prior | 基线改为均匀先验 1/143 |")
    L.append("")
    L.append("## 6. 验收结论")
    L.append("")
    if all_ok:
        L.append("**AX-MATH-00.4 工程验收通过（v1.0）：主动实验机制真实运行、可复现、不泄漏、测量有效。**")
        L.append("")
        L.append(f"**研究结论（H2）：{h2['verdict']}**")
    else:
        L.append("**存在未通过项，不能验收。**")
    L.append("")
    L.append("## 7. 复现命令")
    L.append("")
    L.append("```bash")
    L.append("python -m pytest tests -q")
    L.append("python experiments/ax_math_00_4_active.py       # 对照实验 → runs/ax_math_00_4_results.json")
    L.append("python experiments/ax_math_00_4_acceptance.py   # 本报告")
    L.append("python experiments/audit_mutation_test.py       # 22 项变异测试（含 00.4 新增 M19–M22）")
    L.append("```")
    L.append("")
    (ROOT / "docs" / "ax_math_00_4_report.md").write_text("\n".join(L), encoding="utf-8")
    return all_ok


def main() -> int:
    started = datetime.now(CST)
    t0 = time.time()
    manifest = context_manifest()
    print("== 1/4 pytest ==")
    pytest_res = check_pytest()
    print(f"   {pytest_res['summary']}")
    print("== 2/4 experiment ==")
    bench_res = bench.run_experiment(verbose=True)
    print("== 3/4 reproducibility recheck ==")
    repro_ok = check_reproducibility()
    print(f"   same-seed active session bitwise identical: {repro_ok}")
    bench_res["total_seconds"] = round(time.time() - t0, 1)
    (ROOT / "runs" / "ax_math_00_4_results.json").write_text(
        json.dumps(bench_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("== 4/4 checks ==")
    checks = build_checks(pytest_res, bench_res, repro_ok)
    h2 = h2_verdict(checks)
    duration = time.time() - t0
    all_ok = write_report(bench_res, checks, manifest, started, duration, pytest_res, repro_ok, h2)
    acc = {"milestone": "AX-MATH-00.4", "generated_at": started.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "all_passed": all_ok, "duration_seconds": round(duration, 1),
           "manifest_sha256": manifest["manifest_sha256"], "checks": checks, "h2": h2}
    (ROOT / "runs" / "ax_math_00_4_acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in checks.items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}")
    print("H2:", h2["verdict"])
    print("工程验收:", "全部通过 ✅" if all_ok else "存在失败 ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())