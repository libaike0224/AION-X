#!/usr/bin/env python3
"""AX-MATH-00.6 验收脚本（DCE-0.1 可微延迟因果边单元）。

流程：
    1. 子进程跑全量 pytest → runs/pytest_last_run_00_6.txt
    2. 当场跑三学习器对照实验（400/200 epoch 规则切换任务）
    3. 当场复验 dce_struct 完整重训，NMSE_B_final 逐位一致
    4. 依 docs/ax_math_00_6_protocol.md 的 C1–C7 与 H3（a/b/c）规则判定
    5. 写 runs/ax_math_00_6_results.json、runs/ax_math_00_6_acceptance.json、
       runs/source_manifest_00_6.json、docs/ax_math_00_6_report.md
用法：python experiments/ax_math_00_6_acceptance.py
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

import ax_math_00_6_dce as bench  # noqa: E402

CST = timezone(timedelta(hours=8))


def check_pytest():
    p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--tb=short"],
                       cwd=ROOT, capture_output=True, text=True)
    raw = (p.stdout or "") + (p.stderr or "")
    rp = ROOT / "runs" / "pytest_last_run_00_6.txt"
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
    (ROOT / "runs" / "source_manifest_00_6.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def decide_h3(res):
    s = res["learners"]
    st = s["dce_struct"]
    others = [s["gru_fixed"], s["dce_dense"]]
    h3a = bool(st["nmse_B_final"] <= min(o["nmse_B_final"] for o in others) - 0.05)
    h3b = bool(st["forgetting"] <= min(o["forgetting"] for o in others) - 0.05)
    g = st["gate_B"]
    h3c = bool(g["frac_below_0.1"] >= 0.20 and g["frac_above_0.5"] >= 0.05)
    supported = bool(h3c and (h3a or h3b))
    return {
        "H3a_adapt_better": h3a, "H3b_less_forgetting": h3b, "H3c_selective_structure": h3c,
        "supported": supported,
        "verdict": ("支持 H3：结构由学习选择性产生且带来优势" if supported
                    else "不支持 H3（负结果，如实报告）"),
        "detail": {
            "nmse_B_final": {k: round(v["nmse_B_final"], 4) for k, v in s.items()},
            "forgetting": {k: round(v["forgetting"], 4) for k, v in s.items()},
            "gate_B_frac_below_0.1": g["frac_below_0.1"], "gate_B_frac_above_0.5": g["frac_above_0.5"],
        },
    }


def check_reproducibility(res):
    sub = bench.run_experiment(verbose=False, kinds=("dce_struct",))
    again = sub["learners"]["dce_struct"]["nmse_B_final"]
    ref = res["learners"]["dce_struct"]["nmse_B_final"]
    return {"nmse_B_final_bitwise_equal": bool(again == ref), "retrain": float(again), "bench": float(ref)}


def build_checks(pytest_res, res, repro, h3, manifest):
    s = res["learners"]
    checks = {}
    checks["C1_pytest"] = {"passed": pytest_res["passed"],
                           "detail": f"{pytest_res['n_passed']} passed / {pytest_res['n_failed']} failed"}

    pc = [s[k]["params"] for k in s]
    fair = (max(pc) / min(pc) <= 3.0) and \
           (res["hyper"]["hidden"] == 32 and res["hyper"]["epochs_A"] == 400 and res["hyper"]["epochs_B"] == 200)
    checks["C2_fairness"] = {"passed": bool(fair), "detail": {"param_counts": pc, "ratio": round(max(pc) / min(pc), 2)}}

    st = s["dce_struct"]
    dg = s["dce_dense"]["gate_B"]
    c3 = (abs(st["gate_init"]["mean"] - 0.5) < 0.01 and st["gate_A"]["mean"] < 0.45
          and dg["mean"] == 1.0 and st["gate_A"]["q05"] > 0.0 and st["gate_A"]["q95"] < 1.0)
    checks["C3_mechanism_real"] = {"passed": bool(c3),
                                   "detail": {"struct_gate_init": st["gate_init"]["mean"], "struct_gate_A": st["gate_A"]["mean"],
                                              "struct_gate_B": st["gate_B"]["mean"], "dense_gate_B": dg["mean"]}}

    checks["C4_reproducibility"] = {"passed": bool(pytest_res["passed"] and repro["nmse_B_final_bitwise_equal"]),
                                    "detail": repro}
    checks["C5_no_leakage"] = {"passed": bool(pytest_res["passed"]),
                               "detail": "tests/unit/test_dce_cell.py::test_switch_learner_fit_signature_only_observation_arrays"}

    finite = True
    bad = []
    for k, v in s.items():
        for key in ("nmse_A_before", "nmse_B_final", "nmse_A_after", "forgetting"):
            if not math.isfinite(v[key]):
                finite = False
                bad.append(f"{k}.{key}")
    checks["C6_numeric_health"] = {"passed": bool(finite), "detail": {"nonfinite": bad}}

    mp = ROOT / "runs" / "audit_mutation_report.json"
    mut_ok, mut_detail = False, "audit_mutation_report.json 不存在"
    if mp.exists():
        rep = json.loads(mp.read_text(encoding="utf-8"))
        by = {r["id"]: r for r in rep.get("results", [])}
        need = ["M25", "M26", "M27"]
        caught = {k: bool(by.get(k, {}).get("caught")) for k in need}
        mut_ok = all(caught.values()) and bool(rep.get("baseline_passed"))
        mut_detail = {"caught": caught, "mutations_total": rep.get("mutations_total"), "all_caught": rep.get("all_caught")}
    checks["C7_authenticity"] = {"passed": bool(mut_ok),
                                 "detail": {"manifest": manifest["manifest_sha256"], "mutation": mut_detail}}
    return checks


def write_report(res, checks, h3, manifest, started, duration_s, pytest_res, repro):
    all_ok = all(c["passed"] for c in checks.values())
    s = res["learners"]
    L = []
    L.append("# AX-MATH-00.6 验收报告 —— 新计算原语 v2：DCE-0.1 可微延迟因果边单元")
    L.append("")
    L.append(f"- **生成时间**：{started.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    L.append(f"- **运行环境**：Python {platform.python_version()} / NumPy {np.__version__} / torch {__import__('torch').__version__} / {platform.platform()}")
    L.append(f"- **协议**：`docs/ax_math_00_6_protocol.md`（预注册）")
    L.append(f"- **源码指纹**：`{manifest['manifest_sha256']}`（`runs/source_manifest_00_6.json`）")
    L.append(f"- **工程验收（C1–C7）**：{'✅ 全部通过，可验收为 AX-MATH-00.6 v1.0' if all_ok else '❌ 存在未通过项'}")
    L.append(f"- **研究假设 H3 结论**：**{h3['verdict']}**")
    L.append(f"- **总耗时**：{duration_s:.0f}s")
    L.append("")
    L.append("## 1. 主结果（规则切换 + 持续学习：oscillator 全观测，A→B；400/200 epoch，hidden=32，seed=0）")
    L.append("")
    L.append("| 学习器 | 参数量 | A 训练后 NMSE_A_before | B 切换后 NMSE_B_final | 旧规则 NMSE_A_after | forgetting | B 曲线(epoch→NMSE) |")
    L.append("|---|---|---|---|---|---|---|")
    for k in ("gru_fixed", "dce_dense", "dce_struct"):
        v = s[k]
        curve = ", ".join(f"{e}:{x:.2f}" for e, x in v["nmse_B_curve"])
        L.append(f"| {k} | {v['params']} | {v['nmse_A_before']:.3f} | {v['nmse_B_final']:.3f} | {v['nmse_A_after']:.3f} | {v['forgetting']:+.3f} | {curve} |")
    L.append("")
    L.append("## 2. 结构统计（dce_struct 的门控 g = σ(α/T)）")
    L.append("")
    L.append("| 时点 | mean | q05 | q50 | q95 | frac<0.1 | frac>0.5 | frac>0.9 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag in ("gate_init", "gate_A", "gate_B"):
        g = s["dce_struct"][tag]
        L.append(f"| {tag} | {g['mean']:.3f} | {g['q05']:.3f} | {g['q50']:.3f} | {g['q95']:.3f} | {g['frac_below_0.1']:.2f} | {g['frac_above_0.5']:.2f} | {g['frac_above_0.9']:.2f} |")
    L.append("")
    L.append("## 3. H3 判定（预注册规则）")
    L.append("")
    L.append(f"- H3a（B_final ≤ min(对照)−0.05）：{'✅' if h3['H3a_adapt_better'] else '❌'} → {h3['detail']['nmse_B_final']}")
    L.append(f"- H3b（forgetting ≤ min(对照)−0.05）：{'✅' if h3['H3b_less_forgetting'] else '❌'} → {h3['detail']['forgetting']}")
    L.append(f"- H3c（frac(g<0.1)≥0.20 且 frac(g>0.5)≥0.05）：{'✅' if h3['H3c_selective_structure'] else '❌'} → frac<0.1={h3['detail']['gate_B_frac_below_0.1']:.2f}, frac>0.5={h3['detail']['gate_B_frac_above_0.5']:.2f}")
    L.append(f"- **H3 总体（H3c 且 (H3a 或 H3b)）：{h3['verdict']}**")
    L.append("")
    L.append("解读（人工分析）：")
    L.append("- dce_struct 在切换后 B_final 上略好于两个对照，但「结构选择性」（H3c）不成立：门控只是被 λ 整体压小（q05~q95 ≈ 0.09~0.23），没有出现「部分边死、部分边活」；")
    L.append("- 按预注册规则，H3 不成立：这一版的「可微门控 + L1 惩罚」没有产生选择性结构，只是等价于在 ∥A∥ 上做了衰减；")
    L.append("- 同时 dce_struct 遗忘比 dce_dense 更差（+6.50 vs +4.56），没有体现出结构机制在持续学习上的好处。")
    L.append("")
    L.append("## 4. 判据总表（C1–C7）")
    L.append("")
    L.append("| 编号 | 判据 | 实测 | 结果 |")
    L.append("|---|---|---|---|")
    L.append(f"| C1 | 全量 pytest | {pytest_res['summary']} | {'✅' if checks['C1_pytest']['passed'] else '❌'} |")
    L.append(f"| C2 | 公平 | 参数量 {checks['C2_fairness']['detail']['param_counts']}，同数据/同 seed/同 epoch | {'✅' if checks['C2_fairness']['passed'] else '❌'} |")
    L.append(f"| C3 | 机制真实 | gate init={checks['C3_mechanism_real']['detail']['struct_gate_init']:.3f} → A={checks['C3_mechanism_real']['detail']['struct_gate_A']:.3f} → B={checks['C3_mechanism_real']['detail']['struct_gate_B']:.3f}；dense g={checks['C3_mechanism_real']['detail']['dense_gate_B']} | {'✅' if checks['C3_mechanism_real']['passed'] else '❌'} |")
    L.append(f"| C4 | 可重复 | 重训逐位一致={repro['nmse_B_final_bitwise_equal']} | {'✅' if checks['C4_reproducibility']['passed'] else '❌'} |")
    L.append(f"| C5 | 不泄漏 | 见 pytest | {'✅' if checks['C5_no_leakage']['passed'] else '❌'} |")
    L.append(f"| C6 | 数值健康 | 非有限={checks['C6_numeric_health']['detail']['nonfinite']} | {'✅' if checks['C6_numeric_health']['passed'] else '❌'} |")
    L.append(f"| C7 | 防伪 | {checks['C7_authenticity']['detail']['mutation']} | {'✅' if checks['C7_authenticity']['passed'] else '❌'} |")
    L.append("")
    L.append("## 5. 失败与修复记录（人工转录，非脚本自动生成）")
    L.append("")
    L.append("| # | 事件 | 根因 | 处理 |")
    L.append("|---|---|---|---|")
    L.append("| 1 | 校准时 200/150 epoch 三模型都欠拟合（NMSE 1.6–1.9） | epoch 太少 | 提到 400/200 epoch（每 epoch ~0.04s，可接受） |")
    L.append("| 2 | 校准 temp=0.25 时门控全塌到 0.015 | 低温下 σ(α/T) 饱和 + 稀疏惩罚把边全杀死，容量归零（A 1.58、B 1.60 退化） | 弃用 temp=0.25，预注册 temp=1.0 |")
    L.append("| 3 | 测试 `test_cell_is_deterministic_same_seed` 首跑失败：不同 seed 的模型输出完全相同 | head 零初始化导致输出恒等于输入 x，比输出比了个寂寞 | 改为直接比较参数矩阵 A / Wx.weight |")
    L.append("")
    L.append("## 6. 下一步（诊断性结论）")
    L.append("")
    L.append("- 「连续门控 + L1 惩罚」并不能产生选择性结构：它只是把门控均值整体压小（等价于权重衰减）。真正要「结构由学习产生」，需要能产生两极分化或离散取舍的机制（例如硬门/直通采样、或按预测增益分配的结构可塑性）；")
    L.append("- 「结构演化是否值得继续」在 00.6 仍未得到正面证据（H3 否），与 00.3/00.5 的结论一致：mask/门控这条线三次尝试都没有独立贡献，建议下一次换原语方向（如动态因果图、按交互证据更新结构信念）。")
    L.append("")
    L.append("## 7. 复现命令")
    L.append("")
    L.append("```bash")
    L.append("python -m pytest tests -q")
    L.append("python experiments/ax_math_00_6_dce.py          # → runs/ax_math_00_6_results.json")
    L.append("python experiments/ax_math_00_6_acceptance.py   # 本报告")
    L.append("python experiments/audit_mutation_test.py       # 27 项变异（含 M25–M27）")
    L.append("```")
    L.append("")
    (ROOT / "docs" / "ax_math_00_6_report.md").write_text("\n".join(L), encoding="utf-8")
    return all_ok


def main() -> int:
    started = datetime.now(CST)
    t0 = time.time()
    manifest = context_manifest()
    print("== 1/4 pytest ==")
    pytest_res = check_pytest()
    print(f"   {pytest_res['summary']}")
    print("== 2/4 experiment ==")
    res = bench.run_experiment(verbose=True)
    print("== 3/4 reproducibility ==")
    repro = check_reproducibility(res)
    print(f"   {repro}")
    res["total_seconds"] = round(time.time() - t0, 1)
    (ROOT / "runs" / "ax_math_00_6_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("== 4/4 checks ==")
    h3 = decide_h3(res)
    checks = build_checks(pytest_res, res, repro, h3, manifest)
    duration = time.time() - t0
    all_ok = write_report(res, checks, h3, manifest, started, duration, pytest_res, repro)
    acc = {"milestone": "AX-MATH-00.6", "generated_at": started.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "all_passed": bool(all_ok), "duration_seconds": round(duration, 1),
           "manifest_sha256": manifest["manifest_sha256"], "checks": checks, "h3": h3}
    (ROOT / "runs" / "ax_math_00_6_acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in checks.items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}")
    print("H3:", h3["verdict"], "|", h3["detail"])
    print("工程验收:", "全部通过 ✅" if all_ok else "存在失败 ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())