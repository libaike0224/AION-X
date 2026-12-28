#!/usr/bin/env python3
"""AX-MATH-00.21 canon 诊断：深滞后 2SLS 审计的弱工具与候选修复筛选（负结果）。

背景：00.20 验收把审计器 v4（覆盖修正）收口后，C3 残余 FN 全部是「源列已审、|t|<3.9」的
真 lag2 交叉边（dev P1 8/12、(1,7,4)；P3 11/12、(1,6,4)；holdout 同型）。00.20 §6 的 canon
诊断给出根因候选：深滞后 2SLS 的第一阶段 R²≈0.06（own lag 的方差被潜变量 u(t−1) 主导）。

本脚本在 **canon 三个设计种子（101/201/301）＋C3** 上做「设计探索」：
  1) 复现基线（审计器 v4 的深滞后 2SLS 规则：X=[own lags, s_j lags, C, 1]，Z=[s_j(t−1..t−6), C, 1]，
     |t_{s_j(t−2)}|≥3.9 接受），记录 TP/FP/FN 与一阶段 R²；
  2) 跑 8 路候选修复（每一路都是真实实现、真实在 canon 上跑，不是纸面论证），看有没有哪一路
     在 canon 上做到「FP=0 且 FN<基线 FN」；
  3) 输出 runs/ax_math_00_21_results.json。

纪律：本脚本只用 canon 种子（101/201/301）与 C3 设计集，**不读、不跑任何 dev/holdout 种子**。
本脚本是诊断不是里程碑主实验：它没有「新原语」、不改 aionx/ 下任何代码；结论若为负结果，
如实写入报告（候选全部不达标 → 00.21 记为弱工具负结果诊断）。

用法：python experiments/ax_math_00_21_weakiv_diag.py
输出：runs/ax_math_00_21_results.json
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

import ax_math_00_20_coverage as bench  # noqa: E402
from aionx.envs import stress_confounded as sc  # noqa: E402
from aionx.primitives.adaptive_budget_v4 import gate_suspicion_v2  # noqa: E402
from aionx.primitives.adaptive_budget_v6 import _clean_ctrl_cols  # noqa: E402
from aionx.primitives.ebce import EBCELearner  # noqa: E402
from aionx.primitives.rcs import AC_TAU  # noqa: E402

NM = "C3"
NOISE = 0.1
T_EP = 200
N_WIN = 16
N_EXTRA = 8
STREAM_INTER_BASE = 1500
PHASE_OFFSET = 1000
AUDIT_T = 3.9
CANON_SEEDS = (101, 201, 301)

# 候选修复登记（顺序固定，写入 json）
CANDIDATES = (
    ("D0_baseline_2sls", "基线：审计器 v4 深滞后 2SLS（Z=s_j(t−1..t−6)∪C∪1，|t|≥3.9）"),
    ("D1_more_lags_z12", "工具集：s_j 滞后扩到 12 期"),
    ("D2_clean_lag_instruments", "工具集：增加干净节点 lag1–2 列（不放回 X）"),
    ("D3_clean_lag_plus_z12", "工具集：干净节点 lag1–2 + s_j 滞后到 12"),
    ("D4_control_function_resid_proxy", "控制函数：学习器残差伙伴代理（OLS 加 R_k(t)）"),
    ("D5_partner_block_cf", "控制函数：伙伴结构块（x_k(t),x_k(t−1..2),干净 lag1 列）"),
    ("D6_cochrane_orcutt_qd", "准差分：Cochrane–Orcutt（φ 由残差自相关估计）"),
    ("D7_gmm_distance", "C 统计量/GMM 距离（= t² 恒等）"),
    ("D8_pair_diff_s_union", "共因子差分：d=x_i−x_k，控制=两目标 S 并集"),
    ("D9_pair_diff_clean_l1", "共因子差分：d=x_i−x_k，控制=S 并集 ∪ 全部干净 lag1"),
)


# ---------------------------------------------------------------- 取数与基线
def _setup(seed: int, pi: int):
    if pi == 0:
        eps = sc.sample_passive(NM, 0, N_WIN + N_EXTRA, T_EP, NOISE, seed=int(seed))
    else:
        eps = sc.sample_passive(NM, pi, 48, T_EP, NOISE, seed=int(seed) + PHASE_OFFSET * int(pi))
    window = eps[:N_WIN]
    learner = EBCELearner(sc.obs_dim(NM), lags=sc.lags_of(NM), ridge=1e-6)
    learner.fit(window)
    s, ac, cc = gate_suspicion_v2(learner, window)
    inter = bench._inter_dict(NM, pi, STREAM_INTER_BASE)
    truth = sc.truth_mask(NM, pi)
    return learner, s, inter, truth


def _rows_base(ep, i, j, ctrl, zmax=6):
    ep = np.asarray(ep, dtype=float)
    Tm = len(ep)
    mx = max(zmax, 2, max([d for _, d in ctrl], default=1))
    rows = []
    for t in range(mx, Tm):
        rows.append([ep[t, i], ep[t - 1, i], ep[t - 2, i], ep[t - 1, j], ep[t - 2, j]]
                    + [ep[t - z, j] for z in range(1, zmax + 1)]
                    + [ep[t - d, k] for (k, d) in ctrl])
    return np.asarray(rows, dtype=float)


def _iv_t2(ep, i, j, ctrl, zmax=6, add_insts=()):
    """2SLS：X=[own1,own2,s1,s2,C,1]；Z=[s_j(1..zmax), C, 额外工具, 1]。
    返回 (t_s1, t_s2, first_stage_r2_joint)。"""
    ep = np.asarray(ep, dtype=float)
    Tm = len(ep)
    mx = max(zmax, 2, max([d for _, d in ctrl], default=1), max([d for _, d in add_insts], default=1))
    rows = []
    for t in range(mx, Tm):
        rows.append([ep[t, i], ep[t - 1, i], ep[t - 2, i], ep[t - 1, j], ep[t - 2, j]]
                    + [ep[t - z, j] for z in range(1, zmax + 1)]
                    + [ep[t - d, k] for (k, d) in ctrl]
                    + [ep[t - d, k] for (k, d) in add_insts])
    A = np.asarray(rows, dtype=float)
    n = len(A)
    y = A[:, 0]
    Yl = A[:, 1:3]
    S = A[:, 3:5]
    Zex = A[:, 5:5 + zmax]
    C = A[:, 5 + zmax:5 + zmax + len(ctrl)]
    E = A[:, 5 + zmax + len(ctrl):]
    X = np.column_stack([Yl, S, C, np.ones(n)])
    Z = np.column_stack([Zex, C, E, np.ones(n)])
    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    beta = np.linalg.pinv(X.T @ Pz @ X) @ (X.T @ Pz @ y)
    res = y - X @ beta
    sig2 = float(res @ res) / max(n - 1, 1)
    Xhat = Pz @ X
    XhX = Xhat.T @ Xhat
    Ainv = np.linalg.pinv(XhX)
    V = sig2 * (Ainv @ XhX @ Ainv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    t = beta / se
    # 一阶段拟合优度：own lags 同时投影到 Z 上的 R²（联合，用迹比）
    Yhat = Pz @ Yl
    r2 = float(np.trace((Yhat.T @ Yhat)) / np.trace(Yl.T @ Yl))
    return float(t[2]), float(t[3]), r2


def _ols_t2(y, X, col):
    XtX = X.T @ X
    beta = np.linalg.pinv(XtX) @ (X.T @ y)
    res = y - X @ beta
    n, p = X.shape
    sig2 = float(res @ res) / max(n - p, 1)
    V = sig2 * np.linalg.pinv(XtX)
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    return float(beta[col] / se[col]), float(np.sqrt(sig2))


def _resid_of(learner, e):
    e = np.asarray(e, dtype=float)
    pred = np.zeros_like(e)
    for di, d in enumerate(learner.lags):
        pred[d:] += e[:-d] @ learner.W[di].T
    pred += learner.b
    return e - pred


# ---------------------------------------------------------------- 候选实现
def _d4_resid_proxy(ep, i, j, learner, s, ctrl, partners):
    ep = np.asarray(ep, dtype=float)
    R = _resid_of(learner, ep)
    Tm = len(ep)
    rows = []
    for t in range(2, Tm):
        r = [ep[t, i], ep[t - 1, i], ep[t - 2, i], ep[t - 1, j], ep[t - 2, j]]
        r += [ep[t - d, k] for (k, d) in ctrl]
        r += [R[t, k] for k in partners]
        rows.append(r)
    A = np.asarray(rows, dtype=float)
    y = A[:, 0]
    X = np.column_stack([A[:, 1:], np.ones(len(A))])
    t2, _ = _ols_t2(y, X, 3)
    return t2


def _d5_partner_block(ep, i, j, k_partner, ctrl, clean):
    ep = np.asarray(ep, dtype=float)
    Tm = len(ep)
    rows = []
    for t in range(2, Tm):
        r = [ep[t, i], ep[t - 1, i], ep[t - 2, i], ep[t - 1, j], ep[t - 2, j]]
        r += [ep[t - 1, c] for c in clean if c not in (i, j)]
        r += [ep[t, k_partner], ep[t - 1, k_partner], ep[t - 2, k_partner]]
        rows.append(r)
    A = np.asarray(rows, dtype=float)
    y = A[:, 0]
    X = np.column_stack([A[:, 1:], np.ones(len(A))])
    t2, _ = _ols_t2(y, X, 3)
    return t2


def _d6_qd(ep, i, j, ctrl):
    """Cochrane–Orcutt：先 OLS 得残差估 φ=corr(e_t,e_{t-1})，再对 y、各回归列做准差分。"""
    ep = np.asarray(ep, dtype=float)
    Tm = len(ep)
    mx = 2

    def build(phi):
        rows = []
        start = mx + (1 if phi != 0.0 else 0)
        for t in range(start, Tm):
            if phi != 0.0:
                y = ep[t, i] - phi * ep[t - 1, i]
                xs = [ep[t - 1, i] - phi * ep[t - 2, i], ep[t - 2, i] - phi * ep[t - 3, i],
                      ep[t - 1, j] - phi * ep[t - 2, j], ep[t - 2, j] - phi * ep[t - 3, j]]
                xs += [ep[t - d, k] - phi * ep[t - 1 - d, k] for (k, d) in ctrl]
            else:
                y = ep[t, i]
                xs = [ep[t - 1, i], ep[t - 2, i], ep[t - 1, j], ep[t - 2, j]]
                xs += [ep[t - d, k] for (k, d) in ctrl]
            rows.append([y] + xs)
        return np.asarray(rows, dtype=float)

    A0 = build(0.0)
    y0 = A0[:, 0]
    X0 = np.column_stack([A0[:, 1:], np.ones(len(A0))])
    b0 = np.linalg.lstsq(X0, y0, rcond=None)[0]
    e0 = y0 - X0 @ b0
    phi = float(np.corrcoef(e0[1:], e0[:-1])[0, 1]) if e0.std() > 0 else 0.0
    if not np.isfinite(phi):
        phi = 0.0
    A = build(phi)
    y = A[:, 0]
    X = np.column_stack([A[:, 1:], np.ones(len(A))])
    t2, _ = _ols_t2(y, X, 3)
    return t2, phi


def _pair_diff(ep, i, k, j, ctrl_cols, r=1.0):
    ep = np.asarray(ep, dtype=float)
    Tm = len(ep)
    rows = []
    for t in range(2, Tm):
        rows.append([ep[t, i] - r * ep[t, k], ep[t - 1, i], ep[t - 2, i], ep[t - 1, k], ep[t - 2, k],
                     ep[t - 1, j], ep[t - 2, j]] + [ep[t - d, c] for (c, d) in ctrl_cols])
    A = np.asarray(rows, dtype=float)
    y = A[:, 0]
    X = np.column_stack([A[:, 1:], np.ones(len(A))])
    t2, _ = _ols_t2(y, X, 5)
    return t2


# ---------------------------------------------------------------- 主诊断循环
def run_diag():
    t0 = time.time()
    per_case = []          # 每个 (seed, pi, i, j) 一行
    agg = {name: {"tp": 0, "fp": 0, "fn": 0, "bad": []} for name, _ in CANDIDATES}
    for seed in CANON_SEEDS:
        for pi in range(3):
            learner, s, inter, truth = _setup(seed, pi)
            T2 = truth[1]
            clean = [j for j in range(8) if float(s[j]) < AC_TAU]
            susp = [k for k in range(8) if float(s[k]) >= AC_TAU]
            for j in clean:
                ep = inter[j][0]
                for i in range(8):
                    if i == j:
                        continue
                    ctrl = _clean_ctrl_cols(learner, i, j, s, AC_TAU)
                    tr = bool(T2[i, j])
                    t1, t2, r2 = _iv_t2(ep, i, j, ctrl, zmax=6)
                    rec = {"seed": seed, "phase": pi + 1, "i": i, "j": j, "truth": tr,
                           "ctrl": [[int(a), int(b)] for a, b in ctrl],
                           "r2_first_stage": r2,
                           "D1_t2": None, "D2_t2": None}
                    rec["D0_t1"] = t1
                    rec["D0_t2"] = t2
                    # D1: z=12
                    rec["D1_t2"] = _iv_t2(ep, i, j, ctrl, zmax=12)[1]
                    # D2: clean lag instruments
                    add = [(k, d) for k in clean if k not in (i, j) for d in (1, 2)]
                    rec["D2_t2"] = _iv_t2(ep, i, j, ctrl, zmax=6, add_insts=add)[1]
                    # D3: both
                    rec["D3_t2"] = _iv_t2(ep, i, j, ctrl, zmax=12, add_insts=add)[1]
                    # D4: residual proxy (partners = other suspects)
                    partners = [k for k in susp if k != i]
                    rec["D4_t2"] = _d4_resid_proxy(ep, i, j, learner, s, ctrl, partners) if partners else None
                    # D5: partner block
                    if partners:
                        rec["D5_t2"] = _d5_partner_block(ep, i, j, partners[0], ctrl, clean)
                    else:
                        rec["D5_t2"] = None
                    # D6: QD
                    qd_t2, phi = _d6_qd(ep, i, j, ctrl)
                    rec["D6_t2"] = qd_t2
                    rec["D6_phi"] = phi
                    # D7: GMM distance ≡ t² → 同一判决（记录恒等式，不重复统计）
                    # D8/D9: pair differencing 只在 i 为可疑节点且有可疑伙伴时定义
                    if i in susp and len(partners) >= 1:
                        k = partners[0]
                        ci = _clean_ctrl_cols(learner, i, j, s, AC_TAU)
                        ck = _clean_ctrl_cols(learner, k, j, s, AC_TAU)
                        ctrl_u = sorted(set(ci) | set(ck) | {(k, 1), (k, 2), (i, 1), (i, 2)})
                        rec["D8_t2"] = _pair_diff(ep, i, k, j, ctrl_u)
                        ctrl_u2 = sorted(set(ctrl_u) | {(c, 1) for c in clean if c != j})
                        rec["D9_t2"] = _pair_diff(ep, i, k, j, ctrl_u2)
                    else:
                        rec["D8_t2"] = None
                        rec["D9_t2"] = None
                    per_case.append(rec)

    # 聚合：每个候选的 TP/FP/FN
    key = {"D0_baseline_2sls": "D0_t2", "D1_more_lags_z12": "D1_t2", "D2_clean_lag_instruments": "D2_t2",
           "D3_clean_lag_plus_z12": "D3_t2", "D4_control_function_resid_proxy": "D4_t2",
           "D5_partner_block_cf": "D5_t2", "D6_cochrane_orcutt_qd": "D6_t2", "D7_gmm_distance": "D0_t2",
           "D8_pair_diff_s_union": "D8_t2", "D9_pair_diff_clean_l1": "D9_t2"}
    for rec in per_case:
        tr = rec["truth"]
        for name, _ in CANDIDATES:
            k = key[name]
            tv = rec.get(k)
            if tv is None:
                continue
            dec = abs(float(tv)) >= AUDIT_T
            a = agg[name]
            if dec and tr:
                a["tp"] += 1
            elif dec and not tr:
                a["fp"] += 1
                if len(a["bad"]) < 12:
                    a["bad"].append({"seed": rec["seed"], "phase": rec["phase"], "i": rec["i"], "j": rec["j"],
                                     "t": round(float(tv), 3), "kind": "FP"})
            elif (not dec) and tr:
                a["fn"] += 1
                if len(a["bad"]) < 12:
                    a["bad"].append({"seed": rec["seed"], "phase": rec["phase"], "i": rec["i"], "j": rec["j"],
                                     "t": round(float(tv), 3), "kind": "FN"})
    # 基线 FN 明细 + 一阶段 R² 汇总
    fn_base = [{"seed": r["seed"], "phase": r["phase"], "i": r["i"], "j": r["j"], "t": round(r["D0_t2"], 3),
                "ctrl": r["ctrl"], "r2": round(r["r2_first_stage"], 4)} for r in per_case
               if r["truth"] and abs(r["D0_t2"]) < AUDIT_T]
    r2s = np.array([r["r2_first_stage"] for r in per_case], dtype=float)
    out = {
        "milestone": "AX-MATH-00.21",
        "kind": "canon_weakiv_diag",
        "note": "canon-only design exploration: seeds 101/201/301, C3; no dev/holdout seeds touched",
        "threshold": AUDIT_T,
        "n_cases": len(per_case),
        "candidates": [{"id": n, "desc": d, **agg[n]} for n, d in CANDIDATES],
        "baseline_fn": fn_base,
        "first_stage_r2": {"min": float(r2s.min()), "median": float(np.median(r2s)),
                           "mean": float(r2s.mean()), "max": float(r2s.max())},
        "seconds": round(time.time() - t0, 2),
        "cases": per_case,
    }
    return out


def main():
    out = run_diag()
    dst = ROOT / "runs" / "ax_math_00_21_results.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"cases={out['n_cases']} r2[min/med/mean/max]="
          f"{out['first_stage_r2']['min']:.3f}/{out['first_stage_r2']['median']:.3f}/"
          f"{out['first_stage_r2']['mean']:.3f}/{out['first_stage_r2']['max']:.3f}")
    for c in out["candidates"]:
        print(f"{c['id']:34s} tp={c['tp']:3d} fp={c['fp']:3d} fn={c['fn']:3d}")
    print("baseline FN:", out["baseline_fn"])
    print("wrote", dst, f"({out['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
