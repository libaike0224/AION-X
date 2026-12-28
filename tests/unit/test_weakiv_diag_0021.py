"""AX-MATH-00.21 单元测试：canon 弱工具诊断脚本里的统计原语（`experiments/ax_math_00_21_weakiv_diag.py`）。

覆盖（全部是合成数据上的真实验，不依赖环境/种子）：
    - `_iv_t2`：合成 AR(2)+外生 Rademacher 数据上，真 lag2 外生边被 2SLS 抓住（|t| 大）；
      无 lag2 边时 |t| 小；一阶段 R² 在 [0,1]；
    - `_pair_diff`：两个观测共享同期潜变量（等载荷）时，差分 d=x_i−x_k 的 lag2 系数 = 0.25
      且 |t| 大（潜变量消去）；无 lag2 边时 |t| 小；
    - `_d6_qd`：AR(1) 潜变量（ρ=0.8）下，带 own lag 的 OLS 残差自相关塌缩（φ̂≈0.06）——D6 无效的机理；
    - 诊断输出结构（现场 run_diag()，不读 runs/ 落盘文件）：候选表完整、TP/FP/FN 计数自洽、基线 FN 非空。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_21_weakiv_diag as d21  # noqa: E402


def _synth_lag2(seed=7, n=400, beta=0.3, self_w=0.5):
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=n)
    e = rng.normal(0.0, 0.1, size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = self_w * y[t - 1] + beta * s[t - 2] + e[t]
    return y, s


def test_iv_t2_detects_synthetic_lag2_edge():
    y, s = _synth_lag2(seed=7, beta=0.3)
    ep = np.column_stack([y, s, s])  # 两列：i=0(y), j=1(s)；ctrl 空
    t1, t2, r2 = d21._iv_t2(ep, 0, 1, [])
    assert t2 > 10.0, f"真 lag2 边应被抓住，t2={t2}"
    assert 0.0 <= r2 <= 1.0


def test_iv_t2_null_edge_small():
    y, s = _synth_lag2(seed=11, beta=0.0)
    ep = np.column_stack([y, s, s])
    t1, t2, r2 = d21._iv_t2(ep, 0, 1, [])
    assert abs(t2) < 3.0, f"零信号时 |t| 应小，t2={t2}"
    assert 0.0 <= r2 <= 1.0


def test_pair_diff_cancels_common_latent():
    rng = np.random.default_rng(23)
    n = 400
    s = rng.choice([-1.0, 1.0], size=n)
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.8 * u[t - 1] + rng.normal(0.0, 1.0)
    xi = np.zeros(n)
    xk = np.zeros(n)
    for t in range(2, n):
        xi[t] = 0.5 * xi[t - 1] + 0.25 * s[t - 2] + 0.7 * u[t] + rng.normal(0.0, 0.1)
        xk[t] = 0.5 * xk[t - 1] + 0.0 * s[t - 2] + 0.7 * u[t] + rng.normal(0.0, 0.1)
    ep = np.column_stack([xi, xk, s])
    t2 = d21._pair_diff(ep, 0, 1, 2, [])
    assert t2 > 5.0, f"差分后 lag2 系数应可检出，t2={t2}"


def test_pair_diff_null_small():
    rng = np.random.default_rng(29)
    n = 400
    s = rng.choice([-1.0, 1.0], size=n)
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.8 * u[t - 1] + rng.normal(0.0, 1.0)
    xi = np.zeros(n)
    xk = np.zeros(n)
    for t in range(2, n):
        xi[t] = 0.5 * xi[t - 1] + 0.7 * u[t] + rng.normal(0.0, 0.1)
        xk[t] = 0.5 * xk[t - 1] + 0.7 * u[t] + rng.normal(0.0, 0.1)
    ep = np.column_stack([xi, xk, s])
    t2 = d21._pair_diff(ep, 0, 1, 2, [])
    assert abs(t2) < 3.9, f"无 lag2 边时 |t| 应 < 3.9，t2={t2}"


def test_cochrane_orcutt_phi_collapses_under_own_lags():
    """D6 无效的机理：带 own lag 的 OLS 残差自相关被 own lag 吸收 → φ̂ 塌缩到 ~0.06，
    准差分退化成 OLS（合成数据上也复现真实诊断里 φ=0.03–0.10 的现象）。"""
    rng = np.random.default_rng(31)
    n = 400
    s = rng.choice([-1.0, 1.0], size=n)
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.8 * u[t - 1] + rng.normal(0.0, 1.0)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.5 * y[t - 1] + 0.3 * s[t - 2] + 0.7 * u[t] + rng.normal(0.0, 0.1)
    ep = np.column_stack([y, s, s])
    t2, phi = d21._d6_qd(ep, 0, 1, [])
    assert 0.0 <= phi <= 0.3, f"带 own lag 的 OLS 残差自相关应塌缩（实测 {phi}）"
    assert np.isfinite(t2)


def test_diag_output_structure():
    # 现场跑诊断取输出（不依赖 runs/ 下的落盘文件：变异审计的隔离副本会排除 runs/）
    d = d21.run_diag()
    ids = [c["id"] for c in d["candidates"]]
    assert ids == [n for n, _ in d21.CANDIDATES]
    assert d["n_cases"] == len(d["cases"]) == 420
    base = next(c for c in d["candidates"] if c["id"] == "D0_baseline_2sls")
    assert base["tp"] + base["fp"] + base["fn"] == sum(1 for r in d["cases"] if r["truth"]) + base["fp"]
    assert len(d["baseline_fn"]) == base["fn"] == 4
    assert d["threshold"] == 3.9
    gmm = next(c for c in d["candidates"] if c["id"] == "D7_gmm_distance")
    assert (gmm["tp"], gmm["fp"], gmm["fn"]) == (base["tp"], base["fp"], base["fn"])
    assert set(d["first_stage_r2"]) == {"min", "median", "mean", "max"}
