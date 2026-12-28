"""AX-MATH-00.21 系统测试：canon 弱工具诊断端到端（`ax_math_00_21_weakiv_diag.run_diag()`）。

覆盖（canon 101/201/301 × C3，仅设计集）：
    - 基线（D0，审计器 v4 深滞后 2SLS）在 canon 上 TP=32 / FP=0 / FN=4，FN 恰是
      101/P3 (6,4)、201/P1 (7,4)、201/P3 (6,4)、301/P3 (6,4)，|t| 为 3.643 / 2.344；
    - 预注册的接受规则（FP=0 且 FN<4）在 8 路候选里无一满足（负结果）；
    - D7（GMM 距离）与 D0 逐计数相同（恒等式）；
    - 可重复：连跑两次候选聚合完全一致；
    - 一阶段 R² 最小值 < 0.05（弱工具的存在性证据）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ax_math_00_21_weakiv_diag as d21  # noqa: E402


@pytest.fixture(scope="module")
def diag_out():
    return d21.run_diag()


def test_baseline_counts_and_fn(diag_out):
    base = next(c for c in diag_out["candidates"] if c["id"] == "D0_baseline_2sls")
    assert (base["tp"], base["fp"], base["fn"]) == (32, 0, 4)
    fns = {(r["seed"], r["phase"], r["i"], r["j"]) for r in diag_out["baseline_fn"]}
    assert fns == {(101, 3, 6, 4), (201, 1, 7, 4), (201, 3, 6, 4), (301, 3, 6, 4)}
    ts = sorted(round(r["t"], 3) for r in diag_out["baseline_fn"])
    assert ts == [2.344, 3.643, 3.643, 3.643]


def test_no_candidate_passes_acceptance_rule(diag_out):
    base = next(c for c in diag_out["candidates"] if c["id"] == "D0_baseline_2sls")
    for c in diag_out["candidates"]:
        if c["id"] in ("D0_baseline_2sls", "D7_gmm_distance"):
            continue
        ok = (c["fp"] == 0) and (c["fn"] < base["fn"]) and (c["tp"] >= base["tp"])
        assert not ok, f"候选 {c['id']} 意外满足接受规则: {c}"


def test_gmm_distance_identity(diag_out):
    base = next(c for c in diag_out["candidates"] if c["id"] == "D0_baseline_2sls")
    gmm = next(c for c in diag_out["candidates"] if c["id"] == "D7_gmm_distance")
    assert (gmm["tp"], gmm["fp"], gmm["fn"]) == (base["tp"], base["fp"], base["fn"])


def test_first_stage_is_weak(diag_out):
    fs = diag_out["first_stage_r2"]
    assert fs["min"] < 0.05
    assert 0.0 <= fs["median"] <= 1.0


def test_diag_is_reproducible(diag_out):
    again = d21.run_diag()
    a = [(c["id"], c["tp"], c["fp"], c["fn"]) for c in diag_out["candidates"]]
    b = [(c["id"], c["tp"], c["fp"], c["fn"]) for c in again["candidates"]]
    assert a == b
    assert diag_out["baseline_fn"] == again["baseline_fn"]
