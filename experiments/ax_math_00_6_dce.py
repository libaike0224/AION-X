#!/usr/bin/env python3
"""AX-MATH-00.6 新计算原语 v2（DCE-0.1 可微延迟因果边单元）对照实验：规则切换 + 持续学习。

协议：docs/ax_math_00_6_protocol.md（预注册）
输出：runs/ax_math_00_6_results.json
用法：python experiments/ax_math_00_6_dce.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aionx.baselines.metrics import episode_nmse  # noqa: E402
from aionx.envs.env import DynamicalEnv  # noqa: E402
from aionx.envs.systems import SYSTEMS  # noqa: E402
from aionx.primitives.dce import SwitchLearner  # noqa: E402

# ---- 预注册设定（docs/ax_math_00_6_protocol.md）----
NOISE_STD = 0.01
DT = 0.05
EVAL_START = 16
EP_LEN = 300
THETA_A = (1.4, 0.12)
THETA_B = (2.0, 0.25)
TR_A_SEED, TR_B_SEED, TE_A_SEED, TE_B_SEED = 41, 42, 43, 44
N_TRAIN, N_TEST = 16, 8
OBS_DIMS = (0, 1)
HIDDEN = 32
LR = 5e-3
SEED = 0
LAM = 0.02
TEMP = 1.0
EPOCHS_A = 400
EPOCHS_B = 200
CHECKPOINTS = (25, 50, 100, 200)
KINDS = ("gru_fixed", "dce_dense", "dce_struct")


def sample_episodes(theta, n_ep, seed, length=EP_LEN, obs_dims=OBS_DIMS):
    sysc = SYSTEMS["oscillator"]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_ep):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in sysc.x0_bounds])
        env = DynamicalEnv("oscillator", theta, x0, dt=DT, noise_std=NOISE_STD,
                           observe_dims=obs_dims, seed=int(rng.integers(0, 2 ** 63 - 1)))
        obs = env.reset()
        ys = [obs.y.copy()]
        for _ in range(length):
            ys.append(env.step().observation.y.copy())
        out.append(np.stack(ys))
    return out


def eval_nmse(learner, episodes):
    return float(episode_nmse(learner.predict_episodes(episodes), episodes, EVAL_START, NOISE_STD)[0])


def run_experiment(verbose: bool = True, kinds=KINDS) -> dict:
    trA = sample_episodes(THETA_A, N_TRAIN, TR_A_SEED)
    trB = sample_episodes(THETA_B, N_TRAIN, TR_B_SEED)
    teA = sample_episodes(THETA_A, N_TEST, TE_A_SEED)
    teB = sample_episodes(THETA_B, N_TEST, TE_B_SEED)
    out = {
        "milestone": "AX-MATH-00.6",
        "hyper": {"noise_std": NOISE_STD, "dt": DT, "eval_start": EVAL_START, "ep_len": EP_LEN,
                  "theta_A": list(THETA_A), "theta_B": list(THETA_B),
                  "tr_A_seed": TR_A_SEED, "tr_B_seed": TR_B_SEED,
                  "te_A_seed": TE_A_SEED, "te_B_seed": TE_B_SEED,
                  "n_train": N_TRAIN, "n_test": N_TEST, "obs_dims": list(OBS_DIMS),
                  "hidden": HIDDEN, "lr": LR, "seed": SEED, "lam": LAM, "temp": TEMP,
                  "epochs_A": EPOCHS_A, "epochs_B": EPOCHS_B, "checkpoints": list(CHECKPOINTS)},
        "learners": {},
    }
    for kind in kinds:
        t0 = time.time()
        L = SwitchLearner(kind, obs_dim=2, hidden=HIDDEN, seed=SEED, lr=LR, lam=LAM, temp=TEMP)
        gate_init = L.gate_stats()
        params = L.param_count()
        L.fit(trA, EPOCHS_A)
        a_before = eval_nmse(L, teA)
        gate_A = L.gate_stats()
        curve = L.fit(trB, EPOCHS_B, eval_cb={"at": set(CHECKPOINTS), "fn": lambda ll: eval_nmse(ll, teB)})
        b_final = eval_nmse(L, teB)
        a_after = eval_nmse(L, teA)
        gate_B = L.gate_stats()
        out["learners"][kind] = {
            "params": params,
            "nmse_A_before": a_before,
            "nmse_B_curve": [[int(e), float(v)] for e, v in curve],
            "nmse_B_final": b_final,
            "nmse_A_after": a_after,
            "forgetting": a_after - a_before,
            "gate_init": gate_init,
            "gate_A": gate_A,
            "gate_B": gate_B,
            "seconds": round(time.time() - t0, 1),
        }
        if verbose:
            print(f"[{kind:10s}] params={params} A_before={a_before:.3f} B_curve={[(e, round(v, 2)) for e, v in curve]} "
                  f"B_final={b_final:.3f} A_after={a_after:.3f} forget={a_after - a_before:+.3f} "
                  f"gate_mean A={gate_A.get('mean')} B={gate_B.get('mean')} ({out['learners'][kind]['seconds']}s)")
    return out


def main() -> int:
    t0 = time.time()
    results = run_experiment(verbose=True)
    results["total_seconds"] = round(time.time() - t0, 1)
    p = ROOT / "runs" / "ax_math_00_6_results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {p} (总耗时 {results['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())