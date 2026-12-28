"""环境生成器：同一 seed 必须产生逐位一致的环境（参数、初值、噪声、切换规则）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .env import DynamicalEnv
from .switching import SwitchRule
from .systems import SYSTEMS


@dataclass
class EnvInstance:
    env: DynamicalEnv
    meta: Dict[str, Any]      # 仅独立评价层 B 可见的隐藏信息（params / x0 / 切换规则）


class EnvGenerator:
    def __init__(self, master_seed: int = 0):
        self.master_seed = int(master_seed)

    # ------------------------------------------------------------------ 单系统环境
    def make(
        self,
        family: str,
        seed: Optional[int] = None,
        noise_std: float = 0.05,
        dt: Optional[float] = None,
        max_steps: Optional[int] = None,
    ) -> EnvInstance:
        if family not in SYSTEMS:
            raise KeyError(f"unknown system family: {family}")
        sys = SYSTEMS[family]
        seed_i = self.master_seed if seed is None else int(seed)
        rng = np.random.default_rng(seed_i)
        params = np.array([rng.uniform(lo, hi) for lo, hi in sys.param_bounds])
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in sys.x0_bounds])
        noise_seed = int(rng.integers(0, 2 ** 63 - 1))
        env = DynamicalEnv(
            system_name=family,
            params=params,
            x0=x0,
            dt=dt if dt is not None else sys.default_dt,
            noise_std=noise_std,
            seed=noise_seed,
            max_steps=max_steps,
        )
        meta = {
            "family": family,
            "params": [float(p) for p in params],
            "x0": [float(v) for v in x0],
            "noise_seed": noise_seed,
            "seed": seed_i,
            "switch_rule": None,
            "expected_switch_step": None,
        }
        return EnvInstance(env=env, meta=meta)

    # ------------------------------------------------------------------ 规则切换环境
    def make_switching(
        self,
        seed: Optional[int] = None,
        family: str = "oscillator",
        kind: str = "time",
        switch_step: int = 200,
        noise_std: float = 0.05,
        max_steps: int = 1000,
        probe_steps: int = 800,
    ) -> EnvInstance:
        """生成一个会在运行中切换规则的环境。

        kind="time"      : 第 switch_step 步切换（参数换成另一组，动力学规则改变）；
        kind="threshold" : 当 x[0] 首次穿越阈值时切换，阈值与期望步数由探针轨迹预先确定。
        """
        if family not in SYSTEMS:
            raise KeyError(f"unknown system family: {family}")
        sys = SYSTEMS[family]
        seed_i = self.master_seed if seed is None else int(seed)
        rng = np.random.default_rng(seed_i)
        params_a = np.array([rng.uniform(lo, hi) for lo, hi in sys.param_bounds])
        params_b = np.array([rng.uniform(lo, hi) for lo, hi in sys.param_bounds])
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in sys.x0_bounds])
        noise_seed = int(rng.integers(0, 2 ** 63 - 1))

        expected_switch_step: Optional[int] = None
        if kind == "time":
            if switch_step >= max_steps:
                raise ValueError("switch_step must be < max_steps")
            rule = SwitchRule(
                kind="time", target_system=family,
                target_params=tuple(float(p) for p in params_b),
                at_step=int(switch_step),
            )
            expected_switch_step = int(switch_step)
        elif kind == "threshold":
            # 探针：无切换、无噪声地预跑一遍，确定阈值与首次穿越步
            probe = DynamicalEnv(family, params_a, x0, dt=sys.default_dt,
                                 noise_std=0.0, seed=noise_seed)
            xs = np.empty(probe_steps)
            for i in range(probe_steps):
                probe.step()
                xs[i] = probe.audit_trace()[-1]["x"][0]
            base = float(x0[0])
            peak = float(xs.max())
            if peak > base + 1e-3:
                threshold = 0.5 * (base + peak)
                direction = "above"
                hits = np.flatnonzero(xs > threshold)
            else:
                trough = float(xs.min())
                threshold = 0.5 * (base + trough)
                direction = "below"
                hits = np.flatnonzero(xs < threshold)
            if hits.size == 0:
                raise RuntimeError("probe trajectory never crosses the chosen threshold")
            expected_switch_step = int(hits[0]) + 1     # xs[i] 是第 i+1 步之后的状态
            rule = SwitchRule(
                kind="threshold", target_system=family,
                target_params=tuple(float(p) for p in params_b),
                dim=0, threshold=float(threshold), direction=direction,
            )
        else:
            raise ValueError(f"unknown switch kind: {kind}")

        env = DynamicalEnv(
            system_name=family, params=params_a, x0=x0,
            dt=sys.default_dt, noise_std=noise_std, seed=noise_seed,
            schedule=[rule], max_steps=max_steps,
        )
        meta = {
            "family": family,
            "params": [float(p) for p in params_a],
            "switch_to_params": [float(p) for p in params_b],
            "x0": [float(v) for v in x0],
            "noise_seed": noise_seed,
            "seed": seed_i,
            "switch_rule": {
                "kind": rule.kind, "at_step": rule.at_step, "dim": rule.dim,
                "threshold": rule.threshold, "direction": rule.direction,
            },
            "expected_switch_step": expected_switch_step,
        }
        return EnvInstance(env=env, meta=meta)