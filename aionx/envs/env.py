"""环境交互层（Environment）：产生真实经验。

对外（学习器）只暴露：reset() / step(action) -> Observation。
审计接口（audit_trace / events / active_params / hidden_state）只允许独立评价层 B 读取。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .integrators import rk4_step
from .switching import SwitchRule
from .systems import SYSTEMS


@dataclass(frozen=True)
class Observation:
    """学习器唯一能看到的观测（只含被观测维度 + 噪声）。"""
    t: float
    step: int
    y: np.ndarray
    observed_dims: Tuple[int, ...]


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    terminated: bool = False


class DynamicalEnv:
    def __init__(
        self,
        system_name: str,
        params,
        x0,
        dt: Optional[float] = None,
        noise_std: float = 0.0,
        observe_dims=None,
        seed: int = 0,
        schedule: Optional[List[SwitchRule]] = None,
        max_steps: Optional[int] = None,
    ):
        if system_name not in SYSTEMS:
            raise KeyError(f"unknown system: {system_name}")
        sys = SYSTEMS[system_name]
        self._initial_name = system_name
        self._initial_params = np.asarray(params, dtype=float).copy()
        if self._initial_params.shape != (len(sys.param_names),):
            raise ValueError(f"{system_name} expects {len(sys.param_names)} params")
        self._x0 = np.asarray(x0, dtype=float).copy()
        if self._x0.shape != (sys.state_dim,):
            raise ValueError(f"{system_name} expects state_dim={sys.state_dim}")
        self._dt = float(sys.default_dt if dt is None else dt)
        if self._dt <= 0:
            raise ValueError("dt must be positive")
        self._noise_std = float(noise_std)
        self._observe_dims = tuple(
            observe_dims if observe_dims is not None else sys.default_observed_dims
        )
        for d in self._observe_dims:
            if not (0 <= int(d) < sys.state_dim):
                raise ValueError(f"observed dim {d} out of range")
        self._initial_seed = int(seed)
        self._max_steps = max_steps
        self._schedule: List[SwitchRule] = list(schedule or [])
        for rule in self._schedule:
            if rule.target_system not in SYSTEMS:
                raise KeyError(f"unknown switch target: {rule.target_system}")
            if SYSTEMS[rule.target_system].state_dim != sys.state_dim:
                raise ValueError(
                    "切换目标的状态维数必须与环境一致："
                    f"{rule.target_system}={SYSTEMS[rule.target_system].state_dim} != {sys.state_dim}"
                )
            if rule.kind == "threshold" and not (0 <= int(rule.dim) < sys.state_dim):
                raise ValueError(f"threshold dim {rule.dim} out of range")
            tp = np.asarray(rule.target_params, dtype=float)
            if tp.shape != (len(SYSTEMS[rule.target_system].param_names),):
                raise ValueError("target_params length mismatch")
        self.reset()

    # ------------------------------------------------------------------ 公共接口
    def reset(self) -> Observation:
        self._x = self._x0.copy()
        self._step = 0
        self._t = 0.0
        self._active_name = self._initial_name
        self._active_params = self._initial_params.copy()
        self._rng = np.random.default_rng(self._initial_seed)
        self._events: List[Dict[str, Any]] = []
        self._action_log: List[Dict[str, Any]] = []
        self._trace: List[Dict[str, Any]] = []
        self._fired = [False] * len(self._schedule)
        obs = self._observe()
        self._trace.append(
            {"step": 0, "t": 0.0, "x": self._x.copy(), "active": self._active_name}
        )
        return obs

    def step(self, action: Optional[Dict[str, Any]] = None) -> StepResult:
        action = {} if action is None else dict(action)
        unknown = set(action) - {"u", "do"}
        if unknown:
            raise ValueError(f"unknown action keys: {sorted(unknown)}")
        u = 0.0
        if "u" in action:
            arr = np.asarray(action["u"], dtype=float).reshape(-1)
            if arr.size != 1:
                raise ValueError("control u must be scalar")
            u = float(arr[0])

        sys = SYSTEMS[self._active_name]
        x_next = rk4_step(sys.drift, self._x, self._active_params, u, sys.control_matrix, self._dt)

        do = action.get("do")
        if do:
            if not isinstance(do, dict):
                raise ValueError("do must be a dict {dim: value}")
            for dim, val in do.items():
                dim_i = int(dim)
                if not (0 <= dim_i < sys.state_dim):
                    raise ValueError(f"do dim {dim_i} out of range")
                x_next[dim_i] = float(val)

        self._x = x_next
        self._step += 1
        self._t = self._step * self._dt

        if action:
            self._action_log.append(
                {"step": self._step, "u": u, "do": dict(do) if do else None}
            )

        self._check_switches()
        obs = self._observe()
        self._trace.append(
            {"step": self._step, "t": self._t, "x": self._x.copy(), "active": self._active_name}
        )
        terminated = bool(self._max_steps is not None and self._step >= self._max_steps)
        return StepResult(observation=obs, terminated=terminated)

    def public_spec(self) -> Dict[str, Any]:
        """学习器可以知道的环境规格（不包含任何隐藏参数）。"""
        sys = SYSTEMS[self._initial_name]
        return {
            "state_dim": int(sys.state_dim),
            "observation_dim": len(self._observe_dims),
            "observed_dims": list(self._observe_dims),
            "dt": self._dt,
            "action_dim": 1,
            "control_enabled": True,
            "integrator": "rk4",
            "noise_std": self._noise_std,
            "max_steps": self._max_steps,
        }

    # ------------------------------------------------------- 独立评价层 B 专用审计接口
    @property
    def events(self) -> List[Dict[str, Any]]:
        return [dict(e) for e in self._events]

    @property
    def action_log(self) -> List[Dict[str, Any]]:
        return [dict(a) for a in self._action_log]

    @property
    def active_system_name(self) -> str:
        return self._active_name

    @property
    def active_params(self) -> np.ndarray:
        return self._active_params.copy()

    @property
    def hidden_state(self) -> np.ndarray:
        return self._x.copy()

    def audit_trace(self) -> List[Dict[str, Any]]:
        return [
            {"step": tr["step"], "t": tr["t"], "x": tr["x"].copy(), "active": tr["active"]}
            for tr in self._trace
        ]

    # ------------------------------------------------------------------ 内部实现
    def _observe(self) -> Observation:
        idx = list(self._observe_dims)
        y = self._x[idx].astype(float).copy()
        if self._noise_std > 0:
            y = y + self._rng.normal(0.0, self._noise_std, size=y.shape)
        return Observation(t=float(self._t), step=int(self._step), y=y,
                           observed_dims=self._observe_dims)

    def _check_switches(self) -> None:
        for i, rule in enumerate(self._schedule):
            if self._fired[i]:
                continue
            fire = False
            if rule.kind == "time":
                fire = self._step >= int(rule.at_step)
            elif rule.kind == "threshold":
                val = float(self._x[int(rule.dim)])
                if rule.direction == "above":
                    fire = val > float(rule.threshold)
                else:
                    fire = val < float(rule.threshold)
            if fire:
                self._fired[i] = True
                prev_name = self._active_name
                self._active_name = rule.target_system
                self._active_params = np.asarray(rule.target_params, dtype=float).copy()
                self._events.append({
                    "step": int(self._step),
                    "type": "switch",
                    "from": prev_name,
                    "to": rule.target_system,
                    "trigger": rule.kind,
                    "to_params": [float(v) for v in rule.target_params],
                })