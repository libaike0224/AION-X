"""环境规则切换规则（时间触发 / 阈值触发）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class SwitchRule:
    """一条切换规则。

    kind="time":       到达 at_step 后切换到目标系统；
    kind="threshold":  当 x[dim] 上穿(above)/下穿(below) threshold 时切换。
    切换时保持状态连续（同一状态维空间内直接续推）。
    """
    kind: str                          # "time" | "threshold"
    target_system: str
    target_params: Tuple[float, ...]
    at_step: Optional[int] = None
    dim: Optional[int] = None
    threshold: Optional[float] = None
    direction: str = "above"           # "above" | "below"

    def __post_init__(self):
        if self.kind not in ("time", "threshold"):
            raise ValueError(f"unknown switch kind: {self.kind}")
        if self.kind == "time" and (self.at_step is None or self.at_step <= 0):
            raise ValueError("time switch requires at_step > 0")
        if self.kind == "threshold":
            if self.dim is None or self.threshold is None:
                raise ValueError("threshold switch requires dim and threshold")
            if self.direction not in ("above", "below"):
                raise ValueError("direction must be 'above' or 'below'")