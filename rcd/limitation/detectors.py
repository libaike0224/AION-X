"""RCD-004 starter: simple residual-threshold detector baseline (no cause attribution)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ResidualThresholdDetector:
    quantile: float = 0.95
    threshold: float | None = None

    def fit(self, residuals) -> "ResidualThresholdDetector":
        r = np.asarray(list(residuals), dtype=float)
        if r.size == 0:
            raise ValueError("empty residuals")
        self.threshold = float(np.quantile(r, self.quantile))
        return self

    def score(self, residual: float) -> bool:
        if self.threshold is None:
            raise RuntimeError("fit first")
        return bool(float(residual) > self.threshold)
