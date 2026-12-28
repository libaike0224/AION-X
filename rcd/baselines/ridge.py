"""RCD-003 starter baselines: ridge AR(L) predictors with budget accounting.

These are same-information linear baselines for the RCD linear AR world
(full observation only). They are baselines, not candidate mechanisms and not
a C1 result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ModelCard:
    name: str
    family: str
    lags: int
    n_features: int
    n_train_rows: int
    n_optimizer_steps: int
    param_count: int
    flops_estimate: float
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class RidgeLagRegressor:
    """One-step predictor y(t+1) = W [y(t),...,y(t-L+1), 1]."""

    def __init__(self, lags: int = 1, ridge: float = 1e-6, name: str | None = None):
        if int(lags) < 1:
            raise ValueError("lags must be >= 1")
        self.lags = int(lags)
        self.ridge = float(ridge)
        self.name = name or f"ridge_lag{self.lags}"
        self.W: np.ndarray | None = None
        self.card: ModelCard | None = None

    @staticmethod
    def _full_obs(episode) -> np.ndarray:
        dims = list(episode.observable["observe_dims"])
        D = int(episode.observable["D"])
        if dims != list(range(D)):
            raise ValueError("RidgeLagRegressor requires full observation (observe_dims == range(D))")
        return np.asarray(episode.observable["observations"], dtype=float)

    def _start(self, min_t: int) -> int:
        return max(int(min_t), self.lags - 1, 2)

    def _design(self, Y: np.ndarray, min_t: int = 0) -> tuple[np.ndarray, np.ndarray]:
        L = self.lags
        start = self._start(min_t)
        X, target = [], []
        for t in range(start, len(Y) - 1):
            row = [Y[t - k] for k in range(L)]
            X.append(np.concatenate(row + [np.ones(1)]))
            target.append(Y[t + 1])
        return np.asarray(X, dtype=float), np.asarray(target, dtype=float)

    def fit(self, episodes, min_t: int = 0) -> "RidgeLagRegressor":
        Xs, Ys = [], []
        for ep in episodes:
            X, Y = self._design(self._full_obs(ep), min_t=min_t)
            Xs.append(X)
            Ys.append(Y)
        X = np.vstack(Xs)
        Y = np.vstack(Ys)
        n_features = X.shape[1]
        D = Y.shape[1]
        n_params = n_features * D
        A = X.T @ X + self.ridge * np.eye(n_features)
        self.W = np.linalg.solve(A, X.T @ Y)
        self.card = ModelCard(
            name=self.name, family="ridge", lags=self.lags, n_features=n_features,
            n_train_rows=int(X.shape[0]), n_optimizer_steps=1, param_count=int(n_params),
            flops_estimate=float(X.shape[0] * n_features * D * 2),
            note="closed-form ridge; full observation",
            extra={"ridge": self.ridge},
        )
        return self

    def predict_episode(self, episode, min_t: int = 0) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("fit first")
        Y = self._full_obs(episode)
        X, _ = self._design(Y, min_t=min_t)
        return X @ self.W

    def mse(self, episodes, min_t: int = 0) -> float:
        total, count = 0.0, 0
        for ep in episodes:
            Y = self._full_obs(ep)
            start = self._start(min_t)
            target = np.asarray([Y[t + 1] for t in range(start, len(Y) - 1)])
            pred = self.predict_episode(ep, min_t=min_t)
            total += float(np.sum((pred - target) ** 2))
            count += int(target.size)
        return total / max(count, 1)
