"""Ground-truth oracle utilities for validating synthetic-world fixtures."""
from __future__ import annotations

import numpy as np


def predict_next(states: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Predict x[t+1] from x[t] for a non-intervened linear transition."""
    states = np.asarray(states, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if states.ndim != 2 or coefficients.ndim != 2:
        raise ValueError("states and coefficients must both be rank-2")
    if coefficients.shape[0] != coefficients.shape[1] or states.shape[1] != coefficients.shape[1]:
        raise ValueError("state width must match square coefficient matrix")
    return states @ coefficients.T


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.size == 0:
        raise ValueError("prediction and target must have the same non-empty shape")
    return float(np.sqrt(np.mean(np.square(prediction - target))))
