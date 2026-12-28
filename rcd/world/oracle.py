"""Evaluator-only ground-truth utilities."""
from __future__ import annotations
import numpy as np


def predict_next(states: np.ndarray, coefficients: np.ndarray,
                 intervention_mask: np.ndarray | None = None,
                 intervention_values: np.ndarray | None = None) -> np.ndarray:
    """Predict destination states; optional mask/value applies hard interventions.

    For transitions from states[:-1] to states[1:], pass the destination-aligned
    mask/value arrays [1:]. The mask is evaluator metadata, not learner input.
    """
    states = np.asarray(states, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if states.ndim != 2 or coefficients.ndim != 2:
        raise ValueError("states and coefficients must both be rank-2")
    if coefficients.shape[0] != coefficients.shape[1] or states.shape[1] != coefficients.shape[1]:
        raise ValueError("state width must match square coefficient matrix")
    prediction = states @ coefficients.T
    if intervention_mask is None and intervention_values is None:
        return prediction
    if intervention_mask is None or intervention_values is None:
        raise ValueError("intervention_mask and intervention_values must be supplied together")
    mask = np.asarray(intervention_mask, dtype=bool)
    values = np.asarray(intervention_values, dtype=np.float64)
    if mask.shape != prediction.shape or values.shape != prediction.shape:
        raise ValueError("intervention mask/values must match prediction shape")
    if np.any(mask & ~np.isfinite(values)):
        raise ValueError("intervened values must be finite")
    return np.where(mask, values, prediction)


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.size == 0:
        raise ValueError("prediction and target must have the same non-empty shape")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("prediction and target must be finite")
    return float(np.sqrt(np.mean(np.square(prediction - target))))
