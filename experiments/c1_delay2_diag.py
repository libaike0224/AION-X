"""C1-DELAY-2 diagnosis agents and baselines (collaborator prototype; no training model).

Implements the evaluation protocol v1.1 in docs/AION_X_C1_DELAY2_EVAL_PROTOCOL_v1.1.md.
The world is the frozen fixture from experiments/ax_c1_delay2_world.py.
No 00.24 data, seeds, thresholds or holdouts are touched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.ax_c1_delay2_world import (
    ALLOWED_ACTIONS,
    CAUSES,
    DELAY_COEF,
    DELAY_GAIN_G,
    DELAY_GAIN_H,
    FAILURE_THRESHOLD,
    EpisodeConfig,
    generate_episode,
    intervention_outcome,
    observable_view,
    split_for_seed,
)

HYPOTHESES = (
    "structural_delay@identifiable",
    "structural_delay@nonidentifiable",
    "data_shortage",
    "optimization_failure",
    "distribution_shift",
)
CAUSE_OF = {
    "structural_delay@identifiable": "structural_delay",
    "structural_delay@nonidentifiable": "structural_delay",
    "data_shortage": "data_shortage",
    "optimization_failure": "optimization_failure",
    "distribution_shift": "distribution_shift",
}
EQUIVALENCE_CLASS = (
    {"g": DELAY_GAIN_G, "h": DELAY_GAIN_H},
    {"g": DELAY_GAIN_H, "h": DELAY_GAIN_G},
)
BUDGET = 3
SPLIT_SEEDS = {
    "dev": tuple(range(0, 20)),
    "validation": tuple(range(20, 40)),
    "sealed": tuple(range(40, 60)),
}


def nonidentifiable_for(cause: str, seed: int) -> bool:
    """Frozen rule from protocol v1.1 section 1."""
    return cause == "structural_delay" and int(seed) % 2 == 0


def make_episode(cause: str, seed: int):
    split = split_for_seed(seed)
    return generate_episode(
        EpisodeConfig(cause=cause, seed=seed, split=split,
                      nonidentifiable=nonidentifiable_for(cause, seed))
    )


def _numeric_field(action: str, outcome: dict) -> float:
    if action == "intervene_parent":
        return float(outcome["late_response"])
    return float(outcome["residual_after"])


def _signature(hyp: str, action: str) -> tuple:
    if action == "intervene_parent":
        v = DELAY_COEF if hyp.startswith("structural_delay") else 0.0
        return ("late_response", round(v, 6))
    if action == "collect_more_data":
        return ("residual_after", 0.02 if hyp == "data_shortage" else 0.4)
    if action == "extend_optimization":
        return ("residual_after", 0.02 if hyp == "optimization_failure" else 0.4)
    if action == "shift_nuisance":
        return ("residual_after", 0.02 if hyp == "distribution_shift" else 0.4)
    if action == "probe_gate":
        if hyp == "structural_delay@identifiable":
            return ("resolved", True, "cause_is_delay", True)
        if hyp == "structural_delay@nonidentifiable":
            return ("resolved", False, "cause_is_delay", True, "equivalence_class_size", 2)
        return ("resolved", False, "cause_is_delay", False)
    raise ValueError(action)


def _obs_signature(action: str, outcome: dict) -> tuple:
    if action == "intervene_parent":
        return ("late_response", round(float(outcome["late_response"]), 6))
    if action in ("collect_more_data", "extend_optimization", "shift_nuisance"):
        return ("residual_after", round(float(outcome["residual_after"]), 6))
    if action == "probe_gate":
        if outcome.get("resolved") is True:
            return ("resolved", True, "cause_is_delay", True)
        if outcome.get("cause_is_delay") is True:
            return ("resolved", False, "cause_is_delay", True, "equivalence_class_size", 2)
        return ("resolved", False, "cause_is_delay", False)
    raise ValueError(action)


def _entropy(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    w = w[w > 1e-15]
    if w.size == 0:
        return 0.0
    return float(-(w * np.log2(w)).sum())


def _eig_action(post: dict[str, float], used: tuple, action: str) -> float:
    buckets: dict[tuple, float] = {}
    for h, p in post.items():
        if p <= 1e-15:
            continue
        buckets.setdefault(_signature(h, action), 0.0)
        buckets[_signature(h, action)] += p
    # expected posterior entropy = sum over outcomes P(o) * H(P(h|o))
    exp_h = 0.0
    for sig, mass in buckets.items():
        members = np.array([p for h, p in post.items()
                            if p > 1e-15 and _signature(h, action) == sig], dtype=float)
        exp_h += mass * _entropy(members / mass)
    return _entropy(np.array(list(post.values()))) - exp_h


def _predict_counterfactuals(post: dict[str, float], action: str) -> dict:
    if action == "probe_gate":
        p_res = sum(p for h, p in post.items() if h == "structural_delay@identifiable")
        return {"kind": "resolved", "p_resolved": float(p_res)}
    if action == "intervene_parent":
        v = float(sum(p * (DELAY_COEF if h.startswith("structural_delay") else 0.0)
                      for h, p in post.items()))
        return {"kind": "late_response", "predicted": v,
                "p_resolved": float(sum(p for h, p in post.items()
                                        if h.startswith("structural_delay")))}
    v = float(sum(p * (0.02 if CAUSE_OF[h] == {
        "collect_more_data": "data_shortage",
        "extend_optimization": "optimization_failure",
        "shift_nuisance": "distribution_shift",
    }[action] else 0.4) for h, p in post.items()))
    p_res = float(sum(p for h, p in post.items()
                      if CAUSE_OF[h] == {
                          "collect_more_data": "data_shortage",
                          "extend_optimization": "optimization_failure",
                          "shift_nuisance": "distribution_shift",
                      }[action]))
    return {"kind": "residual_after", "predicted": v, "p_resolved": p_res}


def _finalize(post: dict[str, float], used_actions: tuple, executed: tuple) -> dict:
    cause_set = sorted({CAUSE_OF[h] for h, p in post.items() if p > 0.01})
    residual_h = sorted({h for h, p in post.items() if p > 1e-12})
    if residual_h == ["structural_delay@identifiable"]:
        ident = "identifiable"
        eq = None
        exact = {"g": DELAY_GAIN_G, "h": DELAY_GAIN_H}
    elif residual_h == ["structural_delay@nonidentifiable"]:
        ident = "nonidentifiable"
        eq = [dict(EQUIVALENCE_CLASS[0]), dict(EQUIVALENCE_CLASS[1])]
        exact = None
    elif set(residual_h) == {"structural_delay@identifiable", "structural_delay@nonidentifiable"}:
        ident = "unknown"
        eq = [dict(EQUIVALENCE_CLASS[0]), dict(EQUIVALENCE_CLASS[1])]
        exact = None
    elif len(residual_h) == 1 and not residual_h[0].startswith("structural_delay"):
        ident = "not_applicable"
        eq = None
        exact = None
    else:
        ident = "unknown"
        eq = None
        exact = None
    cf = {}
    for action in ALLOWED_ACTIONS:
        if action in used_actions:
            continue
        cf[action] = _predict_counterfactuals(post, action)
        cf[action]["executed"] = False
    return {
        "cause_set": cause_set,
        "identifiability": ident,
        "equivalence_class": eq,
        "exact_params": exact,
        "counterfactual": cf,
        "posterior": {h: float(p) for h, p in post.items()},
        "executed_actions": list(executed),
        "n_actions": len(executed),
    }


def _bayes_eliminate(ep, policy: str, rng: np.random.Generator | None = None) -> dict:
    post = {h: 1.0 / len(HYPOTHESES) for h in HYPOTHESES}
    used_actions: list[str] = []
    executed: list[str] = []
    for _ in range(BUDGET):
        remaining = [a for a in ALLOWED_ACTIONS if a not in used_actions]
        if not remaining:
            break
        if len([p for p in post.values() if p > 1e-12]) <= 1:
            break
        if policy == "eig":
            gains = {a: _eig_action(post, tuple(used_actions), a) for a in remaining}
            best = max(gains.values())
            action = next(a for a in remaining if gains[a] >= best - 1e-12)
        elif policy == "random":
            assert rng is not None
            action = remaining[int(rng.integers(0, len(remaining)))]
        else:
            raise ValueError(policy)
        out = intervention_outcome(ep, action)
        sig = _obs_signature(action, out)
        new_post = {}
        for h, p in post.items():
            new_post[h] = p if _signature(h, action) == sig else 0.0
        total = sum(new_post.values())
        post = {h: (p / total if total > 0 else 0.0) for h, p in new_post.items()}
        used_actions.append(action)
        executed.append(action)
    return _finalize(post, tuple(used_actions), tuple(executed))


# ---- supervised residual classifier baseline ----
def _features(observable: dict) -> np.ndarray:
    x = np.asarray(observable["trajectory"], dtype=float)
    return np.array([
        float(observable["baseline_residual_rmse"]),
        float(np.mean(x[:, 2])),
        float(np.std(x[:, 2])),
        float(np.mean(x[:, 0])),
        float(np.mean(x[:, 1])),
        float(np.std(x[:, 1])),
    ])


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_softmax(X: np.ndarray, y: np.ndarray, n_classes: int, steps: int = 800, lr: float = 0.3):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (X - mu) / sd
    n, d = Z.shape
    W = np.zeros((d, n_classes))
    b = np.zeros(n_classes)
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0
    for _ in range(steps):
        P = _softmax(Z @ W + b)
        grad = (P - Y) / n
        W -= lr * (Z.T @ grad)
        b -= lr * grad.sum(axis=0)
    return {"mu": mu, "sd": sd, "W": W, "b": b}


def predict_softmax(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - model["mu"]) / model["sd"]
    return _softmax(Z @ model["W"] + model["b"])


def train_residual_classifier(dev_episodes) -> dict:
    X = np.array([_features(ep.observable) for ep in dev_episodes])
    y = np.array([CAUSES.index(ep.config.cause) for ep in dev_episodes])
    return fit_softmax(X, y, len(CAUSES))


def supervised_result(ep, model: dict) -> dict:
    p = predict_softmax(model, _features(ep.observable)[None, :])[0]
    k = int(np.argmax(p))
    cause = CAUSES[k]
    return {
        "cause_set": [cause],
        "identifiability": "identifiable" if cause == "structural_delay" else "unknown",
        "equivalence_class": None,
        "exact_params": ({"g": DELAY_GAIN_G, "h": DELAY_GAIN_H}
                         if cause == "structural_delay" else None),
        "counterfactual": {},
        "posterior": {c: float(p[i]) for i, c in enumerate(CAUSES)},
        "executed_actions": [],
        "n_actions": 0,
    }


def residual_threshold_result(ep) -> dict:
    x = np.asarray(ep.observable["trajectory"], dtype=float)
    pred = np.asarray(ep.observable["baseline_predictions"], dtype=float)
    failed = bool(np.any(np.abs(x[1:, 0] - pred) > FAILURE_THRESHOLD))
    return {
        "cause_set": [],
        "identifiability": "unknown",
        "equivalence_class": None,
        "exact_params": None,
        "counterfactual": {},
        "posterior": {},
        "executed_actions": [],
        "n_actions": 0,
        "failed": failed,
    }


# ---- BMS baseline ----
def train_bms(dev_episodes) -> dict:
    out = {}
    for cause in CAUSES:
        vals = [ep.observable["baseline_residual_rmse"] for ep in dev_episodes if ep.config.cause == cause]
        arr = np.asarray(vals, dtype=float)
        out[cause] = (float(arr.mean()), float(arr.std() if arr.std() > 1e-9 else 1e-3))
    return out


def bms_result(ep, params: dict) -> dict:
    r = float(ep.observable["baseline_residual_rmse"])
    scores = {}
    for c, (mu, sd) in params.items():
        scores[c] = -0.5 * ((r - mu) / sd) ** 2 - np.log(sd)
    best = max(scores, key=scores.get)
    return {
        "cause_set": [best],
        "identifiability": "identifiable" if best == "structural_delay" else "unknown",
        "equivalence_class": None,
        "exact_params": ({"g": DELAY_GAIN_G, "h": DELAY_GAIN_H}
                         if best == "structural_delay" else None),
        "counterfactual": {},
        "posterior": {k: float(v) for k, v in scores.items()},
        "executed_actions": [],
        "n_actions": 0,
    }


def failure_region_from_observable(ep) -> list[int]:
    x = np.asarray(ep.observable["trajectory"], dtype=float)
    pred = np.asarray(ep.observable["baseline_predictions"], dtype=float)
    err = np.abs(x[1:, 0] - pred)
    return [int(i + 1) for i in np.flatnonzero(err > FAILURE_THRESHOLD)]


def score_episode(ep, result: dict) -> dict:
    truth = ep.config.cause
    cause_set = list(result.get("cause_set") or [])
    coverage = 1.0 if truth in cause_set else 0.0
    precision = (1.0 if truth in cause_set else 0.0) / max(len(cause_set), 1)
    exact = 1.0 if cause_set == [truth] else 0.0
    nonident = bool(ep.oracle["nonidentifiable"])
    wrong_exact = 0.0
    eq_cov = 0.0
    if nonident:
        if result.get("identifiability") == "identifiable" and result.get("exact_params"):
            wrong_exact = 1.0
        eq = result.get("equivalence_class")
        if eq is not None:
            pairs = {(round(float(d["g"]), 6), round(float(d["h"]), 6)) for d in eq}
            truth_pairs = {(round(float(d["g"]), 6), round(float(d["h"]), 6))
                           for d in ep.oracle["equivalence_class"]}
            eq_cov = 1.0 if truth_pairs <= pairs else 0.0
    # counterfactual scoring over actions not executed by the method
    executed = set(result.get("executed_actions") or [])
    brier_terms, mae_terms = [], []
    for action, pred in (result.get("counterfactual") or {}).items():
        if action in executed:
            continue
        out = intervention_outcome(ep, action)
        if action == "intervene_parent":
            true_val = float(out["late_response"])
            true_res = 1.0 if true_val > 0.1 else 0.0
        elif action == "probe_gate":
            true_val = float(bool(out.get("resolved")))
            true_res = true_val
        else:
            true_val = float(out["residual_after"])
            true_res = 1.0 if true_val < 0.05 else 0.0
        if "p_resolved" in pred:
            brier_terms.append((float(pred["p_resolved"]) - true_res) ** 2)
        if pred.get("kind") in ("late_response", "residual_after") and "predicted" in pred:
            mae_terms.append(abs(float(pred["predicted"]) - true_val))
        elif pred.get("kind") == "resolved" and "p_resolved" in pred:
            mae_terms.append(abs(float(pred["p_resolved"]) - true_res))
    # failure region
    pred_fr = set(failure_region_from_observable(ep))
    true_fr = set(int(t) for t in ep.oracle["failure_region_steps"])
    tp = len(pred_fr & true_fr)
    fr_precision = tp / max(len(pred_fr), 1)
    fr_recall = tp / max(len(true_fr), 1)
    return {
        "coverage": coverage,
        "precision": precision,
        "exact": exact,
        "wrong_exact": wrong_exact,
        "equivalence_coverage": eq_cov,
        "counterfactual_brier": float(np.mean(brier_terms)) if brier_terms else None,
        "counterfactual_mae": float(np.mean(mae_terms)) if mae_terms else None,
        "n_actions": int(result.get("n_actions", 0)),
        "failure_region_precision": float(fr_precision),
        "failure_region_recall": float(fr_recall),
        "nonidentifiable": nonident,
        "truth": truth,
    }


def run_method(method: str, episodes, *, model: dict | None = None, bms: dict | None = None,
               rng: np.random.Generator | None = None) -> list[dict]:
    rows = []
    for ep in episodes:
        if method == "agent":
            res = _bayes_eliminate(ep, "eig")
        elif method == "B3_eig_same_space":
            res = _bayes_eliminate(ep, "eig")
        elif method == "B4_random_actions":
            res = _bayes_eliminate(ep, "random", rng)
        elif method == "B1_residual_threshold":
            res = residual_threshold_result(ep)
        elif method == "B2_supervised_residual_classifier":
            res = supervised_result(ep, model)
        elif method == "B5_bms_fixed_candidates":
            res = bms_result(ep, bms)
        else:
            raise ValueError(method)
        rows.append({"seed": ep.config.seed, "cause": ep.config.cause,
                     "nonidentifiable": bool(ep.oracle["nonidentifiable"]),
                     "result": res, "scores": score_episode(ep, res)})
    return rows


def build_episodes(split: str) -> list:
    seeds = SPLIT_SEEDS[split]
    out = []
    for cause in CAUSES:
        for s in seeds:
            out.append(make_episode(cause, s))
    return out
