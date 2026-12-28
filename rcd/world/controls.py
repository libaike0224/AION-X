"""Negative/positive controls for the RCD linear AR generator."""
from __future__ import annotations

import numpy as np

from rcd.world.contracts import EpisodeSpec
from rcd.world.linear_ar import LinearARWorld, make_episode, make_world


def _edges(A1: np.ndarray, A2: np.ndarray):
    edges = []
    for i, j in zip(*np.nonzero(np.abs(A1) > 1e-12)):
        edges.append((int(j), int(i), 1))
    for i, j in zip(*np.nonzero(np.abs(A2) > 1e-12)):
        edges.append((int(j), int(i), 2))
    return edges


def reaches(A1: np.ndarray, A2: np.ndarray, source: int, target: int,
            max_steps: int = 4) -> bool:
    """Whether source can influence target within max_steps lag steps."""
    edges = _edges(A1, A2)
    frontier = {(int(source), 0)}
    seen = set()
    while frontier:
        node, depth = frontier.pop()
        if node == target:
            return True
        if (node, depth) in seen or depth >= max_steps:
            continue
        seen.add((node, depth))
        for s, t, lag in edges:
            if s == node:
                frontier.add((t, depth + lag))
    return False


def expected_trajectory(world: LinearARWorld, x_prev: np.ndarray,
                        x_cur: np.ndarray, steps: int):
    xs = [np.asarray(x_prev, float).copy(), np.asarray(x_cur, float).copy()]
    for _ in range(steps):
        xs.append(world.A1 @ xs[-1] + world.A2 @ xs[-2])
    return xs


def irrelevant_intervention_effect(world: LinearARWorld, episode, node: int,
                                   target: int, delta: float = 1.0,
                                   steps: int = 3) -> float:
    """Max absolute effect on target when node is perturbed at t=L-1."""
    X = episode.oracle["true_states"]
    t0 = max(1, X.shape[0] // 2)
    base = expected_trajectory(world, X[t0 - 1], X[t0], steps)
    perturbed_cur = X[t0].copy()
    perturbed_cur[int(node)] += float(delta)
    alt = expected_trajectory(world, X[t0 - 1], perturbed_cur, steps)
    return float(max(abs(alt[k][target] - base[k][target]) for k in range(2, len(base))))


def irrelevant_pair(world: LinearARWorld, max_steps: int = 3):
    for target in range(world.D):
        for node in range(world.D):
            if node != target and not reaches(world.A1, world.A2, node, target, max_steps):
                return node, target
    raise ValueError("no non-ancestor pair found")


def zero_mechanism_world(world: LinearARWorld) -> LinearARWorld:
    return LinearARWorld(A1=np.zeros_like(world.A1), A2=np.zeros_like(world.A2),
                         B=np.zeros_like(world.B), sigma=0.0, radius=0.0,
                         mechanism="zero", split=world.split, D=world.D,
                         lags=world.lags, observe_dims=world.observe_dims)


def passive_true_model_mse(episode, shuffle_seed: int | None = None) -> float:
    """True-model one-step MSE on observed dims; optional time-shuffled targets."""
    X = np.asarray(episode.oracle["true_states"], dtype=float)
    A1, A2 = episode.oracle["A1"], episode.oracle["A2"]
    Y = np.asarray(episode.observable["observations"], dtype=float)
    dims = list(episode.observable["observe_dims"])
    preds, targets = [], []
    for t in range(1, len(X) - 1):
        preds.append((A1 @ X[t] + A2 @ X[t - 1])[dims])
        targets.append(Y[t + 1])
    preds = np.asarray(preds)
    targets = np.asarray(targets)
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        targets = targets[rng.permutation(len(targets))]
    return float(np.mean((preds - targets) ** 2))


def positive_delay_control() -> dict:
    """Known lag-2 mechanism: intervention at node 0 should affect node 2 (ar2)."""
    spec = EpisodeSpec(split="train", mechanism="ar2", episode_index=0)
    world = make_world(spec)
    ep = make_episode("train", "ar2", 0)
    # In ar2 topology: A2[(i+2)%D, i] is nonzero, so node 0 enters node 2 at lag 2.
    return {"lag2_edge_0_to_2": bool(abs(world.A2[2, 0]) > 1e-9),
            "edge_0_to_2_value": float(world.A2[2, 0]),
            "mechanism": ep.oracle["mechanism"]}
