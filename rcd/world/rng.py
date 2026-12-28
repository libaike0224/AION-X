"""RCD random-stream management (independent, named, replayable streams).

Every stream is derived from a SeedSequence over
(base_seed, split_code, mechanism_code, episode_index, stream_code)
so that init/process/observation/intervention/parameter streams never share a
BitGenerator, and replay is exact for the same configuration.
"""
from __future__ import annotations

import numpy as np

STREAM_NAMES = ("params", "init", "process", "observation", "intervention", "noise_probe")
SPLIT_CODE = {"train": 1, "validation": 2, "test": 3}
MECHANISM_CODE = {"ar1": 11, "ar2": 12, "ar2_novel": 13}


def episode_seed_sequence(base_seed: int, split: str, mechanism: str,
                          episode_index: int) -> np.random.SeedSequence:
    entropy = [
        int(base_seed),
        int(SPLIT_CODE.get(split, 99)),
        int(MECHANISM_CODE.get(mechanism, 99)),
        int(episode_index),
    ]
    return np.random.SeedSequence(entropy)


class Streams:
    """Named streams for one episode; each has an independent Generator."""

    def __init__(self, base_seed: int, split: str, mechanism: str, episode_index: int):
        self.seed_sequence = episode_seed_sequence(base_seed, split, mechanism, episode_index)
        self._children = self.seed_sequence.spawn(len(STREAM_NAMES))
        self._by_name = {name: child for name, child in zip(STREAM_NAMES, self._children)}
        self._generators: dict[str, np.random.Generator] = {}

    def rng(self, name: str) -> np.random.Generator:
        if name not in self._by_name:
            raise KeyError(f"unknown stream: {name}")
        if name not in self._generators:
            self._generators[name] = np.random.default_rng(self._by_name[name])
        return self._generators[name]

    def spawn(self, name: str) -> np.random.Generator:
        return self.rng(name)


def stream_fingerprints(base_seed: int, split: str, mechanism: str,
                        episode_index: int) -> dict[str, str]:
    """Stable fingerprints of the first draw of each stream (for audit/debug)."""
    import hashlib

    out = {}
    streams = Streams(base_seed, split, mechanism, episode_index)
    for name in STREAM_NAMES:
        rng = streams.rng(name)
        first = rng.normal(size=4).astype(np.float64).tobytes()
        out[name] = hashlib.sha256(first).hexdigest()[:16]
    return out
