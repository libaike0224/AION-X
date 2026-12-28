"""RCD generator manifest / leakage audit helpers (RCD-005 skeleton)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from rcd.world.contracts import FORBIDDEN_OBSERVABLE_FIELDS, validate_observable
from rcd.world.linear_ar import (BASE_SEED, DEFAULT_D, GENERATOR_VERSION, LAGS,
                                 PARAM_REGIONS, make_episode)


def config_manifest() -> dict[str, Any]:
    payload = {
        "generator_version": GENERATOR_VERSION,
        "D": DEFAULT_D,
        "lags": LAGS,
        "base_seed": BASE_SEED,
        "param_regions": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                              for kk, vv in v.items()} for k, v in PARAM_REGIONS.items()},
        "forbidden_observable_fields": list(FORBIDDEN_OBSERVABLE_FIELDS),
        "streams": ["params", "init", "process", "observation", "intervention", "noise_probe"],
        "seed_scheme": "(base_seed, split_code, mechanism_code, episode_index) -> SeedSequence",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out = dict(payload)
    out["config_sha256"] = hashlib.sha256(raw).hexdigest()
    return out


def probe_manifest() -> dict[str, Any]:
    ep = make_episode("train", "ar1", 0)
    validate_observable(ep.observable)
    raw = json.dumps(ep.observable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "probe": "train/ar1/0",
        "observable_sha256": hashlib.sha256(raw).hexdigest(),
        "observable_keys": sorted(ep.observable.keys()),
        "oracle_keys": sorted(ep.oracle.keys()),
        "leak_free": not (set(ep.observable) & set(FORBIDDEN_OBSERVABLE_FIELDS)),
    }
