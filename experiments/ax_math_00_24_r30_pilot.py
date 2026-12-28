#!/usr/bin/env python3
"""Compatibility launcher; implementation lives in ax_math_00_24_r30_pilot_v2.py.

R32 revision: old integer-offset MC seed scheme was removed (collision found by GPT R32).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ax_math_00_24_r30_pilot_v2 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
