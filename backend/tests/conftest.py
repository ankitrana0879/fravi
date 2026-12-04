"""Pytest session setup: ensure backend and repo root are importable."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parents[1])
_ROOT_DIR = str(Path(__file__).resolve().parents[2])
for _p in (_BACKEND_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
