"""Pytest session setup: isolate billing DB and allow legacy tests without auth headers."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parents[1])
_ROOT_DIR = str(Path(__file__).resolve().parents[2])
for _p in (_BACKEND_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.fixture(autouse=True, scope="session")
def _setup_test_billing_env():
    tmp_db = Path(tempfile.gettempdir()) / "fravi_pytest_billing.db"
    if tmp_db.exists():
        tmp_db.unlink()
    os.environ["FRAVI_DB_PATH"] = str(tmp_db)
    os.environ.setdefault("FRAVI_TEST_DEFAULT_GUEST", "1")
    os.environ.setdefault("FRAVI_DEV_MODE", "1")
    yield
