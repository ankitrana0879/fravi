"""Safe cleanup migration script to drop removed auth, credit, and billing tables."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

TABLES_TO_DROP = (
    "credit_transactions",
    "credit_balance",
    "purchases",
    "job_owners",
    "guest_sessions",
    "rate_limits",
    "users",
)


def drop_removed_tables(db_path: Path) -> list[str]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    dropped: list[str] = []
    try:
        for table in TABLES_TO_DROP:
            conn.execute(f"DROP TABLE IF EXISTS {table};")
            dropped.append(table)
        conn.commit()
        return dropped
    finally:
        conn.close()


if __name__ == "__main__":
    storage_dir = Path(os.environ.get("FRAVI_STORAGE_DIR", "./storage")).resolve()
    target = Path(os.environ.get("FRAVI_DB_PATH", str(storage_dir / "fravi.db"))).resolve()
    removed = drop_removed_tables(target)
    print(f"Cleaned {target}: dropped {removed}")
