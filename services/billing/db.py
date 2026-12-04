"""SQLite ACID persistence for users, credits, transactions, purchases, guests, and rate limits."""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .pricing import GUEST_FREE_VIDEOS, SIGNUP_FREE_CREDITS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> Path:
    env_path = os.environ.get("FRAVI_DB_PATH")
    if env_path:
        return Path(env_path).resolve()
    storage_dir = Path(os.environ.get("FRAVI_STORAGE_DIR", "./storage")).resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    return storage_dir / "fravi.db"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def _tx(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        yield conn
        conn.execute("COMMIT;")
    except Exception:
        try:
            conn.execute("ROLLBACK;")
        except Exception:
            pass
        raise
    finally:
        conn.close()


def init_billing_db(db_path: Path | None = None) -> None:
    """Create billing, auth, and rate-limit tables if they do not exist."""
    conn = _connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                display_name TEXT,
                avatar_url TEXT,
                auth_provider TEXT NOT NULL DEFAULT 'magic_link',
                plan_tier TEXT NOT NULL DEFAULT 'free',
                stripe_customer_id TEXT,
                subscription_id TEXT,
                subscription_status TEXT DEFAULT 'inactive',
                created_at TEXT NOT NULL,
                deleted_at TEXT
            );

            CREATE TABLE IF NOT EXISTS credit_balance (
                user_id TEXT PRIMARY KEY,
                balance INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS credit_transactions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                amount INTEGER NOT NULL,
                reason TEXT NOT NULL,
                job_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS purchases (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                provider_event_id TEXT UNIQUE NOT NULL,
                plan_id TEXT NOT NULL,
                credits_added INTEGER NOT NULL,
                amount_cents INTEGER NOT NULL,
                currency TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS guest_sessions (
                guest_id TEXT PRIMARY KEY,
                free_videos_used INTEGER NOT NULL DEFAULT 0,
                last_job_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS job_owners (
                job_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                is_guest INTEGER NOT NULL,
                credit_cost INTEGER NOT NULL DEFAULT 0,
                credit_status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rate_limits (
                key TEXT PRIMARY KEY,
                count INTEGER NOT NULL,
                window_start INTEGER NOT NULL
            );
            """
        )
    finally:
        conn.close()


def check_rate_limit(
    key: str,
    *,
    max_requests: int,
    window_seconds: int = 3600,
    db_path: Path | None = None,
) -> bool:
    """Return True if under rate limit, False if rate limit exceeded."""
    init_billing_db(db_path)
    now = int(time.time())
    with _tx(db_path) as conn:
        row = conn.execute(
            "SELECT count, window_start FROM rate_limits WHERE key = ?", (key,)
        ).fetchone()
        if row is None or (now - int(row["window_start"])) >= window_seconds:
            conn.execute(
                "INSERT OR REPLACE INTO rate_limits (key, count, window_start) VALUES (?, ?, ?)",
                (key, 1, now),
            )
            return True
        next_count = int(row["count"]) + 1
        if next_count > max_requests:
            return False
        conn.execute(
            "UPDATE rate_limits SET count = ? WHERE key = ?",
            (next_count, key),
        )
        return True


def upsert_user_and_grant_signup_credits(
    *,
    user_id: str | None,
    email: str,
    display_name: str | None = None,
    avatar_url: str | None = None,
    auth_provider: str = "magic_link",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Find or create user by email; grant 3 free signup credits on first join."""
    init_billing_db(db_path)
    norm_email = email.strip().lower()
    now = _utc_now()

    with _tx(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM users WHERE email = ? AND deleted_at IS NULL",
            (norm_email,),
        ).fetchone()
        if existing is not None:
            uid = existing["id"]
            conn.execute(
                "UPDATE users SET display_name = COALESCE(?, display_name), avatar_url = COALESCE(?, avatar_url) WHERE id = ?",
                (display_name, avatar_url, uid),
            )
            bal_row = conn.execute(
                "SELECT balance FROM credit_balance WHERE user_id = ?", (uid,)
            ).fetchone()
            user_dict = dict(
                conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
            )
            user_dict["credits"] = int(bal_row["balance"]) if bal_row else 0
            return user_dict

        uid = user_id or f"usr_{uuid.uuid4().hex[:16]}"
        conn.execute(
            """
            INSERT INTO users (id, email, display_name, avatar_url, auth_provider, plan_tier, created_at)
            VALUES (?, ?, ?, ?, ?, 'free', ?)
            """,
            (uid, norm_email, display_name or norm_email.split("@")[0], avatar_url, auth_provider, now),
        )
        conn.execute(
            "INSERT INTO credit_balance (user_id, balance, updated_at) VALUES (?, ?, ?)",
            (uid, SIGNUP_FREE_CREDITS, now),
        )
        conn.execute(
            """
            INSERT INTO credit_transactions (id, user_id, amount, reason, job_id, created_at)
            VALUES (?, ?, ?, 'signup_bonus', NULL, ?)
            """,
            (f"tx_{uuid.uuid4().hex[:12]}", uid, SIGNUP_FREE_CREDITS, now),
        )
        user_dict = dict(conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone())
        user_dict["credits"] = SIGNUP_FREE_CREDITS
        return user_dict


def get_user_with_balance(user_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    init_billing_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE id = ? AND deleted_at IS NULL", (user_id,)
        ).fetchone()
        if row is None:
            return None
        bal = conn.execute(
            "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
        ).fetchone()
        out = dict(row)
        out["credits"] = int(bal["balance"]) if bal else 0
        return out
    finally:
        conn.close()


def get_guest_status(guest_id: str, db_path: Path | None = None) -> dict[str, Any]:
    init_billing_db(db_path)
    now = _utc_now()
    with _tx(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM guest_sessions WHERE guest_id = ?", (guest_id,)
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO guest_sessions (guest_id, free_videos_used, created_at, updated_at) VALUES (?, 0, ?, ?)",
                (guest_id, now, now),
            )
            return {"guest_id": guest_id, "free_videos_used": 0, "remaining_free": GUEST_FREE_VIDEOS}
        used = int(row["free_videos_used"])
        return {
            "guest_id": guest_id,
            "free_videos_used": used,
            "remaining_free": max(0, GUEST_FREE_VIDEOS - used),
        }


def charge_for_job_atomically(
    *,
    job_id: str,
    user_id: str | None,
    guest_id: str | None,
    cost: int,
    bypass_dev: bool = False,
    db_path: Path | None = None,
) -> tuple[bool, str, int]:
    """Atomically deduct credits (or guest free video) inside BEGIN IMMEDIATE.

    Returns (ok, message, remaining_balance).
    """
    init_billing_db(db_path)
    now = _utc_now()

    with _tx(db_path) as conn:
        # Prevent double-charging the same job
        existing_job = conn.execute(
            "SELECT * FROM job_owners WHERE job_id = ?", (job_id,)
        ).fetchone()
        if existing_job is not None and existing_job["credit_status"] == "charged":
            if user_id:
                bal_row = conn.execute(
                    "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
                ).fetchone()
                return True, "already_charged", int(bal_row["balance"]) if bal_row else 0
            return True, "already_charged", 0

        if bypass_dev:
            owner_id = user_id or guest_id or "dev"
            conn.execute(
                "INSERT OR REPLACE INTO job_owners (job_id, owner_id, is_guest, credit_cost, credit_status, created_at) VALUES (?, ?, ?, 0, 'dev_free', ?)",
                (job_id, owner_id, 0 if user_id else 1, now),
            )
            if user_id:
                bal_row = conn.execute(
                    "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
                ).fetchone()
                return True, "dev_unlimited", int(bal_row["balance"]) if bal_row else 999
            return True, "dev_unlimited", 999

        if user_id:
            bal_row = conn.execute(
                "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
            ).fetchone()
            if bal_row is None:
                return False, "Account not found.", 0
            current = int(bal_row["balance"])
            if current < cost:
                return False, "out of credits 😮‍💨", current
            new_bal = current - cost
            conn.execute(
                "UPDATE credit_balance SET balance = ?, updated_at = ? WHERE user_id = ?",
                (new_bal, now, user_id),
            )
            conn.execute(
                """
                INSERT INTO credit_transactions (id, user_id, amount, reason, job_id, created_at)
                VALUES (?, ?, ?, 'video_processing', ?, ?)
                """,
                (f"tx_{uuid.uuid4().hex[:12]}", user_id, -cost, job_id, now),
            )
            conn.execute(
                "INSERT OR REPLACE INTO job_owners (job_id, owner_id, is_guest, credit_cost, credit_status, created_at) VALUES (?, ?, 0, ?, 'charged', ?)",
                (job_id, user_id, cost, now),
            )
            return True, "charged", new_bal

        if guest_id:
            g_row = conn.execute(
                "SELECT * FROM guest_sessions WHERE guest_id = ?", (guest_id,)
            ).fetchone()
            if g_row is None:
                conn.execute(
                    "INSERT INTO guest_sessions (guest_id, free_videos_used, last_job_id, created_at, updated_at) VALUES (?, 1, ?, ?, ?)",
                    (guest_id, job_id, now, now),
                )
            else:
                used = int(g_row["free_videos_used"])
                if used >= GUEST_FREE_VIDEOS:
                    return False, "make a free account to keep going.", 0
                conn.execute(
                    "UPDATE guest_sessions SET free_videos_used = ?, last_job_id = ?, updated_at = ? WHERE guest_id = ?",
                    (used + 1, job_id, now, guest_id),
                )
            conn.execute(
                "INSERT OR REPLACE INTO job_owners (job_id, owner_id, is_guest, credit_cost, credit_status, created_at) VALUES (?, ?, 1, 1, 'charged', ?)",
                (job_id, guest_id, now),
            )
            return True, "guest_free_used", 0

        return False, "Sign in or start a guest session to process videos.", 0


def refund_job_credit_atomically(
    job_id: str,
    *,
    reason: str = "refund_failed_or_cancelled",
    db_path: Path | None = None,
) -> bool:
    """Idempotently refund charged credits if a job fails, returns empty, or is cancelled."""
    init_billing_db(db_path)
    now = _utc_now()

    with _tx(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM job_owners WHERE job_id = ?", (job_id,)
        ).fetchone()
        if row is None or row["credit_status"] != "charged":
            return False

        conn.execute(
            "UPDATE job_owners SET credit_status = 'refunded' WHERE job_id = ?",
            (job_id,),
        )
        if int(row["is_guest"]) == 1:
            conn.execute(
                "UPDATE guest_sessions SET free_videos_used = MAX(0, free_videos_used - 1), updated_at = ? WHERE guest_id = ?",
                (now, row["owner_id"]),
            )
            return True

        cost = int(row["credit_cost"])
        uid = row["owner_id"]
        conn.execute(
            "UPDATE credit_balance SET balance = balance + ?, updated_at = ? WHERE user_id = ?",
            (cost, now, uid),
        )
        conn.execute(
            """
            INSERT INTO credit_transactions (id, user_id, amount, reason, job_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (f"tx_{uuid.uuid4().hex[:12]}", uid, cost, reason, job_id, now),
        )
        return True


def record_purchase_and_add_credits_idempotent(
    *,
    user_id: str,
    provider: str,
    provider_event_id: str,
    plan_id: str,
    credits_added: int,
    amount_cents: int,
    currency: str = "usd",
    stripe_customer_id: str | None = None,
    subscription_id: str | None = None,
    subscription_status: str | None = None,
    new_plan_tier: str | None = None,
    db_path: Path | None = None,
) -> tuple[bool, int]:
    """Idempotently record a verified webhook purchase and add credits.

    Returns (was_applied, new_balance).
    """
    init_billing_db(db_path)
    now = _utc_now()

    with _tx(db_path) as conn:
        existing_purchase = conn.execute(
            "SELECT id FROM purchases WHERE provider_event_id = ?",
            (provider_event_id,),
        ).fetchone()
        if existing_purchase is not None:
            bal = conn.execute(
                "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
            ).fetchone()
            return False, int(bal["balance"]) if bal else 0

        conn.execute(
            """
            INSERT INTO purchases (id, user_id, provider, provider_event_id, plan_id, credits_added, amount_cents, currency, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'succeeded', ?)
            """,
            (
                f"pur_{uuid.uuid4().hex[:12]}",
                user_id,
                provider,
                provider_event_id,
                plan_id,
                credits_added,
                amount_cents,
                currency,
                now,
            ),
        )
        if credits_added > 0:
            conn.execute(
                "UPDATE credit_balance SET balance = balance + ?, updated_at = ? WHERE user_id = ?",
                (credits_added, now, user_id),
            )
            conn.execute(
                """
                INSERT INTO credit_transactions (id, user_id, amount, reason, job_id, created_at)
                VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (f"tx_{uuid.uuid4().hex[:12]}", user_id, credits_added, f"purchase:{plan_id}", now),
            )

        if stripe_customer_id or subscription_id or subscription_status or new_plan_tier:
            conn.execute(
                """
                UPDATE users SET
                    stripe_customer_id = COALESCE(?, stripe_customer_id),
                    subscription_id = COALESCE(?, subscription_id),
                    subscription_status = COALESCE(?, subscription_status),
                    plan_tier = COALESCE(?, plan_tier)
                WHERE id = ?
                """,
                (stripe_customer_id, subscription_id, subscription_status, new_plan_tier, user_id),
            )

        bal = conn.execute(
            "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
        ).fetchone()
        return True, int(bal["balance"]) if bal else 0


def update_subscription_state(
    *,
    stripe_customer_id: str | None = None,
    subscription_id: str | None = None,
    status_val: str,
    downgrade_to_free: bool = False,
    db_path: Path | None = None,
) -> None:
    init_billing_db(db_path)
    with _tx(db_path) as conn:
        if subscription_id:
            conn.execute(
                "UPDATE users SET subscription_status = ?, plan_tier = CASE WHEN ? THEN 'free' ELSE plan_tier END WHERE subscription_id = ?",
                (status_val, 1 if downgrade_to_free else 0, subscription_id),
            )
        elif stripe_customer_id:
            conn.execute(
                "UPDATE users SET subscription_status = ?, plan_tier = CASE WHEN ? THEN 'free' ELSE plan_tier END WHERE stripe_customer_id = ?",
                (status_val, 1 if downgrade_to_free else 0, stripe_customer_id),
            )


def grant_dev_credits(user_id: str, amount: int = 50, db_path: Path | None = None) -> int:
    init_billing_db(db_path)
    now = _utc_now()
    with _tx(db_path) as conn:
        conn.execute(
            "UPDATE credit_balance SET balance = balance + ?, updated_at = ? WHERE user_id = ?",
            (amount, now, user_id),
        )
        conn.execute(
            "INSERT INTO credit_transactions (id, user_id, amount, reason, job_id, created_at) VALUES (?, ?, ?, 'dev_grant', NULL, ?)",
            (f"tx_{uuid.uuid4().hex[:12]}", user_id, amount, now),
        )
        bal = conn.execute(
            "SELECT balance FROM credit_balance WHERE user_id = ?", (user_id,)
        ).fetchone()
        return int(bal["balance"]) if bal else 0


def list_credit_transactions(user_id: str, limit: int = 25, db_path: Path | None = None) -> list[dict]:
    init_billing_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, amount, reason, job_id, created_at FROM credit_transactions WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_purchases(user_id: str, limit: int = 25, db_path: Path | None = None) -> list[dict]:
    init_billing_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, provider, plan_id, credits_added, amount_cents, currency, status, created_at FROM purchases WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_user_job_ids(user_id: str, db_path: Path | None = None) -> list[str]:
    init_billing_db(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT job_id FROM job_owners WHERE owner_id = ? AND is_guest = 0",
            (user_id,),
        ).fetchall()
        return [str(r["job_id"]) for r in rows]
    finally:
        conn.close()


def delete_user_account_records(user_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Delete user's account, credit balance, transactions, and return former subscription info."""
    init_billing_db(db_path)
    with _tx(db_path) as conn:
        user_row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if user_row is None:
            return None
        info = dict(user_row)
        conn.execute("DELETE FROM job_owners WHERE owner_id = ? AND is_guest = 0", (user_id,))
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return info
