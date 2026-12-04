"""Managed auth adapter (Supabase Auth + test-mode HS256 JWTs), disposable email guard & actor dependency."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request, status

from .db import (
    check_rate_limit,
    get_guest_status,
    get_user_with_balance,
    upsert_user_and_grant_signup_credits,
)

DISPOSABLE_EMAIL_DOMAINS = {
    "mailinator.com",
    "tempmail.com",
    "temp-mail.org",
    "10minutemail.com",
    "guerrillamail.com",
    "yopmail.com",
    "trashmail.com",
    "throwawaymail.com",
    "getnada.com",
    "sharklasers.com",
}


def _jwt_secret() -> str:
    return (
        os.environ.get("SUPABASE_JWT_SECRET")
        or os.environ.get("FRAVI_JWT_SECRET")
        or "fravi-dev-test-jwt-secret-change-in-prod"
    )


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(raw: str) -> bytes:
    pad = "=" * ((4 - len(raw) % 4) % 4)
    return base64.urlsafe_b64decode(raw + pad)


def issue_session_token(user: dict[str, Any], ttl_seconds: int = 86400 * 7) -> str:
    """Issue a signed HS256 session JWT for test/local managed auth."""
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": user["id"],
                "email": user["email"],
                "provider": user.get("auth_provider", "magic_link"),
                "iat": now,
                "exp": now + ttl_seconds,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_session_token(token: str) -> dict[str, Any] | None:
    """Verify HS256 JWT (compatible with Supabase JWTs and Fravi test tokens)."""
    try:
        parts = token.strip().split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected = hmac.new(_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected, actual):
            return None
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(claims.get("exp", 0)) < int(time.time()):
            return None
        return claims
    except Exception:
        return None


def validate_signup_email(email: str) -> str:
    """Validate email format and block disposable email domains."""
    clean = (email or "").strip().lower()
    if "@" not in clean or "." not in clean.split("@", 1)[1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a valid email address.",
        )
    domain = clean.split("@", 1)[1]
    if domain in DISPOSABLE_EMAIL_DOMAINS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Disposable email addresses aren't allowed — use your real email.",
        )
    return clean


def enforce_client_rate_limit(
    request: Request,
    *,
    bucket: str,
    max_requests: int,
    window_seconds: int = 3600,
) -> None:
    client_ip = (request.client.host if request.client else None) or "unknown"
    guest_id = request.headers.get("x-guest-id") or request.cookies.get("fravi_guest") or ""
    key = f"rl:{bucket}:{client_ip}:{guest_id[:24]}"
    if not check_rate_limit(key, max_requests=max_requests, window_seconds=window_seconds):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Slow down a bit bestie — too many requests from this device. Try again soon.",
        )


def is_dev_unlimited(request: Request) -> bool:
    env_dev = os.environ.get("FRAVI_DEV_MODE", "0") == "1"
    hdr_dev = request.headers.get("x-dev-mode") == "1"
    return env_dev and hdr_dev


@dataclass(frozen=True)
class RequestActor:
    """Resolved authenticated user or guest session for a protected route."""

    user: dict[str, Any] | None
    guest_id: str | None
    is_dev_unlimited: bool

    @property
    def user_id(self) -> str | None:
        return self.user["id"] if self.user else None


def resolve_actor(request: Request, *, require_actor: bool = True) -> RequestActor:
    """Verify Authorization Bearer token or X-Guest-Id / fravi_guest cookie."""
    auth_header = request.headers.get("authorization", "")
    token = ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()

    dev_mode = is_dev_unlimited(request)

    if token:
        claims = verify_session_token(token)
        if not claims:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session expired or invalid — please sign in again.",
            )
        uid = str(claims.get("sub") or "")
        user = get_user_with_balance(uid)
        if user is None and claims.get("email"):
            # First request from a Supabase OAuth user: provision local credit ledger row
            user = upsert_user_and_grant_signup_credits(
                user_id=uid,
                email=str(claims["email"]),
                auth_provider=str(claims.get("provider", "google")),
            )
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Account not found — please sign in again.",
            )
        return RequestActor(user=user, guest_id=None, is_dev_unlimited=dev_mode)

    guest_id = (
        request.headers.get("x-guest-id")
        or request.cookies.get("fravi_guest")
        or ""
    ).strip()
    if guest_id:
        get_guest_status(guest_id)
        return RequestActor(user=None, guest_id=guest_id, is_dev_unlimited=dev_mode)

    if os.environ.get("FRAVI_TEST_DEFAULT_GUEST", "0") == "1":
        default_gid = "pytest_default_guest"
        get_guest_status(default_gid)
        return RequestActor(user=None, guest_id=default_gid, is_dev_unlimited=True)

    if require_actor:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in or use a guest session to access this resource.",
        )
    return RequestActor(user=None, guest_id=None, is_dev_unlimited=dev_mode)
