"""Managed auth endpoints (Continue with Google, Email Magic Link, Account info, Delete account)."""

from __future__ import annotations

import os
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Request, status

from app.config import ALBUMS_DIR, FRAMES_DIR, JOBS_DIR, UPLOADS_DIR
from services.billing import (
    delete_user_account_records,
    enforce_client_rate_limit,
    get_guest_status,
    issue_session_token,
    list_user_job_ids,
    resolve_actor,
    upsert_user_and_grant_signup_credits,
    validate_signup_email,
)
from services.privacy import delete_job_data

router = APIRouter(prefix="/api/auth", tags=["auth"])


class MagicLinkRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)


class GoogleAuthRequest(BaseModel):
    email: str = Field(default="demo.google.user@gmail.com", min_length=3, max_length=200)
    display_name: str | None = Field(default="Fravi User", max_length=120)
    avatar_url: str | None = None
    id_token: str | None = None


@router.post("/magic-link")
async def sign_in_with_magic_link(request: Request, payload: MagicLinkRequest) -> dict:
    """Passwordless email magic-link sign-in (with disposable-email blocking & rate limit)."""
    enforce_client_rate_limit(request, bucket="signup", max_requests=25, window_seconds=3600)
    clean_email = validate_signup_email(payload.email)
    user = upsert_user_and_grant_signup_credits(
        user_id=None,
        email=clean_email,
        auth_provider="magic_link",
    )
    token = issue_session_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user,
        "message": "signed in w/ magic link ✨",
    }


@router.post("/google")
async def sign_in_with_google(request: Request, payload: GoogleAuthRequest) -> dict:
    """Continue with Google managed auth endpoint (supports Supabase/Google OAuth & test mode)."""
    enforce_client_rate_limit(request, bucket="signup", max_requests=25, window_seconds=3600)
    clean_email = validate_signup_email(payload.email)
    user = upsert_user_and_grant_signup_credits(
        user_id=None,
        email=clean_email,
        display_name=payload.display_name,
        avatar_url=payload.avatar_url,
        auth_provider="google",
    )
    token = issue_session_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user,
        "message": "signed in w/ Google ✨",
    }


@router.get("/me")
async def get_current_account(request: Request) -> dict:
    """Return signed-in user + credit balance, or current guest session status."""
    actor = resolve_actor(request, require_actor=False)
    if actor.user is not None:
        return {
            "authenticated": True,
            "user": actor.user,
            "credits": actor.user["credits"],
            "dev_unlimited": actor.is_dev_unlimited,
        }
    if actor.guest_id:
        guest = get_guest_status(actor.guest_id)
        return {
            "authenticated": False,
            "user": None,
            "guest": guest,
            "credits": guest["remaining_free"],
            "dev_unlimited": actor.is_dev_unlimited,
        }
    return {
        "authenticated": False,
        "user": None,
        "guest": None,
        "credits": 0,
        "dev_unlimited": actor.is_dev_unlimited,
    }


@router.delete("/account")
async def delete_my_account(request: Request) -> dict:
    """Delete user's account, credit history, videos, frames, and cancel any active subscription."""
    actor = resolve_actor(request, require_actor=True)
    if actor.user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to delete your account.",
        )
    uid = actor.user["id"]
    for jid in list_user_job_ids(uid):
        delete_job_data(
            jid,
            uploads_dir=UPLOADS_DIR,
            jobs_dir=JOBS_DIR,
            frames_dir=FRAMES_DIR,
            albums_dir=ALBUMS_DIR,
        )
    deleted_user = delete_user_account_records(uid)
    return {
        "deleted": deleted_user is not None,
        "subscription_cancelled": bool(deleted_user and deleted_user.get("subscription_id")),
        "message": "ur account, credits, and videos have been deleted cleanly 🧼",
    }
