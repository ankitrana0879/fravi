"""Automated tests for auth protection (401), credits, double-spend, refunds, and webhooks."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.routes import albums as albums_route
from app.routes import extract as extract_route
from app.routes import health as health_route
from app.routes import upload as upload_route
from services.billing import (
    charge_for_job_atomically,
    init_billing_db,
    sign_stripe_webhook_payload,
    upsert_user_and_grant_signup_credits,
)

client = TestClient(app)


def _patch_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    uploads_dir = tmp_path / "uploads"
    jobs_dir = tmp_path / "jobs"
    frames_dir = tmp_path / "frames"
    albums_dir = tmp_path / "albums"
    for d in (uploads_dir, jobs_dir, frames_dir, albums_dir):
        d.mkdir(parents=True, exist_ok=True)
    for mod in (config, health_route, upload_route, extract_route, albums_route):
        if hasattr(mod, "UPLOADS_DIR"):
            monkeypatch.setattr(mod, "UPLOADS_DIR", uploads_dir)
        if hasattr(mod, "JOBS_DIR"):
            monkeypatch.setattr(mod, "JOBS_DIR", jobs_dir)
        if hasattr(mod, "FRAMES_DIR"):
            monkeypatch.setattr(mod, "FRAMES_DIR", frames_dir)
        if hasattr(mod, "ALBUMS_DIR"):
            monkeypatch.setattr(mod, "ALBUMS_DIR", albums_dir)


def _make_mp4(path: Path) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    assert writer.isOpened()
    for i in range(10):
        frame = np.full((480, 640, 3), 120 + i * 3, dtype=np.uint8)
        cv2.circle(frame, (320, 240), 50, (220, 200, 180), -1)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_route_protection_returns_401_without_token_or_guest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAVI_TEST_DEFAULT_GUEST", "0")
    monkeypatch.setenv("FRAVI_DB_PATH", str(tmp_path / "auth_401.db"))
    init_billing_db()

    r1 = client.post("/api/videos/upload", files={"file": ("a.mp4", b"123", "video/mp4")})
    assert r1.status_code == 401

    r2 = client.post("/api/albums", json={"poses": [], "expressions": []})
    assert r2.status_code == 401

    r3 = client.get("/api/albums/nonexistent/download.zip")
    assert r3.status_code == 401

    # Demo remains free and login-free
    demo = client.post("/api/demo/load")
    assert demo.status_code in (200, 201)


def test_guest_free_video_then_signup_prompt_and_disposable_email_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_storage(monkeypatch, tmp_path)
    monkeypatch.setenv("FRAVI_TEST_DEFAULT_GUEST", "0")
    monkeypatch.setenv("FRAVI_DB_PATH", str(tmp_path / "guest.db"))
    init_billing_db()

    clip_bytes = _make_mp4(tmp_path / "g.mp4")
    guest_hdr = {"X-Guest-Id": "gst_device_001"}

    up1 = client.post("/api/videos/upload", headers=guest_hdr, files={"file": ("g1.mp4", clip_bytes, "video/mp4")})
    assert up1.status_code == 201
    ext1 = client.post(f"/api/videos/{up1.json()['job_id']}/extract", headers=guest_hdr, json={"sample_fps": 2.0, "image_format": "jpg"})
    assert ext1.status_code == 202

    # Wait for first extraction
    with client.stream("GET", f"/api/jobs/{up1.json()['job_id']}/stream") as s:
        for _ in s.iter_lines():
            pass

    # Second video as guest -> 402 guest_limit_reached
    up2 = client.post("/api/videos/upload", headers=guest_hdr, files={"file": ("g2.mp4", clip_bytes, "video/mp4")})
    assert up2.status_code == 201
    ext2 = client.post(f"/api/videos/{up2.json()['job_id']}/extract", headers=guest_hdr, json={"sample_fps": 2.0, "image_format": "jpg"})
    assert ext2.status_code == 402
    assert ext2.json()["detail"]["code"] == "guest_limit_reached"

    # Disposable email blocked
    bad_signup = client.post("/api/auth/magic-link", json={"email": "spam@mailinator.com"})
    assert bad_signup.status_code == 400


def test_google_signup_credit_deduction_free_album_and_refund_on_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_storage(monkeypatch, tmp_path)
    monkeypatch.setenv("FRAVI_TEST_DEFAULT_GUEST", "0")
    monkeypatch.setenv("FRAVI_DB_PATH", str(tmp_path / "credits.db"))
    init_billing_db()

    auth = client.post("/api/auth/google", json={"email": "creator@gmail.com", "display_name": "Creator"})
    assert auth.status_code == 200
    token = auth.json()["access_token"]
    assert auth.json()["user"]["credits"] == 3
    hdr = {"Authorization": f"Bearer {token}"}

    clip_bytes = _make_mp4(tmp_path / "c.mp4")
    up = client.post("/api/videos/upload", headers=hdr, files={"file": ("c.mp4", clip_bytes, "video/mp4")})
    assert up.status_code == 201
    jid = up.json()["job_id"]

    # Deducts 1 credit -> 2 remaining
    ext = client.post(f"/api/videos/{jid}/extract", headers=hdr, json={"sample_fps": 2.0, "image_format": "jpg"})
    assert ext.status_code == 202
    me = client.get("/api/auth/me", headers=hdr).json()
    assert me["credits"] == 2

    with client.stream("GET", f"/api/jobs/{jid}/stream") as s:
        for _ in s.iter_lines():
            pass

    # Re-filtering / album creation is free (stays at 2)
    alb = client.post("/api/albums", headers=hdr, json={"job_id": jid, "poses": [], "expressions": [], "use_llm": False})
    assert alb.status_code == 201
    assert alb.json()["returned_count"] >= 1
    assert client.get("/api/auth/me", headers=hdr).json()["credits"] == 2

    # Failed/corrupted upload refunds credit back
    up_bad = client.post("/api/videos/upload", headers=hdr, files={"file": ("bad.mp4", b"not-a-valid-video", "video/mp4")})
    assert up_bad.status_code == 201
    bad_jid = up_bad.json()["job_id"]
    ext_bad = client.post(f"/api/videos/{bad_jid}/extract", headers=hdr, json={"sample_fps": 2.0, "image_format": "jpg"})
    assert ext_bad.status_code == 202
    with client.stream("GET", f"/api/jobs/{bad_jid}/stream") as s:
        for _ in s.iter_lines():
            pass
    assert client.get("/api/auth/me", headers=hdr).json()["credits"] == 2  # Charged 1 then refunded 1


def test_double_spend_blocked_atomically(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_path = tmp_path / "doublespend.db"
    monkeypatch.setenv("FRAVI_DB_PATH", str(db_path))
    init_billing_db(db_path)

    user = upsert_user_and_grant_signup_credits(user_id="usr_ds", email="ds@example.com", db_path=db_path)
    # Spend 2 credits so exactly 1 credit remains
    assert charge_for_job_atomically(job_id="j_pre1", user_id=user["id"], guest_id=None, cost=1, db_path=db_path)[0]
    assert charge_for_job_atomically(job_id="j_pre2", user_id=user["id"], guest_id=None, cost=1, db_path=db_path)[0]

    # Race two concurrent charges for 1 remaining credit
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(charge_for_job_atomically, job_id="j_race1", user_id=user["id"], guest_id=None, cost=1, db_path=db_path)
        f2 = pool.submit(charge_for_job_atomically, job_id="j_race2", user_id=user["id"], guest_id=None, cost=1, db_path=db_path)
        r1 = f1.result()
        r2 = f2.result()

    successes = [r for r in (r1, r2) if r[0]]
    failures = [r for r in (r1, r2) if not r[0]]
    assert len(successes) == 1
    assert len(failures) == 1


def test_stripe_webhook_signature_and_idempotency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAVI_DB_PATH", str(tmp_path / "webhook.db"))
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_unit_test_secret")
    init_billing_db()

    auth = client.post("/api/auth/magic-link", json={"email": "buyer@gmail.com"})
    assert auth.status_code == 200
    uid = auth.json()["user"]["id"]
    token = auth.json()["access_token"]

    event_payload = {
        "id": "evt_pack20_001",
        "type": "checkout.session.completed",
        "data": {
            "object": {
                "id": "cs_test_123",
                "amount_total": 900,
                "currency": "usd",
                "customer": "cus_test_abc",
                "metadata": {"user_id": uid, "plan_id": "pack_20", "credits": "20"},
            }
        },
    }
    raw = json.dumps(event_payload).encode("utf-8")

    # Reject bad signature
    bad = client.post("/api/billing/webhook", content=raw, headers={"Stripe-Signature": "t=1,v1=invalid"})
    assert bad.status_code == 400

    # Valid signature adds +20 credits (3 + 20 = 23)
    sig = sign_stripe_webhook_payload(raw, "whsec_unit_test_secret")
    ok = client.post("/api/billing/webhook", content=raw, headers={"Stripe-Signature": sig})
    assert ok.status_code == 200
    assert ok.json()["applied"] is True
    assert ok.json()["credits"] == 23

    # Replay same webhook -> idempotent, credits stay 23
    replay = client.post("/api/billing/webhook", content=raw, headers={"Stripe-Signature": sig})
    assert replay.status_code == 200
    assert replay.json()["applied"] is False
    assert replay.json()["credits"] == 23

    summary = client.get("/api/billing/summary", headers={"Authorization": f"Bearer {token}"}).json()
    assert summary["credits"] == 23
    assert len(summary["purchases"]) == 1
