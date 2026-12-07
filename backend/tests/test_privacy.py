"""Tests for privacy policy, 24h auto-purge, immediate wipe, and zero biometric template persistence."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.routes import privacy as privacy_route

from backend.tests.test_api import _generate_test_video, _patch_storage, client
from services.privacy import (
    BODY_GUARDRAIL_COPY,
    JAWLINE_GUARDRAIL_COPY,
    purge_expired_data,
    strip_biometric_templates,
)


def _patch_privacy_storage(monkeypatch, tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    uploads_dir, jobs_dir, frames_dir = _patch_storage(monkeypatch, tmp_path)
    albums_dir = tmp_path / "albums"
    albums_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(privacy_route, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(privacy_route, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(privacy_route, "FRAMES_DIR", frames_dir)
    monkeypatch.setattr(privacy_route, "ALBUMS_DIR", albums_dir)
    return uploads_dir, jobs_dir, frames_dir, albums_dir


def test_strip_biometric_templates_removes_dense_landmarks() -> None:
    raw = {
        "has_face": True,
        "face_count": 1,
        "main_face": {
            "face_index": 0,
            "landmarks_468": [[0.5, 0.5, 0.0]] * 468,
            "jawline": {"jawline_score": 82.0, "angle_note": "3/4 angle"},
        },
        "faces": [
            {
                "face_index": 0,
                "landmarks_468": [[0.5, 0.5, 0.0]] * 468,
            }
        ],
    }

    cleaned = strip_biometric_templates(raw)
    assert cleaned is not None
    assert cleaned["main_face"]["landmarks_468"] == []
    assert cleaned["faces"][0]["landmarks_468"] == []
    assert cleaned["main_face"]["jawline"]["jawline_score"] == 82.0


def test_privacy_policy_and_body_positive_guardrails(monkeypatch, tmp_path: Path) -> None:
    _patch_privacy_storage(monkeypatch, tmp_path)

    resp = client.get("/api/privacy/policy")
    assert resp.status_code == 200
    body = resp.json()
    assert body["minimum_age"] == 13
    assert body["retention_hours"] == 24.0
    assert body["biometric_templates_stored"] is False
    assert body["face_data_beyond_session"] is False
    assert "private" in body["consent_headline"].lower()
    assert "angle" in body["jawline_guardrail"].lower()
    assert "lighting" in body["jawline_guardrail"].lower()
    assert "body-positive" in BODY_GUARDRAIL_COPY.lower()
    assert "worth" in JAWLINE_GUARDRAIL_COPY.lower()
    assert len(body["cards"]) >= 5


def test_24h_auto_purge_deletes_expired_and_keeps_fresh(tmp_path: Path) -> None:
    uploads_dir = tmp_path / "uploads"
    jobs_dir = tmp_path / "jobs"
    frames_dir = tmp_path / "frames"
    albums_dir = tmp_path / "albums"
    for d in (uploads_dir, jobs_dir, frames_dir, albums_dir):
        d.mkdir(parents=True, exist_ok=True)
        (d / ".gitkeep").write_text("", encoding="utf-8")

    now = datetime.now(timezone.utc)
    expired_dt = now - timedelta(hours=25)
    fresh_dt = now - timedelta(hours=1)

    # Expired job
    (uploads_dir / "oldjob.mp4").write_bytes(b"old")
    (frames_dir / "oldjob").mkdir()
    (frames_dir / "oldjob" / "frame_00001.png").write_bytes(b"frame")
    (jobs_dir / "oldjob.json").write_text(
        json.dumps(
            {
                "job_id": "oldjob",
                "stored_filename": "oldjob.mp4",
                "created_at": expired_dt.isoformat(),
                "expires_at": (expired_dt + timedelta(hours=24)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (albums_dir / "oldalb.json").write_text(
        json.dumps({"album_id": "oldalb", "job_id": "oldjob"}), encoding="utf-8"
    )

    # Fresh job
    (uploads_dir / "newjob.mp4").write_bytes(b"new")
    (frames_dir / "newjob").mkdir()
    (frames_dir / "newjob" / "frame_00001.png").write_bytes(b"frame")
    (jobs_dir / "newjob.json").write_text(
        json.dumps(
            {
                "job_id": "newjob",
                "stored_filename": "newjob.mp4",
                "created_at": fresh_dt.isoformat(),
                "expires_at": (fresh_dt + timedelta(hours=24)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (albums_dir / "newalb.json").write_text(
        json.dumps({"album_id": "newalb", "job_id": "newjob"}), encoding="utf-8"
    )

    # Set old mtimes so orphan cleanup doesn't delete fresh album
    old_ts = expired_dt.timestamp()
    os.utime(uploads_dir / "oldjob.mp4", (old_ts, old_ts))

    deleted = purge_expired_data(
        uploads_dir=uploads_dir,
        jobs_dir=jobs_dir,
        frames_dir=frames_dir,
        albums_dir=albums_dir,
        retention_hours=24.0,
        now=now,
    )
    assert deleted["videos"] >= 1
    assert deleted["jobs"] >= 1
    assert not (uploads_dir / "oldjob.mp4").exists()
    assert not (frames_dir / "oldjob").exists()
    assert not (albums_dir / "oldalb.json").exists()

    assert (uploads_dir / "newjob.mp4").is_file()
    assert (frames_dir / "newjob").is_dir()
    assert (albums_dir / "newalb.json").is_file()
    assert (uploads_dir / ".gitkeep").is_file()


def test_delete_everything_now_and_no_persisted_biometrics(monkeypatch, tmp_path: Path) -> None:
    uploads_dir, jobs_dir, frames_dir, albums_dir = _patch_privacy_storage(monkeypatch, tmp_path)

    sample_video = tmp_path / "privacy_hd.mp4"
    _generate_test_video(sample_video, width=1280, height=720, duration=1.0)

    up_resp = client.post(
        "/api/videos/upload",
        files={"file": ("privacy_hd.mp4", sample_video.read_bytes(), "video/mp4")},
    )
    assert up_resp.status_code == 201
    up_body = up_resp.json()
    assert up_body["expires_at"] is not None
    assert "private" in up_body["privacy_notice"].lower()
    job_id = up_body["job_id"]

    client.post(f"/api/videos/{job_id}/extract", json={"sample_fps": 2.0})
    for _ in range(80):
        if client.get(f"/api/jobs/{job_id}/progress").json()["status"] == "completed":
            break
        time.sleep(0.1)

    manifest = json.loads((frames_dir / job_id / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["biometric_templates_stored"] is False
    assert manifest["face_data_ephemeral"] is True

    # Create an album too, then purge everything manually
    client.post("/api/albums", json={"job_id": job_id, "use_llm": False})

    purge_resp = client.delete("/api/privacy/purge")
    assert purge_resp.status_code == 200
    purge_body = purge_resp.json()
    assert purge_body["deleted_videos"] >= 1
    assert purge_body["deleted_frame_dirs"] >= 1
    assert purge_body["deleted_jobs"] >= 1
    assert purge_body["deleted_albums"] >= 1
    assert purge_body["biometric_templates_remaining"] == 0
    assert list(uploads_dir.iterdir()) == []
    assert list(frames_dir.iterdir()) == []
    assert list(jobs_dir.iterdir()) == []
    assert list(albums_dir.iterdir()) == []
