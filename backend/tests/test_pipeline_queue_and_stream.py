"""Tests for background job queue, batched SSE streaming, thumbnails, GPU/CPU device cache, cancel, and retry."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.routes import extract as extract_route
from backend.tests.test_api import _generate_test_video, _patch_storage, client
from services.extraction import read_image_dimensions
from services.queue import JOB_QUEUE
from services.scoring import get_compute_device, get_device_label


def test_compute_device_and_label_reported() -> None:
    dev = get_compute_device()
    assert dev.type in {"cuda", "mps", "cpu"}
    label = get_device_label()
    assert isinstance(label, str) and len(label) > 0


def test_sse_stream_thumbnails_and_queue_telemetry(monkeypatch, tmp_path: Path) -> None:
    _, _, frames_dir = _patch_storage(monkeypatch, tmp_path)

    sample_video = tmp_path / "sse_stream_hd.mp4"
    _generate_test_video(sample_video, width=1280, height=720, duration=1.0)

    upload_resp = client.post(
        "/api/videos/upload",
        files={"file": ("sse_stream_hd.mp4", sample_video.read_bytes(), "video/mp4")},
    )
    assert upload_resp.status_code == 201
    job_id = upload_resp.json()["job_id"]

    start_resp = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": 2.0, "include_keyframes": True, "image_format": "jpg"},
    )
    assert start_resp.status_code == 202
    start_body = start_resp.json()
    assert start_body["queue_backend"] in {"worker_pool", "celery_redis"}

    seen_events: list[str] = []
    with client.stream("GET", f"/api/jobs/{job_id}/stream") as stream_resp:
        assert stream_resp.status_code == 200
        for line in stream_resp.iter_lines():
            if line.startswith("event:"):
                seen_events.append(line.split(":", 1)[1].strip())

    assert "progress" in seen_events
    assert "batch" in seen_events
    assert "complete" in seen_events

    prog = client.get(f"/api/jobs/{job_id}/progress").json()
    assert prog["status"] == "completed"
    assert prog["elapsed_seconds"] is not None
    assert prog["elapsed_seconds"] >= 0.0

    frames_data = client.get(f"/api/jobs/{job_id}/frames").json()
    kept = [f for f in frames_data["frames"] if f["kept"]]
    assert len(kept) >= 1
    first = kept[0]
    assert first["thumbnail_url"] == f"/api/jobs/{job_id}/thumbs/{first['frame_id']}.jpg"

    thumb_resp = client.get(first["thumbnail_url"])
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/jpeg"

    thumb_path = frames_dir / job_id / "thumbs" / f"{first['frame_id']}.jpg"
    assert thumb_path.is_file()
    tw, th = read_image_dimensions(thumb_path)
    assert max(tw, th) <= 600
    assert max(tw, th) >= 500
    # Original remains untouched at native 1280x720
    orig_path = frames_dir / job_id / first["filename"]
    assert read_image_dimensions(orig_path) == (1280, 720)


def test_job_cancel_and_retry_lifecycle(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    sample_video = tmp_path / "cancel_retry.mp4"
    _generate_test_video(sample_video, width=1280, height=720, duration=1.5)

    upload_resp = client.post(
        "/api/videos/upload",
        files={"file": ("cancel_retry.mp4", sample_video.read_bytes(), "video/mp4")},
    )
    assert upload_resp.status_code == 201
    job_id = upload_resp.json()["job_id"]

    # Pre-signal cancellation on queued run and confirm cancel + retry endpoints cleanly transition
    start_resp = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": 4.0, "include_keyframes": True, "image_format": "png"},
    )
    assert start_resp.status_code == 202

    cancel_resp = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200
    cancel_body = cancel_resp.json()
    # Depending on scheduling race, either cancelled before finish or completed if tiny clip finished first
    if cancel_body["status"] == "cancelled":
        assert cancel_body["cancelled"] is True
        assert cancel_body["can_retry"] is True
        assert JOB_QUEUE.is_cancelled(job_id) is True

    # Retry cleanly re-enqueues without re-uploading video
    retry_resp = client.post(f"/api/jobs/{job_id}/retry")
    assert retry_resp.status_code == 202

    final_prog = None
    for _ in range(80):
        final_prog = client.get(f"/api/jobs/{job_id}/progress").json()
        if final_prog["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert final_prog is not None
    assert final_prog["status"] == "completed", final_prog.get("error")
    assert final_prog["progress"] == 100
