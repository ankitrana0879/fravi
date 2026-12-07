"""Tests for persisted job state and recovery across simulated server restarts."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.routes import extract as extract_route
from app.routes import upload as upload_route
from tests.test_api import _generate_test_video, _patch_storage

client = TestClient(app)


def test_job_survives_simulated_restart_and_recovers(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAVI_LIGHTWEIGHT_MODE", "1")
    uploads_dir, jobs_dir, frames_dir = _patch_storage(monkeypatch, tmp_path)

    sample_video = tmp_path / "restart_clip.mp4"
    _generate_test_video(sample_video, width=640, height=480, duration=1.5)

    upload_resp = client.post(
        "/api/videos/upload",
        files={"file": ("restart_clip.mp4", sample_video.read_bytes(), "video/mp4")},
    )
    assert upload_resp.status_code == 201
    job_id = upload_resp.json()["job_id"]
    job_file = jobs_dir / f"{job_id}.json"

    # Simulate an active job that was persisted mid-flight before a server restart.
    raw = json.loads(job_file.read_text(encoding="utf-8"))
    raw["status"] = "extracting_fps"
    raw["extraction"] = {
        "job_id": job_id,
        "status": "extracting_fps",
        "progress": 24,
        "message": "pulling frames…",
        "frames_extracted": 3,
        "sample_fps": 2.0,
        "image_format": "jpg",
        "can_retry": False,
    }
    job_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    # Clear in-memory progress store to simulate a fresh process boot.
    with extract_route._PROGRESS_LOCK:
        extract_route._PROGRESS_STORE.clear()

    # GET /api/jobs/{id} and /progress must return real persisted state, never 404.
    job_resp = client.get(f"/api/jobs/{job_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "extracting_fps"

    prog_resp = client.get(f"/api/jobs/{job_id}/progress")
    assert prog_resp.status_code == 200
    assert prog_resp.json()["status"] == "extracting_fps"
    assert prog_resp.json()["progress"] == 24

    # Startup scan with auto_resume=False marks unfinished jobs as "interrupted".
    outcomes = extract_route.recover_unfinished_jobs_on_startup(auto_resume=False)
    assert outcomes.get(job_id) == "interrupted"

    interrupted_resp = client.get(f"/api/jobs/{job_id}")
    assert interrupted_resp.status_code == 200
    assert interrupted_resp.json()["status"] == "interrupted"
    assert interrupted_resp.json()["extraction"]["can_retry"] is True

    # Reset back to active and run startup scan with auto_resume=True -> completes.
    raw = json.loads(job_file.read_text(encoding="utf-8"))
    raw["status"] = "extracting_fps"
    raw["extraction"]["status"] = "extracting_fps"
    job_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    with extract_route._PROGRESS_LOCK:
        extract_route._PROGRESS_STORE.clear()

    outcomes_resume = extract_route.recover_unfinished_jobs_on_startup(auto_resume=True)
    assert outcomes_resume.get(job_id) == "resumed"

    final_state = None
    for _ in range(120):
        r = client.get(f"/api/jobs/{job_id}/progress")
        assert r.status_code == 200
        final_state = r.json()
        if final_state["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert final_state is not None
    assert final_state["status"] == "completed", final_state.get("error")
    assert (frames_dir / job_id / "manifest.json").is_file()
