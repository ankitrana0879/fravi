"""Tests for one-click Try Demo endpoint and preloaded interactive showcase."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.routes import albums as albums_route
from app.routes import demo as demo_route
from app.routes import extract as extract_route
from app.routes import health as health_route
from app.routes import upload as upload_route

client = TestClient(app)


def _patch_storage(monkeypatch, tmp_path: Path) -> None:
    uploads_dir = tmp_path / "uploads"
    jobs_dir = tmp_path / "jobs"
    frames_dir = tmp_path / "frames"
    albums_dir = tmp_path / "albums"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    albums_dir.mkdir(parents=True, exist_ok=True)

    for module in (config, health_route, upload_route, extract_route, albums_route, demo_route):
        if hasattr(module, "UPLOADS_DIR"):
            monkeypatch.setattr(module, "UPLOADS_DIR", uploads_dir)
        if hasattr(module, "JOBS_DIR"):
            monkeypatch.setattr(module, "JOBS_DIR", jobs_dir)
        if hasattr(module, "FRAMES_DIR"):
            monkeypatch.setattr(module, "FRAMES_DIR", frames_dir)
        if hasattr(module, "ALBUMS_DIR"):
            monkeypatch.setattr(module, "ALBUMS_DIR", albums_dir)

    extract_route._PROGRESS_STORE.clear()


def test_demo_load_provides_instant_frames_video_and_album(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    res = client.post("/api/demo/load")
    assert res.status_code == 201
    payload = res.json()

    upload = payload["upload"]
    progress = payload["progress"]
    frames = payload["frames"]
    album = payload["album"]

    job_id = upload["job_id"]
    assert progress["status"] == "completed"
    assert progress["frames_extracted"] == 180
    assert progress["kept_frames"] == 38
    assert progress["duration_seconds"] == 45.0
    assert progress["resolution_verified"] is True
    assert progress["video_resolution"] == {"width": 1280, "height": 720}

    assert frames["kept_frames"] == 38
    assert len(frames["frames"]) == 38
    assert album["returned_count"] > 0
    assert len(album["sections"]) >= 1

    # Verify zero biometric templates persisted in demo manifest/frames
    for frame in frames["frames"]:
        main_face = (frame.get("face_analysis") or {}).get("main_face")
        if main_face is not None:
            assert main_face["landmarks_468"] == []

    # Verify live frame, thumbnail, video, ZIP export & album regeneration all work on demo job
    first_frame = frames["frames"][0]
    img_res = client.get(first_frame["url"])
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/")

    thumb_res = client.get(first_frame["thumbnail_url"])
    assert thumb_res.status_code == 200

    video_res = client.get(f"/api/jobs/{job_id}/video")
    assert video_res.status_code == 200

    zip_res = client.get(f"/api/albums/{album['album_id']}/download.zip")
    assert zip_res.status_code == 200
    assert len(zip_res.content) > 500

    regen = client.post(
        f"/api/albums/{album['album_id']}/regenerate",
        json={"poses": ["jawline_angle"], "match_mode": "AND", "limit": 20, "use_llm": False},
    )
    assert regen.status_code == 201
    assert regen.json()["used_cached_analysis"] is True
    assert regen.json()["returned_count"] >= 1
