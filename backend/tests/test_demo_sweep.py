"""Full 3-video end-to-end demo sweep: vertical selfie, horizontal clip, and dark clip."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from app import config
from app.main import app
from app.routes import albums as albums_route
from app.routes import extract as extract_route
from app.routes import health as health_route
from app.routes import upload as upload_route
from fastapi.testclient import TestClient

from services.extraction import read_image_dimensions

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


def _generate_clip(path: Path, *, width: int, height: int, luma: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 12.0, (width, height))
    assert writer.isOpened()
    for i in range(24):
        frame = np.full((height, width, 3), luma, dtype=np.uint8)
        cx = int(width * 0.5) + (i % 5) * 4
        cy = int(height * 0.4)
        cv2.circle(
            frame,
            (cx, cy),
            max(18, min(width, height) // 10),
            (min(255, luma + 60), min(255, luma + 45), min(255, luma + 35)),
            -1,
        )
        writer.write(frame)
    writer.release()


@pytest.mark.parametrize(
    "name,width,height,luma",
    [
        ("vertical_selfie", 720, 1280, 125),
        ("horizontal_clip", 1280, 720, 130),
        ("dark_clip", 960, 540, 22),
    ],
)
def test_three_video_demo_sweep_all_vibes_rules_and_downloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    width: int,
    height: int,
    luma: int,
) -> None:
    _patch_storage(monkeypatch, tmp_path)
    clip_path = tmp_path / f"{name}.mp4"
    _generate_clip(clip_path, width=width, height=height, luma=luma)

    up = client.post(
        "/api/videos/upload",
        files={"file": (clip_path.name, clip_path.read_bytes(), "video/mp4")},
    )
    assert up.status_code == 201
    job_id = up.json()["job_id"]

    ext = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": 4.0, "include_keyframes": True, "image_format": "png"},
    )
    assert ext.status_code == 202

    with client.stream("GET", f"/api/jobs/{job_id}/stream") as stream_resp:
        assert stream_resp.status_code == 200
        for _ in stream_resp.iter_lines():
            pass

    prog = client.get(f"/api/jobs/{job_id}/progress").json()
    assert prog["status"] == "completed"

    vibe_payloads = [
        {"poses": [], "expressions": [], "custom_text": None, "album_title": "Best of everything"},
        {
            "poses": ["looking_at_camera", "three_quarter", "head_tilt"],
            "expressions": ["smiling", "soft smile", "smirk"],
            "custom_text": None,
            "album_title": "Looking good",
        },
        {
            "poses": ["flexed_arms", "biceps_flexed"],
            "expressions": [],
            "custom_text": "make my arms look defined",
            "album_title": "Gym pics",
        },
        {
            "poses": ["head_tilt", "looking_away", "over_the_shoulder"],
            "expressions": ["soft smile", "smiling"],
            "custom_text": "soft girl aesthetic",
            "album_title": "Aesthetic",
        },
        {
            "poses": ["looking_away", "over_the_shoulder", "walking"],
            "expressions": ["laughing", "smiling"],
            "custom_text": None,
            "album_title": "Candid",
        },
        {
            "poses": ["side_profile", "three_quarter"],
            "expressions": [],
            "min_jawline_score": 55,
            "custom_text": None,
            "album_title": "Jawline",
        },
        {"poses": [], "expressions": [], "custom_text": "eyes open and not blurry"},
    ]

    last_album = None
    for payload in vibe_payloads:
        alb_resp = client.post(
            "/api/albums",
            json={"job_id": job_id, "match_mode": "OR", "limit": 24, "use_llm": False, **payload},
        )
        assert alb_resp.status_code == 201
        alb = alb_resp.json()
        assert alb["returned_count"] >= 8
        assert len(alb["ranked_frames"]) >= 8
        last_album = alb

    assert last_album is not None
    # Verify original-resolution download
    first_frame = last_album["ranked_frames"][0]
    dl_resp = client.get(f"{first_frame['url']}?download=1")
    assert dl_resp.status_code == 200
    dl_file = tmp_path / "dl.png"
    dl_file.write_bytes(dl_resp.content)
    assert read_image_dimensions(dl_file) == (width, height)

    # Verify ZIP download
    zip_resp = client.get(f"/api/albums/{last_album['album_id']}/download.zip")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        assert len(zf.namelist()) >= 8


def test_five_consecutive_videos_unlimited_and_no_auth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Confirm anyone can process 5 videos in a row with zero auth/credit limits."""
    _patch_storage(monkeypatch, tmp_path)
    clip_path = tmp_path / "loop.mp4"
    _generate_clip(clip_path, width=640, height=480, luma=120)
    raw = clip_path.read_bytes()

    for i in range(5):
        up = client.post(
            "/api/videos/upload",
            files={"file": (f"loop_{i}.mp4", raw, "video/mp4")},
        )
        assert up.status_code == 201
        jid = up.json()["job_id"]
        ext = client.post(
            f"/api/videos/{jid}/extract",
            json={"sample_fps": 2.0, "image_format": "jpg"},
        )
        assert ext.status_code == 202
