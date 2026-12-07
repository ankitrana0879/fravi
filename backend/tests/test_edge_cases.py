"""Tests for edge-case handling: orientation, trimming, corrupted media, formats, and clip notices."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from app import config
from app.main import app
from app.routes import albums as albums_route
from app.routes import extract as extract_route
from app.routes import health as health_route
from app.routes import upload as upload_route
from fastapi.testclient import TestClient

from services.extraction import check_ffmpeg, compute_orientation, extract_frames, probe_video

client = TestClient(app)


def _patch_storage(monkeypatch, tmp_path: Path) -> tuple[Path, Path, Path]:
    uploads_dir = tmp_path / "uploads"
    jobs_dir = tmp_path / "jobs"
    frames_dir = tmp_path / "frames"
    albums_dir = tmp_path / "albums"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    albums_dir.mkdir(parents=True, exist_ok=True)

    for module in (config, health_route, upload_route, extract_route, albums_route):
        if hasattr(module, "UPLOADS_DIR"):
            monkeypatch.setattr(module, "UPLOADS_DIR", uploads_dir)
        if hasattr(module, "JOBS_DIR"):
            monkeypatch.setattr(module, "JOBS_DIR", jobs_dir)
        if hasattr(module, "FRAMES_DIR"):
            monkeypatch.setattr(module, "FRAMES_DIR", frames_dir)
        if hasattr(module, "ALBUMS_DIR"):
            monkeypatch.setattr(module, "ALBUMS_DIR", albums_dir)

    extract_route._PROGRESS_STORE.clear()
    return uploads_dir, jobs_dir, frames_dir


def _generate_test_video(dest: Path, width: int, height: int, duration: float = 1.5) -> None:
    status = check_ffmpeg()
    assert status.available and status.binary_path, "FFmpeg must be available"

    cmd = [
        status.binary_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate=30",
        "-t",
        str(duration),
        "-g",
        "15",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"FFmpeg video synth failed: {proc.stderr}"


def test_orientation_detection_vertical_horizontal_square(tmp_path: Path) -> None:
    assert compute_orientation(1080, 1920) == "vertical"
    assert compute_orientation(1920, 1080) == "horizontal"
    assert compute_orientation(1080, 1080) == "square"

    vert_path = tmp_path / "vertical.mp4"
    horiz_path = tmp_path / "horizontal.mp4"
    _generate_test_video(vert_path, width=360, height=640, duration=0.8)
    _generate_test_video(horiz_path, width=640, height=360, duration=0.8)

    vert_meta = probe_video(vert_path)
    horiz_meta = probe_video(horiz_path)

    assert vert_meta.orientation == "vertical"
    assert vert_meta.width == 360 and vert_meta.height == 640
    assert horiz_meta.orientation == "horizontal"
    assert horiz_meta.width == 640 and horiz_meta.height == 360


def test_long_video_is_capped_and_trimmed(tmp_path: Path) -> None:
    long_video = tmp_path / "long_clip.mp4"
    _generate_test_video(long_video, width=320, height=240, duration=2.5)

    out_dir = tmp_path / "out"
    res = extract_frames(
        video_path=long_video,
        output_dir=out_dir,
        video_id="trimtest",
        sample_fps=2.0,
        include_keyframes=False,
        image_format="jpg",
        max_duration_seconds=1.0,
    )

    assert res.was_trimmed is True
    assert res.trimmed_to_seconds == 1.0
    assert res.video_metadata.duration_seconds >= 2.0
    assert len(res.frames) >= 1
    assert all(f.timestamp_seconds <= 1.2 for f in res.frames)


def test_corrupted_video_returns_retryable_failed_status(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    upload_res = client.post(
        "/api/videos/upload",
        files={"file": ("broken.mp4", b"not-a-real-mp4-stream-just-garbage-bytes", "video/mp4")},
    )
    assert upload_res.status_code == 201
    job_id = upload_res.json()["job_id"]

    start_res = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": 2, "image_format": "jpg", "include_keyframes": False},
    )
    assert start_res.status_code == 202

    deadline = time.time() + 10.0
    final_prog = None
    while time.time() < deadline:
        prog = client.get(f"/api/videos/{job_id}/progress").json()
        if prog["status"] in {"completed", "failed"}:
            final_prog = prog
            break
        time.sleep(0.1)

    assert final_prog is not None
    assert final_prog["status"] == "failed"
    assert final_prog["can_retry"] is True
    assert final_prog["error"]
    assert "corrupted" in final_prog["error"].lower() or "unreadable" in final_prog["error"].lower()


def test_unsupported_format_friendly_message(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    res = client.post(
        "/api/videos/upload",
        files={"file": ("clip.avi", b"fake-avi-bytes", "video/x-msvideo")},
    )
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "Unsupported file format" in detail
    assert "bestie" in detail.lower()


def test_build_edge_notices_all_conditions() -> None:
    notices = extract_route._build_edge_notices(
        total_frames=10,
        kept_count=4,
        discard_breakdown={"underexposed": 6, "blurry": 6},
        faces_detected_frames=0,
        poses_detected_frames=0,
        multi_person_frames=3,
        orientation="vertical",
        duration_seconds=140.0,
        was_trimmed=True,
        trimmed_to_seconds=90.0,
    )
    by_code = {n.code: n for n in notices}

    assert "trimmed_long_video" in by_code
    assert "90s" in by_code["trimmed_long_video"].message

    assert "very_dark" in by_code
    assert "cave at 3am" in by_code["very_dark"].message

    assert "very_shaky" in by_code
    assert "stabilize check" in by_code["very_shaky"].message

    assert "no_people" in by_code
    assert "blank wall" in by_code["no_people"].message

    assert "multiple_people" in by_code
    assert "whole squad" in by_code["multiple_people"].message

    assert "orientation" in by_code
    assert "vertical" in by_code["orientation"].message.lower()
