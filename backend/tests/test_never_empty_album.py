"""Regression tests ensuring valid videos (including 4K 8s and dark/empty/multi clips) never yield 0-frame albums."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from app import config
from app.main import app
from app.routes import albums as albums_route
from app.routes import demo as demo_route
from app.routes import extract as extract_route
from app.routes import health as health_route
from app.routes import privacy as privacy_route
from app.routes import upload as upload_route
from fastapi.testclient import TestClient

from services.extraction import check_ffmpeg, read_image_dimensions
from services.scoring import AlbumQuerySpec, query_album_frames

client = TestClient(app)


def _patch_storage(monkeypatch, tmp_path: Path) -> None:
    uploads_dir = tmp_path / "uploads"
    jobs_dir = tmp_path / "jobs"
    frames_dir = tmp_path / "frames"
    albums_dir = tmp_path / "albums"
    for d in (uploads_dir, jobs_dir, frames_dir, albums_dir):
        d.mkdir(parents=True, exist_ok=True)

    for module in (
        config,
        health_route,
        upload_route,
        extract_route,
        albums_route,
        privacy_route,
        demo_route,
    ):
        if hasattr(module, "UPLOADS_DIR"):
            monkeypatch.setattr(module, "UPLOADS_DIR", uploads_dir)
        if hasattr(module, "JOBS_DIR"):
            monkeypatch.setattr(module, "JOBS_DIR", jobs_dir)
        if hasattr(module, "FRAMES_DIR"):
            monkeypatch.setattr(module, "FRAMES_DIR", frames_dir)
        if hasattr(module, "ALBUMS_DIR"):
            monkeypatch.setattr(module, "ALBUMS_DIR", albums_dir)

    extract_route._PROGRESS_STORE.clear()


def _render_synthetic_clip(
    dest: Path,
    *,
    width: int,
    height: int,
    duration: float,
    luma_base: int = 120,
    people_count: int = 1,
    soft_blur: bool = False,
) -> None:
    """Synthesize real MP4 clips with varied brightness, aspect ratios, durations, and subjects."""
    status = check_ffmpeg()
    assert status.available and status.binary_path, "FFmpeg required for test video creation"

    total_frames = max(6, int(round(duration * 12)))
    frames_dir = dest.parent / f"_synth_{dest.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    for i in range(total_frames):
        img = np.full((height, width, 3), luma_base, dtype=np.uint8)
        # Subtle motion across frames so timestamps show distinct diversity
        dx = int((width * 0.08) * np.sin((i / max(1, total_frames)) * np.pi * 2))

        for p_idx in range(people_count):
            offset_x = 0 if people_count == 1 else int((p_idx - (people_count - 1) / 2.0) * width * 0.28)
            cx = max(width // 6, min(width - width // 6, width // 2 + dx + offset_x))
            cy = int(height * 0.36)
            r = max(18, min(width, height) // 10)
            face_col = min(230, luma_base + 55)
            cv2.circle(img, (cx, cy), r, (face_col - 25, face_col - 10, face_col), -1)
            cv2.circle(img, (cx - r // 3, cy - r // 5), max(3, r // 8), (30, 30, 35), -1)
            cv2.circle(img, (cx + r // 3, cy - r // 5), max(3, r // 8), (30, 30, 35), -1)
            cv2.ellipse(img, (cx, cy + r // 3), (r // 3, max(2, r // 7)), 0, 10, 170, (45, 35, 35), 2)
            # Crisp shoulder/torso block
            cv2.rectangle(
                img,
                (cx - int(r * 1.4), cy + r),
                (cx + int(r * 1.4), min(height - 10, cy + int(r * 3.8))),
                (min(220, luma_base + 25), min(220, luma_base + 35), min(220, luma_base + 60)),
                -1,
            )

        # Scenic detail so even no-person video isn't solid flat zeros
        cv2.putText(
            img,
            f"CLIP {dest.stem} F{i:02d}",
            (max(16, width // 14), max(40, height - height // 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, min(width, height) / 720.0),
            (min(240, luma_base + 70), min(240, luma_base + 70), min(240, luma_base + 70)),
            2,
            cv2.LINE_AA,
        )
        if soft_blur:
            img = cv2.GaussianBlur(img, (15, 15), 4.0)

        cv2.imwrite(str(frames_dir / f"f_{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    cmd = [
        status.binary_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        "12",
        "-i",
        str(frames_dir / "f_%04d.jpg"),
        "-t",
        str(duration),
        "-g",
        "12",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"FFmpeg clip creation failed: {proc.stderr}"


def _run_upload_to_album(video_path: Path, sample_fps: float = 4.0) -> tuple[dict, dict, dict]:
    with video_path.open("rb") as fh:
        up = client.post("/api/videos/upload", files={"file": (video_path.name, fh, "video/mp4")})
    assert up.status_code == 201
    job_id = up.json()["job_id"]

    ex = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": sample_fps, "image_format": "jpg", "include_keyframes": True},
    )
    assert ex.status_code == 202

    deadline = time.time() + 60.0
    prog = None
    while time.time() < deadline:
        cur = client.get(f"/api/jobs/{job_id}/progress").json()
        if cur["status"] in {"completed", "failed"}:
            prog = cur
            break
        time.sleep(0.15)

    assert prog is not None and prog["status"] == "completed", f"Job failed: {prog}"
    frames = client.get(f"/api/jobs/{job_id}/frames").json()
    album = client.post(
        "/albums",
        json={"job_id": job_id, "poses": [], "expressions": [], "limit": 30, "use_llm": False},
    ).json()
    return prog, frames, album


def test_4k_8s_regression_never_returns_zero_bangers(monkeypatch, tmp_path: Path) -> None:
    """Reproduce moody/soft 4K 8s (3840x2160, ~35 frames) regression and assert full pipeline output."""
    _patch_storage(monkeypatch, tmp_path)

    clip_4k = tmp_path / "4k_8s_soft_dark.mp4"
    # Mean luma ~32 + Gaussian soft bokeh matches the exact prior failure mode where all 35 frames dropped
    _render_synthetic_clip(
        clip_4k,
        width=3840,
        height=2160,
        duration=8.0,
        luma_base=30,
        people_count=1,
        soft_blur=True,
    )

    prog, frames, album = _run_upload_to_album(clip_4k, sample_fps=4.0)

    assert prog["video_resolution"] == {"width": 3840, "height": 2160}
    assert prog["resolution_verified"] is True
    assert frames["total_frames"] >= 30
    assert frames["kept_frames"] >= 15
    assert frames["banger_count"] >= 8
    assert frames["peak_fire_score"] >= 50.0
    assert len(frames["stage_logs"]) >= 6

    # Confirm original downloaded frame stays native 3840x2160
    first_frame_file = Path(config.FRAMES_DIR / prog["job_id"] / frames["frames"][0]["filename"])
    assert read_image_dimensions(first_frame_file) == (3840, 2160)

    assert album["status"] == "ok"
    assert album["returned_count"] >= 8
    assert all(rf["overall_fire_score"] > 0 for rf in album["ranked_frames"])

    # Even with impossibly strict filters, Tier 2 fallback returns >= 8 "closest vibes" frames
    strict_album = client.post(
        "/albums",
        json={
            "job_id": prog["job_id"],
            "poses": ["front_double_biceps"],
            "min_jawline_score": 99.0,
            "match_mode": "AND",
            "limit": 20,
            "use_llm": False,
        },
    ).json()
    assert strict_album["status"] == "ok"
    assert strict_album["returned_count"] >= 8
    assert strict_album["fallback_tier"] == 2
    assert "closest" in (strict_album["fallback_message"] or "").lower()


@pytest.mark.parametrize(
    "case_name,width,height,duration,luma,people,min_expected_album",
    [
        ("vertical_selfie", 720, 1280, 3.0, 125, 1, 8),
        ("horizontal_clip", 1280, 720, 3.0, 130, 1, 8),
        ("dark_video", 960, 540, 3.0, 18, 1, 8),
        ("no_person_video", 960, 540, 3.0, 115, 0, 8),
        ("multi_person_video", 1280, 720, 3.0, 130, 3, 8),
        ("very_short_2s_clip", 960, 540, 2.0, 120, 1, 8),
    ],
)
def test_diverse_valid_videos_always_return_nonempty_album(
    monkeypatch,
    tmp_path: Path,
    case_name: str,
    width: int,
    height: int,
    duration: float,
    luma: int,
    people: int,
    min_expected_album: int,
) -> None:
    _patch_storage(monkeypatch, tmp_path)
    clip = tmp_path / f"{case_name}.mp4"
    _render_synthetic_clip(
        clip,
        width=width,
        height=height,
        duration=duration,
        luma_base=luma,
        people_count=people,
    )

    prog, frames, album = _run_upload_to_album(clip, sample_fps=4.0)
    assert prog["status"] == "completed"
    assert frames["kept_frames"] >= min(min_expected_album, frames["total_frames"])
    assert frames["peak_fire_score"] > 0.0
    assert frames["banger_count"] >= min(min_expected_album, frames["total_frames"])
    assert album["status"] == "ok"
    assert album["returned_count"] >= min(min_expected_album, frames["total_frames"])


def test_tier3_and_tier4_catastrophic_fallbacks() -> None:
    """Verify Tier 3 (no AI fire_score_data) and Tier 4 (no quality metrics) still rank sensibly."""
    raw_items = [
        {
            "frame_id": f"f{i}",
            "filename": f"f{i}.jpg",
            "timestamp_seconds": float(i),
            "kept": False,
            "quality_score": 0.0,
            "metrics": {"laplacian_variance": float(i * 10)},
        }
        for i in range(12)
    ]
    tier4 = query_album_frames(
        "job_t4",
        [],
        AlbumQuerySpec(limit=10),
        all_manifest_frames=raw_items,
    )
    assert tier4.status == "ok"
    assert tier4.fallback_tier == 4
    assert tier4.returned_count >= 8

    tech_items = [
        {
            "frame_id": f"t{i}",
            "filename": f"t{i}.jpg",
            "timestamp_seconds": float(i),
            "kept": True,
            "quality_score": 50.0 + i * 3.0,
            "metrics": {"exposure_score": 60.0 + i, "laplacian_variance": 120.0},
        }
        for i in range(10)
    ]
    tier3 = query_album_frames("job_t3", tech_items, AlbumQuerySpec(limit=10))
    assert tier3.status == "ok"
    assert tier3.fallback_tier == 3
    assert tier3.returned_count >= 8
    assert tier3.ranked_frames[0].frame_id == "t9"
