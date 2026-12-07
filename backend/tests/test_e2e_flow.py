"""Full end-to-end API integration test: Upload -> Extract -> Score/Vibe -> Album -> ZIP -> Purge."""

from __future__ import annotations

import io
import subprocess
import time
import zipfile
from pathlib import Path

from app import config
from app.main import app
from app.routes import albums as albums_route
from app.routes import demo as demo_route
from app.routes import extract as extract_route
from app.routes import health as health_route
from app.routes import privacy as privacy_route
from app.routes import upload as upload_route
from fastapi.testclient import TestClient

from services.extraction import check_ffmpeg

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


def _create_rich_clip(dest: Path) -> None:
    status = check_ffmpeg()
    assert status.available and status.binary_path, "FFmpeg is required for E2E test"

    cmd = [
        status.binary_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=640x360:rate=24",
        "-t",
        "2.0",
        "-g",
        "12",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Video synthesis failed: {proc.stderr}"


def test_full_upload_to_album_export_and_purge_e2e(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    video_path = tmp_path / "e2e_input.mp4"
    _create_rich_clip(video_path)

    # 1. Upload video
    with video_path.open("rb") as fh:
        up_res = client.post(
            "/api/videos/upload",
            files={"file": ("e2e_input.mp4", fh, "video/mp4")},
        )
    assert up_res.status_code == 201
    job_id = up_res.json()["job_id"]

    # 2. Start extraction & analysis pipeline
    ex_res = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": 2.0, "image_format": "jpg", "include_keyframes": True},
    )
    assert ex_res.status_code == 202

    # 3. Poll progress until terminal state
    deadline = time.time() + 30.0
    final_prog = None
    while time.time() < deadline:
        prog = client.get(f"/api/jobs/{job_id}/progress").json()
        if prog["status"] in {"completed", "failed"}:
            final_prog = prog
            break
        time.sleep(0.15)

    assert final_prog is not None
    assert final_prog["status"] == "completed", f"Extraction failed: {final_prog}"
    assert final_prog["resolution_verified"] is True
    assert final_prog["video_resolution"] == {"width": 640, "height": 360}
    assert final_prog["orientation"] == "horizontal"

    # 4. Fetch frames & thumbnails
    frames_res = client.get(f"/api/jobs/{job_id}/frames")
    assert frames_res.status_code == 200
    frames_payload = frames_res.json()
    assert frames_payload["total_frames"] >= 2
    assert frames_payload["kept_frames"] >= 1

    first_frame = frames_payload["frames"][0]
    assert client.get(first_frame["url"]).status_code == 200
    assert client.get(first_frame["thumbnail_url"]).status_code == 200

    # 5. Re-score fire weights dynamically (cached, zero re-extraction)
    rescore = client.post(
        f"/api/jobs/{job_id}/rescore",
        json={
            "technical_quality": 0.35,
            "composition": 0.25,
            "lighting": 0.20,
            "expression": 0.10,
            "pose_confidence": 0.05,
            "laion_aesthetic": 0.05,
            "jawline": 0.0,
            "include_jawline": False,
        },
    )
    assert rescore.status_code == 200

    # 6. Build album via POST /albums + custom vibe
    album_res = client.post(
        "/albums",
        json={
            "job_id": job_id,
            "poses": [],
            "expressions": [],
            "custom_text": "clean boy vibes",
            "match_mode": "OR",
            "limit": 20,
            "strictness": 20,
            "use_llm": False,
        },
    )
    assert album_res.status_code == 201
    album = album_res.json()
    album_id = album["album_id"]
    assert album["returned_count"] >= 1

    # 7. Regenerate album with cached analysis
    regen = client.post(
        f"/api/albums/{album_id}/regenerate",
        json={
            "poses": [],
            "expressions": [],
            "min_fire_score": 10.0,
            "match_mode": "OR",
            "limit": 10,
            "enforce_diversity": True,
            "use_llm": False,
        },
    )
    assert regen.status_code == 201
    regen_id = regen.json()["album_id"]
    assert regen.json()["used_cached_analysis"] is True

    # 8. Download ZIP export & verify non-empty valid ZIP image archive
    zip_res = client.get(f"/api/albums/{regen_id}/download.zip")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content), "r") as zf:
        names = zf.namelist()
        assert len(names) >= 1

    # 9. Purge all data cleanly
    purge = client.delete("/api/privacy/purge")
    assert purge.status_code == 200
    assert purge.json()["biometric_templates_remaining"] == 0
    assert purge.json()["deleted_videos"] >= 1
