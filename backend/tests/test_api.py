"""API and FFmpeg native-resolution extraction tests."""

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

from services.extraction import check_ffmpeg, probe_video, read_image_dimensions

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


def _generate_test_video(dest: Path, width: int = 1280, height: int = 720, duration: float = 1.5) -> None:
    status = check_ffmpeg()
    assert status.available and status.binary_path, "FFmpeg must be available for extraction tests"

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
    assert proc.returncode == 0, f"Failed to synthesize test video: {proc.stderr}"


def test_health_endpoint(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "fravi-api"
    assert payload["max_upload_mb"] == 500
    assert payload["allowed_formats"] == ["MOV", "MP4", "WEBM"]
    assert payload["storage_ready"] is True
    assert payload["ffmpeg"]["available"] is True

    root_health = client.get("/health")
    assert root_health.status_code == 200


def test_upload_valid_mp4_mov_webm(monkeypatch, tmp_path: Path) -> None:
    uploads_dir, jobs_dir, _ = _patch_storage(monkeypatch, tmp_path)

    for ext, mime in [
        ("mp4", "video/mp4"),
        ("mov", "video/quicktime"),
        ("webm", "video/webm"),
    ]:
        data = b"fake-video-stream-payload"
        response = client.post(
            "/api/videos/upload",
            files={"file": (f"sample.{ext}", data, mime)},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["job_id"]
        assert body["filename"] == f"sample.{ext}"
        assert body["format"] == ext.upper()
        assert body["size_bytes"] == len(data)
        assert body["status"] == "uploaded"

        stored_file = uploads_dir / body["stored_filename"]
        job_file = jobs_dir / f"{body['job_id']}.json"
        assert stored_file.is_file()
        assert stored_file.read_bytes() == data
        assert job_file.is_file()

        job_lookup = client.get(f"/api/jobs/{body['job_id']}")
        assert job_lookup.status_code == 200
        assert job_lookup.json()["original_filename"] == f"sample.{ext}"


def test_upload_rejects_invalid_format(monkeypatch, tmp_path: Path) -> None:
    _patch_storage(monkeypatch, tmp_path)

    response = client.post(
        "/api/videos/upload",
        files={"file": ("clip.avi", b"not-allowed", "video/x-msvideo")},
    )
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_upload_rejects_disguised_non_video_magic_bytes(monkeypatch, tmp_path: Path) -> None:
    uploads_dir, _, _ = _patch_storage(monkeypatch, tmp_path)

    for fname, payload in [
        ("fake.mp4", b"%PDF-1.7\nfake pdf content"),
        ("fake.mov", b"<!DOCTYPE html><html>not a video</html>"),
        ("fake.webm", b"\x89PNG\r\n\x1a\nfake png"),
    ]:
        response = client.post(
            "/api/videos/upload",
            files={"file": (fname, payload, "video/mp4")},
        )
        assert response.status_code == 400
        assert "valid video stream" in response.json()["detail"].lower()
    assert list(uploads_dir.iterdir()) == []


def test_upload_rejects_empty_file(monkeypatch, tmp_path: Path) -> None:
    uploads_dir, _, _ = _patch_storage(monkeypatch, tmp_path)

    response = client.post(
        "/api/videos/upload",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert list(uploads_dir.iterdir()) == []


def test_upload_rejects_oversized_file(monkeypatch, tmp_path: Path) -> None:
    uploads_dir, _, _ = _patch_storage(monkeypatch, tmp_path)
    monkeypatch.setattr(upload_route, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(upload_route, "STREAM_CHUNK_BYTES", 4)

    response = client.post(
        "/api/videos/upload",
        files={"file": ("too-big.mp4", b"0123456789abcdef", "video/mp4")},
    )
    assert response.status_code == 413
    assert "upload limit" in response.json()["detail"].lower()
    assert list(uploads_dir.iterdir()) == []


def test_extraction_pipeline_native_resolution_png(monkeypatch, tmp_path: Path) -> None:
    _, _, frames_dir = _patch_storage(monkeypatch, tmp_path)

    sample_video = tmp_path / "native_1280x720.mp4"
    _generate_test_video(sample_video, width=1280, height=720, duration=1.5)
    source_meta = probe_video(sample_video)
    assert (source_meta.width, source_meta.height) == (1280, 720)

    upload_resp = client.post(
        "/api/videos/upload",
        files={"file": ("native_1280x720.mp4", sample_video.read_bytes(), "video/mp4")},
    )
    assert upload_resp.status_code == 201
    job_id = upload_resp.json()["job_id"]

    start_resp = client.post(f"/api/videos/{job_id}/extract")
    assert start_resp.status_code == 202

    progress_data = None
    for _ in range(300):
        prog_resp = client.get(f"/api/jobs/{job_id}/progress")
        assert prog_resp.status_code == 200
        progress_data = prog_resp.json()
        if progress_data["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert progress_data is not None
    assert progress_data["status"] == "completed", progress_data.get("error")
    assert progress_data["progress"] == 100
    assert progress_data["resolution_verified"] is True
    assert progress_data["video_resolution"] == {"width": 1280, "height": 720}
    assert progress_data["fps_frame_count"] >= 6
    assert progress_data["keyframe_count"] >= 3

    frames_resp = client.get(f"/api/jobs/{job_id}/frames")
    assert frames_resp.status_code == 200
    frames_payload = frames_resp.json()
    assert frames_payload["resolution_verified"] is True
    assert frames_payload["total_frames"] == len(frames_payload["frames"])
    assert frames_payload["kept_frames"] >= 1
    assert (
        frames_payload["kept_frames"] + frames_payload["discarded_frames"] == frames_payload["total_frames"]
    )
    assert frames_payload["no_face_frames"] == frames_payload["kept_frames"]
    assert any(frame["is_keyframe"] for frame in frames_payload["frames"])

    for frame in frames_payload["frames"]:
        assert frame["video_id"] == job_id
        assert frame["width"] == 1280
        assert frame["height"] == 720
        assert frame["format"] == "png"
        assert 0.0 <= frame["quality_score"] <= 100.0
        assert frame["metrics"] is not None
        assert len(frame["phash"]) == 16
        if frame["kept"]:
            assert frame["face_analysis"] is not None
            assert frame["face_analysis"]["has_face"] is False
            assert frame["face_analysis"]["eligible_for_body_pose"] is True
            assert frame["body_pose"] is not None
            assert frame["body_pose"]["has_pose"] is False
            assert frame["pose_tags"] is not None
            assert frame["pose_tags"]["tags"] == []
            assert frame["hand_gestures"] is not None
            assert frame["hand_gestures"]["has_hands"] is False
            assert frame["upper_body_angles"] is not None
            assert frame["upper_body_angles"]["available"] is False
            assert frame["gym_fit_poses"] is not None
            assert frame["gym_fit_poses"]["available"] is False
            assert frame["pose_library"] is not None
            assert isinstance(frame["pose_library"]["matches"], list)
            assert frame["fire_score_data"] is not None
            assert 0.0 <= frame["fire_score_data"]["fire_score"] <= 100.0
            assert frame["fire_score_data"]["laion_detail"]["available"] is True
        disk_path = frames_dir / job_id / frame["filename"]
        assert disk_path.is_file()
        assert read_image_dimensions(disk_path) == (1280, 720)

    catalog_resp = client.get("/api/pose-library")
    assert catalog_resp.status_code == 200
    assert len(catalog_resp.json()) >= 20

    rescore_resp = client.post(
        f"/api/jobs/{job_id}/rescore",
        json={
            "technical_quality": 0.50,
            "composition": 0.20,
            "lighting": 0.10,
            "expression": 0.05,
            "pose_confidence": 0.05,
            "laion_aesthetic": 0.10,
            "jawline": 0.0,
            "include_jawline": False,
        },
    )
    assert rescore_resp.status_code == 200
    rescore_body = rescore_resp.json()
    assert rescore_body["average_fire_score"] > 0.0
    assert rescore_body["fire_weights"]["include_jawline"] is False

    vibes_resp = client.get("/api/trending-vibes")
    assert vibes_resp.status_code == 200
    assert "soft girl aesthetic" in vibes_resp.json()

    vibe_search_resp = client.post(
        f"/api/jobs/{job_id}/vibe-search",
        json={"vibe": "clean boy vibes", "top_k": 5, "use_llm": False},
    )
    assert vibe_search_resp.status_code == 200
    vibe_body = vibe_search_resp.json()
    assert vibe_body["vibe"] == "clean boy vibes"
    assert len(vibe_body["ranked_frames"]) >= 1
    assert vibe_body["ranked_frames"][0]["rank"] == 1
    assert 0.0 <= vibe_body["ranked_frames"][0]["clip_similarity_score"] <= 100.0

    # Unified POST /albums endpoint with custom vibe + limit cap + GET retrieval
    album_resp = client.post(
        "/albums",
        json={
            "job_id": job_id,
            "custom_text": "clean boy vibes",
            "match_mode": "OR",
            "limit": 2,
            "use_llm": False,
        },
    )
    assert album_resp.status_code == 201
    album_body = album_resp.json()
    assert album_body["job_id"] == job_id
    assert album_body["status"] == "ok"
    assert album_body["used_cached_analysis"] is True
    assert album_body["returned_count"] <= 2
    assert isinstance(album_body["sections"], list)
    assert len(album_body["ranked_frames"]) == album_body["returned_count"]
    top_rf = album_body["ranked_frames"][0]
    assert top_rf["rank"] == 1
    assert top_rf["album_score"] == round(
        (top_rf["selected_filter_score"] * top_rf["overall_fire_score"]) / 100.0, 2
    )

    album_get_resp = client.get(f"/albums/{album_body['album_id']}")
    assert album_get_resp.status_code == 200
    assert album_get_resp.json()["album_id"] == album_body["album_id"]

    # Instant regeneration from cached analysis with different filters (no video re-processing)
    regen_resp = client.post(
        f"/albums/{album_body['album_id']}/regenerate",
        json={"match_mode": "OR", "limit": 30, "custom_text": "clean boy vibes", "use_llm": False},
    )
    assert regen_resp.status_code == 201
    regen_body = regen_resp.json()
    assert regen_body["job_id"] == job_id
    assert regen_body["regenerated_from_album_id"] == album_body["album_id"]
    assert regen_body["used_cached_analysis"] is True
    assert regen_body["status"] == "ok"
    assert regen_body["diversity_clusters_represented"] >= 1

    # Edge case: conflicting AND filters & zero matches -> relax suggestions
    empty_album_resp = client.post(
        "/api/albums",
        json={
            "job_id": job_id,
            "poses": ["standing", "sitting"],
            "min_fire_score": 98.0,
            "match_mode": "AND",
            "limit": 10,
            "use_llm": False,
        },
    )
    assert empty_album_resp.status_code == 201
    empty_body = empty_album_resp.json()
    assert empty_body["status"] == "ok"
    assert empty_body["total_matches"] == 0
    assert empty_body["fallback_tier"] == 2
    assert empty_body["returned_count"] >= 1
    assert empty_body["empty_message"]
    assert len(empty_body["conflicts"]) >= 1
    assert len(empty_body["relax_suggestions"]) >= 1

    first_url = frames_payload["frames"][0]["url"]
    img_resp = client.get(first_url)
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert img_resp.content.startswith(b"\x89PNG")

    dl_img_resp = client.get(f"{first_url}?download=true")
    assert dl_img_resp.status_code == 200
    assert "attachment" in dl_img_resp.headers.get("content-disposition", "")

    vid_resp = client.get(f"/api/jobs/{job_id}/video")
    assert vid_resp.status_code == 200
    assert len(vid_resp.content) == len(sample_video.read_bytes())

    zip_resp = client.get(f"/api/albums/{album_body['album_id']}/download.zip")
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"
    assert "attachment" in zip_resp.headers.get("content-disposition", "")
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        assert len(zf.namelist()) == album_body["returned_count"]


def test_extraction_pipeline_max_quality_jpeg_portrait(monkeypatch, tmp_path: Path) -> None:
    _, _, frames_dir = _patch_storage(monkeypatch, tmp_path)

    sample_video = tmp_path / "portrait_720x1280.mp4"
    _generate_test_video(sample_video, width=720, height=1280, duration=1.0)

    upload_resp = client.post(
        "/api/videos/upload",
        files={"file": ("portrait_720x1280.mp4", sample_video.read_bytes(), "video/mp4")},
    )
    assert upload_resp.status_code == 201
    job_id = upload_resp.json()["job_id"]

    start_resp = client.post(
        f"/api/videos/{job_id}/extract",
        json={"sample_fps": 2.0, "include_keyframes": True, "image_format": "jpg"},
    )
    assert start_resp.status_code == 202

    progress_data = None
    for _ in range(300):
        prog_resp = client.get(f"/api/jobs/{job_id}/progress")
        assert prog_resp.status_code == 200
        progress_data = prog_resp.json()
        if progress_data["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert progress_data is not None
    assert progress_data["status"] == "completed", progress_data.get("error")
    assert progress_data["resolution_verified"] is True
    assert progress_data["video_resolution"] == {"width": 720, "height": 1280}

    frames_resp = client.get(f"/api/jobs/{job_id}/frames")
    assert frames_resp.status_code == 200
    frames_payload = frames_resp.json()
    for frame in frames_payload["frames"]:
        assert frame["width"] == 720
        assert frame["height"] == 1280
        assert frame["format"] == "jpg"
        disk_path = frames_dir / job_id / frame["filename"]
        assert read_image_dimensions(disk_path) == (720, 1280)
