"""Health check endpoints reporting API, storage, and FFmpeg readiness."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import (
    ALLOWED_EXTENSIONS,
    FRAMES_DIR,
    JOBS_DIR,
    MAX_UPLOAD_MB,
    UPLOADS_DIR,
    ensure_storage_dirs,
)
from app.schemas import FFmpegInfo, HealthResponse
from services.extraction import check_ffmpeg

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
@router.get("/api/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Return backend health, upload configuration, and FFmpeg availability."""
    ensure_storage_dirs()
    storage_ready = UPLOADS_DIR.is_dir() and JOBS_DIR.is_dir() and FRAMES_DIR.is_dir()
    ffmpeg_status = check_ffmpeg()

    return HealthResponse(
        status="ok" if storage_ready else "degraded",
        service="fravi-api",
        version="0.1.0",
        max_upload_mb=MAX_UPLOAD_MB,
        allowed_formats=sorted(ext.lstrip(".").upper() for ext in ALLOWED_EXTENSIONS),
        storage_ready=storage_ready,
        ffmpeg=FFmpegInfo(
            available=ffmpeg_status.available,
            binary_path=ffmpeg_status.binary_path,
            ffprobe_path=ffmpeg_status.ffprobe_path,
            version=ffmpeg_status.version,
        ),
    )
