"""Instant Try-Demo endpoint for one-click sample video and results showcase."""

from __future__ import annotations

from fastapi import APIRouter, status

from app.config import (
    ALBUMS_DIR,
    FRAMES_DIR,
    JOBS_DIR,
    RETENTION_HOURS,
    UPLOADS_DIR,
    ensure_storage_dirs,
)
from app.routes.extract import _build_job_frames_response
from app.schemas import AlbumResponse, DemoLoadResponse, ExtractionProgressResponse, UploadResponse
from services.demo import provision_demo_job

router = APIRouter(prefix="/api", tags=["demo"])


@router.post("/demo/load", response_model=DemoLoadResponse, status_code=status.HTTP_201_CREATED)
async def load_demo_showcase() -> DemoLoadResponse:
    """Provision the preloaded 45s demo video with 38 analyzed studio frames and instant album."""
    ensure_storage_dirs()
    bundle = provision_demo_job(
        uploads_dir=UPLOADS_DIR,
        jobs_dir=JOBS_DIR,
        frames_dir=FRAMES_DIR,
        albums_dir=ALBUMS_DIR,
        retention_hours=RETENTION_HOURS,
    )
    job_id = bundle["upload"]["job_id"]
    frames_response = _build_job_frames_response(job_id, bundle["manifest"])
    return DemoLoadResponse(
        upload=UploadResponse(**bundle["upload"]),
        progress=ExtractionProgressResponse(**bundle["progress"]),
        frames=frames_response,
        album=AlbumResponse(**bundle["album"]),
    )
