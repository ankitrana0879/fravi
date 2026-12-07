"""Video upload and job lookup endpoints."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    JOBS_DIR,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    RETENTION_HOURS,
    STREAM_CHUNK_BYTES,
    UPLOADS_DIR,
    ensure_storage_dirs,
)
from app.schemas import JobMetadata, UploadResponse

router = APIRouter(prefix="/api", tags=["videos"])

_IP_UPLOAD_WINDOW_SECONDS = 3600
_IP_UPLOAD_MAX_PER_HOUR = 60
_IP_UPLOAD_LOCK = threading.Lock()
_IP_UPLOAD_HISTORY: dict[str, list[float]] = {}


_DISALLOWED_MAGIC_PREFIXES = (
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF8",
    b"PK\x03\x04",
    b"\x7fELF",
    b"MZ",
    b"<!DOCTYPE",
    b"<!doctype",
    b"<html",
    b"<HTML",
    b"<svg",
    b"#!",
)


def _check_magic_bytes(first_chunk: bytes) -> None:
    """Reject obvious non-video payloads (documents, images, archives, executables, HTML)."""
    stripped = first_chunk.lstrip()
    for prefix in _DISALLOWED_MAGIC_PREFIXES:
        if first_chunk.startswith(prefix) or stripped.startswith(prefix):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content does not look like a valid video stream.",
            )


def _enforce_ip_upload_rate_limit(request: Request) -> None:
    """Protect server from upload spam with a generous per-IP hourly limit."""
    ip = (request.client.host if request.client else None) or "unknown"
    now = time.time()
    cutoff = now - _IP_UPLOAD_WINDOW_SECONDS
    with _IP_UPLOAD_LOCK:
        hits = [ts for ts in _IP_UPLOAD_HISTORY.get(ip, []) if ts >= cutoff]
        if len(hits) >= _IP_UPLOAD_MAX_PER_HOUR:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many uploads from this IP right now — please try again in a bit.",
            )
        hits.append(now)
        _IP_UPLOAD_HISTORY[ip] = hits


def _validate_upload_metadata(file: UploadFile) -> tuple[str, str]:
    """Validate filename extension and MIME type, returning (original_name, extension)."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A video file with a valid filename is required.",
        )

    original_name = Path(file.filename).name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ext.lstrip(".").upper() for ext in ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file format '{extension or 'unknown'}' — "
                f"bestie drop an {allowed} video instead 😭"
            ),
        )

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported media type '{content_type}' — " "upload an MP4, MOV, or WEBM clip instead 😭"
            ),
        )

    return original_name, extension


@router.post("/videos/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    """Stream-validate and persist an uploaded video up to 500MB, returning a job ID."""
    ensure_storage_dirs()
    _enforce_ip_upload_rate_limit(request)
    original_name, extension = _validate_upload_metadata(file)

    content_length_header = request.headers.get("content-length")
    if content_length_header and content_length_header.isdigit():
        # Multipart headers add slight overhead; reject obviously oversized requests immediately.
        if int(content_length_header) > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds the {MAX_UPLOAD_MB}MB upload limit.",
            )

    job_id = uuid.uuid4().hex
    stored_filename = f"{job_id}{extension}"
    destination = UPLOADS_DIR / stored_filename
    total_bytes = 0

    try:
        with destination.open("wb") as buffer:
            first_chunk = True
            while chunk := await file.read(STREAM_CHUNK_BYTES):
                if first_chunk:
                    _check_magic_bytes(chunk[:64])
                    first_chunk = False
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds the {MAX_UPLOAD_MB}MB upload limit.",
                    )
                buffer.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded video to storage.",
        ) from exc
    finally:
        await file.close()

    if total_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    now_utc = datetime.now(timezone.utc)
    created_at = now_utc.isoformat()
    expires_at = (now_utc + timedelta(hours=RETENTION_HOURS)).isoformat()
    content_type = (file.content_type or "application/octet-stream").strip()
    video_format = extension.lstrip(".").upper()

    job_metadata = JobMetadata(
        job_id=job_id,
        original_filename=original_name,
        stored_filename=stored_filename,
        stored_path=str(destination),
        format=video_format,
        size_bytes=total_bytes,
        content_type=content_type,
        status="uploaded",
        created_at=created_at,
        expires_at=expires_at,
    )
    job_file = JOBS_DIR / f"{job_id}.json"
    job_file.write_text(job_metadata.model_dump_json(indent=2), encoding="utf-8")

    return UploadResponse(
        job_id=job_id,
        filename=original_name,
        stored_filename=stored_filename,
        format=video_format,
        size_bytes=total_bytes,
        content_type=content_type,
        status="uploaded",
        message="Video saved privately for this session (auto-deletes after 24h).",
        created_at=created_at,
        expires_at=expires_at,
    )


@router.get("/jobs/{job_id}", response_model=JobMetadata)
async def get_job(job_id: str) -> JobMetadata:
    """Retrieve persisted metadata for an uploaded video job."""
    if not job_id.isalnum():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")

    job_file = JOBS_DIR / f"{job_id}.json"
    if not job_file.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")

    data = json.loads(job_file.read_text(encoding="utf-8"))
    return JobMetadata(**data)


@router.get("/jobs/{job_id}/video")
async def get_uploaded_video(job_id: str) -> FileResponse:
    """Stream the original uploaded video for Before/After timestamp comparison."""
    if not job_id.isalnum():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")

    job_file = JOBS_DIR / f"{job_id}.json"
    if not job_file.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")

    meta = json.loads(job_file.read_text(encoding="utf-8"))
    video_path = UPLOADS_DIR / Path(meta["stored_filename"]).name
    if not video_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source video not found.")

    media_type = meta.get("content_type") or "video/mp4"
    return FileResponse(path=video_path, media_type=media_type)
