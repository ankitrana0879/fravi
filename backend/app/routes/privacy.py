"""Privacy policy, 24h auto-cleanup, per-job deletion, and immediate wipe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.config import ALBUMS_DIR, FRAMES_DIR, JOBS_DIR, RETENTION_HOURS, UPLOADS_DIR
from app.routes import extract as extract_route
from app.schemas import PrivacyCardSchema, PrivacyPolicyResponse, PurgeResponse
from services.privacy import (
    BODY_GUARDRAIL_COPY,
    JAWLINE_GUARDRAIL_COPY,
    MINIMUM_AGE_YEARS,
    PRIVACY_CONSENT_HEADLINE,
    PRIVACY_POLICY_CARDS,
    delete_job_data,
    purge_all_data,
    purge_expired_data,
)
from services.queue import JOB_QUEUE

router = APIRouter(prefix="/api", tags=["privacy"])


@router.get("/privacy/policy", response_model=PrivacyPolicyResponse)
async def get_privacy_policy() -> PrivacyPolicyResponse:
    """Return privacy commitments, 13+ gate, retention hours, and body-positive framing copy."""
    return PrivacyPolicyResponse(
        consent_headline=PRIVACY_CONSENT_HEADLINE,
        minimum_age=MINIMUM_AGE_YEARS,
        retention_hours=RETENTION_HOURS,
        biometric_templates_stored=False,
        face_data_beyond_session=False,
        jawline_guardrail=JAWLINE_GUARDRAIL_COPY,
        body_guardrail=BODY_GUARDRAIL_COPY,
        cards=[PrivacyCardSchema(**card) for card in PRIVACY_POLICY_CARDS],
    )


@router.delete("/jobs/{job_id}", response_model=PurgeResponse)
async def delete_single_job(job_id: str) -> PurgeResponse:
    """Immediately delete a job's video, extracted frames, thumbnails, albums, and metadata."""
    if not job_id.isalnum():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")

    JOB_QUEUE.request_cancel(job_id)
    with extract_route._PROGRESS_LOCK:
        extract_route._PROGRESS_STORE.pop(job_id, None)

    deleted = delete_job_data(
        job_id,
        uploads_dir=UPLOADS_DIR,
        jobs_dir=JOBS_DIR,
        frames_dir=FRAMES_DIR,
        albums_dir=ALBUMS_DIR,
    )
    return PurgeResponse(
        deleted_videos=deleted["videos"],
        deleted_frame_dirs=deleted["frame_dirs"],
        deleted_jobs=deleted["jobs"],
        deleted_albums=deleted["albums"],
        biometric_templates_remaining=0,
        message="session video, frames, and albums wiped cleanly 🧼",
    )


@router.delete("/privacy/purge", response_model=PurgeResponse)
@router.post("/privacy/purge", response_model=PurgeResponse)
async def delete_everything_now() -> PurgeResponse:
    """Delete everything now: wipe all videos, extracted frames, thumbnails, albums, and jobs."""
    with extract_route._PROGRESS_LOCK:
        active_ids = list(extract_route._PROGRESS_STORE.keys())
        extract_route._PROGRESS_STORE.clear()
    for jid in active_ids:
        JOB_QUEUE.request_cancel(jid)

    deleted = purge_all_data(
        uploads_dir=UPLOADS_DIR,
        jobs_dir=JOBS_DIR,
        frames_dir=FRAMES_DIR,
        albums_dir=ALBUMS_DIR,
    )
    return PurgeResponse(
        deleted_videos=deleted["videos"],
        deleted_frame_dirs=deleted["frame_dirs"],
        deleted_jobs=deleted["jobs"],
        deleted_albums=deleted["albums"],
        biometric_templates_remaining=0,
        message="all videos, frames, albums & session files deleted immediately 🧼",
    )


@router.post("/privacy/cleanup-expired", response_model=PurgeResponse)
async def cleanup_expired_sessions() -> PurgeResponse:
    """Run retention sweep to delete videos and frames past the retention window (24h default)."""
    deleted = purge_expired_data(
        uploads_dir=UPLOADS_DIR,
        jobs_dir=JOBS_DIR,
        frames_dir=FRAMES_DIR,
        albums_dir=ALBUMS_DIR,
        retention_hours=RETENTION_HOURS,
    )
    return PurgeResponse(
        deleted_videos=deleted["videos"],
        deleted_frame_dirs=deleted["frame_dirs"],
        deleted_jobs=deleted["jobs"],
        deleted_albums=deleted["albums"],
        biometric_templates_remaining=0,
        message=f"expired files older than {int(RETENTION_HOURS)}h cleaned up.",
    )
