"""Retention cleanup, immediate user-triggered purge, and biometric-free serialization."""

from __future__ import annotations

import copy
import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

MINIMUM_AGE_YEARS = 13
DEFAULT_RETENTION_HOURS = float(os.environ.get("FRAVI_RETENTION_HOURS", "24"))

PRIVACY_CONSENT_HEADLINE = "ur video stays private 🔒"
JAWLINE_GUARDRAIL_COPY = (
    "Jawline Check measures camera angle, chin tilt, and under-jaw shadow lighting — "
    "never your worth or attractiveness."
)
BODY_GUARDRAIL_COPY = (
    "Physique & Gym Fit filters evaluate posture, joint angles, and side-lighting contrast "
    "that flatter upper-body definition — body-positive always, zero shaming."
)

PRIVACY_POLICY_CARDS: list[dict[str, str]] = [
    {
        "emoji": "🔒",
        "title": "ur video stays private",
        "body": (
            "Footage stays strictly inside your active Fravi session. Nothing is sold, published, "
            "or used to train external AI models."
        ),
    },
    {
        "emoji": "🧬",
        "title": "zero biometric templates stored",
        "body": (
            "Face landmarks run ephemerally in RAM just to read lighting, eye blinks, and camera "
            "angles, then dense face-mesh coordinates are stripped before saving frame metadata. "
            "No FaceID-style biometric templates or identity profiles are retained beyond your session."
        ),
    },
    {
        "emoji": "⏳",
        "title": "24-hour auto-wipe + instant delete",
        "body": (
            "Uploaded videos, extracted frames, thumbnails, CLIP caches, and albums automatically "
            "self-destruct after 24 hours — or hit 'delete everything now' anytime to wipe every byte instantly."
        ),
    },
    {
        "emoji": "👤",
        "title": "minimal account data only",
        "body": (
            "If you sign in, we store only your email, credit balance, and purchase history. "
            "Your video content is never kept permanently, and deleting your account wipes all account records and active clips immediately."
        ),
    },
    {
        "emoji": "🔞",
        "title": "13+ age requirement",
        "body": (
            "You must be at least 13 years old (or meet your region's minimum digital consent age) "
            "before uploading footage to Fravi."
        ),
    },
    {
        "emoji": "✨",
        "title": "angles & lighting, never judgment",
        "body": (
            "Jawline Check and Gym Fit scores measure camera angle, shadow definition, and posture — "
            "never your worth, attractiveness, or body value."
        ),
    },
]


def strip_biometric_templates(face_analysis_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a deep copy of serialized face analysis with dense 468-landmark biometric arrays removed."""
    if face_analysis_dict is None:
        return None
    clean = copy.deepcopy(face_analysis_dict)

    main_face = clean.get("main_face")
    if isinstance(main_face, dict):
        main_face["landmarks_468"] = []

    for face in clean.get("faces", []) or []:
        if isinstance(face, dict):
            face["landmarks_468"] = []

    return clean


def _remove_path(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)
    return True


def _is_older_than(path: Path, cutoff_ts: float) -> bool:
    try:
        return path.stat().st_mtime < cutoff_ts
    except OSError:
        return False


def delete_job_data(
    job_id: str,
    *,
    uploads_dir: Path,
    jobs_dir: Path,
    frames_dir: Path,
    albums_dir: Path,
) -> dict[str, int]:
    """Delete a single job's uploaded video, frames/thumbnails, linked albums, and metadata."""
    counts = {"videos": 0, "frame_dirs": 0, "jobs": 0, "albums": 0}
    if not job_id.isalnum():
        return counts

    job_file = jobs_dir / f"{job_id}.json"
    if job_file.is_file():
        try:
            meta = json.loads(job_file.read_text(encoding="utf-8"))
            stored_name = meta.get("stored_filename")
            if stored_name and _remove_path(uploads_dir / Path(stored_name).name):
                counts["videos"] += 1
        except Exception:
            pass
        if _remove_path(job_file):
            counts["jobs"] += 1

    # Also match any upload starting with job_id.* if job JSON was absent
    for candidate in uploads_dir.glob(f"{job_id}.*"):
        if _remove_path(candidate):
            counts["videos"] += 1

    if _remove_path(frames_dir / job_id):
        counts["frame_dirs"] += 1

    if albums_dir.is_dir():
        for album_file in albums_dir.glob("*.json"):
            try:
                album_data = json.loads(album_file.read_text(encoding="utf-8"))
                if album_data.get("job_id") == job_id and _remove_path(album_file):
                    counts["albums"] += 1
            except Exception:
                continue

    return counts


def purge_expired_data(
    *,
    uploads_dir: Path,
    jobs_dir: Path,
    frames_dir: Path,
    albums_dir: Path,
    retention_hours: float = DEFAULT_RETENTION_HOURS,
    now: datetime | None = None,
) -> dict[str, int]:
    """Auto-delete videos, extracted frames, albums, and job files older than `retention_hours`."""
    current = now or datetime.now(timezone.utc)
    cutoff_dt = current - timedelta(hours=retention_hours)
    cutoff_ts = cutoff_dt.timestamp()

    totals = {"videos": 0, "frame_dirs": 0, "jobs": 0, "albums": 0}

    if jobs_dir.is_dir():
        for job_file in list(jobs_dir.glob("*.json")):
            expired = False
            try:
                meta = json.loads(job_file.read_text(encoding="utf-8"))
                expires_raw = meta.get("expires_at")
                created_raw = meta.get("created_at")
                if expires_raw:
                    exp_dt = datetime.fromisoformat(expires_raw)
                    expired = exp_dt <= current
                elif created_raw:
                    crt_dt = datetime.fromisoformat(created_raw)
                    expired = (crt_dt + timedelta(hours=retention_hours)) <= current
                else:
                    expired = _is_older_than(job_file, cutoff_ts)
            except Exception:
                expired = _is_older_than(job_file, cutoff_ts)

            if expired:
                deleted = delete_job_data(
                    job_file.stem,
                    uploads_dir=uploads_dir,
                    jobs_dir=jobs_dir,
                    frames_dir=frames_dir,
                    albums_dir=albums_dir,
                )
                for k in totals:
                    totals[k] += deleted[k]

    # Sweep any orphan uploads / frame dirs / album files older than cutoff
    if uploads_dir.is_dir():
        for item in list(uploads_dir.iterdir()):
            if item.name == ".gitkeep":
                continue
            if _is_older_than(item, cutoff_ts) and _remove_path(item):
                totals["videos"] += 1

    if frames_dir.is_dir():
        for item in list(frames_dir.iterdir()):
            if item.name == ".gitkeep":
                continue
            if _is_older_than(item, cutoff_ts) and _remove_path(item):
                totals["frame_dirs"] += 1

    if albums_dir.is_dir():
        for item in list(albums_dir.glob("*.json")):
            if _is_older_than(item, cutoff_ts) and _remove_path(item):
                totals["albums"] += 1

    return totals


def purge_all_data(
    *,
    uploads_dir: Path,
    jobs_dir: Path,
    frames_dir: Path,
    albums_dir: Path,
) -> dict[str, int]:
    """Immediately wipe all uploaded videos, frames, albums, and job files (keeping .gitkeep)."""
    totals = {"videos": 0, "frame_dirs": 0, "jobs": 0, "albums": 0}

    for folder, key in [
        (uploads_dir, "videos"),
        (frames_dir, "frame_dirs"),
        (jobs_dir, "jobs"),
        (albums_dir, "albums"),
    ]:
        if not folder.is_dir():
            continue
        for item in list(folder.iterdir()):
            if item.name == ".gitkeep":
                continue
            if _remove_path(item):
                totals[key] += 1

    return totals
