"""Unified album creation & retrieval endpoints (POST /albums & /api/albums)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import Response

from app.config import ALBUMS_DIR, FRAMES_DIR, JOBS_DIR, ensure_storage_dirs
from app.schemas import AlbumCreateRequest, AlbumRegenerateRequest, AlbumResponse
from services.billing import resolve_actor
from services.scoring import AlbumQuerySpec, query_album_frames

router = APIRouter(tags=["albums"])


def _resolve_job_id(requested_job_id: str | None) -> str:
    if requested_job_id:
        if not requested_job_id.isalnum():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid job ID format.",
            )
        return requested_job_id

    # Fallback to most recently created job that has a manifest
    job_files = sorted(
        JOBS_DIR.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for jf in job_files:
        candidate_id = jf.stem
        if (FRAMES_DIR / candidate_id / "manifest.json").is_file():
            return candidate_id

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="No processed video job found. Upload and extract a video first.",
    )


def _run_and_persist_album(job_id: str, spec: AlbumQuerySpec, use_llm: bool) -> AlbumResponse:
    job_dir = FRAMES_DIR / job_id
    manifest_file = job_dir / "manifest.json"
    if not manifest_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Extracted frames are not available for this job yet.",
        )

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    all_frames = manifest.get("frames", [])
    kept_frames = [item for item in all_frames if item.get("kept", True)]

    result = query_album_frames(
        job_id=job_id,
        kept_manifest_frames=kept_frames or all_frames,
        all_manifest_frames=all_frames,
        spec=spec,
        embeddings_cache_path=job_dir / "clip_embeddings.npz",
        use_llm=use_llm,
    )

    album_file = ALBUMS_DIR / f"{result.album_id}.json"
    album_file.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return AlbumResponse(**result.to_dict())


def _load_album_dict(album_id: str) -> dict:
    if not album_id.isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid album ID format.",
        )
    album_file = ALBUMS_DIR / f"{album_id}.json"
    if not album_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Album not found.",
        )
    return json.loads(album_file.read_text(encoding="utf-8"))


@router.post("/albums", response_model=AlbumResponse, status_code=status.HTTP_201_CREATED)
@router.post("/api/albums", response_model=AlbumResponse, status_code=status.HTTP_201_CREATED)
async def create_album(request: Request, payload: AlbumCreateRequest) -> AlbumResponse:
    """Create a diverse, sectioned album from cached video analysis + filters."""
    ensure_storage_dirs()
    resolve_actor(request, require_actor=True)
    job_id = _resolve_job_id(payload.job_id)

    spec = AlbumQuerySpec(
        poses=payload.poses,
        expressions=payload.expressions,
        min_jawline_score=payload.min_jawline_score,
        min_aesthetic_score=payload.min_aesthetic_score,
        min_fire_score=payload.min_fire_score,
        custom_text=payload.custom_text,
        match_mode=payload.match_mode,
        limit=payload.limit,
        album_title=payload.album_title,
        enforce_diversity=payload.enforce_diversity,
        strictness=payload.strictness,
        ignored_rule_ids=payload.ignored_rule_ids,
    )
    return _run_and_persist_album(job_id=job_id, spec=spec, use_llm=payload.use_llm)


@router.post(
    "/albums/{album_id}/regenerate",
    response_model=AlbumResponse,
    status_code=status.HTTP_201_CREATED,
)
@router.post(
    "/api/albums/{album_id}/regenerate",
    response_model=AlbumResponse,
    status_code=status.HTTP_201_CREATED,
)
async def regenerate_album(
    request: Request,
    album_id: str,
    payload: AlbumRegenerateRequest = Body(default_factory=AlbumRegenerateRequest),
) -> AlbumResponse:
    """Regenerate an album with new filters directly from cached video analysis."""
    ensure_storage_dirs()
    resolve_actor(request, require_actor=True)
    prev = _load_album_dict(album_id)
    prev_spec = prev.get("query_spec") or {}
    provided = payload.model_fields_set

    def _pick(field_name: str, fallback):
        return getattr(payload, field_name) if field_name in provided else prev_spec.get(field_name, fallback)

    spec = AlbumQuerySpec(
        poses=_pick("poses", []) or [],
        expressions=_pick("expressions", []) or [],
        min_jawline_score=_pick("min_jawline_score", None),
        min_aesthetic_score=_pick("min_aesthetic_score", None),
        min_fire_score=_pick("min_fire_score", None),
        custom_text=_pick("custom_text", None),
        match_mode=_pick("match_mode", prev.get("match_mode", "AND")),
        limit=_pick("limit", 30) or 30,
        album_title=_pick("album_title", None),
        enforce_diversity=bool(_pick("enforce_diversity", True)),
        strictness=float(_pick("strictness", 50.0)),
        regenerated_from_album_id=album_id,
        ignored_rule_ids=_pick("ignored_rule_ids", []) or [],
    )
    return _run_and_persist_album(job_id=prev["job_id"], spec=spec, use_llm=payload.use_llm)


@router.get("/albums/{album_id}", response_model=AlbumResponse)
@router.get("/api/albums/{album_id}", response_model=AlbumResponse)
async def get_album(request: Request, album_id: str) -> AlbumResponse:
    """Retrieve a previously created curated album."""
    resolve_actor(request, require_actor=True)
    return AlbumResponse(**_load_album_dict(album_id))


@router.get("/albums/{album_id}/download.zip")
@router.get("/api/albums/{album_id}/download.zip")
async def download_album_zip(
    request: Request,
    album_id: str,
    frame_ids: str | None = Query(
        default=None,
        description="Optional comma-separated subset of frame IDs (e.g. favorites).",
    ),
) -> Response:
    """Bundle curated album frames at original native quality into a downloadable ZIP."""
    resolve_actor(request, require_actor=True)
    album = _load_album_dict(album_id)
    job_id = album["job_id"]
    job_dir = FRAMES_DIR / job_id

    allowed_ids = (
        {fid.strip() for fid in frame_ids.split(",") if fid.strip()}
        if frame_ids
        else None
    )

    ranked_frames = album.get("ranked_frames", [])
    selected_frames = [
        rf for rf in ranked_frames if allowed_ids is None or rf.get("frame_id") in allowed_ids
    ]
    if not selected_frames:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No matching frames available to zip in this album.",
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for rf in selected_frames:
            safe_name = Path(rf["filename"]).name
            file_path = job_dir / safe_name
            if not file_path.is_file():
                continue
            rank = int(rf.get("rank", 0))
            arcname = f"{rank:02d}_{safe_name}"
            zf.write(file_path, arcname=arcname)

    zip_bytes = buf.getvalue()
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="fravi-album-{album_id}.zip"',
            "Cache-Control": "no-store",
        },
    )
