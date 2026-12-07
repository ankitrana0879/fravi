"""Frame extraction trigger, batched parallel analysis, job queue, thumbnails, and SSE streaming."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Body, HTTPException, status
from fastapi.responses import FileResponse, StreamingResponse

from app.config import (
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_SAMPLE_FPS,
    FRAMES_DIR,
    JOBS_DIR,
    ensure_storage_dirs,
)
from app.schemas import (
    BodyPoseSchema,
    EdgeNoticeSchema,
    ExtractRequest,
    ExtractionProgressResponse,
    FaceAnalysisSchema,
    FireScoreResultSchema,
    FireScoreWeightsSchema,
    FrameMetadata,
    FrameQualityMetricsSchema,
    GymFitAnalysisSchema,
    HandGestureAnalysisSchema,
    JobFramesResponse,
    JobMetadata,
    PoseClassificationSchema,
    PoseLibraryCatalogItemSchema,
    PoseLibraryResultSchema,
    UpperBodyAnalysisSchema,
    VibeRankedFrameSchema,
    VibeSearchRequest,
    VibeSearchResponse,
    VibeTranslationSchema,
    VideoResolution,
)
from services.analysis import (
    BodyPoseResult,
    FaceAnalysisResult,
    GymFitAnalysisResult,
    HandGestureAnalysisResult,
    PoseClassificationResult,
    PoseLibraryResult,
    UpperBodyAnalysisResult,
    analyze_frames_faces,
    analyze_frames_hands,
    analyze_frames_poses,
    classify_frame_pose,
    classify_gym_fit_poses,
    classify_upper_body_angles,
    classify_with_pose_library,
    get_pose_library,
)
from services.analysis._runtime import (
    clear_thread_resources,
    generate_frame_thumbnail,
    load_bgr_for_inference,
)
from services.extraction import (
    CorruptedVideoError,
    ExtractedFrame,
    ExtractionResult,
    VideoMetadata,
    compute_orientation,
    extract_frames,
)
from services.privacy import strip_biometric_templates
from services.queue import JOB_QUEUE, JobCancelledError
from services.scoring import (
    TRENDING_VIBES,
    CompositionAndLightingResult,
    CompositionBreakdown,
    FireScoreWeights,
    FrameQualityAssessment,
    FrameQualityMetrics,
    LaionAestheticResult,
    LightingQualityBreakdown,
    compute_fire_score,
    compute_pose_confidence_score,
    evaluate_composition_and_lighting,
    filter_and_cluster_frames,
    get_device_label,
    normalize_video_fire_scores,
    rank_frames_by_vibe,
    score_frames_laion_aesthetic,
)

logger = logging.getLogger("fravi.pipeline")
router = APIRouter(prefix="/api", tags=["extraction"])

_ACTIVE_STATUSES = {
    "queued",
    "probing",
    "extracting_fps",
    "extracting_keyframes",
    "verifying",
    "filtering",
    "analyzing_batch",
    "analyzing_faces",
    "analyzing_pose",
    "analyzing_hands",
    "scoring_aesthetics",
}

_PROGRESS_LOCK = threading.Lock()
_PROGRESS_STORE: dict[str, ExtractionProgressResponse] = {}


def _load_job_or_404(job_id: str) -> tuple[Path, JobMetadata]:
    if not job_id.isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid job ID format.",
        )

    job_file = JOBS_DIR / f"{job_id}.json"
    if not job_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found.",
        )

    data = json.loads(job_file.read_text(encoding="utf-8"))
    return job_file, JobMetadata(**data)


def _write_job_file_atomic(job_file: Path, job: JobMetadata) -> None:
    tmp_path = job_file.with_suffix(".json.tmp")
    tmp_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_path, job_file)


def _persist_job_progress(
    job_file: Path,
    progress_state: ExtractionProgressResponse,
    save_options: ExtractRequest | None = None,
) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS_STORE[progress_state.job_id] = progress_state
        if job_file.is_file():
            raw = json.loads(job_file.read_text(encoding="utf-8"))
            job = JobMetadata(**raw)
            job.status = progress_state.status
            job.extraction = progress_state
            if save_options is not None:
                job.last_extract_options = save_options
            _write_job_file_atomic(job_file, job)
    JOB_QUEUE.publish_event(progress_state.job_id, "progress", progress_state.model_dump())


def _run_extraction_worker(
    job_id: str,
    job_file: Path,
    video_path: Path,
    output_dir: Path,
    options: ExtractRequest,
) -> None:
    started_at = time.perf_counter()
    cancel_event = JOB_QUEUE.get_cancel_event(job_id)
    device_label = get_device_label()
    queue_name = JOB_QUEUE.backend_name

    last_disk_persist = 0.0
    last_disk_status = ""
    last_disk_progress = -1

    def _update_fields(**updates: object) -> None:
        nonlocal last_disk_persist, last_disk_status, last_disk_progress
        next_state: ExtractionProgressResponse | None = None
        should_persist = False
        with _PROGRESS_LOCK:
            cur = _PROGRESS_STORE.get(job_id)
            if cur is None:
                return
            updates.setdefault("elapsed_seconds", round(time.perf_counter() - started_at, 2))
            next_state = cur.model_copy(update=updates)
            _PROGRESS_STORE[job_id] = next_state

            now_mono = time.monotonic()
            if (
                next_state.status != last_disk_status
                or abs(next_state.progress - last_disk_progress) >= 4
                or (now_mono - last_disk_persist) >= 1.5
            ):
                should_persist = True
                last_disk_persist = now_mono
                last_disk_status = next_state.status
                last_disk_progress = next_state.progress
                if job_file.is_file():
                    raw = json.loads(job_file.read_text(encoding="utf-8"))
                    job = JobMetadata(**raw)
                    job.status = next_state.status
                    job.extraction = next_state
                    _write_job_file_atomic(job_file, job)

        if next_state is not None:
            JOB_QUEUE.publish_event(job_id, "progress", next_state.model_dump())

    def _on_metadata(meta: VideoMetadata) -> None:
        _update_fields(
            video_resolution=VideoResolution(width=meta.width, height=meta.height),
            orientation=meta.orientation,
            duration_seconds=meta.duration_seconds,
        )

    def _on_progress(stage: str, pct: int, message: str, frames_seen: int) -> None:
        scaled_pct = min(56, max(2, int(pct * 0.56)))
        # extract_frames reports "completed" when extraction itself finishes; keep job active until analysis completes
        effective_stage = "verifying" if stage == "completed" else stage
        _update_fields(
            status=effective_stage,
            progress=scaled_pct,
            message=message,
            frames_extracted=frames_seen,
        )

    try:
        _update_fields(
            status="probing",
            progress=4,
            message="starting frame extraction…",
        )
        stage_logs: list[dict[str, Any]] = []

        def _record_stage(stage: str, in_count: int, out_count: int, **extra: object) -> None:
            entry = {"stage": stage, "in_frames": in_count, "out_frames": out_count, **extra}
            stage_logs.append(entry)
            logger.info("[job=%s] stage=%s in=%d out=%d %s", job_id, stage, in_count, out_count, extra)

        def _try_resume_extracted_frames() -> ExtractionResult | None:
            manifest_file = output_dir / "manifest.json"
            if not manifest_file.is_file():
                return None
            try:
                raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                raw_frames = raw_manifest.get("frames") or []
                meta_dict = raw_manifest.get("video_metadata") or {}
                if not raw_frames or "width" not in meta_dict or "height" not in meta_dict:
                    return None
                resumed_frames = [
                    ExtractedFrame(**f)
                    for f in raw_frames
                    if Path(str(f.get("path", ""))).is_file()
                ]
                if not resumed_frames:
                    return None
                vmeta = VideoMetadata(
                    width=int(meta_dict["width"]),
                    height=int(meta_dict["height"]),
                    coded_width=int(meta_dict.get("coded_width", meta_dict["width"])),
                    coded_height=int(meta_dict.get("coded_height", meta_dict["height"])),
                    rotation=int(meta_dict.get("rotation", 0)),
                    duration_seconds=float(meta_dict.get("duration_seconds", 0.0)),
                    fps=float(meta_dict.get("fps", 0.0)),
                    codec_name=str(meta_dict.get("codec_name", "unknown")),
                    orientation=meta_dict.get("orientation") or compute_orientation(
                        int(meta_dict["width"]), int(meta_dict["height"])
                    ),
                )
                return ExtractionResult(
                    video_id=job_id,
                    output_dir=str(output_dir),
                    manifest_path=str(manifest_file),
                    video_metadata=vmeta,
                    frames=resumed_frames,
                    fps_frame_count=int(raw_manifest.get("fps_frame_count", len(resumed_frames))),
                    keyframe_count=int(raw_manifest.get("keyframe_count", 0)),
                    resolution_verified=bool(raw_manifest.get("resolution_verified", True)),
                    was_trimmed=bool(raw_manifest.get("was_trimmed", False)),
                    trimmed_to_seconds=raw_manifest.get("trimmed_to_seconds"),
                )
            except Exception:
                return None

        result = _try_resume_extracted_frames()
        if result is not None:
            _on_metadata(result.video_metadata)
            _record_stage(
                "extraction_resumed",
                1,
                len(result.frames),
                resolution=f"{result.video_metadata.width}x{result.video_metadata.height}",
            )
        else:
            result = extract_frames(
                video_path=video_path,
                output_dir=output_dir,
                video_id=job_id,
                sample_fps=options.sample_fps,
                include_keyframes=options.include_keyframes,
                image_format=options.image_format,
                on_progress=_on_progress,
                on_metadata=_on_metadata,
                cancel_event=cancel_event,
            )
            _record_stage(
                "extraction",
                1,
                len(result.frames),
                resolution=f"{result.video_metadata.width}x{result.video_metadata.height}",
                duration_s=result.video_metadata.duration_seconds,
                was_trimmed=result.was_trimmed,
            )

        _update_fields(
            status="filtering",
            progress=60,
            message="filtering blurry & duplicate frames…",
            frames_extracted=len(result.frames),
        )

        assessments, summary = filter_and_cluster_frames(
            [(frame.frame_id, Path(frame.path)) for frame in result.frames],
            min_keep_frames=15,
            cancel_event=cancel_event,
        )
        _record_stage(
            "technical_filter",
            len(result.frames),
            summary.kept_count,
            dropped=summary.discard_breakdown,
            clusters=summary.cluster_count,
        )

        kept_frame_items = [
            (frame.frame_id, Path(frame.path))
            for frame in result.frames
            if assessments.get(frame.frame_id) and assessments[frame.frame_id].kept
        ]
        # Ultimate invariant guard: never allow 0 frames forward when extracted frames exist
        if not kept_frame_items and result.frames:
            logger.warning("[job=%s] technical_filter yielded 0 kept frames; forcing all extracted frames forward", job_id)
            for idx_f, frame in enumerate(result.frames):
                assessments[frame.frame_id] = FrameQualityAssessment(
                    frame_id=frame.frame_id,
                    quality_score=assessments[frame.frame_id].quality_score if frame.frame_id in assessments else 50.0,
                    phash=assessments[frame.frame_id].phash if frame.frame_id in assessments else "0" * 16,
                    metrics=assessments[frame.frame_id].metrics
                    if frame.frame_id in assessments
                    else FrameQualityMetrics(50.0, 20.0, 50.0, 50.0, "ok", 100.0, 50.0, 2.0, 80.0, 1.0),
                    kept=True,
                    discard_reason=None,
                    cluster_id=f"cluster_{(idx_f // 2) + 1:03d}",
                    duplicate_of=None,
                )
            kept_frame_items = [(f.frame_id, Path(f.path)) for f in result.frames]

        is_lightweight = os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1"
        if is_lightweight and len(kept_frame_items) > 24:
            kept_frame_items = sorted(
                kept_frame_items,
                key=lambda item: assessments[item[0]].quality_score if item[0] in assessments else 50.0,
                reverse=True,
            )[:24]

        _update_fields(
            status="analyzing_batch",
            progress=65,
            message=f"analyzing {len(kept_frame_items)} frames in parallel batches…",
            kept_frames=len(kept_frame_items),
            discarded_frames=max(0, len(result.frames) - len(kept_frame_items)),
        )

        manifest_path = Path(result.manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_by_id = {entry["frame_id"]: entry for entry in manifest.get("frames", [])}
        for fid, assessment in assessments.items():
            if fid in manifest_by_id:
                manifest_by_id[fid].update(assessment.to_dict())

        thumbs_dir = output_dir / "thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        weights_cfg = options.fire_weights or FireScoreWeightsSchema()
        fire_weights = FireScoreWeights(**weights_cfg.model_dump())

        face_results: dict[str, object] = {}
        pose_results: dict[str, object] = {}
        pose_tag_results: dict[str, object] = {}
        hand_results: dict[str, object] = {}
        upper_body_results: dict[str, object] = {}
        gym_fit_results: dict[str, object] = {}
        pose_library_results: dict[str, object] = {}
        fire_results: dict[str, dict[str, object]] = {}
        all_clip_embeddings: dict[str, object] = {}

        batch_size = 1 if is_lightweight else 16
        total_kept = len(kept_frame_items)

        for start in range(0, total_kept, batch_size):
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled between analysis batches.")

            batch_items = kept_frame_items[start : start + batch_size]

            def _prep_frame_and_thumb(item: tuple[str, Path]) -> tuple[str, np.ndarray]:
                fid, fpath = item
                try:
                    bgr = load_bgr_for_inference(fpath, max_dim=720 if is_lightweight else 1080)
                except Exception as exc:
                    logger.warning("[job=%s] image read fallback frame=%s: %s", job_id, fid, exc)
                    bgr = np.full((540, 960, 3), 80, dtype=np.uint8)
                try:
                    generate_frame_thumbnail(fpath, thumbs_dir / f"{fid}.jpg", max_dim=600)
                except Exception as exc:
                    logger.warning("[job=%s] thumb fallback frame=%s: %s", job_id, fid, exc)
                return fid, bgr

            prep_threads = 1 if is_lightweight else min(8, max(2, len(batch_items)))
            if prep_threads == 1:
                preloaded_bgrs = dict(_prep_frame_and_thumb(item) for item in batch_items)
            else:
                with ThreadPoolExecutor(max_workers=prep_threads) as prep_pool:
                    preloaded_bgrs = dict(prep_pool.map(_prep_frame_and_thumb, batch_items))

            def _safe_faces() -> dict[str, Any]:
                try:
                    return analyze_frames_faces(batch_items, 5, None, preloaded_bgrs, cancel_event)
                except JobCancelledError:
                    raise
                except Exception as exc:
                    logger.warning("[job=%s] face batch failed cleanly -> neutral fallback: %s", job_id, exc)
                    return {
                        fid: FaceAnalysisResult(False, 0, True, None, None, [])
                        for fid, _ in batch_items
                    }

            def _safe_poses() -> dict[str, Any]:
                if is_lightweight:
                    return {fid: BodyPoseResult(False, 0, [], None) for fid, _ in batch_items}
                try:
                    return analyze_frames_poses(batch_items, None, preloaded_bgrs, cancel_event)
                except JobCancelledError:
                    raise
                except Exception as exc:
                    logger.warning("[job=%s] pose batch failed cleanly -> neutral fallback: %s", job_id, exc)
                    return {fid: BodyPoseResult(False, 0, [], None) for fid, _ in batch_items}

            def _safe_clip() -> dict[str, Any]:
                try:
                    return score_frames_laion_aesthetic(
                        batch_items,
                        cancel_event=cancel_event,
                        embeddings_out=all_clip_embeddings,
                    )
                except JobCancelledError:
                    raise
                except Exception as exc:
                    logger.warning("[job=%s] clip/laion batch failed cleanly -> neutral fallback: %s", job_id, exc)
                    return {
                        fid: LaionAestheticResult(50.0, 5.25, "LAION fallback", False)
                        for fid, _ in batch_items
                    }

            if is_lightweight:
                batch_faces = _safe_faces()
                batch_poses = _safe_poses()
                batch_laion = _safe_clip()
            else:
                with ThreadPoolExecutor(max_workers=3) as model_pool:
                    fut_faces = model_pool.submit(_safe_faces)
                    fut_poses = model_pool.submit(_safe_poses)
                    fut_clip = model_pool.submit(_safe_clip)
                    batch_faces = fut_faces.result()
                    batch_poses = fut_poses.result()
                    batch_laion = fut_clip.result()

            if is_lightweight:
                batch_hands = {
                    fid: HandGestureAnalysisResult(False, 0, [], [], [], [], None)
                    for fid, _ in batch_items
                }
            else:
                try:
                    batch_hands = analyze_frames_hands(
                        batch_items,
                        face_results=batch_faces,
                        pose_results=batch_poses,
                        preloaded_bgrs=preloaded_bgrs,
                        cancel_event=cancel_event,
                    )
                except JobCancelledError:
                    raise
                except Exception as exc:
                    logger.warning("[job=%s] hands batch failed cleanly -> fallback: %s", job_id, exc)
                    batch_hands = {
                        fid: HandGestureAnalysisResult(False, 0, [], [], [], [], None)
                        for fid, _ in batch_items
                    }

            def _score_rule_and_fire(item: tuple[str, Path]) -> tuple[str, dict[str, object]]:
                fid, _fpath = item
                bgr = preloaded_bgrs[fid]
                f_res = batch_faces.get(fid)
                p_res = batch_poses.get(fid)
                h_res = batch_hands.get(fid)
                q_score = assessments[fid].quality_score if fid in assessments else 50.0

                try:
                    p_tags = classify_frame_pose(body_pose=p_res, face_analysis=f_res, bgr=bgr)
                except Exception:
                    p_tags = PoseClassificationResult(tags=[], tag_keys=[], tag_labels=[], top_tag=None)

                try:
                    ub_tags = classify_upper_body_angles(
                        body_pose=p_res,
                        face_analysis=f_res,
                        bgr=bgr,
                        quality_score=q_score,
                    )
                except Exception:
                    ub_tags = UpperBodyAnalysisResult(False, [], [], [], None, None, "")

                try:
                    gf_tags = classify_gym_fit_poses(body_pose=p_res, face_analysis=f_res, bgr=bgr)
                except Exception:
                    gf_tags = GymFitAnalysisResult(False, [], [], [], None, None, False)

                try:
                    lib_tags = classify_with_pose_library(
                        body_pose=p_res,
                        face_analysis=f_res,
                        hand_gestures=h_res,
                        bgr=bgr,
                    )
                except Exception:
                    lib_tags = PoseLibraryResult([], [], [], None)

                exp_score_metric = assessments[fid].metrics.exposure_score if fid in assessments else 50.0
                try:
                    comp_light = evaluate_composition_and_lighting(
                        bgr=bgr,
                        face_analysis=f_res,
                        body_pose=p_res,
                        exposure_score=exp_score_metric,
                    )
                except Exception:
                    comp_light = CompositionAndLightingResult(
                        CompositionBreakdown(55.0, 55.0, 55.0, 55.0, 55.0, 0.5, 0.4, 0.2, 0.05),
                        LightingQualityBreakdown(55.0, 55.0, 55.0, 55.0, 110.0),
                    )

                main_face = f_res.main_face if (f_res and f_res.has_face) else None
                expr_score = (
                    main_face.expression.expression_appeal_score
                    if (main_face and main_face.expression)
                    else 50.0
                )
                jaw_score = (
                    main_face.jawline.jawline_score
                    if (fire_weights.include_jawline and main_face and main_face.jawline)
                    else (50.0 if fire_weights.include_jawline else None)
                )
                pose_conf = compute_pose_confidence_score(
                    pose_tags=[asdict(t) for t in p_tags.tags],
                    hand_gestures=[asdict(g) for g in h_res.gestures] if h_res else None,
                    upper_body_tags=[asdict(t) for t in ub_tags.tags],
                    gym_fit_tags=[asdict(t) for t in gf_tags.tags],
                    library_matches=[asdict(m) for m in lib_tags.matches],
                    has_pose=bool(p_res and p_res.has_pose),
                )
                if pose_conf < 50.0 and not (p_res and p_res.has_pose):
                    pose_conf = 50.0

                laion_entry = batch_laion.get(fid)
                if laion_entry is None or not laion_entry.available:
                    laion_entry = LaionAestheticResult(50.0, 5.25, "LAION neutral fallback", True)

                fire_res = compute_fire_score(
                    technical_quality_score=q_score,
                    comp_and_light=comp_light,
                    pose_confidence_score=pose_conf,
                    expression_score=expr_score,
                    laion_result=laion_entry,
                    jawline_score=jaw_score,
                    weights=fire_weights,
                )
                return fid, {
                    "face_res": f_res,
                    "pose_res": p_res,
                    "p_tags": p_tags,
                    "h_res": h_res,
                    "ub_tags": ub_tags,
                    "gf_tags": gf_tags,
                    "lib_tags": lib_tags,
                    "fire_dict": fire_res.to_dict(),
                }

            if is_lightweight or len(batch_items) == 1:
                batch_scored = [_score_rule_and_fire(item) for item in batch_items]
            else:
                with ThreadPoolExecutor(max_workers=min(8, max(2, len(batch_items)))) as rule_pool:
                    batch_scored = list(rule_pool.map(_score_rule_and_fire, batch_items))

            batch_meta_list: list[dict[str, object]] = []
            for fid, bundle in batch_scored:
                f_res = bundle["face_res"]
                p_res = bundle["pose_res"]
                p_tags = bundle["p_tags"]
                h_res = bundle["h_res"]
                ub_tags = bundle["ub_tags"]
                gf_tags = bundle["gf_tags"]
                lib_tags = bundle["lib_tags"]
                fire_dict = bundle["fire_dict"]  # type: ignore[assignment]

                face_results[fid] = f_res
                pose_results[fid] = p_res
                pose_tag_results[fid] = p_tags
                hand_results[fid] = h_res
                upper_body_results[fid] = ub_tags
                gym_fit_results[fid] = gf_tags
                pose_library_results[fid] = lib_tags
                fire_results[fid] = fire_dict  # type: ignore[assignment]

                entry = manifest_by_id[fid]
                raw_face_dict = f_res.to_dict() if f_res is not None else None  # type: ignore[union-attr]
                entry["face_analysis"] = strip_biometric_templates(raw_face_dict)
                entry["body_pose"] = p_res.to_dict() if p_res is not None else None  # type: ignore[union-attr]
                entry["pose_tags"] = p_tags.to_dict()  # type: ignore[union-attr]
                entry["hand_gestures"] = h_res.to_dict() if h_res is not None else None  # type: ignore[union-attr]
                entry["upper_body_angles"] = ub_tags.to_dict()  # type: ignore[union-attr]
                entry["gym_fit_poses"] = gf_tags.to_dict()  # type: ignore[union-attr]
                entry["pose_library"] = lib_tags.to_dict()  # type: ignore[union-attr]
                entry["fire_score_data"] = fire_dict
                batch_meta_list.append(_build_frame_metadata(job_id, entry).model_dump())

            done_kept = min(total_kept, start + len(batch_items))
            batch_pct = 65 + int((done_kept / max(1, total_kept)) * 33)
            _update_fields(
                status="analyzing_batch",
                progress=min(98, batch_pct),
                message=f"analyzed & streamed {done_kept}/{total_kept} hero frames…",
            )
            JOB_QUEUE.publish_event(
                job_id,
                "batch",
                {
                    "frames": batch_meta_list,
                    "progress": min(98, batch_pct),
                    "analyzed_count": done_kept,
                    "total_kept": total_kept,
                },
            )
            if is_lightweight:
                del preloaded_bgrs
                gc.collect()

        if all_clip_embeddings:
            cache_ids = list(all_clip_embeddings.keys())
            cache_vecs = [all_clip_embeddings[cid] for cid in cache_ids]
            np.savez(
                output_dir / "clip_embeddings.npz",
                frame_ids=np.array(cache_ids),
                embeddings=np.stack(cache_vecs, axis=0).astype(np.float32),
            )

        pose_tag_counts: dict[str, int] = {}
        for tag_res in pose_tag_results.values():
            for key in tag_res.tag_keys:  # type: ignore[attr-defined]
                pose_tag_counts[key] = pose_tag_counts.get(key, 0) + 1

        pose_library_tag_counts: dict[str, int] = {}
        for lib_res in pose_library_results.values():
            for pid in lib_res.match_ids:  # type: ignore[attr-defined]
                pose_library_tag_counts[pid] = pose_library_tag_counts.get(pid, 0) + 1

        hands_detected_frames = sum(1 for res in hand_results.values() if res.has_hands)  # type: ignore[attr-defined]
        gesture_tag_counts: dict[str, int] = {}
        for h_res in hand_results.values():
            for key in h_res.gesture_keys:  # type: ignore[attr-defined]
                gesture_tag_counts[key] = gesture_tag_counts.get(key, 0) + 1

        upper_body_tag_counts: dict[str, int] = {}
        for ub_res in upper_body_results.values():
            for key in ub_res.tag_keys:  # type: ignore[attr-defined]
                upper_body_tag_counts[key] = upper_body_tag_counts.get(key, 0) + 1

        gym_fit_tag_counts: dict[str, int] = {}
        for gf_res in gym_fit_results.values():
            for key in gf_res.tag_keys:  # type: ignore[attr-defined]
                gym_fit_tag_counts[key] = gym_fit_tag_counts.get(key, 0) + 1

        peak_fire_score, banger_count = normalize_video_fire_scores(fire_results)
        for fid, norm_fire in fire_results.items():
            if fid in manifest_by_id:
                manifest_by_id[fid]["fire_score_data"] = norm_fire

        fire_scores = [float(res["fire_score"]) for res in fire_results.values()]
        avg_fire_score = round(sum(fire_scores) / len(fire_scores), 2) if fire_scores else 0.0

        faces_detected_frames = sum(1 for res in face_results.values() if res.has_face)  # type: ignore[attr-defined]
        no_face_frames = sum(1 for res in face_results.values() if not res.has_face)  # type: ignore[attr-defined]
        multi_person_frames = sum(1 for res in face_results.values() if getattr(res, "face_count", 0) >= 2)
        poses_detected_frames = sum(1 for res in pose_results.values() if res.has_pose)  # type: ignore[attr-defined]
        appeal_scores = [
            res.main_face.expression.expression_appeal_score  # type: ignore[attr-defined]
            for res in face_results.values()
            if res.has_face and res.main_face is not None and res.main_face.expression is not None  # type: ignore[attr-defined]
        ]
        avg_expression_appeal = (
            round(sum(appeal_scores) / len(appeal_scores), 2) if appeal_scores else 50.0
        )
        jawline_scores = [
            res.main_face.jawline.jawline_score  # type: ignore[attr-defined]
            for res in face_results.values()
            if res.has_face and res.main_face is not None and res.main_face.jawline is not None  # type: ignore[attr-defined]
        ]
        avg_jawline_score = (
            round(sum(jawline_scores) / len(jawline_scores), 2) if jawline_scores else 50.0
        )

        _record_stage("face", total_kept, total_kept, detected=faces_detected_frames, neutral_fallback=no_face_frames)
        _record_stage("pose", total_kept, total_kept, detected=poses_detected_frames, neutral_fallback=total_kept - poses_detected_frames)
        _record_stage("expression", total_kept, total_kept, scored=len(appeal_scores), neutral_fallback=total_kept - len(appeal_scores))
        _record_stage("jawline", total_kept, total_kept, scored=len(jawline_scores), neutral_fallback=total_kept - len(jawline_scores))
        _record_stage("aesthetic", total_kept, len(fire_results), avg_fire=avg_fire_score)
        _record_stage(
            "ranking",
            len(fire_results),
            total_kept,
            peak_fire_score=peak_fire_score,
            banger_count=banger_count,
            distinct_clusters=summary.cluster_count,
        )

        edge_notices = _build_edge_notices(
            total_frames=summary.total_frames,
            kept_count=len(kept_frame_items),
            discard_breakdown=summary.discard_breakdown,
            faces_detected_frames=faces_detected_frames,
            poses_detected_frames=poses_detected_frames,
            multi_person_frames=multi_person_frames,
            orientation=result.video_metadata.orientation,
            duration_seconds=result.video_metadata.duration_seconds,
            was_trimmed=result.was_trimmed,
            trimmed_to_seconds=result.trimmed_to_seconds,
        )

        manifest["quality_summary"] = asdict(summary)
        manifest["face_summary"] = {
            "faces_detected_frames": faces_detected_frames,
            "no_face_frames": no_face_frames,
            "multi_person_frames": multi_person_frames,
            "average_expression_appeal": avg_expression_appeal,
            "average_jawline_score": avg_jawline_score,
        }
        manifest["pose_summary"] = {
            "poses_detected_frames": poses_detected_frames,
            "pose_tag_counts": pose_tag_counts,
            "pose_library_tag_counts": pose_library_tag_counts,
        }
        manifest["hand_summary"] = {
            "hands_detected_frames": hands_detected_frames,
            "gesture_tag_counts": gesture_tag_counts,
        }
        manifest["upper_body_summary"] = {
            "upper_body_tag_counts": upper_body_tag_counts,
            "gym_fit_tag_counts": gym_fit_tag_counts,
        }
        manifest["fire_summary"] = {
            "average_fire_score": avg_fire_score,
            "peak_fire_score": peak_fire_score,
            "banger_count": banger_count,
            "fire_weights": weights_cfg.model_dump(),
        }
        manifest["stage_logs"] = stage_logs
        manifest["edge_notices"] = [n.model_dump() for n in edge_notices]
        manifest["analysis_cached"] = True
        manifest["analysis_cached_at"] = datetime.now(timezone.utc).isoformat()
        manifest["biometric_templates_stored"] = False
        manifest["face_data_ephemeral"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        elapsed = round(time.perf_counter() - started_at, 2)
        completed_state = ExtractionProgressResponse(
            job_id=job_id,
            status="completed",
            progress=100,
            message=(
                f"kept {summary.kept_count} of {summary.total_frames} native "
                f"{result.video_metadata.width}×{result.video_metadata.height} frames in {elapsed:.1f}s"
            ),
            frames_extracted=summary.total_frames,
            fps_frame_count=result.fps_frame_count,
            keyframe_count=result.keyframe_count,
            kept_frames=summary.kept_count,
            discarded_frames=summary.discarded_count,
            discard_breakdown=summary.discard_breakdown,
            average_kept_score=summary.average_kept_score,
            faces_detected_frames=faces_detected_frames,
            no_face_frames=no_face_frames,
            poses_detected_frames=poses_detected_frames,
            average_expression_appeal=avg_expression_appeal,
            average_jawline_score=avg_jawline_score,
            average_fire_score=avg_fire_score,
            sample_fps=options.sample_fps,
            image_format=options.image_format,
            video_resolution=VideoResolution(
                width=result.video_metadata.width,
                height=result.video_metadata.height,
            ),
            orientation=result.video_metadata.orientation,
            duration_seconds=result.video_metadata.duration_seconds,
            was_trimmed=result.was_trimmed,
            trimmed_to_seconds=result.trimmed_to_seconds,
            multi_person_frames=multi_person_frames,
            edge_notices=edge_notices,
            resolution_verified=result.resolution_verified,
            queue_backend=queue_name,
            compute_device=device_label,
            cancelled=False,
            can_retry=False,
            elapsed_seconds=elapsed,
            error=None,
        )
        _persist_job_progress(job_file, completed_state)
        JOB_QUEUE.publish_event(job_id, "complete", completed_state.model_dump())

    except JobCancelledError:
        with _PROGRESS_LOCK:
            current = _PROGRESS_STORE.get(job_id)
        elapsed = round(time.perf_counter() - started_at, 2)
        cancelled_state = ExtractionProgressResponse(
            job_id=job_id,
            status="cancelled",
            progress=current.progress if current else 0,
            message="job cancelled — hit retry anytime to pick back up",
            frames_extracted=current.frames_extracted if current else 0,
            sample_fps=options.sample_fps,
            image_format=options.image_format,
            video_resolution=current.video_resolution if current else None,
            duration_seconds=current.duration_seconds if current else None,
            resolution_verified=False,
            queue_backend=queue_name,
            compute_device=device_label,
            cancelled=True,
            can_retry=True,
            elapsed_seconds=elapsed,
            error=None,
        )
        _persist_job_progress(job_file, cancelled_state)
        JOB_QUEUE.publish_event(job_id, "cancelled", cancelled_state.model_dump())

    except CorruptedVideoError as exc:
        with _PROGRESS_LOCK:
            current = _PROGRESS_STORE.get(job_id)
        elapsed = round(time.perf_counter() - started_at, 2)
        corrupt_state = ExtractionProgressResponse(
            job_id=job_id,
            status="failed",
            progress=current.progress if current else 0,
            message="oof, couldn't read this video file cleanly 🧩",
            frames_extracted=current.frames_extracted if current else 0,
            sample_fps=options.sample_fps,
            image_format=options.image_format,
            video_resolution=current.video_resolution if current else None,
            duration_seconds=current.duration_seconds if current else None,
            resolution_verified=False,
            queue_backend=queue_name,
            compute_device=device_label,
            cancelled=False,
            can_retry=True,
            elapsed_seconds=elapsed,
            error=str(exc),
        )
        _persist_job_progress(job_file, corrupt_state)
        JOB_QUEUE.publish_event(job_id, "error", corrupt_state.model_dump())

    except Exception as exc:
        with _PROGRESS_LOCK:
            current = _PROGRESS_STORE.get(job_id)
        elapsed = round(time.perf_counter() - started_at, 2)
        failed_state = ExtractionProgressResponse(
            job_id=job_id,
            status="failed",
            progress=current.progress if current else 0,
            message="frame extraction failed — retry to run again",
            frames_extracted=current.frames_extracted if current else 0,
            sample_fps=options.sample_fps,
            image_format=options.image_format,
            video_resolution=current.video_resolution if current else None,
            duration_seconds=current.duration_seconds if current else None,
            resolution_verified=False,
            queue_backend=queue_name,
            compute_device=device_label,
            cancelled=False,
            can_retry=True,
            elapsed_seconds=elapsed,
            error=str(exc),
        )
        _persist_job_progress(job_file, failed_state)
        JOB_QUEUE.publish_event(job_id, "error", failed_state.model_dump())

    finally:
        if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1":
            clear_thread_resources()
            gc.collect()


def _enqueue_job(
    job_id: str,
    job_file: Path,
    video_path: Path,
    options: ExtractRequest,
    message: str = "queued in background worker…",
) -> ExtractionProgressResponse:
    initial_state = ExtractionProgressResponse(
        job_id=job_id,
        status="queued",
        progress=2,
        message=message,
        frames_extracted=0,
        sample_fps=options.sample_fps,
        image_format=options.image_format,
        queue_backend=JOB_QUEUE.backend_name,
        compute_device=get_device_label(),
        cancelled=False,
        can_retry=False,
    )
    _persist_job_progress(job_file, initial_state, save_options=options)
    output_dir = FRAMES_DIR / job_id
    JOB_QUEUE.enqueue(job_id, _run_extraction_worker, job_id, job_file, video_path, output_dir, options)
    return initial_state


def recover_unfinished_jobs_on_startup(auto_resume: bool = True) -> dict[str, str]:
    """Scan persisted job files on startup and resume or mark interrupted jobs."""
    ensure_storage_dirs()
    outcomes: dict[str, str] = {}
    for job_file in sorted(JOBS_DIR.glob("*.json")):
        try:
            raw = json.loads(job_file.read_text(encoding="utf-8"))
            job = JobMetadata(**raw)
        except Exception:
            continue

        if job.status not in _ACTIVE_STATUSES:
            continue

        job_id = job.job_id
        manifest_file = FRAMES_DIR / job_id / "manifest.json"
        if manifest_file.is_file():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest.get("analysis_cached"):
                    opts = job.last_extract_options or ExtractRequest(
                        sample_fps=DEFAULT_SAMPLE_FPS,
                        include_keyframes=True,
                        image_format=DEFAULT_IMAGE_FORMAT,
                    )
                    done_state = (job.extraction or ExtractionProgressResponse(
                        job_id=job_id,
                        status="completed",
                        progress=100,
                        message="analysis recovered after restart",
                        sample_fps=opts.sample_fps,
                        image_format=opts.image_format,
                    )).model_copy(
                        update={
                            "status": "completed",
                            "progress": 100,
                            "message": "analysis recovered after restart",
                            "can_retry": False,
                            "error": None,
                        }
                    )
                    _persist_job_progress(job_file, done_state)
                    outcomes[job_id] = "completed"
                    continue
            except Exception:
                pass

        video_path = Path(job.stored_path)
        opts = job.last_extract_options or ExtractRequest(
            sample_fps=DEFAULT_SAMPLE_FPS,
            include_keyframes=True,
            image_format=DEFAULT_IMAGE_FORMAT,
        )
        if auto_resume and video_path.is_file():
            logger.info("[job=%s] recovering unfinished job (was %s) from last checkpoint", job_id, job.status)
            _enqueue_job(
                job_id,
                job_file,
                video_path,
                opts,
                message="the server restarted, resuming from last checkpoint…",
            )
            outcomes[job_id] = "resumed"
        else:
            can_retry = video_path.is_file()
            reason = (
                "Server restarted mid-job; retry to resume."
                if can_retry
                else "Server restarted mid-job and source video is no longer available."
            )
            interrupted_state = (job.extraction or ExtractionProgressResponse(
                job_id=job_id,
                status="interrupted",
                progress=0,
                message="the server restarted mid-job",
                sample_fps=opts.sample_fps,
                image_format=opts.image_format,
            )).model_copy(
                update={
                    "status": "interrupted",
                    "message": "the server restarted mid-job",
                    "can_retry": can_retry,
                    "error": reason,
                }
            )
            _persist_job_progress(job_file, interrupted_state)
            outcomes[job_id] = "interrupted"

    return outcomes


@router.post(
    "/videos/{job_id}/extract",
    response_model=ExtractionProgressResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_extraction(
    job_id: str,
    payload: ExtractRequest | None = Body(default=None),
) -> ExtractionProgressResponse:
    """Enqueue native-resolution extraction & parallel analysis in the background job queue."""
    ensure_storage_dirs()
    job_file, job = _load_job_or_404(job_id)

    video_path = Path(job.stored_path)
    if not video_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded video file is missing from storage.",
        )

    with _PROGRESS_LOCK:
        existing = _PROGRESS_STORE.get(job_id)
        if existing and existing.status in _ACTIVE_STATUSES:
            return existing

    options = payload or ExtractRequest(
        sample_fps=DEFAULT_SAMPLE_FPS,
        include_keyframes=True,
        image_format=DEFAULT_IMAGE_FORMAT,
    )
    return _enqueue_job(job_id, job_file, video_path, options)


@router.post("/jobs/{job_id}/cancel", response_model=ExtractionProgressResponse)
async def cancel_extraction_job(job_id: str) -> ExtractionProgressResponse:
    """Cancel an in-flight background extraction/analysis job."""
    job_file, job = _load_job_or_404(job_id)
    JOB_QUEUE.request_cancel(job_id)

    with _PROGRESS_LOCK:
        cur = _PROGRESS_STORE.get(job_id) or job.extraction

    if cur and cur.status == "completed":
        return cur

    opts = job.last_extract_options or ExtractRequest()
    cancelled_state = (cur.model_copy() if cur else ExtractionProgressResponse(
        job_id=job_id,
        status="cancelled",
        progress=0,
        message="job cancelled — hit retry anytime to pick back up",
        sample_fps=opts.sample_fps,
        image_format=opts.image_format,
    )).model_copy(
        update={
            "status": "cancelled",
            "message": "job cancelled — hit retry anytime to pick back up",
            "cancelled": True,
            "can_retry": True,
            "queue_backend": JOB_QUEUE.backend_name,
            "compute_device": get_device_label(),
        }
    )
    _persist_job_progress(job_file, cancelled_state)
    JOB_QUEUE.publish_event(job_id, "cancelled", cancelled_state.model_dump())
    return cancelled_state


@router.post(
    "/jobs/{job_id}/retry",
    response_model=ExtractionProgressResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_extraction_job(
    job_id: str,
    payload: ExtractRequest | None = Body(default=None),
) -> ExtractionProgressResponse:
    """Retry a failed or cancelled job without re-uploading the source video."""
    ensure_storage_dirs()
    job_file, job = _load_job_or_404(job_id)

    video_path = Path(job.stored_path)
    if not video_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded video file is missing from storage.",
        )

    options = payload or job.last_extract_options or ExtractRequest(
        sample_fps=DEFAULT_SAMPLE_FPS,
        include_keyframes=True,
        image_format=DEFAULT_IMAGE_FORMAT,
    )
    return _enqueue_job(job_id, job_file, video_path, options, message="retrying queued job…")


@router.get("/jobs/{job_id}/stream")
async def stream_extraction_events(job_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) stream pushing live progress and newly analyzed frame batches."""
    _load_job_or_404(job_id)

    async def _event_generator():
        sub_q = JOB_QUEUE.subscribe(job_id, replay_batches=True)
        try:
            initial = await get_extraction_progress(job_id)
            yield f"event: progress\ndata: {initial.model_dump_json()}\n\n"
            if initial.status in {"completed", "failed", "cancelled"}:
                term_ev = (
                    "complete"
                    if initial.status == "completed"
                    else ("cancelled" if initial.status == "cancelled" else "error")
                )
                yield f"event: {term_ev}\ndata: {initial.model_dump_json()}\n\n"
                return

            last_heartbeat = time.monotonic()
            while True:
                try:
                    msg = await asyncio.to_thread(sub_q.get, True, 0.5)
                    ev_type = msg["event"]
                    payload_json = json.dumps(msg["data"])
                    yield f"event: {ev_type}\ndata: {payload_json}\n\n"
                    last_heartbeat = time.monotonic()
                    if ev_type in {"complete", "cancelled", "error"}:
                        break
                except queue.Empty:
                    cur = await get_extraction_progress(job_id)
                    if cur.status in {"completed", "failed", "cancelled"}:
                        term_ev = (
                            "complete"
                            if cur.status == "completed"
                            else ("cancelled" if cur.status == "cancelled" else "error")
                        )
                        yield f"event: {term_ev}\ndata: {cur.model_dump_json()}\n\n"
                        break
                    if time.monotonic() - last_heartbeat >= 10.0:
                        yield "event: heartbeat\ndata: {}\n\n"
                        last_heartbeat = time.monotonic()
        finally:
            JOB_QUEUE.unsubscribe(job_id, sub_q)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}/progress", response_model=ExtractionProgressResponse)
@router.get("/videos/{job_id}/progress", response_model=ExtractionProgressResponse)
async def get_extraction_progress(job_id: str) -> ExtractionProgressResponse:
    """Return current extraction/filtering progress and native-resolution status."""
    with _PROGRESS_LOCK:
        live = _PROGRESS_STORE.get(job_id)
    if live is not None:
        return live

    _, job = _load_job_or_404(job_id)
    if job.extraction is not None:
        return job.extraction

    return ExtractionProgressResponse(
        job_id=job_id,
        status=job.status,
        progress=0,
        message="waiting to extract frames…",
        frames_extracted=0,
        sample_fps=DEFAULT_SAMPLE_FPS,
        image_format=DEFAULT_IMAGE_FORMAT,
    )


def _build_edge_notices(
    *,
    total_frames: int,
    kept_count: int,
    discard_breakdown: dict[str, int],
    faces_detected_frames: int,
    poses_detected_frames: int,
    multi_person_frames: int,
    orientation: str | None,
    duration_seconds: float | None,
    was_trimmed: bool,
    trimmed_to_seconds: float | None,
) -> list[EdgeNoticeSchema]:
    notices: list[EdgeNoticeSchema] = []
    if was_trimmed and trimmed_to_seconds:
        notices.append(
            EdgeNoticeSchema(
                code="trimmed_long_video",
                severity="info",
                message=(
                    f"marathon clip alert 🏃‍♂️ trimmed analysis to the first {int(trimmed_to_seconds)}s "
                    f"of {int(duration_seconds or trimmed_to_seconds)}s so u aren't waiting forever!"
                ),
            )
        )

    underexposed = int(discard_breakdown.get("underexposed", 0))
    if (underexposed >= 2 and underexposed / max(1, total_frames) >= 0.5) or (
        kept_count == 0 and underexposed > 0
    ):
        notices.append(
            EdgeNoticeSchema(
                code="very_dark",
                severity="warn",
                message=(
                    "bestie is this filmed in a cave at 3am? 🕯️ very dark lighting detected — "
                    "brighter light helps jawline & aesthetic pop!"
                ),
            )
        )

    blurry = int(discard_breakdown.get("blurry", 0)) + int(discard_breakdown.get("motion_blur", 0))
    if (blurry >= 2 and blurry / max(1, total_frames) >= 0.5) or (
        kept_count == 0 and blurry > 0
    ):
        notices.append(
            EdgeNoticeSchema(
                code="very_shaky",
                severity="warn",
                message=(
                    "stabilize check 🫨 super shaky or blurry motion — hold steady for a beat! "
                    "We kept fallback recovery shots below."
                ),
            )
        )

    if kept_count > 0 and faces_detected_frames == 0 and poses_detected_frames == 0:
        notices.append(
            EdgeNoticeSchema(
                code="no_people",
                severity="warn",
                message=(
                    "bestie this video is giving blank wall 👀 try one with u in it — "
                    "or browse scenic frames below!"
                ),
            )
        )

    if multi_person_frames > 0:
        notices.append(
            EdgeNoticeSchema(
                code="multiple_people",
                severity="info",
                message=(
                    f"spotted a whole squad in {multi_person_frames} frames 📸 locking onto the main "
                    "subject automatically!"
                ),
            )
        )

    if orientation == "vertical":
        notices.append(
            EdgeNoticeSchema(
                code="orientation",
                severity="info",
                message="📱 vertical clip (9:16 Reels / TikTok framing)",
            )
        )
    elif orientation == "horizontal":
        notices.append(
            EdgeNoticeSchema(
                code="orientation",
                severity="info",
                message="🖥️ horizontal clip (16:9 widescreen framing)",
            )
        )

    return notices


def _build_frame_metadata(job_id: str, item: dict) -> FrameMetadata:
    return FrameMetadata(
        frame_id=item["frame_id"],
        video_id=item["video_id"],
        filename=item["filename"],
        url=f"/api/jobs/{job_id}/frames/{item['filename']}",
        thumbnail_url=f"/api/jobs/{job_id}/thumbs/{item['frame_id']}.jpg",
        timestamp_seconds=float(item["timestamp_seconds"]),
        width=int(item["width"]),
        height=int(item["height"]),
        format=str(item["format"]),
        sample_type=str(item["sample_type"]),
        is_keyframe=bool(item["is_keyframe"]),
        size_bytes=int(item["size_bytes"]),
        quality_score=float(item.get("quality_score", 0.0)),
        phash=str(item.get("phash", "")),
        metrics=(
            FrameQualityMetricsSchema(**item["metrics"])
            if item.get("metrics") is not None
            else None
        ),
        kept=bool(item.get("kept", True)),
        discard_reason=item.get("discard_reason"),
        cluster_id=item.get("cluster_id"),
        duplicate_of=item.get("duplicate_of"),
        face_analysis=(
            FaceAnalysisSchema(**item["face_analysis"])
            if item.get("face_analysis") is not None
            else None
        ),
        body_pose=(
            BodyPoseSchema(**item["body_pose"])
            if item.get("body_pose") is not None
            else None
        ),
        pose_tags=(
            PoseClassificationSchema(**item["pose_tags"])
            if item.get("pose_tags") is not None
            else None
        ),
        hand_gestures=(
            HandGestureAnalysisSchema(**item["hand_gestures"])
            if item.get("hand_gestures") is not None
            else None
        ),
        upper_body_angles=(
            UpperBodyAnalysisSchema(**item["upper_body_angles"])
            if item.get("upper_body_angles") is not None
            else None
        ),
        gym_fit_poses=(
            GymFitAnalysisSchema(**item["gym_fit_poses"])
            if item.get("gym_fit_poses") is not None
            else None
        ),
        pose_library=(
            PoseLibraryResultSchema(**item["pose_library"])
            if item.get("pose_library") is not None
            else None
        ),
        fire_score_data=(
            FireScoreResultSchema(**item["fire_score_data"])
            if item.get("fire_score_data") is not None
            else None
        ),
    )


def _build_job_frames_response(job_id: str, manifest: dict) -> JobFramesResponse:
    meta = manifest.get("video_metadata") or {}
    quality_summary = manifest.get("quality_summary") or {}
    face_summary = manifest.get("face_summary") or {}
    pose_summary = manifest.get("pose_summary") or {}
    hand_summary = manifest.get("hand_summary") or {}
    upper_body_summary = manifest.get("upper_body_summary") or {}
    fire_summary = manifest.get("fire_summary") or {}
    resolution = (
        VideoResolution(width=int(meta["width"]), height=int(meta["height"]))
        if "width" in meta and "height" in meta
        else None
    )

    frames = [_build_frame_metadata(job_id, item) for item in manifest.get("frames", [])]

    kept_count = int(quality_summary.get("kept_count", sum(1 for f in frames if f.kept)))
    discarded_count = int(
        quality_summary.get("discarded_count", len(frames) - kept_count)
    )
    fire_weights_raw = fire_summary.get("fire_weights")

    orientation = meta.get("orientation")
    if orientation is None and resolution is not None:
        orientation = compute_orientation(resolution.width, resolution.height)
    raw_notices = manifest.get("edge_notices", [])
    notices = [EdgeNoticeSchema(**n) for n in raw_notices] if raw_notices else []

    return JobFramesResponse(
        job_id=job_id,
        total_frames=len(frames),
        kept_frames=kept_count,
        discarded_frames=discarded_count,
        discard_breakdown=dict(quality_summary.get("discard_breakdown", {})),
        cluster_count=int(quality_summary.get("cluster_count", 0)),
        average_kept_score=float(quality_summary.get("average_kept_score", 0.0)),
        faces_detected_frames=int(face_summary.get("faces_detected_frames", 0)),
        no_face_frames=int(face_summary.get("no_face_frames", 0)),
        poses_detected_frames=int(pose_summary.get("poses_detected_frames", 0)),
        pose_tag_counts=dict(pose_summary.get("pose_tag_counts", {})),
        hands_detected_frames=int(hand_summary.get("hands_detected_frames", 0)),
        gesture_tag_counts=dict(hand_summary.get("gesture_tag_counts", {})),
        upper_body_tag_counts=dict(upper_body_summary.get("upper_body_tag_counts", {})),
        gym_fit_tag_counts=dict(upper_body_summary.get("gym_fit_tag_counts", {})),
        pose_library_tag_counts=dict(pose_summary.get("pose_library_tag_counts", {})),
        average_expression_appeal=float(face_summary.get("average_expression_appeal", 0.0)),
        average_jawline_score=float(face_summary.get("average_jawline_score", 0.0)),
        average_fire_score=float(fire_summary.get("average_fire_score", 0.0)),
        peak_fire_score=float(
            fire_summary.get(
                "peak_fire_score",
                max(
                    (
                        float(f.fire_score_data.fire_score)
                        if f.fire_score_data is not None
                        else float(f.quality_score)
                    )
                    for f in frames
                    if f.kept
                )
                if any(f.kept for f in frames)
                else 0.0,
            )
        ),
        banger_count=int(
            fire_summary.get(
                "banger_count",
                max(min(8, kept_count), (kept_count + 4) // 5) if kept_count > 0 else 0,
            )
        ),
        fire_weights=(
            FireScoreWeightsSchema(**fire_weights_raw)
            if fire_weights_raw is not None
            else FireScoreWeightsSchema()
        ),
        fps_frame_count=int(manifest.get("fps_frame_count", 0)),
        keyframe_count=int(manifest.get("keyframe_count", 0)),
        resolution_verified=bool(manifest.get("resolution_verified", False)),
        video_resolution=resolution,
        orientation=orientation,
        duration_seconds=float(meta["duration_seconds"]) if "duration_seconds" in meta else None,
        was_trimmed=bool(manifest.get("was_trimmed", False)),
        trimmed_to_seconds=(
            float(manifest["trimmed_to_seconds"])
            if manifest.get("trimmed_to_seconds") is not None
            else None
        ),
        multi_person_frames=int(face_summary.get("multi_person_frames", 0)),
        edge_notices=notices,
        stage_logs=list(manifest.get("stage_logs", [])),
        frames=frames,
    )


@router.get("/jobs/{job_id}/frames", response_model=JobFramesResponse)
async def list_extracted_frames(job_id: str) -> JobFramesResponse:
    """Return extracted frames with quality, face, pose, hand, and fire score metadata."""
    _load_job_or_404(job_id)
    manifest_file = FRAMES_DIR / job_id / "manifest.json"
    if not manifest_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Extracted frames are not available for this job yet.",
        )

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    return _build_job_frames_response(job_id, manifest)


@router.get("/trending-vibes", response_model=list[str])
async def list_trending_vibes() -> list[str]:
    """Return curated trending vibe suggestion chips."""
    return TRENDING_VIBES


@router.post("/jobs/{job_id}/vibe-search", response_model=VibeSearchResponse)
async def search_job_by_vibe(
    job_id: str,
    payload: VibeSearchRequest,
) -> VibeSearchResponse:
    """Rank kept frames against a plain-language vibe using CLIP + translated filter weights."""
    _load_job_or_404(job_id)
    job_dir = FRAMES_DIR / job_id
    manifest_file = job_dir / "manifest.json"
    if not manifest_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Extracted frames are not available for this job yet.",
        )

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    kept_frames = [item for item in manifest.get("frames", []) if item.get("kept", True)]

    result = rank_frames_by_vibe(
        vibe=payload.vibe,
        kept_manifest_frames=kept_frames,
        embeddings_cache_path=job_dir / "clip_embeddings.npz",
        top_k=payload.top_k,
        use_llm=payload.use_llm,
    )

    return VibeSearchResponse(
        job_id=job_id,
        vibe=result.vibe,
        translation=VibeTranslationSchema(**result.translation.to_dict()),
        ranked_frames=[
            VibeRankedFrameSchema(
                frame_id=rf.frame_id,
                rank=rf.rank,
                vibe_score=rf.vibe_score,
                clip_similarity_score=rf.clip_similarity_score,
                weighted_filter_score=rf.weighted_filter_score,
                tag_alignment_score=rf.tag_alignment_score,
                matched_vibe_tags=rf.matched_vibe_tags,
            )
            for rf in result.ranked_frames
        ],
    )


@router.post("/jobs/{job_id}/rescore", response_model=JobFramesResponse)
async def rescore_job_frames(
    job_id: str,
    weights_payload: FireScoreWeightsSchema,
) -> JobFramesResponse:
    """Recompute 0-100 fire scores instantaneously using updated configurable weights."""
    _load_job_or_404(job_id)
    manifest_file = FRAMES_DIR / job_id / "manifest.json"
    if not manifest_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Extracted frames are not available for this job yet.",
        )

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    fire_weights = FireScoreWeights(**weights_payload.model_dump())

    rescored_map: dict[str, dict[str, Any]] = {}
    rescored_items: dict[str, dict[str, Any]] = {}
    for item in manifest.get("frames", []):
        existing = item.get("fire_score_data")
        if not item.get("kept", True) or existing is None:
            continue

        comp = CompositionBreakdown(**existing["composition_detail"])
        light = LightingQualityBreakdown(**existing["lighting_detail"])
        laion_raw = existing.get("laion_detail")
        laion_obj = LaionAestheticResult(**laion_raw) if laion_raw is not None else None
        comps = existing["components"]

        updated = compute_fire_score(
            technical_quality_score=float(comps["technical_quality"]),
            comp_and_light=CompositionAndLightingResult(composition=comp, lighting=light),
            pose_confidence_score=float(comps["pose_confidence"]),
            expression_score=comps.get("expression"),
            laion_result=laion_obj,
            jawline_score=comps.get("jawline"),
            weights=fire_weights,
        )
        fid = item["frame_id"]
        rescored_map[fid] = updated.to_dict()
        rescored_items[fid] = item

    peak_fire_score, banger_count = normalize_video_fire_scores(rescored_map)
    for fid, norm_data in rescored_map.items():
        rescored_items[fid]["fire_score_data"] = norm_data

    fire_scores = [float(d["fire_score"]) for d in rescored_map.values()]
    avg_fire = round(sum(fire_scores) / len(fire_scores), 2) if fire_scores else 0.0
    manifest["fire_summary"] = {
        "average_fire_score": avg_fire,
        "peak_fire_score": peak_fire_score,
        "banger_count": banger_count,
        "fire_weights": weights_payload.model_dump(),
    }
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return _build_job_frames_response(job_id, manifest)


@router.get("/trending-vibes", response_model=list[str])
async def list_trending_vibes() -> list[str]:
    """Return curated trending vibe suggestion chips."""
    return TRENDING_VIBES


@router.post("/jobs/{job_id}/vibe-search", response_model=VibeSearchResponse)
async def search_job_by_vibe(
    job_id: str,
    payload: VibeSearchRequest,
) -> VibeSearchResponse:
    """Rank kept frames against a plain-language vibe using CLIP + translated filter weights."""
    _load_job_or_404(job_id)
    job_dir = FRAMES_DIR / job_id
    manifest_file = job_dir / "manifest.json"
    if not manifest_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Extracted frames are not available for this job yet.",
        )

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    kept_frames = [item for item in manifest.get("frames", []) if item.get("kept", True)]

    result = rank_frames_by_vibe(
        vibe=payload.vibe,
        kept_manifest_frames=kept_frames,
        embeddings_cache_path=job_dir / "clip_embeddings.npz",
        top_k=payload.top_k,
        use_llm=payload.use_llm,
    )

    return VibeSearchResponse(
        job_id=job_id,
        vibe=result.vibe,
        translation=VibeTranslationSchema(**result.translation.to_dict()),
        ranked_frames=[
            VibeRankedFrameSchema(
                frame_id=rf.frame_id,
                rank=rf.rank,
                vibe_score=rf.vibe_score,
                clip_similarity_score=rf.clip_similarity_score,
                weighted_filter_score=rf.weighted_filter_score,
                tag_alignment_score=rf.tag_alignment_score,
                matched_vibe_tags=rf.matched_vibe_tags,
            )
            for rf in result.ranked_frames
        ],
    )


@router.get("/pose-library", response_model=list[PoseLibraryCatalogItemSchema])
async def list_pose_library_catalog() -> list[PoseLibraryCatalogItemSchema]:
    """Return the JSON-configured pose library catalog so UI filters stay in sync."""
    return [
        PoseLibraryCatalogItemSchema(
            id=entry.id,
            label=entry.label,
            emoji=entry.emoji,
            display_label=f"{entry.label} {entry.emoji}".strip(),
            description=entry.description,
            category=entry.category,
        )
        for entry in get_pose_library()
    ]


@router.get("/jobs/{job_id}/frames/{filename}")
async def get_extracted_frame_file(
    job_id: str,
    filename: str,
    download: bool = False,
) -> FileResponse:
    """Serve an individual extracted frame image file at native resolution."""
    _load_job_or_404(job_id)
    safe_name = Path(filename).name
    if safe_name != filename or safe_name in {"", ".", ".."}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")

    frame_path = FRAMES_DIR / job_id / safe_name
    if not frame_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frame not found.")

    media_type = "image/png" if frame_path.suffix.lower() == ".png" else "image/jpeg"
    if download:
        return FileResponse(path=frame_path, media_type=media_type, filename=safe_name)
    return FileResponse(path=frame_path, media_type=media_type)


@router.get("/jobs/{job_id}/thumbs/{filename}")
async def get_frame_thumbnail_file(job_id: str, filename: str) -> FileResponse:
    """Serve lightweight grid thumbnail (~600px JPEG), falling back to full-res frame."""
    _load_job_or_404(job_id)
    safe_name = Path(filename).name
    if safe_name != filename or safe_name in {"", ".", ".."}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")

    thumb_path = FRAMES_DIR / job_id / "thumbs" / safe_name
    if thumb_path.is_file():
        return FileResponse(path=thumb_path, media_type="image/jpeg")

    stem = Path(safe_name).stem
    for ext in ("png", "jpg"):
        orig = FRAMES_DIR / job_id / f"{stem}.{ext}"
        if orig.is_file():
            media_type = "image/png" if ext == "png" else "image/jpeg"
            return FileResponse(path=orig, media_type=media_type)

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail not found.")
