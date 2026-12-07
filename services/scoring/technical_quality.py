"""Technical frame quality scoring and perceptual-hash deduplication."""

from __future__ import annotations

import gc
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from services.analysis._runtime import downscale_bgr_max_dim, load_bgr_for_inference
from services.queue.job_queue import JobCancelledError


@dataclass(frozen=True)
class FrameQualityMetrics:
    """Individual technical quality sub-scores (0-100) and raw diagnostics."""

    blur_score: float
    laplacian_variance: float
    motion_blur_score: float
    exposure_score: float
    exposure_status: str
    mean_luminance: float
    noise_score: float
    noise_sigma: float
    compression_score: float
    blockiness_ratio: float


@dataclass(frozen=True)
class FrameQualityAssessment:
    """Complete technical assessment and keep/discard decision for a frame."""

    frame_id: str
    quality_score: float
    phash: str
    metrics: FrameQualityMetrics
    kept: bool
    discard_reason: str | None = None
    cluster_id: str | None = None
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment to a JSON-friendly dictionary."""
        return {
            "frame_id": self.frame_id,
            "quality_score": self.quality_score,
            "phash": self.phash,
            "metrics": asdict(self.metrics),
            "kept": self.kept,
            "discard_reason": self.discard_reason,
            "cluster_id": self.cluster_id,
            "duplicate_of": self.duplicate_of,
        }


@dataclass(frozen=True)
class QualityFilterSummary:
    """Aggregate counts and breakdown of kept vs. discarded frames."""

    total_frames: int
    kept_count: int
    discarded_count: int
    discard_breakdown: dict[str, int]
    cluster_count: int
    average_kept_score: float


def compute_phash(gray: np.ndarray) -> str:
    """Compute a 64-bit DCT perceptual hash (pHash) returned as 16 hex chars."""
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].flatten()
    # Exclude the DC component [0] so brightness offsets don't alter the hash.
    ac = low_freq[1:]
    median_val = float(np.median(ac))
    bits = (low_freq > median_val).astype(np.uint8)
    bits[0] = 0
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming distance between two 64-bit hex perceptual hashes."""
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def _score_blur(gray: np.ndarray) -> tuple[float, float]:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())
    score = 100.0 * math.log1p(max(0.0, lap_var)) / math.log1p(1500.0)
    return round(min(100.0, max(0.0, score)), 2), round(lap_var, 2)


def _score_motion_blur(gray: np.ndarray) -> float:
    """Estimate directional motion blur using 2nd-to-1st derivative steepness along X and Y."""
    gray_f = gray.astype(np.float64)
    gx = np.abs(cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3))

    dxx = np.abs(cv2.Sobel(gray_f, cv2.CV_64F, 2, 0, ksize=3))
    dyy = np.abs(cv2.Sobel(gray_f, cv2.CV_64F, 0, 2, ksize=3))

    eps = 1e-6
    mean_gx = float(gx.mean())
    mean_gy = float(gy.mean())

    # If the frame is almost completely flat, motion blur cannot be measured reliably;
    # blur/exposure checks handle flat frames.
    if max(mean_gx, mean_gy) < 1.5:
        return 35.0

    ratio_x = float(dxx.mean()) / (mean_gx + eps) if mean_gx >= 1.5 else 1.0
    ratio_y = float(dyy.mean()) / (mean_gy + eps) if mean_gy >= 1.5 else 1.0

    # Sharp edges typically yield d2/d1 around 1.2 - 2.2; motion-blurred ramps drop below 0.75.
    min_ratio = min(ratio_x, ratio_y)
    max_ratio = max(ratio_x, ratio_y)
    symmetry = min_ratio / (max_ratio + eps) if max_ratio > 0 else 1.0

    steepness_score = min(1.0, max(0.0, (min_ratio - 0.35) / 1.15))
    combined = 0.72 * steepness_score + 0.28 * symmetry
    return round(min(100.0, max(0.0, combined * 100.0)), 2)


def _score_exposure(gray: np.ndarray) -> tuple[float, str, float]:
    mean_luma = float(gray.mean())
    dark_clip = float(np.mean(gray <= 15))
    bright_clip = float(np.mean(gray >= 242))
    p5, p95 = np.percentile(gray, [5, 95])
    dynamic_range = float(p95 - p5)

    if mean_luma < 38.0 or dark_clip > 0.55:
        status = "underexposed"
    elif mean_luma > 218.0 or bright_clip > 0.55:
        status = "overexposed"
    else:
        status = "ok"

    # Ideal mean luminance centered around 128; smooth penalty as it approaches 0 or 255.
    center_penalty = abs(mean_luma - 128.0) / 128.0
    luma_score = max(0.0, 1.0 - (center_penalty**1.6))

    clip_penalty = max(dark_clip, bright_clip)
    clip_score = max(0.0, 1.0 - max(0.0, (clip_penalty - 0.08) / 0.52))

    range_score = min(1.0, max(0.0, dynamic_range / 110.0))

    raw_score = (0.45 * luma_score + 0.35 * clip_score + 0.20 * range_score) * 100.0
    if status != "ok":
        raw_score = min(raw_score, 25.0)

    return round(min(100.0, max(0.0, raw_score)), 2), status, round(mean_luma, 2)


def _score_noise(gray: np.ndarray) -> tuple[float, float]:
    """Estimate sensor noise sigma using Immerkaer's fast 3x3 noise operator + MAD."""
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    response = np.abs(cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel))

    # Restrict to smoother half of pixels so clean sharp edges aren't miscounted as noise.
    grad_mag = np.abs(cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 1, 1, ksize=3))
    smooth_mask = grad_mag <= np.percentile(grad_mag, 60)
    smooth_resp = response[smooth_mask] if np.any(smooth_mask) else response.ravel()

    mad = float(np.median(smooth_resp))
    sigma = mad / (0.6745 * 6.0)

    score = 100.0 * math.exp(-max(0.0, sigma - 1.0) / 10.5)
    return round(min(100.0, max(0.0, score)), 2), round(sigma, 2)


def _score_compression_artifacts(gray: np.ndarray) -> tuple[float, float]:
    """Measure 8x8 DCT block-boundary periodicity typical of heavy JPEG/MPEG compression."""
    h, w = gray.shape
    if h < 32 or w < 32:
        return 90.0, 1.0

    gray_f = gray.astype(np.float64)
    dx = np.abs(gray_f[:, 1:] - gray_f[:, :-1])
    dy = np.abs(gray_f[1:, :] - gray_f[:-1, :])

    # Compare diffs on the 8-pixel block grid (offset 7) against the other 7 offsets (0..6),
    # ignoring strong real edges (> 35) so crisp natural/geometric lines do not look like blocking.
    x_phases = []
    y_phases = []
    for offset in range(8):
        x_slice = dx[:, offset::8]
        x_soft = x_slice[x_slice <= 35.0]
        x_phases.append(float(x_soft.mean()) if x_soft.size else 0.0)

        y_slice = dy[offset::8, :]
        y_soft = y_slice[y_slice <= 35.0]
        y_phases.append(float(y_soft.mean()) if y_soft.size else 0.0)

    x_boundary = x_phases[7]
    x_other_mean = float(np.mean(x_phases[:7]))
    x_other_max = float(np.max(x_phases[:7]))

    y_boundary = y_phases[7]
    y_other_mean = float(np.mean(y_phases[:7]))
    y_other_max = float(np.max(y_phases[:7]))

    boundary_energy = (x_boundary + y_boundary) / 2.0
    other_mean = (x_other_mean + y_other_mean) / 2.0
    other_max = (x_other_max + y_other_max) / 2.0

    if boundary_energy < 0.4:
        return 95.0, 1.0

    # True 8x8 compression artifacts spike specifically at offset 7 compared to all other offsets.
    ratio_vs_mean = boundary_energy / max(0.25, other_mean)
    ratio_vs_max = boundary_energy / max(0.25, other_max)
    effective_ratio = 0.5 * ratio_vs_mean + 0.5 * ratio_vs_max

    if effective_ratio <= 1.18:
        score = 96.0
    else:
        score = 96.0 * math.exp(-((effective_ratio - 1.18) / 0.65))

    return round(min(100.0, max(0.0, score)), 2), round(effective_ratio, 3)


def evaluate_frame_quality(image_path: Path) -> tuple[float, FrameQualityMetrics, str]:
    """Score a single frame image across blur, motion blur, exposure, noise, and compression.

    Evaluates metrics on a max-1080p working copy so 4K/8K frames have consistent spatial
    frequency scales and fast CPU evaluation, leaving originals untouched.
    """
    is_lightweight = os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1"
    if is_lightweight:
        working_bgr = load_bgr_for_inference(image_path, max_dim=480)
    else:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to read frame image: {image_path}")
        working_bgr = downscale_bgr_max_dim(bgr, max_dim=1080)
        del bgr
    gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)

    blur_score, lap_var = _score_blur(gray)
    motion_blur_score = _score_motion_blur(gray)
    exposure_score, exposure_status, mean_luma = _score_exposure(gray)
    noise_score, noise_sigma = _score_noise(gray)
    compression_score, blockiness_ratio = _score_compression_artifacts(gray)
    phash = compute_phash(gray)

    weighted = (
        0.35 * blur_score
        + 0.20 * motion_blur_score
        + 0.20 * exposure_score
        + 0.13 * noise_score
        + 0.12 * compression_score
    )

    # Gate overall score if a single severe flaw ruins usability.
    if exposure_status != "ok":
        weighted = min(weighted, exposure_score + 6.0)
    if blur_score < 28.0:
        weighted = min(weighted, blur_score + 10.0)
    if motion_blur_score < 28.0:
        weighted = min(weighted, motion_blur_score + 10.0)

    quality_score = round(min(100.0, max(0.0, weighted)), 2)

    metrics = FrameQualityMetrics(
        blur_score=blur_score,
        laplacian_variance=lap_var,
        motion_blur_score=motion_blur_score,
        exposure_score=exposure_score,
        exposure_status=exposure_status,
        mean_luminance=mean_luma,
        noise_score=noise_score,
        noise_sigma=noise_sigma,
        compression_score=compression_score,
        blockiness_ratio=blockiness_ratio,
    )
    return quality_score, metrics, phash


def _determine_quality_rejection(
    quality_score: float,
    metrics: FrameQualityMetrics,
    min_quality_score: float,
) -> str | None:
    """Reject only true unrecoverable garbage (fully black, severe whiteout, or extreme blur)."""
    _ = (quality_score, min_quality_score)
    if metrics.mean_luminance < 5.0 and metrics.exposure_status == "underexposed":
        return "fully_black"
    if metrics.mean_luminance > 249.0 and metrics.exposure_status == "overexposed":
        return "extreme_whiteout"
    if metrics.blur_score < 22.0 and metrics.laplacian_variance < 12.0:
        return "blurry"
    if metrics.blur_score < 16.0:
        return "blurry"
    return None


def filter_and_cluster_frames(
    frame_items: list[tuple[str, Path]],
    min_quality_score: float = 42.0,
    hamming_threshold: int = 6,
    min_keep_frames: int = 15,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, FrameQualityAssessment], QualityFilterSummary]:
    """Score all frames, remove only true garbage & near-duplicates, and keep >= min_keep_frames."""
    if cancel_event and cancel_event.is_set():
        raise JobCancelledError("Cancelled before quality filtering.")

    if not frame_items:
        return {}, QualityFilterSummary(0, 0, 0, {}, 0, 0.0)

    def _eval_one(item: tuple[str, Path]) -> tuple[str, float, FrameQualityMetrics, str, str | None]:
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Cancelled during quality filtering.")
        fid, img_path = item
        try:
            quality_score, metrics, phash = evaluate_frame_quality(img_path)
            rejection = _determine_quality_rejection(quality_score, metrics, min_quality_score)
            return (fid, quality_score, metrics, phash, rejection)
        except Exception:
            fallback_metrics = FrameQualityMetrics(50.0, 25.0, 50.0, 50.0, "ok", 110.0, 50.0, 2.0, 80.0, 1.0)
            return (fid, 50.0, fallback_metrics, "0" * 16, None)

    is_lightweight = os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1"
    workers = 1 if is_lightweight else min(10, max(2, os.cpu_count() or 4))
    if workers == 1 or len(frame_items) <= 2:
        scored = []
        for idx, item in enumerate(frame_items):
            scored.append(_eval_one(item))
            if is_lightweight and (idx + 1) % 8 == 0:
                gc.collect()
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_eval_one, frame_items))

    assessments: dict[str, FrameQualityAssessment] = {}
    passing: list[tuple[str, float, FrameQualityMetrics, str]] = []
    garbage_candidates: list[tuple[str, float, FrameQualityMetrics, str]] = []

    for frame_id, quality_score, metrics, phash, rejection in scored:
        if rejection is not None:
            garbage_candidates.append((frame_id, quality_score, metrics, phash))
            assessments[frame_id] = FrameQualityAssessment(
                frame_id=frame_id,
                quality_score=quality_score,
                phash=phash,
                metrics=metrics,
                kept=False,
                discard_reason=rejection,
                cluster_id=None,
                duplicate_of=None,
            )
        else:
            passing.append((frame_id, quality_score, metrics, phash))

    # Sort passing frames sharpest-first so best frame leads each perceptual cluster.
    passing.sort(
        key=lambda item: (item[1], item[2].laplacian_variance),
        reverse=True,
    )

    representatives: list[tuple[str, str, str]] = []  # (cluster_id, rep_frame_id, rep_phash)
    duplicate_candidates: list[tuple[str, float, FrameQualityMetrics, str]] = []
    for frame_id, quality_score, metrics, phash in passing:
        matched_cluster: tuple[str, str] | None = None
        for cluster_id, rep_id, rep_phash in representatives:
            if phash_distance(phash, rep_phash) <= hamming_threshold:
                matched_cluster = (cluster_id, rep_id)
                break

        if matched_cluster is not None:
            cluster_id, rep_id = matched_cluster
            duplicate_candidates.append((frame_id, quality_score, metrics, phash))
            assessments[frame_id] = FrameQualityAssessment(
                frame_id=frame_id,
                quality_score=quality_score,
                phash=phash,
                metrics=metrics,
                kept=False,
                discard_reason="near_duplicate",
                cluster_id=cluster_id,
                duplicate_of=rep_id,
            )
        else:
            cluster_id = f"cluster_{len(representatives) + 1:03d}"
            representatives.append((cluster_id, frame_id, phash))
            assessments[frame_id] = FrameQualityAssessment(
                frame_id=frame_id,
                quality_score=quality_score,
                phash=phash,
                metrics=metrics,
                kept=True,
                discard_reason=None,
                cluster_id=cluster_id,
                duplicate_of=None,
            )

    # Guarantee relative survival floor: always keep at least min(min_keep_frames, total)
    # when >= 8 frames exist (or all if < 8) AND never return 0 kept frames.
    total = len(assessments)
    kept_now = sum(1 for item in assessments.values() if item.kept)
    if total >= 8:
        desired_floor = min(min_keep_frames, total)
    else:
        desired_floor = 1 if kept_now > 0 else total

    if kept_now < desired_floor:
        duplicate_candidates.sort(key=lambda item: (item[1], item[2].laplacian_variance), reverse=True)
        garbage_candidates.sort(key=lambda item: (item[1], item[2].laplacian_variance), reverse=True)
        # Prefer unique temporal spacing / sharpest candidates across duplicates first, then garbage only if needed
        for pool_list in (duplicate_candidates, garbage_candidates):
            for frame_id, quality_score, metrics, phash in pool_list:
                if kept_now >= desired_floor:
                    break
                cur = assessments[frame_id]
                if cur.kept:
                    continue
                cluster_id = cur.cluster_id or f"cluster_{len(representatives) + 1:03d}"
                if cur.cluster_id is None:
                    representatives.append((cluster_id, frame_id, phash))
                assessments[frame_id] = FrameQualityAssessment(
                    frame_id=frame_id,
                    quality_score=quality_score,
                    phash=phash,
                    metrics=metrics,
                    kept=True,
                    discard_reason=None,
                    cluster_id=cluster_id,
                    duplicate_of=None,
                )
                kept_now += 1

    breakdown: dict[str, int] = {}
    kept_scores: list[float] = []
    for assessment in assessments.values():
        if assessment.kept:
            kept_scores.append(assessment.quality_score)
        elif assessment.discard_reason:
            breakdown[assessment.discard_reason] = breakdown.get(assessment.discard_reason, 0) + 1

    kept_count = len(kept_scores)
    summary = QualityFilterSummary(
        total_frames=total,
        kept_count=kept_count,
        discarded_count=total - kept_count,
        discard_breakdown=breakdown,
        cluster_count=len(representatives),
        average_kept_score=round(sum(kept_scores) / kept_count, 2) if kept_count else 0.0,
    )
    return assessments, summary
