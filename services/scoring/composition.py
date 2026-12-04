"""Composition (rule of thirds, headroom, centering, background clutter) and lighting quality."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from services.analysis.body_pose import BodyPoseResult
    from services.analysis.face_mesh import FaceAnalysisResult


@dataclass(frozen=True)
class CompositionBreakdown:
    """Detailed composition sub-scores (0-100)."""

    composition_score: float
    rule_of_thirds_score: float
    headroom_score: float
    centering_score: float
    background_cleanliness_score: float
    subject_anchor_x: float
    subject_anchor_y: float
    headroom_ratio: float
    background_edge_density: float


@dataclass(frozen=True)
class LightingQualityBreakdown:
    """Detailed lighting quality sub-scores (0-100)."""

    lighting_score: float
    exposure_balance_score: float
    subject_illumination_score: float
    tonal_contrast_score: float
    subject_luminance: float


@dataclass(frozen=True)
class CompositionAndLightingResult:
    """Combined composition and lighting evaluation for a frame."""

    composition: CompositionBreakdown
    lighting: LightingQualityBreakdown

    def to_dict(self) -> dict[str, Any]:
        """Serialize composition and lighting breakdowns."""
        return {
            "composition": asdict(self.composition),
            "lighting": asdict(self.lighting),
        }


def _estimate_subject_region(
    face_analysis: FaceAnalysisResult | None,
    body_pose: BodyPoseResult | None,
) -> tuple[float, float, float, tuple[float, float, float, float]]:
    """Return (anchor_x, anchor_y, head_top_y, subject_bbox(x1, y1, x2, y2))."""
    main_face = face_analysis.main_face if (face_analysis and face_analysis.has_face) else None

    if main_face is not None:
        fb = main_face.bounding_box
        # Eye line serves as the natural composition anchor for portraits
        eye_y = (main_face.landmarks_468[33][1] + main_face.landmarks_468[263][1]) / 2.0
        anchor_x = fb.center_x
        anchor_y = eye_y
        head_top_y = max(0.0, fb.y_min - 0.16 * fb.height_ratio)
        x1, y1 = max(0.0, fb.x_min - 0.4 * fb.width_ratio), max(0.0, head_top_y)
        x2, y2 = min(1.0, fb.x_max + 0.4 * fb.width_ratio), min(1.0, fb.y_max + 1.2 * fb.height_ratio)
    else:
        anchor_x, anchor_y, head_top_y = 0.5, 0.35, 0.12
        x1, y1, x2, y2 = 0.25, 0.10, 0.75, 0.90

    if body_pose and body_pose.has_pose and body_pose.keypoints:
        vis_kps = [kp for kp in body_pose.keypoints if kp.visibility >= 0.4 and kp.in_frame]
        if vis_kps:
            xs = [kp.x for kp in vis_kps]
            ys = [kp.y for kp in vis_kps]
            bx1 = max(0.0, min(xs) - 0.06)
            bx2 = min(1.0, max(xs) + 0.06)
            by1 = max(0.0, min(ys) - 0.06)
            by2 = min(1.0, max(ys) + 0.06)
            if main_face is None:
                nose = body_pose.keypoints[0]
                anchor_x = nose.x if nose.in_frame else (bx1 + bx2) / 2.0
                anchor_y = nose.y if nose.in_frame else 0.34
                head_top_y = max(0.0, (nose.y - 0.07) if nose.in_frame else by1)
                x1, y1, x2, y2 = bx1, by1, bx2, by2
            else:
                x1, y1 = min(x1, bx1), min(y1, by1)
                x2, y2 = max(x2, bx2), max(y2, by2)

    return anchor_x, anchor_y, head_top_y, (x1, y1, x2, y2)


def evaluate_composition_and_lighting(
    bgr: np.ndarray,
    face_analysis: FaceAnalysisResult | None = None,
    body_pose: BodyPoseResult | None = None,
    exposure_score: float | None = None,
) -> CompositionAndLightingResult:
    """Score rule of thirds, headroom, centering, background clutter, and lighting quality."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    anchor_x, anchor_y, head_top_y, subj_box = _estimate_subject_region(face_analysis, body_pose)

    # 1. Rule of thirds (power points + 1/3 lines)
    power_points = [
        (1 / 3, 1 / 3),
        (2 / 3, 1 / 3),
        (1 / 3, 2 / 3),
        (2 / 3, 2 / 3),
    ]
    min_pp_dist = min(math.hypot(anchor_x - px, anchor_y - py) for px, py in power_points)
    min_y_third = min(abs(anchor_y - 1 / 3), abs(anchor_y - 2 / 3))
    min_x_third = min(abs(anchor_x - 1 / 3), abs(anchor_x - 2 / 3), abs(anchor_x - 0.5) * 1.35)
    thirds_score = 100.0 * (
        0.55 * math.exp(-min_pp_dist * 2.8)
        + 0.30 * math.exp(-min_y_third * 5.0)
        + 0.15 * math.exp(-min_x_third * 4.5)
    )
    rule_of_thirds_score = round(min(100.0, max(0.0, thirds_score)), 2)

    # 2. Headroom (ideal top gap: 5%..22% of frame height)
    if 0.05 <= head_top_y <= 0.22:
        headroom_score = 96.0 - abs(head_top_y - 0.12) * 40.0
    elif head_top_y < 0.05:
        headroom_score = max(25.0, 62.0 + head_top_y * 600.0)
    else:
        headroom_score = max(25.0, 92.0 - (head_top_y - 0.22) * 210.0)
    headroom_score = round(min(100.0, max(0.0, headroom_score)), 2)

    # 3. Subject horizontal centering (penalize hugging frame edges)
    horiz_offset = abs(anchor_x - 0.5)
    if horiz_offset <= 0.18:
        centering_score = 96.0 - horiz_offset * 40.0
    else:
        centering_score = max(20.0, 88.8 - (horiz_offset - 0.18) * 210.0)
    centering_score = round(min(100.0, max(0.0, centering_score)), 2)

    # 4. Background clutter (edge density outside subject bounding box)
    edges = cv2.Canny(gray, 60, 160)
    mask = np.ones((h, w), dtype=bool)
    sx1, sy1, sx2, sy2 = subj_box
    ix1, iy1 = max(0, int(round(sx1 * w))), max(0, int(round(sy1 * h)))
    ix2, iy2 = min(w, int(round(sx2 * w))), min(h, int(round(sy2 * h)))
    if ix2 > ix1 and iy2 > iy1 and (ix2 - ix1) * (iy2 - iy1) < 0.85 * h * w:
        mask[iy1:iy2, ix1:ix2] = False

    bg_edges = edges[mask]
    bg_edge_density = float(np.mean(bg_edges > 0)) if bg_edges.size else float(np.mean(edges > 0))
    # Clean/bokeh background: <= 0.03 -> 95+, busy cluttered background: >= 0.18 -> ~30
    bg_clean_score = 100.0 * math.exp(-max(0.0, bg_edge_density - 0.02) / 0.14)
    bg_clean_score = round(min(100.0, max(0.0, bg_clean_score)), 2)

    composition_score = round(
        min(
            100.0,
            max(
                0.0,
                0.32 * rule_of_thirds_score
                + 0.24 * headroom_score
                + 0.22 * centering_score
                + 0.22 * bg_clean_score,
            ),
        ),
        2,
    )

    # Lighting quality: exposure balance + subject illumination + tonal contrast
    if ix2 > ix1 and iy2 > iy1:
        subj_gray = gray[iy1:iy2, ix1:ix2]
        subj_luma = float(subj_gray.mean())
    else:
        subj_luma = float(gray.mean())

    if 80.0 <= subj_luma <= 195.0:
        subj_illum_score = 96.0
    elif subj_luma < 80.0:
        subj_illum_score = max(15.0, (subj_luma / 80.0) * 90.0)
    else:
        subj_illum_score = max(25.0, 96.0 - (subj_luma - 195.0) * 1.1)

    p5, p95 = np.percentile(gray, [5, 95])
    dyn_range = float(p95 - p5)
    tonal_contrast = min(100.0, max(15.0, (dyn_range / 120.0) * 100.0))

    exp_bal = exposure_score if exposure_score is not None else subj_illum_score
    raw_lighting = 0.42 * exp_bal + 0.38 * subj_illum_score + 0.20 * tonal_contrast
    if exp_bal < 45.0:
        raw_lighting = min(raw_lighting, exp_bal + 15.0)
    lighting_score = round(min(100.0, max(0.0, raw_lighting)), 2)

    return CompositionAndLightingResult(
        composition=CompositionBreakdown(
            composition_score=composition_score,
            rule_of_thirds_score=rule_of_thirds_score,
            headroom_score=headroom_score,
            centering_score=centering_score,
            background_cleanliness_score=bg_clean_score,
            subject_anchor_x=round(anchor_x, 4),
            subject_anchor_y=round(anchor_y, 4),
            headroom_ratio=round(head_top_y, 4),
            background_edge_density=round(bg_edge_density, 4),
        ),
        lighting=LightingQualityBreakdown(
            lighting_score=lighting_score,
            exposure_balance_score=round(exp_bal, 2),
            subject_illumination_score=round(subj_illum_score, 2),
            tonal_contrast_score=round(tonal_contrast, 2),
            subject_luminance=round(subj_luma, 2),
        ),
    )
