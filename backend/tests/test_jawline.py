"""Unit tests for jawline visibility scoring across angle, contour, and lighting."""

from __future__ import annotations

import cv2
import numpy as np

from services.scoring import score_frame_jawline


def _make_jaw_landmarks() -> list[list[float]]:
    """Build 468 normalized landmarks defining a crisp symmetric mandible contour."""
    lms = [[0.5, 0.45, 0.0] for _ in range(468)]
    lms[10] = [0.50, 0.20, 0.0]
    lms[1] = [0.50, 0.48, -0.05]
    lms[152] = [0.50, 0.72, 0.0]  # chin

    # Left jaw contour: 234 -> 93 -> 132 -> 58 -> 172 -> 136 -> 150 -> 149 -> 176 -> 148 -> 152
    left_pts = {
        234: (0.34, 0.44),
        93: (0.345, 0.49),
        132: (0.355, 0.54),
        58: (0.37, 0.58),
        172: (0.39, 0.62),
        136: (0.41, 0.65),
        150: (0.43, 0.675),
        149: (0.45, 0.695),
        176: (0.47, 0.71),
        148: (0.485, 0.717),
    }
    right_pts = {
        454: (0.66, 0.44),
        323: (0.655, 0.49),
        361: (0.645, 0.54),
        288: (0.63, 0.58),
        397: (0.61, 0.62),
        365: (0.59, 0.65),
        379: (0.57, 0.675),
        378: (0.55, 0.695),
        400: (0.53, 0.71),
        377: (0.515, 0.717),
    }
    for idx, (x, y) in {**left_pts, **right_pts}.items():
        lms[idx] = [x, y, 0.0]
    return lms


def _render_jaw_scene(
    lms: list[list[float]],
    face_val: int,
    neck_val: int,
    blur_ksize: int = 1,
    width: int = 640,
    height: int = 640,
) -> np.ndarray:
    """Render a synthetic face polygon over a neck background to test contour & shadow separation."""
    img = np.full((height, width, 3), neck_val, dtype=np.uint8)
    poly_indices = [
        234,
        93,
        132,
        58,
        172,
        136,
        150,
        149,
        176,
        148,
        152,
        377,
        400,
        378,
        379,
        365,
        397,
        288,
        361,
        323,
        454,
        10,
    ]
    pts = np.array(
        [[int(round(lms[i][0] * width)), int(round(lms[i][1] * height))] for i in poly_indices],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], (face_val, face_val, face_val))
    if blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    return img


def test_jawline_boosts_favorable_angle_and_shadow_definition() -> None:
    lms = _make_jaw_landmarks()

    # Case A: Well-lit jaw (165) over clean under-jaw neck shadow (115), 3/4 + slight chin-down
    well_lit_img = _render_jaw_scene(lms, face_val=165, neck_val=115, blur_ksize=3)
    best_angle = score_frame_jawline(well_lit_img, lms, yaw=24.0, pitch=-8.0, roll=0.0, face_visibility=1.0)

    # Case B: Flat, low-contrast neck/jaw (135 vs 132), chin-up angle (+20 deg)
    flat_img = _render_jaw_scene(lms, face_val=135, neck_val=132, blur_ksize=15)
    flat_angle = score_frame_jawline(flat_img, lms, yaw=0.0, pitch=20.0, roll=0.0, face_visibility=1.0)

    assert 0.0 <= best_angle.jawline_score <= 100.0
    assert 0.0 <= flat_angle.jawline_score <= 100.0
    assert best_angle.jawline_score >= 70.0
    assert best_angle.jawline_score > flat_angle.jawline_score + 25.0

    # Verify all sub-metrics reflect contour, separation, pose, and lighting accurately
    assert best_angle.metrics.contour_clarity > flat_angle.metrics.contour_clarity
    assert best_angle.metrics.chin_to_jaw_definition > flat_angle.metrics.chin_to_jaw_definition
    assert best_angle.metrics.neck_to_jaw_separation > flat_angle.metrics.neck_to_jaw_separation
    assert best_angle.metrics.pose_angle_score > flat_angle.metrics.pose_angle_score
    assert best_angle.metrics.lighting_definition_score > flat_angle.metrics.lighting_definition_score
    assert best_angle.metrics.under_jaw_shadow_contrast > 25.0
    assert "3/4" in best_angle.angle_note
