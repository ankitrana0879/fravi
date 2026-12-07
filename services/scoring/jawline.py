"""Jawline visibility scoring from mandible landmarks, head pose, and lighting definition."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

# Canonical MediaPipe 468 Face Mesh mandible contour indices
_LEFT_JAW_CONTOUR = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152]
_RIGHT_JAW_CONTOUR = [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
_LOWER_CHIN_JAW = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]
_GONIAL_CORNERS = [58, 172, 288, 397]
_SYMMETRY_PAIRS = [
    (93, 323),
    (132, 361),
    (58, 288),
    (172, 397),
    (136, 365),
    (150, 379),
    (149, 378),
    (176, 400),
    (148, 377),
]


@dataclass(frozen=True)
class JawlineMetrics:
    """Detailed angle, contour, and lighting sub-scores (0-100) for jawline visibility."""

    jaw_angle_sharpness: float
    contour_clarity: float
    symmetry_score: float
    chin_to_jaw_definition: float
    neck_to_jaw_separation: float
    pose_angle_score: float
    lighting_definition_score: float
    jaw_luminance: float
    under_jaw_shadow_contrast: float


@dataclass(frozen=True)
class JawlineAnalysis:
    """Overall 0-100 score showing how clearly angle & lighting highlight the jawline."""

    jawline_score: float
    angle_note: str
    metrics: JawlineMetrics

    def to_dict(self) -> dict[str, Any]:
        """Serialize jawline analysis to a JSON-compatible dictionary."""
        return {
            "jawline_score": self.jawline_score,
            "angle_note": self.angle_note,
            "metrics": asdict(self.metrics),
        }


def _clamp_px(x: float, y: float, width: int, height: int, pad: int = 2) -> tuple[int, int]:
    px = min(max(pad, int(round(x))), max(pad, width - 1 - pad))
    py = min(max(pad, int(round(y))), max(pad, height - 1 - pad))
    return px, py


def _sample_contour_signals(
    gray: np.ndarray,
    grad: np.ndarray,
    landmarks_468: list[list[float]],
    indices: list[int],
    face_cx: float,
    face_cy: float,
    face_h_px: float,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Sample boundary gradient, interior cheek smoothness, jaw luminance, and neck luminance."""
    h, w = gray.shape
    inward_step = max(4.0, 0.045 * face_h_px)
    outward_step = max(5.0, 0.06 * face_h_px)

    edge_grads: list[float] = []
    cheek_grads: list[float] = []
    jaw_lumas: list[float] = []
    neck_lumas: list[float] = []

    for idx in indices:
        lx = landmarks_468[idx][0] * w
        ly = landmarks_468[idx][1] * h

        if not (0.0 <= lx <= w - 1 and 0.0 <= ly <= h - 1):
            continue

        # Unit vector pointing outward from face center through jaw contour point
        vx = lx - face_cx
        vy = ly - face_cy
        norm = math.hypot(vx, vy)
        if norm < 1e-4:
            continue
        ux, uy = vx / norm, vy / norm

        px, py = _clamp_px(lx, ly, w, h, pad=2)
        # Allow a 3x3 local peak around the landmark so subtle skin-edge offsets are captured.
        edge_patch = grad[py - 2 : py + 3, px - 2 : px + 3]
        edge_grads.append(float(np.max(edge_patch)))

        in_x, in_y = _clamp_px(lx - ux * inward_step, ly - uy * inward_step, w, h, pad=1)
        out_x, out_y = _clamp_px(lx + ux * outward_step, ly + uy * outward_step, w, h, pad=1)

        cheek_patch = grad[in_y - 1 : in_y + 2, in_x - 1 : in_x + 2]
        cheek_grads.append(float(np.mean(cheek_patch)))

        jaw_patch = gray[in_y - 1 : in_y + 2, in_x - 1 : in_x + 2]
        neck_patch = gray[out_y - 1 : out_y + 2, out_x - 1 : out_x + 2]
        jaw_lumas.append(float(np.mean(jaw_patch)))
        neck_lumas.append(float(np.mean(neck_patch)))

    return edge_grads, cheek_grads, jaw_lumas, neck_lumas


def _compute_contour_symmetry(
    landmarks_468: list[list[float]],
    yaw: float,
    roll: float,
) -> float:
    """Measure bilateral balance along the mandible, accounting for intentional 3/4 angles."""
    nose = landmarks_468[1]
    chin = landmarks_468[152]
    face_h = max(1e-4, math.hypot(chin[0] - nose[0], chin[1] - nose[1]))

    roll_rad = math.radians(-roll)
    cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)

    def _rot_pt(pt: list[float]) -> tuple[float, float]:
        dx, dy = pt[0] - nose[0], pt[1] - nose[1]
        return (dx * cos_r - dy * sin_r, dx * sin_r + dy * cos_r)

    diffs: list[float] = []
    for l_idx, r_idx in _SYMMETRY_PAIRS:
        lx, ly = _rot_pt(landmarks_468[l_idx])
        rx, ry = _rot_pt(landmarks_468[r_idx])
        horiz_diff = abs(abs(lx) - abs(rx)) / face_h
        vert_diff = abs(ly - ry) / face_h
        diffs.append(horiz_diff + vert_diff)

    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    raw_sym = 100.0 * math.exp(-mean_diff * 1.8)

    # When turned into a flattering 3/4 angle, horizontal perspective foreshortening is expected.
    yaw_abs = abs(yaw)
    if yaw_abs >= 12.0:
        perspective_floor = min(88.0, 74.0 + (min(yaw_abs, 40.0) - 12.0) * 0.4)
        raw_sym = max(raw_sym, perspective_floor)

    return round(min(100.0, max(0.0, raw_sym)), 2)


def _compute_gonial_sharpness(
    landmarks_468: list[list[float]],
    grad: np.ndarray,
    face_cx: float,
    face_cy: float,
    face_h_px: float,
) -> float:
    """Score crispness of the jaw corner turn (ramus-to-mandible angle + corner edge)."""
    h, w = grad.shape

    def _corner_angle_deg(a_idx: int, b_idx: int, c_idx: int) -> float:
        ax, ay = landmarks_468[a_idx][0] * w, landmarks_468[a_idx][1] * h
        bx, by = landmarks_468[b_idx][0] * w, landmarks_468[b_idx][1] * h
        cx, cy = landmarks_468[c_idx][0] * w, landmarks_468[c_idx][1] * h
        v1 = (ax - bx, ay - by)
        v2 = (cx - bx, cy - by)
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-4 or n2 < 1e-4:
            return 140.0
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        return math.degrees(math.acos(cos_a))

    left_deg = _corner_angle_deg(234, 172, 152)
    right_deg = _corner_angle_deg(454, 397, 152)
    # Use the clearer visible corner when turned sideways.
    best_deg = min(left_deg, right_deg)
    geom_turn = min(1.0, max(0.0, (165.0 - best_deg) / 48.0))

    corner_grads, _, _, _ = _sample_contour_signals(
        np.zeros_like(grad), grad, landmarks_468, _GONIAL_CORNERS, face_cx, face_cy, face_h_px
    )
    peak_corner_grad = max(corner_grads) if corner_grads else 0.0
    edge_strength = 1.0 - math.exp(-peak_corner_grad / 24.0)

    combined = (0.42 * geom_turn + 0.58 * edge_strength) * 100.0
    return round(min(100.0, max(0.0, combined)), 2)


def _compute_pose_angle_score(yaw: float, pitch: float, roll: float) -> tuple[float, str]:
    """Reward camera angles that show the jawline clearly (3/4 yaw or slight chin-down)."""
    yaw_abs = abs(yaw)

    # 3/4 angle sweet spot: 14..40 degrees
    if 14.0 <= yaw_abs <= 40.0:
        yaw_score = 96.0 - abs(yaw_abs - 26.0) * 0.45
    elif yaw_abs < 14.0:
        yaw_score = 72.0 + (yaw_abs / 14.0) * 20.0
    else:
        yaw_score = max(38.0, 88.0 - (yaw_abs - 40.0) * 1.4)

    # Slight chin-down (-16..-2 deg) elongates mandible separation; chin-up (>10 deg) hides it.
    if -16.0 <= pitch <= -2.0:
        pitch_score = 96.0 - abs(pitch + 8.0) * 0.7
    elif -2.0 < pitch <= 6.0:
        pitch_score = 80.0 - max(0.0, pitch) * 1.5
    elif pitch > 6.0:
        pitch_score = max(35.0, 71.0 - (pitch - 6.0) * 2.2)
    else:
        pitch_score = max(45.0, 86.0 - abs(pitch + 16.0) * 1.5)

    roll_penalty = max(0.0, (abs(roll) - 15.0) * 0.8)
    pose_score = max(0.0, min(100.0, 0.58 * yaw_score + 0.42 * pitch_score - roll_penalty))

    if 14.0 <= yaw_abs <= 40.0 and -16.0 <= pitch <= -2.0:
        note = "3/4 + slight chin-down angle highlights the jaw"
    elif 14.0 <= yaw_abs <= 40.0:
        note = "3/4 camera angle reveals jaw contour"
    elif -16.0 <= pitch <= -2.0:
        note = "Slight chin-down tilt separates jaw from neck"
    elif pitch > 10.0:
        note = "Chin-up angle softens neck-to-jaw separation"
    else:
        note = "Frontal angle — lighting drives contour clarity"

    return round(pose_score, 2), note


def _compute_lighting_definition(
    jaw_lumas: list[float],
    neck_lumas: list[float],
) -> tuple[float, float, float]:
    """Boost well-lit jaws with clean shadow separation underneath."""
    if not jaw_lumas or not neck_lumas:
        return 50.0, 128.0, 0.0

    jaw_luma = float(np.mean(jaw_lumas))
    neck_luma = float(np.mean(neck_lumas))
    shadow_contrast = jaw_luma - neck_luma

    # Well-lit jaw zone: ideal 85..195
    if 85.0 <= jaw_luma <= 195.0:
        luma_score = 1.0
    elif jaw_luma < 85.0:
        luma_score = max(0.1, jaw_luma / 85.0)
    else:
        luma_score = max(0.25, 1.0 - (jaw_luma - 195.0) / 80.0)

    # Ideal tonal drop across the jawline into neck shadow: 12..45 gray levels
    if shadow_contrast >= 6.0:
        shadow_score = min(1.0, (shadow_contrast - 4.0) / 28.0)
    else:
        shadow_score = max(0.15, 0.35 + shadow_contrast * 0.03)

    lighting_score = (0.48 * luma_score + 0.52 * shadow_score) * 100.0
    return (
        round(min(100.0, max(0.0, lighting_score)), 2),
        round(jaw_luma, 2),
        round(shadow_contrast, 2),
    )


def score_frame_jawline(
    bgr: np.ndarray,
    landmarks_468: list[list[float]],
    yaw: float,
    pitch: float,
    roll: float,
    face_visibility: float,
) -> JawlineAnalysis:
    """Compute 0-100 jawline visibility score for a detected face in a single frame."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy) / 4.0

    face_cx = float(landmarks_468[1][0] * w)
    face_cy = float(landmarks_468[1][1] * h)
    top_y = float(landmarks_468[10][1] * h)
    chin_y = float(landmarks_468[152][1] * h)
    face_h_px = max(24.0, abs(chin_y - top_y))

    all_jaw_indices = _LEFT_JAW_CONTOUR + _RIGHT_JAW_CONTOUR[1:]
    edge_grads, cheek_grads, jaw_lumas, neck_lumas = _sample_contour_signals(
        gray, grad, landmarks_468, all_jaw_indices, face_cx, face_cy, face_h_px
    )
    chin_grads, _, chin_jaw_lumas, chin_neck_lumas = _sample_contour_signals(
        gray, grad, landmarks_468, _LOWER_CHIN_JAW, face_cx, face_cy, face_h_px
    )

    mean_edge = float(np.mean(edge_grads)) if edge_grads else 0.0
    mean_cheek = float(np.mean(cheek_grads)) if cheek_grads else 0.0
    contrast_ratio = (mean_edge + 2.0) / (mean_cheek + 4.0)

    contour_clarity = round(
        min(
            100.0,
            max(
                0.0,
                (1.0 - math.exp(-mean_edge / 22.0)) * 65.0
                + min(35.0, max(0.0, (contrast_ratio - 1.0) * 18.0)),
            ),
        ),
        2,
    )

    chin_mean_grad = float(np.mean(chin_grads)) if chin_grads else 0.0
    chin_drop = (
        float(np.mean(chin_jaw_lumas) - np.mean(chin_neck_lumas))
        if chin_jaw_lumas and chin_neck_lumas
        else 0.0
    )
    chin_to_jaw_definition = round(
        min(
            100.0,
            max(
                0.0,
                (1.0 - math.exp(-chin_mean_grad / 22.0)) * 68.0 + min(32.0, max(0.0, chin_drop * 1.1)),
            ),
        ),
        2,
    )

    overall_drop = float(np.mean(jaw_lumas) - np.mean(neck_lumas)) if jaw_lumas and neck_lumas else 0.0
    sep_from_drop = min(60.0, max(0.0, (overall_drop + 4.0) * 1.4))
    sep_from_grad = (1.0 - math.exp(-chin_mean_grad / 26.0)) * 40.0
    neck_to_jaw_separation = round(min(100.0, max(0.0, sep_from_drop + sep_from_grad)), 2)

    jaw_angle_sharpness = _compute_gonial_sharpness(landmarks_468, grad, face_cx, face_cy, face_h_px)
    symmetry_score = _compute_contour_symmetry(landmarks_468, yaw, roll)
    pose_angle_score, pose_note = _compute_pose_angle_score(yaw, pitch, roll)
    lighting_score, jaw_luma, shadow_contrast = _compute_lighting_definition(jaw_lumas, neck_lumas)

    weighted = (
        0.20 * jaw_angle_sharpness
        + 0.20 * contour_clarity
        + 0.12 * symmetry_score
        + 0.16 * chin_to_jaw_definition
        + 0.14 * neck_to_jaw_separation
        + 0.10 * pose_angle_score
        + 0.08 * lighting_score
    )

    # Visibility scaling ensures cropped/clipped faces don't falsely top the ranking.
    weighted *= 0.80 + 0.20 * min(1.0, max(0.0, face_visibility))
    jawline_score = round(min(100.0, max(0.0, weighted)), 2)

    if shadow_contrast >= 12.0 and lighting_score >= 72.0:
        angle_note = f"{pose_note}; crisp jaw shadow definition"
    elif jaw_luma < 60.0:
        angle_note = f"{pose_note}; low light softens jaw edge"
    else:
        angle_note = pose_note

    metrics = JawlineMetrics(
        jaw_angle_sharpness=jaw_angle_sharpness,
        contour_clarity=contour_clarity,
        symmetry_score=symmetry_score,
        chin_to_jaw_definition=chin_to_jaw_definition,
        neck_to_jaw_separation=neck_to_jaw_separation,
        pose_angle_score=pose_angle_score,
        lighting_definition_score=lighting_score,
        jaw_luminance=jaw_luma,
        under_jaw_shadow_contrast=shadow_contrast,
    )
    return JawlineAnalysis(
        jawline_score=jawline_score,
        angle_note=angle_note,
        metrics=metrics,
    )
