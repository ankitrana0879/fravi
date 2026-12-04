"""Gender-neutral, body-positive upper-body angle & lighting classifiers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_pose import BodyPoseResult, PoseKeypoint
from .face_mesh import FaceAnalysisResult

UPPER_BODY_FILTER_LABELS: dict[str, str] = {
    "chest_forward": "chest pop, main angle",
    "biceps_flexed": "bicep angle hits 💫",
    "arm_definition": "arms looking defined rn 💪",
    "shoulder_definition": "shoulders said hi",
    "v_taper": "that V-taper tho",
    "strong_upper_posture": "tall posture energy",
}


@dataclass(frozen=True)
class UpperBodyLightingMetrics:
    """Frame-quality and directional side-lighting metrics for upper-body definition."""

    side_lighting_score: float
    side_luminance_delta: float
    arm_definition_contrast: float
    delt_line_contrast: float
    shoulder_to_hip_ratio: float | None
    frame_sharpness_ok: bool


@dataclass(frozen=True)
class UpperBodyTagPrediction:
    """Single upper-body angle classification with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class UpperBodyAnalysisResult:
    """Per-frame upper-body angle tags and lighting/proportion metrics."""

    available: bool
    tags: list[UpperBodyTagPrediction]
    tag_keys: list[str]
    tag_labels: list[str]
    top_tag: str | None
    lighting_metrics: UpperBodyLightingMetrics | None
    framing_note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize upper-body analysis to a JSON-compatible dictionary."""
        return {
            "available": self.available,
            "tags": [asdict(t) for t in self.tags],
            "tag_keys": self.tag_keys,
            "tag_labels": self.tag_labels,
            "top_tag": self.top_tag,
            "lighting_metrics": (
                asdict(self.lighting_metrics) if self.lighting_metrics is not None else None
            ),
            "framing_note": self.framing_note,
        }


def _vis(kp: PoseKeypoint, min_vis: float = 0.45) -> bool:
    return kp.visibility >= min_vis and kp.in_frame


def _sample_segment_contrast(
    grad: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    samples: int = 8,
) -> float:
    """Sample gradient magnitude along a body limb or shoulder contour segment."""
    h, w = grad.shape
    vals: list[float] = []
    for i in range(samples):
        t = i / max(1, samples - 1)
        px = min(max(2, int(round(ax + (bx - ax) * t))), max(2, w - 3))
        py = min(max(2, int(round(ay + (by - ay) * t))), max(2, h - 3))
        patch = grad[py - 2 : py + 3, px - 2 : px + 3]
        vals.append(float(np.max(patch)))
    return float(np.mean(vals)) if vals else 0.0


def _measure_upper_body_lighting(
    bgr: np.ndarray | None,
    keypoints: list[PoseKeypoint],
    quality_score: float | None,
) -> UpperBodyLightingMetrics:
    l_sh, r_sh = keypoints[11], keypoints[12]
    l_el, r_el = keypoints[13], keypoints[14]
    l_hip, r_hip = keypoints[23], keypoints[24]

    sh_w_norm = math.hypot(r_sh.x - l_sh.x, r_sh.y - l_sh.y)
    hip_w_norm = math.hypot(r_hip.x - l_hip.x, r_hip.y - l_hip.y)
    sh_to_hip = (
        round(sh_w_norm / max(1e-4, hip_w_norm), 3)
        if (_vis(l_hip, 0.4) and _vis(r_hip, 0.4))
        else None
    )

    frame_sharpness_ok = quality_score is None or quality_score >= 45.0

    if bgr is None:
        return UpperBodyLightingMetrics(
            side_lighting_score=55.0,
            side_luminance_delta=0.0,
            arm_definition_contrast=55.0,
            delt_line_contrast=55.0,
            shoulder_to_hip_ratio=sh_to_hip,
            frame_sharpness_ok=frame_sharpness_ok,
        )

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    grad = np.hypot(
        cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3),
    ) / 4.0

    # Upper torso bounding box from shoulders down toward chest/waist
    x_coords = [l_sh.x * w, r_sh.x * w]
    y_coords = [l_sh.y * h, r_sh.y * h]
    x1 = max(0, int(round(min(x_coords) - 0.1 * w)))
    x2 = min(w, int(round(max(x_coords) + 0.1 * w)))
    y1 = max(0, int(round(min(y_coords) - 0.04 * h)))
    y2 = min(h, int(round(max(y_coords) + 0.25 * h)))

    side_delta = 0.0
    if x2 - x1 >= 16 and y2 - y1 >= 12:
        torso_roi = gray[y1:y2, x1:x2]
        mid_x = torso_roi.shape[1] // 2
        left_mean = float(torso_roi[:, :mid_x].mean()) if mid_x > 0 else 128.0
        right_mean = float(torso_roi[:, mid_x:].mean()) if mid_x < torso_roi.shape[1] else 128.0
        side_delta = abs(left_mean - right_mean)
        mean_luma = float(torso_roi.mean())
        luma_ok = 1.0 if 65.0 <= mean_luma <= 210.0 else 0.55
        # Directional side light creates ~10..45 gray-level gradient across torso/shoulders
        side_score = min(100.0, (28.0 + min(72.0, (side_delta / 36.0) * 72.0)) * luma_ok)
    else:
        side_score = 50.0

    # Arm contour gradient along upper arm (shoulder -> elbow)
    arm_grads: list[float] = []
    for sh, el in ((l_sh, l_el), (r_sh, r_el)):
        if _vis(sh, 0.4) and _vis(el, 0.4):
            arm_grads.append(
                _sample_segment_contrast(grad, sh.x * w, sh.y * h, el.x * w, el.y * h)
            )
    mean_arm_grad = max(arm_grads) if arm_grads else 0.0
    arm_def_score = min(100.0, (1.0 - math.exp(-mean_arm_grad / 18.0)) * 100.0)

    # Deltoid line contrast across shoulder line + outer cap
    delt_grad = _sample_segment_contrast(grad, l_sh.x * w, l_sh.y * h, r_sh.x * w, r_sh.y * h)
    delt_score = min(100.0, (1.0 - math.exp(-delt_grad / 18.0)) * 100.0)

    return UpperBodyLightingMetrics(
        side_lighting_score=round(side_score, 2),
        side_luminance_delta=round(side_delta, 2),
        arm_definition_contrast=round(arm_def_score, 2),
        delt_line_contrast=round(delt_score, 2),
        shoulder_to_hip_ratio=sh_to_hip,
        frame_sharpness_ok=frame_sharpness_ok,
    )


def classify_upper_body_angles(
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None = None,
    bgr: np.ndarray | None = None,
    quality_score: float | None = None,
) -> UpperBodyAnalysisResult:
    """Classify angles and lighting setups that show off the upper body clearly."""
    framing_note = (
        "Highlights angles, posture, and directional lighting that define your upper body — "
        "never a judgment of body type or worth."
    )

    if not (body_pose and body_pose.has_pose and body_pose.metrics and len(body_pose.keypoints) >= 25):
        return UpperBodyAnalysisResult(
            available=False,
            tags=[],
            tag_keys=[],
            tag_labels=[],
            top_tag=None,
            lighting_metrics=None,
            framing_note=framing_note,
        )

    kps = body_pose.keypoints
    m = body_pose.metrics
    l_sh, r_sh = kps[11], kps[12]

    if not (_vis(l_sh, 0.45) and _vis(r_sh, 0.45)):
        return UpperBodyAnalysisResult(
            available=False,
            tags=[],
            tag_keys=[],
            tag_labels=[],
            top_tag=None,
            lighting_metrics=None,
            framing_note=framing_note,
        )

    lighting = _measure_upper_body_lighting(bgr, kps, quality_score)
    quality_factor = 1.0 if lighting.frame_sharpness_ok else 0.72
    side_boost = 0.08 * min(1.0, lighting.side_lighting_score / 80.0)

    torso_yaw_abs = abs(m.torso_orientation.yaw_estimate_deg)
    sh_tilt_abs = abs(m.torso_orientation.shoulder_tilt_deg)
    lean_abs = abs(m.body_lean_angle_deg)

    l_sh_ang = m.arm_angles.left_shoulder_angle_deg
    r_sh_ang = m.arm_angles.right_shoulder_angle_deg
    l_el_bend = m.arm_angles.left_elbow_bend_deg
    r_el_bend = m.arm_angles.right_elbow_bend_deg

    valid_sh_angs = [a for a in (l_sh_ang, r_sh_ang) if a is not None]
    avg_sh_ang = sum(valid_sh_angs) / len(valid_sh_angs) if valid_sh_angs else 0.0
    max_sh_ang = max(valid_sh_angs) if valid_sh_angs else 0.0

    predictions: list[UpperBodyTagPrediction] = []

    # 1. "chest looks bigger" -> shoulders back/squared, chest forward, slight arm flare
    if torso_yaw_abs <= 26.0 and sh_tilt_abs <= 11.0 and lean_abs <= 12.0:
        has_arm_flare = any(12.0 <= a <= 55.0 for a in valid_sh_angs)
        if has_arm_flare and m.shoulder_width_ratio >= 0.14:
            conf = (0.64 + (1.0 - torso_yaw_abs / 26.0) * 0.18 + side_boost) * quality_factor
            predictions.append(
                UpperBodyTagPrediction(
                    key="chest_forward",
                    label=UPPER_BODY_FILTER_LABELS["chest_forward"],
                    confidence=round(min(0.96, conf), 3),
                    reason="squared open shoulders with slight arm flare",
                )
            )

    # 2. "biceps look cool" -> arm bent and flexed with bicep side visible
    bicep_candidates: list[tuple[str, float]] = []
    for side, bend, sh_ang, side_vis in [
        ("left", l_el_bend, l_sh_ang, m.left_side_visibility),
        ("right", r_el_bend, r_sh_ang, m.right_side_visibility),
    ]:
        if bend is None or side_vis < 0.50:
            continue
        if 48.0 <= bend <= 145.0 and (sh_ang is None or sh_ang >= 15.0):
            base = 0.62 + min(0.16, (bend - 48.0) / 300.0)
            base += 0.10 * min(1.0, lighting.arm_definition_contrast / 75.0)
            bicep_candidates.append((side, min(0.96, (base + side_boost) * quality_factor)))

    if bicep_candidates:
        best_side, best_conf = max(bicep_candidates, key=lambda x: x[1])
        predictions.append(
            UpperBodyTagPrediction(
                key="biceps_flexed",
                label=UPPER_BODY_FILTER_LABELS["biceps_flexed"],
                confidence=round(best_conf, 3),
                reason=f"{best_side} arm flexed with clear upper-arm visibility",
            )
        )

    # 3. "arm definition" -> arm angled away from torso and lit well
    arm_angled = max_sh_ang >= 16.0 or any(b is not None and b >= 30.0 for b in (l_el_bend, r_el_bend))
    lit_well = lighting.side_lighting_score >= 52.0 or lighting.arm_definition_contrast >= 48.0
    if arm_angled and lit_well and lighting.frame_sharpness_ok:
        conf = (
            0.58
            + 0.18 * min(1.0, lighting.arm_definition_contrast / 80.0)
            + 0.16 * min(1.0, lighting.side_lighting_score / 85.0)
        )
        predictions.append(
            UpperBodyTagPrediction(
                key="arm_definition",
                label=UPPER_BODY_FILTER_LABELS["arm_definition"],
                confidence=round(min(0.96, conf), 3),
                reason="angled arm with directional side-lighting contrast",
            )
        )

    # 4. "shoulder definition" -> shoulders squared with visible delt line
    if (
        torso_yaw_abs <= 22.0
        and sh_tilt_abs <= 9.0
        and min(m.left_side_visibility, m.right_side_visibility) >= 0.55
        and (avg_sh_ang >= 10.0 or lighting.delt_line_contrast >= 45.0)
    ):
        conf = (
            0.60
            + 0.16 * (1.0 - torso_yaw_abs / 22.0)
            + 0.14 * min(1.0, lighting.delt_line_contrast / 80.0)
            + side_boost
        ) * quality_factor
        predictions.append(
            UpperBodyTagPrediction(
                key="shoulder_definition",
                label=UPPER_BODY_FILTER_LABELS["shoulder_definition"],
                confidence=round(min(0.96, conf), 3),
                reason="squared shoulders highlighting deltoid line",
            )
        )

    # 5. "V-taper pose" -> wide shoulder-to-waist ratio + lats slightly flared
    ratio = lighting.shoulder_to_hip_ratio
    if ratio is not None and ratio >= 1.42 and torso_yaw_abs <= 30.0:
        lat_flare = avg_sh_ang >= 13.0 or max_sh_ang >= 18.0
        if lat_flare:
            conf = (
                0.62
                + min(0.22, (ratio - 1.42) * 0.45)
                + min(0.08, avg_sh_ang / 180.0)
                + side_boost
            ) * quality_factor
            predictions.append(
                UpperBodyTagPrediction(
                    key="v_taper",
                    label=UPPER_BODY_FILTER_LABELS["v_taper"],
                    confidence=round(min(0.97, conf), 3),
                    reason=f"shoulder-to-hip ratio {ratio:.2f} with flared lats/arms",
                )
            )

    # 6. "posture that makes upper body look stronger" -> chest up, shoulders back, neutral neck
    nose = kps[0]
    sh_mid_x = (l_sh.x + r_sh.x) / 2.0
    sh_mid_y = (l_sh.y + r_sh.y) / 2.0
    sh_span_x = max(0.05, abs(r_sh.x - l_sh.x))
    neck_centered = abs(nose.x - sh_mid_x) <= 0.24 * sh_span_x
    neck_upright = (sh_mid_y - nose.y) / sh_span_x >= 0.30

    main_face = face_analysis.main_face if (face_analysis and face_analysis.has_face) else None
    neutral_head = (
        main_face is None
        or (abs(main_face.head_pose.pitch) <= 13.0 and abs(main_face.head_pose.roll) <= 11.0)
    )

    if (
        lean_abs <= 8.5
        and sh_tilt_abs <= 8.0
        and torso_yaw_abs <= 24.0
        and neck_centered
        and neck_upright
        and neutral_head
    ):
        conf = (
            0.66
            + 0.14 * (1.0 - lean_abs / 8.5)
            + 0.12 * (1.0 - sh_tilt_abs / 8.0)
            + side_boost
        ) * quality_factor
        predictions.append(
            UpperBodyTagPrediction(
                key="strong_upper_posture",
                label=UPPER_BODY_FILTER_LABELS["strong_upper_posture"],
                confidence=round(min(0.97, conf), 3),
                reason="upright spine, squared shoulders, and neutral neck alignment",
            )
        )

    predictions.sort(key=lambda item: item.confidence, reverse=True)
    return UpperBodyAnalysisResult(
        available=True,
        tags=predictions,
        tag_keys=[p.key for p in predictions],
        tag_labels=[p.label for p in predictions],
        top_tag=predictions[0].label if predictions else None,
        lighting_metrics=lighting,
        framing_note=framing_note,
    )


def classify_upper_body_from_path(
    image_path: Path,
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None = None,
    quality_score: float | None = None,
) -> UpperBodyAnalysisResult:
    """Load frame image for directional side-lighting metrics and classify upper-body angles."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.is_file() else None
    return classify_upper_body_angles(
        body_pose=body_pose,
        face_analysis=face_analysis,
        bgr=bgr,
        quality_score=quality_score,
    )
