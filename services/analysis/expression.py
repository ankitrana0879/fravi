"""Facial expression tagging and expression appeal scoring from landmarks and blendshapes."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

# Canonical expression tag constants (human-readable labels matching spec)
TAG_SMILING = "smiling"
TAG_SOFT_SMILE = "soft smile"
TAG_SMIRK = "smirk"
TAG_SERIOUS_INTENSE = "serious/intense"
TAG_LAUGHING = "laughing"
TAG_MOUTH_SLIGHTLY_OPEN = "mouth slightly open"
TAG_EYES_CLOSED_BLINK = "eyes closed/blink"
TAG_EYEBROW_RAISED = "eyebrow raised"
TAG_MODEL_FACE = "model face"
TAG_CANDID_OFF_GUARD = "candid/off-guard"


@dataclass(frozen=True)
class ExpressionSignals:
    """Normalized internal signals used to classify facial expressions."""

    smile_intensity: float
    smile_asymmetry: float
    mouth_openness: float
    mouth_funnel_pucker: float
    brow_lift: float
    brow_tension: float
    eye_openness: float


@dataclass(frozen=True)
class ExpressionAnalysis:
    """Expression tags, blink/mid-speech flags, and expression appeal score (0-100)."""

    primary_expression: str
    tags: list[str]
    expression_appeal_score: float
    is_blink: bool
    is_mid_speech: bool
    signals: ExpressionSignals

    def to_dict(self) -> dict[str, Any]:
        """Serialize expression analysis to a JSON-compatible dictionary."""
        return {
            "primary_expression": self.primary_expression,
            "tags": self.tags,
            "expression_appeal_score": self.expression_appeal_score,
            "is_blink": self.is_blink,
            "is_mid_speech": self.is_mid_speech,
            "signals": asdict(self.signals),
        }


def _pt_dist(p1: list[float], p2: list[float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _extract_geometric_signals(
    landmarks_468: list[list[float]],
    eye_openness: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute scale-invariant smile, mouth opening, and brow signals from 468 landmarks."""
    # Inter-ocular distance (outer eye corners 33 & 263) normalizes scale across frame sizes.
    iod = max(1e-5, _pt_dist(landmarks_468[33], landmarks_468[263]))
    face_width = max(iod, _pt_dist(landmarks_468[234], landmarks_468[454]))

    mouth_left = landmarks_468[61]
    mouth_right = landmarks_468[291]
    upper_inner = landmarks_468[13]
    lower_inner = landmarks_468[14]

    mouth_width = max(1e-5, _pt_dist(mouth_left, mouth_right))
    mouth_gap = _pt_dist(upper_inner, lower_inner)
    mar = mouth_gap / mouth_width

    # Lip center Y vs corner Y (smaller Y = higher on face -> smiling lift)
    lip_center_y = (upper_inner[1] + lower_inner[1]) / 2.0
    left_lift = (lip_center_y - mouth_left[1]) / iod
    right_lift = (lip_center_y - mouth_right[1]) / iod
    width_ratio = mouth_width / face_width

    # Combine vertical corner lift and horizontal mouth widening into 0..1 smile score.
    left_smile_geom = min(1.0, max(0.0, (left_lift + 0.015) / 0.075 + max(0.0, width_ratio - 0.38) * 1.8))
    right_smile_geom = min(1.0, max(0.0, (right_lift + 0.015) / 0.075 + max(0.0, width_ratio - 0.38) * 1.8))

    smile_geom = (left_smile_geom + right_smile_geom) / 2.0
    smile_asym_geom = abs(left_smile_geom - right_smile_geom)
    mouth_open_geom = min(1.0, max(0.0, mar / 0.55))

    # Brow elevation: distance from upper eyelid (159 / 386) to mid-brow (105 / 334)
    left_brow_gap = (landmarks_468[159][1] - landmarks_468[105][1]) / iod
    right_brow_gap = (landmarks_468[386][1] - landmarks_468[334][1]) / iod
    avg_brow_gap = (left_brow_gap + right_brow_gap) / 2.0

    brow_lift_geom = min(1.0, max(0.0, (avg_brow_gap - 0.16) / 0.12))
    brow_tension_geom = min(1.0, max(0.0, (0.145 - avg_brow_gap) / 0.06))

    return (
        smile_geom,
        left_smile_geom,
        right_smile_geom,
        smile_asym_geom,
        mouth_open_geom,
        brow_lift_geom,
        brow_tension_geom,
    )


def analyze_face_expression(
    landmarks_468: list[list[float]],
    eye_openness: float,
    left_eye_openness: float,
    right_eye_openness: float,
    yaw: float,
    pitch: float,
    roll: float,
    face_visibility: float,
    blendshapes: dict[str, float] | None = None,
) -> ExpressionAnalysis:
    """Tag facial expressions and compute an overall expression appeal score (0-100)."""
    (
        smile_geom,
        left_smile_g,
        right_smile_g,
        asym_geom,
        mouth_open_geom,
        brow_lift_geom,
        brow_tension_geom,
    ) = _extract_geometric_signals(landmarks_468, eye_openness)

    bs = blendshapes or {}
    if "mouthSmileLeft" in bs and "mouthSmileRight" in bs:
        left_smile = 0.65 * bs["mouthSmileLeft"] + 0.35 * left_smile_g
        right_smile = 0.65 * bs["mouthSmileRight"] + 0.35 * right_smile_g
        smile_intensity = (left_smile + right_smile) / 2.0
        smile_asymmetry = abs(left_smile - right_smile)
    else:
        left_smile = left_smile_g
        right_smile = right_smile_g
        smile_intensity = smile_geom
        smile_asymmetry = asym_geom

    if "jawOpen" in bs:
        mouth_openness = 0.60 * bs["jawOpen"] + 0.40 * mouth_open_geom
    else:
        mouth_openness = mouth_open_geom

    funnel_pucker = max(bs.get("mouthFunnel", 0.0), bs.get("mouthPucker", 0.0))

    if "browInnerUp" in bs or "browOuterUpLeft" in bs:
        bs_brow_up = max(
            bs.get("browInnerUp", 0.0),
            (bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0)) / 2.0,
        )
        brow_lift = 0.65 * bs_brow_up + 0.35 * brow_lift_geom
    else:
        brow_lift = brow_lift_geom

    if "browDownLeft" in bs or "browDownRight" in bs:
        bs_brow_down = (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) / 2.0
        brow_tension = 0.65 * bs_brow_down + 0.35 * brow_tension_geom
    else:
        brow_tension = brow_tension_geom

    # --- Detect blink / closed eyes ---
    is_blink = eye_openness < 0.38 or min(left_eye_openness, right_eye_openness) < 0.25

    # --- Detect awkward mid-speech ---
    # Open mouth (beyond subtle parted-lip editorial look) without genuine smile/laugh,
    # or pursed/funneled mouth typical of mid-syllable speech.
    is_mid_speech = (
        (0.18 <= mouth_openness <= 0.62 and smile_intensity < 0.36)
        or (mouth_openness >= 0.14 and funnel_pucker >= 0.25 and smile_intensity < 0.40)
    )

    # --- Assign expression tags ---
    tags: list[str] = []

    if is_blink:
        tags.append(TAG_EYES_CLOSED_BLINK)

    is_laughing = smile_intensity >= 0.52 and mouth_openness >= 0.32 and funnel_pucker < 0.35
    is_smiling = (
        not is_laughing
        and smile_intensity >= 0.44
        and smile_asymmetry < 0.22
    )
    is_soft_smile = (
        not is_laughing
        and not is_smiling
        and 0.22 <= smile_intensity < 0.44
        and smile_asymmetry < 0.18
        and mouth_openness < 0.22
    )
    is_smirk = (
        max(left_smile, right_smile) >= 0.28
        and smile_asymmetry >= 0.16
        and not is_laughing
    )
    is_mouth_slightly_open = (
        0.06 <= mouth_openness <= 0.19
        and funnel_pucker < 0.25
        and not is_laughing
    )
    is_eyebrow_raised = brow_lift >= 0.42

    is_serious_intense = (
        not is_blink
        and not is_mid_speech
        and smile_intensity < 0.18
        and mouth_openness < 0.10
        and (brow_tension >= 0.22 or (abs(yaw) <= 18.0 and eye_openness >= 0.48))
    )

    is_model_face = (
        not is_blink
        and not is_mid_speech
        and smile_intensity < 0.22
        and mouth_openness <= 0.16
        and funnel_pucker < 0.20
        and eye_openness >= 0.55
        and abs(roll) <= 14.0
        and abs(yaw) <= 22.0
    )

    is_candid_off_guard = (
        not is_blink
        and not is_mid_speech
        and (abs(yaw) >= 18.0 or abs(pitch) >= 14.0)
        and (is_laughing or is_smiling or is_soft_smile or eye_openness >= 0.50)
    )

    if is_laughing:
        tags.append(TAG_LAUGHING)
    if is_smiling:
        tags.append(TAG_SMILING)
    if is_soft_smile:
        tags.append(TAG_SOFT_SMILE)
    if is_smirk:
        tags.append(TAG_SMIRK)
    if is_model_face:
        tags.append(TAG_MODEL_FACE)
    if is_serious_intense and not is_model_face:
        tags.append(TAG_SERIOUS_INTENSE)
    elif is_serious_intense and brow_tension >= 0.24:
        tags.append(TAG_SERIOUS_INTENSE)
    if is_mouth_slightly_open:
        tags.append(TAG_MOUTH_SLIGHTLY_OPEN)
    if is_eyebrow_raised:
        tags.append(TAG_EYEBROW_RAISED)
    if is_candid_off_guard:
        tags.append(TAG_CANDID_OFF_GUARD)

    # --- Compute Expression Appeal Score (0-100) ---
    base_score = 48.0

    # Eye engagement contributes strongly to appeal
    base_score += 22.0 * min(1.0, max(0.0, eye_openness))

    # Positive expression bonuses
    if is_smiling:
        base_score += 24.0
    elif is_laughing:
        base_score += 22.0
    elif is_soft_smile:
        base_score += 20.0
    elif is_model_face:
        base_score += 19.0
    elif is_serious_intense:
        base_score += 12.0
    elif is_smirk:
        base_score += 10.0

    if is_candid_off_guard and (is_smiling or is_soft_smile or is_laughing):
        base_score += 5.0
    if is_mouth_slightly_open and is_model_face:
        base_score += 4.0
    if is_eyebrow_raised:
        base_score += 2.0

    # Mild pose naturalness adjustment
    pose_mag = math.hypot(yaw / 45.0, pitch / 35.0)
    if pose_mag > 1.0:
        base_score -= min(12.0, (pose_mag - 1.0) * 10.0)

    base_score *= 0.85 + 0.15 * min(1.0, max(0.0, face_visibility))

    # Severe penalties: blinks & awkward mid-speech must rank low!
    if is_blink:
        base_score = min(base_score - 42.0, 26.0)
    if is_mid_speech:
        base_score = min(base_score - 36.0, 30.0)

    appeal_score = round(min(100.0, max(0.0, base_score)), 2)

    if is_blink:
        primary = TAG_EYES_CLOSED_BLINK
    elif is_mid_speech:
        primary = "awkward mid-speech"
    elif tags:
        primary = tags[0]
    else:
        primary = "neutral"

    signals = ExpressionSignals(
        smile_intensity=round(smile_intensity, 4),
        smile_asymmetry=round(smile_asymmetry, 4),
        mouth_openness=round(mouth_openness, 4),
        mouth_funnel_pucker=round(funnel_pucker, 4),
        brow_lift=round(brow_lift, 4),
        brow_tension=round(brow_tension, 4),
        eye_openness=round(eye_openness, 4),
    )

    return ExpressionAnalysis(
        primary_expression=primary,
        tags=tags,
        expression_appeal_score=appeal_score,
        is_blink=is_blink,
        is_mid_speech=is_mid_speech,
        signals=signals,
    )
