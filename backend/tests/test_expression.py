"""Unit tests for facial expression tagging and expression appeal ranking."""

from __future__ import annotations

import numpy as np

from services.analysis.expression import (
    TAG_CANDID_OFF_GUARD,
    TAG_EYEBROW_RAISED,
    TAG_EYES_CLOSED_BLINK,
    TAG_LAUGHING,
    TAG_MODEL_FACE,
    TAG_MOUTH_SLIGHTLY_OPEN,
    TAG_SERIOUS_INTENSE,
    TAG_SMILING,
    TAG_SMIRK,
    TAG_SOFT_SMILE,
    analyze_face_expression,
)


def _base_landmarks() -> list[list[float]]:
    """Create 468 normalized landmarks representing a balanced neutral face."""
    lms = [[0.5, 0.5, 0.0] for _ in range(468)]
    lms[33] = [0.40, 0.44, 0.0]
    lms[263] = [0.60, 0.44, 0.0]
    lms[234] = [0.34, 0.50, 0.0]
    lms[454] = [0.66, 0.50, 0.0]
    lms[159] = [0.43, 0.43, 0.0]
    lms[386] = [0.57, 0.43, 0.0]
    lms[105] = [0.43, 0.395, 0.0]  # brow gap ~0.175 * iod
    lms[334] = [0.57, 0.395, 0.0]
    lms[61] = [0.44, 0.62, 0.0]
    lms[291] = [0.56, 0.62, 0.0]
    lms[13] = [0.50, 0.618, 0.0]
    lms[14] = [0.50, 0.622, 0.0]
    return lms


def test_all_requested_expression_tags_and_appeal_ranking() -> None:
    lms = _base_landmarks()

    # 1. Smiling
    smiling = analyze_face_expression(
        lms,
        0.90,
        0.90,
        0.90,
        yaw=2.0,
        pitch=0.0,
        roll=0.0,
        face_visibility=1.0,
        blendshapes={"mouthSmileLeft": 0.78, "mouthSmileRight": 0.75, "jawOpen": 0.06},
    )
    assert TAG_SMILING in smiling.tags
    assert smiling.expression_appeal_score >= 85.0

    # 2. Soft smile
    soft_smile = analyze_face_expression(
        lms,
        0.88,
        0.88,
        0.88,
        yaw=3.0,
        pitch=0.0,
        roll=1.0,
        face_visibility=1.0,
        blendshapes={"mouthSmileLeft": 0.42, "mouthSmileRight": 0.40, "jawOpen": 0.04},
    )
    assert TAG_SOFT_SMILE in soft_smile.tags
    assert soft_smile.expression_appeal_score >= 80.0

    # 3. Smirk
    smirk = analyze_face_expression(
        lms,
        0.85,
        0.85,
        0.85,
        yaw=5.0,
        pitch=0.0,
        roll=2.0,
        face_visibility=1.0,
        blendshapes={"mouthSmileLeft": 0.68, "mouthSmileRight": 0.10, "jawOpen": 0.03},
    )
    assert TAG_SMIRK in smirk.tags

    # 4. Laughing
    laughing = analyze_face_expression(
        lms,
        0.82,
        0.82,
        0.82,
        yaw=6.0,
        pitch=-3.0,
        roll=3.0,
        face_visibility=1.0,
        blendshapes={"mouthSmileLeft": 0.88, "mouthSmileRight": 0.86, "jawOpen": 0.58},
    )
    assert TAG_LAUGHING in laughing.tags
    assert laughing.expression_appeal_score >= 80.0

    # 5. Model face (neutral confident) + mouth slightly open
    model_lms = _base_landmarks()
    model_lms[13] = [0.50, 0.614, 0.0]
    model_lms[14] = [0.50, 0.626, 0.0]
    model_face = analyze_face_expression(
        model_lms,
        0.90,
        0.90,
        0.90,
        yaw=4.0,
        pitch=0.0,
        roll=1.5,
        face_visibility=1.0,
        blendshapes={"mouthSmileLeft": 0.05, "mouthSmileRight": 0.05, "jawOpen": 0.14},
    )
    assert TAG_MODEL_FACE in model_face.tags
    assert TAG_MOUTH_SLIGHTLY_OPEN in model_face.tags
    assert model_face.expression_appeal_score >= 80.0

    # 6. Serious / intense
    intense = analyze_face_expression(
        lms,
        0.84,
        0.84,
        0.84,
        yaw=2.0,
        pitch=-4.0,
        roll=1.0,
        face_visibility=1.0,
        blendshapes={
            "mouthSmileLeft": 0.02,
            "mouthSmileRight": 0.02,
            "jawOpen": 0.01,
            "browDownLeft": 0.55,
            "browDownRight": 0.52,
        },
    )
    assert TAG_SERIOUS_INTENSE in intense.tags

    # 7. Eyebrow raised
    raised = analyze_face_expression(
        lms,
        0.92,
        0.92,
        0.92,
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        face_visibility=1.0,
        blendshapes={"browInnerUp": 0.72, "browOuterUpLeft": 0.68, "browOuterUpRight": 0.66},
    )
    assert TAG_EYEBROW_RAISED in raised.tags

    # 8. Candid / off-guard
    candid = analyze_face_expression(
        lms,
        0.86,
        0.86,
        0.86,
        yaw=24.0,
        pitch=4.0,
        roll=2.0,
        face_visibility=0.95,
        blendshapes={"mouthSmileLeft": 0.52, "mouthSmileRight": 0.48, "jawOpen": 0.10},
    )
    assert TAG_CANDID_OFF_GUARD in candid.tags

    # 9. Eyes closed / blink must be penalized and ranked low
    blink = analyze_face_expression(
        lms,
        0.12,
        0.10,
        0.14,
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        face_visibility=1.0,
        blendshapes={"mouthSmileLeft": 0.60, "mouthSmileRight": 0.60, "jawOpen": 0.05},
    )
    assert TAG_EYES_CLOSED_BLINK in blink.tags
    assert blink.is_blink is True
    assert blink.expression_appeal_score <= 26.0

    # 10. Awkward mid-speech must be penalized and ranked low
    mid_speech = analyze_face_expression(
        lms,
        0.85,
        0.85,
        0.85,
        yaw=2.0,
        pitch=0.0,
        roll=0.0,
        face_visibility=1.0,
        blendshapes={
            "mouthSmileLeft": 0.05,
            "mouthSmileRight": 0.04,
            "jawOpen": 0.36,
            "mouthFunnel": 0.42,
        },
    )
    assert mid_speech.is_mid_speech is True
    assert mid_speech.expression_appeal_score <= 30.0

    # Ordering guarantee: pleasant expressions outrank blinks and awkward mid-speech by wide margin
    best_scores = [
        smiling.expression_appeal_score,
        soft_smile.expression_appeal_score,
        laughing.expression_appeal_score,
        model_face.expression_appeal_score,
    ]
    assert min(best_scores) > max(blink.expression_appeal_score, mid_speech.expression_appeal_score) + 45.0


def test_geometric_landmark_fallback_without_blendshapes() -> None:
    """Expression detector works purely from 468 landmarks when blendshapes are absent."""
    lms = _base_landmarks()
    # Lift mouth corners upward (smaller Y) and widen mouth for geometric smile
    lms[61] = [0.41, 0.59, 0.0]
    lms[291] = [0.59, 0.59, 0.0]
    lms[13] = [0.50, 0.625, 0.0]
    lms[14] = [0.50, 0.630, 0.0]

    geom_smile = analyze_face_expression(
        lms, 0.90, 0.90, 0.90, yaw=0.0, pitch=0.0, roll=0.0, face_visibility=1.0, blendshapes=None
    )
    assert TAG_SMILING in geom_smile.tags or TAG_SOFT_SMILE in geom_smile.tags
    assert geom_smile.expression_appeal_score >= 75.0
    assert np.isfinite(geom_smile.expression_appeal_score)
