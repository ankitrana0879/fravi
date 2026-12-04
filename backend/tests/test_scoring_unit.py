"""Unit tests for scoring modules: fire score weights, pose confidence, phash, and quality."""

from __future__ import annotations

import cv2
import numpy as np

from services.scoring import (
    CompositionAndLightingResult,
    CompositionBreakdown,
    FireScoreWeights,
    LaionAestheticResult,
    LightingQualityBreakdown,
    compute_fire_score,
    compute_phash,
    compute_pose_confidence_score,
    evaluate_composition_and_lighting,
    evaluate_frame_quality,
    phash_distance,
)


def _sample_comp_light(comp_score: float = 85.0, light_score: float = 82.0) -> CompositionAndLightingResult:
    return CompositionAndLightingResult(
        composition=CompositionBreakdown(
            composition_score=comp_score,
            rule_of_thirds_score=comp_score,
            headroom_score=88.0,
            centering_score=84.0,
            background_cleanliness_score=90.0,
            subject_anchor_x=0.5,
            subject_anchor_y=0.36,
            headroom_ratio=0.22,
            background_edge_density=0.05,
        ),
        lighting=LightingQualityBreakdown(
            lighting_score=light_score,
            exposure_balance_score=light_score,
            subject_illumination_score=light_score,
            tonal_contrast_score=80.0,
            subject_luminance=138.0,
        ),
    )


def test_fire_score_weight_normalization_and_jawline_toggle() -> None:
    comp_light = _sample_comp_light(80.0, 90.0)
    laion = LaionAestheticResult(score_0_100=85.0, raw_score=6.2, model_name="test-clip", available=True)

    with_jaw = compute_fire_score(
        technical_quality_score=88.0,
        comp_and_light=comp_light,
        pose_confidence_score=84.0,
        expression_score=86.0,
        laion_result=laion,
        jawline_score=95.0,
        weights=FireScoreWeights(include_jawline=True),
    )
    assert abs(sum(with_jaw.effective_weights.values()) - 1.0) < 1e-3
    assert "jawline" in with_jaw.effective_weights

    without_jaw = compute_fire_score(
        technical_quality_score=88.0,
        comp_and_light=comp_light,
        pose_confidence_score=84.0,
        expression_score=86.0,
        laion_result=laion,
        jawline_score=95.0,
        weights=FireScoreWeights(include_jawline=False),
    )
    assert abs(sum(without_jaw.effective_weights.values()) - 1.0) < 1e-3
    assert "jawline" not in without_jaw.effective_weights
    assert with_jaw.fire_score > without_jaw.fire_score

    # Zero all weights falls back to technical quality
    zero_fallback = compute_fire_score(
        technical_quality_score=77.5,
        comp_and_light=comp_light,
        pose_confidence_score=84.0,
        weights=FireScoreWeights(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, include_jawline=False),
    )
    assert zero_fallback.fire_score == 77.5
    assert zero_fallback.effective_weights == {"technical_quality": 1.0}


def test_compute_pose_confidence_score_branches() -> None:
    high = compute_pose_confidence_score(
        pose_tags=[{"confidence": 0.92}, {"confidence": 0.85}],
        library_matches=[{"confidence": 0.88}],
        has_pose=True,
    )
    assert high > 85.0
    assert compute_pose_confidence_score(has_pose=True) == 58.0
    assert compute_pose_confidence_score(has_pose=False) == 45.0


def test_phash_and_technical_quality_unit(tmp_path) -> None:
    sharp = np.full((240, 320, 3), 130, dtype=np.uint8)
    for y in range(20, 220, 12):
        cv2.line(sharp, (20, y), (300, y), (240, 240, 240), 2)
    for x in range(20, 300, 16):
        cv2.circle(sharp, (x, 120), 6, (30, 30, 30), -1)

    blurry_dark = cv2.GaussianBlur(sharp // 6, (21, 21), 8.0)

    p1 = compute_phash(cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY))
    p2 = compute_phash(cv2.cvtColor(sharp.copy(), cv2.COLOR_BGR2GRAY))
    checker = np.zeros((240, 320, 3), dtype=np.uint8)
    checker[:120, :160] = 255
    checker[120:, 160:] = 255
    p3 = compute_phash(cv2.cvtColor(checker, cv2.COLOR_BGR2GRAY))

    assert phash_distance(p1, p2) == 0
    assert phash_distance(p1, p3) > 5

    sharp_path = tmp_path / "sharp.jpg"
    dark_path = tmp_path / "dark.jpg"
    cv2.imwrite(str(sharp_path), sharp)
    cv2.imwrite(str(dark_path), blurry_dark)

    sharp_score, sharp_metrics, sharp_hash = evaluate_frame_quality(sharp_path)
    dark_score, _, _ = evaluate_frame_quality(dark_path)
    assert sharp_score > dark_score
    assert len(sharp_hash) == 16
    assert sharp_metrics.blur_score > 0.0


def test_evaluate_composition_and_lighting_unit() -> None:
    clean = np.full((360, 640, 3), 140, dtype=np.uint8)
    cv2.circle(clean, (240, 140), 48, (210, 190, 180), -1)

    res = evaluate_composition_and_lighting(bgr=clean, face_analysis=None, body_pose=None)
    assert 0.0 <= res.composition.composition_score <= 100.0
    assert 0.0 <= res.lighting.lighting_score <= 100.0
    assert res.composition.background_cleanliness_score >= 85.0
