"""Tests for composition, lighting, pretrained LAION aesthetic predictor, and fire score."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from services.analysis.expression import ExpressionAnalysis, ExpressionSignals
from services.analysis.face_mesh import (
    DetectedFace,
    FaceAnalysisResult,
    FaceBoundingBox,
    HeadPose,
)
from services.scoring import (
    FireScoreWeights,
    LaionAestheticResult,
    compute_fire_score,
    evaluate_composition_and_lighting,
    score_frame_laion_aesthetic,
)
from services.scoring.jawline import JawlineAnalysis, JawlineMetrics


def _make_face(eye_x: float = 0.34, eye_y: float = 0.33, y_min: float = 0.22) -> FaceAnalysisResult:
    lms = [[eye_x, eye_y, 0.0] for _ in range(468)]
    lms[33] = [eye_x - 0.04, eye_y, 0.0]
    lms[263] = [eye_x + 0.04, eye_y, 0.0]
    bbox = FaceBoundingBox(
        eye_x - 0.08,
        y_min,
        eye_x + 0.08,
        y_min + 0.22,
        0.16,
        0.22,
        0.035,
        eye_x,
        y_min + 0.11,
        100,
        80,
        80,
        110,
    )
    expr = ExpressionAnalysis(
        "smiling", ["smiling"], 88.0, False, False, ExpressionSignals(0.7, 0, 0.1, 0, 0.1, 0, 0.9)
    )
    jaw = JawlineAnalysis(82.0, "clean", JawlineMetrics(82, 82, 85, 82, 82, 85, 82, 150, 20))
    face = DetectedFace(
        0, True, 1.0, 468, lms, HeadPose(4, -3, 0), 0.9, 0.9, 0.9, True, 0.035, 3.5, 1.0, [], bbox, expr, jaw
    )
    return FaceAnalysisResult(True, 1, True, 0, face, [face])


def test_composition_and_lighting_distinguish_clean_vs_cluttered_cropped() -> None:
    # Good composition: clean gradient background, subject near upper third (0.34, 0.33), good headroom
    good_img = np.full((600, 800, 3), 90, dtype=np.uint8)
    cv2.rectangle(good_img, (180, 120), (360, 520), (160, 145, 130), -1)  # well-lit subject
    good_face = _make_face(eye_x=0.34, eye_y=0.33, y_min=0.18)
    good_res = evaluate_composition_and_lighting(good_img, face_analysis=good_face, exposure_score=90.0)

    # Bad composition: dark, edge-hugged, cropped headroom (y_min=0.0), busy cluttered background
    bad_img = np.full((600, 800, 3), 38, dtype=np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(250):
        x1, y1 = int(rng.integers(0, 760)), int(rng.integers(0, 560))
        cv2.line(bad_img, (x1, y1), (x1 + 40, y1 + 35), (220, 220, 220), 2)
    bad_face = _make_face(eye_x=0.06, eye_y=0.06, y_min=0.0)
    bad_res = evaluate_composition_and_lighting(bad_img, face_analysis=bad_face, exposure_score=30.0)

    assert good_res.composition.composition_score > bad_res.composition.composition_score + 20.0
    assert good_res.composition.rule_of_thirds_score > bad_res.composition.rule_of_thirds_score
    assert good_res.composition.headroom_score > bad_res.composition.headroom_score
    assert good_res.composition.centering_score > bad_res.composition.centering_score
    assert (
        good_res.composition.background_cleanliness_score > bad_res.composition.background_cleanliness_score
    )
    assert good_res.lighting.lighting_score > bad_res.lighting.lighting_score + 25.0


def test_real_laion_aesthetic_predictor_via_clip(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAVI_LIGHTWEIGHT_MODE", "0")
    img = np.full((384, 384, 3), 120, dtype=np.uint8)
    cv2.circle(img, (192, 160), 75, (215, 175, 130), -1)
    cv2.rectangle(img, (90, 260), (294, 384), (70, 95, 125), -1)
    img_path = tmp_path / "aesthetic_sample.png"
    cv2.imwrite(str(img_path), img)

    laion = score_frame_laion_aesthetic(img_path)
    assert laion.available is True
    assert "LAION-AI" in laion.model_name
    assert 0.0 <= laion.score_0_100 <= 100.0
    assert 0.0 <= laion.raw_score <= 10.0


def test_configurable_fire_score_weights_and_optional_jawline() -> None:
    img = np.full((400, 400, 3), 125, dtype=np.uint8)
    comp_light = evaluate_composition_and_lighting(img, exposure_score=85.0)
    laion = LaionAestheticResult(
        score_0_100=70.0, raw_score=6.35, model_name="LAION-AI/sa_0_4_vit_b_32_linear", available=True
    )

    # With jawline included
    res_with_jaw = compute_fire_score(
        technical_quality_score=90.0,
        comp_and_light=comp_light,
        pose_confidence_score=80.0,
        expression_score=88.0,
        laion_result=laion,
        jawline_score=40.0,
        weights=FireScoreWeights(include_jawline=True),
    )
    assert 0.0 <= res_with_jaw.fire_score <= 100.0
    assert res_with_jaw.components.jawline == 40.0
    assert "jawline" in res_with_jaw.effective_weights
    assert abs(sum(res_with_jaw.effective_weights.values()) - 1.0) < 1e-2

    # With jawline excluded (optional)
    res_no_jaw = compute_fire_score(
        technical_quality_score=90.0,
        comp_and_light=comp_light,
        pose_confidence_score=80.0,
        expression_score=88.0,
        laion_result=laion,
        jawline_score=40.0,
        weights=FireScoreWeights(include_jawline=False),
    )
    assert res_no_jaw.components.jawline is None
    assert "jawline" not in res_no_jaw.effective_weights
    assert res_no_jaw.fire_score > res_with_jaw.fire_score
    assert abs(sum(res_no_jaw.effective_weights.values()) - 1.0) < 1e-2

    # Heavy expression weight shifts score strongly toward expression
    expr_heavy = compute_fire_score(
        technical_quality_score=50.0,
        comp_and_light=comp_light,
        pose_confidence_score=50.0,
        expression_score=98.0,
        laion_result=laion,
        jawline_score=None,
        weights=FireScoreWeights(
            technical_quality=0.05,
            composition=0.05,
            lighting=0.05,
            expression=0.75,
            pose_confidence=0.05,
            laion_aesthetic=0.05,
            jawline=0.0,
        ),
    )
    assert expr_heavy.fire_score >= 85.0
    assert expr_heavy.tier == "certified fire 🔥"
