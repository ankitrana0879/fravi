"""Unit tests for gender-neutral upper-body angle classifiers and side-lighting checks."""

from __future__ import annotations

import cv2
import numpy as np

from services.analysis.body_pose import (
    POSE_KEYPOINT_NAMES,
    ArmAngles,
    BodyFraming,
    BodyPoseMetrics,
    BodyPoseResult,
    PoseKeypoint,
    TorsoOrientation,
    WristRelativePosition,
)
from services.analysis.expression import ExpressionAnalysis, ExpressionSignals
from services.analysis.face_mesh import (
    DetectedFace,
    FaceAnalysisResult,
    FaceBoundingBox,
    HeadPose,
)
from services.analysis.upper_body_angles import (
    UPPER_BODY_FILTER_LABELS,
    classify_upper_body_angles,
)
from services.scoring.jawline import JawlineAnalysis, JawlineMetrics


def _make_upper_body_pose(
    shoulder_span: float = 0.34,
    hip_span: float = 0.20,
    left_sh_ang: float = 24.0,
    right_sh_ang: float = 24.0,
    left_el_bend: float = 95.0,
    right_el_bend: float = 20.0,
    lean_deg: float = 2.0,
    torso_yaw: float = 4.0,
) -> BodyPoseResult:
    kps = [PoseKeypoint(i, n, 0.5, 0.5, 0.0, 0.95, True) for i, n in enumerate(POSE_KEYPOINT_NAMES)]
    kps[0] = PoseKeypoint(0, "nose", 0.50, 0.16, 0.0, 0.98, True)
    kps[11] = PoseKeypoint(11, "left_shoulder", 0.50 - shoulder_span / 2.0, 0.32, 0.0, 0.98, True)
    kps[12] = PoseKeypoint(12, "right_shoulder", 0.50 + shoulder_span / 2.0, 0.32, 0.0, 0.98, True)
    kps[13] = PoseKeypoint(13, "left_elbow", 0.50 - shoulder_span / 2.0 - 0.05, 0.48, 0.0, 0.96, True)
    kps[14] = PoseKeypoint(14, "right_elbow", 0.50 + shoulder_span / 2.0 + 0.05, 0.48, 0.0, 0.96, True)
    kps[23] = PoseKeypoint(23, "left_hip", 0.50 - hip_span / 2.0, 0.66, 0.0, 0.96, True)
    kps[24] = PoseKeypoint(24, "right_hip", 0.50 + hip_span / 2.0, 0.66, 0.0, 0.96, True)

    w_l = WristRelativePosition("left", True, "chest", False, False, True, 0.7, -0.3, 0.1)
    w_r = WristRelativePosition("right", True, "waist", False, False, False, 1.3, 0.5, 0.6)
    metrics = BodyPoseMetrics(
        shoulder_width_ratio=shoulder_span,
        shoulder_width_px=shoulder_span * 640.0,
        torso_orientation=TorsoOrientation(torso_yaw, 1.0, 1.0, "front"),
        arm_angles=ArmAngles(
            left_sh_ang,
            right_sh_ang,
            180.0 - left_el_bend,
            180.0 - right_el_bend,
            left_el_bend,
            right_el_bend,
        ),
        left_wrist=w_l,
        right_wrist=w_r,
        body_lean_angle_deg=lean_deg,
        body_lean_direction="upright",
        left_side_visibility=0.95,
        right_side_visibility=0.95,
        dominant_side="balanced",
        framing=BodyFraming("waist_up", 0.66, ["head", "shoulders", "arms", "hips"]),
    )
    return BodyPoseResult(True, 33, kps, metrics)


def _make_neutral_face() -> FaceAnalysisResult:
    lms = [[0.5, 0.16, 0.0] for _ in range(468)]
    bbox = FaceBoundingBox(0.42, 0.08, 0.58, 0.24, 0.16, 0.16, 0.025, 0.5, 0.16, 268, 50, 102, 102)
    expr = ExpressionAnalysis(
        "model face", ["model face"], 85.0, False, False, ExpressionSignals(0.1, 0, 0.05, 0, 0.1, 0, 0.9)
    )
    jaw = JawlineAnalysis(80.0, "clean angle", JawlineMetrics(80, 80, 85, 80, 80, 85, 80, 150, 20))
    face = DetectedFace(
        0,
        True,
        1.0,
        468,
        lms,
        HeadPose(2.0, -3.0, 1.0),
        0.9,
        0.9,
        0.9,
        True,
        0.025,
        2.5,
        1.0,
        [],
        bbox,
        expr,
        jaw,
    )
    return FaceAnalysisResult(True, 1, True, 0, face, [face])


def _render_side_lit_upper_body(width: int = 640, height: int = 640) -> np.ndarray:
    """Create a synthetic image with crisp directional side-lighting across shoulders & arms."""
    img = np.full((height, width, 3), 55, dtype=np.uint8)
    # Left lit half of torso + upper arm, right shaded half -> clear side-lighting gradient
    cv2.rectangle(img, (180, 180), (320, 440), (185, 170, 155), -1)
    cv2.rectangle(img, (320, 180), (460, 440), (115, 105, 95), -1)
    # Crisp upper arm contours
    cv2.line(img, (211, 205), (179, 307), (225, 215, 205), 14)
    cv2.line(img, (429, 205), (461, 307), (145, 135, 125), 14)
    return img


def test_all_6_upper_body_classifiers_and_side_lighting_boost() -> None:
    pose = _make_upper_body_pose()
    face = _make_neutral_face()
    lit_img = _render_side_lit_upper_body()

    res_lit = classify_upper_body_angles(pose, face, bgr=lit_img, quality_score=82.0)
    assert res_lit.available is True
    assert res_lit.lighting_metrics is not None
    assert res_lit.lighting_metrics.side_lighting_score >= 65.0
    assert res_lit.lighting_metrics.shoulder_to_hip_ratio is not None
    assert res_lit.lighting_metrics.shoulder_to_hip_ratio >= 1.65

    expected_keys = {
        "chest_forward",
        "biceps_flexed",
        "arm_definition",
        "shoulder_definition",
        "v_taper",
        "strong_upper_posture",
    }
    assert expected_keys <= set(res_lit.tag_keys)
    assert UPPER_BODY_FILTER_LABELS["arm_definition"] in res_lit.tag_labels
    assert UPPER_BODY_FILTER_LABELS["shoulder_definition"] in res_lit.tag_labels
    assert UPPER_BODY_FILTER_LABELS["v_taper"] in res_lit.tag_labels
    assert "never a judgment of body type" in res_lit.framing_note

    # Flat, unlit, low-quality frame should NOT trigger arm_definition and scores lower overall
    flat_img = np.full((640, 640, 3), 120, dtype=np.uint8)
    res_flat_blurry = classify_upper_body_angles(pose, face, bgr=flat_img, quality_score=32.0)
    assert "arm_definition" not in res_flat_blurry.tag_keys
    assert res_flat_blurry.lighting_metrics is not None
    assert res_flat_blurry.lighting_metrics.side_lighting_score < res_lit.lighting_metrics.side_lighting_score
