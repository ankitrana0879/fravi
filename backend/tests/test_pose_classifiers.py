"""Unit tests for all 9 rule-based pose & angle classifiers and multi-tag support."""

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
from services.analysis.pose_classifiers import POSE_FILTER_LABELS, classify_frame_pose
from services.scoring.jawline import JawlineAnalysis, JawlineMetrics


def _make_pose_result(
    posture: str = "standing",
    torso_yaw: float = 0.0,
    lean_deg: float = 0.0,
    left_vis: float = 0.95,
    right_vis: float = 0.95,
    mirror_hand: bool = False,
) -> BodyPoseResult:
    kps = [PoseKeypoint(idx, name, 0.5, 0.5, 0.0, 0.95, True) for idx, name in enumerate(POSE_KEYPOINT_NAMES)]

    # Set shoulders, hips, knees, ankles to reflect standing vs sitting
    kps[11] = PoseKeypoint(11, "left_shoulder", 0.38, 0.25, 0.0, left_vis, True)
    kps[12] = PoseKeypoint(12, "right_shoulder", 0.62, 0.25, 0.0, right_vis, True)
    kps[23] = PoseKeypoint(23, "left_hip", 0.42, 0.52, 0.0, left_vis, True)
    kps[24] = PoseKeypoint(24, "right_hip", 0.58, 0.52, 0.0, right_vis, True)

    if posture == "standing":
        kps[25] = PoseKeypoint(25, "left_knee", 0.42, 0.74, 0.0, left_vis, True)
        kps[26] = PoseKeypoint(26, "right_knee", 0.58, 0.74, 0.0, right_vis, True)
        kps[27] = PoseKeypoint(27, "left_ankle", 0.42, 0.94, 0.0, left_vis, True)
        kps[28] = PoseKeypoint(28, "right_ankle", 0.58, 0.94, 0.0, right_vis, True)
    else:  # sitting: knees near hip Y and ankles below knees (~90 deg bend)
        kps[25] = PoseKeypoint(25, "left_knee", 0.40, 0.55, -0.1, left_vis, True)
        kps[26] = PoseKeypoint(26, "right_knee", 0.60, 0.55, -0.1, right_vis, True)
        kps[27] = PoseKeypoint(27, "left_ankle", 0.40, 0.80, 0.0, left_vis, True)
        kps[28] = PoseKeypoint(28, "right_ankle", 0.60, 0.80, 0.0, right_vis, True)

    if mirror_hand:
        kps[15] = PoseKeypoint(15, "left_wrist", 0.48, 0.33, -0.1, 0.96, True)
        kps[19] = PoseKeypoint(19, "left_index", 0.49, 0.29, -0.1, 0.96, True)

    orient_label = (
        "front"
        if abs(torso_yaw) < 16
        else (
            "side_right"
            if torso_yaw >= 55
            else ("side_left" if torso_yaw <= -55 else ("angled_right" if torso_yaw > 0 else "angled_left"))
        )
    )

    left_wrist = WristRelativePosition(
        side="left",
        visible=True,
        zone="chest" if mirror_hand else "waist",
        near_face=False,
        near_head=False,
        near_chest=mirror_hand,
        distance_to_face_ratio=0.5 if mirror_hand else 1.5,
        dx_from_chest_ratio=0.05 if mirror_hand else -0.6,
        dy_from_chest_ratio=0.0 if mirror_hand else 0.8,
    )
    right_wrist = WristRelativePosition(
        side="right",
        visible=True,
        zone="waist",
        near_face=False,
        near_head=False,
        near_chest=False,
        distance_to_face_ratio=1.5,
        dx_from_chest_ratio=0.6,
        dy_from_chest_ratio=0.8,
    )

    metrics = BodyPoseMetrics(
        shoulder_width_ratio=0.24,
        shoulder_width_px=240.0,
        torso_orientation=TorsoOrientation(torso_yaw, 0.0, 0.0, orient_label),
        arm_angles=ArmAngles(
            left_shoulder_angle_deg=25.0 if mirror_hand else 10.0,
            right_shoulder_angle_deg=10.0,
            left_elbow_angle_deg=70.0 if mirror_hand else 170.0,
            right_elbow_angle_deg=170.0,
            left_elbow_bend_deg=110.0 if mirror_hand else 10.0,
            right_elbow_bend_deg=10.0,
        ),
        left_wrist=left_wrist,
        right_wrist=right_wrist,
        body_lean_angle_deg=lean_deg,
        body_lean_direction=(
            "upright" if abs(lean_deg) < 6 else ("leaning_right" if lean_deg > 0 else "leaning_left")
        ),
        left_side_visibility=left_vis,
        right_side_visibility=right_vis,
        dominant_side="balanced",
        framing=BodyFraming("full_body", 1.0, ["head", "shoulders", "arms", "hips", "knees", "ankles_feet"]),
    )
    return BodyPoseResult(has_pose=True, keypoint_count=33, keypoints=kps, metrics=metrics)


def _make_face_result(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> FaceAnalysisResult:
    bbox = FaceBoundingBox(0.4, 0.1, 0.6, 0.3, 0.2, 0.2, 0.04, 0.5, 0.2, 400, 100, 200, 200)
    expr = ExpressionAnalysis(
        "model face",
        ["model face"],
        85.0,
        False,
        False,
        ExpressionSignals(0.1, 0.0, 0.05, 0.0, 0.1, 0.0, 0.9),
    )
    jaw = JawlineAnalysis(
        80.0,
        "clean angle",
        JawlineMetrics(80.0, 80.0, 85.0, 80.0, 80.0, 85.0, 80.0, 150.0, 20.0),
    )
    face = DetectedFace(
        face_index=0,
        is_main_subject=True,
        subject_score=1.0,
        landmark_count=468,
        landmarks_468=[[0.5, 0.2, 0.0]] * 468,
        head_pose=HeadPose(yaw=yaw, pitch=pitch, roll=roll),
        eye_openness=0.9,
        left_eye_openness=0.9,
        right_eye_openness=0.9,
        eyes_open=True,
        face_size_ratio=0.04,
        face_size_pct=4.0,
        face_visibility=1.0,
        clipped_edges=[],
        bounding_box=bbox,
        expression=expr,
        jawline=jaw,
    )
    return FaceAnalysisResult(True, 1, True, 0, face, [face])


def test_all_9_pose_classifiers_and_multi_tag_support() -> None:
    # 1. Standing + looking at camera + head tilt + leaning
    res1 = classify_frame_pose(
        _make_pose_result(posture="standing", lean_deg=14.0),
        _make_face_result(yaw=3.0, pitch=2.0, roll=16.0),
    )
    assert {"standing", "looking_at_camera", "head_tilt", "leaning"} <= set(res1.tag_keys)
    assert POSE_FILTER_LABELS["leaning"] in res1.tag_labels
    assert all(0.0 < t.confidence <= 1.0 for t in res1.tags)

    # 2. Sitting + side profile + looking away
    res2 = classify_frame_pose(
        _make_pose_result(posture="sitting", torso_yaw=55.0, left_vis=0.95, right_vis=0.60),
        _make_face_result(yaw=52.0, pitch=0.0, roll=2.0),
    )
    assert {"sitting", "side_profile", "looking_away"} <= set(res2.tag_keys)
    assert POSE_FILTER_LABELS["side_profile"] in res2.tag_labels
    assert POSE_FILTER_LABELS["looking_away"] in res2.tag_labels

    # 3. Over-the-shoulder look (torso turned 45 deg right, head looking back left -12 deg)
    res3 = classify_frame_pose(
        _make_pose_result(posture="standing", torso_yaw=45.0),
        _make_face_result(yaw=-12.0, pitch=0.0, roll=5.0),
    )
    assert "over_the_shoulder" in res3.tag_keys
    assert POSE_FILTER_LABELS["over_the_shoulder"] in res3.tag_labels

    # 4. Mirror pose with handheld phone silhouette in ROI
    img = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    # Draw dark upright smartphone rectangle right where left wrist + index sit (~485, 310)
    cv2.rectangle(img, (460, 260), (510, 360), (20, 20, 25), -1)
    # Draw subtle vertical mirror frame border near left edge
    cv2.line(img, (45, 0), (45, 999), (40, 40, 40), 6)

    res4 = classify_frame_pose(
        _make_pose_result(posture="standing", mirror_hand=True),
        _make_face_result(yaw=18.0, pitch=5.0, roll=0.0),
        bgr=img,
    )
    assert "mirror_pose" in res4.tag_keys
    assert "looking_away" in res4.tag_keys
    mirror_pred = next(t for t in res4.tags if t.key == "mirror_pose")
    assert mirror_pred.confidence >= 0.75


def test_pose_classifier_empty_inputs_return_no_tags() -> None:
    empty_res = classify_frame_pose(body_pose=None, face_analysis=None, bgr=None)
    assert empty_res.tags == []
    assert empty_res.tag_keys == []
    assert empty_res.top_tag is None
