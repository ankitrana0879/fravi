"""Unit tests for MediaPipe Hands detection and all 15 extensible gesture classifiers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from services.analysis import (
    GESTURE_FILTER_LABELS,
    GestureRule,
    analyze_frame_hands,
    classify_hand_gestures,
)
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
from services.analysis.hands import (
    HAND_LANDMARK_NAMES,
    DetectedHand,
    FingerStates,
    HandLandmarkPoint,
)
from services.scoring.jawline import JawlineAnalysis, JawlineMetrics


def _make_face() -> FaceAnalysisResult:
    """Face centered at (0.5, 0.35), width=0.20, height=0.24."""
    lms = [[0.50, 0.35, 0.0] for _ in range(468)]
    lms[33] = [0.43, 0.31, 0.0]
    lms[263] = [0.57, 0.31, 0.0]
    lms[168] = [0.50, 0.31, 0.0]
    lms[61] = [0.46, 0.40, 0.0]
    lms[291] = [0.54, 0.40, 0.0]
    lms[13] = [0.50, 0.398, 0.0]
    lms[14] = [0.50, 0.402, 0.0]
    lms[152] = [0.50, 0.47, 0.0]
    lms[234] = [0.40, 0.35, 0.0]
    lms[454] = [0.60, 0.35, 0.0]

    bbox = FaceBoundingBox(0.40, 0.23, 0.60, 0.47, 0.20, 0.24, 0.048, 0.50, 0.35, 400, 230, 200, 240)
    expr = ExpressionAnalysis(
        "model face",
        ["model face"],
        85.0,
        False,
        False,
        ExpressionSignals(0.1, 0.0, 0.05, 0.0, 0.1, 0.0, 0.9),
    )
    jaw = JawlineAnalysis(80.0, "clean angle", JawlineMetrics(80, 80, 85, 80, 80, 85, 80, 150, 20))
    face = DetectedFace(
        0,
        True,
        1.0,
        468,
        lms,
        HeadPose(0, 0, 0),
        0.9,
        0.9,
        0.9,
        True,
        0.048,
        4.8,
        1.0,
        [],
        bbox,
        expr,
        jaw,
    )
    return FaceAnalysisResult(True, 1, True, 0, face, [face])


def _make_pose(crossed: bool = False, pocket: bool = False) -> BodyPoseResult:
    kps = [PoseKeypoint(i, n, 0.5, 0.5, 0.0, 0.95, True) for i, n in enumerate(POSE_KEYPOINT_NAMES)]
    kps[11] = PoseKeypoint(11, "left_shoulder", 0.38, 0.55, 0.0, 0.98, True)
    kps[12] = PoseKeypoint(12, "right_shoulder", 0.62, 0.55, 0.0, 0.98, True)
    kps[23] = PoseKeypoint(23, "left_hip", 0.42, 0.80, 0.0, 0.98, True)
    kps[24] = PoseKeypoint(24, "right_hip", 0.58, 0.80, 0.0, 0.98, True)

    if crossed:
        kps[15] = PoseKeypoint(15, "left_wrist", 0.58, 0.66, 0.0, 0.96, True)
        kps[16] = PoseKeypoint(16, "right_wrist", 0.42, 0.66, 0.0, 0.96, True)
        l_bend, r_bend = 100.0, 100.0
    elif pocket:
        kps[15] = PoseKeypoint(15, "left_wrist", 0.43, 0.81, 0.0, 0.92, True)
        kps[16] = PoseKeypoint(16, "right_wrist", 0.64, 0.72, 0.0, 0.92, True)
        l_bend, r_bend = 40.0, 10.0
    else:
        kps[15] = PoseKeypoint(15, "left_wrist", 0.35, 0.75, 0.0, 0.95, True)
        kps[16] = PoseKeypoint(16, "right_wrist", 0.65, 0.75, 0.0, 0.95, True)
        l_bend, r_bend = 15.0, 15.0

    w_l = WristRelativePosition("left", True, "waist", False, False, False, 1.0, -0.5, 0.5)
    w_r = WristRelativePosition("right", True, "waist", False, False, False, 1.0, 0.5, 0.5)
    metrics = BodyPoseMetrics(
        0.24,
        240.0,
        TorsoOrientation(0.0, 0.0, 0.0, "front"),
        ArmAngles(20.0, 20.0, 180.0 - l_bend, 180.0 - r_bend, l_bend, r_bend),
        w_l,
        w_r,
        0.0,
        "upright",
        0.95,
        0.95,
        "balanced",
        BodyFraming("waist_up", 0.66, ["head", "shoulders", "arms", "hips"]),
    )
    return BodyPoseResult(True, 33, kps, metrics)


def _make_hand(
    cx: float,
    cy: float,
    handedness: str = "Right",
    thumb: bool = False,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    pinch_ratio: float = 0.7,
    spread_ratio: float = 0.4,
    hand_w: float = 0.08,
    hand_h: float = 0.12,
    tip_override: dict[int, tuple[float, float]] | None = None,
) -> DetectedHand:
    pts = [HandLandmarkPoint(i, HAND_LANDMARK_NAMES[i], cx, cy, 0.0) for i in range(21)]
    # Wrist at bottom, MCP near center, tips higher
    pts[0] = HandLandmarkPoint(0, "wrist", cx, cy + hand_h * 0.45, 0.0)
    pts[2] = HandLandmarkPoint(2, "thumb_mcp", cx - hand_w * 0.3, cy + hand_h * 0.1, 0.0)
    pts[4] = HandLandmarkPoint(4, "thumb_tip", cx - hand_w * 0.45, cy - hand_h * 0.35, 0.0)
    pts[5] = HandLandmarkPoint(5, "index_finger_mcp", cx - hand_w * 0.2, cy, 0.0)
    pts[8] = HandLandmarkPoint(8, "index_finger_tip", cx - hand_w * 0.15, cy - hand_h * 0.45, 0.0)
    pts[12] = HandLandmarkPoint(12, "middle_finger_tip", cx, cy - hand_h * 0.45, 0.0)
    pts[16] = HandLandmarkPoint(16, "ring_finger_tip", cx + hand_w * 0.15, cy - hand_h * 0.4, 0.0)

    if tip_override:
        for idx, (ox, oy) in tip_override.items():
            pts[idx] = HandLandmarkPoint(idx, HAND_LANDMARK_NAMES[idx], ox, oy, 0.0)

    fs = FingerStates(
        thumb_extended=thumb,
        index_extended=index,
        middle_extended=middle,
        ring_extended=ring,
        pinky_extended=pinky,
        thumb_index_pinch_ratio=pinch_ratio,
        index_middle_spread_ratio=spread_ratio,
        palm_size=0.06,
    )
    return DetectedHand(
        0,
        handedness,
        0.95,
        21,
        pts,
        fs,
        cx,
        cy,
        cx - hand_w / 2,
        cy - hand_h / 2,
        cx + hand_w / 2,
        cy + hand_h / 2,
    )


def test_real_hand_landmarker_no_hands(tmp_path: Path) -> None:
    blank = np.full((360, 640, 3), 100, dtype=np.uint8)
    img_path = tmp_path / "no_hands.png"
    cv2.imwrite(str(img_path), blank)

    res = analyze_frame_hands(img_path)
    assert res.has_hands is False
    assert res.hand_count == 0
    assert res.gestures == []


def test_all_15_hand_and_arm_gesture_classifiers() -> None:
    face = _make_face()
    pose = _make_pose()

    # 1. Peace sign
    r_peace = classify_hand_gestures(
        [_make_hand(0.25, 0.40, index=True, middle=True, spread_ratio=0.45)], face, pose
    )
    assert "peace_sign" in r_peace.gesture_keys

    # 2. Thumbs up
    r_thumb = classify_hand_gestures([_make_hand(0.25, 0.40, thumb=True)], face, pose)
    assert "thumbs_up" in r_thumb.gesture_keys

    # 3. Finger gun
    r_gun = classify_hand_gestures(
        [_make_hand(0.25, 0.40, thumb=True, index=True, pinch_ratio=0.95)], face, pose
    )
    assert "finger_gun" in r_gun.gesture_keys

    # 4. Heart hands (two hands close at thumb & index tips)
    h_left = _make_hand(0.45, 0.60, "Left", tip_override={0: (0.42, 0.66), 4: (0.49, 0.62), 8: (0.49, 0.56)})
    h_right = _make_hand(
        0.55, 0.60, "Right", tip_override={0: (0.58, 0.66), 4: (0.51, 0.62), 8: (0.51, 0.56)}
    )
    r_heart = classify_hand_gestures([h_left, h_right], face, pose)
    assert "heart_hands" in r_heart.gesture_keys
    assert GESTURE_FILTER_LABELS["heart_hands"] in r_heart.gesture_labels

    # 5. Crossed arms
    r_crossed = classify_hand_gestures([], face, _make_pose(crossed=True))
    assert "crossed_arms" in r_crossed.gesture_keys
    assert GESTURE_FILTER_LABELS["crossed_arms"] in r_crossed.gesture_labels

    # 6. Hand in pocket
    r_pocket = classify_hand_gestures([], face, _make_pose(pocket=True))
    assert "hand_in_pocket" in r_pocket.gesture_keys

    # 7. Shush gesture (vertical index over lips at (0.50, 0.40))
    h_shush = _make_hand(0.50, 0.46, index=True, tip_override={5: (0.50, 0.46), 8: (0.50, 0.40)})
    r_shush = classify_hand_gestures([h_shush], face, pose)
    assert "shush_gesture" in r_shush.gesture_keys

    # 8. Fingers on lips (multi-finger tips near (0.50, 0.40))
    h_lips = _make_hand(0.50, 0.45, index=True, middle=True, tip_override={8: (0.49, 0.40), 12: (0.51, 0.40)})
    r_lips = classify_hand_gestures([h_lips], face, pose)
    assert "fingers_on_lips" in r_lips.gesture_keys

    # 9. Hand on face/chin (chin at 0.50, 0.47)
    h_chin = _make_hand(0.50, 0.50, tip_override={4: (0.48, 0.48), 8: (0.50, 0.47)})
    r_chin = classify_hand_gestures([h_chin], face, pose)
    assert "hand_on_face_chin" in r_chin.gesture_keys

    # 10. Hand in hair (above forehead y_min=0.23)
    h_hair = _make_hand(0.45, 0.16, pinch_ratio=0.75)
    r_hair = classify_hand_gestures([h_hair], face, pose)
    assert "hand_in_hair" in r_hair.gesture_keys
    assert GESTURE_FILTER_LABELS["hand_in_hair"] in r_hair.gesture_labels

    # 11. Hand on neck (below chin 0.47)
    h_neck = _make_hand(0.50, 0.53)
    r_neck = classify_hand_gestures([h_neck], face, pose)
    assert "hand_on_neck" in r_neck.gesture_keys

    # 12. Adjusting glasses (pinched near temple 0.40, 0.31)
    h_glasses = _make_hand(0.38, 0.31, pinch_ratio=0.25, tip_override={4: (0.40, 0.31), 8: (0.405, 0.31)})
    r_glasses = classify_hand_gestures([h_glasses], face, pose)
    assert "adjusting_glasses" in r_glasses.gesture_keys

    # 13. Adjusting hat (pinched near brim y=0.21)
    h_hat = _make_hand(0.50, 0.21, pinch_ratio=0.22, tip_override={4: (0.50, 0.21), 8: (0.51, 0.21)})
    r_hat = classify_hand_gestures([h_hat], face, pose)
    assert "adjusting_hat" in r_hat.gesture_keys

    # 14. Adjusting collar (pinched near shoulder midpoint 0.50, 0.55)
    h_collar = _make_hand(0.50, 0.55, pinch_ratio=0.30, tip_override={4: (0.50, 0.55), 8: (0.51, 0.55)})
    r_collar = classify_hand_gestures([h_collar], face, pose)
    assert "adjusting_collar" in r_collar.gesture_keys

    # 15. Covering half the face (hand bounding box overlaps ~45% of face bbox)
    h_cover = _make_hand(0.45, 0.35, hand_w=0.11, hand_h=0.22)
    r_cover = classify_hand_gestures([h_cover], face, pose)
    assert "covering_half_face" in r_cover.gesture_keys


def test_gesture_rule_registry_is_extensible() -> None:
    custom_rule = GestureRule(
        key="custom_wave",
        label="waving hi 👋",
        evaluator=lambda ctx: (0.99, "custom test rule") if ctx.hands else None,
    )
    res = classify_hand_gestures([_make_hand(0.2, 0.3)], None, None, rules=[custom_rule])
    assert res.gesture_keys == ["custom_wave"]
    assert res.top_gesture == "waving hi 👋"
