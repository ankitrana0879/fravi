"""Tests for the data-driven JSON pose library config and rule engine."""

from __future__ import annotations

import json
from pathlib import Path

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
from services.analysis.hands import (
    HAND_LANDMARK_NAMES,
    DetectedHand,
    FingerStates,
    GesturePrediction,
    HandGestureAnalysisResult,
    HandLandmarkPoint,
)
from services.analysis.pose_library_engine import (
    classify_with_pose_library,
    load_pose_library,
)
from services.scoring.jawline import JawlineAnalysis, JawlineMetrics


def _face(
    yaw: float = 0.0,
    pitch: float = 0.0,
    laughing: bool = False,
    face_pct: float = 8.0,
) -> FaceAnalysisResult:
    lms = [[0.50, 0.25, 0.0] for _ in range(468)]
    lms[33] = [0.44, 0.22, 0.0]
    lms[263] = [0.56, 0.22, 0.0]
    bbox = FaceBoundingBox(
        0.40, 0.14, 0.60, 0.36, 0.20, 0.22, face_pct / 100.0, 0.50, 0.25, 200, 70, 100, 110
    )
    tags = ["laughing"] if laughing else ["model face"]
    expr = ExpressionAnalysis(
        tags[0],
        tags,
        88.0,
        False,
        False,
        ExpressionSignals(0.75 if laughing else 0.1, 0.0, 0.4 if laughing else 0.05, 0.0, 0.1, 0.0, 0.9),
    )
    jaw = JawlineAnalysis(80.0, "clean", JawlineMetrics(80, 80, 85, 80, 80, 85, 80, 150, 20))
    face = DetectedFace(
        0,
        True,
        1.0,
        468,
        lms,
        HeadPose(yaw, pitch, 0.0),
        0.9,
        0.9,
        0.9,
        True,
        face_pct / 100.0,
        face_pct,
        1.0,
        [],
        bbox,
        expr,
        jaw,
    )
    return FaceAnalysisResult(True, 1, True, 0, face, [face])


def _pose(
    framing: str = "full_body",
    torso_yaw: float = 0.0,
    lean_deg: float = 0.0,
    l_bend: float = 15.0,
    r_bend: float = 15.0,
    l_sh_ang: float = 12.0,
    r_sh_ang: float = 12.0,
    hip_y: float = 0.50,
    knee_y: float = 0.72,
    ank_y: float = 0.92,
    l_ank_override: tuple[float, float] | None = None,
    r_ank_override: tuple[float, float] | None = None,
    l_wr_override: tuple[float, float] | None = None,
    r_wr_override: tuple[float, float] | None = None,
    l_zone: str = "waist",
    r_zone: str = "waist",
) -> BodyPoseResult:
    kps = [PoseKeypoint(i, n, 0.5, 0.5, 0.0, 0.95, True) for i, n in enumerate(POSE_KEYPOINT_NAMES)]
    kps[0] = PoseKeypoint(0, "nose", 0.50, 0.18, 0.0, 0.98, True)
    kps[11] = PoseKeypoint(11, "left_shoulder", 0.38, 0.28, 0.0, 0.98, True)
    kps[12] = PoseKeypoint(12, "right_shoulder", 0.62, 0.28, 0.0, 0.98, True)
    kps[15] = PoseKeypoint(15, "left_wrist", *(l_wr_override or (0.35, 0.52)), 0.0, 0.96, True)
    kps[16] = PoseKeypoint(16, "right_wrist", *(r_wr_override or (0.65, 0.52)), 0.0, 0.96, True)
    kps[23] = PoseKeypoint(23, "left_hip", 0.42, hip_y, 0.0, 0.97, True)
    kps[24] = PoseKeypoint(24, "right_hip", 0.58, hip_y, 0.0, 0.97, True)
    kps[25] = PoseKeypoint(25, "left_knee", 0.42, knee_y, 0.0, 0.96, True)
    kps[26] = PoseKeypoint(26, "right_knee", 0.58, knee_y, 0.0, 0.96, True)
    kps[27] = PoseKeypoint(27, "left_ankle", *(l_ank_override or (0.42, ank_y)), 0.0, 0.96, True)
    kps[28] = PoseKeypoint(28, "right_ankle", *(r_ank_override or (0.58, ank_y)), 0.0, 0.96, True)

    w_l = WristRelativePosition(
        "left", True, l_zone, l_zone == "near_face", l_zone == "near_head", l_zone == "chest", 0.8, 0, 0
    )
    w_r = WristRelativePosition(
        "right", True, r_zone, r_zone == "near_face", r_zone == "near_head", r_zone == "chest", 0.8, 0, 0
    )
    metrics = BodyPoseMetrics(
        0.24,
        150.0,
        TorsoOrientation(torso_yaw, 0.0, 0.0, "front"),
        ArmAngles(l_sh_ang, r_sh_ang, 180.0 - l_bend, 180.0 - r_bend, l_bend, r_bend),
        w_l,
        w_r,
        lean_deg,
        "upright",
        0.95,
        0.95,
        "balanced",
        BodyFraming(framing, 0.8, ["head", "shoulders", "hips"]),
    )
    return BodyPoseResult(True, 33, kps, metrics)


def _hands(
    keys: list[str] | None = None,
    cx: float = 0.20,
    cy: float = 0.45,
    pinch: float = 0.6,
    tip_xy: tuple[float, float] | None = None,
) -> HandGestureAnalysisResult:
    pts = [HandLandmarkPoint(i, HAND_LANDMARK_NAMES[i], cx, cy, 0.0) for i in range(21)]
    if tip_xy:
        pts[8] = HandLandmarkPoint(8, "index_finger_tip", tip_xy[0], tip_xy[1], 0.0)
    fs = FingerStates(False, True, False, False, False, pinch, 0.3, 0.06)
    hand = DetectedHand(0, "Right", 0.95, 21, pts, fs, cx, cy, cx - 0.04, cy - 0.05, cx + 0.04, cy + 0.05)
    preds = [GesturePrediction(k, k, 0.9, "test") for k in (keys or [])]
    return HandGestureAnalysisResult(
        True, 1, [hand], preds, keys or [], keys or [], keys[0] if keys else None
    )


def test_pose_library_json_has_all_20_entries() -> None:
    entries = load_pose_library()
    ids = {e.id for e in entries}
    expected = {
        "peace_sign_selfie",
        "pinch_the_air",
        "hand_on_hip",
        "walking_away_over_shoulder",
        "squat_crouch",
        "sitting_on_floor_casual",
        "looking_down_phone_candid",
        "sunglasses_push_up",
        "tucking_hair_behind_ear",
        "laughing_candid",
        "car_selfie_angle",
        "mirror_fit_check",
        "dangling_arm_casual",
        "stretch_pose",
        "leaning_wall_one_foot_up",
        "hands_in_hoodie_pocket",
        "back_turned_looking_back",
        "crossed_leg_sitting",
        "hand_on_neck_pose",
        "thinking_pose",
    }
    assert expected <= ids
    for entry in entries:
        assert entry.label
        assert entry.emoji
        assert entry.description
        assert len(entry.rules) >= 2


def test_pose_library_engine_matches_all_20_poses() -> None:
    # 1. Peace sign selfie
    assert (
        "peace_sign_selfie"
        in classify_with_pose_library(_pose(), _face(face_pct=8.0), _hands(["peace_sign"])).match_ids
    )

    # 2. Pinch the air
    assert (
        "pinch_the_air"
        in classify_with_pose_library(_pose(), _face(), _hands([], cx=0.15, cy=0.50, pinch=0.20)).match_ids
    )

    # 3. Hand on hip
    assert (
        "hand_on_hip"
        in classify_with_pose_library(_pose(l_bend=75.0, l_wr_override=(0.42, 0.50)), _face(), None).match_ids
    )

    # 4. Walking away over-shoulder
    assert (
        "walking_away_over_shoulder"
        in classify_with_pose_library(
            _pose(torso_yaw=48.0, l_ank_override=(0.35, 0.90), r_ank_override=(0.55, 0.94)),
            _face(yaw=-14.0),
            None,
        ).match_ids
    )

    # 5. Squat / crouch
    assert (
        "squat_crouch"
        in classify_with_pose_library(_pose(hip_y=0.66, knee_y=0.62, ank_y=0.90), _face(), None).match_ids
    )

    # 6. Sitting on floor casually
    assert (
        "sitting_on_floor_casual"
        in classify_with_pose_library(_pose(hip_y=0.74, knee_y=0.76, ank_y=0.78), _face(), None).match_ids
    )

    # 7. Looking down at phone candid
    assert (
        "looking_down_phone_candid"
        in classify_with_pose_library(_pose(l_bend=85.0, l_zone="chest"), _face(pitch=-18.0), None).match_ids
    )

    # 8. Sunglasses push-up
    assert (
        "sunglasses_push_up"
        in classify_with_pose_library(_pose(), _face(), _hands(["adjusting_glasses"])).match_ids
    )

    # 9. Tucking hair behind ear (ear edge ~ (0.40, 0.24))
    assert (
        "tucking_hair_behind_ear"
        in classify_with_pose_library(
            _pose(), _face(), _hands([], cx=0.39, cy=0.24, tip_xy=(0.40, 0.24))
        ).match_ids
    )

    # 10. Laughing candid
    assert (
        "laughing_candid"
        in classify_with_pose_library(_pose(), _face(yaw=20.0, laughing=True), None).match_ids
    )

    # 11. Car selfie angle (synthetic diagonal seatbelt line + dark headrest behind head)
    car_img = np.full((500, 500, 3), 180, dtype=np.uint8)
    cv2.rectangle(car_img, (185, 20), (315, 75), (35, 35, 40), -1)  # dark headrest behind head
    cv2.line(car_img, (190, 140), (295, 260), (25, 25, 25), 14)  # diagonal seatbelt across torso
    assert (
        "car_selfie_angle"
        in classify_with_pose_library(_pose(framing="close_up"), _face(), None, bgr=car_img).match_ids
    )

    # 12. Mirror fit-check
    assert (
        "mirror_fit_check"
        in classify_with_pose_library(
            _pose(framing="full_body", l_bend=90.0, l_zone="chest"), _face(), None
        ).match_ids
    )

    # 13. Dangling arm casual
    assert (
        "dangling_arm_casual"
        in classify_with_pose_library(
            _pose(l_bend=10.0, l_sh_ang=8.0, l_wr_override=(0.36, 0.62)), _face(), None
        ).match_ids
    )

    # 14. Stretch pose
    assert (
        "stretch_pose"
        in classify_with_pose_library(
            _pose(
                l_sh_ang=150.0,
                r_sh_ang=150.0,
                l_bend=15.0,
                r_bend=15.0,
                l_wr_override=(0.38, 0.06),
                r_wr_override=(0.62, 0.06),
            ),
            _face(),
            None,
        ).match_ids
    )

    # 15. Leaning on wall with one foot up
    assert (
        "leaning_wall_one_foot_up"
        in classify_with_pose_library(
            _pose(lean_deg=14.0, l_ank_override=(0.42, 0.92), r_ank_override=(0.56, 0.78)), _face(), None
        ).match_ids
    )

    # 16. Hands in hoodie pocket
    assert (
        "hands_in_hoodie_pocket"
        in classify_with_pose_library(
            _pose(l_bend=55.0, r_bend=55.0, l_wr_override=(0.45, 0.48), r_wr_override=(0.55, 0.48)),
            _face(),
            None,
        ).match_ids
    )

    # 17. Back turned looking back
    assert (
        "back_turned_looking_back"
        in classify_with_pose_library(_pose(torso_yaw=62.0), _face(yaw=-24.0), None).match_ids
    )

    # 18. Crossed-leg sitting
    assert (
        "crossed_leg_sitting"
        in classify_with_pose_library(
            _pose(hip_y=0.55, knee_y=0.58, l_ank_override=(0.60, 0.80), r_ank_override=(0.40, 0.80)),
            _face(),
            None,
        ).match_ids
    )

    # 19. Hand on neck
    assert (
        "hand_on_neck_pose"
        in classify_with_pose_library(_pose(), _face(), _hands(["hand_on_neck"])).match_ids
    )

    # 20. Thinking pose
    assert (
        "thinking_pose"
        in classify_with_pose_library(
            _pose(l_bend=95.0), _face(yaw=18.0), _hands(["hand_on_face_chin"])
        ).match_ids
    )


def test_pose_library_is_data_driven_with_custom_json(tmp_path: Path) -> None:
    custom_cfg = tmp_path / "custom_poses.json"
    custom_cfg.write_text(
        json.dumps(
            {
                "version": "1.0",
                "poses": [
                    {
                        "id": "custom_jump",
                        "label": "custom dynamic pose",
                        "emoji": "⚡",
                        "description": "Added purely via JSON without touching Python code.",
                        "category": "custom",
                        "min_confidence": 0.60,
                        "rules": [
                            {
                                "feature": "has_pose",
                                "op": "eq",
                                "value": True,
                                "weight": 0.5,
                                "required": True,
                            },
                            {
                                "feature": "both_arms_stretched",
                                "op": "eq",
                                "value": True,
                                "weight": 0.5,
                                "required": True,
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    res = classify_with_pose_library(
        _pose(l_sh_ang=150.0, r_sh_ang=150.0, l_wr_override=(0.4, 0.05), r_wr_override=(0.6, 0.05)),
        None,
        None,
        config_path=custom_cfg,
    )
    assert res.match_ids == ["custom_jump"]
    assert res.top_match == "custom dynamic pose ⚡"
