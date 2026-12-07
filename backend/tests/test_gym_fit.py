"""Unit tests for all 8 Gym Fit physique pose classifiers."""

from __future__ import annotations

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
from services.analysis.face_mesh import FaceAnalysisResult
from services.analysis.gym_fit import GYM_FIT_POSE_LABELS, classify_gym_fit_poses


def _make_pose(
    l_sh: tuple[float, float] = (0.36, 0.30),
    r_sh: tuple[float, float] = (0.64, 0.30),
    l_el: tuple[float, float] = (0.28, 0.45),
    r_el: tuple[float, float] = (0.72, 0.45),
    l_wr: tuple[float, float] = (0.28, 0.58),
    r_wr: tuple[float, float] = (0.72, 0.58),
    l_sh_ang: float = 20.0,
    r_sh_ang: float = 20.0,
    l_bend: float = 20.0,
    r_bend: float = 20.0,
    torso_yaw: float = 0.0,
    l_wrist_zone: str = "waist",
    r_wrist_zone: str = "waist",
    nose_vis: float = 0.98,
) -> BodyPoseResult:
    kps = [PoseKeypoint(i, n, 0.5, 0.5, 0.0, 0.95, True) for i, n in enumerate(POSE_KEYPOINT_NAMES)]
    kps[0] = PoseKeypoint(0, "nose", 0.50, 0.16, 0.0, nose_vis, True)
    kps[11] = PoseKeypoint(11, "left_shoulder", l_sh[0], l_sh[1], 0.0, 0.98, True)
    kps[12] = PoseKeypoint(12, "right_shoulder", r_sh[0], r_sh[1], 0.0, 0.98, True)
    kps[13] = PoseKeypoint(13, "left_elbow", l_el[0], l_el[1], 0.0, 0.96, True)
    kps[14] = PoseKeypoint(14, "right_elbow", r_el[0], r_el[1], 0.0, 0.96, True)
    kps[15] = PoseKeypoint(15, "left_wrist", l_wr[0], l_wr[1], 0.0, 0.96, True)
    kps[16] = PoseKeypoint(16, "right_wrist", r_wr[0], r_wr[1], 0.0, 0.96, True)
    kps[23] = PoseKeypoint(23, "left_hip", 0.41, 0.65, 0.0, 0.96, True)
    kps[24] = PoseKeypoint(24, "right_hip", 0.59, 0.65, 0.0, 0.96, True)

    w_l = WristRelativePosition(
        "left",
        True,
        l_wrist_zone,
        l_wrist_zone == "near_face",
        l_wrist_zone == "near_head",
        l_wrist_zone == "chest",
        0.8,
        0.0,
        0.0,
    )
    w_r = WristRelativePosition(
        "right",
        True,
        r_wrist_zone,
        r_wrist_zone == "near_face",
        r_wrist_zone == "near_head",
        r_wrist_zone == "chest",
        0.8,
        0.0,
        0.0,
    )
    metrics = BodyPoseMetrics(
        abs(r_sh[0] - l_sh[0]),
        abs(r_sh[0] - l_sh[0]) * 640.0,
        TorsoOrientation(torso_yaw, 0.0, 0.0, "front" if abs(torso_yaw) < 16 else "side_right"),
        ArmAngles(l_sh_ang, r_sh_ang, 180.0 - l_bend, 180.0 - r_bend, l_bend, r_bend),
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


def test_all_8_gym_fit_physique_poses() -> None:
    face_present = FaceAnalysisResult(True, 1, True, None, None, [])
    face_absent = FaceAnalysisResult(False, 0, True, None, None, [])

    # 1. Front double biceps style + 2. Flexed arms
    res_fdb = classify_gym_fit_poses(
        _make_pose(
            l_el=(0.20, 0.30),
            r_el=(0.80, 0.30),
            l_wr=(0.24, 0.16),
            r_wr=(0.76, 0.16),
            l_sh_ang=88.0,
            r_sh_ang=88.0,
            l_bend=90.0,
            r_bend=90.0,
            torso_yaw=3.0,
        ),
        face_present,
    )
    assert {"front_double_biceps", "flexed_arms"} <= set(res_fdb.tag_keys)
    assert GYM_FIT_POSE_LABELS["front_double_biceps"] in res_fdb.tag_labels
    assert res_fdb.forearm_orientation is not None
    assert res_fdb.forearm_orientation.left_direction == "upward"
    assert res_fdb.forearm_orientation.right_direction == "upward"

    # 3. Side chest pose
    res_side = classify_gym_fit_poses(
        _make_pose(
            l_el=(0.45, 0.45),
            r_el=(0.56, 0.45),
            l_wr=(0.50, 0.38),
            r_wr=(0.50, 0.38),
            l_bend=85.0,
            r_bend=85.0,
            torso_yaw=54.0,
            l_wrist_zone="chest",
            r_wrist_zone="chest",
        ),
        face_present,
    )
    assert "side_chest" in res_side.tag_keys

    # 4. Rear/back flex view (shoulders swapped horizontally + no face)
    res_rear = classify_gym_fit_poses(
        _make_pose(
            l_sh=(0.35, 0.30),
            r_sh=(0.65, 0.30),
            l_el=(0.20, 0.30),
            r_el=(0.80, 0.30),
            l_wr=(0.24, 0.16),
            r_wr=(0.76, 0.16),
            l_sh_ang=88.0,
            r_sh_ang=88.0,
            l_bend=90.0,
            r_bend=90.0,
            nose_vis=0.1,
        ),
        face_absent,
    )
    assert res_rear.is_rear_view is True
    assert "rear_back_flex" in res_rear.tag_keys

    # 5. Lat spread (front): elbows wide outward, hands tucked inward at waist
    res_lat = classify_gym_fit_poses(
        _make_pose(
            l_sh=(0.36, 0.30),
            r_sh=(0.64, 0.30),
            l_el=(0.24, 0.46),
            r_el=(0.76, 0.46),
            l_wr=(0.39, 0.56),
            r_wr=(0.61, 0.56),
            l_sh_ang=32.0,
            r_sh_ang=32.0,
            l_bend=78.0,
            r_bend=78.0,
            torso_yaw=2.0,
        ),
        face_present,
    )
    assert "lat_spread_front" in res_lat.tag_keys

    # 6. Hands-behind-head flex
    res_hbh = classify_gym_fit_poses(
        _make_pose(
            l_el=(0.22, 0.24),
            r_el=(0.78, 0.24),
            l_wr=(0.44, 0.18),
            r_wr=(0.56, 0.18),
            l_sh_ang=105.0,
            r_sh_ang=105.0,
            l_bend=118.0,
            r_bend=118.0,
        ),
        face_present,
    )
    assert "hands_behind_head_flex" in res_hbh.tag_keys

    # 7. Gym mirror flex (left holding phone near chest, right flexing)
    res_mirror = classify_gym_fit_poses(
        _make_pose(
            l_el=(0.34, 0.45),
            r_el=(0.76, 0.36),
            l_wr=(0.48, 0.35),
            r_wr=(0.70, 0.22),
            l_sh_ang=18.0,
            r_sh_ang=65.0,
            l_bend=95.0,
            r_bend=95.0,
            l_wrist_zone="chest",
            r_wrist_zone="near_head",
        ),
        face_present,
        bgr=np.full((480, 480, 3), 140, dtype=np.uint8),
    )
    assert "gym_mirror_flex" in res_mirror.tag_keys

    # 8. One-arm flex (right flexed, left relaxed at side)
    res_one = classify_gym_fit_poses(
        _make_pose(
            l_el=(0.35, 0.48),
            r_el=(0.76, 0.36),
            l_wr=(0.35, 0.64),
            r_wr=(0.70, 0.20),
            l_sh_ang=8.0,
            r_sh_ang=65.0,
            l_bend=10.0,
            r_bend=95.0,
        ),
        face_present,
    )
    assert "one_arm_flex" in res_one.tag_keys
    assert "flexed_arms" in res_one.tag_keys
    assert "front_double_biceps" not in res_one.tag_keys
