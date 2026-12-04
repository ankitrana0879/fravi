"""Unit tests for MediaPipe Pose 33-keypoint extraction and geometric helper metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from services.analysis import analyze_frame_pose
from services.analysis.body_pose import _analyze_bgr_with_pose_landmarker


@dataclass
class _DummyPoseLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 0.98


@dataclass
class _DummyPoseResult:
    pose_landmarks: list[list[_DummyPoseLandmark]]
    pose_world_landmarks: list[list[_DummyPoseLandmark]]


class _FakePoseLandmarker:
    def __init__(self, result: _DummyPoseResult) -> None:
        self._result = result

    def detect(self, _mp_image) -> _DummyPoseResult:
        return self._result


def _make_33_keypoints(
    framing: str = "full_body",
    lean_offset_x: float = 0.0,
    left_wrist_near_face: bool = False,
    right_elbow_bent_90: bool = False,
    torso_yaw_z: float = 0.0,
) -> list[_DummyPoseLandmark]:
    kps = [_DummyPoseLandmark(0.5, 0.5, 0.0, 0.95) for _ in range(33)]

    sh_cx = 0.50 + lean_offset_x
    # Head
    kps[0] = _DummyPoseLandmark(sh_cx, 0.14, 0.0, 0.99)  # nose
    kps[7] = _DummyPoseLandmark(sh_cx - 0.04, 0.14, 0.0, 0.95)
    kps[8] = _DummyPoseLandmark(sh_cx + 0.04, 0.14, 0.0, 0.95)

    # Shoulders (11 left, 12 right)
    kps[11] = _DummyPoseLandmark(sh_cx - 0.12, 0.25, torso_yaw_z, 0.99)
    kps[12] = _DummyPoseLandmark(sh_cx + 0.12, 0.25, -torso_yaw_z, 0.99)

    # Left arm (13 elbow, 15 wrist)
    if left_wrist_near_face:
        kps[13] = _DummyPoseLandmark(sh_cx - 0.14, 0.34, -0.05, 0.96)
        kps[15] = _DummyPoseLandmark(sh_cx - 0.03, 0.16, -0.10, 0.97)
    else:
        kps[13] = _DummyPoseLandmark(sh_cx - 0.14, 0.38, 0.0, 0.96)
        kps[15] = _DummyPoseLandmark(sh_cx - 0.15, 0.50, 0.0, 0.96)

    # Right arm (14 elbow, 16 wrist)
    if right_elbow_bent_90:
        kps[14] = _DummyPoseLandmark(sh_cx + 0.12, 0.40, 0.0, 0.97)
        kps[16] = _DummyPoseLandmark(sh_cx + 0.26, 0.40, 0.0, 0.97)
    else:
        kps[14] = _DummyPoseLandmark(sh_cx + 0.14, 0.38, 0.0, 0.97)
        kps[16] = _DummyPoseLandmark(sh_cx + 0.15, 0.50, 0.0, 0.97)

    # Hips (23, 24)
    hip_vis = 0.98 if framing in {"full_body", "waist_up"} else 0.1
    hip_y = 0.52 if framing == "full_body" else (0.78 if framing == "waist_up" else 1.25)
    kps[23] = _DummyPoseLandmark(0.43, hip_y, 0.0, hip_vis)
    kps[24] = _DummyPoseLandmark(0.57, hip_y, 0.0, hip_vis)

    # Knees (25, 26) and ankles (27, 28)
    knee_vis = 0.96 if framing == "full_body" else 0.05
    knee_y = 0.72 if framing == "full_body" else 1.4
    ankle_y = 0.90 if framing == "full_body" else 1.7
    kps[25] = _DummyPoseLandmark(0.43, knee_y, 0.0, knee_vis)
    kps[26] = _DummyPoseLandmark(0.57, knee_y, 0.0, knee_vis)
    kps[27] = _DummyPoseLandmark(0.43, ankle_y, 0.0, knee_vis)
    kps[28] = _DummyPoseLandmark(0.57, ankle_y, 0.0, knee_vis)
    kps[31] = _DummyPoseLandmark(0.43, ankle_y + 0.03, 0.0, knee_vis)
    kps[32] = _DummyPoseLandmark(0.57, ankle_y + 0.03, 0.0, knee_vis)

    if framing == "close_up":
        kps[11] = _DummyPoseLandmark(-0.15, 0.85, 0.0, 0.2)
        kps[12] = _DummyPoseLandmark(1.15, 0.85, 0.0, 0.2)

    return kps


def test_real_pose_landmarker_no_pose_frame(tmp_path: Path) -> None:
    blank = np.full((360, 640, 3), 90, dtype=np.uint8)
    img_path = tmp_path / "empty_pose.png"
    cv2.imwrite(str(img_path), blank)

    res = analyze_frame_pose(img_path)
    assert res.has_pose is False
    assert res.keypoint_count == 0
    assert res.keypoints == []
    assert res.metrics is None


def test_33_keypoints_and_pose_helper_metrics() -> None:
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)

    # 1. Full body with right elbow bent ~90 deg, left wrist near face, leaning right, angled torso
    kps_full = _make_33_keypoints(
        framing="full_body",
        lean_offset_x=0.06,
        left_wrist_near_face=True,
        right_elbow_bent_90=True,
        torso_yaw_z=0.08,
    )
    res_full = _analyze_bgr_with_pose_landmarker(
        frame, _FakePoseLandmarker(_DummyPoseResult([kps_full], [kps_full]))  # type: ignore[arg-type]
    )

    assert res_full.has_pose is True
    assert res_full.keypoint_count == 33
    assert len(res_full.keypoints) == 33
    assert res_full.metrics is not None

    m = res_full.metrics
    assert abs(m.shoulder_width_ratio - 0.24) < 0.02
    assert abs(m.shoulder_width_px - 240.0) < 20.0
    assert m.torso_orientation.orientation_label in {"angled_right", "angled_left"}
    assert abs(m.torso_orientation.yaw_estimate_deg) > 15.0
    assert m.arm_angles.right_elbow_angle_deg is not None
    assert abs(m.arm_angles.right_elbow_angle_deg - 90.0) < 5.0
    assert abs((m.arm_angles.right_elbow_bend_deg or 0) - 90.0) < 5.0
    assert m.left_wrist.near_face is True
    assert m.left_wrist.zone == "near_face"
    assert m.body_lean_direction == "leaning_right"
    assert m.body_lean_angle_deg > 6.0
    assert m.left_side_visibility > 0.9
    assert m.right_side_visibility > 0.9
    assert m.framing.framing_type == "full_body"
    assert m.framing.body_coverage_ratio == 1.0

    # 2. Waist-up framing
    kps_waist = _make_33_keypoints(framing="waist_up")
    res_waist = _analyze_bgr_with_pose_landmarker(
        frame, _FakePoseLandmarker(_DummyPoseResult([kps_waist], [kps_waist]))  # type: ignore[arg-type]
    )
    assert res_waist.metrics is not None
    assert res_waist.metrics.framing.framing_type == "waist_up"

    # 3. Close-up framing
    kps_closeup = _make_33_keypoints(framing="close_up")
    res_closeup = _analyze_bgr_with_pose_landmarker(
        frame, _FakePoseLandmarker(_DummyPoseResult([kps_closeup], [kps_closeup]))  # type: ignore[arg-type]
    )
    assert res_closeup.metrics is not None
    assert res_closeup.metrics.framing.framing_type == "close_up"
