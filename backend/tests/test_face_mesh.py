"""Unit tests for MediaPipe Face Mesh landmark extraction, pose, eye openness, and subject selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from services.analysis import analyze_frame_faces
from services.analysis.face_mesh import _analyze_bgr_with_landmarker


@dataclass
class _DummyLandmark:
    x: float
    y: float
    z: float = 0.0


@dataclass
class _DummyCategory:
    category_name: str
    score: float


@dataclass
class _DummyResult:
    face_landmarks: list[list[_DummyLandmark]]
    face_blendshapes: list[list[_DummyCategory]]
    facial_transformation_matrixes: list[np.ndarray]


class _FakeLandmarker:
    def __init__(self, result: _DummyResult) -> None:
        self._result = result

    def detect(self, _mp_image) -> _DummyResult:
        return self._result


def _make_face_landmarks(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    eye_open_scale: float = 1.0,
) -> list[_DummyLandmark]:
    """Build 478 normalized landmarks (468 mesh + 10 iris) with realistic eye geometry."""
    lms = [_DummyLandmark(x=cx, y=cy, z=0.0) for _ in range(478)]

    # Bounding extremes of the face oval
    lms[10] = _DummyLandmark(cx, cy - half_h, 0.0)   # top
    lms[152] = _DummyLandmark(cx, cy + half_h, 0.0)  # chin
    lms[234] = _DummyLandmark(cx - half_w, cy, 0.0)  # left cheek
    lms[454] = _DummyLandmark(cx + half_w, cy, 0.0)  # right cheek
    lms[1] = _DummyLandmark(cx, cy + 0.05 * half_h, -0.05)  # nose tip

    # Left eye landmarks: horiz (33, 133), vert (159, 145), (158, 153)
    eye_w = 0.25 * half_w
    eye_h = 0.085 * half_h * eye_open_scale
    lx = cx - 0.35 * half_w
    ly = cy - 0.2 * half_h
    lms[33] = _DummyLandmark(lx - eye_w / 2, ly)
    lms[133] = _DummyLandmark(lx + eye_w / 2, ly)
    lms[159] = _DummyLandmark(lx, ly - eye_h / 2)
    lms[145] = _DummyLandmark(lx, ly + eye_h / 2)
    lms[158] = _DummyLandmark(lx + 0.1 * eye_w, ly - eye_h / 2)
    lms[153] = _DummyLandmark(lx + 0.1 * eye_w, ly + eye_h / 2)

    # Right eye landmarks: horiz (362, 263), vert (386, 374), (385, 380)
    rx = cx + 0.35 * half_w
    ry = cy - 0.2 * half_h
    lms[362] = _DummyLandmark(rx - eye_w / 2, ry)
    lms[263] = _DummyLandmark(rx + eye_w / 2, ry)
    lms[386] = _DummyLandmark(rx, ry - eye_h / 2)
    lms[374] = _DummyLandmark(rx, ry + eye_h / 2)
    lms[385] = _DummyLandmark(rx - 0.1 * eye_w, ry - eye_h / 2)
    lms[380] = _DummyLandmark(rx - 0.1 * eye_w, ry + eye_h / 2)

    return lms


def test_no_face_frame_remains_body_pose_eligible(tmp_path: Path) -> None:
    """Real MediaPipe FaceLandmarker on a no-face image returns eligible_for_body_pose=True."""
    blank = np.full((360, 640, 3), 110, dtype=np.uint8)
    cv2.rectangle(blank, (100, 80), (540, 280), (60, 140, 200), -1)
    img_path = tmp_path / "no_face.png"
    cv2.imwrite(str(img_path), blank)

    res = analyze_frame_faces(img_path)
    assert res.has_face is False
    assert res.face_count == 0
    assert res.main_face is None
    assert res.faces == []
    assert res.eligible_for_body_pose is True


def test_face_mesh_468_landmarks_pose_eyes_visibility_and_main_subject() -> None:
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)

    # Face 0: smaller off-center face with eyes closed
    face_small = _make_face_landmarks(cx=0.15, cy=0.25, half_w=0.08, half_h=0.10, eye_open_scale=0.1)
    # Face 1: larger centered face with eyes open, slight yaw (~15 deg)
    face_main = _make_face_landmarks(cx=0.50, cy=0.50, half_w=0.18, half_h=0.22, eye_open_scale=1.0)

    yaw_rad = np.deg2rad(15.0)
    rot_y = np.eye(4, dtype=np.float64)
    rot_y[0, 0] = np.cos(yaw_rad)
    rot_y[0, 2] = np.sin(yaw_rad)
    rot_y[2, 0] = -np.sin(yaw_rad)
    rot_y[2, 2] = np.cos(yaw_rad)

    fake_result = _DummyResult(
        face_landmarks=[face_small, face_main],
        face_blendshapes=[
            [_DummyCategory("eyeBlinkLeft", 0.92), _DummyCategory("eyeBlinkRight", 0.90)],
            [_DummyCategory("eyeBlinkLeft", 0.04), _DummyCategory("eyeBlinkRight", 0.05)],
        ],
        facial_transformation_matrixes=[np.eye(4, dtype=np.float64), rot_y],
    )

    analysis = _analyze_bgr_with_landmarker(frame, _FakeLandmarker(fake_result))  # type: ignore[arg-type]

    assert analysis.has_face is True
    assert analysis.face_count == 2
    assert analysis.eligible_for_body_pose is True
    assert analysis.main_subject_index == 1
    assert analysis.main_face is not None
    assert analysis.main_face.is_main_subject is True
    assert analysis.main_face.landmark_count == 468
    assert len(analysis.main_face.landmarks_468) == 468
    assert abs(analysis.main_face.head_pose.yaw - 15.0) < 0.5
    assert abs(analysis.main_face.head_pose.pitch) < 0.5
    assert abs(analysis.main_face.head_pose.roll) < 0.5
    assert analysis.main_face.eyes_open is True
    assert analysis.main_face.eye_openness > 0.8
    assert analysis.main_face.face_size_pct > 10.0
    assert analysis.main_face.face_visibility == 1.0
    assert analysis.main_face.clipped_edges == []
    assert 0.0 <= analysis.main_face.jawline.jawline_score <= 100.0
    assert analysis.main_face.expression is not None

    secondary = analysis.faces[0]
    assert secondary.is_main_subject is False
    assert secondary.eyes_open is False
    assert secondary.eye_openness < 0.2


def test_face_visibility_detects_edge_clipping() -> None:
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    clipped_face = _make_face_landmarks(cx=0.02, cy=0.50, half_w=0.12, half_h=0.16)
    clipped_face[234] = _DummyLandmark(-0.10, 0.50, 0.0)
    clipped_face[33] = _DummyLandmark(-0.04, 0.45, 0.0)

    fake_result = _DummyResult(
        face_landmarks=[clipped_face],
        face_blendshapes=[[]],
        facial_transformation_matrixes=[np.eye(4, dtype=np.float64)],
    )
    analysis = _analyze_bgr_with_landmarker(frame, _FakeLandmarker(fake_result))  # type: ignore[arg-type]

    assert analysis.main_face is not None
    assert "left" in analysis.main_face.clipped_edges
    assert analysis.main_face.face_visibility < 1.0
