"""MediaPipe Face Mesh analysis: 468 landmarks, head pose, eye openness, visibility, and main subject."""

from __future__ import annotations

import logging
import math
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import mediapipe as mp
import numpy as np
from .expression import ExpressionAnalysis, ExpressionSignals, analyze_face_expression
from ._runtime import get_cached_thread_resource, load_bgr_for_inference, optimal_analysis_workers
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from services.queue.job_queue import JobCancelledError
from services.scoring.jawline import JawlineAnalysis, JawlineMetrics, score_frame_jawline

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
_LANDMARK_COUNT = 468

# Canonical MediaPipe Face Mesh eye landmark indices
_LEFT_EYE_HORIZ = (33, 133)
_LEFT_EYE_VERT = ((159, 145), (158, 153))
_RIGHT_EYE_HORIZ = (362, 263)
_RIGHT_EYE_VERT = ((386, 374), (385, 380))

# Canonical 6-point 3D head model for PnP fallback if transformation matrix is absent
_PNP_INDICES = [1, 152, 33, 263, 61, 291]
_PNP_3D_MODEL = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip
        [0.0, -330.0, -65.0],     # Chin
        [-225.0, 170.0, -135.0],  # Left eye outer corner
        [225.0, 170.0, -135.0],   # Right eye outer corner
        [-150.0, -150.0, -125.0], # Left mouth corner
        [150.0, -150.0, -125.0],  # Right mouth corner
    ],
    dtype=np.float64,
)

_LANDMARKER_LOCK = threading.Lock()


@dataclass(frozen=True)
class HeadPose:
    """Euler angles in degrees for head orientation."""

    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True)
class FaceBoundingBox:
    """Normalized [0..1] and pixel bounding box for a detected face."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    width_ratio: float
    height_ratio: float
    area_ratio: float
    center_x: float
    center_y: float
    pixel_x: int
    pixel_y: int
    pixel_width: int
    pixel_height: int


@dataclass(frozen=True)
class DetectedFace:
    """Per-face measurements extracted from MediaPipe Face Mesh."""

    face_index: int
    is_main_subject: bool
    subject_score: float
    landmark_count: int
    landmarks_468: list[list[float]]
    head_pose: HeadPose
    eye_openness: float
    left_eye_openness: float
    right_eye_openness: float
    eyes_open: bool
    face_size_ratio: float
    face_size_pct: float
    face_visibility: float
    clipped_edges: list[str]
    bounding_box: FaceBoundingBox
    expression: ExpressionAnalysis
    jawline: JawlineAnalysis


@dataclass(frozen=True)
class FaceAnalysisResult:
    """Per-frame face analysis metadata stored on each frame object."""

    has_face: bool
    face_count: int
    eligible_for_body_pose: bool
    main_subject_index: int | None
    main_face: DetectedFace | None
    faces: list[DetectedFace]

    def to_dict(self) -> dict[str, Any]:
        """Serialize face analysis metadata to a JSON-compatible dictionary."""
        return {
            "has_face": self.has_face,
            "face_count": self.face_count,
            "eligible_for_body_pose": self.eligible_for_body_pose,
            "main_subject_index": self.main_subject_index,
            "main_face": asdict(self.main_face) if self.main_face is not None else None,
            "faces": [asdict(face) for face in self.faces],
        }


def ensure_face_landmarker_model(model_path: Path = _DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe face_landmarker.task model exists locally."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_MODEL_URL, model_path)
    return model_path


def _create_landmarker(max_faces: int = 5) -> vision.FaceLandmarker:
    model_path = ensure_face_landmarker_model()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=max_faces,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def _dist_2d(lm_a: Any, lm_b: Any, width: int, height: int) -> float:
    return math.hypot((lm_a.x - lm_b.x) * width, (lm_a.y - lm_b.y) * height)


def _compute_eye_ear(
    landmarks: list[Any],
    horiz: tuple[int, int],
    verts: tuple[tuple[int, int], tuple[int, int]],
    width: int,
    height: int,
) -> float:
    horiz_dist = _dist_2d(landmarks[horiz[0]], landmarks[horiz[1]], width, height)
    if horiz_dist <= 1e-6:
        return 0.0
    v1 = _dist_2d(landmarks[verts[0][0]], landmarks[verts[0][1]], width, height)
    v2 = _dist_2d(landmarks[verts[1][0]], landmarks[verts[1][1]], width, height)
    return (v1 + v2) / (2.0 * horiz_dist)


def _compute_eye_openness(
    landmarks: list[Any],
    blendshapes: list[Any] | None,
    width: int,
    height: int,
) -> tuple[float, float, float, bool]:
    left_ear = _compute_eye_ear(landmarks, _LEFT_EYE_HORIZ, _LEFT_EYE_VERT, width, height)
    right_ear = _compute_eye_ear(landmarks, _RIGHT_EYE_HORIZ, _RIGHT_EYE_VERT, width, height)

    # Typical open human EAR is ~0.26 - 0.36; closed is <= 0.14.
    left_geom = min(1.0, max(0.0, (left_ear - 0.12) / 0.19))
    right_geom = min(1.0, max(0.0, (right_ear - 0.12) / 0.19))

    if blendshapes:
        bs_map = {cat.category_name: float(cat.score) for cat in blendshapes}
        if "eyeBlinkLeft" in bs_map and "eyeBlinkRight" in bs_map:
            left_bs = 1.0 - min(1.0, max(0.0, bs_map["eyeBlinkLeft"]))
            right_bs = 1.0 - min(1.0, max(0.0, bs_map["eyeBlinkRight"]))
            left_open = 0.65 * left_bs + 0.35 * left_geom
            right_open = 0.65 * right_bs + 0.35 * right_geom
        else:
            left_open, right_open = left_geom, right_geom
    else:
        left_open, right_open = left_geom, right_geom

    avg_open = (left_open + right_open) / 2.0
    return (
        round(avg_open, 4),
        round(left_open, 4),
        round(right_open, 4),
        avg_open >= 0.35,
    )


def _rotation_matrix_to_euler_deg(rmat: np.ndarray) -> HeadPose:
    """Convert a 3x3 face-to-camera rotation matrix to (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(float(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0]))
    singular = sy < 1e-6

    if not singular:
        pitch_rad = math.atan2(float(rmat[2, 1]), float(rmat[2, 2]))
        yaw_rad = math.atan2(float(-rmat[2, 0]), sy)
        roll_rad = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
    else:
        pitch_rad = math.atan2(float(-rmat[1, 2]), float(rmat[1, 1]))
        yaw_rad = math.atan2(float(-rmat[2, 0]), sy)
        roll_rad = 0.0

    return HeadPose(
        yaw=round(math.degrees(yaw_rad), 2),
        pitch=round(math.degrees(pitch_rad), 2),
        roll=round(math.degrees(roll_rad), 2),
    )


def _compute_head_pose(
    landmarks: list[Any],
    transform_matrix: np.ndarray | None,
    width: int,
    height: int,
) -> HeadPose:
    if transform_matrix is not None and transform_matrix.shape == (4, 4):
        rmat = transform_matrix[:3, :3].astype(np.float64)
        return _rotation_matrix_to_euler_deg(rmat)

    # Geometric solvePnP fallback
    image_points = np.array(
        [[landmarks[idx].x * width, landmarks[idx].y * height] for idx in _PNP_INDICES],
        dtype=np.float64,
    )
    focal_length = float(max(width, height))
    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rot_vec, _ = cv2.solvePnP(
        _PNP_3D_MODEL,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

    rmat, _ = cv2.Rodrigues(rot_vec)
    return _rotation_matrix_to_euler_deg(rmat)


def _compute_bbox_and_visibility(
    landmarks_468: list[Any],
    head_pose: HeadPose,
    width: int,
    height: int,
) -> tuple[FaceBoundingBox, float, list[str]]:
    xs = [float(lm.x) for lm in landmarks_468]
    ys = [float(lm.y) for lm in landmarks_468]

    raw_min_x, raw_max_x = min(xs), max(xs)
    raw_min_y, raw_max_y = min(ys), max(ys)

    clipped_edges: list[str] = []
    if raw_min_x < 0.01:
        clipped_edges.append("left")
    if raw_max_x > 0.99:
        clipped_edges.append("right")
    if raw_min_y < 0.01:
        clipped_edges.append("top")
    if raw_max_y > 0.99:
        clipped_edges.append("bottom")

    x_min = min(1.0, max(0.0, raw_min_x))
    x_max = min(1.0, max(0.0, raw_max_x))
    y_min = min(1.0, max(0.0, raw_min_y))
    y_max = min(1.0, max(0.0, raw_max_y))

    width_ratio = max(0.0, x_max - x_min)
    height_ratio = max(0.0, y_max - y_min)
    area_ratio = width_ratio * height_ratio

    in_bounds = sum(1 for x, y in zip(xs, ys) if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
    in_bounds_ratio = in_bounds / max(1, len(landmarks_468))

    # Mildly penalize visibility under extreme profile yaw where half the face is occluded.
    yaw_abs = abs(head_pose.yaw)
    yaw_factor = 1.0 if yaw_abs <= 45.0 else max(0.4, 1.0 - (yaw_abs - 45.0) / 75.0)
    visibility = round(min(1.0, max(0.0, in_bounds_ratio * yaw_factor)), 4)

    bbox = FaceBoundingBox(
        x_min=round(x_min, 5),
        y_min=round(y_min, 5),
        x_max=round(x_max, 5),
        y_max=round(y_max, 5),
        width_ratio=round(width_ratio, 5),
        height_ratio=round(height_ratio, 5),
        area_ratio=round(area_ratio, 5),
        center_x=round((x_min + x_max) / 2.0, 5),
        center_y=round((y_min + y_max) / 2.0, 5),
        pixel_x=int(round(x_min * width)),
        pixel_y=int(round(y_min * height)),
        pixel_width=int(round(width_ratio * width)),
        pixel_height=int(round(height_ratio * height)),
    )
    return bbox, visibility, clipped_edges


def _analyze_bgr_with_landmarker(
    bgr: np.ndarray,
    landmarker: vision.FaceLandmarker,
) -> FaceAnalysisResult:
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect(mp_image)
    detected_lists = result.face_landmarks or []

    if not detected_lists:
        return FaceAnalysisResult(
            has_face=False,
            face_count=0,
            eligible_for_body_pose=True,
            main_subject_index=None,
            main_face=None,
            faces=[],
        )

    blendshapes_all = result.face_blendshapes or []
    matrices_all = result.facial_transformation_matrixes or []

    preliminary: list[dict[str, Any]] = []
    for idx, full_landmarks in enumerate(detected_lists):
        landmarks_468 = full_landmarks[:_LANDMARK_COUNT]
        blendshapes = blendshapes_all[idx] if idx < len(blendshapes_all) else None
        matrix = matrices_all[idx] if idx < len(matrices_all) else None

        head_pose = _compute_head_pose(landmarks_468, matrix, width, height)
        eye_openness, left_open, right_open, eyes_open = _compute_eye_openness(
            landmarks_468, blendshapes, width, height
        )
        bbox, visibility, clipped_edges = _compute_bbox_and_visibility(
            landmarks_468, head_pose, width, height
        )

        serialized_landmarks = [
            [round(float(lm.x), 5), round(float(lm.y), 5), round(float(lm.z), 5)]
            for lm in landmarks_468
        ]
        bs_map = (
            {cat.category_name: float(cat.score) for cat in blendshapes}
            if blendshapes
            else None
        )
        expression = analyze_face_expression(
            landmarks_468=serialized_landmarks,
            eye_openness=eye_openness,
            left_eye_openness=left_open,
            right_eye_openness=right_open,
            yaw=head_pose.yaw,
            pitch=head_pose.pitch,
            roll=head_pose.roll,
            face_visibility=visibility,
            blendshapes=bs_map,
        )
        jawline = score_frame_jawline(
            bgr=bgr,
            landmarks_468=serialized_landmarks,
            yaw=head_pose.yaw,
            pitch=head_pose.pitch,
            roll=head_pose.roll,
            face_visibility=visibility,
        )

        preliminary.append(
            {
                "face_index": idx,
                "landmarks_468": serialized_landmarks,
                "head_pose": head_pose,
                "eye_openness": eye_openness,
                "left_eye_openness": left_open,
                "right_eye_openness": right_open,
                "eyes_open": eyes_open,
                "bbox": bbox,
                "visibility": visibility,
                "clipped_edges": clipped_edges,
                "expression": expression,
                "jawline": jawline,
            }
        )

    max_area = max((item["bbox"].area_ratio for item in preliminary), default=1e-6)
    max_area = max(max_area, 1e-6)

    for item in preliminary:
        bbox: FaceBoundingBox = item["bbox"]
        relative_size = bbox.area_ratio / max_area
        center_dist = math.hypot(bbox.center_x - 0.5, bbox.center_y - 0.5)
        centering_score = max(0.0, 1.0 - (center_dist / 0.70710678))
        item["subject_score"] = round(0.65 * relative_size + 0.35 * centering_score, 4)

    main_item = max(preliminary, key=lambda item: item["subject_score"])
    main_idx = int(main_item["face_index"])

    faces: list[DetectedFace] = []
    main_face: DetectedFace | None = None
    for item in preliminary:
        is_main = int(item["face_index"]) == main_idx
        bbox = item["bbox"]
        face_obj = DetectedFace(
            face_index=int(item["face_index"]),
            is_main_subject=is_main,
            subject_score=float(item["subject_score"]),
            landmark_count=len(item["landmarks_468"]),
            landmarks_468=item["landmarks_468"],
            head_pose=item["head_pose"],
            eye_openness=float(item["eye_openness"]),
            left_eye_openness=float(item["left_eye_openness"]),
            right_eye_openness=float(item["right_eye_openness"]),
            eyes_open=bool(item["eyes_open"]),
            face_size_ratio=bbox.area_ratio,
            face_size_pct=round(bbox.area_ratio * 100.0, 2),
            face_visibility=float(item["visibility"]),
            clipped_edges=item["clipped_edges"],
            bounding_box=bbox,
            expression=item["expression"],
            jawline=item["jawline"],
        )
        faces.append(face_obj)
        if is_main:
            main_face = face_obj

    return FaceAnalysisResult(
        has_face=True,
        face_count=len(faces),
        eligible_for_body_pose=True,
        main_subject_index=main_idx,
        main_face=main_face,
        faces=faces,
    )


def analyze_frame_faces(image_path: Path, max_faces: int = 5) -> FaceAnalysisResult:
    """Detect faces and extract 468 landmarks, pose, eye openness, size, and visibility."""
    bgr = load_bgr_for_inference(image_path)
    landmarker = get_cached_thread_resource(
        ("face_landmarker", max_faces),
        lambda: _create_landmarker(max_faces=max_faces),
    )
    return _analyze_bgr_with_landmarker(bgr, landmarker)


def _analyze_bgr_lightweight_haar(bgr: np.ndarray) -> FaceAnalysisResult:
    """Fast, ~2MB RAM OpenCV Haar face+eye detector for low-memory hosts."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = get_cached_thread_resource(
        ("haar_face",),
        lambda: cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        ),
    )
    eye_cascade = get_cached_thread_resource(
        ("haar_eye",),
        lambda: cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml"),
    )
    rects = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(36, 36))
    if len(rects) == 0:
        return FaceAnalysisResult(
            has_face=False,
            face_count=0,
            eligible_for_body_pose=True,
            main_subject_index=None,
            main_face=None,
            faces=[],
        )

    faces: list[DetectedFace] = []
    best_idx = 0
    best_area = -1.0
    for idx, (fx, fy, fw, fh) in enumerate(rects):
        area_ratio = float(fw * fh) / float(max(1, w * h))
        if area_ratio > best_area:
            best_area = area_ratio
            best_idx = idx
        roi_gray = gray[fy : fy + max(1, fh // 2), fx : fx + fw]
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12))
        eyes_open = len(eyes) > 0 or area_ratio < 0.03
        eye_val = 0.82 if eyes_open else 0.35
        bbox = FaceBoundingBox(
            x_min=round(fx / max(1, w), 4),
            y_min=round(fy / max(1, h), 4),
            x_max=round((fx + fw) / max(1, w), 4),
            y_max=round((fy + fh) / max(1, h), 4),
            width_ratio=round(fw / max(1, w), 4),
            height_ratio=round(fh / max(1, h), 4),
            area_ratio=round(area_ratio, 4),
            center_x=round((fx + fw / 2.0) / max(1, w), 4),
            center_y=round((fy + fh / 2.0) / max(1, h), 4),
            pixel_x=int(fx),
            pixel_y=int(fy),
            pixel_width=int(fw),
            pixel_height=int(fh),
        )
        expr = ExpressionAnalysis(
            primary_expression="smiling" if eyes_open else "eyes closed/blink",
            tags=["smiling"] if eyes_open else ["eyes closed/blink"],
            expression_appeal_score=74.0 if eyes_open else 48.0,
            is_blink=not eyes_open,
            is_mid_speech=False,
            signals=ExpressionSignals(0.5, 0.0, 0.1, 0.0, 0.2, 0.1, eye_val),
        )
        jaw = JawlineAnalysis(
            jawline_score=64.0,
            angle_note="clear face framing",
            metrics=JawlineMetrics(64.0, 64.0, 75.0, 64.0, 64.0, 70.0, 64.0, 120.0, 20.0),
        )
        faces.append(
            DetectedFace(
                face_index=idx,
                is_main_subject=False,
                subject_score=round(min(100.0, 55.0 + area_ratio * 200.0), 2),
                landmark_count=0,
                landmarks_468=[],
                head_pose=HeadPose(0.0, 0.0, 0.0),
                eye_openness=eye_val,
                left_eye_openness=eye_val,
                right_eye_openness=eye_val,
                eyes_open=eyes_open,
                face_size_ratio=bbox.area_ratio,
                face_size_pct=round(bbox.area_ratio * 100.0, 2),
                face_visibility=1.0,
                clipped_edges=[],
                bounding_box=bbox,
                expression=expr,
                jawline=jaw,
            )
        )

    final_faces = [
        DetectedFace(
            **{**f.__dict__, "is_main_subject": (i == best_idx)}
        )
        for i, f in enumerate(faces)
    ]
    return FaceAnalysisResult(
        has_face=True,
        face_count=len(final_faces),
        eligible_for_body_pose=True,
        main_subject_index=best_idx,
        main_face=final_faces[best_idx],
        faces=final_faces,
    )


def analyze_frames_faces(
    frame_items: list[tuple[str, Path]],
    max_faces: int = 5,
    on_progress: Callable[[int, int], None] | None = None,
    preloaded_bgrs: dict[str, np.ndarray] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, FaceAnalysisResult]:
    """Run cached MediaPipe Face Mesh in parallel across worker threads."""
    results: dict[str, FaceAnalysisResult] = {}
    total = len(frame_items)
    if total == 0:
        return results

    progress_lock = threading.Lock()
    done_counter = 0
    bgr_cache = preloaded_bgrs or {}

    def _process_one(item: tuple[str, Path]) -> tuple[str, FaceAnalysisResult]:
        nonlocal done_counter
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Cancelled during face analysis.")
        fid, img_path = item
        try:
            bgr = bgr_cache.get(fid)
            if bgr is None:
                bgr = load_bgr_for_inference(img_path, max_dim=1080)
            if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1":
                res = _analyze_bgr_lightweight_haar(bgr)
            else:
                landmarker = get_cached_thread_resource(
                    ("face_landmarker", max_faces),
                    lambda: _create_landmarker(max_faces=max_faces),
                )
                res = _analyze_bgr_with_landmarker(bgr, landmarker)
        except JobCancelledError:
            raise
        except Exception as exc:
            logging.getLogger("fravi.pipeline").warning(
                "face_mesh fallback on frame=%s: %s", fid, exc
            )
            res = FaceAnalysisResult(
                has_face=False,
                face_count=0,
                eligible_for_body_pose=True,
                main_subject_index=None,
                main_face=None,
                faces=[],
            )
        if on_progress:
            with progress_lock:
                done_counter += 1
                current_done = done_counter
            on_progress(current_done, total)
        return fid, res

    if total <= 2:
        for item in frame_items:
            fid, res = _process_one(item)
            results[fid] = res
        return results

    workers = optimal_analysis_workers(cap=6)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fid, res in pool.map(_process_one, frame_items):
            results[fid] = res

    return results
