"""MediaPipe Pose analysis: 33 body keypoints and structured geometric helper metrics."""

from __future__ import annotations

import logging
import math
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from ._runtime import get_cached_thread_resource, load_bgr_for_inference, optimal_analysis_workers
from services.queue.job_queue import JobCancelledError

_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
_DEFAULT_POSE_MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task"

POSE_KEYPOINT_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

_LEFT_BODY_INDICES = [11, 13, 15, 23, 25, 27]
_RIGHT_BODY_INDICES = [12, 14, 16, 24, 26, 28]
_POSE_LOCK = threading.Lock()


@dataclass(frozen=True)
class PoseKeypoint:
    """Single MediaPipe Pose landmark (0..32) with normalized coords and visibility."""

    index: int
    name: str
    x: float
    y: float
    z: float
    visibility: float
    in_frame: bool


@dataclass(frozen=True)
class TorsoOrientation:
    """3D/2D orientation metrics for the upper torso."""

    yaw_estimate_deg: float
    shoulder_tilt_deg: float
    hip_tilt_deg: float
    orientation_label: str


@dataclass(frozen=True)
class ArmAngles:
    """Shoulder abduction/elevation and elbow joint bend angles in degrees."""

    left_shoulder_angle_deg: float | None
    right_shoulder_angle_deg: float | None
    left_elbow_angle_deg: float | None
    right_elbow_angle_deg: float | None
    left_elbow_bend_deg: float | None
    right_elbow_bend_deg: float | None


@dataclass(frozen=True)
class WristRelativePosition:
    """Position of a wrist relative to face, head, and chest landmarks."""

    side: str
    visible: bool
    zone: str
    near_face: bool
    near_head: bool
    near_chest: bool
    distance_to_face_ratio: float | None
    dx_from_chest_ratio: float | None
    dy_from_chest_ratio: float | None


@dataclass(frozen=True)
class BodyFraming:
    """How much of the person's body is visible inside the frame."""

    framing_type: str  # full_body | three_quarter | waist_up | chest_up | close_up
    body_coverage_ratio: float
    visible_regions: list[str]


@dataclass(frozen=True)
class BodyPoseMetrics:
    """Structured helper metrics derived from the 33 body keypoints."""

    shoulder_width_ratio: float
    shoulder_width_px: float
    torso_orientation: TorsoOrientation
    arm_angles: ArmAngles
    left_wrist: WristRelativePosition
    right_wrist: WristRelativePosition
    body_lean_angle_deg: float
    body_lean_direction: str
    left_side_visibility: float
    right_side_visibility: float
    dominant_side: str
    framing: BodyFraming


@dataclass(frozen=True)
class BodyPoseResult:
    """Per-frame structured body pose metadata stored alongside face metadata."""

    has_pose: bool
    keypoint_count: int
    keypoints: list[PoseKeypoint]
    metrics: BodyPoseMetrics | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize body pose analysis to a JSON-compatible dictionary."""
        return {
            "has_pose": self.has_pose,
            "keypoint_count": self.keypoint_count,
            "keypoints": [asdict(kp) for kp in self.keypoints],
            "metrics": asdict(self.metrics) if self.metrics is not None else None,
        }


def ensure_pose_landmarker_model(model_path: Path = _DEFAULT_POSE_MODEL_PATH) -> Path:
    """Ensure the MediaPipe pose_landmarker_full.task model exists locally."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_POSE_MODEL_URL, model_path)
    return model_path


def _create_pose_landmarker() -> vision.PoseLandmarker:
    model_path = ensure_pose_landmarker_model()
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _is_in_frame(x: float, y: float) -> bool:
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def _is_visible_kp(kp: PoseKeypoint, min_vis: float = 0.45) -> bool:
    return kp.visibility >= min_vis and kp.in_frame


def _angle_between_vectors_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float | None:
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-5 or n2 < 1e-5:
        return None
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return round(math.degrees(math.acos(cos_a)), 2)


def _line_tilt_deg(a: PoseKeypoint, b: PoseKeypoint, width: int, height: int) -> float:
    dx = (b.x - a.x) * width
    dy = (b.y - a.y) * height
    if math.hypot(dx, dy) < 1e-5:
        return 0.0
    # Adjust for standard horizontal left->right shoulder direction
    angle = math.degrees(math.atan2(dy, abs(dx) if dx != 0 else 1e-5))
    return round(angle, 2)


def _compute_wrist_position(
    side: str,
    wrist: PoseKeypoint,
    nose: PoseKeypoint,
    left_shoulder: PoseKeypoint,
    right_shoulder: PoseKeypoint,
    left_hip: PoseKeypoint,
    right_hip: PoseKeypoint,
    shoulder_width_px: float,
    width: int,
    height: int,
) -> WristRelativePosition:
    if not _is_visible_kp(wrist, 0.35):
        return WristRelativePosition(
            side=side,
            visible=False,
            zone="off_frame" if not wrist.in_frame else "occluded",
            near_face=False,
            near_head=False,
            near_chest=False,
            distance_to_face_ratio=None,
            dx_from_chest_ratio=None,
            dy_from_chest_ratio=None,
        )

    scale = max(12.0, shoulder_width_px)
    wx, wy = wrist.x * width, wrist.y * height
    nx, ny = nose.x * width, nose.y * height

    # Chest center sits slightly below midpoint of shoulders
    sh_cx = ((left_shoulder.x + right_shoulder.x) / 2.0) * width
    sh_cy = ((left_shoulder.y + right_shoulder.y) / 2.0) * height
    hip_cy = ((left_hip.y + right_hip.y) / 2.0) * height
    torso_h = max(scale * 0.8, hip_cy - sh_cy)
    chest_cy = sh_cy + 0.28 * torso_h

    face_dist_px = math.hypot(wx - nx, wy - ny)
    dist_face_ratio = round(face_dist_px / scale, 3)

    dx_chest = round((wx - sh_cx) / scale, 3)
    dy_chest = round((wy - chest_cy) / scale, 3)

    near_face = dist_face_ratio <= 0.72
    near_head = wy <= sh_cy and abs(wx - nx) <= 0.95 * scale
    near_chest = (
        abs(wx - sh_cx) <= 0.65 * scale
        and (sh_cy - 0.1 * scale) <= wy <= (sh_cy + 0.6 * torso_h)
    )

    if wy < ny - 0.35 * scale:
        zone = "above_head"
    elif near_face:
        zone = "near_face"
    elif near_head:
        zone = "near_head"
    elif near_chest:
        zone = "chest"
    elif wy <= hip_cy + 0.2 * scale:
        zone = "waist"
    else:
        zone = "lower_body"

    return WristRelativePosition(
        side=side,
        visible=True,
        zone=zone,
        near_face=near_face,
        near_head=near_head,
        near_chest=near_chest,
        distance_to_face_ratio=dist_face_ratio,
        dx_from_chest_ratio=dx_chest,
        dy_from_chest_ratio=dy_chest,
    )


def _compute_framing(keypoints: list[PoseKeypoint]) -> BodyFraming:
    head_vis = any(_is_visible_kp(keypoints[i]) for i in (0, 7, 8))
    shoulders_vis = any(_is_visible_kp(keypoints[i]) for i in (11, 12))
    arms_vis = any(_is_visible_kp(keypoints[i]) for i in (13, 14, 15, 16))
    hips_vis = any(_is_visible_kp(keypoints[i]) for i in (23, 24))
    knees_vis = any(_is_visible_kp(keypoints[i]) for i in (25, 26))
    ankles_vis = any(_is_visible_kp(keypoints[i]) for i in (27, 28, 31, 32))

    regions: list[str] = []
    if head_vis:
        regions.append("head")
    if shoulders_vis:
        regions.append("shoulders")
    if arms_vis:
        regions.append("arms")
    if hips_vis:
        regions.append("hips")
    if knees_vis:
        regions.append("knees")
    if ankles_vis:
        regions.append("ankles_feet")

    if hips_vis and knees_vis and ankles_vis:
        framing_type = "full_body"
    elif hips_vis and knees_vis:
        framing_type = "three_quarter"
    elif hips_vis:
        framing_type = "waist_up"
    elif shoulders_vis:
        framing_type = "chest_up"
    else:
        framing_type = "close_up"

    coverage_ratio = round(len(regions) / 6.0, 3)
    return BodyFraming(
        framing_type=framing_type,
        body_coverage_ratio=coverage_ratio,
        visible_regions=regions,
    )


def _compute_pose_metrics(
    keypoints: list[PoseKeypoint],
    world_landmarks: list[Any] | None,
    width: int,
    height: int,
) -> BodyPoseMetrics:
    nose = keypoints[0]
    l_sh, r_sh = keypoints[11], keypoints[12]
    l_el, r_el = keypoints[13], keypoints[14]
    l_wr, r_wr = keypoints[15], keypoints[16]
    l_hip, r_hip = keypoints[23], keypoints[24]

    sh_dx_px = (r_sh.x - l_sh.x) * width
    sh_dy_px = (r_sh.y - l_sh.y) * height
    shoulder_width_px = math.hypot(sh_dx_px, sh_dy_px)
    shoulder_width_ratio = round(shoulder_width_px / max(1.0, float(width)), 4)

    # Torso yaw from 3D world landmarks when available, else normalized Z difference
    if world_landmarks and len(world_landmarks) >= 25:
        wl, wr = world_landmarks[11], world_landmarks[12]
        dz = float(wl.z - wr.z)
        dx = max(1e-4, math.hypot(float(wr.x - wl.x), float(wr.y - wl.y)))
        yaw_deg = round(math.degrees(math.atan2(dz, dx)), 2)
    else:
        dz = l_sh.z - r_sh.z
        dx = max(1e-4, abs(r_sh.x - l_sh.x))
        yaw_deg = round(math.degrees(math.atan2(dz, dx)), 2)

    if abs(yaw_deg) < 16.0:
        orient_label = "front"
    elif yaw_deg >= 55.0:
        orient_label = "side_right"
    elif yaw_deg <= -55.0:
        orient_label = "side_left"
    elif yaw_deg > 0:
        orient_label = "angled_right"
    else:
        orient_label = "angled_left"

    torso_orientation = TorsoOrientation(
        yaw_estimate_deg=yaw_deg,
        shoulder_tilt_deg=_line_tilt_deg(l_sh, r_sh, width, height),
        hip_tilt_deg=_line_tilt_deg(l_hip, r_hip, width, height),
        orientation_label=orient_label,
    )

    def _px(kp: PoseKeypoint) -> tuple[float, float]:
        return (kp.x * width, kp.y * height)

    # Shoulder angle: upper arm vs torso-down vector (shoulder -> hip)
    l_sh_angle = (
        _angle_between_vectors_deg(
            (_px(l_el)[0] - _px(l_sh)[0], _px(l_el)[1] - _px(l_sh)[1]),
            (_px(l_hip)[0] - _px(l_sh)[0], _px(l_hip)[1] - _px(l_sh)[1]),
        )
        if _is_visible_kp(l_el, 0.35) and _is_visible_kp(l_sh, 0.35)
        else None
    )
    r_sh_angle = (
        _angle_between_vectors_deg(
            (_px(r_el)[0] - _px(r_sh)[0], _px(r_el)[1] - _px(r_sh)[1]),
            (_px(r_hip)[0] - _px(r_sh)[0], _px(r_hip)[1] - _px(r_sh)[1]),
        )
        if _is_visible_kp(r_el, 0.35) and _is_visible_kp(r_sh, 0.35)
        else None
    )

    # Elbow interior angle: (elbow -> shoulder) vs (elbow -> wrist)
    l_el_angle = (
        _angle_between_vectors_deg(
            (_px(l_sh)[0] - _px(l_el)[0], _px(l_sh)[1] - _px(l_el)[1]),
            (_px(l_wr)[0] - _px(l_el)[0], _px(l_wr)[1] - _px(l_el)[1]),
        )
        if _is_visible_kp(l_el, 0.35) and _is_visible_kp(l_wr, 0.35)
        else None
    )
    r_el_angle = (
        _angle_between_vectors_deg(
            (_px(r_sh)[0] - _px(r_el)[0], _px(r_sh)[1] - _px(r_el)[1]),
            (_px(r_wr)[0] - _px(r_el)[0], _px(r_wr)[1] - _px(r_el)[1]),
        )
        if _is_visible_kp(r_el, 0.35) and _is_visible_kp(r_wr, 0.35)
        else None
    )

    arm_angles = ArmAngles(
        left_shoulder_angle_deg=l_sh_angle,
        right_shoulder_angle_deg=r_sh_angle,
        left_elbow_angle_deg=l_el_angle,
        right_elbow_angle_deg=r_el_angle,
        left_elbow_bend_deg=round(180.0 - l_el_angle, 2) if l_el_angle is not None else None,
        right_elbow_bend_deg=round(180.0 - r_el_angle, 2) if r_el_angle is not None else None,
    )

    left_wrist = _compute_wrist_position(
        "left", l_wr, nose, l_sh, r_sh, l_hip, r_hip, shoulder_width_px, width, height
    )
    right_wrist = _compute_wrist_position(
        "right", r_wr, nose, l_sh, r_sh, l_hip, r_hip, shoulder_width_px, width, height
    )

    # Body lean: vector from mid-hip -> mid-shoulder compared to vertical up (0, -1)
    mid_sh_x = ((l_sh.x + r_sh.x) / 2.0) * width
    mid_sh_y = ((l_sh.y + r_sh.y) / 2.0) * height
    mid_hip_x = ((l_hip.x + r_hip.x) / 2.0) * width
    mid_hip_y = ((l_hip.y + r_hip.y) / 2.0) * height
    spine_dx = mid_sh_x - mid_hip_x
    spine_dy = mid_sh_y - mid_hip_y
    if math.hypot(spine_dx, spine_dy) < 1e-4:
        lean_deg = 0.0
    else:
        lean_deg = round(math.degrees(math.atan2(spine_dx, -spine_dy)), 2)

    if abs(lean_deg) < 6.0:
        lean_dir = "upright"
    elif lean_deg > 0:
        lean_dir = "leaning_right"
    else:
        lean_dir = "leaning_left"

    left_vis = round(
        float(
            np.mean(
                [keypoints[i].visibility if keypoints[i].in_frame else 0.0 for i in _LEFT_BODY_INDICES]
            )
        ),
        3,
    )
    right_vis = round(
        float(
            np.mean(
                [keypoints[i].visibility if keypoints[i].in_frame else 0.0 for i in _RIGHT_BODY_INDICES]
            )
        ),
        3,
    )
    if abs(left_vis - right_vis) < 0.12:
        dominant_side = "balanced"
    elif left_vis > right_vis:
        dominant_side = "left"
    else:
        dominant_side = "right"

    framing = _compute_framing(keypoints)

    return BodyPoseMetrics(
        shoulder_width_ratio=shoulder_width_ratio,
        shoulder_width_px=round(shoulder_width_px, 2),
        torso_orientation=torso_orientation,
        arm_angles=arm_angles,
        left_wrist=left_wrist,
        right_wrist=right_wrist,
        body_lean_angle_deg=lean_deg,
        body_lean_direction=lean_dir,
        left_side_visibility=left_vis,
        right_side_visibility=right_vis,
        dominant_side=dominant_side,
        framing=framing,
    )


def _analyze_bgr_with_pose_landmarker(
    bgr: np.ndarray,
    landmarker: vision.PoseLandmarker,
) -> BodyPoseResult:
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect(mp_image)
    pose_lists = result.pose_landmarks or []
    if not pose_lists:
        return BodyPoseResult(
            has_pose=False,
            keypoint_count=0,
            keypoints=[],
            metrics=None,
        )

    raw_kps = pose_lists[0][: len(POSE_KEYPOINT_NAMES)]
    world_kps = (
        result.pose_world_landmarks[0]
        if result.pose_world_landmarks
        else None
    )

    keypoints: list[PoseKeypoint] = []
    for idx, lm in enumerate(raw_kps):
        name = POSE_KEYPOINT_NAMES[idx] if idx < len(POSE_KEYPOINT_NAMES) else f"kp_{idx}"
        x = float(lm.x)
        y = float(lm.y)
        vis = float(getattr(lm, "visibility", 1.0) or 0.0)
        keypoints.append(
            PoseKeypoint(
                index=idx,
                name=name,
                x=round(x, 5),
                y=round(y, 5),
                z=round(float(lm.z), 5),
                visibility=round(min(1.0, max(0.0, vis)), 4),
                in_frame=_is_in_frame(x, y),
            )
        )

    metrics = _compute_pose_metrics(keypoints, world_kps, width, height)
    return BodyPoseResult(
        has_pose=True,
        keypoint_count=len(keypoints),
        keypoints=keypoints,
        metrics=metrics,
    )


def analyze_frame_pose(image_path: Path) -> BodyPoseResult:
    """Detect 33 body keypoints and compute structured pose helper metrics for one frame."""
    bgr = load_bgr_for_inference(image_path)
    landmarker = get_cached_thread_resource(("pose_landmarker",), _create_pose_landmarker)
    return _analyze_bgr_with_pose_landmarker(bgr, landmarker)


def analyze_frames_poses(
    frame_items: list[tuple[str, Path]],
    on_progress: Callable[[int, int], None] | None = None,
    preloaded_bgrs: dict[str, np.ndarray] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, BodyPoseResult]:
    """Run cached MediaPipe Pose in parallel across worker threads."""
    results: dict[str, BodyPoseResult] = {}
    total = len(frame_items)
    if total == 0:
        return results

    progress_lock = threading.Lock()
    done_counter = 0
    bgr_cache = preloaded_bgrs or {}

    def _process_one(item: tuple[str, Path]) -> tuple[str, BodyPoseResult]:
        nonlocal done_counter
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Cancelled during pose analysis.")
        fid, img_path = item
        try:
            bgr = bgr_cache.get(fid)
            if bgr is None:
                bgr = load_bgr_for_inference(img_path, max_dim=1080)
            landmarker = get_cached_thread_resource(("pose_landmarker",), _create_pose_landmarker)
            res = _analyze_bgr_with_pose_landmarker(bgr, landmarker)
        except JobCancelledError:
            raise
        except Exception as exc:
            logging.getLogger("fravi.pipeline").warning(
                "body_pose fallback on frame=%s: %s", fid, exc
            )
            res = BodyPoseResult(has_pose=False, keypoint_count=0, keypoints=[], metrics=None)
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
