"""MediaPipe Hands detection and extensible rule-based hand/arm gesture classifiers."""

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
from .body_pose import BodyPoseResult, PoseKeypoint
from .face_mesh import FaceAnalysisResult
from services.queue.job_queue import JobCancelledError

_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_DEFAULT_HAND_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
_HAND_LOCK = threading.Lock()

HAND_LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_finger_mcp",
    "index_finger_pip",
    "index_finger_dip",
    "index_finger_tip",
    "middle_finger_mcp",
    "middle_finger_pip",
    "middle_finger_dip",
    "middle_finger_tip",
    "ring_finger_mcp",
    "ring_finger_pip",
    "ring_finger_dip",
    "ring_finger_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

GESTURE_FILTER_LABELS: dict[str, str] = {
    "hand_on_face_chin": "hand on chin, main character",
    "hand_in_hair": "hand in hair, effortless",
    "peace_sign": "peace sign ✌️",
    "heart_hands": "heart hands 🫶",
    "crossed_arms": "arms crossed, don't talk to me",
    "hand_in_pocket": "hand in pocket, unbothered",
    "hand_on_neck": "hand on neck, soft launch",
    "fingers_on_lips": "fingers on lips, quiet luxury",
    "thumbs_up": "thumbs up, good vibes 👍",
    "finger_gun": "finger gun 👉",
    "shush_gesture": "shush gesture 🤫",
    "adjusting_glasses": "adjusting glasses 🕶️",
    "adjusting_hat": "adjusting the hat 🧢",
    "adjusting_collar": "fixing the collar ✨",
    "covering_half_face": "half-face mystery",
}


@dataclass(frozen=True)
class HandLandmarkPoint:
    """Single MediaPipe Hand landmark (0..20) in normalized coordinates."""

    index: int
    name: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class FingerStates:
    """Boolean extension states and key geometry metrics for one hand."""

    thumb_extended: bool
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool
    thumb_index_pinch_ratio: float
    index_middle_spread_ratio: float
    palm_size: float


@dataclass(frozen=True)
class DetectedHand:
    """Structured 21-landmark hand detection with finger states and bounding box."""

    hand_index: int
    handedness: str
    confidence: float
    landmark_count: int
    landmarks_21: list[HandLandmarkPoint]
    finger_states: FingerStates
    center_x: float
    center_y: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True)
class GesturePrediction:
    """Single rule-based hand/arm gesture classification with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class HandGestureAnalysisResult:
    """Per-frame MediaPipe Hands detections and classified gesture tags."""

    has_hands: bool
    hand_count: int
    hands: list[DetectedHand]
    gestures: list[GesturePrediction]
    gesture_keys: list[str]
    gesture_labels: list[str]
    top_gesture: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize hand & gesture analysis to a JSON-compatible dictionary."""
        return {
            "has_hands": self.has_hands,
            "hand_count": self.hand_count,
            "hands": [asdict(hand) for hand in self.hands],
            "gestures": [asdict(g) for g in self.gestures],
            "gesture_keys": self.gesture_keys,
            "gesture_labels": self.gesture_labels,
            "top_gesture": self.top_gesture,
        }


@dataclass(frozen=True)
class GestureContext:
    """Unified context passed to every gesture rule for clean extensibility."""

    hands: list[DetectedHand]
    face_analysis: FaceAnalysisResult | None
    body_pose: BodyPoseResult | None


@dataclass(frozen=True)
class GestureRule:
    """Declarative gesture rule entry in the registry."""

    key: str
    label: str
    evaluator: Callable[[GestureContext], tuple[float, str] | None]


def ensure_hand_landmarker_model(model_path: Path = _DEFAULT_HAND_MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model exists locally."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_HAND_MODEL_URL, model_path)
    return model_path


def _create_hand_landmarker(max_hands: int = 2) -> vision.HandLandmarker:
    model_path = ensure_hand_landmarker_model()
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=max_hands,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    return vision.HandLandmarker.create_from_options(options)


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _kp_dist(a: HandLandmarkPoint, b: HandLandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _compute_finger_states(lms: list[HandLandmarkPoint]) -> FingerStates:
    wrist = lms[0]
    palm_size = max(1e-4, _kp_dist(wrist, lms[9]))

    def _is_finger_extended(mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
        d_tip = _kp_dist(wrist, lms[tip_idx])
        d_pip = _kp_dist(wrist, lms[pip_idx])
        d_mcp = _kp_dist(wrist, lms[mcp_idx])
        return d_tip > d_pip * 1.12 and d_tip > d_mcp * 1.35

    # Thumb extension compares tip distance from pinky MCP & index MCP against IP joint
    d_thumb_pinky = _kp_dist(lms[4], lms[17])
    d_ip_pinky = _kp_dist(lms[3], lms[17])
    d_thumb_index_mcp = _kp_dist(lms[4], lms[5])
    thumb_extended = d_thumb_pinky > d_ip_pinky * 1.12 and d_thumb_index_mcp > palm_size * 0.42

    index_ext = _is_finger_extended(5, 6, 8)
    middle_ext = _is_finger_extended(9, 10, 12)
    ring_ext = _is_finger_extended(13, 14, 16)
    pinky_ext = _is_finger_extended(17, 18, 20)

    pinch_ratio = round(_kp_dist(lms[4], lms[8]) / palm_size, 3)
    spread_ratio = round(_kp_dist(lms[8], lms[12]) / palm_size, 3)

    return FingerStates(
        thumb_extended=thumb_extended,
        index_extended=index_ext,
        middle_extended=middle_ext,
        ring_extended=ring_ext,
        pinky_extended=pinky_ext,
        thumb_index_pinch_ratio=pinch_ratio,
        index_middle_spread_ratio=spread_ratio,
        palm_size=round(palm_size, 5),
    )


def _rect_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


# ---------------------------------------------------------------------------
# Rule-based gesture evaluators (each returns (confidence, reason) or None)
# ---------------------------------------------------------------------------


def _rule_peace_sign(ctx: GestureContext) -> tuple[float, str] | None:
    for hand in ctx.hands:
        fs = hand.finger_states
        if (
            fs.index_extended
            and fs.middle_extended
            and not fs.ring_extended
            and not fs.pinky_extended
            and fs.index_middle_spread_ratio >= 0.24
        ):
            conf = min(0.97, 0.72 + min(0.24, (fs.index_middle_spread_ratio - 0.24) * 0.6))
            return round(conf, 3), f"{hand.handedness} hand index+middle V sign"
    return None


def _rule_thumbs_up(ctx: GestureContext) -> tuple[float, str] | None:
    for hand in ctx.hands:
        fs = hand.finger_states
        lms = hand.landmarks_21
        upward = (lms[2].y - lms[4].y) >= fs.palm_size * 0.28
        if (
            fs.thumb_extended
            and upward
            and not fs.index_extended
            and not fs.middle_extended
            and not fs.ring_extended
            and not fs.pinky_extended
        ):
            return 0.91, f"{hand.handedness} hand thumb raised upward"
    return None


def _rule_finger_gun(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    for hand in ctx.hands:
        fs = hand.finger_states
        if (
            fs.thumb_extended
            and fs.index_extended
            and not fs.middle_extended
            and not fs.ring_extended
            and not fs.pinky_extended
            and fs.thumb_index_pinch_ratio >= 0.55
        ):
            # Avoid confusing a vertical shush finger directly over lips
            if main_face is not None:
                lips = (
                    (main_face.landmarks_468[61][0] + main_face.landmarks_468[291][0]) / 2.0,
                    (main_face.landmarks_468[13][1] + main_face.landmarks_468[14][1]) / 2.0,
                )
                tip = (hand.landmarks_21[8].x, hand.landmarks_21[8].y)
                if _dist2(tip, lips) <= main_face.bounding_box.height_ratio * 0.26:
                    continue
            conf = min(0.94, 0.72 + min(0.20, (fs.thumb_index_pinch_ratio - 0.55) * 0.4))
            return round(conf, 3), f"{hand.handedness} hand thumb+index L shape"
    return None


def _rule_heart_hands(ctx: GestureContext) -> tuple[float, str] | None:
    if len(ctx.hands) < 2:
        return None
    h1, h2 = ctx.hands[0], ctx.hands[1]
    scale = max(1e-4, (h1.finger_states.palm_size + h2.finger_states.palm_size) / 2.0)

    thumb_gap = _kp_dist(h1.landmarks_21[4], h2.landmarks_21[4]) / scale
    index_gap = _kp_dist(h1.landmarks_21[8], h2.landmarks_21[8]) / scale
    wrist_gap = _kp_dist(h1.landmarks_21[0], h2.landmarks_21[0]) / scale

    if thumb_gap <= 0.70 and index_gap <= 0.70 and wrist_gap >= max(thumb_gap, index_gap) * 1.15:
        closeness = 1.0 - max(thumb_gap, index_gap) / 0.70
        return round(min(0.96, 0.68 + 0.28 * closeness), 3), "two hands forming heart arch"
    return None


def _rule_crossed_arms(ctx: GestureContext) -> tuple[float, str] | None:
    pose = ctx.body_pose
    if not (pose and pose.has_pose and pose.metrics and len(pose.keypoints) >= 25):
        return None

    kps = pose.keypoints
    l_sh, r_sh = kps[11], kps[12]
    l_wr, r_wr = kps[15], kps[16]
    if min(l_sh.visibility, r_sh.visibility, l_wr.visibility, r_wr.visibility) < 0.40:
        return None
    if not (l_wr.in_frame and r_wr.in_frame):
        return None

    # Wrists cross over relative to shoulder left->right ordering
    crossed_x = (l_wr.x - r_wr.x) * (l_sh.x - r_sh.x) < 0
    l_bend = pose.metrics.arm_angles.left_elbow_bend_deg or 0.0
    r_bend = pose.metrics.arm_angles.right_elbow_bend_deg or 0.0
    sh_y = (l_sh.y + r_sh.y) / 2.0
    hip_y = (kps[23].y + kps[24].y) / 2.0
    wr_y = (l_wr.y + r_wr.y) / 2.0
    at_chest_height = sh_y <= wr_y <= hip_y

    if crossed_x and l_bend >= 50.0 and r_bend >= 50.0 and at_chest_height:
        conf = min(0.95, 0.70 + min(0.25, (min(l_bend, r_bend) - 50.0) / 140.0))
        return round(conf, 3), "wrists crossed over torso with bent elbows"
    return None


def _rule_hand_in_pocket(ctx: GestureContext) -> tuple[float, str] | None:
    pose = ctx.body_pose
    if not (pose and pose.has_pose and pose.metrics and len(pose.keypoints) >= 25):
        return None

    kps = pose.keypoints
    sh_w = max(0.05, abs(kps[12].x - kps[11].x))
    best_conf = 0.0
    best_side = ""

    for side, wr_idx, hip_idx, bend in [
        ("left", 15, 23, pose.metrics.arm_angles.left_elbow_bend_deg or 0.0),
        ("right", 16, 24, pose.metrics.arm_angles.right_elbow_bend_deg or 0.0),
    ]:
        wr, hip = kps[wr_idx], kps[hip_idx]
        if min(wr.visibility, hip.visibility) < 0.40 or not hip.in_frame:
            continue
        dist_hip = math.hypot(wr.x - hip.x, wr.y - hip.y) / sh_w
        if dist_hip <= 0.60 and bend >= 20.0:
            # Check if fingers are absent/occluded near the wrist (tucked into pocket)
            hand_visible_near_wr = any(
                _dist2((h.landmarks_21[0].x, h.landmarks_21[0].y), (wr.x, wr.y)) <= sh_w * 0.45
                for h in ctx.hands
            )
            conf = 0.62 if hand_visible_near_wr else 0.80
            if dist_hip <= 0.35:
                conf += 0.10
            if conf > best_conf:
                best_conf = conf
                best_side = side

    if best_conf > 0:
        return round(min(0.94, best_conf), 3), f"{best_side} wrist tucked at hip/pocket level"
    return None


def _rule_shush_gesture(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fh = max(1e-4, main_face.bounding_box.height_ratio)
    lips = (
        (main_face.landmarks_468[61][0] + main_face.landmarks_468[291][0]) / 2.0,
        (main_face.landmarks_468[13][1] + main_face.landmarks_468[14][1]) / 2.0,
    )

    for hand in ctx.hands:
        fs = hand.finger_states
        lms = hand.landmarks_21
        upright_index = abs(lms[5].y - lms[8].y) >= abs(lms[5].x - lms[8].x) * 1.15
        tip_dist = _dist2((lms[8].x, lms[8].y), lips) / fh
        if (
            fs.index_extended
            and not fs.middle_extended
            and not fs.ring_extended
            and not fs.pinky_extended
            and upright_index
            and tip_dist <= 0.38
        ):
            conf = min(0.96, 0.72 + (1.0 - tip_dist / 0.38) * 0.24)
            return round(conf, 3), "vertical index finger positioned over lips"
    return None


def _rule_fingers_on_lips(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fh = max(1e-4, main_face.bounding_box.height_ratio)
    lips = (
        (main_face.landmarks_468[61][0] + main_face.landmarks_468[291][0]) / 2.0,
        (main_face.landmarks_468[13][1] + main_face.landmarks_468[14][1]) / 2.0,
    )

    for hand in ctx.hands:
        fs = hand.finger_states
        lms = hand.landmarks_21
        # Avoid overlapping with strict single-finger vertical shush
        if fs.index_extended and not fs.middle_extended and not fs.ring_extended and not fs.pinky_extended:
            if abs(lms[5].y - lms[8].y) >= abs(lms[5].x - lms[8].x) * 1.15:
                continue
        min_tip_dist = min(_dist2((lms[idx].x, lms[idx].y), lips) / fh for idx in (8, 12, 16))
        if min_tip_dist <= 0.28:
            conf = min(0.95, 0.70 + (1.0 - min_tip_dist / 0.28) * 0.25)
            return round(conf, 3), "fingertips resting lightly near lips"
    return None


def _rule_covering_half_face(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fb = main_face.bounding_box
    face_rect = (fb.x_min, fb.y_min, fb.x_max, fb.y_max)
    face_area = max(1e-5, fb.width_ratio * fb.height_ratio)

    for hand in ctx.hands:
        hand_rect = (hand.x_min, hand.y_min, hand.x_max, hand.y_max)
        overlap = _rect_overlap_area(face_rect, hand_rect) / face_area
        if 0.28 <= overlap <= 0.85:
            conf = min(0.94, 0.65 + min(0.28, (overlap - 0.28) * 0.65))
            return round(conf, 3), f"hand covers {overlap * 100:.0f}% of face region"
    return None


def _rule_hand_on_face_chin(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fb = main_face.bounding_box
    fh = max(1e-4, fb.height_ratio)
    chin = (main_face.landmarks_468[152][0], main_face.landmarks_468[152][1])
    l_cheek = (main_face.landmarks_468[234][0], main_face.landmarks_468[234][1])
    r_cheek = (main_face.landmarks_468[454][0], main_face.landmarks_468[454][1])

    for hand in ctx.hands:
        lms = hand.landmarks_21
        pts = [(lms[i].x, lms[i].y) for i in (4, 8, 12, 9)]
        chin_dist = min(_dist2(p, chin) / fh for p in pts)
        cheek_dist = min(
            min(_dist2(p, l_cheek), _dist2(p, r_cheek)) / fh for p in pts
        )
        best_dist = min(chin_dist, cheek_dist)
        if best_dist <= 0.34:
            conf = min(0.94, 0.68 + (1.0 - best_dist / 0.34) * 0.26)
            target = "chin" if chin_dist <= cheek_dist else "cheek/jaw"
            return round(conf, 3), f"hand resting on {target}"
    return None


def _rule_hand_in_hair(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fb = main_face.bounding_box
    fh = max(1e-4, fb.height_ratio)
    fw = max(1e-4, fb.width_ratio)
    eye_y = (main_face.landmarks_468[33][1] + main_face.landmarks_468[263][1]) / 2.0

    for hand in ctx.hands:
        fs = hand.finger_states
        # Hand in hair typically has fingers relaxed/open rather than tightly pinched on brim
        in_top_hair = (
            (fb.y_min - 0.70 * fh) <= hand.center_y <= (fb.y_min + 0.10 * fh)
            and (fb.x_min - 0.50 * fw) <= hand.center_x <= (fb.x_max + 0.50 * fw)
        )
        in_side_hair = (
            hand.center_y <= eye_y
            and (
                (fb.x_min - 0.55 * fw) <= hand.center_x <= (fb.x_min + 0.05 * fw)
                or (fb.x_max - 0.05 * fw) <= hand.center_x <= (fb.x_max + 0.55 * fw)
            )
        )
        if (in_top_hair or in_side_hair) and fs.thumb_index_pinch_ratio > 0.36:
            return 0.84, "hand positioned in upper/side hair zone"
    return None


def _rule_hand_on_neck(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fb = main_face.bounding_box
    fh = max(1e-4, fb.height_ratio)
    fw = max(1e-4, fb.width_ratio)
    chin_y = main_face.landmarks_468[152][1]
    neck_cx = main_face.landmarks_468[152][0]

    for hand in ctx.hands:
        if (chin_y + 0.06 * fh) <= hand.center_y <= (chin_y + 0.62 * fh):
            if abs(hand.center_x - neck_cx) <= 0.65 * fw:
                return 0.83, "hand positioned along neck area below chin"
    return None


def _rule_adjusting_glasses(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fb = main_face.bounding_box
    fh = max(1e-4, fb.height_ratio)
    fw = max(1e-4, fb.width_ratio)
    eye_y = (main_face.landmarks_468[33][1] + main_face.landmarks_468[263][1]) / 2.0
    left_temple = (fb.x_min, eye_y)
    right_temple = (fb.x_max, eye_y)
    bridge = (main_face.landmarks_468[168][0], main_face.landmarks_468[168][1])

    for hand in ctx.hands:
        fs = hand.finger_states
        pinch_pt = (
            (hand.landmarks_21[4].x + hand.landmarks_21[8].x) / 2.0,
            (hand.landmarks_21[4].y + hand.landmarks_21[8].y) / 2.0,
        )
        near_temple_or_bridge = (
            _dist2(pinch_pt, left_temple) <= 0.30 * fw
            or _dist2(pinch_pt, right_temple) <= 0.30 * fw
            or _dist2(pinch_pt, bridge) <= 0.22 * fh
        )
        if near_temple_or_bridge and fs.thumb_index_pinch_ratio <= 0.48:
            conf = min(0.94, 0.72 + (0.48 - fs.thumb_index_pinch_ratio) * 0.45)
            return round(conf, 3), "pinched fingers near temple/nose bridge"
    return None


def _rule_adjusting_hat(ctx: GestureContext) -> tuple[float, str] | None:
    main_face = ctx.face_analysis.main_face if (ctx.face_analysis and ctx.face_analysis.has_face) else None
    if main_face is None:
        return None
    fb = main_face.bounding_box
    fh = max(1e-4, fb.height_ratio)
    fw = max(1e-4, fb.width_ratio)

    for hand in ctx.hands:
        fs = hand.finger_states
        pinch_pt = (
            (hand.landmarks_21[4].x + hand.landmarks_21[8].x) / 2.0,
            (hand.landmarks_21[4].y + hand.landmarks_21[8].y) / 2.0,
        )
        at_brim_y = (fb.y_min - 0.38 * fh) <= pinch_pt[1] <= (fb.y_min + 0.08 * fh)
        at_brim_x = (fb.x_min - 0.45 * fw) <= pinch_pt[0] <= (fb.x_max + 0.45 * fw)
        if at_brim_y and at_brim_x and fs.thumb_index_pinch_ratio <= 0.42:
            return 0.85, "gripping hand at forehead/hat brim height"
    return None


def _rule_adjusting_collar(ctx: GestureContext) -> tuple[float, str] | None:
    pose = ctx.body_pose
    if not (pose and pose.has_pose and len(pose.keypoints) >= 13):
        return None
    l_sh, r_sh = pose.keypoints[11], pose.keypoints[12]
    if min(l_sh.visibility, r_sh.visibility) < 0.40:
        return None

    sh_w = max(0.05, abs(r_sh.x - l_sh.x))
    collar_cx = (l_sh.x + r_sh.x) / 2.0
    collar_cy = (l_sh.y + r_sh.y) / 2.0

    for hand in ctx.hands:
        fs = hand.finger_states
        pinch_pt = (
            (hand.landmarks_21[4].x + hand.landmarks_21[8].x) / 2.0,
            (hand.landmarks_21[4].y + hand.landmarks_21[8].y) / 2.0,
        )
        near_collar_x = abs(pinch_pt[0] - collar_cx) <= 0.42 * sh_w
        near_collar_y = (collar_cy - 0.20 * sh_w) <= pinch_pt[1] <= (collar_cy + 0.22 * sh_w)
        if near_collar_x and near_collar_y and fs.thumb_index_pinch_ratio <= 0.55:
            return 0.84, "fingers gripping near collarbone/shirt collar"
    return None


GESTURE_RULES: list[GestureRule] = [
    GestureRule("peace_sign", GESTURE_FILTER_LABELS["peace_sign"], _rule_peace_sign),
    GestureRule("thumbs_up", GESTURE_FILTER_LABELS["thumbs_up"], _rule_thumbs_up),
    GestureRule("finger_gun", GESTURE_FILTER_LABELS["finger_gun"], _rule_finger_gun),
    GestureRule("heart_hands", GESTURE_FILTER_LABELS["heart_hands"], _rule_heart_hands),
    GestureRule("crossed_arms", GESTURE_FILTER_LABELS["crossed_arms"], _rule_crossed_arms),
    GestureRule("hand_in_pocket", GESTURE_FILTER_LABELS["hand_in_pocket"], _rule_hand_in_pocket),
    GestureRule("shush_gesture", GESTURE_FILTER_LABELS["shush_gesture"], _rule_shush_gesture),
    GestureRule("fingers_on_lips", GESTURE_FILTER_LABELS["fingers_on_lips"], _rule_fingers_on_lips),
    GestureRule("covering_half_face", GESTURE_FILTER_LABELS["covering_half_face"], _rule_covering_half_face),
    GestureRule("hand_on_face_chin", GESTURE_FILTER_LABELS["hand_on_face_chin"], _rule_hand_on_face_chin),
    GestureRule("hand_in_hair", GESTURE_FILTER_LABELS["hand_in_hair"], _rule_hand_in_hair),
    GestureRule("hand_on_neck", GESTURE_FILTER_LABELS["hand_on_neck"], _rule_hand_on_neck),
    GestureRule("adjusting_glasses", GESTURE_FILTER_LABELS["adjusting_glasses"], _rule_adjusting_glasses),
    GestureRule("adjusting_hat", GESTURE_FILTER_LABELS["adjusting_hat"], _rule_adjusting_hat),
    GestureRule("adjusting_collar", GESTURE_FILTER_LABELS["adjusting_collar"], _rule_adjusting_collar),
]


def classify_hand_gestures(
    hands: list[DetectedHand],
    face_analysis: FaceAnalysisResult | None,
    body_pose: BodyPoseResult | None,
    rules: list[GestureRule] | None = None,
) -> HandGestureAnalysisResult:
    """Evaluate all registered gesture rules against detected hands, face, and body pose."""
    ctx = GestureContext(hands=hands, face_analysis=face_analysis, body_pose=body_pose)
    active_rules = rules if rules is not None else GESTURE_RULES

    predictions: list[GesturePrediction] = []
    for rule in active_rules:
        match = rule.evaluator(ctx)
        if match is not None:
            conf, reason = match
            predictions.append(
                GesturePrediction(
                    key=rule.key,
                    label=rule.label,
                    confidence=round(min(1.0, max(0.0, conf)), 3),
                    reason=reason,
                )
            )

    predictions.sort(key=lambda p: p.confidence, reverse=True)
    return HandGestureAnalysisResult(
        has_hands=len(hands) > 0,
        hand_count=len(hands),
        hands=hands,
        gestures=predictions,
        gesture_keys=[p.key for p in predictions],
        gesture_labels=[p.label for p in predictions],
        top_gesture=predictions[0].label if predictions else None,
    )


def _extract_hands_with_landmarker(
    bgr: np.ndarray,
    landmarker: vision.HandLandmarker,
) -> list[DetectedHand]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    hand_lists = result.hand_landmarks or []
    handedness_lists = result.handedness or []

    hands: list[DetectedHand] = []
    for idx, raw_lms in enumerate(hand_lists):
        pts = [
            HandLandmarkPoint(
                index=lm_idx,
                name=HAND_LANDMARK_NAMES[lm_idx] if lm_idx < len(HAND_LANDMARK_NAMES) else f"kp_{lm_idx}",
                x=round(float(lm.x), 5),
                y=round(float(lm.y), 5),
                z=round(float(lm.z), 5),
            )
            for lm_idx, lm in enumerate(raw_lms[:21])
        ]
        if len(pts) < 21:
            continue

        cat = handedness_lists[idx][0] if idx < len(handedness_lists) and handedness_lists[idx] else None
        handedness_label = str(cat.category_name) if cat is not None else "Unknown"
        confidence = round(float(cat.score), 4) if cat is not None else 0.7

        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        x_min, x_max = min(1.0, max(0.0, min(xs))), min(1.0, max(0.0, max(xs)))
        y_min, y_max = min(1.0, max(0.0, min(ys))), min(1.0, max(0.0, max(ys)))

        hands.append(
            DetectedHand(
                hand_index=idx,
                handedness=handedness_label,
                confidence=confidence,
                landmark_count=len(pts),
                landmarks_21=pts,
                finger_states=_compute_finger_states(pts),
                center_x=round((x_min + x_max) / 2.0, 5),
                center_y=round((y_min + y_max) / 2.0, 5),
                x_min=round(x_min, 5),
                y_min=round(y_min, 5),
                x_max=round(x_max, 5),
                y_max=round(y_max, 5),
            )
        )
    return hands


def analyze_frame_hands(
    image_path: Path,
    face_analysis: FaceAnalysisResult | None = None,
    body_pose: BodyPoseResult | None = None,
) -> HandGestureAnalysisResult:
    """Detect hands and classify hand/arm gestures for a single frame."""
    bgr = load_bgr_for_inference(image_path)
    landmarker = get_cached_thread_resource(("hand_landmarker",), _create_hand_landmarker)
    hands = _extract_hands_with_landmarker(bgr, landmarker)
    return classify_hand_gestures(hands=hands, face_analysis=face_analysis, body_pose=body_pose)


def analyze_frames_hands(
    frame_items: list[tuple[str, Path]],
    face_results: dict[str, FaceAnalysisResult] | None = None,
    pose_results: dict[str, BodyPoseResult] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    preloaded_bgrs: dict[str, np.ndarray] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, HandGestureAnalysisResult]:
    """Run cached MediaPipe Hands in parallel across worker threads."""
    results: dict[str, HandGestureAnalysisResult] = {}
    total = len(frame_items)
    if total == 0:
        return results

    faces_map = face_results or {}
    poses_map = pose_results or {}
    bgr_cache = preloaded_bgrs or {}
    progress_lock = threading.Lock()
    done_counter = 0

    def _process_one(item: tuple[str, Path]) -> tuple[str, HandGestureAnalysisResult]:
        nonlocal done_counter
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Cancelled during hand gesture analysis.")
        fid, img_path = item
        try:
            bgr = bgr_cache.get(fid)
            if bgr is None:
                bgr = load_bgr_for_inference(img_path, max_dim=1080)
            landmarker = get_cached_thread_resource(("hand_landmarker",), _create_hand_landmarker)
            hands = _extract_hands_with_landmarker(bgr, landmarker)
            res = classify_hand_gestures(
                hands=hands,
                face_analysis=faces_map.get(fid),
                body_pose=poses_map.get(fid),
            )
        except JobCancelledError:
            raise
        except Exception as exc:
            logging.getLogger("fravi.pipeline").warning(
                "hands fallback on frame=%s: %s", fid, exc
            )
            res = HandGestureAnalysisResult(
                has_hands=False,
                hand_count=0,
                hands=[],
                gestures=[],
                gesture_keys=[],
                gesture_labels=[],
                top_gesture=None,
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
