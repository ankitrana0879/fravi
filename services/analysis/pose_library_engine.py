"""Data-driven pose & angle classifier engine powered by pose_library.json."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_pose import BodyPoseResult, PoseKeypoint
from .face_mesh import FaceAnalysisResult
from .hands import HandGestureAnalysisResult
from .pose_classifiers import _detect_phone_mirror_visual_cues

DEFAULT_POSE_LIBRARY_PATH = Path(__file__).resolve().parent / "pose_library.json"


@dataclass(frozen=True)
class PoseLibraryRule:
    """Single declarative predicate inside a JSON pose definition."""

    feature: str
    op: str
    value: Any
    weight: float = 0.25
    required: bool = True
    ideal: float | None = None


@dataclass(frozen=True)
class PoseLibraryEntry:
    """Single pose definition loaded from pose_library.json."""

    id: str
    label: str
    emoji: str
    description: str
    category: str
    min_confidence: float
    rules: list[PoseLibraryRule]


@dataclass(frozen=True)
class PoseLibraryMatch:
    """Matched pose from the JSON library with computed confidence."""

    id: str
    label: str
    emoji: str
    display_label: str
    description: str
    category: str
    confidence: float
    matched_rules: list[str]


@dataclass(frozen=True)
class PoseLibraryResult:
    """All JSON-configured pose matches for a single frame."""

    matches: list[PoseLibraryMatch]
    match_ids: list[str]
    match_labels: list[str]
    top_match: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize pose library matches to a JSON-compatible dictionary."""
        return {
            "matches": [asdict(m) for m in self.matches],
            "match_ids": self.match_ids,
            "match_labels": self.match_labels,
            "top_match": self.top_match,
        }


def load_pose_library(config_path: Path = DEFAULT_POSE_LIBRARY_PATH) -> list[PoseLibraryEntry]:
    """Load and parse pose definitions from a JSON config file."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    entries: list[PoseLibraryEntry] = []
    for item in raw.get("poses", []):
        rules = [
            PoseLibraryRule(
                feature=str(r["feature"]),
                op=str(r["op"]),
                value=r["value"],
                weight=float(r.get("weight", 0.25)),
                required=bool(r.get("required", True)),
                ideal=float(r["ideal"]) if r.get("ideal") is not None else None,
            )
            for r in item.get("rules", [])
        ]
        entries.append(
            PoseLibraryEntry(
                id=str(item["id"]),
                label=str(item["label"]),
                emoji=str(item.get("emoji", "")),
                description=str(item.get("description", "")),
                category=str(item.get("category", "pose")),
                min_confidence=float(item.get("min_confidence", 0.55)),
                rules=rules,
            )
        )
    return entries


@lru_cache(maxsize=4)
def _cached_library(path_str: str, mtime_ns: int) -> list[PoseLibraryEntry]:
    del mtime_ns  # Cache key invalidates automatically when file changes on disk.
    return load_pose_library(Path(path_str))


def get_pose_library(config_path: Path = DEFAULT_POSE_LIBRARY_PATH) -> list[PoseLibraryEntry]:
    """Return cached pose library, reloading automatically if JSON file is edited."""
    stat = config_path.stat()
    return _cached_library(str(config_path.resolve()), stat.st_mtime_ns)


def _vis(kp: PoseKeypoint, min_vis: float = 0.40) -> bool:
    return kp.visibility >= min_vis and kp.in_frame


def _knee_bend_deg(hip: PoseKeypoint, knee: PoseKeypoint, ankle: PoseKeypoint) -> float | None:
    if min(hip.visibility, knee.visibility, ankle.visibility) < 0.35:
        return None
    v1 = (hip.x - knee.x, hip.y - knee.y)
    v2 = (ankle.x - knee.x, ankle.y - knee.y)
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 1e-5 or n2 < 1e-5:
        return None
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    interior = math.degrees(math.acos(cos_a))
    return round(180.0 - interior, 2)


def _detect_car_interior_cues(
    bgr: np.ndarray | None,
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None,
) -> tuple[float, float, float]:
    """Detect diagonal seatbelt lines across torso and headrest cushion behind the head."""
    if bgr is None:
        return 0.0, 0.0, 0.0

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    seatbelt_cue = 0.0
    headrest_cue = 0.0

    # 1. Diagonal seatbelt line across upper torso
    if body_pose and body_pose.has_pose and len(body_pose.keypoints) >= 25:
        l_sh, r_sh = body_pose.keypoints[11], body_pose.keypoints[12]
        l_hip, r_hip = body_pose.keypoints[23], body_pose.keypoints[24]
        x1 = max(0, int(round(min(l_sh.x, r_sh.x, l_hip.x, r_hip.x) * w)))
        x2 = min(w, int(round(max(l_sh.x, r_sh.x, l_hip.x, r_hip.x) * w)))
        y1 = max(0, int(round(min(l_sh.y, r_sh.y) * h)))
        y2 = min(h, int(round(max(l_hip.y, r_hip.y, l_sh.y + 0.35) * h)))
        if x2 - x1 >= 24 and y2 - y1 >= 24:
            roi = gray[y1:y2, x1:x2]
            edges = cv2.Canny(roi, 45, 140)
            lines = cv2.HoughLinesP(
                edges,
                1,
                np.pi / 180,
                threshold=25,
                minLineLength=max(20, int(0.30 * min(roi.shape))),
                maxLineGap=10,
            )
            if lines is not None:
                for x1_l, y1_l, x2_l, y2_l in lines.reshape(-1, 4):
                    dx = abs(int(x2_l) - int(x1_l))
                    dy = abs(int(y2_l) - int(y1_l))
                    ang = math.degrees(math.atan2(dy, max(1, dx)))
                    if 25.0 <= ang <= 68.0:
                        seatbelt_cue = 0.55
                        break

    # 2. Headrest cushion behind/above head
    if face_analysis and face_analysis.has_face and face_analysis.main_face is not None:
        fb = face_analysis.main_face.bounding_box
        hx1 = max(0, int(round((fb.x_min - 0.15 * fb.width_ratio) * w)))
        hx2 = min(w, int(round((fb.x_max + 0.15 * fb.width_ratio) * w)))
        hy1 = max(0, int(round((fb.y_min - 0.45 * fb.height_ratio) * h)))
        hy2 = max(hy1 + 1, int(round((fb.y_min + 0.05 * fb.height_ratio) * h)))
        if hx2 - hx1 >= 20 and hy2 - hy1 >= 12:
            headrest_roi = gray[hy1:hy2, hx1:hx2]
            # Headrests typically form a darker, relatively uniform padded block behind the head
            if float(headrest_roi.mean()) <= 105.0 and float(headrest_roi.std()) <= 45.0:
                headrest_cue = 0.45

    return seatbelt_cue, headrest_cue, round(min(1.0, seatbelt_cue + headrest_cue), 3)


def extract_frame_features(
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None,
    hand_gestures: HandGestureAnalysisResult | None,
    bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a unified, flat feature dictionary consumed by JSON pose rules."""
    features: dict[str, Any] = {
        "has_pose": False,
        "framing_type": "unknown",
        "torso_yaw_abs": 0.0,
        "body_lean_abs": 0.0,
        "is_rear_shoulders": False,
        "max_elbow_bend": 0.0,
        "min_elbow_bend": 0.0,
        "any_wrist_near_hip": False,
        "any_wrist_at_hoodie_pocket": False,
        "both_wrists_at_hoodie_pocket": False,
        "any_arm_dangling": False,
        "any_arm_stretched_overhead": False,
        "both_arms_stretched": False,
        "max_knee_bend": 0.0,
        "hip_height_ratio": 0.0,
        "hip_to_knee_drop": 1.0,
        "ankle_to_knee_drop": 1.0,
        "feet_height_asymmetry": 0.0,
        "feet_stride_ratio": 0.0,
        "legs_crossed_x": False,
        "has_face": False,
        "face_size_pct": 0.0,
        "face_yaw_abs": 0.0,
        "face_pitch": 0.0,
        "face_pitch_abs": 0.0,
        "looking_away": False,
        "is_laughing": False,
        "smile_intensity": 0.0,
        "has_hands": False,
        "has_peace_sign": False,
        "has_pinch_gesture": False,
        "hand_far_from_face": False,
        "any_hand_near_chin": False,
        "any_hand_near_ear": False,
        "any_hand_at_glasses": False,
        "any_hand_on_neck": False,
        "any_hand_near_chest_phone": False,
        "car_interior_score": 0.0,
        "mirror_phone_cue": 0.0,
    }

    main_face = face_analysis.main_face if (face_analysis and face_analysis.has_face) else None
    if main_face is not None:
        features["has_face"] = True
        features["face_size_pct"] = main_face.face_size_pct
        features["face_yaw_abs"] = abs(main_face.head_pose.yaw)
        features["face_pitch"] = main_face.head_pose.pitch
        features["face_pitch_abs"] = abs(main_face.head_pose.pitch)
        features["looking_away"] = (
            abs(main_face.head_pose.yaw) >= 16.0 or abs(main_face.head_pose.pitch) >= 16.0
        )
        if main_face.expression is not None:
            features["is_laughing"] = "laughing" in main_face.expression.tags
            features["smile_intensity"] = main_face.expression.signals.smile_intensity

    if body_pose and body_pose.has_pose and body_pose.metrics and len(body_pose.keypoints) >= 29:
        kps = body_pose.keypoints
        m = body_pose.metrics
        l_sh, r_sh = kps[11], kps[12]
        l_wr, r_wr = kps[15], kps[16]
        l_hip, r_hip = kps[23], kps[24]
        l_knee, r_knee = kps[25], kps[26]
        l_ank, r_ank = kps[27], kps[28]

        features["has_pose"] = True
        features["framing_type"] = m.framing.framing_type
        features["torso_yaw_abs"] = abs(m.torso_orientation.yaw_estimate_deg)
        features["body_lean_abs"] = abs(m.body_lean_angle_deg)
        features["is_rear_shoulders"] = l_sh.x < r_sh.x - 0.04

        bends = [
            b for b in (m.arm_angles.left_elbow_bend_deg, m.arm_angles.right_elbow_bend_deg) if b is not None
        ]
        features["max_elbow_bend"] = max(bends) if bends else 0.0
        features["min_elbow_bend"] = min(bends) if bends else 0.0

        sh_w = max(0.05, abs(r_sh.x - l_sh.x))
        sh_y = (l_sh.y + r_sh.y) / 2.0
        hip_y = (l_hip.y + r_hip.y) / 2.0
        torso_h = max(0.08, hip_y - sh_y)
        features["hip_height_ratio"] = round(hip_y, 4)

        # Hip touch check
        l_near_hip = (
            _vis(l_wr) and _vis(l_hip) and math.hypot(l_wr.x - l_hip.x, l_wr.y - l_hip.y) <= 0.48 * sh_w
        )
        r_near_hip = (
            _vis(r_wr) and _vis(r_hip) and math.hypot(r_wr.x - r_hip.x, r_wr.y - r_hip.y) <= 0.48 * sh_w
        )
        features["any_wrist_near_hip"] = l_near_hip or r_near_hip

        # Hoodie front kangaroo pocket check (inward from shoulders, lower torso / upper hip)
        torso_cx = (l_sh.x + r_sh.x) / 2.0

        def _in_hoodie_pocket(wr: PoseKeypoint) -> bool:
            return (
                _vis(wr)
                and (hip_y - 0.40 * torso_h) <= wr.y <= (hip_y + 0.16 * torso_h)
                and abs(wr.x - torso_cx) <= 0.55 * sh_w
            )

        l_hoodie = _in_hoodie_pocket(l_wr)
        r_hoodie = _in_hoodie_pocket(r_wr)
        features["any_wrist_at_hoodie_pocket"] = l_hoodie or r_hoodie
        features["both_wrists_at_hoodie_pocket"] = l_hoodie and r_hoodie

        # Dangling casual arm
        def _is_dangling(wr: PoseKeypoint, bend: float | None, sh_ang: float | None) -> bool:
            return (
                _vis(wr)
                and bend is not None
                and bend <= 26.0
                and (sh_ang is None or sh_ang <= 20.0)
                and wr.y >= hip_y - 0.05 * torso_h
            )

        features["any_arm_dangling"] = _is_dangling(
            l_wr, m.arm_angles.left_elbow_bend_deg, m.arm_angles.left_shoulder_angle_deg
        ) or _is_dangling(r_wr, m.arm_angles.right_elbow_bend_deg, m.arm_angles.right_shoulder_angle_deg)

        # Stretched overhead arm
        def _is_stretched(wr: PoseKeypoint, bend: float | None, sh_ang: float | None) -> bool:
            return _vis(wr) and (
                (sh_ang is not None and sh_ang >= 125.0)
                or (wr.y <= kps[0].y - 0.04 and (bend is None or bend <= 65.0))
            )

        l_str = _is_stretched(l_wr, m.arm_angles.left_elbow_bend_deg, m.arm_angles.left_shoulder_angle_deg)
        r_str = _is_stretched(r_wr, m.arm_angles.right_elbow_bend_deg, m.arm_angles.right_shoulder_angle_deg)
        features["any_arm_stretched_overhead"] = l_str or r_str
        features["both_arms_stretched"] = l_str and r_str

        # Handheld phone near chest/face + mirror cues
        phone_hand_side: str | None = None
        for side, wr_pos, bend in [
            ("left", m.left_wrist, m.arm_angles.left_elbow_bend_deg),
            ("right", m.right_wrist, m.arm_angles.right_elbow_bend_deg),
        ]:
            if (
                wr_pos.visible
                and (wr_pos.zone in {"chest", "near_face", "near_head"} or wr_pos.near_chest)
                and bend is not None
                and bend >= 60.0
            ):
                phone_hand_side = side
                features["any_hand_near_chest_phone"] = True
                break

        if phone_hand_side is not None:
            features["mirror_phone_cue"] = _detect_phone_mirror_visual_cues(bgr, kps, phone_hand_side)

        # Leg / knee / ankle geometry
        knee_bends = [
            b
            for b in (
                _knee_bend_deg(l_hip, l_knee, l_ank),
                _knee_bend_deg(r_hip, r_knee, r_ank),
            )
            if b is not None
        ]
        features["max_knee_bend"] = max(knee_bends) if knee_bends else 0.0

        if _vis(l_knee) or _vis(r_knee):
            knee_y = (
                (l_knee.y + r_knee.y) / 2.0
                if (_vis(l_knee) and _vis(r_knee))
                else (l_knee.y if _vis(l_knee) else r_knee.y)
            )
            features["hip_to_knee_drop"] = round((knee_y - hip_y) / torso_h, 3)

            if _vis(l_ank) or _vis(r_ank):
                ank_y = (
                    (l_ank.y + r_ank.y) / 2.0
                    if (_vis(l_ank) and _vis(r_ank))
                    else (l_ank.y if _vis(l_ank) else r_ank.y)
                )
                features["ankle_to_knee_drop"] = round((ank_y - knee_y) / torso_h, 3)

        if _vis(l_ank) and _vis(r_ank):
            features["feet_height_asymmetry"] = round(abs(l_ank.y - r_ank.y) / torso_h, 3)
            features["feet_stride_ratio"] = round(
                math.hypot(l_ank.x - r_ank.x, l_ank.y - r_ank.y) / torso_h, 3
            )
            ankles_crossed = (l_ank.x - r_ank.x) * (l_hip.x - r_hip.x) < 0
            ankle_near_opp_knee = (
                math.hypot(l_ank.x - r_knee.x, l_ank.y - r_knee.y) <= 0.35 * sh_w
                or math.hypot(r_ank.x - l_knee.x, r_ank.y - l_knee.y) <= 0.35 * sh_w
            )
            features["legs_crossed_x"] = ankles_crossed or ankle_near_opp_knee

    if hand_gestures is not None:
        features["has_hands"] = hand_gestures.has_hands
        g_keys = set(hand_gestures.gesture_keys)
        features["has_peace_sign"] = "peace_sign" in g_keys
        features["any_hand_near_chin"] = "hand_on_face_chin" in g_keys
        features["any_hand_at_glasses"] = "adjusting_glasses" in g_keys
        features["any_hand_on_neck"] = "hand_on_neck" in g_keys

        if hand_gestures.hands:
            # Pinch the air: thumb-index pinch without peace sign and away from face/glasses
            for hand in hand_gestures.hands:
                if hand.finger_states.thumb_index_pinch_ratio <= 0.36 and "peace_sign" not in g_keys:
                    features["has_pinch_gesture"] = True

                if main_face is not None:
                    fb = main_face.bounding_box
                    fh = max(1e-4, fb.height_ratio)
                    fw = max(1e-4, fb.width_ratio)
                    dist_to_face = math.hypot(hand.center_x - fb.center_x, hand.center_y - fb.center_y)
                    if dist_to_face >= max(fw, fh) * 0.85:
                        features["hand_far_from_face"] = True

                    # Tucking hair behind ear: fingertips near left/right ear cheek edge at eye-to-mouth Y
                    eye_y = (main_face.landmarks_468[33][1] + main_face.landmarks_468[263][1]) / 2.0
                    l_ear = (fb.x_min, eye_y + 0.08 * fh)
                    r_ear = (fb.x_max, eye_y + 0.08 * fh)
                    tip = (hand.landmarks_21[8].x, hand.landmarks_21[8].y)
                    if (
                        math.hypot(tip[0] - l_ear[0], tip[1] - l_ear[1]) <= 0.34 * fw
                        or math.hypot(tip[0] - r_ear[0], tip[1] - r_ear[1]) <= 0.34 * fw
                    ):
                        if "adjusting_glasses" not in g_keys:
                            features["any_hand_near_ear"] = True
                else:
                    features["hand_far_from_face"] = True

    _, _, car_score = _detect_car_interior_cues(bgr, body_pose, face_analysis)
    features["car_interior_score"] = car_score

    return features


def _evaluate_rule(rule: PoseLibraryRule, features: dict[str, Any]) -> tuple[bool, float]:
    """Evaluate one declarative JSON rule and return (passed, score_in_0_to_1)."""
    val = features.get(rule.feature)
    target = rule.value
    op = rule.op

    if val is None:
        return False, 0.0

    passed = False
    score = 0.0

    if op == "eq":
        passed = val == target
        score = 1.0 if passed else 0.0
    elif op == "neq":
        passed = val != target
        score = 1.0 if passed else 0.0
    elif op == "in":
        passed = val in target
        score = 1.0 if passed else 0.0
    elif op == "gte":
        fval, ftarget = float(val), float(target)
        passed = fval >= ftarget
        if passed:
            if rule.ideal is not None and rule.ideal > ftarget:
                ratio = min(1.0, (fval - ftarget) / (rule.ideal - ftarget))
                score = 0.72 + 0.28 * ratio
            else:
                score = 1.0
    elif op == "lte":
        fval, ftarget = float(val), float(target)
        passed = fval <= ftarget
        if passed:
            if rule.ideal is not None and rule.ideal < ftarget:
                ratio = min(1.0, (ftarget - fval) / (ftarget - rule.ideal))
                score = 0.72 + 0.28 * ratio
            else:
                score = 1.0
    elif op == "gt":
        passed = float(val) > float(target)
        score = 1.0 if passed else 0.0
    elif op == "lt":
        passed = float(val) < float(target)
        score = 1.0 if passed else 0.0
    elif op == "between" and isinstance(target, (list, tuple)) and len(target) == 2:
        lo, hi = float(target[0]), float(target[1])
        passed = lo <= float(val) <= hi
        score = 1.0 if passed else 0.0

    return passed, score


def classify_with_pose_library(
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None,
    hand_gestures: HandGestureAnalysisResult | None,
    bgr: np.ndarray | None = None,
    config_path: Path = DEFAULT_POSE_LIBRARY_PATH,
) -> PoseLibraryResult:
    """Evaluate all poses defined in the JSON pose library against extracted frame features."""
    library = get_pose_library(config_path)
    features = extract_frame_features(
        body_pose=body_pose,
        face_analysis=face_analysis,
        hand_gestures=hand_gestures,
        bgr=bgr,
    )

    matches: list[PoseLibraryMatch] = []
    for entry in library:
        total_weight = sum(r.weight for r in entry.rules) or 1.0
        weighted_score = 0.0
        required_ok = True
        matched_rules: list[str] = []

        for rule in entry.rules:
            passed, sub_score = _evaluate_rule(rule, features)
            if rule.required and not passed:
                required_ok = False
                break
            if passed:
                weighted_score += rule.weight * sub_score
                matched_rules.append(f"{rule.feature} {rule.op} {rule.value}")

        if not required_ok:
            continue

        confidence = round(min(0.99, max(0.0, weighted_score / total_weight)), 3)
        if confidence < entry.min_confidence:
            continue

        display_label = f"{entry.label} {entry.emoji}".strip()
        matches.append(
            PoseLibraryMatch(
                id=entry.id,
                label=entry.label,
                emoji=entry.emoji,
                display_label=display_label,
                description=entry.description,
                category=entry.category,
                confidence=confidence,
                matched_rules=matched_rules,
            )
        )

    matches.sort(key=lambda item: item.confidence, reverse=True)
    return PoseLibraryResult(
        matches=matches,
        match_ids=[m.id for m in matches],
        match_labels=[m.display_label for m in matches],
        top_match=matches[0].display_label if matches else None,
    )


def classify_pose_library_from_path(
    image_path: Path,
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None,
    hand_gestures: HandGestureAnalysisResult | None,
    config_path: Path = DEFAULT_POSE_LIBRARY_PATH,
) -> PoseLibraryResult:
    """Load frame image and evaluate the JSON pose library."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.is_file() else None
    return classify_with_pose_library(
        body_pose=body_pose,
        face_analysis=face_analysis,
        hand_gestures=hand_gestures,
        bgr=bgr,
        config_path=config_path,
    )
