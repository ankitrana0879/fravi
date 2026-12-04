"""Physique-focused pose classifiers using elbow angle, shoulder height, forearm orientation, and torso rotation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_pose import BodyPoseResult, PoseKeypoint
from .face_mesh import FaceAnalysisResult
from .pose_classifiers import _detect_phone_mirror_visual_cues

GYM_FIT_POSE_LABELS: dict[str, str] = {
    "flexed_arms": "arms flexed 💪",
    "side_chest": "side chest pose",
    "front_double_biceps": "double biceps mode",
    "rear_back_flex": "rear flex view",
    "lat_spread_front": "front lat spread",
    "hands_behind_head_flex": "hands behind head flex",
    "gym_mirror_flex": "gym mirror flex 📱",
    "one_arm_flex": "one-arm flex 💥",
}


@dataclass(frozen=True)
class ForearmOrientation:
    """Computed forearm direction and angle relative to vertical up."""

    left_direction: str
    right_direction: str
    left_angle_from_up_deg: float | None
    right_angle_from_up_deg: float | None


@dataclass(frozen=True)
class GymFitTagPrediction:
    """Single Gym Fit physique pose prediction with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class GymFitAnalysisResult:
    """Per-frame Gym Fit pose classifications and geometric cues."""

    available: bool
    tags: list[GymFitTagPrediction]
    tag_keys: list[str]
    tag_labels: list[str]
    top_tag: str | None
    forearm_orientation: ForearmOrientation | None
    is_rear_view: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize Gym Fit analysis to a JSON-compatible dictionary."""
        return {
            "available": self.available,
            "tags": [asdict(t) for t in self.tags],
            "tag_keys": self.tag_keys,
            "tag_labels": self.tag_labels,
            "top_tag": self.top_tag,
            "forearm_orientation": (
                asdict(self.forearm_orientation)
                if self.forearm_orientation is not None
                else None
            ),
            "is_rear_view": self.is_rear_view,
        }


def _vis(kp: PoseKeypoint, min_vis: float = 0.40) -> bool:
    return kp.visibility >= min_vis and kp.in_frame


def _forearm_direction(
    elbow: PoseKeypoint,
    wrist: PoseKeypoint,
    shoulder: PoseKeypoint,
    torso_mid_x: float,
) -> tuple[str, float | None]:
    if not (_vis(elbow, 0.35) and _vis(wrist, 0.35)):
        return "unknown", None

    dx = wrist.x - elbow.x
    dy = wrist.y - elbow.y  # negative dy = pointing upward in image coords
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return "unknown", None

    angle_from_up = round(math.degrees(math.acos(max(-1.0, min(1.0, -dy / length)))), 2)

    if angle_from_up <= 50.0:
        direction = "upward"
    elif angle_from_up >= 130.0:
        direction = "downward"
    else:
        # Check whether wrist points inward toward torso midline or outward away from it
        wrist_to_mid = abs(wrist.x - torso_mid_x)
        elbow_to_mid = abs(elbow.x - torso_mid_x)
        if wrist_to_mid < elbow_to_mid - 0.02:
            direction = "inward"
        elif wrist_to_mid > elbow_to_mid + 0.02:
            direction = "outward"
        else:
            direction = "across"

    return direction, angle_from_up


def classify_gym_fit_poses(
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None = None,
    bgr: np.ndarray | None = None,
) -> GymFitAnalysisResult:
    """Classify 8 physique-focused gym poses using elbow, shoulder, forearm, and torso rules."""
    if not (body_pose and body_pose.has_pose and body_pose.metrics and len(body_pose.keypoints) >= 25):
        return GymFitAnalysisResult(
            available=False,
            tags=[],
            tag_keys=[],
            tag_labels=[],
            top_tag=None,
            forearm_orientation=None,
            is_rear_view=False,
        )

    kps = body_pose.keypoints
    m = body_pose.metrics
    nose = kps[0]
    l_sh, r_sh = kps[11], kps[12]
    l_el, r_el = kps[13], kps[14]
    l_wr, r_wr = kps[15], kps[16]
    l_hip, r_hip = kps[23], kps[24]

    if not (_vis(l_sh, 0.40) and _vis(r_sh, 0.40)):
        return GymFitAnalysisResult(
            available=False,
            tags=[],
            tag_keys=[],
            tag_labels=[],
            top_tag=None,
            forearm_orientation=None,
            is_rear_view=False,
        )

    sh_mid_x = (l_sh.x + r_sh.x) / 2.0
    sh_mid_y = (l_sh.y + r_sh.y) / 2.0
    sh_span = max(0.06, abs(r_sh.x - l_sh.x))
    hip_mid_y = (l_hip.y + r_hip.y) / 2.0
    torso_h = max(0.10, hip_mid_y - sh_mid_y)

    l_dir, l_up_deg = _forearm_direction(l_el, l_wr, l_sh, sh_mid_x)
    r_dir, r_up_deg = _forearm_direction(r_el, r_wr, r_sh, sh_mid_x)
    forearm_orient = ForearmOrientation(
        left_direction=l_dir,
        right_direction=r_dir,
        left_angle_from_up_deg=l_up_deg,
        right_angle_from_up_deg=r_up_deg,
    )

    l_bend = m.arm_angles.left_elbow_bend_deg
    r_bend = m.arm_angles.right_elbow_bend_deg
    l_sh_ang = m.arm_angles.left_shoulder_angle_deg
    r_sh_ang = m.arm_angles.right_shoulder_angle_deg

    torso_yaw = m.torso_orientation.yaw_estimate_deg
    torso_yaw_abs = abs(torso_yaw)
    sh_tilt_abs = abs(m.torso_orientation.shoulder_tilt_deg)

    # Rear view: either MediaPipe shows left shoulder to the viewer's left of right shoulder
    # with no visible face, or back-facing pose where face is absent while shoulders are clear.
    no_face = face_analysis is None or not face_analysis.has_face
    nose_hidden = nose.visibility < 0.45
    shoulders_rear_order = l_sh.x < r_sh.x - 0.04
    is_rear_view = bool(no_face and (shoulders_rear_order or nose_hidden) and torso_yaw_abs <= 48.0)

    def _is_arm_flexed(bend: float | None, direction: str, vis: float) -> bool:
        return (
            vis >= 0.45
            and bend is not None
            and 50.0 <= bend <= 148.0
            and direction in {"upward", "inward", "across"}
        )

    left_flexed = _is_arm_flexed(l_bend, l_dir, m.left_side_visibility)
    right_flexed = _is_arm_flexed(r_bend, r_dir, m.right_side_visibility)

    predictions: list[GymFitTagPrediction] = []

    # 1. Front double biceps style
    if not is_rear_view and torso_yaw_abs <= 26.0 and sh_tilt_abs <= 12.0:
        both_elbows_high = (
            l_sh_ang is not None
            and r_sh_ang is not None
            and l_sh_ang >= 60.0
            and r_sh_ang >= 60.0
            and abs(l_el.y - l_sh.y) <= 0.55 * torso_h
            and abs(r_el.y - r_sh.y) <= 0.55 * torso_h
        )
        both_bent = (
            l_bend is not None
            and r_bend is not None
            and 52.0 <= l_bend <= 140.0
            and 52.0 <= r_bend <= 140.0
        )
        both_forearms_up = l_dir == "upward" and r_dir == "upward"
        if both_elbows_high and both_bent and both_forearms_up:
            conf = 0.72 + (1.0 - torso_yaw_abs / 26.0) * 0.14 + 0.10
            predictions.append(
                GymFitTagPrediction(
                    key="front_double_biceps",
                    label=GYM_FIT_POSE_LABELS["front_double_biceps"],
                    confidence=round(min(0.97, conf), 3),
                    reason="squared torso, elbows at shoulder height, both forearms raised",
                )
            )

    # 2. Hands-behind-head flex
    both_elbows_wide_high = (
        l_sh_ang is not None
        and r_sh_ang is not None
        and l_sh_ang >= 82.0
        and r_sh_ang >= 82.0
        and l_el.y <= l_sh.y + 0.05
        and r_el.y <= r_sh.y + 0.05
    )
    both_tightly_bent = (
        l_bend is not None and r_bend is not None and l_bend >= 75.0 and r_bend >= 75.0
    )
    both_wrists_by_head = (
        _vis(l_wr, 0.35)
        and _vis(r_wr, 0.35)
        and l_wr.y <= l_sh.y + 0.02
        and r_wr.y <= r_sh.y + 0.02
        and abs(l_wr.x - nose.x) <= 0.90 * sh_span
        and abs(r_wr.x - nose.x) <= 0.90 * sh_span
    )
    if both_elbows_wide_high and both_tightly_bent and both_wrists_by_head:
        conf = 0.74 + min(0.20, (min(l_bend or 75.0, r_bend or 75.0) - 75.0) / 140.0)
        predictions.append(
            GymFitTagPrediction(
                key="hands_behind_head_flex",
                label=GYM_FIT_POSE_LABELS["hands_behind_head_flex"],
                confidence=round(min(0.96, conf), 3),
                reason="both elbows high/bent with wrists tucked near head",
            )
        )

    # 3. Lat spread (front)
    if not is_rear_view and torso_yaw_abs <= 24.0 and _vis(l_el) and _vis(r_el):
        elbow_span = abs(l_el.x - r_el.x)
        wrist_span = abs(l_wr.x - r_wr.x)
        elbows_flared = elbow_span >= 1.28 * sh_span
        wrists_tucked = wrist_span <= elbow_span * 0.85
        elbows_bent = (
            l_bend is not None
            and r_bend is not None
            and 40.0 <= l_bend <= 135.0
            and 40.0 <= r_bend <= 135.0
        )
        wrists_low_inward = (
            l_wr.y >= l_sh.y + 0.30 * torso_h
            and r_wr.y >= r_sh.y + 0.30 * torso_h
            and l_dir in {"inward", "downward", "across"}
            and r_dir in {"inward", "downward", "across"}
        )
        if elbows_flared and wrists_tucked and elbows_bent and wrists_low_inward:
            flare_ratio = elbow_span / sh_span
            conf = 0.68 + min(0.26, (flare_ratio - 1.28) * 0.45)
            predictions.append(
                GymFitTagPrediction(
                    key="lat_spread_front",
                    label=GYM_FIT_POSE_LABELS["lat_spread_front"],
                    confidence=round(min(0.96, conf), 3),
                    reason=f"wide flared elbows ({flare_ratio:.2f}x shoulder width) with hands at waist",
                )
            )

    # 4. Side chest pose
    if torso_yaw_abs >= 38.0:
        side_flexed = (
            (torso_yaw > 0 and (right_flexed or (r_bend is not None and r_bend >= 45.0)))
            or (torso_yaw < 0 and (left_flexed or (l_bend is not None and l_bend >= 45.0)))
            or left_flexed
            or right_flexed
        )
        wrist_across_chest = m.left_wrist.near_chest or m.right_wrist.near_chest or (
            m.left_wrist.zone == "chest" or m.right_wrist.zone == "chest"
        )
        if side_flexed and wrist_across_chest:
            conf = 0.66 + min(0.28, (torso_yaw_abs - 38.0) / 80.0)
            predictions.append(
                GymFitTagPrediction(
                    key="side_chest",
                    label=GYM_FIT_POSE_LABELS["side_chest"],
                    confidence=round(min(0.95, conf), 3),
                    reason=f"sideways torso ({torso_yaw:.0f}°) with arm bent across chest",
                )
            )

    # 5. Rear / back flex view
    if is_rear_view and (left_flexed or right_flexed or (l_sh_ang or 0) >= 45 or (r_sh_ang or 0) >= 45):
        conf = 0.76 + (0.12 if (left_flexed and right_flexed) else 0.06)
        predictions.append(
            GymFitTagPrediction(
                key="rear_back_flex",
                label=GYM_FIT_POSE_LABELS["rear_back_flex"],
                confidence=round(min(0.95, conf), 3),
                reason="rear-facing shoulder alignment with flexed/raised arms",
            )
        )

    # 6. Gym mirror flex (one arm holding phone near chest/head + opposite arm flexing)
    mirror_pairs = [
        ("left", m.left_wrist, l_bend, right_flexed or ((r_bend or 0) >= 45.0 and (r_sh_ang or 0) >= 22.0)),
        ("right", m.right_wrist, r_bend, left_flexed or ((l_bend or 0) >= 45.0 and (l_sh_ang or 0) >= 22.0)),
    ]
    for phone_side, phone_wrist, phone_bend, opp_flexed in mirror_pairs:
        holding_phone = (
            phone_wrist.visible
            and (phone_wrist.zone in {"chest", "near_face", "near_head"} or phone_wrist.near_chest)
            and phone_bend is not None
            and phone_bend >= 60.0
        )
        if holding_phone and opp_flexed:
            visual_boost = _detect_phone_mirror_visual_cues(bgr, kps, phone_side)
            conf = min(0.96, 0.70 + visual_boost)
            predictions.append(
                GymFitTagPrediction(
                    key="gym_mirror_flex",
                    label=GYM_FIT_POSE_LABELS["gym_mirror_flex"],
                    confidence=round(conf, 3),
                    reason=f"{phone_side} hand holding phone while opposite arm flexes",
                )
            )
            break

    # 7. Flexed arms (general single/double flex) & 8. One-arm flex
    if left_flexed or right_flexed:
        bends = [b for b, ok in ((l_bend, left_flexed), (r_bend, right_flexed)) if ok and b is not None]
        best_bend = max(bends) if bends else 70.0
        conf = min(0.95, 0.66 + min(0.24, (best_bend - 50.0) / 140.0))
        predictions.append(
            GymFitTagPrediction(
                key="flexed_arms",
                label=GYM_FIT_POSE_LABELS["flexed_arms"],
                confidence=round(conf, 3),
                reason="elbow bent with forearm raised/angled to show arm flex",
            )
        )

    if left_flexed ^ right_flexed:
        flex_side = "left" if left_flexed else "right"
        opp_bend = r_bend if left_flexed else l_bend
        if opp_bend is None or opp_bend < 42.0:
            predictions.append(
                GymFitTagPrediction(
                    key="one_arm_flex",
                    label=GYM_FIT_POSE_LABELS["one_arm_flex"],
                    confidence=0.86,
                    reason=f"isolated {flex_side}-arm flex with opposite arm relaxed",
                )
            )

    predictions.sort(key=lambda item: item.confidence, reverse=True)
    return GymFitAnalysisResult(
        available=True,
        tags=predictions,
        tag_keys=[p.key for p in predictions],
        tag_labels=[p.label for p in predictions],
        top_tag=predictions[0].label if predictions else None,
        forearm_orientation=forearm_orient,
        is_rear_view=is_rear_view,
    )


def classify_gym_fit_from_path(
    image_path: Path,
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None = None,
) -> GymFitAnalysisResult:
    """Load frame image for mirror/phone cues and classify Gym Fit physique poses."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.is_file() else None
    return classify_gym_fit_poses(body_pose=body_pose, face_analysis=face_analysis, bgr=bgr)
