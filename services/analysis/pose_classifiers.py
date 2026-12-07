"""Rule-based pose & camera-angle classifiers combining 33 body keypoints and face pose."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_pose import BodyPoseResult, PoseKeypoint
from .face_mesh import FaceAnalysisResult

POSE_FILTER_LABELS: dict[str, str] = {
    "standing": "standing tall ✨",
    "sitting": "cozy seated vibe",
    "side_profile": "side profile 🔥",
    "looking_at_camera": "locked in w/ the lens 👀",
    "looking_away": "looking away, mysterious",
    "over_the_shoulder": "over the shoulder glance",
    "head_tilt": "the subtle head tilt 💫",
    "leaning": "lowkey leaning",
    "mirror_pose": "mirror check 📱",
}


@dataclass(frozen=True)
class PoseTagPrediction:
    """Single rule-based pose/angle classification with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class PoseClassificationResult:
    """All matched pose & angle tags for a single frame (multi-tag)."""

    tags: list[PoseTagPrediction]
    tag_keys: list[str]
    tag_labels: list[str]
    top_tag: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize classification result to a JSON-compatible dictionary."""
        return {
            "tags": [asdict(t) for t in self.tags],
            "tag_keys": self.tag_keys,
            "tag_labels": self.tag_labels,
            "top_tag": self.top_tag,
        }


def _angle_at_joint_deg(a: PoseKeypoint, b: PoseKeypoint, c: PoseKeypoint) -> float | None:
    if min(a.visibility, b.visibility, c.visibility) < 0.35:
        return None
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 1e-5 or n2 < 1e-5:
        return None
    cos_val = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def _visible(kp: PoseKeypoint, min_vis: float = 0.40) -> bool:
    return kp.visibility >= min_vis and kp.in_frame


def _detect_phone_mirror_visual_cues(
    bgr: np.ndarray | None,
    keypoints: list[PoseKeypoint],
    hand_side: str,
) -> float:
    """Inspect ROI near the raised hand and frame edges for phone-in-hand & mirror cues (0..0.35)."""
    if bgr is None or len(keypoints) < 23:
        return 0.0

    h, w = bgr.shape[:2]
    wrist_idx = 15 if hand_side == "left" else 16
    index_idx = 19 if hand_side == "left" else 20
    wrist = keypoints[wrist_idx]
    index_kp = keypoints[index_idx]

    cx = int(round(((wrist.x + index_kp.x) / 2.0) * w))
    cy = int(round(((wrist.y + index_kp.y) / 2.0) * h))

    sh_w = abs(keypoints[12].x - keypoints[11].x) * w
    box_r = max(24, int(round(max(sh_w * 0.32, min(w, h) * 0.07))))

    x1, x2 = max(0, cx - box_r), min(w, cx + box_r)
    y1, y2 = max(0, cy - box_r), min(h, cy + box_r)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return 0.0

    roi = bgr[y1:y2, x1:x2]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_roi, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    phone_cue = 0.0
    roi_area = float(roi.shape[0] * roi.shape[1])
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < roi_area * 0.05 or area > roi_area * 0.75:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bh / max(1.0, float(bw))
        # Upright or slightly tilted phone silhouette (~1.4 to 2.6 height/width ratio)
        if 1.3 <= aspect <= 2.8:
            phone_cue = max(phone_cue, 0.22)
            break

    # Subtle check for strong vertical mirror-frame border lines near left/right edges
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray_full, cv2.CV_64F, 1, 0, ksize=3))
    col_energy = sobel_x.mean(axis=0)
    border_cols = np.concatenate([col_energy[: max(1, w // 6)], col_energy[-max(1, w // 6) :]])
    mirror_cue = 0.12 if float(np.max(border_cols)) > float(np.mean(col_energy) * 3.5) else 0.0

    return min(0.35, phone_cue + mirror_cue)


def classify_frame_pose(
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None,
    bgr: np.ndarray | None = None,
) -> PoseClassificationResult:
    """Run all 9 rule-based pose & angle classifiers on a frame, allowing multiple tags."""
    predictions: list[PoseTagPrediction] = []

    main_face = face_analysis.main_face if (face_analysis and face_analysis.has_face) else None
    pose_metrics = body_pose.metrics if (body_pose and body_pose.has_pose) else None
    kps = body_pose.keypoints if (body_pose and body_pose.has_pose and len(body_pose.keypoints) >= 29) else []

    # ------------------------------------------------------------------
    # 1. Standing vs 2. Sitting
    # ------------------------------------------------------------------
    if kps and pose_metrics is not None:
        l_sh, r_sh = kps[11], kps[12]
        l_hip, r_hip = kps[23], kps[24]
        l_knee, r_knee = kps[25], kps[26]
        l_ank, r_ank = kps[27], kps[28]

        hips_vis = _visible(l_hip) or _visible(r_hip)
        knees_vis = _visible(l_knee) or _visible(r_knee)

        if hips_vis and knees_vis:
            sh_y = (l_sh.y + r_sh.y) / 2.0
            hip_y = (l_hip.y + r_hip.y) / 2.0
            knee_y = (
                (l_knee.y + r_knee.y) / 2.0
                if (_visible(l_knee) and _visible(r_knee))
                else (l_knee.y if _visible(l_knee) else r_knee.y)
            )
            torso_h = max(0.08, hip_y - sh_y)
            hip_to_knee_ratio = (knee_y - hip_y) / torso_h

            knee_angles = [
                ang
                for ang in (
                    _angle_at_joint_deg(l_hip, l_knee, l_ank),
                    _angle_at_joint_deg(r_hip, r_knee, r_ank),
                )
                if ang is not None
            ]
            avg_knee_angle = sum(knee_angles) / len(knee_angles) if knee_angles else None

            if hip_to_knee_ratio >= 0.45 and (avg_knee_angle is None or avg_knee_angle >= 140.0):
                conf = min(0.97, 0.58 + (hip_to_knee_ratio - 0.45) * 0.75)
                if avg_knee_angle is not None and avg_knee_angle >= 160.0:
                    conf = min(0.98, conf + 0.08)
                predictions.append(
                    PoseTagPrediction(
                        key="standing",
                        label=POSE_FILTER_LABELS["standing"],
                        confidence=round(conf, 3),
                        reason=f"extended legs (hip-knee ratio {hip_to_knee_ratio:.2f})",
                    )
                )
            elif hip_to_knee_ratio <= 0.36 or (avg_knee_angle is not None and avg_knee_angle <= 125.0):
                conf = 0.62
                if hip_to_knee_ratio <= 0.25:
                    conf += 0.18
                if avg_knee_angle is not None and avg_knee_angle <= 115.0:
                    conf += 0.15
                predictions.append(
                    PoseTagPrediction(
                        key="sitting",
                        label=POSE_FILTER_LABELS["sitting"],
                        confidence=round(min(0.97, conf), 3),
                        reason="bent knees / hip-level knee posture",
                    )
                )

    # ------------------------------------------------------------------
    # 3. Side profile
    # ------------------------------------------------------------------
    face_yaw = main_face.head_pose.yaw if main_face is not None else None
    face_pitch = main_face.head_pose.pitch if main_face is not None else None
    face_roll = main_face.head_pose.roll if main_face is not None else None
    torso_yaw = pose_metrics.torso_orientation.yaw_estimate_deg if pose_metrics is not None else None

    face_side = face_yaw is not None and abs(face_yaw) >= 42.0
    torso_side = (
        torso_yaw is not None
        and abs(torso_yaw) >= 48.0
        and pose_metrics is not None
        and abs(pose_metrics.left_side_visibility - pose_metrics.right_side_visibility) >= 0.15
    )
    if face_side or torso_side:
        yaw_driver = max(
            abs(face_yaw) if face_yaw is not None else 0.0,
            abs(torso_yaw) if torso_yaw is not None else 0.0,
        )
        conf = min(0.98, 0.58 + (yaw_driver - 40.0) / 55.0)
        predictions.append(
            PoseTagPrediction(
                key="side_profile",
                label=POSE_FILTER_LABELS["side_profile"],
                confidence=round(conf, 3),
                reason=f"strong profile angle ({yaw_driver:.0f}°)",
            )
        )

    # ------------------------------------------------------------------
    # 4. Looking at camera  &  5. Looking away
    # ------------------------------------------------------------------
    if main_face is not None and face_yaw is not None and face_pitch is not None:
        yaw_abs = abs(face_yaw)
        pitch_abs = abs(face_pitch)
        if yaw_abs <= 14.0 and pitch_abs <= 14.0 and main_face.eye_openness >= 0.35:
            center_closeness = 1.0 - max(yaw_abs / 14.0, pitch_abs / 14.0)
            conf = min(0.98, 0.62 + 0.34 * center_closeness)
            predictions.append(
                PoseTagPrediction(
                    key="looking_at_camera",
                    label=POSE_FILTER_LABELS["looking_at_camera"],
                    confidence=round(conf, 3),
                    reason=f"frontal face gaze (yaw {face_yaw:.0f}°, pitch {face_pitch:.0f}°)",
                )
            )
        elif yaw_abs >= 16.0 or pitch_abs >= 16.0:
            off_mag = max((yaw_abs - 16.0) / 40.0, (pitch_abs - 16.0) / 30.0)
            conf = min(0.96, 0.60 + 0.34 * min(1.0, off_mag))
            predictions.append(
                PoseTagPrediction(
                    key="looking_away",
                    label=POSE_FILTER_LABELS["looking_away"],
                    confidence=round(conf, 3),
                    reason=f"gaze turned off-axis (yaw {face_yaw:.0f}°, pitch {face_pitch:.0f}°)",
                )
            )

    # ------------------------------------------------------------------
    # 6. Over-the-shoulder look
    # ------------------------------------------------------------------
    if main_face is not None and face_yaw is not None and torso_yaw is not None:
        torso_turned = abs(torso_yaw) >= 26.0
        # Either torso turned one way & head turned back toward lens, or large torso-vs-head twist
        yaw_diff = abs(torso_yaw - face_yaw)
        opposing_twist = (torso_yaw * face_yaw < 0) and abs(face_yaw) <= 36.0
        back_glance = abs(torso_yaw) >= 38.0 and abs(face_yaw) <= 32.0
        if torso_turned and (opposing_twist or back_glance or yaw_diff >= 32.0):
            conf = min(0.95, 0.56 + min(0.38, (abs(torso_yaw) - 24.0) / 90.0 + yaw_diff / 180.0))
            predictions.append(
                PoseTagPrediction(
                    key="over_the_shoulder",
                    label=POSE_FILTER_LABELS["over_the_shoulder"],
                    confidence=round(conf, 3),
                    reason=f"torso angled {torso_yaw:.0f}° with head turned back ({face_yaw:.0f}°)",
                )
            )

    # ------------------------------------------------------------------
    # 7. Head tilt
    # ------------------------------------------------------------------
    if face_roll is not None and abs(face_roll) >= 9.0:
        conf = min(0.96, 0.58 + min(0.36, (abs(face_roll) - 9.0) / 28.0))
        predictions.append(
            PoseTagPrediction(
                key="head_tilt",
                label=POSE_FILTER_LABELS["head_tilt"],
                confidence=round(conf, 3),
                reason=f"head roll {face_roll:.1f}°",
            )
        )

    # ------------------------------------------------------------------
    # 8. Leaning (wall / diagonal lean)
    # ------------------------------------------------------------------
    if pose_metrics is not None and abs(pose_metrics.body_lean_angle_deg) >= 8.5:
        lean_abs = abs(pose_metrics.body_lean_angle_deg)
        conf = min(0.96, 0.58 + min(0.36, (lean_abs - 8.5) / 20.0))
        predictions.append(
            PoseTagPrediction(
                key="leaning",
                label=POSE_FILTER_LABELS["leaning"],
                confidence=round(conf, 3),
                reason=f"torso lean {pose_metrics.body_lean_angle_deg:.1f}° ({pose_metrics.body_lean_direction})",
            )
        )

    # ------------------------------------------------------------------
    # 9. Mirror pose (handheld phone near chest/face + visual cues)
    # ------------------------------------------------------------------
    if pose_metrics is not None and kps:
        arm_angles = pose_metrics.arm_angles
        mirror_candidates: list[tuple[str, float]] = []

        for side, wrist, elbow_bend in [
            ("left", pose_metrics.left_wrist, arm_angles.left_elbow_bend_deg),
            ("right", pose_metrics.right_wrist, arm_angles.right_elbow_bend_deg),
        ]:
            if not wrist.visible:
                continue
            in_phone_zone = wrist.zone in {"chest", "near_face", "near_head"} or wrist.near_chest
            bent_arm = elbow_bend is not None and elbow_bend >= 60.0
            if in_phone_zone and bent_arm:
                base_conf = 0.60
                if wrist.near_chest or wrist.zone == "chest":
                    base_conf += 0.10
                if elbow_bend is not None and elbow_bend >= 85.0:
                    base_conf += 0.08
                visual_boost = _detect_phone_mirror_visual_cues(bgr, kps, side)
                mirror_candidates.append((side, min(0.97, base_conf + visual_boost)))

        if mirror_candidates:
            best_side, best_conf = max(mirror_candidates, key=lambda item: item[1])
            predictions.append(
                PoseTagPrediction(
                    key="mirror_pose",
                    label=POSE_FILTER_LABELS["mirror_pose"],
                    confidence=round(best_conf, 3),
                    reason=f"{best_side} hand raised in phone-holding posture near chest/face",
                )
            )

    predictions.sort(key=lambda item: item.confidence, reverse=True)
    return PoseClassificationResult(
        tags=predictions,
        tag_keys=[p.key for p in predictions],
        tag_labels=[p.label for p in predictions],
        top_tag=predictions[0].label if predictions else None,
    )


def classify_frame_from_path(
    image_path: Path,
    body_pose: BodyPoseResult | None,
    face_analysis: FaceAnalysisResult | None,
) -> PoseClassificationResult:
    """Convenience helper loading image bytes for mirror/phone ROI cues before classifying."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.is_file() else None
    return classify_frame_pose(body_pose=body_pose, face_analysis=face_analysis, bgr=bgr)
