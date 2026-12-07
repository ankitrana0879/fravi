"""Instant demo clip synthesis, caching, and pre-analyzed job cloning."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from services.analysis._runtime import generate_frame_thumbnail
from services.extraction import check_ffmpeg
from services.scoring import (
    CompositionAndLightingResult,
    CompositionBreakdown,
    FireScoreWeights,
    LaionAestheticResult,
    LightingQualityBreakdown,
    compute_fire_score,
    get_device_label,
    query_album_frames,
)

DEMO_FRAME_COUNT = 38
DEMO_EXTRACTED_TOTAL = 180
DEMO_DURATION_SECONDS = 45.0
DEMO_WIDTH = 1280
DEMO_HEIGHT = 720
DEMO_BUILD_LOCK = threading.Lock()

# Curated showcase archetypes cycled across the 38 demo frames so every tab,
# preset, section, and vibe query yields realistic ranked results.
_ARCHETYPES = [
    {
        "title": "Golden Hour Jawline",
        "bg_top": (42, 24, 68),
        "bg_bot": (14, 10, 26),
        "glow": (120, 155, 255),  # BGR warm amber-gold
        "accent": (212, 132, 252),
        "poses": [
            ("three_quarter", "3/4 turn ✨", 0.94),
            ("jawline_angle", "jawline angle 😮‍💨", 0.91),
            ("confident_posture", "confident posture ⚡", 0.89),
        ],
        "expr_primary": "confident_smirk",
        "expr_tags": ["confident", "subtle_smirk"],
        "expr_appeal": 91.0,
        "jawline": 93.4,
        "gestures": [("chin_rest", "chin rest 🤔", 0.84)],
        "upper": [
            ("strong_shoulder_frame", "strong shoulder line 📐", 0.88),
            ("defined_arm_angle", "defined arm angle 💪", 0.83),
        ],
        "gym": [],
        "library": [
            ("jawline_turn", "Jawline Turn", "😮‍💨", "Headphones/Jaw"),
            ("main_character", "Main Character", "🎬", "Trending"),
        ],
        "quality": 93.5,
        "comp": 91.0,
        "light": 94.0,
        "laion": 88.5,
    },
    {
        "title": "Main Character Walk",
        "bg_top": (56, 20, 52),
        "bg_bot": (12, 12, 22),
        "glow": (182, 114, 244),
        "accent": (244, 114, 182),
        "poses": [
            ("walking", "walking candid 🚶", 0.95),
            ("looking_away", "candid look away 👀", 0.88),
            ("confident_posture", "confident posture ⚡", 0.90),
        ],
        "expr_primary": "genuine_smile",
        "expr_tags": ["genuine_smile", "candid_laugh"],
        "expr_appeal": 94.2,
        "jawline": 84.5,
        "gestures": [("open_palm", "relaxed open hand 🖐️", 0.78)],
        "upper": [("clean_silhouette", "clean silhouette ✨", 0.86)],
        "gym": [],
        "library": [
            ("main_character", "Main Character", "🎬", "Trending"),
            ("candid_stride", "Candid Stride", "🚶", "Candid"),
        ],
        "quality": 92.8,
        "comp": 90.2,
        "light": 89.4,
        "laion": 90.0,
    },
    {
        "title": "Gym Fit Pump Check",
        "bg_top": (20, 44, 48),
        "bg_bot": (10, 14, 20),
        "glow": (153, 211, 52),
        "accent": (238, 211, 34),
        "poses": [
            ("standing", "standing tall 🧍", 0.92),
            ("mirror_pose", "mirror check 📱", 0.86),
            ("confident_posture", "confident posture ⚡", 0.93),
        ],
        "expr_primary": "neutral_clean",
        "expr_tags": ["confident", "neutral_clean"],
        "expr_appeal": 86.0,
        "jawline": 88.0,
        "gestures": [("flex_fist", "power flex ✊", 0.91)],
        "upper": [
            ("defined_arm_angle", "defined arm angle 💪", 0.95),
            ("delt_cap_light", "delt lighting pop ⚡", 0.92),
            ("strong_shoulder_frame", "strong shoulder line 📐", 0.90),
        ],
        "gym": [("front_double_bicep", "front double bi 💪", 0.94), ("side_chest", "side chest 🔥", 0.86)],
        "library": [("gym_flex", "Gym Flex", "💪", "Gym Fit")],
        "quality": 91.4,
        "comp": 88.0,
        "light": 91.8,
        "laion": 85.4,
    },
    {
        "title": "Soft Girl Haze",
        "bg_top": (62, 34, 58),
        "bg_bot": (20, 14, 28),
        "glow": (195, 160, 255),
        "accent": (250, 200, 235),
        "poses": [
            ("head_tilt", "subtle head tilt ✨", 0.93),
            ("sitting", "relaxed sit 🪑", 0.87),
            ("facing_camera", "direct eye contact 🎯", 0.91),
        ],
        "expr_primary": "soft_smile",
        "expr_tags": ["soft_smile", "genuine_smile"],
        "expr_appeal": 95.0,
        "jawline": 79.0,
        "gestures": [("peace_sign", "peace sign ✌️", 0.93), ("hair_tuck", "candid hair touch ✨", 0.85)],
        "upper": [("clean_silhouette", "clean silhouette ✨", 0.84)],
        "gym": [],
        "library": [
            ("soft_portrait", "Soft Portrait", "🌸", "Portrait"),
            ("peace_vibe", "Peace Vibe", "✌️", "Hands"),
        ],
        "quality": 90.8,
        "comp": 92.5,
        "light": 93.2,
        "laion": 92.1,
    },
    {
        "title": "Clean Boy Crisp Framing",
        "bg_top": (28, 34, 52),
        "bg_bot": (11, 13, 21),
        "glow": (235, 210, 165),
        "accent": (180, 225, 255),
        "poses": [
            ("standing", "standing tall 🧍", 0.94),
            ("leaning", "lowkey leaning 🧱", 0.89),
            ("facing_camera", "direct eye contact 🎯", 0.92),
        ],
        "expr_primary": "neutral_clean",
        "expr_tags": ["neutral_clean", "confident"],
        "expr_appeal": 89.2,
        "jawline": 90.6,
        "gestures": [("pocket_chill", "relaxed pocket stance 🧥", 0.86)],
        "upper": [
            ("strong_shoulder_frame", "strong shoulder line 📐", 0.87),
            ("clean_silhouette", "clean silhouette ✨", 0.92),
        ],
        "gym": [],
        "library": [("clean_editorial", "Clean Editorial", "🧼", "Editorial")],
        "quality": 94.0,
        "comp": 94.2,
        "light": 91.5,
        "laion": 89.8,
    },
    {
        "title": "Back & Lateral Taper Shot",
        "bg_top": (24, 30, 56),
        "bg_bot": (9, 11, 19),
        "glow": (140, 220, 245),
        "accent": (167, 243, 208),
        "poses": [("three_quarter", "3/4 turn ✨", 0.90), ("looking_away", "candid look away 👀", 0.84)],
        "expr_primary": "confident_smirk",
        "expr_tags": ["confident"],
        "expr_appeal": 84.0,
        "jawline": 87.2,
        "gestures": [("waist_frame", "hand framing waist ✨", 0.88)],
        "upper": [
            ("delt_cap_light", "delt lighting pop ⚡", 0.91),
            ("defined_arm_angle", "defined arm angle 💪", 0.89),
        ],
        "gym": [("lat_spread", "back & lats spread 🦅", 0.92), ("side_triceps", "side tri carve 🔥", 0.85)],
        "library": [("lat_taper", "Lat Taper", "🦅", "Gym Fit")],
        "quality": 89.6,
        "comp": 88.8,
        "light": 90.4,
        "laion": 86.2,
    },
]


def _render_demo_frame_bgr(idx: int, total: int, arch: dict) -> np.ndarray:
    """Synthesize a crisp 1280x720 dark-studio portrait illustration with varied lighting."""
    w, h = DEMO_WIDTH, DEMO_HEIGHT
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.array(arch["bg_top"], dtype=np.float32)[None, None, :]
    bot = np.array(arch["bg_bot"], dtype=np.float32)[None, None, :]
    img = (top * (1.0 - y_grad) + bot * y_grad).astype(np.uint8)
    img = np.broadcast_to(img, (h, w, 3)).copy()

    # Soft studio spotlight offset slowly across timestamps so every frame differs visually
    phase = (idx / max(1, total)) * math.pi * 2.0
    cx = int(w * (0.5 + 0.14 * math.sin(phase)))
    cy = int(h * (0.44 + 0.05 * math.cos(phase * 1.5)))

    yy, xx = np.ogrid[:h, :w]
    dist2 = ((xx - cx) ** 2) / (360.0**2) + ((yy - cy) ** 2) / (270.0**2)
    halo = np.exp(-dist2 * 1.35)[..., None].astype(np.float32)
    glow_color = np.array(arch["glow"], dtype=np.float32)[None, None, :]
    img = np.clip(img.astype(np.float32) + halo * glow_color * 0.42, 0, 255).astype(np.uint8)

    # Vibrant warm bokeh discs in studio background
    for b_i in range(5):
        bx = int((w * (0.14 + 0.19 * b_i) + idx * 29) % w)
        by = int((h * (0.18 + 0.14 * ((b_i * 2) % 4)) + idx * 17) % h)
        br = 34 + (b_i % 3) * 22
        overlay = img.copy()
        cv2.circle(overlay, (bx, by), br, arch["glow"], -1, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)

    # Studio rim-lit editorial portrait subject
    head_x = cx
    head_y = int(h * 0.36)
    skin_lit = (168, 186, 224)  # warm studio key-lit tone (BGR)
    skin_shade = (126, 144, 186)

    # Jacket / shoulders with subtle rim highlight
    shoulder_pts = np.array(
        [
            [head_x - 210, h],
            [head_x - 155, head_y + 132],
            [head_x, head_y + 88],
            [head_x + 155, head_y + 132],
            [head_x + 210, h],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [shoulder_pts], (44, 48, 72), cv2.LINE_AA)
    cv2.polylines(img, [shoulder_pts], False, arch["accent"], 3, cv2.LINE_AA)

    # Neck + illuminated face + subtle directional jawline contour
    cv2.rectangle(img, (head_x - 28, head_y + 52), (head_x + 28, head_y + 110), skin_shade, -1)
    cv2.ellipse(img, (head_x, head_y), (70, 86), 0, 0, 360, skin_lit, -1, cv2.LINE_AA)
    cv2.ellipse(img, (head_x + 4, head_y + 2), (71, 87), 0, -50, 75, arch["glow"], 3, cv2.LINE_AA)

    # Hair crown & facial features so it reads as an expressive portrait
    cv2.ellipse(img, (head_x, head_y - 34), (74, 58), 0, 175, 365, (34, 32, 46), -1, cv2.LINE_AA)
    cv2.circle(img, (head_x - 24, head_y - 8), 7, (32, 34, 48), -1, cv2.LINE_AA)
    cv2.circle(img, (head_x + 24, head_y - 8), 7, (32, 34, 48), -1, cv2.LINE_AA)
    cv2.ellipse(img, (head_x, head_y + 28), (22, 10), 0, 12, 168, (72, 60, 82), 3, cv2.LINE_AA)

    ts = round(0.8 + idx * ((DEMO_DURATION_SECONDS - 1.6) / max(1, total - 1)), 2)
    cv2.putText(
        img,
        f"{arch['title']}  |  {ts:05.2f}s",
        (38, h - 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 244, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def _build_frame_entry(
    idx: int,
    total: int,
    arch: dict,
    video_id: str,
    filename: str,
    frame_path: Path,
    weights: FireScoreWeights,
) -> dict:
    frame_id = f"frame_{idx + 1:05d}"
    ts = round(0.8 + idx * ((DEMO_DURATION_SECONDS - 1.6) / max(1, total - 1)), 2)
    jitter = ((idx * 7) % 5) - 2.0  # small -2..+2 variance across frames
    tech = round(min(98.5, max(74.0, arch["quality"] + jitter)), 2)
    comp = round(min(98.5, max(74.0, arch["comp"] + jitter * 0.8)), 2)
    light = round(min(98.5, max(72.0, arch["light"] - jitter * 0.6)), 2)
    expr_appeal = round(min(98.5, max(70.0, arch["expr_appeal"] + jitter)), 2)
    jaw = round(min(97.5, max(66.0, arch["jawline"] + jitter * 1.1)), 2)
    laion = round(min(97.5, max(70.0, arch["laion"] + jitter * 0.9)), 2)
    pose_conf = round(max((p[2] for p in arch["poses"]), default=0.85) * 100.0, 2)
    cx_norm = round(0.5 + 0.14 * math.sin((idx / max(1, total)) * math.pi * 2.0), 3)

    comp_breakdown = CompositionBreakdown(
        composition_score=comp,
        rule_of_thirds_score=round(min(100.0, comp + 1.0), 2),
        headroom_score=91.5,
        centering_score=round(comp - 1.5, 2),
        background_cleanliness_score=94.0,
        subject_anchor_x=cx_norm,
        subject_anchor_y=0.35,
        headroom_ratio=0.22,
        background_edge_density=0.06,
    )
    lighting_breakdown = LightingQualityBreakdown(
        lighting_score=light,
        exposure_balance_score=round(min(100.0, light + 0.5), 2),
        subject_illumination_score=round(min(100.0, light + 1.2), 2),
        tonal_contrast_score=89.0,
        subject_luminance=144.0,
    )
    laion_res = LaionAestheticResult(
        score_0_100=laion,
        raw_score=round(4.5 + (laion / 100.0) * 3.0, 2),
        model_name="laion-clip-demo-studio",
        available=True,
    )
    fire_dict = compute_fire_score(
        technical_quality_score=tech,
        comp_and_light=CompositionAndLightingResult(
            composition=comp_breakdown,
            lighting=lighting_breakdown,
        ),
        pose_confidence_score=pose_conf,
        expression_score=expr_appeal,
        laion_result=laion_res,
        jawline_score=jaw,
        weights=weights,
    ).to_dict()

    is_keyframe = idx % 3 == 0

    return {
        "frame_id": frame_id,
        "video_id": video_id,
        "filename": filename,
        "path": str(frame_path),
        "timestamp_seconds": ts,
        "width": DEMO_WIDTH,
        "height": DEMO_HEIGHT,
        "format": "jpg",
        "sample_type": "fps+keyframe" if is_keyframe else "fps",
        "is_keyframe": is_keyframe,
        "size_bytes": frame_path.stat().st_size,
        "quality_score": tech,
        "phash": f"{idx:016x}",
        "kept": True,
        "discard_reason": None,
        "cluster_id": f"cluster_{(idx // 2) + 1:02d}",
        "duplicate_of": None,
        "metrics": {
            "blur_score": tech,
            "laplacian_variance": round(420.0 + tech * 3.1, 2),
            "motion_blur_score": round(tech - 1.2, 2),
            "exposure_score": light,
            "exposure_status": "balanced",
            "mean_luminance": 134.0,
            "noise_score": 92.0,
            "noise_sigma": 2.4,
            "compression_score": 95.0,
            "blockiness_ratio": 0.04,
        },
        "face_analysis": {
            "has_face": True,
            "face_count": 1,
            "eligible_for_body_pose": True,
            "main_subject_index": 0,
            "main_face": {
                "face_index": 0,
                "is_main_subject": True,
                "subject_score": 95.0,
                "landmark_count": 0,
                "landmarks_468": [],
                "head_pose": {"yaw": round(-14.0 + (idx % 5) * 6.5, 1), "pitch": -3.0, "roll": 2.0},
                "eye_openness": 0.88,
                "left_eye_openness": 0.88,
                "right_eye_openness": 0.87,
                "eyes_open": True,
                "face_size_ratio": 0.24,
                "face_size_pct": 24.0,
                "face_visibility": 0.99,
                "clipped_edges": [],
                "bounding_box": {
                    "x_min": round(cx_norm - 0.1, 3),
                    "y_min": 0.22,
                    "x_max": round(cx_norm + 0.1, 3),
                    "y_max": 0.48,
                    "width_ratio": 0.2,
                    "height_ratio": 0.26,
                    "area_ratio": 0.052,
                    "center_x": cx_norm,
                    "center_y": 0.35,
                    "pixel_x": int((cx_norm - 0.1) * DEMO_WIDTH),
                    "pixel_y": int(0.22 * DEMO_HEIGHT),
                    "pixel_width": int(0.2 * DEMO_WIDTH),
                    "pixel_height": int(0.26 * DEMO_HEIGHT),
                },
                "expression": {
                    "primary_expression": arch["expr_primary"],
                    "tags": list(arch["expr_tags"]),
                    "expression_appeal_score": expr_appeal,
                    "is_blink": False,
                    "is_mid_speech": False,
                    "signals": {
                        "smile_intensity": 0.62 if "smile" in arch["expr_primary"] else 0.18,
                        "smile_asymmetry": 0.05,
                        "mouth_openness": 0.12,
                        "mouth_funnel_pucker": 0.04,
                        "brow_lift": 0.24,
                        "brow_tension": 0.08,
                        "eye_openness": 0.88,
                    },
                },
                "jawline": {
                    "jawline_score": jaw,
                    "angle_note": "3/4 camera angle & key light highlight the jawline cleanly",
                    "metrics": {
                        "jaw_angle_sharpness": round(jaw + 1.0, 2),
                        "contour_clarity": round(jaw - 1.5, 2),
                        "symmetry_score": 91.0,
                        "chin_to_jaw_definition": round(jaw - 0.5, 2),
                        "neck_to_jaw_separation": round(jaw - 2.0, 2),
                        "pose_angle_score": round(jaw + 2.0, 2),
                        "lighting_definition_score": light,
                        "jaw_luminance": 146.0,
                        "under_jaw_shadow_contrast": 88.0,
                    },
                },
            },
            "faces": [],
        },
        "body_pose": {
            "has_pose": True,
            "keypoint_count": 33,
            "keypoints": [],
            "metrics": None,
        },
        "pose_tags": {
            "tags": [
                {"key": k, "label": lbl, "confidence": conf, "reason": "demo showcase tag"}
                for k, lbl, conf in arch["poses"]
            ],
            "tag_keys": [k for k, _, _ in arch["poses"]],
            "tag_labels": [lbl for _, lbl, _ in arch["poses"]],
            "top_tag": arch["poses"][0][0] if arch["poses"] else None,
        },
        "hand_gestures": {
            "has_hands": bool(arch["gestures"]),
            "hand_count": 1 if arch["gestures"] else 0,
            "hands": [],
            "gestures": [
                {"key": k, "label": lbl, "confidence": conf, "reason": "demo gesture"}
                for k, lbl, conf in arch["gestures"]
            ],
            "gesture_keys": [k for k, _, _ in arch["gestures"]],
            "gesture_labels": [lbl for _, lbl, _ in arch["gestures"]],
            "top_gesture": arch["gestures"][0][0] if arch["gestures"] else None,
        },
        "upper_body_angles": {
            "available": True,
            "tags": [
                {"key": k, "label": lbl, "confidence": conf, "reason": "demo upper-body angle"}
                for k, lbl, conf in arch["upper"]
            ],
            "tag_keys": [k for k, _, _ in arch["upper"]],
            "tag_labels": [lbl for _, lbl, _ in arch["upper"]],
            "top_tag": arch["upper"][0][0] if arch["upper"] else None,
            "lighting_metrics": None,
            "framing_note": "studio angle & directional key light",
        },
        "gym_fit_poses": {
            "available": bool(arch["gym"]),
            "tags": [
                {"key": k, "label": lbl, "confidence": conf, "reason": "demo gym fit pose"}
                for k, lbl, conf in arch["gym"]
            ],
            "tag_keys": [k for k, _, _ in arch["gym"]],
            "tag_labels": [lbl for _, lbl, _ in arch["gym"]],
            "top_tag": arch["gym"][0][0] if arch["gym"] else None,
            "forearm_orientation": None,
            "is_rear_view": False,
        },
        "pose_library": {
            "matches": [
                {
                    "id": pid,
                    "label": lbl,
                    "emoji": em,
                    "display_label": f"{lbl} {em}",
                    "description": arch["title"],
                    "category": cat,
                    "confidence": 0.90,
                    "matched_rules": ["demo_preset"],
                }
                for pid, lbl, em, cat in arch["library"]
            ],
            "match_ids": [pid for pid, _, _, _ in arch["library"]],
            "match_labels": [f"{lbl} {em}" for _, lbl, em, _ in arch["library"]],
            "top_match": arch["library"][0][0] if arch["library"] else None,
        },
        "fire_score_data": fire_dict,
    }


def _ensure_demo_cache(cache_dir: Path) -> Path:
    """Create cached demo video, 38 studio frames, and 600px thumbnails once under `cache_dir`."""
    with DEMO_BUILD_LOCK:
        marker = cache_dir / ".ready_v2"
        video_path = cache_dir / "sample_demo.mp4"
        frames_dir = cache_dir / "frames"
        thumbs_dir = cache_dir / "thumbs"
        if (
            marker.is_file()
            and video_path.is_file()
            and len(list(frames_dir.glob("frame_*.jpg"))) == DEMO_FRAME_COUNT
        ):
            return cache_dir

        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(DEMO_FRAME_COUNT):
            arch = _ARCHETYPES[idx % len(_ARCHETYPES)]
            bgr = _render_demo_frame_bgr(idx, DEMO_FRAME_COUNT, arch)
            frame_id = f"frame_{idx + 1:05d}"
            frame_file = frames_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(frame_file), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            generate_frame_thumbnail(frame_file, thumbs_dir / f"{frame_id}.jpg", max_dim=600)

        status = check_ffmpeg()
        if status.available and status.binary_path:
            fps_in = DEMO_FRAME_COUNT / DEMO_DURATION_SECONDS
            cmd = [
                status.binary_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                f"{fps_in:.6f}",
                "-i",
                str(frames_dir / "frame_%05d.jpg"),
                "-t",
                f"{DEMO_DURATION_SECONDS}",
                "-r",
                "4",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not video_path.is_file():
                # Minimal fallback header payload if libx264 unavailable in stripped container
                video_path.write_bytes(b"ftypmp42" + b"\x00" * 1024)
        else:
            video_path.write_bytes(b"ftypmp42" + b"\x00" * 1024)

        marker.write_text("ok\n", encoding="utf-8")
        return cache_dir


def provision_demo_job(
    *,
    uploads_dir: Path,
    jobs_dir: Path,
    frames_dir: Path,
    albums_dir: Path,
    retention_hours: float = 24.0,
) -> dict:
    """Clone the cached sample video + 38 studio frames into a fresh interactive job."""
    started = time.perf_counter()
    cache_dir = uploads_dir.parent / "demo_cache"
    _ensure_demo_cache(cache_dir)

    job_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    expires_at = (now + timedelta(hours=retention_hours)).isoformat()
    created_at = now.isoformat()

    dest_video = uploads_dir / f"{job_id}.mp4"
    shutil.copy2(cache_dir / "sample_demo.mp4", dest_video)

    job_frames_dir = frames_dir / job_id
    job_thumbs_dir = job_frames_dir / "thumbs"
    shutil.copytree(cache_dir / "frames", job_frames_dir)
    shutil.copytree(cache_dir / "thumbs", job_thumbs_dir)

    weights = FireScoreWeights()
    entries: list[dict] = []
    pose_tag_counts: dict[str, int] = {}
    pose_library_tag_counts: dict[str, int] = {}
    gesture_tag_counts: dict[str, int] = {}
    upper_body_tag_counts: dict[str, int] = {}
    gym_fit_tag_counts: dict[str, int] = {}

    for idx in range(DEMO_FRAME_COUNT):
        arch = _ARCHETYPES[idx % len(_ARCHETYPES)]
        filename = f"frame_{idx + 1:05d}.jpg"
        entry = _build_frame_entry(
            idx=idx,
            total=DEMO_FRAME_COUNT,
            arch=arch,
            video_id=job_id,
            filename=filename,
            frame_path=job_frames_dir / filename,
            weights=weights,
        )
        entries.append(entry)

        for key in entry["pose_tags"]["tag_keys"]:
            pose_tag_counts[key] = pose_tag_counts.get(key, 0) + 1
        for pid in entry["pose_library"]["match_ids"]:
            pose_library_tag_counts[pid] = pose_library_tag_counts.get(pid, 0) + 1
        for key in entry["hand_gestures"]["gesture_keys"]:
            gesture_tag_counts[key] = gesture_tag_counts.get(key, 0) + 1
        for key in entry["upper_body_angles"]["tag_keys"]:
            upper_body_tag_counts[key] = upper_body_tag_counts.get(key, 0) + 1
        for key in entry["gym_fit_poses"]["tag_keys"]:
            gym_fit_tag_counts[key] = gym_fit_tag_counts.get(key, 0) + 1

    avg_kept = round(sum(e["quality_score"] for e in entries) / len(entries), 2)
    avg_expr = round(
        sum(e["face_analysis"]["main_face"]["expression"]["expression_appeal_score"] for e in entries)
        / len(entries),
        2,
    )
    avg_jaw = round(
        sum(e["face_analysis"]["main_face"]["jawline"]["jawline_score"] for e in entries) / len(entries),
        2,
    )
    avg_fire = round(sum(e["fire_score_data"]["fire_score"] for e in entries) / len(entries), 2)

    edge_notices = [
        {
            "code": "orientation",
            "severity": "info",
            "message": "🖥️ demo studio clip (1280×720 · 45s showcase)",
        }
    ]

    manifest = {
        "video_id": job_id,
        "output_dir": str(job_frames_dir),
        "video_metadata": {
            "width": DEMO_WIDTH,
            "height": DEMO_HEIGHT,
            "coded_width": DEMO_WIDTH,
            "coded_height": DEMO_HEIGHT,
            "rotation": 0,
            "duration_seconds": DEMO_DURATION_SECONDS,
            "fps": 4.0,
            "codec_name": "h264",
            "orientation": "horizontal",
        },
        "total_frames": DEMO_FRAME_COUNT,
        "fps_frame_count": 165,
        "keyframe_count": 15,
        "resolution_verified": True,
        "was_trimmed": False,
        "trimmed_to_seconds": None,
        "quality_summary": {
            "total_frames": DEMO_EXTRACTED_TOTAL,
            "kept_count": DEMO_FRAME_COUNT,
            "discarded_count": DEMO_EXTRACTED_TOTAL - DEMO_FRAME_COUNT,
            "discard_breakdown": {"duplicate_cluster": 96, "blurry": 28, "underexposed": 18},
            "cluster_count": 19,
            "average_kept_score": avg_kept,
        },
        "face_summary": {
            "faces_detected_frames": DEMO_FRAME_COUNT,
            "no_face_frames": 0,
            "multi_person_frames": 0,
            "average_expression_appeal": avg_expr,
            "average_jawline_score": avg_jaw,
        },
        "pose_summary": {
            "poses_detected_frames": DEMO_FRAME_COUNT,
            "pose_tag_counts": pose_tag_counts,
            "pose_library_tag_counts": pose_library_tag_counts,
        },
        "hand_summary": {
            "hands_detected_frames": sum(1 for e in entries if e["hand_gestures"]["has_hands"]),
            "gesture_tag_counts": gesture_tag_counts,
        },
        "upper_body_summary": {
            "upper_body_tag_counts": upper_body_tag_counts,
            "gym_fit_tag_counts": gym_fit_tag_counts,
        },
        "fire_summary": {
            "average_fire_score": avg_fire,
            "fire_weights": asdict(weights),
        },
        "edge_notices": edge_notices,
        "analysis_cached": True,
        "analysis_cached_at": created_at,
        "biometric_templates_stored": False,
        "face_data_ephemeral": True,
        "frames": entries,
    }
    (job_frames_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build real curated album through query_album_frames so regenerate / ZIP / sections match 100%
    from services.scoring import AlbumQuerySpec

    album_obj = query_album_frames(
        job_id=job_id,
        kept_manifest_frames=entries,
        spec=AlbumQuerySpec(
            poses=[],
            expressions=[],
            custom_text="main character energy",
            match_mode="OR",
            limit=38,
            album_title="Judge Demo Studio Picks ✨",
            enforce_diversity=True,
            strictness=40.0,
        ),
        embeddings_cache_path=job_frames_dir / "clip_embeddings.npz",
        use_llm=False,
    )
    album_dict = album_obj.to_dict()
    (albums_dir / f"{album_obj.album_id}.json").write_text(
        json.dumps(album_dict, indent=2),
        encoding="utf-8",
    )

    elapsed = round(max(0.8, time.perf_counter() - started), 2)
    video_size = dest_video.stat().st_size

    upload_payload = {
        "job_id": job_id,
        "filename": "fravi_demo_studio_45s.mp4",
        "stored_filename": f"{job_id}.mp4",
        "format": "mp4",
        "size_bytes": video_size,
        "content_type": "video/mp4",
        "status": "completed",
        "message": "Demo clip loaded with instant AI analysis ⚡",
        "created_at": created_at,
        "expires_at": expires_at,
        "privacy_notice": "ur video stays private — auto-deletes after 24h",
    }

    progress_payload = {
        "job_id": job_id,
        "status": "completed",
        "progress": 100,
        "message": f"found {DEMO_FRAME_COUNT} crisp bangers from 45s demo video 🔥",
        "frames_extracted": DEMO_EXTRACTED_TOTAL,
        "fps_frame_count": 165,
        "keyframe_count": 15,
        "kept_frames": DEMO_FRAME_COUNT,
        "discarded_frames": DEMO_EXTRACTED_TOTAL - DEMO_FRAME_COUNT,
        "discard_breakdown": dict(manifest["quality_summary"]["discard_breakdown"]),  # type: ignore[index]
        "average_kept_score": avg_kept,
        "faces_detected_frames": DEMO_FRAME_COUNT,
        "no_face_frames": 0,
        "poses_detected_frames": DEMO_FRAME_COUNT,
        "average_expression_appeal": avg_expr,
        "average_jawline_score": avg_jaw,
        "average_fire_score": avg_fire,
        "sample_fps": 4.0,
        "image_format": "jpg",
        "video_resolution": {"width": DEMO_WIDTH, "height": DEMO_HEIGHT},
        "orientation": "horizontal",
        "duration_seconds": DEMO_DURATION_SECONDS,
        "was_trimmed": False,
        "trimmed_to_seconds": None,
        "multi_person_frames": 0,
        "edge_notices": edge_notices,
        "resolution_verified": True,
        "queue_backend": "demo_cache",
        "compute_device": get_device_label(),
        "cancelled": False,
        "can_retry": False,
        "elapsed_seconds": elapsed,
        "error": None,
    }

    job_record = {
        "job_id": job_id,
        "original_filename": "fravi_demo_studio_45s.mp4",
        "stored_filename": f"{job_id}.mp4",
        "stored_path": str(dest_video),
        "format": "mp4",
        "size_bytes": video_size,
        "content_type": "video/mp4",
        "status": "completed",
        "created_at": created_at,
        "expires_at": expires_at,
        "extraction": progress_payload,
        "last_extract_options": {
            "sample_fps": 4.0,
            "include_keyframes": True,
            "image_format": "jpg",
        },
    }
    (jobs_dir / f"{job_id}.json").write_text(json.dumps(job_record, indent=2), encoding="utf-8")

    return {
        "upload": upload_payload,
        "progress": progress_payload,
        "manifest": manifest,
        "album": album_dict,
    }
