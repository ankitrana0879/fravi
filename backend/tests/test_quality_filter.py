"""Unit tests for technical quality scoring and perceptual-hash deduplication."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from services.scoring import evaluate_frame_quality, filter_and_cluster_frames


def _make_sharp_scene(width: int = 640, height: int = 360) -> np.ndarray:
    """Create a rich, high-contrast synthetic scene with varied edges and textures."""
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    # Checkerboard & geometric shapes for crisp multi-directional edges
    for y in range(40, height - 40, 32):
        for x in range(40, width - 40, 32):
            color = (210, 195, 175) if ((x + y) // 32) % 2 == 0 else (55, 70, 95)
            cv2.rectangle(img, (x, y), (x + 28, y + 28), color, -1)
    cv2.circle(img, (width // 2, height // 2), 70, (235, 160, 40), 4)
    cv2.putText(
        img, "FRAVI", (width // 2 - 60, height // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (245, 245, 245), 3
    )
    return img


def test_quality_scores_detect_defects(tmp_path: Path) -> None:
    sharp = _make_sharp_scene()
    sharp_path = tmp_path / "sharp.png"
    cv2.imwrite(str(sharp_path), sharp)

    # 1. Gaussian blur
    blurred = cv2.GaussianBlur(sharp, (25, 25), 7.0)
    blur_path = tmp_path / "blur.png"
    cv2.imwrite(str(blur_path), blurred)

    # 2. Horizontal motion blur (25px linear kernel)
    kernel = np.zeros((25, 25), dtype=np.float32)
    kernel[12, :] = 1.0 / 25.0
    motion_blurred = cv2.filter2D(sharp, -1, kernel)
    motion_path = tmp_path / "motion.png"
    cv2.imwrite(str(motion_path), motion_blurred)

    # 3. Underexposed & Overexposed
    dark = np.clip(sharp * 0.08, 0, 255).astype(np.uint8)
    dark_path = tmp_path / "dark.png"
    cv2.imwrite(str(dark_path), dark)

    bright = np.clip(sharp * 0.2 + 215, 0, 255).astype(np.uint8)
    bright_path = tmp_path / "bright.png"
    cv2.imwrite(str(bright_path), bright)

    # 4. Heavy sensor noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 42.0, size=sharp.shape)
    noisy = np.clip(sharp.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    noisy_path = tmp_path / "noisy.png"
    cv2.imwrite(str(noisy_path), noisy)

    # 5. Heavy JPEG compression artifacts (quality=3)
    compressed_path = tmp_path / "compressed.jpg"
    cv2.imwrite(str(compressed_path), sharp, [int(cv2.IMWRITE_JPEG_QUALITY), 3])

    sharp_score, sharp_m, _ = evaluate_frame_quality(sharp_path)
    blur_score, blur_m, _ = evaluate_frame_quality(blur_path)
    motion_score, motion_m, _ = evaluate_frame_quality(motion_path)
    dark_score, dark_m, _ = evaluate_frame_quality(dark_path)
    bright_score, bright_m, _ = evaluate_frame_quality(bright_path)
    noisy_score, noisy_m, _ = evaluate_frame_quality(noisy_path)
    comp_score, comp_m, _ = evaluate_frame_quality(compressed_path)

    assert sharp_score >= 70.0
    assert blur_m.laplacian_variance < sharp_m.laplacian_variance * 0.1
    assert blur_m.blur_score < sharp_m.blur_score
    assert blur_score < sharp_score

    assert motion_m.motion_blur_score < sharp_m.motion_blur_score
    assert motion_score < sharp_score

    assert dark_m.exposure_status == "underexposed"
    assert dark_score < 40.0
    assert bright_m.exposure_status == "overexposed"
    assert bright_score < 40.0

    assert noisy_m.noise_score < sharp_m.noise_score
    assert noisy_m.noise_sigma > sharp_m.noise_sigma

    assert comp_m.compression_score < sharp_m.compression_score
    assert comp_m.blockiness_ratio > sharp_m.blockiness_ratio


def test_perceptual_clustering_keeps_sharpest_and_discards_bad(tmp_path: Path) -> None:
    sharp = _make_sharp_scene()
    slightly_soft = cv2.GaussianBlur(sharp, (3, 3), 0.7)
    very_blurry = cv2.GaussianBlur(sharp, (25, 25), 8.0)

    # Second distinct scene (inverted pattern + triangle)
    scene2 = np.full((360, 640, 3), 85, dtype=np.uint8)
    cv2.rectangle(scene2, (60, 60), (260, 300), (220, 90, 60), -1)
    cv2.circle(scene2, (480, 180), 90, (70, 210, 190), -1)
    cv2.line(scene2, (40, 320), (600, 40), (240, 240, 240), 5)

    p_soft = tmp_path / "f1_soft.png"
    p_sharp = tmp_path / "f2_sharp.png"
    p_blurry = tmp_path / "f3_blurry.png"
    p_scene2 = tmp_path / "f4_scene2.png"

    cv2.imwrite(str(p_soft), slightly_soft)
    cv2.imwrite(str(p_sharp), sharp)
    cv2.imwrite(str(p_blurry), very_blurry)
    cv2.imwrite(str(p_scene2), scene2)

    assessments, summary = filter_and_cluster_frames(
        [
            ("frame_00001", p_soft),
            ("frame_00002", p_sharp),
            ("frame_00003", p_blurry),
            ("frame_00004", p_scene2),
        ]
    )

    assert summary.total_frames == 4
    assert summary.kept_count == 2
    assert summary.discarded_count == 2
    assert summary.cluster_count == 2

    # Cluster 1 must keep the sharper frame_00002 and mark frame_00001 as near_duplicate.
    assert assessments["frame_00002"].kept is True
    assert assessments["frame_00001"].kept is False
    assert assessments["frame_00001"].discard_reason == "near_duplicate"
    assert assessments["frame_00001"].duplicate_of == "frame_00002"

    # Very blurry frame is discarded before clustering.
    assert assessments["frame_00003"].kept is False
    assert assessments["frame_00003"].discard_reason == "blurry"

    # Distinct scene is kept in its own cluster.
    assert assessments["frame_00004"].kept is True
    assert 0.0 <= assessments["frame_00004"].quality_score <= 100.0
