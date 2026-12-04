"""Focused unit tests for FFmpeg frame extraction helpers and edge cases."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from services.extraction import (
    CorruptedVideoError,
    check_ffmpeg,
    compute_orientation,
    extract_frames,
    probe_video,
    read_image_dimensions,
)
from services.extraction.ffmpeg_extractor import _parse_rate


def test_compute_orientation_variants() -> None:
    assert compute_orientation(1080, 1920) == "vertical"
    assert compute_orientation(1920, 1080) == "horizontal"
    assert compute_orientation(1080, 1080) == "square"
    assert compute_orientation(0, 0) == "square"


def test_parse_rate_handles_ntsc_and_invalid_values() -> None:
    assert abs(_parse_rate("30000/1001") - 29.97002997) < 1e-4
    assert _parse_rate("24/1") == 24.0
    assert _parse_rate("0/0") == 0.0
    assert _parse_rate(None) == 0.0
    assert _parse_rate("not-a-rate") == 0.0


def test_read_image_dimensions_png_jpeg_and_corrupt(tmp_path: Path) -> None:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    png_path = tmp_path / "sample.png"
    jpg_path = tmp_path / "sample.jpg"
    corrupt_path = tmp_path / "corrupt.bin"

    cv2.imwrite(str(png_path), img)
    cv2.imwrite(str(jpg_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    corrupt_path.write_bytes(b"invalid-header-bytes")

    assert read_image_dimensions(png_path) == (640, 360)
    assert read_image_dimensions(jpg_path) == (640, 360)
    with pytest.raises(ValueError):
        read_image_dimensions(corrupt_path)


def test_extract_frames_input_validation_and_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError):
        probe_video(missing)

    with pytest.raises(ValueError):
        extract_frames(
            video_path=missing,
            output_dir=tmp_path / "out",
            video_id="bad_fps",
            sample_fps=0,
        )

    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not-valid-video")
    with pytest.raises(CorruptedVideoError):
        probe_video(bad_mp4)

    status = check_ffmpeg()
    assert status.available and status.binary_path

    valid_mp4 = tmp_path / "clip.mp4"
    cmd = [
        status.binary_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=480x270:rate=24",
        "-t",
        "1.0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(valid_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0

    out_dir = tmp_path / "frames_out"
    res = extract_frames(
        video_path=valid_mp4,
        output_dir=out_dir,
        video_id="unitjob",
        sample_fps=2.0,
        include_keyframes=True,
        image_format="jpg",
    )
    assert res.resolution_verified is True
    assert res.video_metadata.orientation == "horizontal"
    assert len(res.frames) >= 2
    manifest = res.to_manifest_dict()
    assert manifest["video_id"] == "unitjob"
    assert Path(res.manifest_path).name == "manifest.json"
