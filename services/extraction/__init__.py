"""Video and frame extraction service backed by FFmpeg."""

from __future__ import annotations

from .ffmpeg_extractor import (
    MAX_VIDEO_DURATION_SECONDS,
    CorruptedVideoError,
    ExtractedFrame,
    ExtractionResult,
    FFmpegStatus,
    VideoMetadata,
    check_ffmpeg,
    compute_orientation,
    extract_frames,
    probe_video,
    read_image_dimensions,
)

__all__ = [
    "CorruptedVideoError",
    "ExtractedFrame",
    "ExtractionResult",
    "FFmpegStatus",
    "MAX_VIDEO_DURATION_SECONDS",
    "VideoMetadata",
    "check_ffmpeg",
    "compute_orientation",
    "extract_frames",
    "probe_video",
    "read_image_dimensions",
]
