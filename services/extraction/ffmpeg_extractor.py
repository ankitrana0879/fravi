"""FFmpeg video probing, native-resolution frame extraction, and image verification."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from services.queue.job_queue import JobCancelledError

ImageFormat = Literal["png", "jpg"]
OrientationType = Literal["vertical", "horizontal", "square"]
ProgressCallback = Callable[[str, int, str, int], None]


def _default_max_duration() -> float:
    default = "60.0" if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1" else "90.0"
    return float(os.environ.get("FRAVI_MAX_DURATION_SECONDS", default))


MAX_VIDEO_DURATION_SECONDS = _default_max_duration()
MAX_FRAMES_PER_VIDEO = max(
    10,
    int(
        os.environ.get(
            "FRAVI_MAX_FRAMES_PER_VIDEO",
            "12" if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1" else "120",
        )
    ),
)
FFMPEG_THREADS = max(1, int(os.environ.get("FRAVI_FFMPEG_THREADS", "1")))
MAX_CONCURRENT_FFMPEG = max(1, int(os.environ.get("FRAVI_MAX_CONCURRENT_FFMPEG", "1")))
_FFMPEG_SEMAPHORE = threading.Semaphore(MAX_CONCURRENT_FFMPEG)
_SHOWINFO_RE = re.compile(r"n:\s*(\d+).*?pts_time:([0-9]+(?:\.[0-9]+)?).*?s:(\d+)x(\d+)")


class CorruptedVideoError(RuntimeError):
    """Raised when an uploaded video has a corrupted container or zero readable frames."""


def compute_orientation(width: int, height: int) -> OrientationType:
    """Classify upright video geometry as vertical, horizontal, or square."""
    if height > width:
        return "vertical"
    if width > height:
        return "horizontal"
    return "square"


@dataclass(frozen=True)
class FFmpegStatus:
    """Represents whether FFmpeg and FFprobe binaries are available."""

    available: bool
    binary_path: str | None
    ffprobe_path: str | None
    version: str | None


@dataclass(frozen=True)
class VideoMetadata:
    """Native stream metadata probed from a source video file."""

    width: int
    height: int
    coded_width: int
    coded_height: int
    rotation: int
    duration_seconds: float
    fps: float
    codec_name: str
    orientation: OrientationType = "horizontal"


@dataclass(frozen=True)
class ExtractedFrame:
    """Metadata for a single extracted frame saved at native resolution."""

    frame_id: str
    video_id: str
    filename: str
    path: str
    timestamp_seconds: float
    width: int
    height: int
    format: str
    sample_type: str
    is_keyframe: bool
    size_bytes: int


@dataclass(frozen=True)
class ExtractionResult:
    """Summary returned after extracting and verifying frames for a video."""

    video_id: str
    output_dir: str
    manifest_path: str
    video_metadata: VideoMetadata
    frames: list[ExtractedFrame]
    fps_frame_count: int
    keyframe_count: int
    resolution_verified: bool
    was_trimmed: bool = False
    trimmed_to_seconds: float | None = None

    def to_manifest_dict(self) -> dict[str, object]:
        """Serialize the extraction result for JSON persistence."""
        return {
            "video_id": self.video_id,
            "output_dir": self.output_dir,
            "video_metadata": asdict(self.video_metadata),
            "total_frames": len(self.frames),
            "fps_frame_count": self.fps_frame_count,
            "keyframe_count": self.keyframe_count,
            "resolution_verified": self.resolution_verified,
            "was_trimmed": self.was_trimmed,
            "trimmed_to_seconds": self.trimmed_to_seconds,
            "frames": [asdict(frame) for frame in self.frames],
        }


def _find_binary(name: str) -> str | None:
    """Locate a binary on PATH or common Windows WinGet package links."""
    found = shutil.which(name)
    if found:
        return found

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_link = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
            if winget_link.is_file():
                return str(winget_link)

            packages_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if packages_dir.is_dir():
                for candidate in packages_dir.glob(f"*FFmpeg*/**/bin/{name}.exe"):
                    if candidate.is_file():
                        return str(candidate)

    return None


def check_ffmpeg() -> FFmpegStatus:
    """Check if `ffmpeg` and `ffprobe` binaries are installed and callable."""
    ffmpeg_path = _find_binary("ffmpeg")
    ffprobe_path = _find_binary("ffprobe")
    if not ffmpeg_path:
        return FFmpegStatus(
            available=False,
            binary_path=None,
            ffprobe_path=ffprobe_path,
            version=None,
        )

    try:
        result = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        first_line = (result.stdout or "").splitlines()[0] if result.stdout else None
        return FFmpegStatus(
            available=result.returncode == 0 and ffprobe_path is not None,
            binary_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            version=first_line,
        )
    except (OSError, subprocess.SubprocessError):
        return FFmpegStatus(
            available=False,
            binary_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            version=None,
        )


def _require_binaries() -> tuple[str, str]:
    status = check_ffmpeg()
    if not status.binary_path or not status.ffprobe_path or not status.available:
        raise RuntimeError("FFmpeg and FFprobe are required for frame extraction. Ensure both are installed.")
    return status.binary_path, status.ffprobe_path


def _parse_rate(raw_rate: str | None) -> float:
    if not raw_rate or raw_rate == "0/0":
        return 0.0
    try:
        return float(Fraction(raw_rate))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect a video's native resolution, rotation, duration, FPS, and codec via FFprobe."""
    _, ffprobe_path = _require_binaries()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,duration,codec_name:stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or "unknown error"
        raise CorruptedVideoError(f"oof, this video file looks corrupted or unreadable 🧩 ({err})")

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise CorruptedVideoError("oof, no readable video stream found in this file 🧩 try re-exporting it!")

    stream = streams[0]
    coded_width = int(stream["width"])
    coded_height = int(stream["height"])

    rotation = 0
    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            rotation = int(round(float(side_data["rotation"])))
            break
    if rotation == 0 and stream.get("tags", {}).get("rotate") is not None:
        rotation = int(round(float(stream["tags"]["rotate"])))

    # FFmpeg auto-rotates decoded frames by default so upright output swaps dimensions on 90/270 deg.
    if abs(rotation) % 180 == 90:
        native_width, native_height = coded_height, coded_width
    else:
        native_width, native_height = coded_width, coded_height

    duration = float(stream.get("duration") or payload.get("format", {}).get("duration") or 0.0)
    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate"))

    return VideoMetadata(
        width=native_width,
        height=native_height,
        coded_width=coded_width,
        coded_height=coded_height,
        rotation=rotation,
        duration_seconds=round(duration, 6),
        fps=round(fps, 4),
        codec_name=str(stream.get("codec_name") or "unknown"),
        orientation=compute_orientation(native_width, native_height),
    )


def read_image_dimensions(image_path: Path) -> tuple[int, int]:
    """Read pixel (width, height) directly from a PNG or JPEG header."""
    with image_path.open("rb") as fh:
        header = fh.read(24)
        if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
            width, height = struct.unpack(">II", header[16:24])
            return int(width), int(height)

        if header[:2] == b"\xff\xd8":
            fh.seek(2)
            while True:
                marker_prefix = fh.read(1)
                if not marker_prefix:
                    break
                if marker_prefix != b"\xff":
                    continue
                marker = fh.read(1)
                while marker == b"\xff":
                    marker = fh.read(1)
                if not marker:
                    break
                code = marker[0]
                if code in (0xD8, 0xD9, 0x01) or (0xD0 <= code <= 0xD7):
                    continue
                seg_len_bytes = fh.read(2)
                if len(seg_len_bytes) < 2:
                    break
                seg_len = struct.unpack(">H", seg_len_bytes)[0]
                if code in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    sof = fh.read(5)
                    if len(sof) < 5:
                        break
                    height, width = struct.unpack(">HH", sof[1:5])
                    return int(width), int(height)
                fh.seek(max(0, seg_len - 2), os.SEEK_CUR)

    raise ValueError(f"Unsupported or corrupt image header: {image_path}")


def _codec_args(image_format: ImageFormat) -> list[str]:
    if image_format == "png":
        # Fast lossless compression level 1 cuts 1080p PNG write time by ~3x while staying 100% lossless
        return ["-c:v", "png", "-compression_level", "1"]
    if image_format == "jpg":
        q = "3" if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1" else "1"
        return ["-c:v", "mjpeg", "-q:v", q, "-qmin", q, "-qmax", q]
    raise ValueError(f"Unsupported image format: {image_format}")


def _run_ffmpeg_fast_seek_pass(
    ffmpeg_path: str,
    video_path: Path,
    output_dir: Path,
    image_format: ImageFormat,
    effective_duration: float,
    target_count: int,
    on_progress_step: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[tuple[Path, float]]:
    """Extract evenly spaced frames in ONE FFmpeg command via input-side `-ss` seeking."""
    count = max(8, min(14, target_count))
    start_ts = min(0.15, effective_duration * 0.05)
    end_ts = max(start_ts + 0.1, effective_duration - 0.15)
    span = max(0.1, end_ts - start_ts)

    cmd: list[str] = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        str(FFMPEG_THREADS),
    ]
    planned: list[tuple[Path, float]] = []
    for idx in range(count):
        ts = start_ts + (span * idx / max(1, count - 1))
        out_path = output_dir / f"fps_{idx + 1:06d}.{image_format}"
        planned.append((out_path, round(ts, 6)))
        cmd.extend(["-skip_loop_filter", "all", "-ss", f"{ts:.3f}", "-i", str(video_path)])

    codec = _codec_args(image_format)
    for idx, (out_path, _) in enumerate(planned):
        cmd.extend(["-map", f"{idx}:v:0", "-an", "-sn", "-dn", "-frames:v", "1", *codec, str(out_path)])

    if on_progress_step:
        on_progress_step(0.15, 0)

    with _FFMPEG_SEMAPHORE:
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Extraction cancelled by user.")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise JobCancelledError("Extraction cancelled by user.")
            done_now = sum(1 for p, _ in planned if p.is_file() and p.stat().st_size > 0)
            if on_progress_step:
                on_progress_step(max(0.15, min(0.95, done_now / float(count))), done_now)
            threading.Event().wait(0.35)

    results = [(p, ts) for p, ts in planned if p.is_file() and p.stat().st_size > 0]
    if on_progress_step:
        on_progress_step(1.0, len(results))
    return results


def _run_ffmpeg_pass(
    ffmpeg_path: str,
    video_path: Path,
    vf_filter: str,
    output_pattern: Path,
    image_format: ImageFormat,
    duration_seconds: float,
    on_ffmpeg_progress: Callable[[float, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    trim_seconds: float | None = None,
    max_frames: int | None = None,
) -> list[tuple[Path, float]]:
    """Run one FFmpeg extraction pass with bounded threads and cancellation support."""
    if cancel_event and cancel_event.is_set():
        raise JobCancelledError("Extraction cancelled by user.")

    trim_args = ["-t", f"{trim_seconds:.3f}"] if trim_seconds and trim_seconds > 0 else []
    max_frame_args = ["-frames:v", str(max_frames)] if max_frames and max_frames > 0 else []
    effective_duration = (
        min(duration_seconds, trim_seconds) if trim_seconds and duration_seconds > 0 else duration_seconds
    )

    is_lightweight = os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1"
    fast_decode_args = ["-skip_loop_filter", "all"] if is_lightweight else []

    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-y",
        "-threads",
        str(FFMPEG_THREADS),
        "-filter_threads",
        str(FFMPEG_THREADS),
        *fast_decode_args,
        *trim_args,
        "-i",
        str(video_path),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        vf_filter,
        "-fps_mode",
        "vfr",
        *max_frame_args,
        *_codec_args(image_format),
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_pattern),
    ]

    with _FFMPEG_SEMAPHORE:
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Extraction cancelled by user.")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        timestamps_by_index: dict[int, float] = {}
        stderr_lines: list[str] = []

        def _read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)
                match = _SHOWINFO_RE.search(line)
                if match:
                    frame_num = int(match.group(1))
                    pts_time = float(match.group(2))
                    timestamps_by_index[frame_num] = pts_time

        stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
        stderr_thread.start()

        current_frames = 0
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                stderr_thread.join(timeout=2)
                raise JobCancelledError("Extraction cancelled during frame decode.")

            line = raw_line.strip()
            if line.startswith("frame="):
                try:
                    current_frames = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("out_time_us="):
                if on_ffmpeg_progress and effective_duration > 0:
                    try:
                        out_us = int(line.split("=", 1)[1].strip())
                        ratio = min(1.0, max(0.0, (out_us / 1_000_000.0) / effective_duration))
                        on_ffmpeg_progress(ratio, current_frames)
                    except ValueError:
                        pass
            elif line == "progress=end" and on_ffmpeg_progress:
                on_ffmpeg_progress(1.0, current_frames)

        stderr_thread.join(timeout=5)
        return_code = proc.wait()
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Extraction cancelled by user.")
        if return_code != 0:
            tail = "".join(stderr_lines[-15:]).strip()
            raise CorruptedVideoError(
                f"oof, FFmpeg couldn't decode parts of this clip 🧩 ({tail or f'exit {return_code}'})"
            )

    ext = image_format
    files = sorted(output_pattern.parent.glob(f"{output_pattern.stem.split('%')[0]}*.{ext}"))
    results: list[tuple[Path, float]] = []
    for idx, file_path in enumerate(files):
        pts = timestamps_by_index.get(idx, 0.0)
        results.append((file_path, round(pts, 6)))

    return results


def extract_frames(
    video_path: Path,
    output_dir: Path,
    video_id: str,
    sample_fps: float = 4.0,
    include_keyframes: bool = True,
    image_format: ImageFormat = "png",
    on_progress: ProgressCallback | None = None,
    on_metadata: Callable[[VideoMetadata], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_duration_seconds: float | None = None,
) -> ExtractionResult:
    """Extract native-resolution frames at `sample_fps` and keyframes in parallel.

    Caps extremely long videos to `max_duration_seconds` (default 90s) and checks for
    zero-frame / corrupted media streams.
    """
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0.")
    if cancel_event and cancel_event.is_set():
        raise JobCancelledError("Extraction cancelled by user.")

    ffmpeg_path, _ = _require_binaries()

    if on_progress:
        on_progress("probing", 5, "checking ur clip's specs…", 0)

    metadata = probe_video(video_path)
    if on_metadata:
        on_metadata(metadata)

    cap_seconds = MAX_VIDEO_DURATION_SECONDS if max_duration_seconds is None else max_duration_seconds
    was_trimmed = bool(cap_seconds > 0 and metadata.duration_seconds > cap_seconds)
    trim_to = round(cap_seconds, 2) if was_trimmed else None

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = image_format

    with tempfile.TemporaryDirectory(prefix=f"fravi_{video_id}_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        fps_dir = tmp_dir / "fps"
        key_dir = tmp_dir / "keyframes"
        fps_dir.mkdir()
        key_dir.mkdir()

        if on_progress:
            msg = (
                f"marathon clip trimmed to first {int(cap_seconds)}s — pulling frames…"
                if was_trimmed
                else "pulling frames & keyframes in parallel…"
            )
            on_progress("extracting_fps", 12, msg, 0)

        is_lightweight = os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1"
        run_keyframes = include_keyframes and not is_lightweight

        progress_state = {
            "fps_ratio": 0.0,
            "key_ratio": 0.0 if run_keyframes else 1.0,
            "fps_n": 0,
            "key_n": 0,
        }
        prog_lock = threading.Lock()

        def _emit_combined() -> None:
            if not on_progress:
                return
            with prog_lock:
                combined = (
                    0.70 * progress_state["fps_ratio"] + 0.30 * progress_state["key_ratio"]
                    if run_keyframes
                    else progress_state["fps_ratio"]
                )
                seen = int(progress_state["fps_n"] + progress_state["key_n"])
            pct = 12 + int(combined * 76)
            on_progress("extracting_fps", pct, "pulling native frames…", seen)

        def _fps_cb(ratio: float, frames_seen: int) -> None:
            with prog_lock:
                progress_state["fps_ratio"] = ratio
                progress_state["fps_n"] = frames_seen
            _emit_combined()

        def _key_cb(ratio: float, frames_seen: int) -> None:
            with prog_lock:
                progress_state["key_ratio"] = ratio
                progress_state["key_n"] = frames_seen
            _emit_combined()

        effective_duration = (
            min(metadata.duration_seconds, cap_seconds)
            if cap_seconds > 0 and metadata.duration_seconds > 0
            else metadata.duration_seconds
        )
        # Cap sampling so we never exceed MAX_FRAMES_PER_VIDEO on long clips
        effective_sample_fps = sample_fps
        if effective_duration > 0 and effective_duration * sample_fps > MAX_FRAMES_PER_VIDEO:
            effective_sample_fps = max(0.25, (MAX_FRAMES_PER_VIDEO * 0.95) / effective_duration)

        fps_cap = MAX_FRAMES_PER_VIDEO
        key_cap = max(12, MAX_FRAMES_PER_VIDEO // 3)

        if is_lightweight and effective_duration > 3.0 and not run_keyframes:
            target_n = min(
                MAX_FRAMES_PER_VIDEO,
                max(10, int(round(effective_duration * min(sample_fps, 2.0)))),
            )
            fps_frames = _run_ffmpeg_fast_seek_pass(
                ffmpeg_path=ffmpeg_path,
                video_path=video_path,
                output_dir=fps_dir,
                image_format=image_format,
                effective_duration=effective_duration,
                target_count=target_n,
                on_progress_step=_fps_cb,
                cancel_event=cancel_event,
            )
            key_frames = []
            if len(fps_frames) < 4:
                fps_frames = _run_ffmpeg_pass(
                    ffmpeg_path=ffmpeg_path,
                    video_path=video_path,
                    vf_filter=f"fps={effective_sample_fps:.4f},showinfo",
                    output_pattern=fps_dir / f"fps_%06d.{ext}",
                    image_format=image_format,
                    duration_seconds=metadata.duration_seconds,
                    on_ffmpeg_progress=_fps_cb,
                    cancel_event=cancel_event,
                    trim_seconds=trim_to,
                    max_frames=fps_cap,
                )
        elif run_keyframes and MAX_CONCURRENT_FFMPEG >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_fps = pool.submit(
                    _run_ffmpeg_pass,
                    ffmpeg_path,
                    video_path,
                    f"fps={effective_sample_fps:.4f},showinfo",
                    fps_dir / f"fps_%06d.{ext}",
                    image_format,
                    metadata.duration_seconds,
                    _fps_cb,
                    cancel_event,
                    trim_to,
                    fps_cap,
                )
                fut_key = pool.submit(
                    _run_ffmpeg_pass,
                    ffmpeg_path,
                    video_path,
                    "select='eq(pict_type,I)',showinfo",
                    key_dir / f"key_%06d.{ext}",
                    image_format,
                    metadata.duration_seconds,
                    _key_cb,
                    cancel_event,
                    trim_to,
                    key_cap,
                )
                fps_frames = fut_fps.result()
                key_frames = fut_key.result()
        else:
            fps_frames = _run_ffmpeg_pass(
                ffmpeg_path=ffmpeg_path,
                video_path=video_path,
                vf_filter=f"fps={effective_sample_fps:.4f},showinfo",
                output_pattern=fps_dir / f"fps_%06d.{ext}",
                image_format=image_format,
                duration_seconds=metadata.duration_seconds,
                on_ffmpeg_progress=_fps_cb,
                cancel_event=cancel_event,
                trim_seconds=trim_to,
                max_frames=fps_cap,
            )
            if run_keyframes:
                key_frames = _run_ffmpeg_pass(
                    ffmpeg_path=ffmpeg_path,
                    video_path=video_path,
                    vf_filter="select='eq(pict_type,I)',showinfo",
                    output_pattern=key_dir / f"key_%06d.{ext}",
                    image_format=image_format,
                    duration_seconds=metadata.duration_seconds,
                    on_ffmpeg_progress=_key_cb,
                    cancel_event=cancel_event,
                    trim_seconds=trim_to,
                    max_frames=key_cap,
                )
            else:
                key_frames = []

        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Extraction cancelled by user.")

        if on_progress:
            on_progress(
                "verifying",
                90,
                "verifying native resolution…",
                len(fps_frames) + len(key_frames),
            )

        merged: list[dict[str, Any]] = [
            {
                "src": path,
                "timestamp": ts,
                "sample_type": "fps",
                "is_keyframe": False,
            }
            for path, ts in fps_frames
        ]

        for key_path, key_ts in key_frames:
            matched = next(
                (item for item in merged if abs(float(item["timestamp"]) - key_ts) < 0.01),
                None,
            )
            if matched is not None:
                matched["is_keyframe"] = True
                matched["sample_type"] = "fps+keyframe"
            else:
                merged.append(
                    {
                        "src": key_path,
                        "timestamp": key_ts,
                        "sample_type": "keyframe",
                        "is_keyframe": True,
                    }
                )

        merged.sort(key=lambda item: float(item["timestamp"]))
        if len(merged) > MAX_FRAMES_PER_VIDEO:
            step = len(merged) / float(MAX_FRAMES_PER_VIDEO)
            merged = [merged[int(i * step)] for i in range(MAX_FRAMES_PER_VIDEO)]

        def _finalize_one(idx: int, item: dict[str, Any]) -> ExtractedFrame:
            src_path = Path(str(item["src"]))
            frame_id = f"frame_{idx:05d}"
            filename = f"{frame_id}.{ext}"
            dest_path = output_dir / filename
            shutil.move(str(src_path), str(dest_path))

            actual_w, actual_h = read_image_dimensions(dest_path)
            if actual_w != metadata.width or actual_h != metadata.height:
                raise RuntimeError(
                    f"Resolution mismatch on {filename}: expected "
                    f"{metadata.width}x{metadata.height}, got {actual_w}x{actual_h}."
                )

            return ExtractedFrame(
                frame_id=frame_id,
                video_id=video_id,
                filename=filename,
                path=str(dest_path),
                timestamp_seconds=float(item["timestamp"]),
                width=actual_w,
                height=actual_h,
                format=image_format,
                sample_type=str(item["sample_type"]),
                is_keyframe=bool(item["is_keyframe"]),
                size_bytes=dest_path.stat().st_size,
            )

        def _iter_finalized_frames() -> Iterator[ExtractedFrame]:
            for idx, item in enumerate(merged, start=1):
                if cancel_event and cancel_event.is_set():
                    raise JobCancelledError("Extraction cancelled by user.")
                yield _finalize_one(idx, item)

        extracted_frames = list(_iter_finalized_frames())

    if not extracted_frames:
        raise CorruptedVideoError(
            "oof, zero readable video frames could be decoded 🧩 try re-exporting from ur camera roll!"
        )

    result = ExtractionResult(
        video_id=video_id,
        output_dir=str(output_dir),
        manifest_path=str(output_dir / "manifest.json"),
        video_metadata=metadata,
        frames=extracted_frames,
        fps_frame_count=len(fps_frames),
        keyframe_count=len(key_frames),
        resolution_verified=True,
        was_trimmed=was_trimmed,
        trimmed_to_seconds=trim_to,
    )

    Path(result.manifest_path).write_text(
        json.dumps(result.to_manifest_dict(), indent=2),
        encoding="utf-8",
    )

    if on_progress:
        on_progress(
            "completed",
            100,
            f"pulled {len(extracted_frames)} native {metadata.width}×{metadata.height} frames",
            len(extracted_frames),
        )

    return result
