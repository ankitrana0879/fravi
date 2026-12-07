"""Shared runtime helpers: thread-local MediaPipe model caching, fast inference resize, and thumbnails."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, TypeVar

import cv2
import numpy as np

T = TypeVar("T")

_THREAD_LOCAL = threading.local()
_INIT_LOCK = threading.Lock()


def optimal_analysis_workers(cap: int = 8) -> int:
    """Choose a balanced worker count for CPU-bound MediaPipe/OpenCV threads."""
    if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1":
        return 1
    cpus = os.cpu_count() or 4
    return max(2, min(cap, max(2, cpus // 2)))


def get_cached_thread_resource(cache_key: tuple[object, ...], factory: Callable[[], T]) -> T:
    """Return a cached resource bound to the current worker thread, creating it once."""
    cache: dict[tuple[object, ...], object] | None = getattr(_THREAD_LOCAL, "resources", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.resources = cache

    if cache_key not in cache:
        # Serialize first-time TFLite graph creation across threads for safety
        with _INIT_LOCK:
            cache[cache_key] = factory()
    return cache[cache_key]  # type: ignore[return-value]


def clear_thread_resources() -> None:
    """Close and release cached MediaPipe/TFLite models on the current thread when idle."""
    cache: dict[tuple[object, ...], object] | None = getattr(_THREAD_LOCAL, "resources", None)
    if not cache:
        return
    for resource in list(cache.values()):
        close_fn = getattr(resource, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
    cache.clear()


def downscale_bgr_max_dim(bgr: np.ndarray, max_dim: int = 1080) -> np.ndarray:
    """Return BGR resized proportionally if max(h, w) > max_dim; preserves full accuracy faster."""
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return bgr
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _fast_imread_bgr(image_path: Path, target_max_dim: int) -> np.ndarray:
    """Read an image quickly, using libjpeg reduced-resolution decode for large JPEGs."""
    flags = cv2.IMREAD_COLOR
    if image_path.suffix.lower() in {".jpg", ".jpeg"} and target_max_dim <= 720:
        try:
            size_bytes = image_path.stat().st_size
            if size_bytes >= 1_200_000:
                flags = cv2.IMREAD_REDUCED_COLOR_4
            elif size_bytes >= 450_000:
                flags = cv2.IMREAD_REDUCED_COLOR_2
        except OSError:
            pass
    bgr = cv2.imread(str(image_path), flags)
    if bgr is None and flags != cv2.IMREAD_COLOR:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unable to read frame image: {image_path}")
    return bgr


def load_bgr_for_inference(image_path: Path, max_dim: int = 1080) -> np.ndarray:
    """Decode frame image and optionally downscale cleanly for rapid vision inference."""
    effective_max = min(max_dim, 480) if os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1" else max_dim
    bgr = _fast_imread_bgr(image_path, effective_max)
    return downscale_bgr_max_dim(bgr, max_dim=effective_max)


def generate_frame_thumbnail(
    image_path: Path,
    thumb_path: Path,
    max_dim: int = 900,
    jpeg_quality: int = 94,
    preloaded_bgr: np.ndarray | None = None,
) -> Path:
    """Write a crisp high-res JPEG thumbnail while leaving original resolution untouched."""
    if thumb_path.is_file():
        return thumb_path
    if preloaded_bgr is not None:
        bgr = preloaded_bgr
    else:
        loaded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if loaded is None:
            raise ValueError(f"Unable to read frame for thumbnail: {image_path}")
        bgr = loaded
    resized = downscale_bgr_max_dim(bgr, max_dim=max_dim)
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(thumb_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    return thumb_path


def enhance_photo_frame(image_path: Path) -> None:
    """Apply fast, natural photo-grade deblocking, denoising, tone clarity, and crispness in-place."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return
    # 1. Edge-preserving bilateral filter removes video macroblocking & sensor grain
    smooth = cv2.bilateralFilter(img, d=5, sigmaColor=22, sigmaSpace=22)
    # 2. Gentle LAB luminance CLAHE restores natural dynamic range without shifting skin tones
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    toned = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
    # 3. Subtle unsharp mask restores crisp optical detail
    blurred = cv2.GaussianBlur(toned, (0, 0), sigmaX=1.05)
    crisp = cv2.addWeighted(toned, 1.25, blurred, -0.25, 0)

    if image_path.suffix.lower() == ".png":
        cv2.imwrite(str(image_path), crisp, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    else:
        cv2.imwrite(str(image_path), crisp, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
