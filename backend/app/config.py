"""Application configuration, storage paths, and upload constraints."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal, cast

# Resolve repository root (`Fravi/`) regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STORAGE_DIR = Path(os.environ.get("FRAVI_STORAGE_DIR", str(PROJECT_ROOT / "storage"))).resolve()
UPLOADS_DIR = STORAGE_DIR / "uploads"
JOBS_DIR = STORAGE_DIR / "jobs"
FRAMES_DIR = STORAGE_DIR / "frames"
ALBUMS_DIR = STORAGE_DIR / "albums"

MAX_UPLOAD_MB = int(os.environ.get("FRAVI_MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024  # 524,288,000 bytes
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB
RETENTION_HOURS = float(os.environ.get("FRAVI_RETENTION_HOURS", "24"))

DEFAULT_SAMPLE_FPS = float(os.environ.get("FRAVI_DEFAULT_SAMPLE_FPS", "4.0"))
_raw_fmt = os.environ.get("FRAVI_DEFAULT_IMAGE_FORMAT", "png").lower()
DEFAULT_IMAGE_FORMAT: Literal["png", "jpg"] = cast(
    Literal["png", "jpg"],
    _raw_fmt if _raw_fmt in {"png", "jpg"} else "png",
)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_MIME_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "application/octet-stream",  # Some browsers/OS combinations omit specific video MIME
}

_DEFAULT_CORS = [
    "https://frontend-ochre-three-70.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_EXTRA_CORS = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("FRAVI_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
CORS_ORIGINS = list(dict.fromkeys([*_DEFAULT_CORS, *_EXTRA_CORS]))
CORS_ORIGIN_REGEX = os.environ.get("FRAVI_CORS_ORIGIN_REGEX") or None


def ensure_storage_dirs() -> None:
    """Ensure local storage directories exist."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    ALBUMS_DIR.mkdir(parents=True, exist_ok=True)
