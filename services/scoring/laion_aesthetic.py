"""Pretrained LAION Aesthetic Predictor (CLIP ViT-B-32 + LAION linear head)."""

from __future__ import annotations

import logging
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from services.queue.job_queue import JobCancelledError

_PIPELINE_LOGGER = logging.getLogger("fravi.pipeline")

_LAION_HEAD_URL = (
    "https://github.com/LAION-AI/aesthetic-predictor/raw/main/sa_0_4_vit_b_32_linear.pth"
)
_DEFAULT_LAION_HEAD_PATH = (
    Path(__file__).resolve().parents[1] / "analysis" / "models" / "sa_0_4_vit_b_32_linear.pth"
)

_MODEL_LOCK = threading.Lock()
_CACHED_BUNDLE: tuple[object, object, Any, Any] | None = None


def _is_lightweight_mode() -> bool:
    return os.environ.get("FRAVI_LIGHTWEIGHT_MODE", "0") == "1"


def get_compute_device() -> Any:
    """Auto-select CUDA GPU, Apple Silicon MPS, or multi-threaded CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_label() -> str:
    """Human-readable compute device label for progress telemetry."""
    if _is_lightweight_mode():
        return f"CPU-Lite ({os.cpu_count() or 1} threads)"
    try:
        import torch

        dev = get_compute_device()
        if dev.type == "cuda":
            try:
                return f"GPU ({torch.cuda.get_device_name(0)})"
            except Exception:
                return "GPU (CUDA)"
        if dev.type == "mps":
            return "GPU (MPS)"
    except Exception:
        pass
    return f"CPU ({os.cpu_count() or 1} threads)"


@dataclass(frozen=True)
class LaionAestheticResult:
    """LAION aesthetic score (raw ~1..10 and normalized 0..100)."""

    score_0_100: float
    raw_score: float
    model_name: str
    available: bool


def ensure_laion_head_weights(weights_path: Path = _DEFAULT_LAION_HEAD_PATH) -> Path:
    """Ensure the LAION ViT-B-32 linear aesthetic predictor weights exist locally."""
    if weights_path.is_file() and weights_path.stat().st_size > 0:
        return weights_path
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_LAION_HEAD_URL, weights_path)
    return weights_path


def _load_clip_laion_bundle() -> tuple[object, object, Any, Any]:
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is not None:
        return _CACHED_BUNDLE

    with _MODEL_LOCK:
        if _CACHED_BUNDLE is not None:
            return _CACHED_BUNDLE

        import open_clip
        import torch
        import torch.nn as nn

        device = get_compute_device()
        head_path = ensure_laion_head_weights()
        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="openai",
            quick_gelu=True,
        )
        clip_model = clip_model.to(device)
        clip_model.eval()

        head = nn.Linear(512, 1)
        state = torch.load(head_path, map_location="cpu", weights_only=True)
        head.load_state_dict(state)
        head = head.to(device)
        head.eval()

        _CACHED_BUNDLE = (clip_model, preprocess, head, device)
        return _CACHED_BUNDLE


def _raw_to_0_100(raw_score: float) -> float:
    # LAION aesthetic scores on photography typically span ~2.5 (poor) to ~8.0 (stunning).
    normalized = ((raw_score - 2.5) / 5.5) * 100.0
    return round(min(100.0, max(0.0, normalized)), 2)


def score_frame_laion_aesthetic(image_path: Path) -> LaionAestheticResult:
    """Compute LAION aesthetic predictor score for a single frame image."""
    results = score_frames_laion_aesthetic([("single", image_path)])
    return results["single"]


def score_frames_laion_aesthetic(
    frame_items: list[tuple[str, Path]],
    batch_size: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    embeddings_cache_path: Path | None = None,
    cancel_event: threading.Event | None = None,
    embeddings_out: dict[str, object] | None = None,
) -> dict[str, LaionAestheticResult]:
    """Batch-score kept frames using cached CLIP ViT-B-32 + LAION Aesthetic Predictor (GPU/CPU)."""
    if not frame_items:
        return {}
    if cancel_event and cancel_event.is_set():
        raise JobCancelledError("Cancelled before CLIP aesthetic scoring.")
    if _is_lightweight_mode():
        return {
            fid: LaionAestheticResult(
                score_0_100=50.0,
                raw_score=5.25,
                model_name="LAION-AI/sa_0_4_vit_b_32_linear (lightweight)",
                available=False,
            )
            for fid, _ in frame_items
        }

    try:
        import torch

        clip_model, preprocess, head, device = _load_clip_laion_bundle()
    except Exception:
        return {
            fid: LaionAestheticResult(
                score_0_100=50.0,
                raw_score=5.25,
                model_name="LAION-AI/sa_0_4_vit_b_32_linear (fallback)",
                available=False,
            )
            for fid, _ in frame_items
        }

    import numpy as np

    eff_batch_size = batch_size or (32 if device.type == "cuda" else 16)
    results: dict[str, LaionAestheticResult] = {}
    cached_ids: list[str] = []
    cached_vecs: list[np.ndarray] = []
    total = len(frame_items)

    def _prep_one(item: tuple[str, Path]):
        fid, path = item
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                # Downscale oversized 4K/8K frames before CLIP preprocessing for speed & stability
                rgb.thumbnail((1080, 1080), Image.Resampling.BILINEAR)
                return fid, preprocess(rgb)  # type: ignore[operator]
        except Exception as exc:
            _PIPELINE_LOGGER.warning("clip_prep fallback on frame=%s: %s", fid, exc)
            return fid, None

    prep_workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=prep_workers) as pool:
        for start in range(0, total, eff_batch_size):
            if cancel_event and cancel_event.is_set():
                raise JobCancelledError("Cancelled during CLIP aesthetic scoring.")

            batch = frame_items[start : start + eff_batch_size]
            raw_prepped = (
                list(pool.map(_prep_one, batch))
                if len(batch) > 2
                else [_prep_one(x) for x in batch]
            )
            prepped = [(fid, tensor) for fid, tensor in raw_prepped if tensor is not None]
            for fid, tensor in raw_prepped:
                if tensor is None:
                    results[fid] = LaionAestheticResult(
                        score_0_100=50.0,
                        raw_score=5.25,
                        model_name="LAION-AI/sa_0_4_vit_b_32_linear (fallback)",
                        available=False,
                    )
            if not prepped:
                continue

            valid_ids = [fid for fid, _ in prepped]
            try:
                image_batch = torch.stack([t for _, t in prepped], dim=0).to(device)
                with torch.inference_mode():
                    features = clip_model.encode_image(image_batch)  # type: ignore[attr-defined]
                    features = features / features.norm(dim=-1, keepdim=True)
                    preds = head(features.float()).squeeze(-1).tolist()
                    if isinstance(preds, float):
                        preds = [preds]

                    if embeddings_cache_path is not None or embeddings_out is not None:
                        emb_np = features.float().cpu().numpy()
                        for idx_row in range(len(valid_ids)):
                            row_fid = valid_ids[idx_row]
                            vec = emb_np[idx_row]
                            cached_ids.append(row_fid)
                            cached_vecs.append(vec)
                            if embeddings_out is not None:
                                embeddings_out[row_fid] = vec

                for fid, raw_val in zip(valid_ids, preds):
                    raw_f = float(raw_val)
                    results[fid] = LaionAestheticResult(
                        score_0_100=_raw_to_0_100(raw_f),
                        raw_score=round(raw_f, 4),
                        model_name="LAION-AI/sa_0_4_vit_b_32_linear",
                        available=True,
                    )
            except Exception as exc:
                _PIPELINE_LOGGER.warning("clip_batch fallback (%d frames): %s", len(valid_ids), exc)
                for fid in valid_ids:
                    results[fid] = LaionAestheticResult(
                        score_0_100=50.0,
                        raw_score=5.25,
                        model_name="LAION-AI/sa_0_4_vit_b_32_linear (fallback)",
                        available=False,
                    )

            if on_progress:
                on_progress(min(total, start + len(batch)), total)

    if embeddings_cache_path is not None and cached_vecs:
        embeddings_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            embeddings_cache_path,
            frame_ids=np.array(cached_ids),
            embeddings=np.stack(cached_vecs, axis=0).astype(np.float32),
        )

    return results


def encode_clip_text(texts: list[str]):
    """Encode text prompts into L2-normalized CLIP ViT-B-32 embeddings."""
    if _is_lightweight_mode():
        raise RuntimeError("CLIP disabled in lightweight mode")
    import open_clip
    import torch

    clip_model, _, _, device = _load_clip_laion_bundle()
    tokens = open_clip.tokenize(texts).to(device)
    with torch.inference_mode():
        text_features = clip_model.encode_text(tokens)  # type: ignore[attr-defined]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.float().cpu().numpy()
