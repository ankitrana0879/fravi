"""Angle and framing analysis interfaces (stub for upcoming pipeline stage)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AngleCandidate:
    """Candidate frame metadata produced by the analysis stage."""

    frame_path: Path
    timestamp_seconds: float
    framing_notes: str = ""


def analyze_frames(frame_paths: list[Path]) -> list[AngleCandidate]:
    """Analyze extracted frames for composition, lighting, and subject angle."""
    _ = frame_paths
    raise NotImplementedError("Angle analysis pipeline will be implemented in the next milestone.")
