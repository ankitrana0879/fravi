"""Scoring and ranking interfaces (stub for upcoming pipeline stage)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScoredAngle:
    """Scored and ranked angle candidate."""

    frame_path: Path
    timestamp_seconds: float
    score: float


def rank_angles(candidates: list[object]) -> list[ScoredAngle]:
    """Rank analyzed angle candidates from best to worst."""
    raise NotImplementedError("Angle scoring pipeline will be implemented in the next milestone.")
