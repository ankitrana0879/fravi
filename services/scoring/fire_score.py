"""Configurable 'fire score' (0-100) aggregator combining technical, aesthetic, and pose signals."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .composition import (
    CompositionAndLightingResult,
    CompositionBreakdown,
    LightingQualityBreakdown,
)
from .laion_aesthetic import LaionAestheticResult


@dataclass(frozen=True)
class FireScoreWeights:
    """Configurable weights for computing the overall 0-100 fire score."""

    technical_quality: float = 0.20
    composition: float = 0.18
    lighting: float = 0.14
    expression: float = 0.18
    pose_confidence: float = 0.12
    laion_aesthetic: float = 0.10
    jawline: float = 0.08
    include_jawline: bool = True


@dataclass(frozen=True)
class FireScoreComponents:
    """Individual 0-100 signals feeding into the overall fire score."""

    technical_quality: float
    composition: float
    lighting: float
    expression: float | None
    pose_confidence: float
    laion_aesthetic: float | None
    jawline: float | None


@dataclass(frozen=True)
class FireScoreResult:
    """Overall 0-100 fire score, tier label, component scores, and active normalized weights."""

    fire_score: float
    tier: str
    components: FireScoreComponents
    effective_weights: dict[str, float]
    composition_detail: CompositionBreakdown
    lighting_detail: LightingQualityBreakdown
    laion_detail: LaionAestheticResult | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize fire score breakdown to a JSON-compatible dictionary."""
        return {
            "fire_score": self.fire_score,
            "tier": self.tier,
            "components": asdict(self.components),
            "effective_weights": self.effective_weights,
            "composition_detail": asdict(self.composition_detail),
            "lighting_detail": asdict(self.lighting_detail),
            "laion_detail": asdict(self.laion_detail) if self.laion_detail is not None else None,
        }


def compute_pose_confidence_score(
    pose_tags: list[dict[str, Any]] | None = None,
    hand_gestures: list[dict[str, Any]] | None = None,
    upper_body_tags: list[dict[str, Any]] | None = None,
    gym_fit_tags: list[dict[str, Any]] | None = None,
    library_matches: list[dict[str, Any]] | None = None,
    has_pose: bool = False,
) -> float:
    """Derive a 0-100 pose confidence score from all active pose/gesture classifiers."""
    confs: list[float] = []
    for group in (pose_tags, hand_gestures, upper_body_tags, gym_fit_tags, library_matches):
        if group:
            for item in group:
                if "confidence" in item:
                    confs.append(float(item["confidence"]))

    if confs:
        top_conf = max(confs)
        avg_top3 = sum(sorted(confs, reverse=True)[:3]) / min(3, len(confs))
        score = (0.65 * top_conf + 0.35 * avg_top3) * 100.0
        return round(min(100.0, max(0.0, score)), 2)

    return 58.0 if has_pose else 45.0


def _tier_for_score(score: float) -> str:
    if score >= 85.0:
        return "certified fire 🔥"
    if score >= 72.0:
        return "standout"
    if score >= 58.0:
        return "solid"
    if score >= 42.0:
        return "mid"
    return "skip"


def compute_fire_score(
    technical_quality_score: float,
    comp_and_light: CompositionAndLightingResult,
    pose_confidence_score: float,
    expression_score: float | None = None,
    laion_result: LaionAestheticResult | None = None,
    jawline_score: float | None = None,
    weights: FireScoreWeights | None = None,
) -> FireScoreResult:
    """Compute the weighted 0-100 fire score, automatically normalizing active weights."""
    w = weights or FireScoreWeights()

    laion_val = laion_result.score_0_100 if (laion_result and laion_result.available) else None
    jaw_val = jawline_score if (w.include_jawline and jawline_score is not None) else None

    raw_pairs: list[tuple[str, float | None, float]] = [
        ("technical_quality", technical_quality_score, max(0.0, w.technical_quality)),
        ("composition", comp_and_light.composition.composition_score, max(0.0, w.composition)),
        ("lighting", comp_and_light.lighting.lighting_score, max(0.0, w.lighting)),
        ("expression", expression_score, max(0.0, w.expression)),
        ("pose_confidence", pose_confidence_score, max(0.0, w.pose_confidence)),
        ("laion_aesthetic", laion_val, max(0.0, w.laion_aesthetic)),
        ("jawline", jaw_val, max(0.0, w.jawline)),
    ]

    active = [(name, float(val), wt) for name, val, wt in raw_pairs if val is not None and wt > 0.0]
    weight_sum = sum(wt for _, _, wt in active)

    if weight_sum <= 0.0:
        fire = round(min(100.0, max(0.0, technical_quality_score)), 2)
        eff_weights = {"technical_quality": 1.0}
    else:
        eff_weights = {name: round(wt / weight_sum, 4) for name, _, wt in active}
        fire = round(
            min(100.0, max(0.0, sum(val * (wt / weight_sum) for _, val, wt in active))),
            2,
        )

    components = FireScoreComponents(
        technical_quality=round(technical_quality_score, 2),
        composition=comp_and_light.composition.composition_score,
        lighting=comp_and_light.lighting.lighting_score,
        expression=round(expression_score, 2) if expression_score is not None else None,
        pose_confidence=round(pose_confidence_score, 2),
        laion_aesthetic=round(laion_val, 2) if laion_val is not None else None,
        jawline=round(jaw_val, 2) if jaw_val is not None else None,
    )

    return FireScoreResult(
        fire_score=fire,
        tier=_tier_for_score(fire),
        components=components,
        effective_weights=eff_weights,
        composition_detail=comp_and_light.composition,
        lighting_detail=comp_and_light.lighting,
        laion_detail=laion_result,
    )


def normalize_video_fire_scores(fire_results: dict[str, dict[str, Any]]) -> tuple[float, int]:
    """Normalize fire scores per video (min-max + percentile) and mark relative bangers.

    Ensures even moody, dark, or soft-focus videos yield meaningful 54-96 scores and at
    least min(8, n) banger frames (top 20% with a minimum floor of 8 when >= 8 frames exist).
    Returns (peak_fire_score, banger_count).
    """
    n = len(fire_results)
    if n == 0:
        return 0.0, 0

    ordered_ids = sorted(
        fire_results.keys(),
        key=lambda fid: float(fire_results[fid].get("fire_score", 50.0)),
    )
    raw_vals = [float(fire_results[fid].get("fire_score", 50.0)) for fid in ordered_ids]
    min_r = raw_vals[0]
    max_r = raw_vals[-1]
    spread = max_r - min_r

    banger_count = max(min(8, n), math.ceil(0.20 * n))
    banger_set = set(ordered_ids[-banger_count:])

    peak_fire = 0.0
    for rank_idx, fid in enumerate(ordered_ids):
        entry = fire_results[fid]
        raw_sc = float(entry.get("fire_score", 50.0))
        entry.setdefault("raw_fire_score", round(raw_sc, 2))
        pct_rank = (rank_idx / max(1, n - 1)) if n > 1 else 1.0

        if spread >= 1.5:
            minmax_scaled = 54.0 + 42.0 * ((raw_sc - min_r) / spread)
            relative = 0.42 * raw_sc + 0.58 * minmax_scaled
        else:
            minmax_scaled = 64.0 + 22.0 * pct_rank
            relative = 0.35 * raw_sc + 0.65 * minmax_scaled

        final_sc = round(min(99.0, max(40.0, relative)), 2)
        entry["fire_score"] = final_sc
        is_banger = fid in banger_set
        entry["is_banger"] = is_banger
        if is_banger:
            entry["tier"] = "certified fire 🔥" if final_sc >= 78.0 else "top pick ✨"
        else:
            entry["tier"] = _tier_for_score(final_sc)

        if final_sc > peak_fire:
            peak_fire = final_sc

    return round(peak_fire, 2), banger_count
