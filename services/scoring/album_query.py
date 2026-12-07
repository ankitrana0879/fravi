"""Unified multi-filter album query, conflict detection, and Fire-Score ranking engine."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .technical_quality import phash_distance
from .text_rule_parser import evaluate_text_rules, parse_text_rules
from .vibe_search import load_cached_clip_embeddings, rank_frames_by_vibe

MatchMode = Literal["AND", "OR"]

# Mutually contradictory filter pairs when combined with AND
_CONFLICT_PAIRS: list[tuple[set[str], set[str], str]] = [
    (
        {"standing"},
        {"sitting", "squat_crouch", "sitting_on_floor_casual", "crossed_leg_sitting"},
        "'standing' conflicts with seated/crouching poses in AND mode.",
    ),
    (
        {"looking_at_camera"},
        {"looking_away", "side_profile", "back_turned_looking_back", "rear_back_flex"},
        "'looking_at_camera' conflicts with away/profile/rear poses in AND mode.",
    ),
    (
        {"smiling", "laughing"},
        {"serious/intense", "eyes closed/blink"},
        "'smiling/laughing' conflicts with 'serious/intense' or blink tags in AND mode.",
    ),
    (
        {"front_double_biceps", "lat_spread_front"},
        {"rear_back_flex", "back_turned_looking_back"},
        "Front-facing physique poses conflict with rear/back poses in AND mode.",
    ),
    (
        {"crossed_arms"},
        {"peace_sign", "heart_hands", "hands_behind_head_flex", "hand_in_hair"},
        "'crossed_arms' conflicts with open/raised hand gestures in AND mode.",
    ),
]


@dataclass(frozen=True)
class AlbumQuerySpec:
    """Unified query combining discrete filters, thresholds, AND/OR mode, and custom vibe text."""

    poses: list[str] = field(default_factory=list)
    expressions: list[str] = field(default_factory=list)
    min_jawline_score: float | None = None
    min_aesthetic_score: float | None = None
    min_fire_score: float | None = None
    custom_text: str | None = None
    match_mode: MatchMode = "AND"
    limit: int = 30
    album_title: str | None = None
    enforce_diversity: bool = True
    strictness: float = 50.0
    regenerated_from_album_id: str | None = None
    ignored_rule_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AlbumRankedFrame:
    """Single ranked frame in a generated album with scores, cluster ID, sections, and tags."""

    frame_id: str
    filename: str
    url: str
    timestamp_seconds: float
    rank: int
    album_score: float
    selected_filter_score: float
    overall_fire_score: float
    matched_filters: list[str]
    all_tags: list[str]
    vibe_score: float | None = None
    diversity_cluster_id: str | None = None
    section_keys: list[str] = field(default_factory=list)
    thumbnail_url: str | None = None
    is_fallback: bool = False
    eye_openness: float | None = None
    left_eye_openness: float | None = None
    right_eye_openness: float | None = None
    eyes_open: bool | None = None


@dataclass(frozen=True)
class AlbumSection:
    """Auto-grouped album section such as Top Picks, Jawline Hits, Gym Fit, Candid Gold, or Vibe Match."""

    key: str
    title: str
    emoji: str
    subtitle: str
    frame_count: int
    frames: list[AlbumRankedFrame]


@dataclass(frozen=True)
class AlbumQueryResult:
    """Result returned by the unified album query engine, including diversity and grouped sections."""

    album_id: str
    job_id: str
    title: str
    match_mode: MatchMode
    status: str  # "ok" | "empty"
    total_matches: int
    returned_count: int
    truncated: bool
    conflicts: list[str]
    empty_message: str | None
    relax_suggestions: list[str]
    vibe_summary: str | None
    ranked_frames: list[AlbumRankedFrame]
    created_at: str
    enforce_diversity: bool = True
    diversity_clusters_represented: int = 0
    diversity_suppressed_count: int = 0
    used_cached_analysis: bool = True
    regenerated_from_album_id: str | None = None
    fallback_tier: int | None = None
    fallback_message: str | None = None
    sections: list[AlbumSection] = field(default_factory=list)
    query_spec: dict[str, Any] = field(default_factory=dict)
    parsed_rules: list[dict[str, str]] = field(default_factory=list)
    unmeasured_text_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize album result to a JSON-compatible dictionary."""
        return {
            "album_id": self.album_id,
            "job_id": self.job_id,
            "title": self.title,
            "match_mode": self.match_mode,
            "status": self.status,
            "total_matches": self.total_matches,
            "returned_count": self.returned_count,
            "truncated": self.truncated,
            "conflicts": self.conflicts,
            "empty_message": self.empty_message,
            "relax_suggestions": self.relax_suggestions,
            "vibe_summary": self.vibe_summary,
            "enforce_diversity": self.enforce_diversity,
            "diversity_clusters_represented": self.diversity_clusters_represented,
            "diversity_suppressed_count": self.diversity_suppressed_count,
            "used_cached_analysis": self.used_cached_analysis,
            "regenerated_from_album_id": self.regenerated_from_album_id,
            "fallback_tier": self.fallback_tier,
            "fallback_message": self.fallback_message,
            "query_spec": self.query_spec,
            "sections": [
                {
                    "key": sec.key,
                    "title": sec.title,
                    "emoji": sec.emoji,
                    "subtitle": sec.subtitle,
                    "frame_count": sec.frame_count,
                    "frames": [asdict(rf) for rf in sec.frames],
                }
                for sec in self.sections
            ],
            "parsed_rules": list(self.parsed_rules),
            "unmeasured_text_note": self.unmeasured_text_note,
            "ranked_frames": [asdict(rf) for rf in self.ranked_frames],
            "created_at": self.created_at,
        }


def detect_conflicting_filters(spec: AlbumQuerySpec) -> list[str]:
    """Identify contradictory filter combinations (especially in AND mode)."""
    mode = spec.match_mode.upper()
    selected = set(spec.poses) | set(spec.expressions)
    conflicts: list[str] = []

    if mode == "AND":
        for group_a, group_b, message in _CONFLICT_PAIRS:
            if (selected & group_a) and (selected & group_b):
                conflicts.append(message)

        if spec.min_jawline_score is not None and spec.min_jawline_score > 0:
            if selected & {"rear_back_flex", "covering_half_face"}:
                conflicts.append(
                    "High jawline threshold conflicts with rear-view or face-covered frames in AND mode."
                )

    if spec.min_fire_score is not None and spec.min_fire_score > 95.0:
        conflicts.append(
            f"Minimum fire score {spec.min_fire_score:.0f} is very strict and may yield 0 matches."
        )

    return conflicts


def _extract_frame_pose_confidences(item: dict[str, Any]) -> dict[str, tuple[float, str]]:
    """Map every pose/gesture/upper-body/gym/library key on a frame to (0..100 score, display label)."""
    scores: dict[str, tuple[float, str]] = {}

    for container_key, list_key, id_field, lbl_field in [
        ("pose_tags", "tags", "key", "label"),
        ("hand_gestures", "gestures", "key", "label"),
        ("upper_body_angles", "tags", "key", "label"),
        ("gym_fit_poses", "tags", "key", "label"),
        ("pose_library", "matches", "id", "display_label"),
    ]:
        container = item.get(container_key) or {}
        for entry in container.get(list_key, []):
            key = entry.get(id_field)
            if not key:
                continue
            conf_pct = round(float(entry.get("confidence", 0.7)) * 100.0, 2)
            label = str(entry.get(lbl_field) or key)
            if key not in scores or conf_pct > scores[key][0]:
                scores[str(key)] = (conf_pct, label)

    return scores


def _collect_all_frame_tags(item: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    face = item.get("face_analysis") or {}
    main_face = face.get("main_face") if face.get("has_face") else None
    if main_face and main_face.get("expression"):
        tags.extend(main_face["expression"].get("tags", []))

    for container_key, list_key, lbl_field in [
        ("pose_tags", "tags", "label"),
        ("hand_gestures", "gestures", "label"),
        ("upper_body_angles", "tags", "label"),
        ("gym_fit_poses", "tags", "label"),
        ("pose_library", "matches", "display_label"),
    ]:
        container = item.get(container_key) or {}
        for entry in container.get(list_key, []):
            lbl = entry.get(lbl_field)
            if lbl and lbl not in tags:
                tags.append(str(lbl))

    return tags


def _pose_signature(item: dict[str, Any]) -> set[str]:
    sig = set(_extract_frame_pose_confidences(item).keys())
    face = item.get("face_analysis") or {}
    main_face = face.get("main_face") if face.get("has_face") else None
    if main_face and main_face.get("expression"):
        primary = main_face["expression"].get("primary_expression")
        if primary:
            sig.add(f"expr:{primary}")
    return sig


def _pose_jaccard(sig_a: set[str], sig_b: set[str]) -> float:
    if not sig_a and not sig_b:
        return 1.0
    if not sig_a or not sig_b:
        return 0.0
    return len(sig_a & sig_b) / len(sig_a | sig_b)


def _cosine_similarity(vec_a: np.ndarray | None, vec_b: np.ndarray | None) -> float | None:
    if vec_a is None or vec_b is None:
        return None
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= 1e-8 or norm_b <= 1e-8:
        return None
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def _frames_similarity_info(
    item_a: dict[str, Any],
    item_b: dict[str, Any],
    sig_a: set[str],
    sig_b: set[str],
    emb_a: np.ndarray | None,
    emb_b: np.ndarray | None,
) -> tuple[bool, bool]:
    """Return (same_cluster, is_near_clone) using pose, timestamp, perceptual hash, and CLIP embeddings."""
    dt = abs(float(item_a.get("timestamp_seconds", 0.0)) - float(item_b.get("timestamp_seconds", 0.0)))
    pose_sim = _pose_jaccard(sig_a, sig_b)
    emb_sim = _cosine_similarity(emb_a, emb_b)

    cid_a = item_a.get("cluster_id")
    cid_b = item_b.get("cluster_id")
    same_phash_cluster = bool(cid_a and cid_b and cid_a == cid_b)

    phash_sim = 0.0
    ph_a = item_a.get("phash") or ""
    ph_b = item_b.get("phash") or ""
    if len(ph_a) == len(ph_b) and len(ph_a) >= 8:
        try:
            phash_sim = 1.0 - (phash_distance(ph_a, ph_b) / 64.0)
        except Exception:
            phash_sim = 0.0

    is_near_clone = (
        same_phash_cluster
        or (emb_sim is not None and emb_sim >= 0.96)
        or (dt <= 0.6 and pose_sim >= 0.75 and (emb_sim is None or emb_sim >= 0.85))
        or (emb_sim is None and phash_sim >= 0.94)
    )

    same_cluster = (
        is_near_clone
        or (emb_sim is not None and emb_sim >= 0.92 and dt <= 6.0)
        or (dt <= 1.5 and pose_sim >= 0.60 and (emb_sim is None or emb_sim >= 0.80))
        or (emb_sim is None and phash_sim >= 0.88)
    )
    return same_cluster, is_near_clone


def _select_diverse_candidates(
    candidates: list[AlbumRankedFrame],
    frame_lookup: dict[str, dict[str, Any]],
    embeddings_map: dict[str, np.ndarray],
    limit: int,
    enforce_diversity: bool,
) -> tuple[list[AlbumRankedFrame], dict[str, str], int]:
    """Group sorted candidates into pose/time/embedding clusters and pick up to `limit` diverse frames."""
    if not candidates:
        return [], {}, 0

    sig_cache = {fid: _pose_signature(item) for fid, item in frame_lookup.items()}

    if not enforce_diversity:
        capped = candidates[:limit]
        clusters = {c.frame_id: f"div_{idx + 1}" for idx, c in enumerate(capped)}
        return capped, clusters, 0

    # Greedy clustering in descending album_score order: first member is the cluster representative.
    cluster_buckets: list[tuple[str, list[AlbumRankedFrame]]] = []
    cluster_by_id: dict[str, str] = {}

    for cand in candidates:
        item_c = frame_lookup[cand.frame_id]
        sig_c = sig_cache[cand.frame_id]
        emb_c = embeddings_map.get(cand.frame_id)

        assigned_cluster: str | None = None
        for cluster_id, members in cluster_buckets:
            rep = members[0]
            same_cluster, _ = _frames_similarity_info(
                item_c,
                frame_lookup[rep.frame_id],
                sig_c,
                sig_cache[rep.frame_id],
                emb_c,
                embeddings_map.get(rep.frame_id),
            )
            if same_cluster:
                members.append(cand)
                assigned_cluster = cluster_id
                break

        if assigned_cluster is None:
            assigned_cluster = f"div_{len(cluster_buckets) + 1}"
            cluster_buckets.append((assigned_cluster, [cand]))
        cluster_by_id[cand.frame_id] = assigned_cluster

    # Stage 1: take highest-scoring representative from each distinct cluster
    selected: list[AlbumRankedFrame] = []
    selected_ids: set[str] = set()
    cluster_counts: dict[str, int] = {}

    for cluster_id, members in cluster_buckets:
        if len(selected) >= limit:
            break
        rep = members[0]
        selected.append(rep)
        selected_ids.add(rep.frame_id)
        cluster_counts[cluster_id] = 1

    # Stage 2: controlled backfill (at most 2 per cluster, never near-clones) if clusters < limit
    if len(selected) < limit:
        for cand in candidates:
            if len(selected) >= limit:
                break
            if cand.frame_id in selected_ids:
                continue
            cid = cluster_by_id[cand.frame_id]
            if cluster_counts.get(cid, 0) >= 2:
                continue

            item_c = frame_lookup[cand.frame_id]
            sig_c = sig_cache[cand.frame_id]
            emb_c = embeddings_map.get(cand.frame_id)
            too_close = any(
                _frames_similarity_info(
                    item_c,
                    frame_lookup[prev.frame_id],
                    sig_c,
                    sig_cache[prev.frame_id],
                    emb_c,
                    embeddings_map.get(prev.frame_id),
                )[1]
                for prev in selected
            )
            if too_close:
                continue

            selected.append(cand)
            selected_ids.add(cand.frame_id)
            cluster_counts[cid] = cluster_counts.get(cid, 0) + 1

    # Exact count of top-`limit` raw candidates skipped because diversity evicted near-duplicates
    suppressed = sum(1 for cand in candidates[:limit] if cand.frame_id not in selected_ids)
    return selected, cluster_by_id, suppressed


_CANDID_EXPRESSIONS = {"laughing", "smiling", "soft smile", "candid/off-guard"}
_CANDID_POSES = {"looking_away", "over_the_shoulder"}
_CANDID_LIBRARY_IDS = {
    "laughing_candid",
    "looking_down_phone_candid",
    "tucking_hair_behind_ear",
    "walking_away_over_shoulder",
    "sunglasses_push_up",
    "back_turned_looking_back",
}


def _build_album_sections(
    ranked_frames: list[AlbumRankedFrame],
    frame_lookup: dict[str, dict[str, Any]],
    vibe_text: str,
) -> tuple[list[AlbumSection], dict[str, list[str]]]:
    """Auto-group ranked album frames into Top Picks, Jawline Hits, Gym Fit, Candid Gold, and Vibe Match."""
    if not ranked_frames:
        return [], {}

    section_defs: list[tuple[str, str, str, str, list[AlbumRankedFrame]]] = []
    frame_section_map: dict[str, list[str]] = {rf.frame_id: [] for rf in ranked_frames}

    # 1. Top Picks
    top_pick_limit = min(8, max(3, (len(ranked_frames) + 2) // 3))
    top_picks = ranked_frames[:top_pick_limit]
    section_defs.append(
        (
            "top_picks",
            "Top Picks",
            "🔥",
            "Standout frames combining matched filters & overall Fire Score",
            top_picks,
        )
    )

    # 2. Jawline Hits
    jaw_candidates: list[tuple[float, AlbumRankedFrame]] = []
    for rf in ranked_frames:
        item = frame_lookup[rf.frame_id]
        face = item.get("face_analysis") or {}
        main_face = face.get("main_face") if face.get("has_face") else None
        jaw = (
            float(main_face["jawline"]["jawline_score"]) if (main_face and main_face.get("jawline")) else None
        )
        if jaw is not None and (jaw >= 60.0 or any("jawline" in mf.lower() for mf in rf.matched_filters)):
            jaw_candidates.append((jaw, rf))
    jaw_candidates.sort(key=lambda pair: (pair[0], pair[1].album_score), reverse=True)
    if jaw_candidates:
        section_defs.append(
            (
                "jawline_hits",
                "Jawline Hits",
                "😮‍💨",
                "Sharp jaw angles, contour definition & favorable side lighting",
                [pair[1] for pair in jaw_candidates[:12]],
            )
        )

    # 3. Gym Fit
    gym_candidates: list[tuple[float, AlbumRankedFrame]] = []
    for rf in ranked_frames:
        item = frame_lookup[rf.frame_id]
        gf_tags = (item.get("gym_fit_poses") or {}).get("tags", [])
        ub_tags = (item.get("upper_body_angles") or {}).get("tags", [])
        lib_ids = set((item.get("pose_library") or {}).get("match_ids", []))
        if gf_tags or ub_tags or ("mirror_fit_check" in lib_ids):
            confs = [float(t.get("confidence", 0.6)) for t in (*gf_tags, *ub_tags)]
            best_conf = max(confs) if confs else 0.7
            gym_candidates.append((best_conf * rf.overall_fire_score, rf))
    gym_candidates.sort(key=lambda pair: (pair[0], pair[1].album_score), reverse=True)
    if gym_candidates:
        section_defs.append(
            (
                "gym_fit",
                "Gym Fit",
                "💪",
                "Upper-body angles, flex poses & lighting that highlight physique",
                [pair[1] for pair in gym_candidates[:12]],
            )
        )

    # 4. Candid Gold
    candid_candidates: list[tuple[float, AlbumRankedFrame]] = []
    for rf in ranked_frames:
        item = frame_lookup[rf.frame_id]
        face = item.get("face_analysis") or {}
        main_face = face.get("main_face") if face.get("has_face") else None
        expr = main_face.get("expression") if main_face else None
        expr_tags = set(expr.get("tags", [])) if expr else set()
        expr_appeal = float(expr.get("expression_appeal_score", 0.0)) if expr else 0.0
        pose_keys = set((item.get("pose_tags") or {}).get("tag_keys", []))
        lib_ids = set((item.get("pose_library") or {}).get("match_ids", []))
        if (
            (expr_tags & _CANDID_EXPRESSIONS)
            or (pose_keys & _CANDID_POSES)
            or (lib_ids & _CANDID_LIBRARY_IDS)
        ):
            candid_candidates.append((expr_appeal * 0.5 + rf.album_score * 0.5, rf))
    candid_candidates.sort(key=lambda pair: (pair[0], pair[1].album_score), reverse=True)
    if candid_candidates:
        section_defs.append(
            (
                "candid_gold",
                "Candid Gold",
                "📸",
                "Genuine laughs, relaxed smiles & effortless off-guard moments",
                [pair[1] for pair in candid_candidates[:12]],
            )
        )

    # 5. Vibe Match
    vibe_candidates: list[tuple[float, AlbumRankedFrame]] = []
    for rf in ranked_frames:
        item = frame_lookup[rf.frame_id]
        fire_comp = (item.get("fire_score_data") or {}).get("components") or {}
        laion_sc = fire_comp.get("laion_aesthetic")
        if vibe_text:
            if rf.vibe_score is not None and rf.vibe_score >= 45.0:
                vibe_candidates.append((rf.vibe_score, rf))
        elif laion_sc is not None and float(laion_sc) >= 58.0:
            vibe_candidates.append((float(laion_sc), rf))
    vibe_candidates.sort(key=lambda pair: (pair[0], pair[1].album_score), reverse=True)
    if vibe_candidates:
        section_defs.append(
            (
                "vibe_match",
                "Vibe Match",
                "✨",
                (
                    f'Closest CLIP & filter resonance for "{vibe_text}"'
                    if vibe_text
                    else "Strongest CLIP aesthetic & mood-setting frames"
                ),
                [pair[1] for pair in vibe_candidates[:12]],
            )
        )

    for key, _, _, _, frames in section_defs:
        for rf in frames:
            if key not in frame_section_map[rf.frame_id]:
                frame_section_map[rf.frame_id].append(key)

    enriched_by_id: dict[str, AlbumRankedFrame] = {}
    for rf in ranked_frames:
        sec_keys = frame_section_map.get(rf.frame_id, [])
        enriched_by_id[rf.frame_id] = AlbumRankedFrame(
            frame_id=rf.frame_id,
            filename=rf.filename,
            url=rf.url,
            timestamp_seconds=rf.timestamp_seconds,
            rank=rf.rank,
            album_score=rf.album_score,
            selected_filter_score=rf.selected_filter_score,
            overall_fire_score=rf.overall_fire_score,
            matched_filters=rf.matched_filters,
            all_tags=rf.all_tags,
            vibe_score=rf.vibe_score,
            diversity_cluster_id=rf.diversity_cluster_id,
            section_keys=sec_keys,
            thumbnail_url=rf.thumbnail_url,
        )

    sections = [
        AlbumSection(
            key=key,
            title=title,
            emoji=emoji,
            subtitle=subtitle,
            frame_count=len(frames),
            frames=[enriched_by_id[rf.frame_id] for rf in frames],
        )
        for key, title, emoji, subtitle, frames in section_defs
    ]
    return sections, frame_section_map


def _fallback_technical_score(item: dict[str, Any]) -> float:
    """Compute a clean sharpness + exposure + aesthetic composite when AI tags are absent."""
    qual = float(item.get("quality_score") or 0.0)
    metrics = item.get("metrics") or {}
    exp = float(metrics.get("exposure_score") or qual or 50.0)
    fire_data = item.get("fire_score_data") or {}
    comps = fire_data.get("components") or {}
    comp = float(
        (fire_data.get("composition_detail") or {}).get("composition_score")
        or comps.get("composition")
        or 55.0
    )
    laion = float(comps.get("laion_aesthetic") or 50.0)
    score = 0.40 * (qual if qual > 0 else 50.0) + 0.25 * exp + 0.20 * comp + 0.15 * laion
    return round(min(99.0, max(35.0, score)), 2)


def _evenly_spaced_sharpest_indices(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Select up to `count` frames spread evenly across timeline buckets, picking sharpest per bucket."""
    if not items or count <= 0:
        return []
    ordered = sorted(items, key=lambda x: float(x.get("timestamp_seconds", 0.0)))
    if len(ordered) <= count:
        return ordered
    buckets = np.array_split(np.arange(len(ordered)), count)
    picked: list[dict[str, Any]] = []
    for bucket in buckets:
        if len(bucket) == 0:
            continue
        best_idx = max(
            (int(i) for i in bucket),
            key=lambda i: (
                float((ordered[i].get("metrics") or {}).get("laplacian_variance") or 0.0),
                float(ordered[i].get("quality_score") or 0.0),
            ),
        )
        picked.append(ordered[best_idx])
    return picked


def query_album_frames(
    job_id: str,
    kept_manifest_frames: list[dict[str, Any]],
    spec: AlbumQuerySpec,
    embeddings_cache_path: Path | None = None,
    use_llm: bool = True,
    all_manifest_frames: list[dict[str, Any]] | None = None,
) -> AlbumQueryResult:
    """Filter, diversify, auto-group, and rank kept frames with a 4-tier never-empty fallback ladder."""
    mode: MatchMode = "OR" if str(spec.match_mode).upper() == "OR" else "AND"
    limit = max(1, min(100, int(spec.limit)))
    strictness = min(100.0, max(0.0, float(spec.strictness)))
    min_pose_conf_pct = (strictness / 100.0) * 80.0
    min_expr_appeal = (strictness / 100.0) * 75.0
    conflicts = detect_conflicting_filters(spec)

    source_pool = kept_manifest_frames or (all_manifest_frames or [])

    def _is_sharp_frame(item: dict[str, Any]) -> bool:
        metrics = item.get("metrics") or {}
        blur = metrics.get("blur_score")
        motion = metrics.get("motion_blur_score")
        if blur is not None and float(blur) < 34.0:
            return False
        if motion is not None and blur is not None and float(motion) < 32.0 and float(blur) < 50.0:
            return False
        return True

    sharp_pool = [item for item in source_pool if _is_sharp_frame(item)]
    if len(sharp_pool) >= min(8, len(source_pool)):
        source_pool = sharp_pool

    all_pool = all_manifest_frames or source_pool
    frame_lookup = {item["frame_id"]: item for item in all_pool}

    has_fire_analysis = any(item.get("fire_score_data") is not None for item in source_pool)
    has_tech_scores = any(
        float(item.get("quality_score") or 0.0) > 0.0
        or (item.get("metrics") or {}).get("exposure_score") is not None
        for item in all_pool
    )

    vibe_text = (spec.custom_text or "").strip()
    ignored_set = set(spec.ignored_rule_ids or [])
    parsed_text = parse_text_rules(vibe_text, ignored_rule_ids=spec.ignored_rule_ids)
    hard_rules = parsed_text.rules
    residual_vibe_text = "" if "__vibe__" in ignored_set else parsed_text.residual_text
    parsed_rules_payload = [
        {"rule_id": r.rule_id, "label": r.label, "source_phrase": r.source_phrase} for r in hard_rules
    ]
    unmeasured_text_note: str | None = None
    if residual_vibe_text:
        parsed_rules_payload.append(
            {
                "rule_id": "__vibe__",
                "label": f"vibe: {residual_vibe_text}",
                "source_phrase": residual_vibe_text,
            }
        )
        unmeasured_text_note = f"couldn't check '{residual_vibe_text}' exactly, used closest vibe instead."

    vibe_scores_by_id: dict[str, float] = {}
    vibe_summary: str | None = None

    if residual_vibe_text and source_pool and embeddings_cache_path is not None:
        try:
            vibe_res = rank_frames_by_vibe(
                vibe=residual_vibe_text,
                kept_manifest_frames=source_pool,
                embeddings_cache_path=embeddings_cache_path,
                top_k=None,
                use_llm=use_llm,
            )
            vibe_summary = vibe_res.translation.summary
            vibe_scores_by_id = {rf.frame_id: rf.vibe_score for rf in vibe_res.ranked_frames}
        except Exception:
            vibe_scores_by_id = {}

    embeddings_map = load_cached_clip_embeddings(embeddings_cache_path)

    has_discrete_filters = bool(
        spec.poses
        or spec.expressions
        or spec.min_jawline_score is not None
        or spec.min_aesthetic_score is not None
        or spec.min_fire_score is not None
    )
    has_any_filter = has_discrete_filters or bool(residual_vibe_text) or bool(hard_rules)

    # Precompute hard-rule results across all frames so failing frames always rank below passing ones
    rule_eval_by_id: dict[str, tuple[bool, int, list[str]]] = {
        item["frame_id"]: evaluate_text_rules(item, hard_rules) for item in all_pool
    }

    # Tier 1: Exact filter matches (only when kept frames have AI / fire analysis)
    tier1_candidates: list[AlbumRankedFrame] = []
    if source_pool and has_fire_analysis:
        for item in source_pool:
            fid = item["frame_id"]
            pose_map = _extract_frame_pose_confidences(item)

            face = item.get("face_analysis") or {}
            main_face = face.get("main_face") if face.get("has_face") else None
            expr_data = main_face.get("expression") if main_face else None
            expr_tags = set(expr_data.get("tags", [])) if expr_data else set()
            expr_appeal = float(expr_data.get("expression_appeal_score", 50.0)) if expr_data else 50.0
            jaw_score = (
                float(main_face["jawline"]["jawline_score"])
                if (main_face and main_face.get("jawline"))
                else None
            )

            fire_data = item.get("fire_score_data") or {}
            overall_fire = float(fire_data.get("fire_score", _fallback_technical_score(item)))
            laion_score = (
                float(fire_data["components"]["laion_aesthetic"])
                if (
                    fire_data.get("components") and fire_data["components"].get("laion_aesthetic") is not None
                )
                else overall_fire
            )

            checks: list[tuple[bool, float, str]] = []

            for pose_key in spec.poses:
                if pose_key in pose_map and pose_map[pose_key][0] >= min_pose_conf_pct:
                    sc, lbl = pose_map[pose_key]
                    checks.append((True, sc, lbl))
                else:
                    checks.append((False, 0.0, pose_key))

            for expr_key in spec.expressions:
                if expr_key in expr_tags and expr_appeal >= min_expr_appeal:
                    checks.append((True, expr_appeal, expr_key))
                else:
                    checks.append((False, 0.0, expr_key))

            if spec.min_jawline_score is not None:
                passed_jaw = jaw_score is not None and jaw_score >= spec.min_jawline_score
                checks.append(
                    (
                        passed_jaw,
                        jaw_score if jaw_score is not None else 0.0,
                        f"jawline ≥ {int(spec.min_jawline_score)}",
                    )
                )

            if spec.min_aesthetic_score is not None:
                passed_aes = laion_score >= spec.min_aesthetic_score
                checks.append((passed_aes, laion_score, f"aesthetic ≥ {int(spec.min_aesthetic_score)}"))

            if spec.min_fire_score is not None:
                passed_fire = overall_fire >= spec.min_fire_score
                checks.append((passed_fire, overall_fire, f"fire ≥ {int(spec.min_fire_score)}"))

            vibe_val = vibe_scores_by_id.get(fid)
            card_tiebreak = 0.0
            if has_discrete_filters and checks:
                matched_card_checks = [c for c in checks if c[0]]
                if matched_card_checks:
                    card_tiebreak = sum(c[1] for c in matched_card_checks) / len(checks)

            # Typed text ALWAYS beats selected card: when custom_text is active,
            # card filters never reject frames and serve only as a light tiebreaker.
            has_active_custom_text = bool(hard_rules or residual_vibe_text)
            if has_active_custom_text:
                rules_passed, _, matched_rule_labels = rule_eval_by_id.get(fid, (True, 0, []))
                if hard_rules and not rules_passed:
                    continue
                if residual_vibe_text and vibe_val is not None:
                    selected_filter_score = vibe_val * 0.92 + card_tiebreak * 0.08
                    matched_labels = list(
                        dict.fromkeys([*matched_rule_labels, f"vibe: {residual_vibe_text}"])
                    )
                else:
                    selected_filter_score = 92.0 + card_tiebreak * 0.08
                    matched_labels = list(matched_rule_labels)
            else:
                if not checks:
                    selected_filter_score = 100.0
                    matched_labels = []
                else:
                    matched_checks = [c for c in checks if c[0]]
                    passed = (
                        (len(matched_checks) == len(checks)) if mode == "AND" else (len(matched_checks) > 0)
                    )
                    if not passed:
                        continue
                    matched_labels = [c[2] for c in matched_checks]
                    if mode == "AND":
                        selected_filter_score = sum(c[1] for c in checks) / len(checks)
                    else:
                        avg_matched = sum(c[1] for c in matched_checks) / len(matched_checks)
                        coverage = len(matched_checks) / len(checks)
                        selected_filter_score = avg_matched * (0.55 + 0.45 * coverage)

            selected_filter_score = round(min(100.0, max(0.0, selected_filter_score)), 2)
            album_score = round((selected_filter_score * overall_fire) / 100.0, 2)

            tier1_candidates.append(
                AlbumRankedFrame(
                    frame_id=fid,
                    filename=item["filename"],
                    url=f"/api/jobs/{job_id}/frames/{item['filename']}",
                    thumbnail_url=f"/api/jobs/{job_id}/thumbs/{fid}.jpg",
                    timestamp_seconds=float(item.get("timestamp_seconds", 0.0)),
                    rank=0,
                    album_score=album_score,
                    selected_filter_score=selected_filter_score,
                    overall_fire_score=round(overall_fire, 2),
                    matched_filters=matched_labels,
                    all_tags=_collect_all_frame_tags(item),
                    vibe_score=round(vibe_val, 2) if vibe_val is not None else None,
                    is_fallback=False,
                    eye_openness=(
                        float(main_face["eye_openness"])
                        if main_face and "eye_openness" in main_face
                        else None
                    ),
                    left_eye_openness=(
                        float(main_face["left_eye_openness"])
                        if main_face and "left_eye_openness" in main_face
                        else None
                    ),
                    right_eye_openness=(
                        float(main_face["right_eye_openness"])
                        if main_face and "right_eye_openness" in main_face
                        else None
                    ),
                    eyes_open=(
                        bool(main_face["eyes_open"]) if main_face and "eyes_open" in main_face else None
                    ),
                )
            )

    # Strict: after passing hard rules, rank by vibe (when present) + overall quality/fire
    if residual_vibe_text:
        tier1_candidates.sort(
            key=lambda c: ((c.vibe_score or 0.0) * 0.55 + c.album_score * 0.45, c.overall_fire_score),
            reverse=True,
        )
    else:
        tier1_candidates.sort(key=lambda c: (c.album_score, c.overall_fire_score), reverse=True)
    exact_matches_count = len(tier1_candidates)

    fallback_tier: int | None = None
    fallback_message: str | None = None

    diverse_tier1, cluster_by_id, diversity_suppressed = _select_diverse_candidates(
        candidates=tier1_candidates,
        frame_lookup=frame_lookup,
        embeddings_map=embeddings_map,
        limit=limit,
        enforce_diversity=spec.enforce_diversity,
    )

    # Guarantee minimum 8 frames when available via the 4-tier fallback ladder
    min_target = min(limit, min(8, len(all_pool)))
    combined_selected: list[AlbumRankedFrame] = list(diverse_tier1)
    selected_ids = {rf.frame_id for rf in combined_selected}

    if len(combined_selected) < min_target and all_pool:
        # Tier 2: Relax filters automatically & backfill with highest overall fire scores ("closest vibes")
        has_fire_data = any(item.get("fire_score_data") is not None for item in all_pool)
        remaining_items = [item for item in all_pool if item["frame_id"] not in selected_ids]

        if has_fire_data:
            remaining_items.sort(
                key=lambda x: (
                    -rule_eval_by_id.get(x["frame_id"], (True, 0, []))[1],
                    float(vibe_scores_by_id.get(x["frame_id"], 0.0)) * 0.4
                    + float(
                        (x.get("fire_score_data") or {}).get("fire_score") or _fallback_technical_score(x)
                    ),
                ),
                reverse=True,
            )
            fallback_tier = 2
            if hard_rules:
                fallback_message = "only found a few exact matches, here's the closest ones."
            elif exact_matches_count == 0 and has_any_filter:
                fallback_message = "no exact match, so here's the closest fire we found 🔥"
            elif has_any_filter:
                fallback_message = (
                    f"found {exact_matches_count} exact hit{'s' if exact_matches_count != 1 else ''} — "
                    "topped off ur album w/ the closest vibes 🔥"
                )
            elif len(combined_selected) == 0:
                fallback_message = "picked the highest-scoring fire frames across ur clip 🔥"
        else:
            # Tier 3: Pure technical sharpness + exposure + composition + CLIP composite
            if has_tech_scores:
                remaining_items.sort(key=_fallback_technical_score, reverse=True)
                fallback_tier = 3
                fallback_message = (
                    "vision tags couldn't lock in, so we ranked by crispness, lighting & framing ⚡"
                )
            else:
                # Tier 4: Evenly spaced sharpest frames across timeline
                remaining_items = _evenly_spaced_sharpest_indices(
                    remaining_items, max(min_target, min(limit, len(remaining_items)))
                )
                fallback_tier = 4
                fallback_message = (
                    "grabbed evenly spaced sharpest moments across ur clip so u never get 0 frames ✨"
                )

        # Prefer diverse clusters when backfilling up to min_target (or limit if no filter was active)
        fill_cap = limit if exact_matches_count == 0 else min_target
        backfill_candidates: list[AlbumRankedFrame] = []
        for item in remaining_items:
            fid = item["frame_id"]
            fire_val = float(
                (item.get("fire_score_data") or {}).get("fire_score") or _fallback_technical_score(item)
            )
            vibe_val = vibe_scores_by_id.get(fid)
            item_face = item.get("face_analysis") or {}
            item_main_face = item_face.get("main_face") if item_face.get("has_face") else None
            backfill_candidates.append(
                AlbumRankedFrame(
                    frame_id=fid,
                    filename=item["filename"],
                    url=f"/api/jobs/{job_id}/frames/{item['filename']}",
                    thumbnail_url=f"/api/jobs/{job_id}/thumbs/{fid}.jpg",
                    timestamp_seconds=float(item.get("timestamp_seconds", 0.0)),
                    rank=0,
                    album_score=round(fire_val, 2),
                    selected_filter_score=round(min(92.0, max(50.0, fire_val * 0.85)), 2),
                    overall_fire_score=round(fire_val, 2),
                    matched_filters=["closest vibes"],
                    all_tags=_collect_all_frame_tags(item),
                    vibe_score=round(vibe_val, 2) if vibe_val is not None else None,
                    is_fallback=True,
                    eye_openness=(
                        float(item_main_face["eye_openness"])
                        if item_main_face and "eye_openness" in item_main_face
                        else None
                    ),
                    left_eye_openness=(
                        float(item_main_face["left_eye_openness"])
                        if item_main_face and "left_eye_openness" in item_main_face
                        else None
                    ),
                    right_eye_openness=(
                        float(item_main_face["right_eye_openness"])
                        if item_main_face and "right_eye_openness" in item_main_face
                        else None
                    ),
                    eyes_open=(
                        bool(item_main_face["eyes_open"])
                        if item_main_face and "eyes_open" in item_main_face
                        else None
                    ),
                )
            )

        backfill_chosen, backfill_clusters, _ = _select_diverse_candidates(
            candidates=backfill_candidates,
            frame_lookup=frame_lookup,
            embeddings_map=embeddings_map,
            limit=max(0, fill_cap - len(combined_selected)),
            enforce_diversity=spec.enforce_diversity,
        )
        for rf in backfill_chosen:
            if rf.frame_id not in selected_ids:
                combined_selected.append(rf)
                selected_ids.add(rf.frame_id)
                if rf.frame_id in backfill_clusters:
                    cluster_by_id[rf.frame_id] = backfill_clusters[rf.frame_id]

        # Hard floor: if diversity suppressed below min_target, allow close frames until min_target is hit
        if len(combined_selected) < min_target:
            for rf in backfill_candidates:
                if len(combined_selected) >= min_target:
                    break
                if rf.frame_id not in selected_ids:
                    combined_selected.append(rf)
                    selected_ids.add(rf.frame_id)
                    cluster_by_id.setdefault(rf.frame_id, f"div_fill_{len(combined_selected)}")

    # Ensure rank-1..N ordering (Tier 1 exact hits always precede Closest-Vibe backfills)
    truncated = exact_matches_count > len(diverse_tier1)

    pre_ranked = [
        AlbumRankedFrame(
            frame_id=c.frame_id,
            filename=c.filename,
            url=c.url,
            thumbnail_url=c.thumbnail_url,
            timestamp_seconds=c.timestamp_seconds,
            rank=idx,
            album_score=c.album_score,
            selected_filter_score=c.selected_filter_score,
            overall_fire_score=c.overall_fire_score,
            matched_filters=c.matched_filters,
            all_tags=c.all_tags,
            vibe_score=c.vibe_score,
            diversity_cluster_id=cluster_by_id.get(c.frame_id),
            is_fallback=c.is_fallback,
            eye_openness=c.eye_openness,
            left_eye_openness=c.left_eye_openness,
            right_eye_openness=c.right_eye_openness,
            eyes_open=c.eyes_open,
        )
        for idx, c in enumerate(combined_selected[:limit], start=1)
    ]

    sections, frame_section_map = _build_album_sections(
        ranked_frames=pre_ranked,
        frame_lookup=frame_lookup,
        vibe_text=vibe_text,
    )

    ranked = [
        AlbumRankedFrame(
            frame_id=rf.frame_id,
            filename=rf.filename,
            url=rf.url,
            thumbnail_url=rf.thumbnail_url,
            timestamp_seconds=rf.timestamp_seconds,
            rank=rf.rank,
            album_score=rf.album_score,
            selected_filter_score=rf.selected_filter_score,
            overall_fire_score=rf.overall_fire_score,
            matched_filters=rf.matched_filters,
            all_tags=rf.all_tags,
            vibe_score=rf.vibe_score,
            diversity_cluster_id=rf.diversity_cluster_id,
            section_keys=frame_section_map.get(rf.frame_id, []),
            is_fallback=rf.is_fallback,
            eye_openness=rf.eye_openness,
            left_eye_openness=rf.left_eye_openness,
            right_eye_openness=rf.right_eye_openness,
            eyes_open=rf.eyes_open,
        )
        for rf in pre_ranked
    ]

    clusters_represented = len(
        {rf.diversity_cluster_id for rf in ranked if rf.diversity_cluster_id is not None}
    )

    empty_message: str | None = None
    relax_suggestions: list[str] = []
    if exact_matches_count == 0 and has_any_filter:
        empty_message = fallback_message or "no exact match, so here's the closest fire we found 🔥"
        if mode == "AND" and (len(spec.poses) + len(spec.expressions) >= 2 or conflicts):
            relax_suggestions.append("Switch match mode from AND to OR to include partial matches.")
        if conflicts:
            relax_suggestions.append("Remove conflicting filters noted above.")
        if spec.min_jawline_score is not None and spec.min_jawline_score > 50:
            relax_suggestions.append(
                f"Lower minimum jawline score from {int(spec.min_jawline_score)} to {max(35, int(spec.min_jawline_score) - 25)}."
            )
        if spec.min_fire_score is not None and spec.min_fire_score > 60:
            relax_suggestions.append(
                f"Lower minimum fire score from {int(spec.min_fire_score)} to {max(45, int(spec.min_fire_score) - 20)}."
            )
        if spec.min_aesthetic_score is not None and spec.min_aesthetic_score > 55:
            relax_suggestions.append(
                f"Lower minimum aesthetic score from {int(spec.min_aesthetic_score)} to {max(40, int(spec.min_aesthetic_score) - 20)}."
            )
        if not relax_suggestions:
            relax_suggestions.append(
                "Try removing one pose/expression filter or searching with custom vibe text only."
            )

    title = spec.album_title or (f'"{vibe_text}" Album' if vibe_text else "Curated Angles Album")

    spec_snapshot = {
        "poses": list(spec.poses),
        "expressions": list(spec.expressions),
        "min_jawline_score": spec.min_jawline_score,
        "min_aesthetic_score": spec.min_aesthetic_score,
        "min_fire_score": spec.min_fire_score,
        "custom_text": spec.custom_text,
        "match_mode": mode,
        "limit": limit,
        "album_title": spec.album_title,
        "enforce_diversity": spec.enforce_diversity,
        "strictness": strictness,
    }

    return AlbumQueryResult(
        album_id=uuid.uuid4().hex[:12],
        job_id=job_id,
        title=title,
        match_mode=mode,
        status="ok" if ranked else "empty",
        total_matches=exact_matches_count,
        returned_count=len(ranked),
        truncated=truncated,
        conflicts=conflicts,
        empty_message=empty_message,
        relax_suggestions=relax_suggestions,
        vibe_summary=vibe_summary,
        ranked_frames=ranked,
        created_at=datetime.now(timezone.utc).isoformat(),
        enforce_diversity=spec.enforce_diversity,
        diversity_clusters_represented=clusters_represented,
        diversity_suppressed_count=diversity_suppressed,
        used_cached_analysis=True,
        regenerated_from_album_id=spec.regenerated_from_album_id,
        fallback_tier=fallback_tier,
        fallback_message=fallback_message,
        sections=sections,
        query_spec=spec_snapshot,
        parsed_rules=parsed_rules_payload,
        unmeasured_text_note=unmeasured_text_note,
    )
