"""Natural-language vibe search combining CLIP text-image similarity and LLM-translated filter weights."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .composition import CompositionAndLightingResult, CompositionBreakdown, LightingQualityBreakdown
from .fire_score import FireScoreWeights, compute_fire_score
from .laion_aesthetic import (
    LaionAestheticResult,
    encode_clip_text,
    score_frames_laion_aesthetic,
)

TRENDING_VIBES = [
    "soft girl aesthetic",
    "main character energy",
    "clean boy vibes",
    "that expensive looking frame",
    "make my arms look defined",
    "dark academia",
    "old money",
]

_VALID_EXPRESSIONS = {
    "smiling",
    "soft smile",
    "smirk",
    "serious/intense",
    "laughing",
    "mouth slightly open",
    "eyebrow raised",
    "model face",
    "candid/off-guard",
}
_VALID_POSE_KEYS = {
    "standing",
    "sitting",
    "side_profile",
    "looking_at_camera",
    "looking_away",
    "over_the_shoulder",
    "head_tilt",
    "leaning",
    "mirror_pose",
}
_VALID_GESTURE_KEYS = {
    "hand_on_face_chin",
    "hand_in_hair",
    "peace_sign",
    "heart_hands",
    "crossed_arms",
    "hand_in_pocket",
    "hand_on_neck",
    "fingers_on_lips",
    "thumbs_up",
    "finger_gun",
    "shush_gesture",
    "adjusting_glasses",
    "adjusting_hat",
    "adjusting_collar",
    "covering_half_face",
}
_VALID_UPPER_BODY_KEYS = {
    "chest_forward",
    "biceps_flexed",
    "arm_definition",
    "shoulder_definition",
    "v_taper",
    "strong_upper_posture",
}
_VALID_GYM_FIT_KEYS = {
    "flexed_arms",
    "side_chest",
    "front_double_biceps",
    "rear_back_flex",
    "lat_spread_front",
    "hands_behind_head_flex",
    "gym_mirror_flex",
    "one_arm_flex",
}

_PRESET_VIBE_PROFILES: dict[str, dict[str, Any]] = {
    "soft girl": {
        "summary": "Warm gentle smile, dreamy lighting, clean composition, and soft candid/hair poses.",
        "fire_weights": FireScoreWeights(0.16, 0.20, 0.18, 0.24, 0.10, 0.12, 0.0, False),
        "preferred_expressions": ["soft smile", "smiling", "candid/off-guard"],
        "preferred_pose_keys": ["head_tilt", "looking_at_camera"],
        "preferred_gesture_keys": ["hand_in_hair", "fingers_on_lips", "heart_hands"],
        "preferred_upper_body_keys": [],
        "preferred_gym_fit_keys": [],
        "preferred_library_ids": ["tucking_hair_behind_ear", "laughing_candid"],
    },
    "main character": {
        "summary": "Confident expression, cinematic framing, high aesthetic polish, and editorial poses.",
        "fire_weights": FireScoreWeights(0.18, 0.22, 0.16, 0.18, 0.12, 0.14, 0.0, False),
        "preferred_expressions": ["model face", "serious/intense", "smiling"],
        "preferred_pose_keys": ["over_the_shoulder", "looking_away", "side_profile", "standing"],
        "preferred_gesture_keys": ["hand_on_face_chin", "adjusting_glasses"],
        "preferred_upper_body_keys": ["strong_upper_posture"],
        "preferred_gym_fit_keys": [],
        "preferred_library_ids": ["walking_away_over_shoulder", "back_turned_looking_back"],
    },
    "clean boy": {
        "summary": "Composed neutral expression, crisp lighting, tidy composition, and upright standing posture.",
        "fire_weights": FireScoreWeights(0.20, 0.24, 0.22, 0.14, 0.10, 0.10, 0.0, False),
        "preferred_expressions": ["model face", "soft smile"],
        "preferred_pose_keys": ["standing", "looking_at_camera"],
        "preferred_gesture_keys": ["hand_in_pocket", "adjusting_collar"],
        "preferred_upper_body_keys": ["strong_upper_posture"],
        "preferred_gym_fit_keys": [],
        "preferred_library_ids": ["hands_in_hoodie_pocket", "dangling_arm_casual"],
    },
    "expensive": {
        "summary": "Luxury editorial composition, crisp focus, high LAION aesthetic appeal, and poised jawline/expression.",
        "fire_weights": FireScoreWeights(0.22, 0.22, 0.18, 0.12, 0.08, 0.12, 0.06, True),
        "preferred_expressions": ["model face", "serious/intense", "mouth slightly open"],
        "preferred_pose_keys": ["side_profile", "looking_away", "over_the_shoulder"],
        "preferred_gesture_keys": ["adjusting_glasses", "adjusting_collar", "fingers_on_lips"],
        "preferred_upper_body_keys": ["strong_upper_posture", "shoulder_definition"],
        "preferred_gym_fit_keys": [],
        "preferred_library_ids": ["sunglasses_push_up", "back_turned_looking_back"],
    },
    "arms": {
        "summary": "Sharp directional side-lighting, bicep/arm definition angles, and strong upper-body posture.",
        "fire_weights": FireScoreWeights(0.18, 0.12, 0.24, 0.06, 0.26, 0.06, 0.08, True),
        "preferred_expressions": ["serious/intense", "model face", "smirk"],
        "preferred_pose_keys": ["standing", "mirror_pose"],
        "preferred_gesture_keys": [],
        "preferred_upper_body_keys": ["arm_definition", "biceps_flexed", "shoulder_definition", "v_taper"],
        "preferred_gym_fit_keys": ["flexed_arms", "one_arm_flex", "front_double_biceps", "gym_mirror_flex"],
        "preferred_library_ids": ["mirror_fit_check"],
    },
    "dark academia": {
        "summary": "Moody thoughtful gaze, serious/contemplative expression, clean composition, and classic poses.",
        "fire_weights": FireScoreWeights(0.18, 0.22, 0.16, 0.18, 0.12, 0.14, 0.0, False),
        "preferred_expressions": ["serious/intense", "model face", "candid/off-guard"],
        "preferred_pose_keys": ["looking_away", "sitting", "leaning", "head_tilt"],
        "preferred_gesture_keys": ["hand_on_face_chin", "adjusting_glasses", "crossed_arms"],
        "preferred_upper_body_keys": [],
        "preferred_gym_fit_keys": [],
        "preferred_library_ids": ["thinking_pose", "crossed_leg_sitting"],
    },
    "old money": {
        "summary": "Effortless timeless poise, soft confident expression, clean background, and relaxed posture.",
        "fire_weights": FireScoreWeights(0.20, 0.24, 0.18, 0.14, 0.10, 0.14, 0.0, False),
        "preferred_expressions": ["model face", "soft smile"],
        "preferred_pose_keys": ["standing", "sitting", "leaning"],
        "preferred_gesture_keys": ["hand_in_pocket", "adjusting_collar", "adjusting_glasses"],
        "preferred_upper_body_keys": ["strong_upper_posture"],
        "preferred_gym_fit_keys": [],
        "preferred_library_ids": ["crossed_leg_sitting", "sunglasses_push_up", "dangling_arm_casual"],
    },
}


@dataclass(frozen=True)
class VibeTranslation:
    """Structured translation of a natural-language vibe prompt into filter weights & tags."""

    vibe: str
    summary: str
    source: str
    fire_weights: FireScoreWeights
    preferred_expressions: list[str]
    preferred_pose_keys: list[str]
    preferred_gesture_keys: list[str]
    preferred_upper_body_keys: list[str]
    preferred_gym_fit_keys: list[str]
    preferred_library_ids: list[str]
    clip_blend_weight: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        """Serialize translation metadata for API responses."""
        return {
            "vibe": self.vibe,
            "summary": self.summary,
            "source": self.source,
            "fire_weights": asdict(self.fire_weights),
            "preferred_expressions": self.preferred_expressions,
            "preferred_pose_keys": self.preferred_pose_keys,
            "preferred_gesture_keys": self.preferred_gesture_keys,
            "preferred_upper_body_keys": self.preferred_upper_body_keys,
            "preferred_gym_fit_keys": self.preferred_gym_fit_keys,
            "preferred_library_ids": self.preferred_library_ids,
            "clip_blend_weight": self.clip_blend_weight,
        }


@dataclass(frozen=True)
class VibeRankedFrame:
    """Ranked frame result for a vibe query."""

    frame_id: str
    rank: int
    vibe_score: float
    clip_similarity_score: float
    weighted_filter_score: float
    tag_alignment_score: float
    matched_vibe_tags: list[str]


@dataclass(frozen=True)
class VibeSearchResult:
    """Complete ranked vibe search result."""

    vibe: str
    translation: VibeTranslation
    ranked_frames: list[VibeRankedFrame]


def _call_llm_for_vibe(vibe: str) -> dict[str, Any] | None:
    """Attempt structured JSON translation via OpenAI or Gemini if an API key is configured."""
    import httpx

    system_prompt = (
        "You translate a user's visual photo vibe into structured ranking weights and pose/expression tags. "
        "Return valid JSON only with keys: summary (string), fire_weights (object with technical_quality, "
        "composition, lighting, expression, pose_confidence, laion_aesthetic, jawline floats summing ~1.0 and "
        "include_jawline bool), preferred_expressions (list), preferred_pose_keys (list), "
        "preferred_gesture_keys (list), preferred_upper_body_keys (list), preferred_gym_fit_keys (list), "
        "preferred_library_ids (list).\n"
        f"Valid expressions: {sorted(_VALID_EXPRESSIONS)}\n"
        f"Valid pose_keys: {sorted(_VALID_POSE_KEYS)}\n"
        f"Valid gesture_keys: {sorted(_VALID_GESTURE_KEYS)}\n"
        f"Valid upper_body_keys: {sorted(_VALID_UPPER_BODY_KEYS)}\n"
        f"Valid gym_fit_keys: {sorted(_VALID_GYM_FIT_KEYS)}"
    )

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": os.environ.get("FRAVI_LLM_MODEL", "gpt-4o-mini"),
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Translate this vibe: {vibe}"},
                    ],
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                parsed["_source"] = "llm_openai"
                return parsed
        except Exception:
            pass

    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        try:
            model = os.environ.get("FRAVI_GEMINI_MODEL", "gemini-2.0-flash")
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}",
                json={
                    "contents": [{"parts": [{"text": f"{system_prompt}\n\nTranslate this vibe: {vibe}"}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                parsed["_source"] = "llm_gemini"
                return parsed
        except Exception:
            pass

    return None


def _sanitize_weights(raw_w: dict[str, Any] | None) -> FireScoreWeights:
    if not isinstance(raw_w, dict):
        return FireScoreWeights()
    defaults = FireScoreWeights()
    return FireScoreWeights(
        technical_quality=max(
            0.0, min(1.0, float(raw_w.get("technical_quality", defaults.technical_quality)))
        ),
        composition=max(0.0, min(1.0, float(raw_w.get("composition", defaults.composition)))),
        lighting=max(0.0, min(1.0, float(raw_w.get("lighting", defaults.lighting)))),
        expression=max(0.0, min(1.0, float(raw_w.get("expression", defaults.expression)))),
        pose_confidence=max(0.0, min(1.0, float(raw_w.get("pose_confidence", defaults.pose_confidence)))),
        laion_aesthetic=max(0.0, min(1.0, float(raw_w.get("laion_aesthetic", defaults.laion_aesthetic)))),
        jawline=max(0.0, min(1.0, float(raw_w.get("jawline", defaults.jawline)))),
        include_jawline=bool(raw_w.get("include_jawline", defaults.include_jawline)),
    )


def translate_vibe_to_weights(vibe: str, use_llm: bool = True) -> VibeTranslation:
    """Translate a natural-language vibe prompt into structured filter weights & target tags."""
    cleaned = vibe.strip()
    lower = cleaned.lower()

    if use_llm:
        llm_data = _call_llm_for_vibe(cleaned)
        if llm_data is not None:
            return VibeTranslation(
                vibe=cleaned,
                summary=str(llm_data.get("summary") or f"Custom ranking profile for '{cleaned}'."),
                source=str(llm_data.get("_source", "llm")),
                fire_weights=_sanitize_weights(llm_data.get("fire_weights")),
                preferred_expressions=[
                    str(x) for x in llm_data.get("preferred_expressions", []) if x in _VALID_EXPRESSIONS
                ],
                preferred_pose_keys=[
                    str(x) for x in llm_data.get("preferred_pose_keys", []) if x in _VALID_POSE_KEYS
                ],
                preferred_gesture_keys=[
                    str(x) for x in llm_data.get("preferred_gesture_keys", []) if x in _VALID_GESTURE_KEYS
                ],
                preferred_upper_body_keys=[
                    str(x)
                    for x in llm_data.get("preferred_upper_body_keys", [])
                    if x in _VALID_UPPER_BODY_KEYS
                ],
                preferred_gym_fit_keys=[
                    str(x) for x in llm_data.get("preferred_gym_fit_keys", []) if x in _VALID_GYM_FIT_KEYS
                ],
                preferred_library_ids=[str(x) for x in llm_data.get("preferred_library_ids", [])],
                clip_blend_weight=0.45,
            )

    # Deterministic keyword + semantic profile matching fallback
    for needle, profile in _PRESET_VIBE_PROFILES.items():
        if needle in lower or (
            needle == "arms"
            and any(w in lower for w in ("bicep", "gym", "muscle", "defined", "jawline", "jaw"))
        ):
            weights = profile["fire_weights"]
            if "jaw" in lower:
                weights = FireScoreWeights(
                    weights.technical_quality,
                    weights.composition,
                    weights.lighting,
                    weights.expression,
                    weights.pose_confidence,
                    weights.laion_aesthetic,
                    0.24,
                    True,
                )
            return VibeTranslation(
                vibe=cleaned,
                summary=str(profile["summary"]),
                source="semantic_rule_fallback",
                fire_weights=weights,
                preferred_expressions=list(profile["preferred_expressions"]),
                preferred_pose_keys=list(profile["preferred_pose_keys"]),
                preferred_gesture_keys=list(profile["preferred_gesture_keys"]),
                preferred_upper_body_keys=list(profile["preferred_upper_body_keys"]),
                preferred_gym_fit_keys=list(profile["preferred_gym_fit_keys"]),
                preferred_library_ids=list(profile["preferred_library_ids"]),
                clip_blend_weight=0.45,
            )

    # General semantic keyword inference for arbitrary user vibes
    exprs: list[str] = []
    poses: list[str] = []
    gestures: list[str] = []
    upper_body: list[str] = []
    gym_fit: list[str] = []
    lib_ids: list[str] = []

    if any(k in lower for k in ("smile", "happy", "laugh", "joy", "cute", "warm")):
        exprs.extend(["smiling", "soft smile", "laughing"])
    if any(k in lower for k in ("mysterious", "moody", "candid", "off-guard", "editorial")):
        exprs.extend(["serious/intense", "model face", "candid/off-guard"])
        poses.extend(["looking_away", "over_the_shoulder", "side_profile"])
    if any(k in lower for k in ("mirror", "outfit", "fit")):
        poses.append("mirror_pose")
        lib_ids.append("mirror_fit_check")
    if any(k in lower for k in ("car", "drive")):
        lib_ids.append("car_selfie_angle")
    if any(k in lower for k in ("chill", "casual", "relaxed", "effortless")):
        gestures.extend(["hand_in_hair", "hand_in_pocket"])
        lib_ids.extend(["dangling_arm_casual", "hands_in_hoodie_pocket"])

    return VibeTranslation(
        vibe=cleaned,
        summary=f"Balancing CLIP semantic match for '{cleaned}' with composition, lighting, and expression appeal.",
        source="semantic_rule_fallback",
        fire_weights=FireScoreWeights(0.20, 0.20, 0.16, 0.18, 0.12, 0.14, 0.0, False),
        preferred_expressions=exprs,
        preferred_pose_keys=poses,
        preferred_gesture_keys=gestures,
        preferred_upper_body_keys=upper_body,
        preferred_gym_fit_keys=gym_fit,
        preferred_library_ids=lib_ids,
        clip_blend_weight=0.52,
    )


def load_cached_clip_embeddings(cache_path: Path | None) -> dict[str, np.ndarray]:
    """Load persisted CLIP frame embeddings from disk without recomputing images."""
    if cache_path is None or not cache_path.is_file():
        return {}
    try:
        data = np.load(cache_path, allow_pickle=False)
        ids = [str(x) for x in data["frame_ids"].tolist()]
        embs = data["embeddings"]
        return {fid: embs[idx] for idx, fid in enumerate(ids)}
    except Exception:
        return {}


def _load_or_build_clip_embeddings(
    frame_items: list[tuple[str, Path]],
    cache_path: Path,
) -> dict[str, np.ndarray]:
    cached = load_cached_clip_embeddings(cache_path)
    if cached and all(fid in cached for fid, _ in frame_items):
        return cached

    score_frames_laion_aesthetic(frame_items, embeddings_cache_path=cache_path)
    return load_cached_clip_embeddings(cache_path)


def _cosine_to_0_100(sim: float) -> float:
    # OpenAI ViT-B-32 image-text cosine similarities typically fall in [0.16, 0.34]
    scaled = ((sim - 0.16) / 0.17) * 100.0
    return round(min(100.0, max(0.0, scaled)), 2)


def rank_frames_by_vibe(
    vibe: str,
    kept_manifest_frames: list[dict[str, Any]],
    embeddings_cache_path: Path,
    top_k: int | None = None,
    use_llm: bool = True,
) -> VibeSearchResult:
    """Score and rank kept frames against a natural-language vibe prompt."""
    translation = translate_vibe_to_weights(vibe, use_llm=use_llm)
    if not kept_manifest_frames:
        return VibeSearchResult(vibe=vibe, translation=translation, ranked_frames=[])

    frame_items = [(item["frame_id"], Path(item["path"])) for item in kept_manifest_frames]
    embeddings_map = _load_or_build_clip_embeddings(frame_items, embeddings_cache_path)

    clip_scores_by_id: dict[str, float] = {}
    if embeddings_map:
        try:
            text_vec = encode_clip_text([f"a photograph capturing {vibe} aesthetic"])[0]
            for item in kept_manifest_frames:
                fid = item["frame_id"]
                if fid in embeddings_map:
                    sim = float(np.dot(embeddings_map[fid], text_vec))
                    clip_scores_by_id[fid] = _cosine_to_0_100(sim)
        except Exception:
            pass

    has_preferred_tags = any(
        [
            translation.preferred_expressions,
            translation.preferred_pose_keys,
            translation.preferred_gesture_keys,
            translation.preferred_upper_body_keys,
            translation.preferred_gym_fit_keys,
            translation.preferred_library_ids,
        ]
    )

    preliminary: list[dict[str, Any]] = []
    for item in kept_manifest_frames:
        fid = item["frame_id"]
        fire_raw = item.get("fire_score_data")

        if fire_raw is not None:
            comp = CompositionBreakdown(**fire_raw["composition_detail"])
            light = LightingQualityBreakdown(**fire_raw["lighting_detail"])
            laion_raw = fire_raw.get("laion_detail")
            laion_obj = LaionAestheticResult(**laion_raw) if laion_raw is not None else None
            comps = fire_raw["components"]
            reweighted = compute_fire_score(
                technical_quality_score=float(comps["technical_quality"]),
                comp_and_light=CompositionAndLightingResult(composition=comp, lighting=light),
                pose_confidence_score=float(comps["pose_confidence"]),
                expression_score=comps.get("expression"),
                laion_result=laion_obj,
                jawline_score=comps.get("jawline"),
                weights=translation.fire_weights,
            )
            weighted_filter_score = reweighted.fire_score
        else:
            weighted_filter_score = float(item.get("quality_score", 50.0))

        # Compute tag alignment score against translated preferred tags
        matched_tags: list[str] = []
        match_hits = 0.0
        total_pref_groups = 0

        face = item.get("face_analysis") or {}
        main_face = face.get("main_face") if face.get("has_face") else None
        if translation.preferred_expressions:
            total_pref_groups += 1
            if main_face and main_face.get("expression"):
                frame_expr_tags = set(main_face["expression"].get("tags", []))
                overlap = [t for t in translation.preferred_expressions if t in frame_expr_tags]
                if overlap:
                    match_hits += 1.0
                    matched_tags.extend(overlap[:2])

        def _check_group(pref_keys: list[str], container_key: str, list_key: str, id_field: str) -> None:
            nonlocal total_pref_groups, match_hits
            if not pref_keys:
                return
            total_pref_groups += 1
            container = item.get(container_key) or {}
            entries = container.get(list_key, [])
            best_conf = 0.0
            best_lbl = None
            for entry in entries:
                if entry.get(id_field) in pref_keys:
                    conf = float(entry.get("confidence", 0.7))
                    if conf > best_conf:
                        best_conf = conf
                        best_lbl = entry.get("label") or entry.get("display_label") or entry.get(id_field)
            if best_conf > 0.0:
                match_hits += best_conf
                if best_lbl:
                    matched_tags.append(str(best_lbl))

        _check_group(translation.preferred_pose_keys, "pose_tags", "tags", "key")
        _check_group(translation.preferred_gesture_keys, "hand_gestures", "gestures", "key")
        _check_group(translation.preferred_upper_body_keys, "upper_body_angles", "tags", "key")
        _check_group(translation.preferred_gym_fit_keys, "gym_fit_poses", "tags", "key")
        _check_group(translation.preferred_library_ids, "pose_library", "matches", "id")

        tag_alignment = (
            round(min(100.0, (match_hits / max(1, total_pref_groups)) * 100.0), 2)
            if has_preferred_tags
            else 50.0
        )

        clip_score = clip_scores_by_id.get(fid, 50.0)
        filter_combo = (
            0.72 * weighted_filter_score + 0.28 * tag_alignment
            if has_preferred_tags
            else weighted_filter_score
        )
        blend = translation.clip_blend_weight
        vibe_score = round(min(100.0, max(0.0, blend * clip_score + (1.0 - blend) * filter_combo)), 2)

        preliminary.append(
            {
                "frame_id": fid,
                "vibe_score": vibe_score,
                "clip_similarity_score": clip_score,
                "weighted_filter_score": round(weighted_filter_score, 2),
                "tag_alignment_score": tag_alignment,
                "matched_vibe_tags": matched_tags,
            }
        )

    preliminary.sort(key=lambda row: row["vibe_score"], reverse=True)
    if top_k is not None and top_k > 0:
        preliminary = preliminary[:top_k]

    ranked = [
        VibeRankedFrame(
            frame_id=row["frame_id"],
            rank=idx,
            vibe_score=row["vibe_score"],
            clip_similarity_score=row["clip_similarity_score"],
            weighted_filter_score=row["weighted_filter_score"],
            tag_alignment_score=row["tag_alignment_score"],
            matched_vibe_tags=row["matched_vibe_tags"],
        )
        for idx, row in enumerate(preliminary, start=1)
    ]

    return VibeSearchResult(vibe=vibe, translation=translation, ranked_frames=ranked)
