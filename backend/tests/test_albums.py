"""Unit tests for unified multi-filter album query, conflict detection, and Fire-Score ranking."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.scoring import AlbumQuerySpec, detect_conflicting_filters, query_album_frames  # noqa: E402


def _make_manifest_frame(
    frame_id: str,
    *,
    timestamp: float = 0.5,
    fire_score: float = 80.0,
    laion_score: float = 75.0,
    jawline_score: float | None = 70.0,
    pose_tags: list[dict[str, Any]] | None = None,
    gestures: list[dict[str, Any]] | None = None,
    gym_fit: list[dict[str, Any]] | None = None,
    expressions: list[str] | None = None,
    expression_appeal: float = 78.0,
) -> dict[str, Any]:
    main_face = None
    if jawline_score is not None or expressions is not None:
        main_face = {
            "jawline": {"jawline_score": jawline_score} if jawline_score is not None else None,
            "expression": (
                {
                    "tags": expressions or [],
                    "expression_appeal_score": expression_appeal,
                }
                if expressions is not None
                else None
            ),
        }

    return {
        "frame_id": frame_id,
        "filename": f"{frame_id}.png",
        "timestamp_seconds": timestamp,
        "kept": True,
        "quality_score": fire_score,
        "face_analysis": {
            "has_face": main_face is not None,
            "main_face": main_face,
        },
        "pose_tags": {"tags": pose_tags or []},
        "hand_gestures": {"gestures": gestures or []},
        "upper_body_angles": {"tags": []},
        "gym_fit_poses": {"tags": gym_fit or []},
        "pose_library": {"matches": []},
        "fire_score_data": {
            "fire_score": fire_score,
            "components": {"laion_aesthetic": laion_score},
        },
    }


def test_album_and_vs_or_and_weighted_fire_ranking() -> None:
    frames = [
        _make_manifest_frame(
            "f1",
            timestamp=1.0,
            fire_score=90.0,
            laion_score=85.0,
            jawline_score=80.0,
            pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.9}],
            expressions=["smiling"],
            expression_appeal=80.0,
        ),
        _make_manifest_frame(
            "f2",
            timestamp=5.0,
            fire_score=60.0,
            laion_score=60.0,
            jawline_score=85.0,
            pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.95}],
            expressions=["serious/intense"],
            expression_appeal=75.0,
        ),
        _make_manifest_frame(
            "f3",
            timestamp=9.0,
            fire_score=95.0,
            laion_score=92.0,
            jawline_score=90.0,
            pose_tags=[{"key": "sitting", "label": "cozy seated vibe", "confidence": 0.88}],
            expressions=["smiling"],
            expression_appeal=90.0,
        ),
    ]

    # AND mode: only f1 satisfies standing + smiling + min_jawline>=75 + min_aesthetic>=80
    and_spec = AlbumQuerySpec(
        poses=["standing"],
        expressions=["smiling"],
        min_jawline_score=75.0,
        min_aesthetic_score=80.0,
        match_mode="AND",
        limit=12,
    )
    and_res = query_album_frames("job1", frames, and_spec)
    assert and_res.status == "ok"
    assert and_res.total_matches == 1
    assert and_res.ranked_frames[0].frame_id == "f1"
    # checks scores: standing=90, smiling=80, jaw=80, laion=85 -> avg=83.75
    expected_selected = round((90.0 + 80.0 + 80.0 + 85.0) / 4.0, 2)
    expected_album = round((expected_selected * 90.0) / 100.0, 2)
    assert and_res.ranked_frames[0].selected_filter_score == expected_selected
    assert and_res.ranked_frames[0].album_score == expected_album

    # OR mode: all 3 frames match either standing OR smiling
    or_spec = AlbumQuerySpec(
        poses=["standing"],
        expressions=["smiling"],
        match_mode="OR",
        limit=12,
    )
    or_res = query_album_frames("job1", frames, or_spec)
    assert or_res.status == "ok"
    assert or_res.total_matches == 3
    # f1 matches both (100% coverage) + high fire_score=90 -> should beat f2 (1 match, fire=60)
    ids = [rf.frame_id for rf in or_res.ranked_frames]
    assert ids[0] == "f3" or ids[0] == "f1"
    assert ids[-1] == "f2"


def test_album_conflicting_filters_detected_in_and_mode() -> None:
    spec_and = AlbumQuerySpec(
        poses=["standing", "sitting", "looking_at_camera", "side_profile", "rear_back_flex"],
        expressions=["smiling", "serious/intense"],
        min_jawline_score=80.0,
        match_mode="AND",
    )
    conflicts = detect_conflicting_filters(spec_and)
    assert len(conflicts) >= 4
    assert any("standing" in c for c in conflicts)
    assert any("looking_at_camera" in c for c in conflicts)
    assert any("smiling" in c for c in conflicts)
    assert any("jawline" in c.lower() for c in conflicts)

    spec_or = AlbumQuerySpec(
        poses=["standing", "sitting"],
        expressions=["smiling", "serious/intense"],
        match_mode="OR",
    )
    assert detect_conflicting_filters(spec_or) == []


def test_album_empty_matches_and_relax_suggestions() -> None:
    frames = [
        _make_manifest_frame(
            "f1",
            fire_score=55.0,
            jawline_score=40.0,
            pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.9}],
            expressions=["smiling"],
        )
    ]

    spec = AlbumQuerySpec(
        poses=["standing", "sitting"],
        min_jawline_score=85.0,
        min_fire_score=80.0,
        match_mode="AND",
    )
    res = query_album_frames("job1", frames, spec)
    assert res.status == "ok"
    assert res.total_matches == 0
    assert res.fallback_tier == 2
    assert res.fallback_message is not None
    assert res.returned_count >= 1
    assert res.ranked_frames[0].is_fallback is True
    assert "closest vibes" in res.ranked_frames[0].matched_filters
    assert len(res.conflicts) >= 1
    assert len(res.relax_suggestions) >= 2


def test_album_too_many_matches_capped_to_top_n() -> None:
    frames = [
        _make_manifest_frame(
            f"f{i}",
            timestamp=float(i * 3),
            fire_score=50.0 + i * 5.0,
            pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.9}],
        )
        for i in range(6)
    ]

    spec = AlbumQuerySpec(poses=["standing"], match_mode="AND", limit=3)
    res = query_album_frames("job1", frames, spec)
    assert res.status == "ok"
    assert res.total_matches == 6
    assert res.returned_count == 3
    assert res.truncated is True
    assert [rf.rank for rf in res.ranked_frames] == [1, 2, 3]
    assert [rf.frame_id for rf in res.ranked_frames] == ["f5", "f4", "f3"]


def test_album_enforces_pose_time_embedding_diversity(tmp_path: Path) -> None:
    import numpy as np

    frames: list[dict[str, Any]] = []
    frame_ids: list[str] = []
    vectors: list[np.ndarray] = []

    base_vec = np.zeros(32, dtype=np.float32)
    base_vec[0] = 1.0

    # 15 near-identical standing burst shots (same pose, close timestamps, ~0.999 cosine similarity)
    for i in range(15):
        fid = f"clone_{i}"
        v = base_vec.copy()
        v[1] = 0.01 * i
        v = v / np.linalg.norm(v)
        frame_ids.append(fid)
        vectors.append(v)
        frames.append(
            _make_manifest_frame(
                fid,
                timestamp=round(0.1 * i, 2),
                fire_score=95.0 - i * 0.2,
                pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.92}],
            )
        )

    # 10 diverse shots spaced in time with distinct poses and orthogonal CLIP directions
    diverse_pose_keys = [
        "side_profile",
        "over_the_shoulder",
        "leaning",
        "mirror_pose",
        "sitting",
        "looking_away",
        "head_tilt",
        "front_double_biceps",
        "lat_spread_front",
        "v_taper_pose",
    ]
    for idx, pkey in enumerate(diverse_pose_keys):
        fid = f"diverse_{idx}"
        v = np.zeros(32, dtype=np.float32)
        v[idx + 5] = 1.0
        frame_ids.append(fid)
        vectors.append(v)
        frames.append(
            _make_manifest_frame(
                fid,
                timestamp=10.0 + idx * 3.0,
                fire_score=76.0 + idx * 0.5,
                pose_tags=[{"key": pkey, "label": pkey, "confidence": 0.88}],
            )
        )

    cache_path = tmp_path / "clip_embeddings.npz"
    np.savez(cache_path, frame_ids=np.array(frame_ids), embeddings=np.vstack(vectors))

    spec = AlbumQuerySpec(limit=25, enforce_diversity=True)
    res = query_album_frames("job_div", frames, spec, embeddings_cache_path=cache_path)

    selected_ids = {rf.frame_id for rf in res.ranked_frames}
    clone_count = sum(1 for fid in selected_ids if fid.startswith("clone_"))
    diverse_count = sum(1 for fid in selected_ids if fid.startswith("diverse_"))

    assert res.status == "ok"
    assert diverse_count == 10
    assert clone_count <= 2, f"Expected near-identical burst capped, got {clone_count}"
    assert res.diversity_clusters_represented >= 11
    assert res.diversity_suppressed_count >= 13


def test_album_auto_groups_into_five_sections() -> None:
    frames = [
        {
            **_make_manifest_frame(
                "hero_jaw",
                timestamp=1.0,
                fire_score=92.0,
                laion_score=78.0,
                jawline_score=88.0,
                pose_tags=[{"key": "side_profile", "label": "side profile 🔥", "confidence": 0.9}],
                expressions=["model face"],
            ),
            "upper_body_angles": {"tags": []},
        },
        {
            **_make_manifest_frame(
                "gym_shot",
                timestamp=5.0,
                fire_score=86.0,
                laion_score=70.0,
                jawline_score=50.0,
                gym_fit=[{"key": "front_double_biceps", "label": "front double bi 💪", "confidence": 0.9}],
                expressions=["serious/intense"],
            ),
            "upper_body_angles": {
                "tags": [{"key": "v_taper_pose", "label": "that V-taper tho", "confidence": 0.85}]
            },
        },
        {
            **_make_manifest_frame(
                "candid_shot",
                timestamp=9.0,
                fire_score=84.0,
                laion_score=72.0,
                jawline_score=55.0,
                pose_tags=[
                    {"key": "over_the_shoulder", "label": "over the shoulder glance", "confidence": 0.85}
                ],
                expressions=["laughing", "smiling"],
                expression_appeal=91.0,
            ),
            "upper_body_angles": {"tags": []},
        },
    ]

    spec = AlbumQuerySpec(limit=30, enforce_diversity=True)
    res = query_album_frames("job_sec", frames, spec)
    titles = {s.key: s.title for s in res.sections}
    assert titles["top_picks"] == "Top Picks"
    assert titles["jawline_hits"] == "Jawline Hits"
    assert titles["gym_fit"] == "Gym Fit"
    assert titles["candid_gold"] == "Candid Gold"
    assert titles["vibe_match"] == "Vibe Match"
    assert any(rf.section_keys for rf in res.ranked_frames)


def test_album_strictness_filtering() -> None:
    frames = [
        _make_manifest_frame(
            "weak_pose",
            timestamp=1.0,
            fire_score=75.0,
            pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.45}],
        ),
        _make_manifest_frame(
            "strong_pose",
            timestamp=5.0,
            fire_score=85.0,
            pose_tags=[{"key": "standing", "label": "standing tall ✨", "confidence": 0.92}],
        ),
    ]

    chill_res = query_album_frames(
        "job_strict",
        frames,
        AlbumQuerySpec(poses=["standing"], strictness=10.0),
    )
    assert chill_res.total_matches == 2

    picky_res = query_album_frames(
        "job_strict",
        frames,
        AlbumQuerySpec(poses=["standing"], strictness=95.0),
    )
    assert picky_res.total_matches == 1
    assert picky_res.ranked_frames[0].frame_id == "strong_pose"


def test_blurry_frames_excluded_when_sharp_frames_exist() -> None:
    frames = [_make_manifest_frame(f"sharp_{i}", timestamp=float(i), fire_score=75.0) for i in range(9)]
    for f in frames:
        f["metrics"] = {"blur_score": 72.0, "motion_blur_score": 70.0, "exposure_score": 80.0}

    blurry = _make_manifest_frame("blurry_0", timestamp=20.0, fire_score=95.0)
    blurry["metrics"] = {"blur_score": 20.0, "motion_blur_score": 25.0, "exposure_score": 80.0}
    frames.append(blurry)

    res = query_album_frames("job_blur", frames, AlbumQuerySpec(limit=30))
    ids = {rf.frame_id for rf in res.ranked_frames}
    assert "blurry_0" not in ids
    assert len(res.ranked_frames) == 9
