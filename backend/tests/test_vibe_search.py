"""Tests for natural-language vibe translation, CLIP similarity ranking, and LLM integration."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from services.scoring import (
    TRENDING_VIBES,
    rank_frames_by_vibe,
    translate_vibe_to_weights,
)


def test_trending_vibes_translate_to_structured_weights() -> None:
    assert len(TRENDING_VIBES) >= 7
    for vibe in TRENDING_VIBES:
        tr = translate_vibe_to_weights(vibe, use_llm=False)
        assert tr.vibe == vibe
        assert tr.summary
        total_w = (
            tr.fire_weights.technical_quality
            + tr.fire_weights.composition
            + tr.fire_weights.lighting
            + tr.fire_weights.expression
            + tr.fire_weights.pose_confidence
            + tr.fire_weights.laion_aesthetic
            + (tr.fire_weights.jawline if tr.fire_weights.include_jawline else 0.0)
        )
        assert total_w > 0.5

    clean_boy = translate_vibe_to_weights("clean boy vibes", use_llm=False)
    assert "model face" in clean_boy.preferred_expressions
    assert "standing" in clean_boy.preferred_pose_keys

    arms = translate_vibe_to_weights("make my arms look defined", use_llm=False)
    assert "arm_definition" in arms.preferred_upper_body_keys
    assert "biceps_flexed" in arms.preferred_upper_body_keys


def test_llm_translator_path_with_mocked_openai(monkeypatch) -> None:
    import httpx

    class _FakeResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "Golden hour warm editorial glow with soft smile.",
                                    "fire_weights": {
                                        "technical_quality": 0.15,
                                        "composition": 0.25,
                                        "lighting": 0.25,
                                        "expression": 0.20,
                                        "pose_confidence": 0.05,
                                        "laion_aesthetic": 0.10,
                                        "jawline": 0.0,
                                        "include_jawline": False,
                                    },
                                    "preferred_expressions": ["soft smile", "smiling"],
                                    "preferred_pose_keys": ["head_tilt"],
                                    "preferred_gesture_keys": ["hand_in_hair"],
                                    "preferred_upper_body_keys": [],
                                    "preferred_gym_fit_keys": [],
                                    "preferred_library_ids": ["tucking_hair_behind_ear"],
                                }
                            )
                        }
                    }
                ]
            }

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _FakeResp())

    tr = translate_vibe_to_weights("golden hour cozy film", use_llm=True)
    assert tr.source == "llm_openai"
    assert tr.fire_weights.lighting == 0.25
    assert tr.preferred_expressions == ["soft smile", "smiling"]
    assert tr.preferred_pose_keys == ["head_tilt"]
    assert tr.preferred_gesture_keys == ["hand_in_hair"]


def test_clip_vibe_search_ranks_matching_frame_higher(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAVI_LIGHTWEIGHT_MODE", "0")
    # Frame 1: bright clean portrait-like image + matching arm-definition tags
    f1_path = tmp_path / "frame_00001.png"
    img1 = np.full((320, 320, 3), 185, dtype=np.uint8)
    cv2.rectangle(img1, (90, 90), (230, 300), (145, 130, 120), -1)
    cv2.imwrite(str(f1_path), img1)

    # Frame 2: dark plain frame without matching tags
    f2_path = tmp_path / "frame_00002.png"
    img2 = np.full((320, 320, 3), 25, dtype=np.uint8)
    cv2.imwrite(str(f2_path), img2)

    base_fire = {
        "fire_score": 70.0,
        "tier": "solid",
        "components": {
            "technical_quality": 85.0,
            "composition": 80.0,
            "lighting": 82.0,
            "expression": 75.0,
            "pose_confidence": 85.0,
            "laion_aesthetic": 60.0,
            "jawline": None,
        },
        "effective_weights": {},
        "composition_detail": {
            "composition_score": 80.0,
            "rule_of_thirds_score": 80.0,
            "headroom_score": 80.0,
            "centering_score": 80.0,
            "background_cleanliness_score": 80.0,
            "subject_anchor_x": 0.5,
            "subject_anchor_y": 0.35,
            "headroom_ratio": 0.12,
            "background_edge_density": 0.02,
        },
        "lighting_detail": {
            "lighting_score": 82.0,
            "exposure_balance_score": 85.0,
            "subject_illumination_score": 85.0,
            "tonal_contrast_score": 75.0,
            "subject_luminance": 135.0,
        },
        "laion_detail": {
            "score_0_100": 60.0,
            "raw_score": 5.8,
            "model_name": "LAION-AI/sa_0_4_vit_b_32_linear",
            "available": True,
        },
    }

    weak_fire = {
        **base_fire,
        "components": {
            **base_fire["components"],
            "technical_quality": 45.0,
            "composition": 45.0,
            "lighting": 35.0,
            "expression": 40.0,
            "pose_confidence": 40.0,
        },
    }

    kept_frames = [
        {
            "frame_id": "frame_00001",
            "path": str(f1_path),
            "quality_score": 85.0,
            "fire_score_data": base_fire,
            "face_analysis": {
                "has_face": True,
                "main_face": {"expression": {"tags": ["serious/intense", "model face"]}},
            },
            "upper_body_angles": {
                "tags": [
                    {"key": "arm_definition", "label": "arms looking defined rn 💪", "confidence": 0.92},
                    {"key": "biceps_flexed", "label": "bicep angle hits 💫", "confidence": 0.88},
                ]
            },
            "gym_fit_poses": {
                "tags": [{"key": "flexed_arms", "label": "arms flexed 💪", "confidence": 0.90}]
            },
        },
        {
            "frame_id": "frame_00002",
            "path": str(f2_path),
            "quality_score": 45.0,
            "fire_score_data": weak_fire,
            "face_analysis": {"has_face": False, "main_face": None},
            "upper_body_angles": {"tags": []},
            "gym_fit_poses": {"tags": []},
        },
    ]

    cache_path = tmp_path / "clip_embeddings.npz"
    result = rank_frames_by_vibe(
        vibe="make my arms look defined",
        kept_manifest_frames=kept_frames,
        embeddings_cache_path=cache_path,
        use_llm=False,
    )

    assert cache_path.is_file()
    assert len(result.ranked_frames) == 2
    assert result.ranked_frames[0].frame_id == "frame_00001"
    assert result.ranked_frames[0].rank == 1
    assert result.ranked_frames[0].vibe_score > result.ranked_frames[1].vibe_score
    assert len(result.ranked_frames[0].matched_vibe_tags) >= 2
