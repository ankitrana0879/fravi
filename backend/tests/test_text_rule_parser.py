"""Tests for deterministic hard-rule text parsing and strict ordering in album queries."""

from __future__ import annotations

from services.scoring import AlbumQuerySpec, parse_text_rules, query_album_frames


def _make_frame(
    idx: int,
    *,
    left_ear: float = 0.85,
    right_ear: float = 0.85,
    eyes_open: bool = True,
    smile: float = 0.75,
    yaw: float = 2.0,
    pitch: float = 1.0,
    blur_score: float = 82.0,
    is_blurry: bool = False,
    fire_score: float = 78.0,
    face_count: int = 1,
) -> dict:
    expr_tags = ["smiling"] if smile >= 0.45 else ["serious/intense"]
    pose_tags = ["looking_at_camera"] if abs(yaw) <= 14.0 else ["looking_away"]
    return {
        "frame_id": f"f_{idx:02d}",
        "filename": f"frame_{idx:02d}.png",
        "timestamp_seconds": float(idx) * 0.5,
        "kept": True,
        "quality_score": blur_score,
        "metrics": {
            "blur_score": blur_score,
            "laplacian_variance": blur_score * 3.0,
            "motion_blur_score": blur_score,
            "exposure_score": 80.0,
            "exposure_status": "balanced",
            "mean_luminance": 125.0,
            "is_blurry": is_blurry,
        },
        "face_analysis": {
            "has_face": face_count > 0,
            "face_count": face_count,
            "main_face": (
                {
                    "eye_openness": (left_ear + right_ear) / 2.0,
                    "left_eye_openness": left_ear,
                    "right_eye_openness": right_ear,
                    "eyes_open": eyes_open,
                    "face_size_ratio": 0.14,
                    "head_pose": {"yaw": yaw, "pitch": pitch, "roll": 0.0},
                    "expression": {
                        "primary_expression": expr_tags[0],
                        "tags": expr_tags,
                        "expression_appeal_score": 82.0 if smile >= 0.45 else 58.0,
                        "is_blink": not eyes_open,
                        "is_mid_speech": False,
                        "signals": {"smile": smile},
                    },
                    "jawline": {"jawline_score": 72.0, "angle_note": "clean angle"},
                }
                if face_count > 0
                else None
            ),
        },
        "pose_tags": {"tag_keys": pose_tags, "tags": [{"tag": pose_tags[0], "confidence": 0.9}]},
        "fire_score_data": {
            "fire_score": fire_score,
            "components": {"laion_aesthetic": fire_score},
        },
    }


def test_eyes_open_hard_rule_top_10_all_open() -> None:
    frames = []
    # 10 open-eye frames with modest fire scores (70-79)
    for i in range(10):
        frames.append(_make_frame(i, left_ear=0.78, right_ear=0.80, eyes_open=True, fire_score=70.0 + i))
    # 5 closed-eye frames with HIGHER fire scores (95-99) that must rank BELOW open-eye frames
    for i in range(10, 15):
        frames.append(
            _make_frame(i, left_ear=0.14, right_ear=0.18, eyes_open=False, fire_score=95.0 + (i - 10))
        )

    res = query_album_frames(
        job_id="job_eyes",
        kept_manifest_frames=frames,
        spec=AlbumQuerySpec(custom_text="eyes open", limit=15, enforce_diversity=False),
        use_llm=False,
    )
    assert len(res.parsed_rules) == 1
    assert res.parsed_rules[0]["rule_id"] == "eyes_open"
    assert res.returned_count >= 10

    top_10 = res.ranked_frames[:10]
    for rf in top_10:
        assert rf.eyes_open is True
        assert rf.left_eye_openness is not None and rf.left_eye_openness >= 0.42
        assert rf.right_eye_openness is not None and rf.right_eye_openness >= 0.42


def test_smiling_looking_at_camera_not_blurry_and_compound_rules() -> None:
    frames = [
        # Passes all: eyes open, smiling, looking at camera, sharp
        *[
            _make_frame(i, eyes_open=True, smile=0.82, yaw=3.0, blur_score=85.0, fire_score=72.0)
            for i in range(8)
        ],
        # Fails smiling
        _make_frame(8, eyes_open=True, smile=0.10, yaw=2.0, blur_score=90.0, fire_score=98.0),
        # Fails looking at camera
        _make_frame(9, eyes_open=True, smile=0.85, yaw=35.0, blur_score=90.0, fire_score=98.0),
        # Fails sharp / not blurry
        _make_frame(
            10, eyes_open=True, smile=0.85, yaw=2.0, blur_score=18.0, is_blurry=True, fire_score=99.0
        ),
    ]

    for query, expected_ids in [
        ("smiling", {"f_00", "f_01", "f_02", "f_03", "f_04", "f_05", "f_06", "f_07", "f_09", "f_10"}),
        (
            "looking at camera",
            {"f_00", "f_01", "f_02", "f_03", "f_04", "f_05", "f_06", "f_07", "f_08", "f_10"},
        ),
        ("not blurry", {"f_00", "f_01", "f_02", "f_03", "f_04", "f_05", "f_06", "f_07", "f_08", "f_09"}),
    ]:
        res = query_album_frames(
            job_id="job_rules",
            kept_manifest_frames=frames,
            spec=AlbumQuerySpec(custom_text=query, limit=12, enforce_diversity=False),
            use_llm=False,
        )
        assert {rf.frame_id for rf in res.ranked_frames[:8]} <= expected_ids

    compound = query_album_frames(
        job_id="job_compound",
        kept_manifest_frames=frames,
        spec=AlbumQuerySpec(
            custom_text="eyes open and smiling and looking at camera and not blurry",
            limit=12,
            enforce_diversity=False,
        ),
        use_llm=False,
    )
    assert {r["rule_id"] for r in compound.parsed_rules} == {
        "eyes_open",
        "smiling",
        "looking_at_camera",
        "sharp",
    }
    assert {rf.frame_id for rf in compound.ranked_frames[:8]} == {f"f_{i:02d}" for i in range(8)}


def test_sparse_rule_matches_never_empty_and_sort_by_fewest_violations() -> None:
    frames = [
        _make_frame(0, eyes_open=True, smile=0.80, fire_score=70.0),
        _make_frame(1, eyes_open=True, smile=0.80, fire_score=72.0),
        # 1 violation (closed eyes, but smiling)
        _make_frame(2, eyes_open=False, left_ear=0.15, right_ear=0.15, smile=0.85, fire_score=88.0),
        # 2 violations (closed eyes + not smiling, highest fire)
        *[
            _make_frame(i, eyes_open=False, left_ear=0.15, right_ear=0.15, smile=0.10, fire_score=96.0)
            for i in range(3, 10)
        ],
    ]
    res = query_album_frames(
        job_id="job_sparse",
        kept_manifest_frames=frames,
        spec=AlbumQuerySpec(custom_text="eyes open and smiling", limit=10, enforce_diversity=False),
        use_llm=False,
    )
    assert res.returned_count >= 8
    assert res.fallback_message == "only found a few exact matches, here's the closest ones."
    # First 2 pass both rules; 3rd has 1 violation before 2-violation frames
    assert res.ranked_frames[0].frame_id in {"f_00", "f_01"}
    assert res.ranked_frames[1].frame_id in {"f_00", "f_01"}
    assert res.ranked_frames[2].frame_id == "f_02"


def test_negation_and_ignored_rule_ids() -> None:
    parsed = parse_text_rules("no sunglasses, without smiling, not blurry")
    assert {r.rule_id for r in parsed.rules} == {"no_sunglasses", "not_smiling", "sharp"}

    reduced = parse_text_rules("eyes open and smiling", ignored_rule_ids=["smiling"])
    assert [r.rule_id for r in reduced.rules] == ["eyes_open"]
