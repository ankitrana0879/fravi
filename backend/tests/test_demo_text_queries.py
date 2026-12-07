"""Real demo-video end-to-end verification of all custom text queries, priorities, and top-10 results."""

from __future__ import annotations

from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def _create_demo_album(
    custom_text: str | None,
    *,
    poses: list[str] | None = None,
    expressions: list[str] | None = None,
    min_jawline_score: float | None = None,
) -> tuple[dict, dict[str, dict]]:
    demo = client.post("/api/demo/load")
    assert demo.status_code in (200, 201)
    job_id = demo.json()["upload"]["job_id"]

    frames_resp = client.get(f"/api/jobs/{job_id}/frames")
    assert frames_resp.status_code == 200
    frames_by_id = {f["frame_id"]: f for f in frames_resp.json()["frames"]}

    alb_resp = client.post(
        "/api/albums",
        json={
            "job_id": job_id,
            "poses": poses or [],
            "expressions": expressions or [],
            "min_jawline_score": min_jawline_score,
            "custom_text": custom_text,
            "match_mode": "OR",
            "limit": 12,
            "enforce_diversity": False,
            "use_llm": False,
        },
    )
    assert alb_resp.status_code == 201
    return alb_resp.json(), frames_by_id


def test_demo_video_all_custom_text_scenarios() -> None:
    # 1. "eyes open" -> all top 10 have both eyes open
    alb_eyes, frames_by_id = _create_demo_album("eyes open")
    assert len(alb_eyes["ranked_frames"]) >= 10
    for rf in alb_eyes["ranked_frames"][:10]:
        assert rf["eyes_open"] is True
        assert rf["left_eye_openness"] is not None and rf["left_eye_openness"] >= 0.42
        assert rf["right_eye_openness"] is not None and rf["right_eye_openness"] >= 0.42

    # 2. "smiling" -> all top 10 are smiling
    alb_smile, _ = _create_demo_album("smiling")
    assert len(alb_smile["ranked_frames"]) >= 10
    for rf in alb_smile["ranked_frames"][:10]:
        mf = frames_by_id[rf["frame_id"]]["face_analysis"]["main_face"]
        expr = mf["expression"]
        tags = {t.lower() for t in expr["tags"]}
        sig = expr["signals"].get("smile_intensity", 0.0)
        assert sig >= 0.38 or bool(tags & {"soft_smile", "genuine_smile", "smiling", "laughing"})

    # 3. "looking at camera" -> top 10 pass looking at camera
    alb_cam, _ = _create_demo_album("looking at camera")
    assert len(alb_cam["ranked_frames"]) >= 8
    for rf in alb_cam["ranked_frames"][:10]:
        mf = frames_by_id[rf["frame_id"]]["face_analysis"]["main_face"]
        yaw = abs(mf["head_pose"]["yaw"])
        pitch = abs(mf["head_pose"]["pitch"])
        pose_keys = set(frames_by_id[rf["frame_id"]]["pose_tags"]["tag_keys"])
        assert (
            (yaw <= 18.0 and pitch <= 18.0)
            or ("facing_camera" in pose_keys)
            or ("looking_at_camera" in pose_keys)
        )

    # 4. "eyes open and smiling" -> all top results pass both
    alb_both, _ = _create_demo_album("eyes open and smiling")
    assert {r["rule_id"] for r in alb_both["parsed_rules"]} == {"eyes_open", "smiling"}
    assert len(alb_both["ranked_frames"]) >= 8
    for rf in alb_both["ranked_frames"][:10]:
        assert rf["eyes_open"] is True
        mf = frames_by_id[rf["frame_id"]]["face_analysis"]["main_face"]
        assert mf["expression"]["signals"]["smile_intensity"] >= 0.38

    # 5. "not blurry" -> all top 10 have blur_score >= 42
    alb_sharp, _ = _create_demo_album("not blurry")
    assert len(alb_sharp["ranked_frames"]) >= 10
    for rf in alb_sharp["ranked_frames"][:10]:
        assert frames_by_id[rf["frame_id"]]["metrics"]["blur_score"] >= 42.0

    # 6. "arms up" -> top results match arms/flex or never-empty fallback
    alb_arms, _ = _create_demo_album("arms up")
    assert alb_arms["returned_count"] >= 8
    assert alb_arms["parsed_rules"][0]["rule_id"] == "arms_up"

    # 7. "soft girl aesthetic" vs "gym pics" -> results visibly differ
    alb_soft, _ = _create_demo_album("soft girl aesthetic")
    alb_gym, _ = _create_demo_album("gym pics")
    soft_ids = [rf["frame_id"] for rf in alb_soft["ranked_frames"][:10]]
    gym_ids = [rf["frame_id"] for rf in alb_gym["ranked_frames"][:10]]
    assert soft_ids != gym_ids
    assert alb_soft["unmeasured_text_note"] is not None

    # 8. "dark and moody" -> never-empty >= 8 and parsed dark rule
    alb_dark, _ = _create_demo_album("dark and moody")
    assert alb_dark["returned_count"] >= 8
    assert alb_dark["parsed_rules"][0]["rule_id"] == "dark"

    # 9. Typing text while Jawline is selected -> results follow text ("smiling"), not Jawline
    alb_jaw_plus_smile, _ = _create_demo_album(
        "smiling",
        poses=["side_profile", "three_quarter"],
        min_jawline_score=55,
    )
    for rf in alb_jaw_plus_smile["ranked_frames"][:10]:
        mf = frames_by_id[rf["frame_id"]]["face_analysis"]["main_face"]
        assert mf["expression"]["signals"]["smile_intensity"] >= 0.38

    # 10. Empty text -> normal card behavior (Jawline card)
    alb_jaw_only, _ = _create_demo_album(
        None,
        poses=["side_profile", "three_quarter"],
        min_jawline_score=55,
    )
    assert alb_jaw_only["returned_count"] >= 8
    assert [rf["frame_id"] for rf in alb_jaw_only["ranked_frames"][:10]] != [
        rf["frame_id"] for rf in alb_jaw_plus_smile["ranked_frames"][:10]
    ]
