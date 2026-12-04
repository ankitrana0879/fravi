"""Deterministic plain-language rule parser for concrete album text queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedTextRule:
    """Single hard constraint extracted from user custom text."""

    rule_id: str
    label: str
    source_phrase: str


@dataclass(frozen=True)
class ParsedTextResult:
    """Extracted hard rules plus residual fuzzy vibe text for CLIP/LLM."""

    rules: list[ParsedTextRule]
    residual_text: str


# Ordered carefully so negated/longer phrases match before shorter positive ones.
_RULE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "eyes_open",
        "eyes open",
        re.compile(
            r"\b(?:both\s+)?(?:eyes?\s+open|open\s+eyes?|wide\s+eyes?|no\s+blinking|not\s+blinking|without\s+blinking)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "eyes_closed",
        "eyes closed",
        re.compile(
            r"\b(?:eyes?\s+closed|closed\s+eyes?|blinking|no\s+eyes?\s+open|without\s+eyes?\s+open)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "not_smiling",
        "no smile",
        re.compile(
            r"\b(?:no\s+smil(?:e|ing)|not\s+smil(?:e|ing)|without\s+smil(?:e|ing)|serious|intense)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "smiling",
        "smiling",
        re.compile(
            r"\b(?:smiling|smile|happy|grinning|laughing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "looking_away",
        "looking away",
        re.compile(
            r"\b(?:not\s+looking\s+at\s+(?:the\s+)?camera|looking\s+away|side\s+profile|profile\s+view)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "looking_at_camera",
        "looking at camera",
        re.compile(
            r"\b(?:looking\s+at\s+(?:the\s+)?camera|eye\s+contact|facing\s+(?:the\s+)?camera)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sharp",
        "not blurry",
        re.compile(
            r"\b(?:not\s+blurry|no\s+blur|without\s+blur|sharp|crisp|in\s+focus)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bright",
        "bright",
        re.compile(
            r"\b(?:bright|well\s+lit|well-lit|good\s+lighting)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dark",
        "dark / moody",
        re.compile(
            r"\b(?:dark|moody|low\s+light|low-light)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "solo",
        "solo",
        re.compile(
            r"\b(?:alone|solo|just\s+me|one\s+person|single\s+person)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "group",
        "group",
        re.compile(
            r"\b(?:group|multiple\s+people|friends|everyone|two\s+people)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "full_body",
        "full body",
        re.compile(
            r"\b(?:full\s+body|full-body|head\s+to\s+toe)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "close_up",
        "close up",
        re.compile(
            r"\b(?:close\s+up|close-up|closeup|headshot)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "arms_up",
        "arms up",
        re.compile(
            r"\b(?:arms?\s+up|hands?\s+up|raised\s+arms?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hand_on_face",
        "hand on face",
        re.compile(
            r"\b(?:hands?\s+on\s+face|hand\s+on\s+chin|touching\s+face)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "peace_sign",
        "peace sign",
        re.compile(
            r"\b(?:peace\s+sign|v\s+sign)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "flexed_arms",
        "flexed arms",
        re.compile(
            r"\b(?:flexed\s+arms?|flexing|biceps?|arm\s+flex)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hair",
        "hair",
        re.compile(
            r"\b(?:hair|hand\s+in\s+hair|hair\s+tuck)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_sunglasses",
        "no sunglasses",
        re.compile(
            r"\b(?:no\s+sunglasses|without\s+sunglasses|not\s+wearing\s+sunglasses)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sunglasses",
        "sunglasses",
        re.compile(
            r"\b(?:sunglasses|shades)\b",
            re.IGNORECASE,
        ),
    ),
]


def parse_text_rules(
    text: str | None,
    ignored_rule_ids: list[str] | None = None,
) -> ParsedTextResult:
    """Parse plain-language hard constraints and return remaining fuzzy vibe text."""
    raw = (text or "").strip()
    if not raw:
        return ParsedTextResult(rules=[], residual_text="")

    ignored = set(ignored_rule_ids or [])
    matched_rules: list[ParsedTextRule] = []
    seen_ids: set[str] = set()
    working = raw

    for rule_id, label, pattern in _RULE_PATTERNS:
        m = pattern.search(working)
        if not m:
            continue
        phrase = m.group(0).strip()
        working = pattern.sub(" ", working)
        if rule_id in ignored or rule_id in seen_ids:
            continue
        seen_ids.add(rule_id)
        matched_rules.append(
            ParsedTextRule(rule_id=rule_id, label=label, source_phrase=phrase)
        )

    # Clean leftover conjunctions/punctuation from residual text
    residual = re.sub(r"\b(?:and|with|plus|only|in|the|a|an)\b", " ", working, flags=re.IGNORECASE)
    residual = re.sub(r"[,;·]+", " ", residual)
    residual = re.sub(r"\s+", " ", residual).strip()

    return ParsedTextResult(rules=matched_rules, residual_text=residual)


def _collect_rule_tags(item: dict[str, Any]) -> set[str]:
    tags: set[str] = set()
    for key in ("pose_tags", "hand_gestures", "gym_fit_poses", "upper_body_angles"):
        section = item.get(key) or {}
        for t in section.get("tag_keys", []) or []:
            tags.add(str(t).lower())
        for t in section.get("gesture_keys", []) or []:
            tags.add(str(t).lower())
        for list_key in ("tags", "gestures"):
            for t in section.get(list_key, []) or []:
                if isinstance(t, dict):
                    for k in ("tag", "key"):
                        if t.get(k):
                            tags.add(str(t[k]).lower())
                elif isinstance(t, str):
                    tags.add(t.lower())
    for mid in (item.get("pose_library") or {}).get("match_ids", []) or []:
        tags.add(str(mid).lower())
    return tags


def evaluate_text_rules(
    item: dict[str, Any],
    rules: list[ParsedTextRule],
) -> tuple[bool, int, list[str]]:
    """Evaluate all parsed hard rules against a single frame manifest dict.

    Returns (passed_all, violation_count, matched_labels).
    """
    if not rules:
        return True, 0, []

    face = item.get("face_analysis") or {}
    has_face = bool(face.get("has_face"))
    main_face = face.get("main_face") if has_face else None
    face_count = int(face.get("face_count", 1 if has_face else 0))

    expr = (main_face.get("expression") if main_face else None) or {}
    expr_tags = {str(t).lower() for t in (expr.get("tags") or [])}
    signals = expr.get("signals") or {}
    smile_sig = float(signals.get("smile_intensity", signals.get("smile", 0.0)))

    head_pose = (main_face.get("head_pose") if main_face else None) or {}
    yaw = abs(float(head_pose.get("yaw", 0.0)))
    pitch = abs(float(head_pose.get("pitch", 0.0)))

    left_ear = float(main_face.get("left_eye_openness", 0.0)) if main_face else 0.0
    right_ear = float(main_face.get("right_eye_openness", 0.0)) if main_face else 0.0
    eye_open_flag = bool(main_face.get("eyes_open", False)) if main_face else False
    is_blink = bool(expr.get("is_blink", False))

    metrics = item.get("metrics") or {}
    blur_score = float(metrics.get("blur_score", item.get("quality_score", 50.0)))
    is_blurry = bool(metrics.get("is_blurry", False))
    luminance = float(metrics.get("mean_luminance", 110.0))
    exposure_score = float(metrics.get("exposure_score", 50.0))

    all_tags = _collect_rule_tags(item)
    violations = 0
    matched_labels: list[str] = []

    for rule in rules:
        rid = rule.rule_id
        passed = False

        if rid == "eyes_open":
            passed = (
                main_face is not None
                and eye_open_flag
                and not is_blink
                and left_ear >= 0.42
                and right_ear >= 0.42
            )
        elif rid == "eyes_closed":
            passed = main_face is not None and (
                not eye_open_flag or is_blink or min(left_ear, right_ear) < 0.42
            )
        elif rid == "smiling":
            passed = main_face is not None and (
                smile_sig >= 0.38
                or bool(
                    expr_tags
                    & {"smiling", "laughing", "soft smile", "soft_smile", "genuine_smile"}
                )
            )
        elif rid == "not_smiling":
            passed = main_face is not None and (
                smile_sig < 0.38
                and not (
                    expr_tags
                    & {"smiling", "laughing", "soft smile", "soft_smile", "genuine_smile"}
                )
            )
        elif rid == "looking_at_camera":
            passed = main_face is not None and (
                (yaw <= 18.0 and pitch <= 18.0)
                or bool(all_tags & {"looking_at_camera", "facing_camera"})
            )
        elif rid == "looking_away":
            passed = main_face is not None and (
                yaw > 16.0
                or bool(all_tags & {"looking_away", "side_profile", "three_quarter"})
            )
        elif rid == "sharp":
            passed = (not is_blurry) and blur_score >= 42.0
        elif rid == "bright":
            passed = luminance >= 75.0 and exposure_score >= 45.0
        elif rid == "dark":
            passed = luminance <= 110.0
        elif rid == "solo":
            passed = face_count == 1
        elif rid == "group":
            passed = face_count >= 2
        elif rid == "full_body":
            passed = ("full_body" in all_tags) or bool(
                (item.get("body_pose") or {}).get("is_full_body")
            )
        elif rid == "close_up":
            passed = main_face is not None and (
                float(main_face.get("face_size_ratio", 0.0)) >= 0.06
                or bool(all_tags & {"close_up", "soft_portrait"})
            )
        elif rid == "arms_up":
            passed = bool(
                all_tags
                & {
                    "arms_up",
                    "hands_up",
                    "raised_arms",
                    "hands_behind_head_flex",
                    "overhead_stretch",
                    "front_double_bicep",
                    "front_double_biceps",
                }
            )
        elif rid == "hand_on_face":
            passed = bool(
                all_tags
                & {
                    "hand_on_face",
                    "hand_on_face_chin",
                    "hand_on_chin",
                    "covering_half_face",
                    "cheek_rest",
                }
            )
        elif rid == "peace_sign":
            passed = "peace_sign" in all_tags
        elif rid == "flexed_arms":
            passed = bool(
                all_tags
                & {
                    "flexed_arms",
                    "biceps_flexed",
                    "front_double_bicep",
                    "front_double_biceps",
                    "arm_definition",
                    "defined_arm_angle",
                    "gym_mirror_flex",
                    "gym_flex",
                }
            )
        elif rid == "hair":
            passed = bool(
                all_tags & {"hand_in_hair", "hair_tuck", "tucking_hair_behind_ear", "hair"}
            )
        elif rid == "no_sunglasses":
            passed = (
                main_face is not None
                and float(main_face.get("eye_openness", 0.0)) >= 0.30
                and "sunglasses" not in all_tags
            )
        elif rid == "sunglasses":
            passed = "sunglasses" in all_tags

        if passed:
            matched_labels.append(rule.label)
        else:
            violations += 1

    return violations == 0, violations, matched_labels
