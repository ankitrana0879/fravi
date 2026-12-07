"""Pydantic schemas for Fravi API responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FFmpegInfo(BaseModel):
    """FFmpeg availability details reported by the health endpoint."""

    available: bool
    binary_path: str | None = None
    ffprobe_path: str | None = None
    version: str | None = None


class HealthResponse(BaseModel):
    """System health status response."""

    status: str
    service: str
    version: str
    max_upload_mb: int
    allowed_formats: list[str]
    storage_ready: bool
    ffmpeg: FFmpegInfo


class UploadResponse(BaseModel):
    """Response returned after saving an uploaded video."""

    job_id: str
    filename: str
    stored_filename: str
    format: str
    size_bytes: int
    content_type: str
    status: str
    message: str
    created_at: str
    expires_at: str | None = None
    privacy_notice: str = "ur video stays private — auto-deletes after 24h"


class VideoResolution(BaseModel):
    """Width and height of a video or frame in pixels."""

    width: int
    height: int


class ExtractRequest(BaseModel):
    """Optional configuration for starting frame extraction."""

    sample_fps: float = Field(default=4.0, gt=0, le=60)
    include_keyframes: bool = True
    image_format: Literal["png", "jpg"] = "png"
    fire_weights: "FireScoreWeightsSchema | None" = None


class FireScoreWeightsSchema(BaseModel):
    """Configurable weights for the overall 0-100 fire score."""

    technical_quality: float = Field(default=0.20, ge=0.0, le=1.0)
    composition: float = Field(default=0.18, ge=0.0, le=1.0)
    lighting: float = Field(default=0.14, ge=0.0, le=1.0)
    expression: float = Field(default=0.18, ge=0.0, le=1.0)
    pose_confidence: float = Field(default=0.12, ge=0.0, le=1.0)
    laion_aesthetic: float = Field(default=0.10, ge=0.0, le=1.0)
    jawline: float = Field(default=0.08, ge=0.0, le=1.0)
    include_jawline: bool = True


class CompositionBreakdownSchema(BaseModel):
    """Detailed composition sub-scores (0-100)."""

    composition_score: float
    rule_of_thirds_score: float
    headroom_score: float
    centering_score: float
    background_cleanliness_score: float
    subject_anchor_x: float
    subject_anchor_y: float
    headroom_ratio: float
    background_edge_density: float


class LightingQualityBreakdownSchema(BaseModel):
    """Detailed lighting quality sub-scores (0-100)."""

    lighting_score: float
    exposure_balance_score: float
    subject_illumination_score: float
    tonal_contrast_score: float
    subject_luminance: float


class LaionAestheticSchema(BaseModel):
    """Pretrained LAION CLIP aesthetic score."""

    score_0_100: float
    raw_score: float
    model_name: str
    available: bool


class FireScoreComponentsSchema(BaseModel):
    """Individual 0-100 component scores feeding into the fire score."""

    technical_quality: float
    composition: float
    lighting: float
    expression: float | None = None
    pose_confidence: float
    laion_aesthetic: float | None = None
    jawline: float | None = None


class FireScoreResultSchema(BaseModel):
    """Overall 0-100 fire score with breakdown and normalized active weights."""

    fire_score: float
    tier: str
    components: FireScoreComponentsSchema
    effective_weights: dict[str, float]
    composition_detail: CompositionBreakdownSchema
    lighting_detail: LightingQualityBreakdownSchema
    laion_detail: LaionAestheticSchema | None = None


class VibeSearchRequest(BaseModel):
    """Natural-language vibe search query."""

    vibe: str = Field(min_length=1, max_length=240)
    top_k: int = Field(default=12, ge=1, le=200)
    use_llm: bool = True


class VibeTranslationSchema(BaseModel):
    """Structured translation of a natural-language vibe into filter weights & target tags."""

    vibe: str
    summary: str
    source: str
    fire_weights: FireScoreWeightsSchema
    preferred_expressions: list[str] = Field(default_factory=list)
    preferred_pose_keys: list[str] = Field(default_factory=list)
    preferred_gesture_keys: list[str] = Field(default_factory=list)
    preferred_upper_body_keys: list[str] = Field(default_factory=list)
    preferred_gym_fit_keys: list[str] = Field(default_factory=list)
    preferred_library_ids: list[str] = Field(default_factory=list)
    clip_blend_weight: float = 0.45


class VibeRankedFrameSchema(BaseModel):
    """Ranked frame returned by a vibe search query."""

    frame_id: str
    rank: int
    vibe_score: float
    clip_similarity_score: float
    weighted_filter_score: float
    tag_alignment_score: float
    matched_vibe_tags: list[str] = Field(default_factory=list)


class VibeSearchResponse(BaseModel):
    """Ranked vibe search response with translation metadata."""

    job_id: str
    vibe: str
    translation: VibeTranslationSchema
    ranked_frames: list[VibeRankedFrameSchema]


class AlbumCreateRequest(BaseModel):
    """Unified multi-filter + custom vibe request for POST /albums."""

    job_id: str | None = None
    poses: list[str] = Field(default_factory=list)
    expressions: list[str] = Field(default_factory=list)
    min_jawline_score: float | None = Field(default=None, ge=0.0, le=100.0)
    min_aesthetic_score: float | None = Field(default=None, ge=0.0, le=100.0)
    min_fire_score: float | None = Field(default=None, ge=0.0, le=100.0)
    custom_text: str | None = Field(default=None, max_length=240)
    match_mode: Literal["AND", "OR"] = "AND"
    limit: int = Field(default=30, ge=1, le=100)
    album_title: str | None = Field(default=None, max_length=120)
    enforce_diversity: bool = True
    strictness: float = Field(default=50.0, ge=0.0, le=100.0)
    use_llm: bool = True
    ignored_rule_ids: list[str] = Field(default_factory=list)


class AlbumRegenerateRequest(BaseModel):
    """Filter overrides for regenerating an album from cached analysis without re-processing video."""

    poses: list[str] | None = None
    expressions: list[str] | None = None
    min_jawline_score: float | None = Field(default=None, ge=0.0, le=100.0)
    min_aesthetic_score: float | None = Field(default=None, ge=0.0, le=100.0)
    min_fire_score: float | None = Field(default=None, ge=0.0, le=100.0)
    custom_text: str | None = Field(default=None, max_length=240)
    match_mode: Literal["AND", "OR"] | None = None
    limit: int | None = Field(default=None, ge=1, le=100)
    album_title: str | None = Field(default=None, max_length=120)
    enforce_diversity: bool | None = None
    strictness: float | None = Field(default=None, ge=0.0, le=100.0)
    use_llm: bool = True
    ignored_rule_ids: list[str] | None = None


class AlbumRankedFrameSchema(BaseModel):
    """Single ranked frame in an album with scores, cluster ID, sections, and tags."""

    frame_id: str
    filename: str
    url: str
    thumbnail_url: str | None = None
    timestamp_seconds: float
    rank: int
    album_score: float
    selected_filter_score: float
    overall_fire_score: float
    matched_filters: list[str] = Field(default_factory=list)
    all_tags: list[str] = Field(default_factory=list)
    vibe_score: float | None = None
    diversity_cluster_id: str | None = None
    section_keys: list[str] = Field(default_factory=list)
    is_fallback: bool = False
    eye_openness: float | None = None
    left_eye_openness: float | None = None
    right_eye_openness: float | None = None
    eyes_open: bool | None = None


class AlbumSectionSchema(BaseModel):
    """Auto-grouped section of curated album frames."""

    key: str
    title: str
    emoji: str
    subtitle: str
    frame_count: int
    frames: list[AlbumRankedFrameSchema] = Field(default_factory=list)


class AlbumResponse(BaseModel):
    """Response returned by POST /albums with diversity metrics, auto-grouped sections, and suggestions."""

    album_id: str
    job_id: str
    title: str
    match_mode: Literal["AND", "OR"]
    status: str
    total_matches: int
    returned_count: int
    truncated: bool
    conflicts: list[str] = Field(default_factory=list)
    empty_message: str | None = None
    relax_suggestions: list[str] = Field(default_factory=list)
    vibe_summary: str | None = None
    enforce_diversity: bool = True
    diversity_clusters_represented: int = 0
    diversity_suppressed_count: int = 0
    used_cached_analysis: bool = True
    regenerated_from_album_id: str | None = None
    fallback_tier: int | None = None
    fallback_message: str | None = None
    query_spec: dict[str, Any] = Field(default_factory=dict)
    parsed_rules: list[dict[str, str]] = Field(default_factory=list)
    unmeasured_text_note: str | None = None
    sections: list[AlbumSectionSchema] = Field(default_factory=list)
    ranked_frames: list[AlbumRankedFrameSchema] = Field(default_factory=list)
    created_at: str


class FrameQualityMetricsSchema(BaseModel):
    """Sub-scores (0-100) and raw diagnostics for frame technical quality."""

    blur_score: float
    laplacian_variance: float
    motion_blur_score: float
    exposure_score: float
    exposure_status: str
    mean_luminance: float
    noise_score: float
    noise_sigma: float
    compression_score: float
    blockiness_ratio: float


class HeadPoseSchema(BaseModel):
    """Euler angles in degrees for head orientation."""

    yaw: float
    pitch: float
    roll: float


class FaceBoundingBoxSchema(BaseModel):
    """Normalized and pixel bounding box for a detected face."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    width_ratio: float
    height_ratio: float
    area_ratio: float
    center_x: float
    center_y: float
    pixel_x: int
    pixel_y: int
    pixel_width: int
    pixel_height: int


class ExpressionSignalsSchema(BaseModel):
    """Normalized expression signals computed from landmarks and blendshapes."""

    smile_intensity: float
    smile_asymmetry: float
    mouth_openness: float
    mouth_funnel_pucker: float
    brow_lift: float
    brow_tension: float
    eye_openness: float


class ExpressionAnalysisSchema(BaseModel):
    """Per-face expression tags and appeal score (0-100)."""

    primary_expression: str
    tags: list[str]
    expression_appeal_score: float
    is_blink: bool
    is_mid_speech: bool
    signals: ExpressionSignalsSchema


class JawlineMetricsSchema(BaseModel):
    """Detailed angle, contour, and lighting sub-scores (0-100) for jawline visibility."""

    jaw_angle_sharpness: float
    contour_clarity: float
    symmetry_score: float
    chin_to_jaw_definition: float
    neck_to_jaw_separation: float
    pose_angle_score: float
    lighting_definition_score: float
    jaw_luminance: float
    under_jaw_shadow_contrast: float


class JawlineAnalysisSchema(BaseModel):
    """Overall 0-100 score showing how clearly angle & lighting highlight the jawline."""

    jawline_score: float
    angle_note: str
    metrics: JawlineMetricsSchema


class DetectedFaceSchema(BaseModel):
    """Per-face measurements extracted from MediaPipe Face Mesh."""

    face_index: int
    is_main_subject: bool
    subject_score: float
    landmark_count: int
    landmarks_468: list[list[float]]
    head_pose: HeadPoseSchema
    eye_openness: float
    left_eye_openness: float
    right_eye_openness: float
    eyes_open: bool
    face_size_ratio: float
    face_size_pct: float
    face_visibility: float
    clipped_edges: list[str]
    bounding_box: FaceBoundingBoxSchema
    expression: ExpressionAnalysisSchema | None = None
    jawline: JawlineAnalysisSchema | None = None


class FaceAnalysisSchema(BaseModel):
    """Per-frame face mesh metadata stored on each analyzed frame."""

    has_face: bool
    face_count: int
    eligible_for_body_pose: bool = True
    main_subject_index: int | None = None
    main_face: DetectedFaceSchema | None = None
    faces: list[DetectedFaceSchema] = Field(default_factory=list)


class PoseKeypointSchema(BaseModel):
    """Single MediaPipe Pose keypoint (0..32)."""

    index: int
    name: str
    x: float
    y: float
    z: float
    visibility: float
    in_frame: bool


class TorsoOrientationSchema(BaseModel):
    """3D/2D orientation metrics for the upper torso."""

    yaw_estimate_deg: float
    shoulder_tilt_deg: float
    hip_tilt_deg: float
    orientation_label: str


class ArmAnglesSchema(BaseModel):
    """Shoulder abduction and elbow bend angles in degrees."""

    left_shoulder_angle_deg: float | None = None
    right_shoulder_angle_deg: float | None = None
    left_elbow_angle_deg: float | None = None
    right_elbow_angle_deg: float | None = None
    left_elbow_bend_deg: float | None = None
    right_elbow_bend_deg: float | None = None


class WristRelativePositionSchema(BaseModel):
    """Position of a wrist relative to face, head, and chest landmarks."""

    side: str
    visible: bool
    zone: str
    near_face: bool
    near_head: bool
    near_chest: bool
    distance_to_face_ratio: float | None = None
    dx_from_chest_ratio: float | None = None
    dy_from_chest_ratio: float | None = None


class BodyFramingSchema(BaseModel):
    """How much of the body is visible in the frame."""

    framing_type: str
    body_coverage_ratio: float
    visible_regions: list[str]


class BodyPoseMetricsSchema(BaseModel):
    """Structured helper metrics computed from the 33 body keypoints."""

    shoulder_width_ratio: float
    shoulder_width_px: float
    torso_orientation: TorsoOrientationSchema
    arm_angles: ArmAnglesSchema
    left_wrist: WristRelativePositionSchema
    right_wrist: WristRelativePositionSchema
    body_lean_angle_deg: float
    body_lean_direction: str
    left_side_visibility: float
    right_side_visibility: float
    dominant_side: str
    framing: BodyFramingSchema


class BodyPoseSchema(BaseModel):
    """Per-frame structured body pose metadata stored on each analyzed frame."""

    has_pose: bool
    keypoint_count: int
    keypoints: list[PoseKeypointSchema] = Field(default_factory=list)
    metrics: BodyPoseMetricsSchema | None = None


class PoseTagPredictionSchema(BaseModel):
    """Rule-based pose/angle tag prediction with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


class PoseClassificationSchema(BaseModel):
    """Multi-tag pose and camera-angle classification for a frame."""

    tags: list[PoseTagPredictionSchema] = Field(default_factory=list)
    tag_keys: list[str] = Field(default_factory=list)
    tag_labels: list[str] = Field(default_factory=list)
    top_tag: str | None = None


class HandLandmarkPointSchema(BaseModel):
    """Single MediaPipe Hand landmark (0..20)."""

    index: int
    name: str
    x: float
    y: float
    z: float


class FingerStatesSchema(BaseModel):
    """Finger extension booleans and hand geometry metrics."""

    thumb_extended: bool
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool
    thumb_index_pinch_ratio: float
    index_middle_spread_ratio: float
    palm_size: float


class DetectedHandSchema(BaseModel):
    """21-landmark hand detection with finger states and bounding box."""

    hand_index: int
    handedness: str
    confidence: float
    landmark_count: int
    landmarks_21: list[HandLandmarkPointSchema]
    finger_states: FingerStatesSchema
    center_x: float
    center_y: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class GesturePredictionSchema(BaseModel):
    """Rule-based hand/arm gesture tag with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


class HandGestureAnalysisSchema(BaseModel):
    """Per-frame MediaPipe Hands detections and classified gestures."""

    has_hands: bool
    hand_count: int
    hands: list[DetectedHandSchema] = Field(default_factory=list)
    gestures: list[GesturePredictionSchema] = Field(default_factory=list)
    gesture_keys: list[str] = Field(default_factory=list)
    gesture_labels: list[str] = Field(default_factory=list)
    top_gesture: str | None = None


class UpperBodyLightingMetricsSchema(BaseModel):
    """Frame-quality and directional side-lighting metrics for upper-body definition."""

    side_lighting_score: float
    side_luminance_delta: float
    arm_definition_contrast: float
    delt_line_contrast: float
    shoulder_to_hip_ratio: float | None = None
    frame_sharpness_ok: bool


class UpperBodyTagPredictionSchema(BaseModel):
    """Upper-body angle tag prediction with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


class UpperBodyAnalysisSchema(BaseModel):
    """Per-frame gender-neutral upper-body angle tags and lighting metrics."""

    available: bool
    tags: list[UpperBodyTagPredictionSchema] = Field(default_factory=list)
    tag_keys: list[str] = Field(default_factory=list)
    tag_labels: list[str] = Field(default_factory=list)
    top_tag: str | None = None
    lighting_metrics: UpperBodyLightingMetricsSchema | None = None
    framing_note: str = ""


class ForearmOrientationSchema(BaseModel):
    """Forearm orientation and angle relative to vertical up."""

    left_direction: str
    right_direction: str
    left_angle_from_up_deg: float | None = None
    right_angle_from_up_deg: float | None = None


class GymFitTagPredictionSchema(BaseModel):
    """Physique pose tag prediction with confidence score."""

    key: str
    label: str
    confidence: float
    reason: str


class GymFitAnalysisSchema(BaseModel):
    """Per-frame Gym Fit physique pose classifications."""

    available: bool
    tags: list[GymFitTagPredictionSchema] = Field(default_factory=list)
    tag_keys: list[str] = Field(default_factory=list)
    tag_labels: list[str] = Field(default_factory=list)
    top_tag: str | None = None
    forearm_orientation: ForearmOrientationSchema | None = None
    is_rear_view: bool = False


class PoseLibraryCatalogItemSchema(BaseModel):
    """Public metadata for one entry in pose_library.json."""

    id: str
    label: str
    emoji: str
    display_label: str
    description: str
    category: str


class PoseLibraryMatchSchema(BaseModel):
    """Matched JSON pose library entry for a frame."""

    id: str
    label: str
    emoji: str
    display_label: str
    description: str
    category: str
    confidence: float
    matched_rules: list[str] = Field(default_factory=list)


class PoseLibraryResultSchema(BaseModel):
    """Per-frame matches from the JSON-configured pose library."""

    matches: list[PoseLibraryMatchSchema] = Field(default_factory=list)
    match_ids: list[str] = Field(default_factory=list)
    match_labels: list[str] = Field(default_factory=list)
    top_match: str | None = None


class EdgeNoticeSchema(BaseModel):
    """Friendly user-facing notice or warning for edge-case videos."""

    code: str
    severity: Literal["info", "warn"] = "info"
    message: str


class ExtractionProgressResponse(BaseModel):
    """Live or persisted extraction, filtering, and face-mesh progress for a job."""

    job_id: str
    status: str
    progress: int = Field(ge=0, le=100)
    message: str
    frames_extracted: int = 0
    fps_frame_count: int = 0
    keyframe_count: int = 0
    kept_frames: int = 0
    discarded_frames: int = 0
    discard_breakdown: dict[str, int] = Field(default_factory=dict)
    average_kept_score: float = 0.0
    faces_detected_frames: int = 0
    no_face_frames: int = 0
    poses_detected_frames: int = 0
    average_expression_appeal: float = 0.0
    average_jawline_score: float = 0.0
    average_fire_score: float = 0.0
    sample_fps: float = 4.0
    image_format: str = "png"
    video_resolution: VideoResolution | None = None
    orientation: Literal["vertical", "horizontal", "square"] | None = None
    duration_seconds: float | None = None
    was_trimmed: bool = False
    trimmed_to_seconds: float | None = None
    multi_person_frames: int = 0
    edge_notices: list[EdgeNoticeSchema] = Field(default_factory=list)
    resolution_verified: bool = False
    queue_backend: str = "worker_pool"
    compute_device: str = "cpu"
    cancelled: bool = False
    can_retry: bool = False
    elapsed_seconds: float | None = None
    error: str | None = None


class FrameMetadata(BaseModel):
    """Metadata, technical quality, and face-mesh assessment for a single extracted frame."""

    frame_id: str
    video_id: str
    filename: str
    url: str
    thumbnail_url: str | None = None
    timestamp_seconds: float
    width: int
    height: int
    format: str
    sample_type: str
    is_keyframe: bool
    size_bytes: int
    quality_score: float = 0.0
    phash: str = ""
    metrics: FrameQualityMetricsSchema | None = None
    kept: bool = True
    discard_reason: str | None = None
    cluster_id: str | None = None
    duplicate_of: str | None = None
    face_analysis: FaceAnalysisSchema | None = None
    body_pose: BodyPoseSchema | None = None
    pose_tags: PoseClassificationSchema | None = None
    hand_gestures: HandGestureAnalysisSchema | None = None
    upper_body_angles: UpperBodyAnalysisSchema | None = None
    gym_fit_poses: GymFitAnalysisSchema | None = None
    pose_library: PoseLibraryResultSchema | None = None
    fire_score_data: FireScoreResultSchema | None = None


class JobFramesResponse(BaseModel):
    """All extracted frames, quality filtering stats, and face/pose/hand summary for a job."""

    job_id: str
    total_frames: int
    kept_frames: int
    discarded_frames: int
    discard_breakdown: dict[str, int] = Field(default_factory=dict)
    cluster_count: int = 0
    average_kept_score: float = 0.0
    faces_detected_frames: int = 0
    no_face_frames: int = 0
    poses_detected_frames: int = 0
    pose_tag_counts: dict[str, int] = Field(default_factory=dict)
    hands_detected_frames: int = 0
    gesture_tag_counts: dict[str, int] = Field(default_factory=dict)
    upper_body_tag_counts: dict[str, int] = Field(default_factory=dict)
    gym_fit_tag_counts: dict[str, int] = Field(default_factory=dict)
    pose_library_tag_counts: dict[str, int] = Field(default_factory=dict)
    average_expression_appeal: float = 0.0
    average_jawline_score: float = 0.0
    average_fire_score: float = 0.0
    peak_fire_score: float = 0.0
    banger_count: int = 0
    fire_weights: FireScoreWeightsSchema = Field(default_factory=FireScoreWeightsSchema)
    fps_frame_count: int
    keyframe_count: int
    resolution_verified: bool
    video_resolution: VideoResolution | None = None
    orientation: Literal["vertical", "horizontal", "square"] | None = None
    duration_seconds: float | None = None
    was_trimmed: bool = False
    trimmed_to_seconds: float | None = None
    multi_person_frames: int = 0
    edge_notices: list[EdgeNoticeSchema] = Field(default_factory=list)
    stage_logs: list[dict[str, Any]] = Field(default_factory=list)
    frames: list[FrameMetadata]


class JobMetadata(BaseModel):
    """Persisted metadata for an uploaded video job."""

    job_id: str
    original_filename: str
    stored_filename: str
    stored_path: str
    format: str
    size_bytes: int
    content_type: str
    status: str
    created_at: str
    expires_at: str | None = None
    extraction: ExtractionProgressResponse | None = None
    last_extract_options: ExtractRequest | None = None
    recovery_attempts: int = 0


class PrivacyCardSchema(BaseModel):
    """Human-readable privacy summary card for UI rendering."""

    emoji: str
    title: str
    body: str


class PrivacyPolicyResponse(BaseModel):
    """Privacy rules, retention window, age gate, and framing guardrails."""

    consent_headline: str
    minimum_age: int
    retention_hours: float
    biometric_templates_stored: bool
    face_data_beyond_session: bool
    jawline_guardrail: str
    body_guardrail: str
    cards: list[PrivacyCardSchema] = Field(default_factory=list)


class PurgeResponse(BaseModel):
    """Deletion summary after wiping session data or all stored user files."""

    deleted_videos: int
    deleted_frame_dirs: int
    deleted_jobs: int
    deleted_albums: int
    biometric_templates_remaining: int = 0
    message: str


class DemoLoadResponse(BaseModel):
    """Complete instant demo bundle for one-click judge showcase."""

    upload: UploadResponse
    progress: ExtractionProgressResponse
    frames: JobFramesResponse
    album: AlbumResponse
