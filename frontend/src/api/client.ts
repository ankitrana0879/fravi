export const MAX_UPLOAD_MB = 500;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
export const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".webm"] as const;

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

const GUEST_ID_KEY = "fravi_guest_id";
const AUTH_TOKEN_KEY = "fravi_auth_token";

export function getOrCreateGuestId(): string {
  try {
    let gid = window.localStorage.getItem(GUEST_ID_KEY);
    if (!gid) {
      gid = `gst_${Math.random().toString(36).slice(2, 14)}${Date.now().toString(36)}`;
      window.localStorage.setItem(GUEST_ID_KEY, gid);
    }
    document.cookie = `fravi_guest=${encodeURIComponent(gid)}; path=/; SameSite=Lax`;
    return gid;
  } catch {
    return "gst_session";
  }
}

export function getAuthToken(): string | null {
  try {
    return window.localStorage.getItem(AUTH_TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) {
      window.localStorage.setItem(AUTH_TOKEN_KEY, token);
      document.cookie = `fravi_token=${encodeURIComponent(token)}; path=/; SameSite=Lax`;
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_KEY);
      document.cookie = "fravi_token=; path=/; Max-Age=0; SameSite=Lax";
    }
  } catch {
    // Ignore storage restriction
  }
}

export function isDevFlagEnabled(): boolean {
  try {
    return new URLSearchParams(window.location.search).get("dev") === "1";
  } catch {
    return false;
  }
}

export function getAuthHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = {
    "X-Guest-Id": getOrCreateGuestId(),
    ...extra,
  };
  const token = getAuthToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (isDevFlagEnabled()) {
    headers["X-Dev-Mode"] = "1";
  }
  return headers;
}

export class CreditGateError extends Error {
  code: "out_of_credits" | "guest_limit_reached";
  credits: number;
  constructor(code: "out_of_credits" | "guest_limit_reached", message: string, credits = 0) {
    super(message);
    this.code = code;
    this.credits = credits;
  }
}

export class AuthRequiredError extends Error {
  constructor(message = "Sign in to continue.") {
    super(message);
  }
}

export function resolveApiUrl(path: string): string {
  if (!path) return path;
  if (/^https?:\/\//i.test(path)) return path;
  if (!API_BASE_URL) return path;
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

function normalizeFrameUrls(frame: FrameMetadata): FrameMetadata {
  return {
    ...frame,
    url: resolveApiUrl(frame.url),
    thumbnail_url: frame.thumbnail_url ? resolveApiUrl(frame.thumbnail_url) : frame.thumbnail_url,
  };
}

function normalizeAlbumUrls(album: AlbumResponse): AlbumResponse {
  if (!API_BASE_URL) return album;
  const mapRanked = (rf: AlbumRankedFrame): AlbumRankedFrame => ({
    ...rf,
    url: resolveApiUrl(rf.url),
    thumbnail_url: rf.thumbnail_url ? resolveApiUrl(rf.thumbnail_url) : rf.thumbnail_url,
  });
  return {
    ...album,
    ranked_frames: album.ranked_frames.map(mapRanked),
    sections: album.sections.map((sec) => ({
      ...sec,
      frames: sec.frames.map(mapRanked),
    })),
  };
}

export type ImageFormat = "png" | "jpg";

export interface FFmpegInfo {
  available: boolean;
  binary_path: string | null;
  ffprobe_path?: string | null;
  version: string | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  max_upload_mb: number;
  allowed_formats: string[];
  storage_ready: boolean;
  ffmpeg: FFmpegInfo;
}

export interface UploadResponse {
  job_id: string;
  filename: string;
  stored_filename: string;
  format: string;
  size_bytes: number;
  content_type: string;
  status: string;
  message: string;
  created_at: string;
}

export interface VideoResolution {
  width: number;
  height: number;
}

export interface ExtractOptions {
  sample_fps: number;
  include_keyframes: boolean;
  image_format: ImageFormat;
}

export interface FrameQualityMetrics {
  blur_score: number;
  laplacian_variance: number;
  motion_blur_score: number;
  exposure_score: number;
  exposure_status: string;
  mean_luminance: number;
  noise_score: number;
  noise_sigma: number;
  compression_score: number;
  blockiness_ratio: number;
}

export interface HeadPose {
  yaw: number;
  pitch: number;
  roll: number;
}

export interface FaceBoundingBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
  width_ratio: number;
  height_ratio: number;
  area_ratio: number;
  center_x: number;
  center_y: number;
  pixel_x: number;
  pixel_y: number;
  pixel_width: number;
  pixel_height: number;
}

export interface ExpressionSignals {
  smile_intensity: number;
  smile_asymmetry: number;
  mouth_openness: number;
  mouth_funnel_pucker: number;
  brow_lift: number;
  brow_tension: number;
  eye_openness: number;
}

export interface ExpressionAnalysis {
  primary_expression: string;
  tags: string[];
  expression_appeal_score: number;
  is_blink: boolean;
  is_mid_speech: boolean;
  signals: ExpressionSignals;
}

export interface JawlineMetrics {
  jaw_angle_sharpness: number;
  contour_clarity: number;
  symmetry_score: number;
  chin_to_jaw_definition: number;
  neck_to_jaw_separation: number;
  pose_angle_score: number;
  lighting_definition_score: number;
  jaw_luminance: number;
  under_jaw_shadow_contrast: number;
}

export interface JawlineAnalysis {
  jawline_score: number;
  angle_note: string;
  metrics: JawlineMetrics;
}

export interface DetectedFace {
  face_index: number;
  is_main_subject: boolean;
  subject_score: number;
  landmark_count: number;
  landmarks_468: number[][];
  head_pose: HeadPose;
  eye_openness: number;
  left_eye_openness: number;
  right_eye_openness: number;
  eyes_open: boolean;
  face_size_ratio: number;
  face_size_pct: number;
  face_visibility: number;
  clipped_edges: string[];
  bounding_box: FaceBoundingBox;
  expression: ExpressionAnalysis | null;
  jawline: JawlineAnalysis | null;
}

export interface FaceAnalysis {
  has_face: boolean;
  face_count: number;
  eligible_for_body_pose: boolean;
  main_subject_index: number | null;
  main_face: DetectedFace | null;
  faces: DetectedFace[];
}

export interface PoseKeypoint {
  index: number;
  name: string;
  x: number;
  y: number;
  z: number;
  visibility: number;
  in_frame: boolean;
}

export interface TorsoOrientation {
  yaw_estimate_deg: number;
  shoulder_tilt_deg: number;
  hip_tilt_deg: number;
  orientation_label: string;
}

export interface ArmAngles {
  left_shoulder_angle_deg: number | null;
  right_shoulder_angle_deg: number | null;
  left_elbow_angle_deg: number | null;
  right_elbow_angle_deg: number | null;
  left_elbow_bend_deg: number | null;
  right_elbow_bend_deg: number | null;
}

export interface WristRelativePosition {
  side: string;
  visible: boolean;
  zone: string;
  near_face: boolean;
  near_head: boolean;
  near_chest: boolean;
  distance_to_face_ratio: number | null;
  dx_from_chest_ratio: number | null;
  dy_from_chest_ratio: number | null;
}

export interface BodyFraming {
  framing_type: string;
  body_coverage_ratio: number;
  visible_regions: string[];
}

export interface BodyPoseMetrics {
  shoulder_width_ratio: number;
  shoulder_width_px: number;
  torso_orientation: TorsoOrientation;
  arm_angles: ArmAngles;
  left_wrist: WristRelativePosition;
  right_wrist: WristRelativePosition;
  body_lean_angle_deg: number;
  body_lean_direction: string;
  left_side_visibility: number;
  right_side_visibility: number;
  dominant_side: string;
  framing: BodyFraming;
}

export interface BodyPose {
  has_pose: boolean;
  keypoint_count: number;
  keypoints: PoseKeypoint[];
  metrics: BodyPoseMetrics | null;
}

export interface PoseTagPrediction {
  key: string;
  label: string;
  confidence: number;
  reason: string;
}

export interface PoseClassification {
  tags: PoseTagPrediction[];
  tag_keys: string[];
  tag_labels: string[];
  top_tag: string | null;
}

export interface HandLandmarkPoint {
  index: number;
  name: string;
  x: number;
  y: number;
  z: number;
}

export interface FingerStates {
  thumb_extended: boolean;
  index_extended: boolean;
  middle_extended: boolean;
  ring_extended: boolean;
  pinky_extended: boolean;
  thumb_index_pinch_ratio: number;
  index_middle_spread_ratio: number;
  palm_size: number;
}

export interface DetectedHand {
  hand_index: number;
  handedness: string;
  confidence: number;
  landmark_count: number;
  landmarks_21: HandLandmarkPoint[];
  finger_states: FingerStates;
  center_x: number;
  center_y: number;
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface GesturePrediction {
  key: string;
  label: string;
  confidence: number;
  reason: string;
}

export interface HandGestureAnalysis {
  has_hands: boolean;
  hand_count: number;
  hands: DetectedHand[];
  gestures: GesturePrediction[];
  gesture_keys: string[];
  gesture_labels: string[];
  top_gesture: string | null;
}

export const GESTURE_FILTER_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "hand_on_face_chin", label: "hand on chin ✨" },
  { key: "hand_in_hair", label: "hand in hair 💁" },
  { key: "peace_sign", label: "peace sign ✌️" },
  { key: "heart_hands", label: "heart hands 🫶" },
  { key: "crossed_arms", label: "arms crossed 😎" },
  { key: "hand_in_pocket", label: "hand in pocket 🧥" },
  { key: "hand_on_neck", label: "hand on neck 💫" },
  { key: "fingers_on_lips", label: "fingers on lips 🤍" },
  { key: "thumbs_up", label: "thumbs up 👍" },
  { key: "finger_gun", label: "finger gun 👉" },
  { key: "shush_gesture", label: "shush gesture 🤫" },
  { key: "adjusting_glasses", label: "adjusting glasses 🕶️" },
  { key: "adjusting_hat", label: "adjusting the hat 🧢" },
  { key: "adjusting_collar", label: "fixing the collar ✨" },
  { key: "covering_half_face", label: "half-face mystery 🌙" },
];

export interface UpperBodyLightingMetrics {
  side_lighting_score: number;
  side_luminance_delta: number;
  arm_definition_contrast: number;
  delt_line_contrast: number;
  shoulder_to_hip_ratio: number | null;
  frame_sharpness_ok: boolean;
}

export interface UpperBodyTagPrediction {
  key: string;
  label: string;
  confidence: number;
  reason: string;
}

export interface UpperBodyAnalysis {
  available: boolean;
  tags: UpperBodyTagPrediction[];
  tag_keys: string[];
  tag_labels: string[];
  top_tag: string | null;
  lighting_metrics: UpperBodyLightingMetrics | null;
  framing_note: string;
}

export const UPPER_BODY_FILTER_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "chest_forward", label: "chest pop, main angle 🔥" },
  { key: "biceps_flexed", label: "bicep angle hits 💫" },
  { key: "arm_definition", label: "arms looking defined rn 💪" },
  { key: "shoulder_definition", label: "shoulders said hi 🙌" },
  { key: "v_taper", label: "that V-taper tho ⚡" },
  { key: "strong_upper_posture", label: "tall posture energy 👑" },
];

export interface ForearmOrientation {
  left_direction: string;
  right_direction: string;
  left_angle_from_up_deg: number | null;
  right_angle_from_up_deg: number | null;
}

export interface GymFitTagPrediction {
  key: string;
  label: string;
  confidence: number;
  reason: string;
}

export interface GymFitAnalysis {
  available: boolean;
  tags: GymFitTagPrediction[];
  tag_keys: string[];
  tag_labels: string[];
  top_tag: string | null;
  forearm_orientation: ForearmOrientation | null;
  is_rear_view: boolean;
}

export const GYM_FIT_FILTER_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "flexed_arms", label: "arms flexed 💪" },
  { key: "side_chest", label: "side chest pose 🔥" },
  { key: "front_double_biceps", label: "double biceps mode 🏆" },
  { key: "rear_back_flex", label: "rear flex view ⚡" },
  { key: "lat_spread_front", label: "front lat spread 🦇" },
  { key: "hands_behind_head_flex", label: "hands behind head 🙌" },
  { key: "gym_mirror_flex", label: "gym mirror flex 📱" },
  { key: "one_arm_flex", label: "one-arm flex 💥" },
];

export interface PoseLibraryCatalogItem {
  id: string;
  label: string;
  emoji: string;
  display_label: string;
  description: string;
  category: string;
}

export interface PoseLibraryMatch {
  id: string;
  label: string;
  emoji: string;
  display_label: string;
  description: string;
  category: string;
  confidence: number;
  matched_rules: string[];
}

export interface PoseLibraryResult {
  matches: PoseLibraryMatch[];
  match_ids: string[];
  match_labels: string[];
  top_match: string | null;
}

export interface FireScoreWeights {
  technical_quality: number;
  composition: number;
  lighting: number;
  expression: number;
  pose_confidence: number;
  laion_aesthetic: number;
  jawline: number;
  include_jawline: boolean;
}

export const DEFAULT_FIRE_WEIGHTS: FireScoreWeights = {
  technical_quality: 0.2,
  composition: 0.18,
  lighting: 0.14,
  expression: 0.18,
  pose_confidence: 0.12,
  laion_aesthetic: 0.1,
  jawline: 0.08,
  include_jawline: true,
};

export interface CompositionBreakdown {
  composition_score: number;
  rule_of_thirds_score: number;
  headroom_score: number;
  centering_score: number;
  background_cleanliness_score: number;
  subject_anchor_x: number;
  subject_anchor_y: number;
  headroom_ratio: number;
  background_edge_density: number;
}

export interface LightingQualityBreakdown {
  lighting_score: number;
  exposure_balance_score: number;
  subject_illumination_score: number;
  tonal_contrast_score: number;
  subject_luminance: number;
}

export interface LaionAesthetic {
  score_0_100: number;
  raw_score: number;
  model_name: string;
  available: boolean;
}

export interface FireScoreComponents {
  technical_quality: number;
  composition: number;
  lighting: number;
  expression: number | null;
  pose_confidence: number;
  laion_aesthetic: number | null;
  jawline: number | null;
}

export interface FireScoreData {
  fire_score: number;
  tier: string;
  components: FireScoreComponents;
  effective_weights: Record<string, number>;
  composition_detail: CompositionBreakdown;
  lighting_detail: LightingQualityBreakdown;
  laion_detail: LaionAesthetic | null;
}

export const POSE_FILTER_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "standing", label: "standing tall ✨" },
  { key: "sitting", label: "cozy seated 🪑" },
  { key: "side_profile", label: "side profile 🔥" },
  { key: "looking_at_camera", label: "locked w/ lens 👀" },
  { key: "looking_away", label: "looking away 🌙" },
  { key: "over_the_shoulder", label: "over-shoulder glance 💫" },
  { key: "head_tilt", label: "subtle head tilt ✨" },
  { key: "leaning", label: "lowkey leaning 🧱" },
  { key: "mirror_pose", label: "mirror check 📱" },
];

export interface ExtractionProgressResponse {
  job_id: string;
  status: string;
  progress: number;
  message: string;
  frames_extracted: number;
  fps_frame_count: number;
  keyframe_count: number;
  kept_frames: number;
  discarded_frames: number;
  discard_breakdown: Record<string, number>;
  average_kept_score: number;
  faces_detected_frames: number;
  no_face_frames: number;
  poses_detected_frames: number;
  average_expression_appeal: number;
  average_jawline_score: number;
  sample_fps: number;
  image_format: string;
  video_resolution: VideoResolution | null;
  duration_seconds: number | null;
  orientation?: "vertical" | "horizontal" | "square" | null;
  was_trimmed?: boolean;
  trimmed_to_seconds?: number | null;
  multi_person_frames?: number;
  edge_notices?: EdgeNotice[];
  resolution_verified: boolean;
  queue_backend?: string;
  compute_device?: string;
  cancelled?: boolean;
  can_retry?: boolean;
  elapsed_seconds?: number | null;
  error: string | null;
}

export interface EdgeNotice {
  code: string;
  severity: "info" | "warn";
  message: string;
}

export interface FrameMetadata {
  frame_id: string;
  video_id: string;
  filename: string;
  url: string;
  thumbnail_url?: string | null;
  timestamp_seconds: number;
  width: number;
  height: number;
  format: string;
  sample_type: string;
  is_keyframe: boolean;
  size_bytes: number;
  quality_score: number;
  phash: string;
  metrics: FrameQualityMetrics | null;
  kept: boolean;
  discard_reason: string | null;
  cluster_id: string | null;
  duplicate_of: string | null;
  face_analysis: FaceAnalysis | null;
  body_pose: BodyPose | null;
  pose_tags: PoseClassification | null;
  hand_gestures: HandGestureAnalysis | null;
  upper_body_angles: UpperBodyAnalysis | null;
  gym_fit_poses: GymFitAnalysis | null;
  pose_library: PoseLibraryResult | null;
  fire_score_data: FireScoreData | null;
}

export interface JobFramesResponse {
  job_id: string;
  total_frames: number;
  kept_frames: number;
  discarded_frames: number;
  discard_breakdown: Record<string, number>;
  cluster_count: number;
  average_kept_score: number;
  faces_detected_frames: number;
  no_face_frames: number;
  poses_detected_frames: number;
  pose_tag_counts: Record<string, number>;
  hands_detected_frames: number;
  gesture_tag_counts: Record<string, number>;
  upper_body_tag_counts: Record<string, number>;
  gym_fit_tag_counts: Record<string, number>;
  pose_library_tag_counts: Record<string, number>;
  average_expression_appeal: number;
  average_jawline_score: number;
  average_fire_score: number;
  peak_fire_score?: number;
  banger_count?: number;
  fire_weights: FireScoreWeights;
  fps_frame_count: number;
  keyframe_count: number;
  resolution_verified: boolean;
  video_resolution: VideoResolution | null;
  orientation?: "vertical" | "horizontal" | "square" | null;
  duration_seconds?: number | null;
  was_trimmed?: boolean;
  trimmed_to_seconds?: number | null;
  multi_person_frames?: number;
  edge_notices?: EdgeNotice[];
  frames: FrameMetadata[];
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(1)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

export function validateVideoFile(file: File): string | null {
  const lowerName = file.name.toLowerCase();
  const hasValidExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));

  if (!hasValidExt) {
    return "unsupported format bestie 😭 please drop an MP4, MOV, or WEBM clip!";
  }
  if (file.size === 0) {
    return "that file is empty (0 bytes) 😅 pick a real video clip!";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `that clip is hefty (${formatBytes(file.size)}) — max is ${MAX_UPLOAD_MB} MB. trim it slightly & try again!`;
  }
  return null;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(resolveApiUrl("/api/health"), {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json() as Promise<HealthResponse>;
}

export function uploadVideo(
  file: File,
  onProgress: (percent: number) => void,
  signal?: AbortSignal,
  onSlowConnection?: (isSlow: boolean) => void
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append("file", file);

    xhr.open("POST", resolveApiUrl("/api/videos/upload"));
    const authHdrs = getAuthHeaders();
    for (const [k, v] of Object.entries(authHdrs)) {
      xhr.setRequestHeader(k, v);
    }
    xhr.responseType = "json";
    xhr.timeout = 120000;

    let lastPercent = 0;
    let slowTimer: number | null = window.setTimeout(() => {
      if (lastPercent < 25) {
        onSlowConnection?.(true);
      }
    }, 6000);

    const clearSlowTimer = () => {
      if (slowTimer !== null) {
        window.clearTimeout(slowTimer);
        slowTimer = null;
      }
    };

    if (signal) {
      if (signal.aborted) {
        clearSlowTimer();
        reject(new DOMException("Upload cancelled", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));
        lastPercent = percent;
        if (percent >= 80) {
          onSlowConnection?.(false);
        }
        onProgress(percent);
      }
    };

    xhr.onload = () => {
      clearSlowTimer();
      onSlowConnection?.(false);
      const payload = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300 && payload) {
        resolve(payload as UploadResponse);
        return;
      }

      const detail =
        payload && typeof payload === "object" && "detail" in payload
          ? String((payload as { detail: unknown }).detail)
          : `Upload failed with status ${xhr.status} — give it another shot!`;
      reject(new Error(detail));
    };

    xhr.ontimeout = () => {
      clearSlowTimer();
      onSlowConnection?.(false);
      reject(
        new Error(
          "slow Wi-Fi moment 🐢 upload timed out after 2 min — check ur connection or retry!"
        )
      );
    };

    xhr.onerror = () => {
      clearSlowTimer();
      onSlowConnection?.(false);
      reject(
        new Error(
          "bestie ur connection blinked or the backend is snoozing 📡 hit retry when ur back!"
        )
      );
    };

    xhr.onabort = () => {
      clearSlowTimer();
      onSlowConnection?.(false);
      reject(new DOMException("Upload cancelled", "AbortError"));
    };

    xhr.send(formData);
  });
}

export async function startExtraction(
  jobId: string,
  options: ExtractOptions
): Promise<ExtractionProgressResponse> {
  const res = await fetch(resolveApiUrl(`/api/videos/${encodeURIComponent(jobId)}/extract`), {
    method: "POST",
    headers: getAuthHeaders({
      "Content-Type": "application/json",
      Accept: "application/json",
    }),
    body: JSON.stringify(options),
  });

  if (!res.ok) {
    const errPayload = await res.json().catch(() => null);
    if (res.status === 401) {
      throw new AuthRequiredError();
    }
    if (res.status === 402 && errPayload && typeof errPayload === "object" && "detail" in errPayload) {
      const det = (errPayload as { detail: unknown }).detail;
      if (det && typeof det === "object" && "code" in det) {
        const obj = det as { code: "out_of_credits" | "guest_limit_reached"; message?: string; credits?: number };
        throw new CreditGateError(obj.code, obj.message || "Out of credits", obj.credits ?? 0);
      }
    }
    const detail =
      errPayload && typeof errPayload === "object" && "detail" in errPayload
        ? String((errPayload as { detail: unknown }).detail)
        : `Failed to start extraction (${res.status})`;
    throw new Error(detail);
  }

  return res.json() as Promise<ExtractionProgressResponse>;
}

export async function fetchExtractionProgress(
  jobId: string
): Promise<ExtractionProgressResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/progress`), {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch extraction progress (${res.status})`);
  }
  return res.json() as Promise<ExtractionProgressResponse>;
}

export async function cancelExtraction(jobId: string): Promise<ExtractionProgressResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/cancel`), {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to cancel job (${res.status})`);
  }
  return res.json() as Promise<ExtractionProgressResponse>;
}

export async function retryExtraction(
  jobId: string,
  options?: ExtractOptions
): Promise<ExtractionProgressResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/retry`), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: options ? JSON.stringify(options) : undefined,
  });
  if (!res.ok) {
    throw new Error(`Failed to retry job (${res.status})`);
  }
  return res.json() as Promise<ExtractionProgressResponse>;
}

export function getExtractionStreamUrl(jobId: string): string {
  return resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/stream`);
}

export async function fetchJobFrames(jobId: string): Promise<JobFramesResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/frames`), {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch extracted frames (${res.status})`);
  }
  const data = (await res.json()) as JobFramesResponse;
  return { ...data, frames: data.frames.map(normalizeFrameUrls) };
}

export async function fetchPoseLibrary(): Promise<PoseLibraryCatalogItem[]> {
  const res = await fetch(resolveApiUrl("/api/pose-library"), {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to load pose library (${res.status})`);
  }
  return res.json() as Promise<PoseLibraryCatalogItem[]>;
}

export interface VibeTranslation {
  vibe: string;
  summary: string;
  source: string;
  fire_weights: FireScoreWeights;
  preferred_expressions: string[];
  preferred_pose_keys: string[];
  preferred_gesture_keys: string[];
  preferred_upper_body_keys: string[];
  preferred_gym_fit_keys: string[];
  preferred_library_ids: string[];
  clip_blend_weight: number;
}

export interface VibeRankedFrame {
  frame_id: string;
  rank: number;
  vibe_score: number;
  clip_similarity_score: number;
  weighted_filter_score: number;
  tag_alignment_score: number;
  matched_vibe_tags: string[];
}

export interface VibeSearchResponse {
  job_id: string;
  vibe: string;
  translation: VibeTranslation;
  ranked_frames: VibeRankedFrame[];
}

export const TRENDING_VIBE_CHIPS: string[] = [
  "soft girl aesthetic",
  "main character energy",
  "clean boy vibes",
  "that expensive looking frame",
  "make my arms look defined",
  "dark academia",
  "old money",
];

export async function rescoreJobFrames(
  jobId: string,
  weights: FireScoreWeights
): Promise<JobFramesResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/rescore`), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(weights),
  });
  if (!res.ok) {
    throw new Error(`Failed to rescore frames (${res.status})`);
  }
  const data = (await res.json()) as JobFramesResponse;
  return { ...data, frames: data.frames.map(normalizeFrameUrls) };
}

export async function searchFramesByVibe(
  jobId: string,
  vibe: string,
  topK = 12
): Promise<VibeSearchResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/vibe-search`), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ vibe, top_k: topK, use_llm: true }),
  });
  if (!res.ok) {
    throw new Error(`Vibe search failed (${res.status})`);
  }
  return res.json() as Promise<VibeSearchResponse>;
}

export const EXPRESSION_FILTER_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "smiling", label: "smiling 😄" },
  { key: "soft smile", label: "soft smile 🙂" },
  { key: "laughing", label: "laughing 😂" },
  { key: "smirk", label: "smirk 😏" },
  { key: "model face", label: "model face 🧊" },
  { key: "serious/intense", label: "serious / intense 😤" },
  { key: "candid/off-guard", label: "candid / off-guard 📸" },
  { key: "eyebrow raised", label: "eyebrow raised 🤨" },
  { key: "mouth slightly open", label: "mouth slightly open 😮" },
  { key: "eyes closed/blink", label: "eyes closed / blink 😌" },
];

export type AlbumMatchMode = "AND" | "OR";

export interface AlbumPreset {
  id: string;
  label: string;
  vibeNote: string;
  poses: string[];
  expressions: string[];
  jawlineEnabled: boolean;
  minJawlineScore: number;
  minFireScore: number;
  customText: string;
  matchMode: AlbumMatchMode;
  strictness: number;
}

export const ALBUM_PRESETS: AlbumPreset[] = [
  {
    id: "main_character",
    label: "Main Character 🎬",
    vibeNote: "cinematic angles + effortless lens presence",
    poses: ["looking_away", "over_the_shoulder", "side_profile"],
    expressions: ["model face", "smirk"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    minFireScore: 65,
    customText: "main character energy",
    matchMode: "OR",
    strictness: 50,
  },
  {
    id: "soft_girl",
    label: "Soft Girl 🌸",
    vibeNote: "warm soft smiles, head tilt & gentle hands",
    poses: ["head_tilt", "hand_on_face_chin", "tucking_hair_behind_ear"],
    expressions: ["soft smile", "smiling"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    minFireScore: 0,
    customText: "soft girl aesthetic",
    matchMode: "OR",
    strictness: 45,
  },
  {
    id: "clean_boy",
    label: "Clean Boy 🧼",
    vibeNote: "crisp standing framing + composed expression",
    poses: ["standing", "looking_at_camera", "strong_upper_posture"],
    expressions: ["model face", "serious/intense"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    minFireScore: 65,
    customText: "clean boy vibes",
    matchMode: "OR",
    strictness: 50,
  },
  {
    id: "gym_rat",
    label: "Gym Rat 💪",
    vibeNote: "flexed arms, V-taper & side-lit muscle definition",
    poses: [
      "flexed_arms",
      "biceps_flexed",
      "arm_definition",
      "v_taper",
      "front_double_biceps",
      "gym_mirror_flex",
    ],
    expressions: [],
    jawlineEnabled: false,
    minJawlineScore: 0,
    minFireScore: 0,
    customText: "make my arms look defined",
    matchMode: "OR",
    strictness: 45,
  },
  {
    id: "jawline_szn",
    label: "Jawline Szn 😮‍💨",
    vibeNote: "sharp 3/4 angles & sculpted shadow contrast",
    poses: ["side_profile", "over_the_shoulder", "looking_away"],
    expressions: ["model face"],
    jawlineEnabled: true,
    minJawlineScore: 60,
    minFireScore: 0,
    customText: "",
    matchMode: "OR",
    strictness: 55,
  },
  {
    id: "candid_era",
    label: "Candid Era 📸",
    vibeNote: "unposed laughs, off-guard glances & motion",
    poses: [
      "laughing_candid",
      "looking_away",
      "walking_away_over_shoulder",
      "looking_down_phone_candid",
    ],
    expressions: ["laughing", "soft smile", "candid/off-guard"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    minFireScore: 0,
    customText: "",
    matchMode: "OR",
    strictness: 40,
  },
  {
    id: "linkedin_hot",
    label: "LinkedIn But Make It Hot 🔥",
    vibeNote: "locked-in confident posture + clean lighting",
    poses: ["standing", "looking_at_camera", "strong_upper_posture"],
    expressions: ["soft smile", "smiling"],
    jawlineEnabled: true,
    minJawlineScore: 50,
    minFireScore: 65,
    customText: "confident editorial portrait",
    matchMode: "OR",
    strictness: 55,
  },
];

export interface AlbumCreateRequest {
  job_id?: string | null;
  poses: string[];
  expressions: string[];
  min_jawline_score?: number | null;
  min_aesthetic_score?: number | null;
  min_fire_score?: number | null;
  custom_text?: string | null;
  match_mode: AlbumMatchMode;
  limit: number;
  album_title?: string | null;
  enforce_diversity?: boolean;
  strictness?: number | null;
  use_llm?: boolean;
  ignored_rule_ids?: string[];
}

export interface AlbumRegenerateRequest {
  poses?: string[] | null;
  expressions?: string[] | null;
  min_jawline_score?: number | null;
  min_aesthetic_score?: number | null;
  min_fire_score?: number | null;
  custom_text?: string | null;
  match_mode?: AlbumMatchMode | null;
  limit?: number | null;
  album_title?: string | null;
  enforce_diversity?: boolean | null;
  strictness?: number | null;
  use_llm?: boolean;
  ignored_rule_ids?: string[];
}

export interface AlbumRankedFrame {
  frame_id: string;
  filename: string;
  url: string;
  thumbnail_url?: string | null;
  timestamp_seconds: number;
  rank: number;
  album_score: number;
  selected_filter_score: number;
  overall_fire_score: number;
  matched_filters: string[];
  all_tags: string[];
  vibe_score: number | null;
  diversity_cluster_id: string | null;
  section_keys: string[];
  is_fallback?: boolean;
  eye_openness?: number | null;
  left_eye_openness?: number | null;
  right_eye_openness?: number | null;
  eyes_open?: boolean | null;
}

export interface AlbumSection {
  key: string;
  title: string;
  emoji: string;
  subtitle: string;
  frame_count: number;
  frames: AlbumRankedFrame[];
}

export interface AlbumResponse {
  album_id: string;
  job_id: string;
  title: string;
  match_mode: AlbumMatchMode;
  status: "ok" | "empty";
  total_matches: number;
  returned_count: number;
  truncated: boolean;
  conflicts: string[];
  empty_message: string | null;
  relax_suggestions: string[];
  vibe_summary: string | null;
  enforce_diversity: boolean;
  diversity_clusters_represented: number;
  diversity_suppressed_count: number;
  used_cached_analysis: boolean;
  regenerated_from_album_id: string | null;
  fallback_tier?: number | null;
  fallback_message?: string | null;
  sections: AlbumSection[];
  ranked_frames: AlbumRankedFrame[];
  parsed_rules?: Array<{ rule_id: string; label: string; source_phrase: string }>;
  unmeasured_text_note?: string | null;
  created_at: string;
}

export async function createAlbum(payload: AlbumCreateRequest): Promise<AlbumResponse> {
  const res = await fetch(resolveApiUrl("/api/albums"), {
    method: "POST",
    headers: getAuthHeaders({
      "Content-Type": "application/json",
      Accept: "application/json",
    }),
    body: JSON.stringify(payload),
  });
  if (res.status === 401) throw new AuthRequiredError();
  if (!res.ok) {
    throw new Error(`Album creation failed (${res.status})`);
  }
  return normalizeAlbumUrls((await res.json()) as AlbumResponse);
}

export async function regenerateAlbum(
  albumId: string,
  payload: AlbumRegenerateRequest
): Promise<AlbumResponse> {
  const res = await fetch(
    resolveApiUrl(`/api/albums/${encodeURIComponent(albumId)}/regenerate`),
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    }
  );
  if (!res.ok) {
    throw new Error(`Album regeneration failed (${res.status})`);
  }
  return normalizeAlbumUrls((await res.json()) as AlbumResponse);
}

export function getOriginalFrameDownloadUrl(frameUrl: string): string {
  const full = resolveApiUrl(frameUrl);
  return full.includes("?") ? `${full}&download=1` : `${full}?download=1`;
}

export function getAlbumZipUrl(albumId: string, favoriteIds?: string[]): string {
  const base = resolveApiUrl(`/api/albums/${encodeURIComponent(albumId)}/download.zip`);
  if (favoriteIds && favoriteIds.length > 0) {
    return `${base}?frame_ids=${encodeURIComponent(favoriteIds.join(","))}`;
  }
  return base;
}

export function getJobVideoUrl(jobId: string): string {
  return resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}/video`);
}

export function formatVideoTimestamp(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = (seconds % 60).toFixed(2).padStart(5, "0");
  return `${mins}:${secs}`;
}

export interface PrivacyCard {
  emoji: string;
  title: string;
  body: string;
}

export interface PrivacyPolicyResponse {
  consent_headline: string;
  minimum_age: number;
  retention_hours: number;
  biometric_templates_stored: boolean;
  face_data_beyond_session: boolean;
  jawline_guardrail: string;
  body_guardrail: string;
  cards: PrivacyCard[];
}

export interface PurgeResponse {
  deleted_videos: number;
  deleted_frame_dirs: number;
  deleted_jobs: number;
  deleted_albums: number;
  biometric_templates_remaining: number;
  message: string;
}

export async function fetchPrivacyPolicy(): Promise<PrivacyPolicyResponse> {
  const res = await fetch(resolveApiUrl("/api/privacy/policy"), {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch privacy policy (${res.status})`);
  }
  return res.json() as Promise<PrivacyPolicyResponse>;
}

export async function purgeAllUserData(): Promise<PurgeResponse> {
  const res = await fetch(resolveApiUrl("/api/privacy/purge"), {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to purge data (${res.status})`);
  }
  return res.json() as Promise<PurgeResponse>;
}

export async function deleteJobData(jobId: string): Promise<PurgeResponse> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${encodeURIComponent(jobId)}`), {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to delete session job (${res.status})`);
  }
  return res.json() as Promise<PurgeResponse>;
}

export interface DemoLoadResponse {
  upload: UploadResponse;
  progress: ExtractionProgressResponse;
  frames: JobFramesResponse;
  album: AlbumResponse;
}

export async function loadDemoExperience(): Promise<DemoLoadResponse> {
  const res = await fetch(resolveApiUrl("/api/demo/load"), {
    method: "POST",
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) {
    throw new Error(`Failed to load demo clip (${res.status})`);
  }
  const data = (await res.json()) as DemoLoadResponse;
  return {
    ...data,
    frames: { ...data.frames, frames: data.frames.frames.map(normalizeFrameUrls) },
    album: normalizeAlbumUrls(data.album),
  };
}

// ============================================================================
// Accounts, Credits & Payments API
// ============================================================================

export interface AuthUser {
  id: string;
  email: string;
  display_name?: string | null;
  avatar_url?: string | null;
  auth_provider: string;
  plan_tier: string;
  subscription_status?: string;
  credits: number;
}

export interface AccountMeResponse {
  authenticated: boolean;
  user: AuthUser | null;
  guest?: { guest_id: string; free_videos_used: number; remaining_free: number } | null;
  credits: number;
  dev_unlimited: boolean;
}

export interface PricingPlanItem {
  id: string;
  name: string;
  tagline: string;
  price_display: string;
  price_cents: number;
  currency: string;
  billing_period: "free" | "one_time" | "monthly";
  credits: number;
  max_video_seconds: number;
  priority_processing: boolean;
  badge?: string | null;
  features: string[];
}

export interface BillingSummaryResponse {
  credits: number;
  plan_tier: string;
  subscription_status: string;
  transactions: Array<{
    id: string;
    amount: number;
    reason: string;
    job_id: string | null;
    created_at: string;
  }>;
  purchases: Array<{
    id: string;
    provider: string;
    plan_id: string;
    credits_added: number;
    amount_cents: number;
    currency: string;
    status: string;
    created_at: string;
  }>;
}

export async function fetchAccountMe(): Promise<AccountMeResponse> {
  const res = await fetch(resolveApiUrl("/api/auth/me"), {
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) throw new Error("Could not load account status.");
  return res.json() as Promise<AccountMeResponse>;
}

export async function signInWithGoogle(email?: string): Promise<{ access_token: string; user: AuthUser }> {
  const res = await fetch(resolveApiUrl("/api/auth/google"), {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json", Accept: "application/json" }),
    body: JSON.stringify({ email: email || "demo.google.user@gmail.com", display_name: "Fravi Creator" }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "Google sign-in failed.");
  }
  const data = (await res.json()) as { access_token: string; user: AuthUser };
  setAuthToken(data.access_token);
  return data;
}

export async function signInWithMagicLink(email: string): Promise<{ access_token: string; user: AuthUser }> {
  const res = await fetch(resolveApiUrl("/api/auth/magic-link"), {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json", Accept: "application/json" }),
    body: JSON.stringify({ email }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "Could not send magic link.");
  }
  const data = (await res.json()) as { access_token: string; user: AuthUser };
  setAuthToken(data.access_token);
  return data;
}

export async function deleteMyAccount(): Promise<void> {
  const res = await fetch(resolveApiUrl("/api/auth/account"), {
    method: "DELETE",
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) throw new Error("Could not delete account.");
  setAuthToken(null);
}

export async function fetchPricingPlans(): Promise<{
  provider: string;
  test_mode: boolean;
  plans: PricingPlanItem[];
}> {
  const res = await fetch(resolveApiUrl("/api/billing/plans"), {
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) throw new Error("Could not load pricing.");
  return res.json();
}

export async function fetchBillingSummary(): Promise<BillingSummaryResponse> {
  const res = await fetch(resolveApiUrl("/api/billing/summary"), {
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) throw new Error("Could not load billing summary.");
  return res.json() as Promise<BillingSummaryResponse>;
}

export async function createCheckoutSession(
  planId: string
): Promise<{ checkout_url: string; session_id: string; test_mode: boolean }> {
  const base = window.location.origin + window.location.pathname;
  const res = await fetch(resolveApiUrl("/api/billing/checkout"), {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json", Accept: "application/json" }),
    body: JSON.stringify({
      plan_id: planId,
      success_url: `${base}?checkout=success`,
      cancel_url: `${base}?checkout=cancelled`,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "Checkout unavailable right now.");
  }
  return res.json();
}

export async function confirmTestCheckout(
  sessionId: string,
  planId: string
): Promise<{ credits: number; credits_added: number; message: string }> {
  const res = await fetch(resolveApiUrl("/api/billing/test-checkout/confirm"), {
    method: "POST",
    headers: getAuthHeaders({ "Content-Type": "application/json", Accept: "application/json" }),
    body: JSON.stringify({ session_id: sessionId, plan_id: planId }),
  });
  if (!res.ok) throw new Error("Could not confirm test checkout.");
  return res.json();
}

export async function createCustomerPortal(): Promise<{ portal_url: string }> {
  const res = await fetch(resolveApiUrl("/api/billing/portal"), {
    method: "POST",
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) throw new Error("Portal unavailable right now.");
  return res.json();
}

export async function grantDev50Credits(): Promise<{ credits: number; message: string }> {
  const res = await fetch(resolveApiUrl("/api/billing/dev-grant"), {
    method: "POST",
    headers: getAuthHeaders({ Accept: "application/json" }),
  });
  if (!res.ok) throw new Error("Dev credit grant failed.");
  return res.json();
}
