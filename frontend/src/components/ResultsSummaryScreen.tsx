import {
  AlertCircle,
  ArrowRight,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import type {
  AlbumMatchMode,
  AlbumResponse,
  ExtractionProgressResponse,
  FrameMetadata,
  JobFramesResponse,
} from "../api/client";
import { JudgeStatsPanel } from "./JudgeStatsPanel";

interface ResultsSummaryScreenProps {
  framesResult: JobFramesResponse;
  extractionProgress: ExtractionProgressResponse | null;
  albumResult: AlbumResponse | null;
  selectedPoses: string[];
  selectedExpressions: string[];
  jawlineEnabled: boolean;
  minJawlineScore: number;
  minFireScore: number;
  vibeQuery: string;
  matchMode: AlbumMatchMode;
  buildingAlbum: boolean;
  albumError?: string | null;
  onOpenAlbum: () => void;
  onOpenFilters: () => void;
  onInspectFrame: (frame: FrameMetadata) => void;
  onRetryJob?: () => void;
  onBackToUpload?: () => void;
}

export function ResultsSummaryScreen({
  framesResult,
  extractionProgress,
  albumResult,
  selectedPoses,
  selectedExpressions,
  jawlineEnabled,
  minJawlineScore,
  minFireScore,
  vibeQuery,
  matchMode,
  buildingAlbum,
  albumError = null,
  onOpenAlbum,
  onOpenFilters,
  onInspectFrame,
  onRetryJob,
  onBackToUpload,
}: ResultsSummaryScreenProps) {
  const keptFrames = framesResult.frames.filter((f) => f.kept);
  const analyzedPool = keptFrames.length > 0 ? keptFrames : framesResult.frames;

  const rawDuration =
    framesResult.duration_seconds ?? extractionProgress?.duration_seconds;
  const durationLabel = rawDuration ? `${Math.round(rawDuration)}s` : "raw";

  const sortedFrames = [...analyzedPool].sort(
    (a, b) =>
      (b.fire_score_data?.fire_score ?? b.quality_score) -
      (a.fire_score_data?.fire_score ?? a.quality_score),
  );
  const topFrames = sortedFrames.slice(0, 6);

  // Relative per-video "banger" count: top 20% with a minimum floor of 8 (or all frames if < 8)
  const relativeBangerFloor =
    analyzedPool.length > 0
      ? Math.max(
          Math.min(8, analyzedPool.length),
          Math.ceil(analyzedPool.length * 0.2),
        )
      : 0;
  const bangerCount =
    albumResult?.returned_count ??
    (framesResult.banger_count && framesResult.banger_count > 0
      ? framesResult.banger_count
      : relativeBangerFloor);

  const computedPeak =
    sortedFrames.length > 0
      ? Math.round(
          sortedFrames[0].fire_score_data?.fire_score ??
            sortedFrames[0].quality_score,
        )
      : Math.round(framesResult.average_fire_score || 0);
  const peakFire = Math.max(
    computedPeak,
    Math.round(framesResult.peak_fire_score ?? 0),
  );

  const timeBuckets = new Set(
    analyzedPool.map((f) => Math.floor(f.timestamp_seconds / 1.5)),
  ).size;
  const distinctMoments = Math.max(
    framesResult.cluster_count || 0,
    albumResult?.diversity_clusters_represented || 0,
    timeBuckets,
  );

  const resBadge = framesResult.video_resolution
    ? `${framesResult.video_resolution.width}×${framesResult.video_resolution.height} native`
    : "native resolution";

  if (analyzedPool.length === 0) {
    return (
      <div className="filter-workspace screen-enter">
        <section className="glass-card empty-album-card" role="alert">
          <AlertCircle size={32} color="#fb7185" />
          <h1 className="bento-title">
            something glitched pulling frames from this clip 😅
          </h1>
          <span className="screen-subtitle">
            {framesResult.total_frames === 0
              ? "No readable video frames came through — retry extraction or drop another clip."
              : "Analysis didn't return scored frames cleanly — hit retry below to run again."}
          </span>
          <div className="dock-row" style={{ justifyContent: "center" }}>
            {onRetryJob && (
              <button type="button" className="btn-glow" onClick={onRetryJob}>
                <RefreshCw size={15} />
                retry analysis ⚡
              </button>
            )}
            {onBackToUpload && (
              <button
                type="button"
                className="btn-glass"
                onClick={onBackToUpload}
              >
                upload another clip 🎬
              </button>
            )}
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="filter-workspace screen-enter">
      <section className="glass-card summary-hero">
        <div className="sticker-row">
          <span className="sticker-badge sticker-badge--mint">
            ✨ {analyzedPool.length} hero shots ready
          </span>
          <span className="sticker-badge sticker-badge--warm">
            💎 {resBadge}
          </span>
          {extractionProgress?.elapsed_seconds !== undefined &&
            extractionProgress.elapsed_seconds !== null && (
              <span className="sticker-badge sticker-badge--amber">
                ⚡ processed in {extractionProgress.elapsed_seconds.toFixed(1)}s
              </span>
            )}
        </div>

        <h1
          className="landing-headline"
          style={{ fontSize: "clamp(1.85rem, 5vw, 2.95rem)" }}
        >
          we found <span className="gradient-text">{bangerCount} bangers</span>{" "}
          from ur {durationLabel} video 🔥
        </h1>

        <p className="landing-sub">
          Peak fire score hit{" "}
          <strong style={{ color: "#fff" }}>{peakFire}</strong> across{" "}
          {distinctMoments} distinct moments ({analyzedPool.length} frames
          ranked). Jump straight into your curated album or customize filters
          live with zero re-processing.
        </p>

        {albumError && <div className="error-banner">{albumError}</div>}

        <div className="landing-actions">
          <button
            type="button"
            className="btn-glow"
            disabled={buildingAlbum}
            onClick={onOpenAlbum}
          >
            <Sparkles size={17} />
            {buildingAlbum
              ? "building ur album..."
              : albumResult
                ? `open ur album (${albumResult.returned_count} picks) ✨`
                : `build & open album ✨`}
            <ArrowRight size={16} />
          </button>

          <button type="button" className="btn-glass" onClick={onOpenFilters}>
            <SlidersHorizontal size={15} />
            customize filters &amp; vibe
          </button>
        </div>
      </section>

      {/* Judges Telemetry Toggle */}
      <JudgeStatsPanel
        framesResult={framesResult}
        extractionProgress={extractionProgress}
        albumResult={albumResult}
        selectedPoses={selectedPoses}
        selectedExpressions={selectedExpressions}
        jawlineEnabled={jawlineEnabled}
        minJawlineScore={minJawlineScore}
        minFireScore={minFireScore}
        vibeQuery={vibeQuery}
        matchMode={matchMode}
      />

      {/* Top Banger Preview Grid */}
      {topFrames.length > 0 && (
        <section
          className="glass-card filter-panel-card"
          aria-label="Top highlight frames"
        >
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong style={{ fontFamily: "var(--font-display)" }}>
              🔥 top hits preview ({topFrames.length} of {analyzedPool.length}{" "}
              ranked)
            </strong>
            <span className="file-selected-size">
              tap any frame for breakdown
            </span>
          </div>

          <div className="frames-grid">
            {topFrames.map((frame, i) => {
              const score = Math.round(
                frame.fire_score_data?.fire_score ?? frame.quality_score,
              );
              const tag =
                frame.pose_tags?.tag_labels[0] ??
                frame.hand_gestures?.gesture_labels[0] ??
                frame.face_analysis?.main_face?.expression?.primary_expression;
              return (
                <button
                  key={frame.frame_id}
                  type="button"
                  className="frame-card"
                  onClick={() => onInspectFrame(frame)}
                >
                  <div className="frame-img-wrap">
                    <img
                      src={frame.thumbnail_url || frame.url}
                      alt={frame.filename}
                      loading="lazy"
                    />
                    <span className="frame-rank-sticker">#{i + 1}</span>
                    <span className="frame-score-sticker">🔥 {score}</span>
                  </div>
                  <div className="frame-card-body">
                    <div className="frame-card-meta">
                      <span>{frame.timestamp_seconds.toFixed(2)}s</span>
                      {tag && <span className="mini-tag">{tag}</span>}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
