import { useState } from "react";
import { BarChart3, ChevronDown, ChevronUp } from "lucide-react";
import type {
  AlbumMatchMode,
  AlbumResponse,
  ExtractionProgressResponse,
  JobFramesResponse,
} from "../api/client";

interface JudgeStatsPanelProps {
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
  defaultOpen?: boolean;
}

export function JudgeStatsPanel({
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
  defaultOpen = false,
}: JudgeStatsPanelProps) {
  const [open, setOpen] = useState(defaultOpen);

  const totalExtracted =
    extractionProgress?.frames_extracted ?? framesResult.total_frames;
  const analyzedCount = framesResult.kept_frames;
  const elapsed = extractionProgress?.elapsed_seconds;
  const elapsedText =
    elapsed !== undefined && elapsed !== null
      ? `${elapsed.toFixed(1)}s`
      : "cached ⚡";

  const activeFilters: string[] = [
    ...selectedPoses,
    ...selectedExpressions,
    ...(jawlineEnabled ? [`jaw >= ${minJawlineScore || 60}`] : []),
    ...(minFireScore > 0 ? [`fire >= ${minFireScore}`] : []),
    ...(vibeQuery.trim() ? [`vibe: "${vibeQuery.trim()}"`] : []),
  ];

  const filterSummary =
    activeFilters.length > 0
      ? `${activeFilters.length} active (${matchMode})`
      : albumResult
        ? "auto-curated vibe (OR)"
        : "ready to filter";

  const resLabel = framesResult.video_resolution
    ? `${framesResult.video_resolution.width}×${framesResult.video_resolution.height}`
    : "native stream";

  const resStatus = framesResult.resolution_verified
    ? "100% lossless · verified ✓"
    : "native ratio kept";

  return (
    <section
      className="judge-stats-wrap"
      aria-label="Technical telemetry for judges"
    >
      <div className="dock-row" style={{ justifyContent: "space-between" }}>
        <button
          type="button"
          className={`btn-glass judge-toggle-btn ${open ? "btn-glass--active" : ""}`}
          aria-expanded={open}
          onClick={() => setOpen((prev) => !prev)}
        >
          <BarChart3 size={15} />
          <span>
            {open ? "hide judges stats panel" : "stats panel for judges 📊"}
          </span>
          {open ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {!open && (
          <span className="file-selected-size">
            {totalExtracted} extracted · {analyzedCount} bangers · {elapsedText}{" "}
            · {resLabel}
          </span>
        )}
      </div>

      {open && (
        <div className="glass-card judge-stats-panel">
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong
              style={{ fontFamily: "var(--font-display)", fontSize: "0.96rem" }}
            >
              ⚡ pipeline telemetry · for judges
            </strong>
            <div className="sticker-row">
              {extractionProgress?.compute_device && (
                <span className="sticker-badge sticker-badge--warm">
                  device: {extractionProgress.compute_device}
                </span>
              )}
              {extractionProgress?.queue_backend && (
                <span className="sticker-badge sticker-badge--mint">
                  queue: {extractionProgress.queue_backend}
                </span>
              )}
            </div>
          </div>

          <div className="judge-metrics-grid">
            <article className="glass-subcard judge-metric-card">
              <span className="judge-metric-label">frames extracted</span>
              <strong className="judge-metric-value">{totalExtracted}</strong>
              <span className="judge-metric-sub">
                {framesResult.fps_frame_count} fps +{" "}
                {framesResult.keyframe_count} I-frames
              </span>
            </article>

            <article className="glass-subcard judge-metric-card">
              <span className="judge-metric-label">frames analyzed</span>
              <strong className="judge-metric-value">{analyzedCount}</strong>
              <span className="judge-metric-sub">
                {framesResult.discarded_frames} blur/dup filtered out ·{" "}
                {framesResult.cluster_count} clusters
              </span>
            </article>

            <article className="glass-subcard judge-metric-card">
              <span className="judge-metric-label">processing time</span>
              <strong className="judge-metric-value">{elapsedText}</strong>
              <span className="judge-metric-sub">
                avg fire score {Math.round(framesResult.average_fire_score)} /
                100
              </span>
            </article>

            <article className="glass-subcard judge-metric-card">
              <span className="judge-metric-label">filters applied</span>
              <strong
                className="judge-metric-value"
                style={{ fontSize: "1.05rem" }}
              >
                {filterSummary}
              </strong>
              <span className="judge-metric-sub">
                {albumResult
                  ? `${albumResult.returned_count} picks in ${albumResult.sections.length} sections`
                  : "cached zero-recompute ready"}
              </span>
            </article>

            <article className="glass-subcard judge-metric-card">
              <span className="judge-metric-label">resolution preserved</span>
              <strong className="judge-metric-value">{resLabel}</strong>
              <span className="judge-metric-sub">
                {resStatus}
                {framesResult.orientation
                  ? ` · ${framesResult.orientation}`
                  : ""}
              </span>
            </article>
          </div>

          {activeFilters.length > 0 && (
            <div className="filter-pills-wrap">
              {activeFilters.map((chip) => (
                <span key={chip} className="mini-tag">
                  {chip}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
