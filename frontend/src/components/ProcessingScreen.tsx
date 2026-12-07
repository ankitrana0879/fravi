import { useEffect, useState } from "react";
import { RefreshCw, Sparkles, X } from "lucide-react";
import type {
  ExtractionProgressResponse,
  FrameMetadata,
  ImageFormat,
} from "../api/client";

const ROTATING_MESSAGES = [
  "judging ur lighting… (lovingly) ✨",
  "finding ur good side (they're all good) 😮‍💨",
  "scanning for zero-blink main character frames 📸",
  "checking pose energy & hand vibes ✌️",
  "measuring angles, never worth 💫",
  "streaming crisp hero shots in live ⚡",
];

interface ProcessingScreenProps {
  progress: ExtractionProgressResponse | null;
  liveFrames: FrameMetadata[];
  sampleFps: number;
  imageFormat: ImageFormat;
  onCancelJob: () => void;
  onRetryJob: () => void;
  onRetryLowFps?: () => void;
  onBackToUpload: () => void;
}

export function ProcessingScreen({
  progress,
  liveFrames,
  sampleFps,
  imageFormat,
  onCancelJob,
  onRetryJob,
  onRetryLowFps,
  onBackToUpload,
}: ProcessingScreenProps) {
  const [msgIndex, setMsgIndex] = useState(0);

  const isTerminalCancelOrFail =
    progress?.status === "cancelled" || progress?.status === "failed";

  useEffect(() => {
    if (isTerminalCancelOrFail) return;
    const timer = window.setInterval(() => {
      setMsgIndex((prev) => (prev + 1) % ROTATING_MESSAGES.length);
    }, 2200);
    return () => window.clearInterval(timer);
  }, [isTerminalCancelOrFail]);

  const pct = progress?.progress ?? 6;
  const backendMsg = progress?.message || "warming up FFmpeg & cached models…";

  return (
    <div className="filter-workspace screen-enter">
      <section
        className="glass-card processing-card"
        role="status"
        aria-live="polite"
        aria-label="Analyzing frames"
      >
        <div className="sticker-row" style={{ justifyContent: "center" }}>
          <span className="sticker-badge sticker-badge--pink">
            {isTerminalCancelOrFail
              ? progress?.status === "cancelled"
                ? "⏸️ paused / cancelled"
                : "⚠️ hiccup happened"
              : "⏳ cooking in parallel"}
          </span>
          {progress?.compute_device && (
            <span className="sticker-badge sticker-badge--warm">
              ⚡ {progress.compute_device}
            </span>
          )}
          {progress?.queue_backend && (
            <span className="sticker-badge sticker-badge--mint">
              queue: {progress.queue_backend}
            </span>
          )}
        </div>

        <div className="processing-orb" aria-hidden="true">
          <Sparkles size={34} />
        </div>

        <h1 className="processing-quip gradient-text">
          {progress?.status === "cancelled"
            ? "extraction paused cleanly ⏸️"
            : progress?.status === "failed"
              ? "that clip threw a curveball 😅"
              : ROTATING_MESSAGES[msgIndex]}
        </h1>
        <p className="processing-substep">{progress?.error || backendMsg}</p>

        <div className="progress-track">
          <div
            className="progress-fill"
            style={{ width: `${Math.max(4, pct)}%` }}
          />
        </div>

        <div className="processing-stats">
          <span>{pct}% done</span>
          <span>·</span>
          <span>{progress?.frames_extracted ?? 0} pulled</span>
          {liveFrames.length > 0 && (
            <>
              <span>·</span>
              <span>{liveFrames.length} streamed live</span>
            </>
          )}
          {progress?.elapsed_seconds !== undefined &&
            progress.elapsed_seconds !== null && (
              <>
                <span>·</span>
                <span>{progress.elapsed_seconds.toFixed(1)}s elapsed</span>
              </>
            )}
          <span>·</span>
          <span>
            {sampleFps} fps + I-frames · {imageFormat.toUpperCase()}
          </span>
        </div>

        <div className="dock-row" style={{ justifyContent: "center" }}>
          {isTerminalCancelOrFail ? (
            <>
              {progress?.can_retry !== false && (
                <button type="button" className="btn-glow" onClick={onRetryJob}>
                  <RefreshCw size={15} />
                  retry analysis ⚡
                </button>
              )}
              {onRetryLowFps &&
                sampleFps > 2 &&
                progress?.can_retry !== false && (
                  <button
                    type="button"
                    className="btn-glass"
                    onClick={onRetryLowFps}
                  >
                    try faster 2 fps 🐢
                  </button>
                )}
              <button
                type="button"
                className="btn-glass"
                onClick={onBackToUpload}
              >
                pick another clip 🎬
              </button>
            </>
          ) : (
            <button type="button" className="btn-glass" onClick={onCancelJob}>
              <X size={14} />
              cancel job
            </button>
          )}
        </div>
      </section>

      {/* Live SSE Streamed Frame Preview */}
      {liveFrames.length > 0 && (
        <section
          className="glass-card filter-panel-card"
          aria-label="Live streamed album frames"
        >
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong style={{ fontFamily: "var(--font-display)" }}>
              ⚡ filling in live ({liveFrames.length} frames ready)
            </strong>
            <span className="file-selected-size">streamed via SSE</span>
          </div>

          <div className="frames-grid">
            {liveFrames.slice(0, 12).map((frame) => {
              const tags = [
                ...(frame.pose_tags?.tag_labels ?? []),
                ...(frame.hand_gestures?.gesture_labels ?? []),
                ...(frame.face_analysis?.main_face?.expression?.tags ?? []),
              ];
              return (
                <div key={frame.frame_id} className="frame-card">
                  <div className="frame-img-wrap">
                    <img
                      src={frame.thumbnail_url || frame.url}
                      alt={frame.filename}
                      loading="lazy"
                    />
                    <span className="frame-score-sticker">
                      🔥{" "}
                      {Math.round(
                        frame.fire_score_data?.fire_score ??
                          frame.quality_score,
                      )}
                    </span>
                  </div>
                  <div className="frame-card-body">
                    <div className="frame-card-meta">
                      <span>{frame.timestamp_seconds.toFixed(2)}s</span>
                      {frame.face_analysis?.main_face?.jawline && (
                        <span>
                          Jaw{" "}
                          {Math.round(
                            frame.face_analysis.main_face.jawline.jawline_score,
                          )}
                        </span>
                      )}
                    </div>
                    {tags.length > 0 && (
                      <div className="frame-tags-row">
                        {tags.slice(0, 2).map((t) => (
                          <span key={t} className="mini-tag">
                            {t}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
