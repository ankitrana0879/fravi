import { useEffect, useRef, useState } from "react";
import { Loader2, Search, SlidersHorizontal } from "lucide-react";
import type { ExtractionProgressResponse, FrameMetadata } from "../api/client";
import { SIMPLE_VIBE_OPTIONS, type SimpleVibeOption } from "../vibeConfig";

const PROCESSING_MESSAGES = [
  "finding ur best photos…",
  "checking lighting and angles…",
  "picking the sharpest shots…",
];

export type ProcessingStallStatus =
  "none" | "slow" | "restarting" | "timeout" | "error";

interface VibePickScreenProps {
  selectedVibeId: string;
  customText: string;
  isCustomTextActive?: boolean;
  isProcessing: boolean;
  progress: ExtractionProgressResponse | null;
  liveFrames?: FrameMetadata[];
  stallStatus?: ProcessingStallStatus;
  buildingAlbum: boolean;
  queuedAutoOpen: boolean;
  error: string | null;
  isAdvanced: boolean;
  onSelectVibe: (vibe: SimpleVibeOption) => void;
  onChangeCustomText: (text: string) => void;
  onShowPhotos: () => void;
  onSkip: () => void;
  onTryAnotherVideo: () => void;
  onRetryExtraction?: () => void;
  onTryDemo?: () => void;
  onOpenMoreOptions: () => void;
}

export function VibePickScreen({
  selectedVibeId,
  customText,
  isCustomTextActive = false,
  isProcessing,
  progress,
  liveFrames = [],
  stallStatus = "none",
  buildingAlbum,
  queuedAutoOpen,
  error,
  isAdvanced,
  onSelectVibe,
  onChangeCustomText,
  onShowPhotos,
  onSkip,
  onTryAnotherVideo,
  onRetryExtraction,
  onTryDemo,
  onOpenMoreOptions,
}: VibePickScreenProps) {
  const [msgIdx, setMsgIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!isProcessing) return;
    const t = window.setInterval(() => {
      setMsgIdx((prev) => (prev + 1) % PROCESSING_MESSAGES.length);
    }, 2200);
    return () => window.clearInterval(t);
  }, [isProcessing]);

  // Launcher keyboard shortcuts: 1-8 pick row, ArrowUp/Down cycle, Enter submits, Escape skips
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target?.tagName === "INPUT" || target?.tagName === "TEXTAREA";

      if (e.key === "Escape") {
        e.preventDefault();
        onSkip();
        return;
      }

      if (e.key === "Enter" && !buildingAlbum) {
        e.preventDefault();
        onShowPhotos();
        return;
      }

      if (inInput) return;

      if (e.key >= "1" && e.key <= "8") {
        const idx = Number(e.key) - 1;
        if (idx >= 0 && idx < SIMPLE_VIBE_OPTIONS.length) {
          e.preventDefault();
          onSelectVibe(SIMPLE_VIBE_OPTIONS[idx]);
        }
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        const cur = SIMPLE_VIBE_OPTIONS.findIndex(
          (v) => v.id === selectedVibeId,
        );
        const next = (cur + 1) % SIMPLE_VIBE_OPTIONS.length;
        onSelectVibe(SIMPLE_VIBE_OPTIONS[next]);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        const cur = SIMPLE_VIBE_OPTIONS.findIndex(
          (v) => v.id === selectedVibeId,
        );
        const prev =
          (cur - 1 + SIMPLE_VIBE_OPTIONS.length) % SIMPLE_VIBE_OPTIONS.length;
        onSelectVibe(SIMPLE_VIBE_OPTIONS[prev]);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [buildingAlbum, onSelectVibe, onShowPhotos, onSkip, selectedVibeId]);

  const pct = Math.min(100, Math.max(0, progress?.progress ?? 0));
  const failed =
    progress?.status === "failed" ||
    stallStatus === "timeout" ||
    stallStatus === "error";

  const statusHeadline =
    stallStatus === "restarting"
      ? "the server restarted, retrying…"
      : stallStatus === "slow"
        ? "taking longer than usual, hang tight…"
        : progress?.message?.trim() ||
          (progress?.status === "queued"
            ? "starting up…"
            : PROCESSING_MESSAGES[msgIdx]);

  if (failed) {
    const failureDetail =
      stallStatus === "timeout" || stallStatus === "error"
        ? error || "something went wrong on our side, try again"
        : progress?.error?.trim() ||
          error ||
          "something went wrong on our side, try again";
    return (
      <section className="premium-card empty-album-card" role="alert">
        <h1 className="screen-title">
          something went wrong on our side, try again
        </h1>
        <p className="screen-subtitle">{failureDetail}</p>
        <div className="vibe-cta-row" style={{ justifyContent: "center" }}>
          <button
            type="button"
            className="btn-keycap"
            onClick={onRetryExtraction ?? onTryAnotherVideo}
          >
            try again
          </button>
          {onTryDemo && (
            <button
              type="button"
              className="btn-ghost-pill"
              onClick={onTryDemo}
            >
              use demo instead
            </button>
          )}
        </div>
      </section>
    );
  }

  return (
    <section className="vibe-stage">
      {isProcessing && (
        <div className="processing-hero-card" role="status" aria-live="polite">
          <div className="film-strip-visual" aria-hidden="true">
            <div className="film-strip-track">
              {[0, 1, 2, 3, 4, 5].map((slot) => {
                const thumbFrame = liveFrames[slot];
                const slotClass = thumbFrame
                  ? "film-frame-slot film-frame-slot--filled"
                  : stallStatus !== "none"
                    ? "film-frame-slot film-frame-slot--stalled"
                    : "film-frame-slot";
                return (
                  <div
                    key={slot}
                    className={slotClass}
                    style={
                      thumbFrame || stallStatus !== "none"
                        ? undefined
                        : { animationDelay: `${slot * 140}ms` }
                    }
                  >
                    {thumbFrame && (
                      <img
                        src={thumbFrame.thumbnail_url || thumbFrame.url}
                        alt=""
                        className="film-frame-slot-img"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div
            className="dock-row"
            style={{ justifyContent: "space-between", width: "100%" }}
          >
            <strong key={statusHeadline} className="crossfade-msg">
              {statusHeadline}
            </strong>
            <span className="mono-caption">{pct}%</span>
          </div>

          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${pct}%` }} />
          </div>

          {liveFrames.length > 0 && (
            <div
              className="live-preview-strip"
              aria-label="Photos found so far"
            >
              {liveFrames.slice(0, 8).map((frame) => (
                <img
                  key={frame.frame_id}
                  src={frame.thumbnail_url || frame.url}
                  alt="Preview"
                  className="live-preview-thumb"
                />
              ))}
            </div>
          )}
        </div>
      )}

      <div className="vibe-header">
        <h1 className="screen-title">pick a vibe</h1>
        <p className="screen-subtitle">
          {isProcessing
            ? "Choose what u want while ur video finishes developing."
            : "Choose what u want or tap show my photos."}
        </p>
      </div>

      {/* Functional Launcher-Style Picker */}
      <div className="launcher-card">
        <div className="launcher-search-row">
          <Search size={16} className="launcher-search-icon" />
          <input
            ref={inputRef}
            id="vibe-query-input"
            name="vibeQuery"
            type="text"
            className="launcher-input"
            value={customText}
            onChange={(e) => onChangeCustomText(e.target.value)}
            placeholder="or type what u want…"
            aria-label="Describe what you want"
          />
          {!customText && <span className="warm-caret" aria-hidden="true" />}
          <span className="launcher-mode-pill">Vibe</span>
        </div>

        <div
          className={`launcher-rows ${isCustomTextActive ? "launcher-rows--dimmed" : ""}`}
          role="radiogroup"
          aria-label="Vibe options"
        >
          {SIMPLE_VIBE_OPTIONS.map((vibe, idx) => {
            const active = !isCustomTextActive && selectedVibeId === vibe.id;
            const kbdLabel = idx === 0 ? "↵" : String(idx + 1);
            return (
              <button
                key={vibe.id}
                type="button"
                role="radio"
                aria-checked={active}
                data-vibe={vibe.id}
                className={`launcher-row ${active ? "launcher-row--active" : ""}`}
                onClick={() => onSelectVibe(vibe)}
              >
                <span className="launcher-row-left">
                  <span className="launcher-row-emoji" aria-hidden="true">
                    {vibe.emoji}
                  </span>
                  <span>{vibe.label}</span>
                </span>
                <span className="launcher-kbd" aria-hidden="true">
                  {kbdLabel}
                </span>
              </button>
            );
          })}
        </div>

        <div className="launcher-footer">
          <span>
            {isCustomTextActive
              ? "using ur typed text · ↵ show photos"
              : "↑↓ pick · 1-6 jump · ↵ select · esc skip"}
          </span>
          <span>fravi</span>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn-secondary"
              onClick={onShowPhotos}
            >
              retry
            </button>
            {onTryDemo && (
              <button
                type="button"
                className="btn-secondary"
                onClick={onTryDemo}
              >
                use demo instead
              </button>
            )}
          </div>
        </div>
      )}

      <div className="vibe-cta-row">
        <button
          type="button"
          className="btn-keycap"
          disabled={buildingAlbum}
          onClick={onShowPhotos}
          style={{ flex: 1 }}
        >
          {(buildingAlbum || (queuedAutoOpen && isProcessing)) && (
            <Loader2 size={16} className="spin-icon" />
          )}
          {buildingAlbum
            ? "getting ur photos…"
            : queuedAutoOpen && isProcessing
              ? "opening as soon as ready…"
              : "show my photos"}
        </button>

        <button
          type="button"
          className="btn-ghost-pill"
          disabled={buildingAlbum}
          onClick={onSkip}
        >
          skip
        </button>

        {isAdvanced && (
          <button
            type="button"
            className="btn-secondary"
            onClick={onOpenMoreOptions}
          >
            <SlidersHorizontal size={15} />
            more options
          </button>
        )}
      </div>
    </section>
  );
}
