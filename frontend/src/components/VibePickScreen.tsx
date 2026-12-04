import { useEffect, useRef, useState } from "react";
import { Loader2, Search, SlidersHorizontal } from "lucide-react";
import type { ExtractionProgressResponse, FrameMetadata } from "../api/client";
import { SIMPLE_VIBE_OPTIONS, type SimpleVibeOption } from "../vibeConfig";

export { SIMPLE_VIBE_OPTIONS, type SimpleVibeOption };

const PROCESSING_MESSAGES = [
  "finding ur best photos…",
  "checking lighting and angles…",
  "picking the sharpest shots…",
];

interface VibePickScreenProps {
  selectedVibeId: string;
  customText: string;
  isCustomTextActive?: boolean;
  isProcessing: boolean;
  progress: ExtractionProgressResponse | null;
  liveFrames?: FrameMetadata[];
  buildingAlbum: boolean;
  queuedAutoOpen: boolean;
  error: string | null;
  isAdvanced: boolean;
  onSelectVibe: (vibe: SimpleVibeOption) => void;
  onChangeCustomText: (text: string) => void;
  onShowPhotos: () => void;
  onSkip: () => void;
  onTryAnotherVideo: () => void;
  onOpenMoreOptions: () => void;
}

export function VibePickScreen({
  selectedVibeId,
  customText,
  isCustomTextActive = false,
  isProcessing,
  progress,
  liveFrames = [],
  buildingAlbum,
  queuedAutoOpen,
  error,
  isAdvanced,
  onSelectVibe,
  onChangeCustomText,
  onShowPhotos,
  onSkip,
  onTryAnotherVideo,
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
      const inInput = target?.tagName === "INPUT" || target?.tagName === "TEXTAREA";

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
        const cur = SIMPLE_VIBE_OPTIONS.findIndex((v) => v.id === selectedVibeId);
        const next = (cur + 1) % SIMPLE_VIBE_OPTIONS.length;
        onSelectVibe(SIMPLE_VIBE_OPTIONS[next]);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        const cur = SIMPLE_VIBE_OPTIONS.findIndex((v) => v.id === selectedVibeId);
        const prev = (cur - 1 + SIMPLE_VIBE_OPTIONS.length) % SIMPLE_VIBE_OPTIONS.length;
        onSelectVibe(SIMPLE_VIBE_OPTIONS[prev]);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [buildingAlbum, onSelectVibe, onShowPhotos, onSkip, selectedVibeId]);

  const pct = Math.max(8, progress?.progress ?? 10);
  const failed = progress?.status === "failed";

  if (failed) {
    return (
      <section className="premium-card empty-album-card" role="alert">
        <h1 className="screen-title">we couldn&apos;t read this video</h1>
        <p className="screen-subtitle">
          Try picking a different MP4, MOV, or WEBM video from ur camera roll.
        </p>
        <button type="button" className="btn-keycap" onClick={onTryAnotherVideo}>
          try another video
        </button>
      </section>
    );
  }

  return (
    <section className="vibe-stage">
      {isProcessing && (
        <div className="processing-hero-card" role="status" aria-live="polite">
          <div className="film-strip-visual" aria-hidden="true">
            <div className="film-strip-track">
              {[0, 1, 2, 3, 4, 5].map((slot) => (
                <div
                  key={slot}
                  className="film-frame-slot"
                  style={{ animationDelay: `${slot * 140}ms` }}
                />
              ))}
            </div>
          </div>

          <div className="dock-row" style={{ justifyContent: "space-between", width: "100%" }}>
            <strong key={msgIdx} className="crossfade-msg">
              {PROCESSING_MESSAGES[msgIdx]}
            </strong>
            <span className="mono-caption">
              {progress?.duration_seconds && progress.duration_seconds > 60
                ? "this video uses 2 credits · "
                : "this video uses 1 credit · "}
              {pct}%
            </span>
          </div>

          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${pct}%` }} />
          </div>

          {liveFrames.length > 0 && (
            <div className="live-preview-strip" aria-label="Photos found so far">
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

        <div className={`launcher-rows ${isCustomTextActive ? "launcher-rows--dimmed" : ""}`} role="radiogroup" aria-label="Vibe options">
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
          <button type="button" className="btn-secondary" onClick={onShowPhotos}>
            retry
          </button>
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
          <button type="button" className="btn-secondary" onClick={onOpenMoreOptions}>
            <SlidersHorizontal size={15} />
            more options
          </button>
        )}
      </div>
    </section>
  );
}
