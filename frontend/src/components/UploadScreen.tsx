import { useEffect, useRef, useState } from "react";
import { Loader2, Search, X } from "lucide-react";
import { validateVideoFile } from "../api/client";

const MOCKUP_QUERIES = [
  "main character energy",
  "soft girl aesthetic",
  "gym pics",
  "clean boy vibes",
];

const MOCKUP_ROWS = [
  { emoji: "✨", label: "Best of everything", kbd: "↵" },
  { emoji: "😎", label: "Looking good", kbd: "1" },
  { emoji: "💪", label: "Gym pics", kbd: "2" },
  { emoji: "🌸", label: "Aesthetic", kbd: "3" },
];

interface UploadScreenProps {
  isUploading: boolean;
  uploadProgress: number;
  error: string | null;
  loadingDemo: boolean;
  backendStatus?: "checking" | "ready" | "waking";
  onRetryBackend?: () => void;
  onPickAndUpload: (file: File) => void;
  onCancelUpload: () => void;
  onTryDemo: () => void;
  onClearError: () => void;
}

export function UploadScreen({
  isUploading,
  uploadProgress,
  error,
  loadingDemo,
  backendStatus = "ready",
  onRetryBackend,
  onPickAndUpload,
  onCancelUpload,
  onTryDemo,
  onClearError,
}: UploadScreenProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  // Full-bloom static fallback renders immediately; animation cycles cleanly when JS + motion are enabled
  const [queryIdx, setQueryIdx] = useState(0);
  const [charCount, setCharCount] = useState(MOCKUP_QUERIES[0].length);

  useEffect(() => {
    const prefersReduced =
      typeof window !== "undefined" &&
      Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
    if (prefersReduced) return;

    const currentQuery = MOCKUP_QUERIES[queryIdx];
    if (charCount < currentQuery.length) {
      const t = window.setTimeout(() => setCharCount((c) => c + 1), 65);
      return () => window.clearTimeout(t);
    }

    const pause = window.setTimeout(() => {
      const nextIdx = (queryIdx + 1) % MOCKUP_QUERIES.length;
      setQueryIdx(nextIdx);
      setCharCount(0);
    }, 1700);
    return () => window.clearTimeout(pause);
  }, [charCount, queryIdx]);

  const handleFile = (file: File | null | undefined) => {
    if (!file) return;
    const msg = validateVideoFile(file);
    if (msg) {
      setLocalError(
        "Please pick a valid MP4, MOV, or WEBM video under 500 MB.",
      );
      return;
    }
    setLocalError(null);
    onClearError();
    onPickAndUpload(file);
  };

  const displayError = localError || error;
  const typedText = MOCKUP_QUERIES[queryIdx].slice(0, charCount);

  return (
    <>
      <section
        className={`hero-stage ${isDragging ? "hero-stage--drag" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isUploading) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (!isUploading) handleFile(e.dataTransfer.files?.[0]);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/*,.mp4,.mov,.webm"
          style={{ display: "none" }}
          onChange={(e) => {
            handleFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />

        {!isUploading ? (
          <>
            <div className="hero-center-stack">
              {/* 1. Eyebrow chip */}
              <div className="eyebrow-chip">new: type any vibe ✨</div>

              {/* 2. H1 (64px/600, two lines, "best" in warm amber->crimson gradient) */}
              <h1 className="hero-h1">
                drop a video.
                <br />
                get ur <span className="hero-h1-gradient">best</span> pics.
              </h1>

              {/* 3. Subtitle */}
              <p className="hero-subtitle">
                upload any clip and we&apos;ll find the best, sharpest, most you
                shots. no editing, no stress.
              </p>

              {/* 4. Tactile keycap button row */}
              <div className="hero-actions">
                <button
                  type="button"
                  className="btn-keycap"
                  onClick={() => inputRef.current?.click()}
                >
                  drop ur video 🎥
                </button>

                <button
                  type="button"
                  className="btn-keycap btn-keycap--secondary"
                  disabled={loadingDemo}
                  onClick={onTryDemo}
                >
                  {loadingDemo && <Loader2 size={15} className="spin-icon" />}
                  {loadingDemo ? "loading demo…" : "try demo"}
                </button>
              </div>

              {backendStatus === "waking" && (
                <div
                  className="mono-caption"
                  role="status"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <span>waking up the server, 30 sec…</span>
                  {onRetryBackend && (
                    <button
                      type="button"
                      className="footer-link-btn"
                      onClick={onRetryBackend}
                    >
                      retry
                    </button>
                  )}
                </div>
              )}

              {displayError && (
                <div className="error-banner" role="alert">
                  <span>{displayError}</span>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => {
                      setLocalError(null);
                      onClearError();
                      inputRef.current?.click();
                    }}
                  >
                    try another video
                  </button>
                </div>
              )}

              {/* 5. Mono caption */}
              <p className="mono-caption">
                mp4 · mov · webm · up to 500MB — stays private, auto-deletes in
                24h
              </p>

              {/* 6. Vibe launcher mockup */}
              <div className="launcher-card" aria-hidden="true">
                <div className="launcher-search-row">
                  <Search size={16} className="launcher-search-icon" />
                  <div className="launcher-query-display">
                    <span>{typedText}</span>
                    <span className="warm-caret" />
                  </div>
                  <span className="launcher-mode-pill">Vibe</span>
                </div>

                <div className="launcher-rows">
                  {MOCKUP_ROWS.map((row, idx) => (
                    <div
                      key={row.label}
                      className={`launcher-row ${idx === queryIdx ? "launcher-row--active" : ""}`}
                    >
                      <span className="launcher-row-left">
                        <span className="launcher-row-emoji">{row.emoji}</span>
                        <span>{row.label}</span>
                      </span>
                      <span className="launcher-kbd">{row.kbd}</span>
                    </div>
                  ))}
                </div>

                <div className="launcher-footer">
                  <span>↑↓ pick · ↵ select · esc skip</span>
                  <span>fravi vibe picker</span>
                </div>
              </div>
            </div>

            {/* 7. Small floating trust badge card */}
            <div className="trust-badge-floating">
              🔒 private by default · deletes in 24h
            </div>

            {/* 8. Single centered ghost pill at the bottom */}
            <div className="hero-bottom-scroll">
              <a href="#how-it-works" className="btn-ghost-pill">
                see how it works ↓
              </a>
            </div>
          </>
        ) : (
          <div className="progress-block" role="status" aria-live="polite">
            <h1 className="screen-title">uploading ur video…</h1>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${Math.max(5, uploadProgress)}%` }}
              />
            </div>
            <p className="screen-subtitle">{uploadProgress}%</p>
            <button
              type="button"
              className="btn-secondary"
              onClick={onCancelUpload}
            >
              <X size={16} />
              cancel
            </button>
          </div>
        )}
      </section>

      {/* Below-the-fold 3-step strip */}
      <section
        id="how-it-works"
        className="how-it-works-section"
        aria-label="How it works"
      >
        <div className="how-steps-grid">
          <div className="how-step-card">
            <span className="how-step-num">01</span>
            <h2 className="how-step-title">1. drop video</h2>
            <p className="how-step-desc">
              Upload any MP4, MOV, or WEBM clip from ur phone or laptop.
            </p>
          </div>
          <div className="how-step-card">
            <span className="how-step-num">02</span>
            <h2 className="how-step-title">2. pick vibe</h2>
            <p className="how-step-desc">
              Tap a preset or type any vibe in plain words while we scan.
            </p>
          </div>
          <div className="how-step-card">
            <span className="how-step-num">03</span>
            <h2 className="how-step-title">3. get pics</h2>
            <p className="how-step-desc">
              Browse ur sharpest shots fullscreen and download full-res
              originals.
            </p>
          </div>
        </div>
      </section>
    </>
  );
}
