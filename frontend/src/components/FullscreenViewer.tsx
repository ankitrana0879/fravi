import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Heart,
  Share2,
  Sparkles,
  X,
} from "lucide-react";
import {
  formatVideoTimestamp,
  getJobVideoUrl,
  getOriginalFrameDownloadUrl,
  type AlbumRankedFrame,
  type FrameMetadata,
} from "../api/client";

type BeforeAfterMode = "after" | "before" | "split";

interface FullscreenViewerProps {
  jobId: string;
  albumFrames: AlbumRankedFrame[];
  currentIndex: number | null;
  originRect?: DOMRect | null;
  framesById: Map<string, FrameMetadata>;
  favoriteIds: Set<string>;
  isAdvanced?: boolean;
  onClose: () => void;
  onChangeIndex: (nextIndex: number) => void;
  onToggleFavorite: (frameId: string) => void;
  onNotifyToast?: (msg: string) => void;
}

export function FullscreenViewer({
  jobId,
  albumFrames,
  currentIndex,
  originRect = null,
  framesById,
  favoriteIds,
  isAdvanced = false,
  onClose,
  onChangeIndex,
  onToggleFavorite,
  onNotifyToast,
}: FullscreenViewerProps) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dismissY, setDismissY] = useState(0);
  const [isDraggingDismiss, setIsDraggingDismiss] = useState(false);
  const [closingAnim, setClosingAnim] = useState(false);
  const [entered, setEntered] = useState(false);
  const [fullLoaded, setFullLoaded] = useState(false);
  const [fullError, setFullError] = useState(false);
  const [retryNonce, setRetryNonce] = useState(0);
  const [controlsVisible, setControlsVisible] = useState(true);
  const [showSlapsPopup, setShowSlapsPopup] = useState(false);
  const [beforeAfter, setBeforeAfter] = useState<BeforeAfterMode>("after");
  const [shareNote, setShareNote] = useState<string | null>(null);

  const viewerRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const inactivityTimerRef = useRef<number | null>(null);

  const pinchStartDistRef = useRef<number | null>(null);
  const pinchStartZoomRef = useRef<number>(1);
  const panStartRef = useRef<{ x: number; y: number } | null>(null);
  const mouseDraggingRef = useRef(false);
  const touchStartRef = useRef<{ x: number; y: number } | null>(null);

  const isOpen =
    currentIndex !== null &&
    currentIndex >= 0 &&
    currentIndex < albumFrames.length;
  const current = isOpen ? albumFrames[currentIndex] : null;
  const meta = current ? (framesById.get(current.frame_id) ?? null) : null;

  const closeTimerRef = useRef<number | null>(null);

  const prefersReducedMotion =
    typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

  const resetInactivityTimer = useCallback(() => {
    setControlsVisible(true);
    if (inactivityTimerRef.current !== null) {
      window.clearTimeout(inactivityTimerRef.current);
    }
    inactivityTimerRef.current = window.setTimeout(() => {
      setControlsVisible(false);
    }, 3000);
  }, []);

  const triggerClose = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    const validRect =
      Boolean(originRect) &&
      (originRect?.width ?? 0) > 0 &&
      (originRect?.height ?? 0) > 0;
    if (prefersReducedMotion || !validRect) {
      setClosingAnim(false);
      onClose();
      return;
    }
    setClosingAnim(true);
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setClosingAnim(false);
      onClose();
    }, 200);
  }, [onClose, originRect, prefersReducedMotion]);

  // Body scroll lock + focus capture/restore on open/close
  useEffect(() => {
    if (!isOpen) return;
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const raf = window.requestAnimationFrame(() => {
      setClosingAnim(false);
      setEntered(true);
      closeBtnRef.current?.focus();
    });
    const t = window.setTimeout(() => {
      setControlsVisible(true);
    }, 0);

    return () => {
      window.cancelAnimationFrame(raf);
      window.clearTimeout(t);
      setEntered(false);
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
        closeTimerRef.current = null;
      }
      document.body.style.overflow = prevOverflow;
      if (inactivityTimerRef.current !== null) {
        window.clearTimeout(inactivityTimerRef.current);
      }
      if (
        previousFocusRef.current &&
        typeof previousFocusRef.current.focus === "function"
      ) {
        previousFocusRef.current.focus();
      }
    };
  }, [isOpen, resetInactivityTimer]);

  // Reset zoom, pan, dismiss, and full-res loaded flag when switching photos
  useEffect(() => {
    const raf = window.requestAnimationFrame(() => {
      setZoom(1);
      setPan({ x: 0, y: 0 });
      setDismissY(0);
      setIsDraggingDismiss(false);
      setShowSlapsPopup(false);
      setBeforeAfter("after");
      setFullLoaded(false);
      setFullError(false);
      setRetryNonce(0);
    });
    return () => window.cancelAnimationFrame(raf);
  }, [currentIndex]);

  // Preload adjacent full-resolution photos
  useEffect(() => {
    if (!isOpen || currentIndex === null) return;
    const neighbors = [
      albumFrames[currentIndex - 1],
      albumFrames[currentIndex + 1],
    ].filter((f): f is AlbumRankedFrame => Boolean(f));
    neighbors.forEach((n) => {
      const img = new Image();
      img.src = n.url;
    });
  }, [isOpen, currentIndex, albumFrames]);

  // Seek source video when Before/Split active (Advanced mode)
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid || !current || beforeAfter === "after") return;
    const seek = () => {
      try {
        vid.currentTime = current.timestamp_seconds;
        vid.pause();
      } catch {
        // Ignore seek error while metadata loads
      }
    };
    if (vid.readyState >= 1) {
      seek();
    } else {
      vid.addEventListener("loadedmetadata", seek, { once: true });
      return () => vid.removeEventListener("loadedmetadata", seek);
    }
  }, [beforeAfter, current]);

  // Keyboard navigation + Focus trap
  useEffect(() => {
    if (!isOpen || currentIndex === null) return;
    const onKeyDown = (e: KeyboardEvent) => {
      resetInactivityTimer();
      if (e.key === "Escape") {
        e.preventDefault();
        if (showSlapsPopup) {
          setShowSlapsPopup(false);
        } else {
          triggerClose();
        }
        return;
      }
      if (e.key === "ArrowLeft" && currentIndex > 0) {
        e.preventDefault();
        onChangeIndex(currentIndex - 1);
        return;
      }
      if (e.key === "ArrowRight" && currentIndex < albumFrames.length - 1) {
        e.preventDefault();
        onChangeIndex(currentIndex + 1);
        return;
      }
      if (e.key === "Tab" && viewerRef.current) {
        const focusables = Array.from(
          viewerRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
          ),
        ).filter((el) => el.offsetParent !== null);
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    isOpen,
    currentIndex,
    albumFrames.length,
    showSlapsPopup,
    triggerClose,
    onChangeIndex,
    resetInactivityTimer,
  ]);

  if (!isOpen || !current || currentIndex === null) return null;

  const isLiked = favoriteIds.has(current.frame_id);
  const fire = meta?.fire_score_data;
  const jaw = meta?.face_analysis?.main_face?.jawline;
  const expr = meta?.face_analysis?.main_face?.expression;
  const compDetail = fire?.composition_detail;
  const lightDetail = fire?.lighting_detail;

  const touchDistance = (touches: React.TouchList) => {
    const dx = touches[0].clientX - touches[1].clientX;
    const dy = touches[0].clientY - touches[1].clientY;
    return Math.hypot(dx, dy);
  };

  const handleTouchStart = (e: React.TouchEvent) => {
    resetInactivityTimer();
    if (e.touches.length === 2) {
      pinchStartDistRef.current = touchDistance(e.touches);
      pinchStartZoomRef.current = zoom;
      touchStartRef.current = null;
      setIsDraggingDismiss(false);
    } else if (e.touches.length === 1) {
      if (zoom > 1.05) {
        panStartRef.current = {
          x: e.touches[0].clientX - pan.x,
          y: e.touches[0].clientY - pan.y,
        };
      } else {
        touchStartRef.current = {
          x: e.touches[0].clientX,
          y: e.touches[0].clientY,
        };
      }
    }
  };

  const handleTouchMove = (e: React.TouchEvent) => {
    if (e.touches.length === 2 && pinchStartDistRef.current) {
      const dist = touchDistance(e.touches);
      const nextZoom = Math.min(
        4,
        Math.max(
          1,
          pinchStartZoomRef.current * (dist / pinchStartDistRef.current),
        ),
      );
      setZoom(nextZoom);
      if (nextZoom <= 1.02) setPan({ x: 0, y: 0 });
    } else if (e.touches.length === 1 && zoom > 1.05 && panStartRef.current) {
      setPan({
        x: e.touches[0].clientX - panStartRef.current.x,
        y: e.touches[0].clientY - panStartRef.current.y,
      });
    } else if (
      e.touches.length === 1 &&
      zoom <= 1.05 &&
      touchStartRef.current
    ) {
      const dy = e.touches[0].clientY - touchStartRef.current.y;
      const dx = e.touches[0].clientX - touchStartRef.current.x;
      if (dy > 12 && Math.abs(dy) > Math.abs(dx) * 1.15) {
        setIsDraggingDismiss(true);
        setDismissY(Math.max(0, dy));
      }
    }
  };

  const handleTouchEnd = (e: React.TouchEvent) => {
    pinchStartDistRef.current = null;
    panStartRef.current = null;

    if (isDraggingDismiss) {
      setIsDraggingDismiss(false);
      if (dismissY > 95) {
        triggerClose();
      } else {
        setDismissY(0);
      }
      touchStartRef.current = null;
      return;
    }

    if (
      zoom <= 1.05 &&
      touchStartRef.current &&
      e.changedTouches.length === 1
    ) {
      const dx = e.changedTouches[0].clientX - touchStartRef.current.x;
      const dy = e.changedTouches[0].clientY - touchStartRef.current.y;
      if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy) * 1.2) {
        if (dx < 0 && currentIndex < albumFrames.length - 1) {
          onChangeIndex(currentIndex + 1);
        } else if (dx > 0 && currentIndex > 0) {
          onChangeIndex(currentIndex - 1);
        }
      }
    }
    touchStartRef.current = null;
  };

  const handleWheelZoom = (e: React.WheelEvent) => {
    resetInactivityTimer();
    e.preventDefault();
    const delta = -e.deltaY * 0.0025;
    setZoom((prev) => {
      const next = Math.min(4, Math.max(1, Number((prev + delta).toFixed(2))));
      if (next <= 1.02) setPan({ x: 0, y: 0 });
      return next;
    });
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    resetInactivityTimer();
    if (zoom > 1.05) {
      mouseDraggingRef.current = true;
      panStartRef.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    resetInactivityTimer();
    if (mouseDraggingRef.current && panStartRef.current && zoom > 1.05) {
      setPan({
        x: e.clientX - panStartRef.current.x,
        y: e.clientY - panStartRef.current.y,
      });
    }
  };

  const handleMouseUp = () => {
    mouseDraggingRef.current = false;
    panStartRef.current = null;
  };

  const toggleDoubleTapZoom = () => {
    resetInactivityTimer();
    if (zoom > 1.05) {
      setZoom(1);
      setPan({ x: 0, y: 0 });
    } else {
      setZoom(2);
    }
  };

  const handleSharePhoto = async () => {
    const absUrl = `${window.location.origin}${current.url}`;
    const text = `Check out this photo from my Fravi album`;
    try {
      if (navigator.share) {
        await navigator.share({ title: "Fravi Photo", text, url: absUrl });
        return;
      }
      await navigator.clipboard.writeText(`${text} — ${absUrl}`);
      setShareNote("copied");
      setTimeout(() => setShareNote(null), 1800);
    } catch {
      setShareNote("ready");
      setTimeout(() => setShareNote(null), 1800);
    }
  };

  // Shared-element entry / exit transform from tapped thumbnail rect (fallback: simple fade-scale)
  let sharedTransform = `translate3d(${pan.x}px, ${pan.y + dismissY}px, 0) scale(${
    zoom * (dismissY > 0 ? Math.max(0.84, 1 - dismissY / 600) : 1)
  })`;
  const hasValidOrigin =
    Boolean(originRect) &&
    (originRect?.width ?? 0) > 0 &&
    (originRect?.height ?? 0) > 0;
  if (
    !prefersReducedMotion &&
    hasValidOrigin &&
    originRect &&
    (!entered || closingAnim)
  ) {
    const vw = window.innerWidth || 1;
    const vh = window.innerHeight || 1;
    const originCx = originRect.left + originRect.width / 2;
    const originCy = originRect.top + originRect.height / 2;
    const tx = originCx - vw / 2;
    const ty = originCy - vh / 2;
    const s = Math.max(
      0.18,
      Math.min(0.85, originRect.width / Math.min(vw, vh)),
    );
    sharedTransform = `translate3d(${tx}px, ${ty}px, 0) scale(${s})`;
  } else if (
    !prefersReducedMotion &&
    !hasValidOrigin &&
    (!entered || closingAnim)
  ) {
    sharedTransform = `translate3d(0px, 0px, 0) scale(0.96)`;
  }

  const backdropAlpha =
    closingAnim || (!entered && originRect && !prefersReducedMotion)
      ? 0
      : Math.max(0.25, 0.96 - dismissY / 420);

  const slapMeters: Array<{ label: string; score: number }> = fire
    ? [
        { label: "Crispness", score: fire.components.technical_quality },
        { label: "Framing", score: fire.components.composition },
        { label: "Lighting", score: fire.components.lighting },
        ...(fire.components.expression !== null
          ? [{ label: "Expression", score: fire.components.expression }]
          : []),
        { label: "Pose Energy", score: fire.components.pose_confidence },
        ...(fire.components.laion_aesthetic !== null
          ? [{ label: "Aesthetic", score: fire.components.laion_aesthetic }]
          : []),
        ...(fire.components.jawline !== null
          ? [{ label: "Jawline Angle", score: fire.components.jawline }]
          : []),
      ]
    : [];

  const videoUrl = getJobVideoUrl(jobId);
  const tsFormatted = formatVideoTimestamp(current.timestamp_seconds);
  const thumbSrc = current.thumbnail_url || current.url;

  return createPortal(
    <div
      ref={viewerRef}
      className="fs-portal-root"
      role="dialog"
      aria-modal="true"
      aria-label="Fullscreen photo viewer"
      style={{ backgroundColor: `rgba(6, 7, 12, ${backdropAlpha})` }}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          triggerClose();
        } else {
          resetInactivityTimer();
        }
      }}
    >
      {/* Top-Left Counter & Top-Right Close Overlay */}
      <div
        className={`fs-overlay-top ${controlsVisible ? "fs-hud--visible" : "fs-hud--hidden"}`}
      >
        <div className="fs-pill-chip">
          {isAdvanced ? (
            <>
              <span>#{current.rank}</span>
              <span>·</span>
              <span>🔥 {Math.round(current.overall_fire_score)}</span>
              <span>·</span>
              <span>@ {tsFormatted}</span>
            </>
          ) : (
            <span>
              {currentIndex + 1} / {albumFrames.length}
            </span>
          )}
        </div>

        <button
          ref={closeBtnRef}
          type="button"
          className="fs-icon-circle"
          onClick={triggerClose}
          aria-label="Close photo viewer"
        >
          <X size={20} />
        </button>
      </div>

      {/* Main Full-Viewport Centered Stage */}
      <div
        className="fs-stage"
        onTouchStart={handleTouchStart}
        onTouchMove={handleTouchMove}
        onTouchEnd={handleTouchEnd}
        onWheel={handleWheelZoom}
        onMouseDown={handleMouseDown}
      >
        {currentIndex > 0 && (
          <button
            type="button"
            className={`fs-nav-btn fs-nav-btn--prev ${
              controlsVisible ? "fs-hud--visible" : "fs-hud--hidden"
            }`}
            aria-label="Previous photo"
            onClick={(e) => {
              e.stopPropagation();
              resetInactivityTimer();
              onChangeIndex(currentIndex - 1);
            }}
          >
            <ChevronLeft size={24} />
          </button>
        )}

        {beforeAfter === "after" ? (
          <div
            className={`fs-media-wrap ${isDraggingDismiss ? "" : "fs-media-wrap--animated"}`}
            style={{
              transform: sharedTransform,
              cursor: zoom > 1.05 ? "grab" : "zoom-in",
            }}
            onDoubleClick={toggleDoubleTapZoom}
          >
            {/* Instant thumbnail placeholder; stays visible if full-res fails */}
            {(!fullLoaded || fullError) && (
              <img
                className={`fs-media-img ${fullError ? "fs-media-img--ready" : "fs-media-placeholder"}`}
                src={thumbSrc}
                alt={
                  fullError
                    ? `Photo ${currentIndex + 1} of ${albumFrames.length}`
                    : ""
                }
                aria-hidden={fullError ? undefined : true}
              />
            )}
            {!fullError ? (
              <img
                key={`${current.frame_id}-${retryNonce}`}
                className={`fs-media-img ${fullLoaded ? "fs-media-img--ready" : "fs-media-img--loading"}`}
                src={
                  retryNonce > 0
                    ? `${current.url}?retry=${retryNonce}`
                    : current.url
                }
                alt={`Photo ${currentIndex + 1} of ${albumFrames.length}`}
                onLoad={() => {
                  setFullLoaded(true);
                  setFullError(false);
                }}
                onError={() => setFullError(true)}
                draggable={false}
              />
            ) : (
              <button
                type="button"
                className="fs-retry-pill"
                onClick={(e) => {
                  e.stopPropagation();
                  setFullError(false);
                  setFullLoaded(false);
                  setRetryNonce((n) => n + 1);
                }}
              >
                tap to retry full-res
              </button>
            )}
          </div>
        ) : beforeAfter === "before" ? (
          <div
            className="fs-split-pane"
            style={{ width: "100%", maxWidth: 860, padding: 16 }}
          >
            <video
              ref={videoRef}
              src={videoUrl}
              controls
              playsInline
              muted
              preload="auto"
              style={{
                width: "100%",
                maxHeight: "76dvh",
                borderRadius: 16,
                background: "#05060b",
              }}
            />
          </div>
        ) : (
          <div
            className="fs-split-compare"
            style={{ width: "100%", maxWidth: 1040, padding: 16 }}
          >
            <div className="fs-split-pane">
              <video
                ref={videoRef}
                src={videoUrl}
                controls
                playsInline
                muted
                preload="auto"
              />
            </div>
            <div className="fs-split-pane">
              <img src={current.url} alt={`After frame #${current.rank}`} />
            </div>
          </div>
        )}

        {currentIndex < albumFrames.length - 1 && (
          <button
            type="button"
            className={`fs-nav-btn fs-nav-btn--next ${
              controlsVisible ? "fs-hud--visible" : "fs-hud--hidden"
            }`}
            aria-label="Next photo"
            onClick={(e) => {
              e.stopPropagation();
              resetInactivityTimer();
              onChangeIndex(currentIndex + 1);
            }}
          >
            <ChevronRight size={24} />
          </button>
        )}
      </div>

      {/* Advanced "Why this pic slaps" Popup */}
      {isAdvanced && showSlapsPopup && (
        <div
          className="clean-card slaps-popup"
          role="dialog"
          aria-label="Why this pic slaps"
        >
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong>why this pic slaps ✨</strong>
            <button
              type="button"
              className="btn-secondary"
              style={{ minHeight: 38, padding: "4px 10px" }}
              onClick={() => setShowSlapsPopup(false)}
              aria-label="Close breakdown"
            >
              <X size={14} />
            </button>
          </div>
          {slapMeters.map((m) => (
            <div key={m.label} className="slap-meter-row">
              <span>{m.label}</span>
              <div className="slap-bar-track">
                <div
                  className="slap-bar-fill"
                  style={{
                    width: `${Math.min(100, Math.max(4, Math.round(m.score)))}%`,
                  }}
                />
              </div>
              <span className="range-val">{Math.round(m.score)}</span>
            </div>
          ))}
          {jaw && (
            <p className="screen-subtitle">Jaw check: {jaw.angle_note}</p>
          )}
          {compDetail && lightDetail && (
            <p className="screen-subtitle">
              Framing {Math.round(compDetail.composition_score)} · Lighting{" "}
              {Math.round(lightDetail.lighting_score)}
            </p>
          )}
          {expr && expr.tags.length > 0 && (
            <p className="screen-subtitle">
              Expression: {expr.tags.join(", ")}
            </p>
          )}
        </div>
      )}

      {/* Bottom-Center Floating Action Pill */}
      <div
        className={`fs-overlay-bottom ${controlsVisible ? "fs-hud--visible" : "fs-hud--hidden"}`}
      >
        <div className="fs-floating-pill">
          <button
            type="button"
            className={`fs-pill-btn ${isLiked ? "fs-pill-btn--liked" : ""}`}
            onClick={() => {
              resetInactivityTimer();
              onToggleFavorite(current.frame_id);
              onNotifyToast?.(
                isLiked ? "removed from hearts" : "saved to hearts ❤️",
              );
            }}
            aria-pressed={isLiked}
            aria-label={isLiked ? "Unheart photo" : "Heart photo"}
          >
            <Heart
              size={18}
              fill={isLiked ? "#ff2f3a" : "none"}
              color={isLiked ? "#ff2f3a" : "currentColor"}
            />
            <span>{isLiked ? "hearted" : "heart"}</span>
          </button>

          <a
            href={getOriginalFrameDownloadUrl(current.url)}
            download={current.filename}
            className="fs-pill-btn fs-pill-btn--primary"
            onClick={() => {
              resetInactivityTimer();
              onNotifyToast?.("downloading original photo ⬇️");
            }}
          >
            <Download size={18} />
            <span>download</span>
          </a>

          {isAdvanced && (
            <>
              <button
                type="button"
                className={`fs-pill-btn ${showSlapsPopup ? "fs-pill-btn--active" : ""}`}
                onClick={() => setShowSlapsPopup((p) => !p)}
              >
                <Sparkles size={16} />
                <span>slaps</span>
              </button>
              <button
                type="button"
                className="fs-pill-btn"
                onClick={() =>
                  setBeforeAfter((m) =>
                    m === "after"
                      ? "before"
                      : m === "before"
                        ? "split"
                        : "after",
                  )
                }
              >
                <span>{beforeAfter === "after" ? "before" : beforeAfter}</span>
              </button>
              <button
                type="button"
                className="fs-pill-btn"
                onClick={() => void handleSharePhoto()}
              >
                <Share2 size={16} />
                <span>{shareNote ?? "share"}</span>
              </button>
            </>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}
