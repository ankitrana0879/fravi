import { Suspense, lazy, useRef, useState } from "react";
import {
  Bug,
  Download,
  GitCompareArrows,
  Heart,
  Loader2,
  Trash2,
} from "lucide-react";
import {
  getAlbumZipUrl,
  getOriginalFrameDownloadUrl,
  type AlbumRankedFrame,
  type AlbumResponse,
  type ExtractionProgressResponse,
  type FrameMetadata,
  type JobFramesResponse,
} from "../api/client";
import { JudgeStatsPanel } from "./JudgeStatsPanel";
import { getVibeCopy, SECTION_LABELS_BY_KEY } from "../vibeConfig";

const FullscreenViewer = lazy(() =>
  import("./FullscreenViewer").then((m) => ({ default: m.FullscreenViewer })),
);

type DebugFilter = "all" | "kept" | "discarded";

interface AlbumViewScreenProps {
  albumResult: AlbumResponse;
  framesResult: JobFramesResponse | null;
  extractionProgress?: ExtractionProgressResponse | null;
  selectedPoses?: string[];
  selectedExpressions?: string[];
  jawlineEnabled?: boolean;
  minJawlineScore?: number;
  minFireScore?: number;
  vibeQuery?: string;
  selectedVibeId?: string;
  isAdvanced?: boolean;
  purging?: boolean;
  onChangeVibe: () => void;
  onNewVideo: () => void;
  onDeleteEverythingNow?: () => void;
  onRemoveParsedRule?: (ruleId: string) => void;
  onNotifyToast?: (msg: string) => void;
}

export function AlbumViewScreen({
  albumResult,
  framesResult,
  extractionProgress = null,
  selectedPoses = [],
  selectedExpressions = [],
  jawlineEnabled = false,
  minJawlineScore = 0,
  minFireScore = 0,
  vibeQuery = "",
  selectedVibeId = "best",
  isAdvanced = false,
  purging = false,
  onChangeVibe,
  onNewVideo,
  onDeleteEverythingNow,
  onRemoveParsedRule,
  onNotifyToast,
}: AlbumViewScreenProps) {
  const [activeSection, setActiveSection] = useState<string>("all");
  const [favoriteIds, setFavoriteIds] = useState<Set<string>>(new Set());
  const [loadedIds, setLoadedIds] = useState<Set<string>>(new Set());
  const [burstingHeartId, setBurstingHeartId] = useState<string | null>(null);
  const [viewerIndex, setViewerIndex] = useState<number | null>(null);
  const [originRect, setOriginRect] = useState<DOMRect | null>(null);
  const [visibleLimit, setVisibleLimit] = useState<number>(60);
  const [downloadingZip, setDownloadingZip] = useState(false);
  const [zipProgress, setZipProgress] = useState(0);
  const [compareMode, setCompareMode] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [showDebug, setShowDebug] = useState(false);
  const [debugFilter, setDebugFilter] = useState<DebugFilter>("all");

  const cardImgRefs = useRef<Map<string, HTMLImageElement>>(new Map());

  const framesById = new Map<string, FrameMetadata>(
    (framesResult?.frames ?? []).map((f) => [f.frame_id, f]),
  );

  const markLoaded = (frameId: string) => {
    setLoadedIds((prev) => {
      if (prev.has(frameId)) return prev;
      const next = new Set(prev);
      next.add(frameId);
      return next;
    });
  };

  const toggleFavorite = (frameId: string) => {
    setFavoriteIds((prev) => {
      const next = new Set(prev);
      const adding = !next.has(frameId);
      if (adding) {
        next.add(frameId);
        setBurstingHeartId(frameId);
        window.setTimeout(
          () => setBurstingHeartId((cur) => (cur === frameId ? null : cur)),
          450,
        );
        onNotifyToast?.("saved to hearts ❤️");
      } else {
        next.delete(frameId);
        onNotifyToast?.("removed from hearts");
      }
      return next;
    });
  };

  const toggleComparePick = (frameId: string) => {
    setCompareIds((prev) => {
      if (prev.includes(frameId)) return prev.filter((id) => id !== frameId);
      if (prev.length >= 2) return [prev[1], frameId];
      return [...prev, frameId];
    });
  };

  // Only keep non-empty sections (never render an empty section tab); cap to 3
  const vibeCopy = getVibeCopy(selectedVibeId);
  const visibleSections = albumResult.sections
    .filter((sec) => sec.frames && sec.frames.length > 0)
    .slice(0, 3);
  const activeSectionObj =
    activeSection !== "all" && activeSection !== "favorites"
      ? (visibleSections.find((s) => s.key === activeSection) ?? null)
      : null;

  const displayedFrames: AlbumRankedFrame[] =
    activeSection === "favorites"
      ? albumResult.ranked_frames.filter((rf) => favoriteIds.has(rf.frame_id))
      : (activeSectionObj?.frames ?? albumResult.ranked_frames);

  const comparedFrames = compareIds
    .map((id) => albumResult.ranked_frames.find((rf) => rf.frame_id === id))
    .filter((rf): rf is AlbumRankedFrame => rf !== undefined);

  const favList = Array.from(favoriteIds);
  const zipHref =
    activeSection === "favorites" && favList.length > 0
      ? getAlbumZipUrl(albumResult.album_id, favList)
      : getAlbumZipUrl(albumResult.album_id);

  const handleDownloadAllZip = async () => {
    if (downloadingZip) return;
    setDownloadingZip(true);
    setZipProgress(15);
    try {
      const res = await fetch(zipHref);
      if (!res.ok) throw new Error("ZIP download failed");
      const contentLength = Number(res.headers.get("content-length") || 0);
      if (res.body && contentLength > 0) {
        const reader = res.body.getReader();
        const chunks: Uint8Array[] = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            chunks.push(value);
            received += value.length;
            setZipProgress(
              Math.min(98, Math.round((received / contentLength) * 100)),
            );
          }
        }
        const totalBytes = chunks.reduce((sum, c) => sum + c.byteLength, 0);
        const merged = new Uint8Array(totalBytes);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.byteLength;
        }
        const blob = new Blob([merged], { type: "application/zip" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `fravi_${albumResult.album_id}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } else {
        setZipProgress(85);
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `fravi_${albumResult.album_id}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      }
      setZipProgress(100);
      onNotifyToast?.("downloaded all photos! 🔥");
    } catch {
      window.location.href = zipHref;
    } finally {
      window.setTimeout(() => {
        setDownloadingZip(false);
        setZipProgress(0);
      }, 400);
    }
  };

  const openViewerAt = (idx: number, frameId: string) => {
    const el = cardImgRefs.current.get(frameId);
    setOriginRect(el ? el.getBoundingClientRect() : null);
    setViewerIndex(idx);
  };

  const debugFrames: FrameMetadata[] = framesResult
    ? framesResult.frames.filter((f) => {
        if (debugFilter === "kept") return f.kept;
        if (debugFilter === "discarded") return !f.kept;
        return true;
      })
    : [];

  if (albumResult.ranked_frames.length === 0) {
    return (
      <section
        className="premium-card empty-album-card screen-enter"
        role="alert"
      >
        <h1 className="screen-title">
          we couldn&apos;t get photos from this clip
        </h1>
        <p className="screen-subtitle">
          Try picking another video from your device.
        </p>
        <button type="button" className="btn-primary" onClick={onNewVideo}>
          try another video
        </button>
      </section>
    );
  }

  return (
    <section className="album-stage screen-enter">
      {/* Simple 1-line result + 1 primary CTA */}
      <div className="album-topbar">
        <h1 className="screen-title">
          found {albumResult.returned_count} pics — {vibeCopy.resultHeadline} 🔥
        </h1>

        {albumResult.parsed_rules && albumResult.parsed_rules.length > 0 && (
          <div
            className="parsed-rules-bar"
            aria-label="What we got from ur text"
          >
            <span className="mono-caption">what we got from ur text:</span>
            {albumResult.parsed_rules.map((rule) => (
              <span key={rule.rule_id} className="parsed-rule-chip">
                <span>{rule.label} ✓</span>
                {onRemoveParsedRule && (
                  <button
                    type="button"
                    className="parsed-rule-x"
                    aria-label={`Remove ${rule.label} rule`}
                    onClick={() => onRemoveParsedRule(rule.rule_id)}
                  >
                    ×
                  </button>
                )}
              </span>
            ))}
          </div>
        )}

        {albumResult.unmeasured_text_note && (
          <p className="notice-line" role="status">
            {albumResult.unmeasured_text_note}
          </p>
        )}

        {albumResult.fallback_message && (
          <p className="notice-line" role="status">
            {albumResult.fallback_message}
          </p>
        )}

        <div className="album-header-actions">
          <button
            type="button"
            className="btn-keycap"
            disabled={downloadingZip}
            onClick={() => void handleDownloadAllZip()}
          >
            {downloadingZip ? (
              <span className="zip-ring-wrap" aria-hidden="true">
                <Loader2 size={18} className="spin-icon" />
              </span>
            ) : (
              <Download size={18} />
            )}
            {downloadingZip ? `zipping ${zipProgress}%` : "download all"}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={onChangeVibe}
          >
            pick another vibe
          </button>

          <button type="button" className="btn-secondary" onClick={onNewVideo}>
            new video
          </button>

          {isAdvanced && (
            <>
              <button
                type="button"
                className={`btn-secondary ${compareMode ? "btn-glass--active" : ""}`}
                onClick={() => {
                  setCompareMode((p) => {
                    if (
                      !p &&
                      compareIds.length === 0 &&
                      albumResult.ranked_frames.length >= 2
                    ) {
                      setCompareIds([
                        albumResult.ranked_frames[0].frame_id,
                        albumResult.ranked_frames[1].frame_id,
                      ]);
                    }
                    return !p;
                  });
                }}
              >
                <GitCompareArrows size={16} />
                compare
              </button>
              {onDeleteEverythingNow && (
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={purging}
                  onClick={onDeleteEverythingNow}
                >
                  <Trash2 size={16} />
                  {purging ? "deleting…" : "delete all"}
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {/* At most 3 auto-grouped sections */}
      {(visibleSections.length > 1 || favList.length > 0) && (
        <nav
          className="album-sections-bar"
          role="tablist"
          aria-label="Photo groups"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeSection === "all"}
            className={`album-section-pill ${activeSection === "all" ? "album-section-pill--active" : ""}`}
            onClick={() => setActiveSection("all")}
          >
            All photos
          </button>

          {visibleSections.map((sec) => {
            const tabLabel =
              SECTION_LABELS_BY_KEY[sec.key] ||
              sec.title ||
              vibeCopy.sectionTabLabel;
            if (!tabLabel) return null;
            return (
              <button
                key={sec.key}
                type="button"
                role="tab"
                aria-selected={activeSection === sec.key}
                className={`album-section-pill ${activeSection === sec.key ? "album-section-pill--active" : ""}`}
                onClick={() => setActiveSection(sec.key)}
              >
                {tabLabel}
              </button>
            );
          })}

          {favList.length > 0 && (
            <button
              type="button"
              role="tab"
              aria-selected={activeSection === "favorites"}
              className={`album-section-pill ${activeSection === "favorites" ? "album-section-pill--active" : ""}`}
              onClick={() => setActiveSection("favorites")}
            >
              Hearted ({favList.length})
            </button>
          )}
        </nav>
      )}

      {/* Advanced Compare Panel */}
      {isAdvanced && compareMode && comparedFrames.length > 0 && (
        <section
          className="premium-card compare-panel"
          aria-label="Compare two photos"
        >
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong>compare mode</strong>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setCompareMode(false)}
            >
              close
            </button>
          </div>
          <div className="compare-grid">
            {comparedFrames.map((rf) => (
              <article
                key={`cmp-${rf.frame_id}`}
                className="clean-subcard compare-slot"
              >
                <div
                  className="dock-row"
                  style={{ justifyContent: "space-between" }}
                >
                  <span className="mini-tag">#{rf.rank}</span>
                  <span className="mini-tag">
                    quality {Math.round(rf.overall_fire_score)}
                  </span>
                </div>
                <img src={rf.url} alt={`Compare #${rf.rank}`} />
              </article>
            ))}
          </div>
        </section>
      )}

      {/* Responsive Masonry Photo Grid (original aspect ratios, zero cropping) */}
      <div className="masonry-photos-grid">
        {displayedFrames.slice(0, visibleLimit).map((rf, idx) => {
          const isLiked = favoriteIds.has(rf.frame_id);
          const isLoaded = loadedIds.has(rf.frame_id);
          const isCompared = compareIds.includes(rf.frame_id);
          const showTopBadge = rf.rank <= 3;

          return (
            <article
              key={`${activeSection}-${rf.frame_id}`}
              role="button"
              tabIndex={0}
              className="masonry-photo-card"
              style={{ animationDelay: `${Math.min(idx * 35, 320)}ms` }}
              onClick={() => openViewerAt(idx, rf.frame_id)}
              onKeyDown={(e) => {
                if (e.target !== e.currentTarget) return;
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  openViewerAt(idx, rf.frame_id);
                }
              }}
              aria-label={`View photo ${idx + 1} full size`}
            >
              {!isLoaded && (
                <div className="thumb-shimmer" aria-hidden="true" />
              )}
              <img
                ref={(node) => {
                  if (node) cardImgRefs.current.set(rf.frame_id, node);
                  else cardImgRefs.current.delete(rf.frame_id);
                }}
                src={rf.thumbnail_url || rf.url}
                alt={`Photo ${idx + 1}`}
                loading="lazy"
                sizes="(max-width: 640px) 50vw, (max-width: 1024px) 33vw, 25vw"
                onLoad={() => markLoaded(rf.frame_id)}
                onError={(e) => {
                  if (e.currentTarget.src !== rf.url) {
                    e.currentTarget.src = rf.url;
                  }
                  markLoaded(rf.frame_id);
                }}
                className={`masonry-thumb-img ${isLoaded ? "masonry-thumb-img--loaded" : ""}`}
              />
              {showTopBadge && (
                <span className="top-pick-badge top-pick-badge--sparkle">
                  top pick
                </span>
              )}

              {/* Slide-up / Bottom Overlay Action Strip */}
              <div className="masonry-card-overlay">
                <button
                  type="button"
                  className={`icon-action-btn ${isLiked ? "icon-action-btn--liked" : ""} ${
                    burstingHeartId === rf.frame_id ? "heart-burst" : ""
                  }`}
                  onClick={(e) => {
                    e.stopPropagation();
                    toggleFavorite(rf.frame_id);
                  }}
                  aria-label={isLiked ? "Unheart photo" : "Heart photo"}
                  aria-pressed={isLiked}
                >
                  <Heart
                    size={20}
                    fill={isLiked ? "#ff2f3a" : "none"}
                    color={isLiked ? "#ff2f3a" : "currentColor"}
                  />
                </button>

                {isAdvanced && compareMode && (
                  <button
                    type="button"
                    className={`icon-action-btn ${isCompared ? "icon-action-btn--liked" : ""}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleComparePick(rf.frame_id);
                    }}
                    aria-label="Compare photo"
                  >
                    <GitCompareArrows size={18} />
                  </button>
                )}

                <a
                  href={getOriginalFrameDownloadUrl(rf.url)}
                  download={rf.filename}
                  className="icon-action-btn"
                  aria-label="Download original photo"
                  onClick={(e) => {
                    e.stopPropagation();
                    onNotifyToast?.("downloading original photo ⬇️");
                  }}
                >
                  <Download size={20} />
                </a>
              </div>
            </article>
          );
        })}
      </div>

      {displayedFrames.length > visibleLimit && (
        <div
          style={{ display: "flex", justifyContent: "center", marginTop: 8 }}
        >
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setVisibleLimit((n) => n + 60)}
          >
            show more photos ({displayedFrames.length - visibleLimit} left)
          </button>
        </div>
      )}

      {/* Advanced / ?dev=1 Telemetry & Debug */}
      {isAdvanced && framesResult && (
        <div className="filter-workspace">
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
            matchMode={albumResult.match_mode}
          />

          <div>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setShowDebug((p) => !p)}
            >
              <Bug size={16} />
              {showDebug ? "hide debug frames" : "debug frames"} (
              {framesResult.kept_frames} kept / {framesResult.discarded_frames}{" "}
              skipped)
            </button>

            {showDebug && (
              <div
                className="premium-card filter-panel-card"
                style={{ marginTop: 12 }}
              >
                <div className="dock-row">
                  {(["all", "kept", "discarded"] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      className={`mini-pill ${debugFilter === tab ? "mini-pill--active" : ""}`}
                      onClick={() => setDebugFilter(tab)}
                    >
                      {tab}
                    </button>
                  ))}
                </div>
                <div className="frames-grid">
                  {debugFrames.slice(0, 12).map((frame) => (
                    <div key={frame.frame_id} className="frame-card">
                      <div className="frame-img-wrap">
                        <img
                          src={frame.thumbnail_url || frame.url}
                          alt={frame.filename}
                          loading="lazy"
                        />
                        <span className="frame-rank-sticker">
                          {frame.kept ? "KEPT" : "SKIP"}
                        </span>
                        <span className="frame-score-sticker">
                          {Math.round(frame.quality_score)}
                        </span>
                      </div>
                      <div className="frame-card-body">
                        <div className="frame-card-meta">
                          <span>{frame.timestamp_seconds.toFixed(2)}s</span>
                          <span>{frame.discard_reason || "ok"}</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      <Suspense fallback={null}>
        <FullscreenViewer
          jobId={albumResult.job_id}
          albumFrames={displayedFrames}
          currentIndex={viewerIndex}
          originRect={originRect}
          framesById={framesById}
          favoriteIds={favoriteIds}
          isAdvanced={isAdvanced}
          onClose={() => setViewerIndex(null)}
          onChangeIndex={(nextIdx) => {
            const nextFrame = displayedFrames[nextIdx];
            if (nextFrame) {
              const el = cardImgRefs.current.get(nextFrame.frame_id);
              setOriginRect(el ? el.getBoundingClientRect() : null);
            }
            setViewerIndex(nextIdx);
          }}
          onToggleFavorite={toggleFavorite}
          onNotifyToast={onNotifyToast}
        />
      </Suspense>
    </section>
  );
}
