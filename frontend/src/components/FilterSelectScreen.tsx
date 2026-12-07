import { useState } from "react";
import { Search, SlidersHorizontal, Sparkles, X } from "lucide-react";
import {
  ALBUM_PRESETS,
  DEFAULT_FIRE_WEIGHTS,
  EXPRESSION_FILTER_OPTIONS,
  GESTURE_FILTER_OPTIONS,
  GYM_FIT_FILTER_OPTIONS,
  POSE_FILTER_OPTIONS,
  TRENDING_VIBE_CHIPS,
  UPPER_BODY_FILTER_OPTIONS,
  type AlbumMatchMode,
  type AlbumPreset,
  type FireScoreWeights,
  type FrameMetadata,
  type JobFramesResponse,
  type PoseLibraryCatalogItem,
  type VibeSearchResponse,
} from "../api/client";

export type FilterCategoryTab =
  | "basic_poses"
  | "hands"
  | "gym_fit"
  | "trending"
  | "expressions"
  | "jawline"
  | "custom_vibe";

const TAB_DEFS: Array<{ id: FilterCategoryTab; label: string }> = [
  { id: "basic_poses", label: "Basic Poses" },
  { id: "hands", label: "Hands" },
  { id: "gym_fit", label: "Gym Fit 💪" },
  { id: "trending", label: "Trending" },
  { id: "expressions", label: "Expressions" },
  { id: "jawline", label: "Jawline" },
  { id: "custom_vibe", label: "Custom Vibe" },
];

const WEIGHT_FIELDS: Array<{
  key: keyof Omit<FireScoreWeights, "include_jawline">;
  label: string;
}> = [
  { key: "technical_quality", label: "Crispness" },
  { key: "composition", label: "Framing" },
  { key: "lighting", label: "Lighting" },
  { key: "expression", label: "Expression" },
  { key: "pose_confidence", label: "Pose" },
  { key: "laion_aesthetic", label: "Aesthetic" },
  { key: "jawline", label: "Jawline" },
];

interface SearchableChip {
  kind: "pose" | "expression" | "jawline";
  key: string;
  label: string;
  category: string;
  count: number;
  title?: string;
}

interface FilterSelectScreenProps {
  framesResult: JobFramesResponse;
  poseLibraryCatalog: PoseLibraryCatalogItem[];
  selectedPoses: string[];
  selectedExpressions: string[];
  jawlineEnabled: boolean;
  minJawlineScore: number;
  minFireScore: number;
  strictness: number;
  activePresetId: string | null;
  vibeQuery: string;
  vibeSearching: boolean;
  vibeResult: VibeSearchResponse | null;
  fireWeights: FireScoreWeights;
  rescoring: boolean;
  matchMode: AlbumMatchMode;
  albumLimit: number;
  enforceDiversity: boolean;
  buildingAlbum: boolean;
  hasBuiltAlbum: boolean;
  albumError: string | null;
  onTogglePose: (key: string) => void;
  onClearPoseKeys: (keys: string[]) => void;
  onToggleExpression: (key: string) => void;
  onClearExpressions: () => void;
  onToggleJawline: () => void;
  onChangeMinJawline: (val: number) => void;
  onChangeMinFire: (val: number) => void;
  onChangeStrictness: (val: number) => void;
  onApplyPreset: (preset: AlbumPreset) => void;
  onChangeVibeQuery: (text: string) => void;
  onRunVibeSearch: (text: string) => void;
  onChangeFireWeights: (next: FireScoreWeights) => void;
  onApplyFireWeights: (next: FireScoreWeights) => void;
  onChangeMatchMode: (mode: AlbumMatchMode) => void;
  onChangeLimit: (limit: number) => void;
  onChangeDiversity: (val: boolean) => void;
  onBuildAlbum: () => void;
  onResetAll: () => void;
  onInspectFrame: (frame: FrameMetadata) => void;
  onUploadAnother?: () => void;
  onRetryLowFps?: () => void;
}

function getFramePoseScores(frame: FrameMetadata): Map<string, number> {
  const map = new Map<string, number>();
  const add = (key: string, conf?: number) => {
    const pct = Math.round((conf ?? 0.7) * 100);
    if (pct > (map.get(key) ?? -1)) map.set(key, pct);
  };
  frame.pose_tags?.tags.forEach((t) => add(t.key, t.confidence));
  frame.hand_gestures?.gestures.forEach((g) => add(g.key, g.confidence));
  frame.upper_body_angles?.tags.forEach((t) => add(t.key, t.confidence));
  frame.gym_fit_poses?.tags.forEach((t) => add(t.key, t.confidence));
  frame.pose_library?.matches.forEach((m) => add(m.id, m.confidence));
  return map;
}

export function FilterSelectScreen({
  framesResult,
  poseLibraryCatalog,
  selectedPoses,
  selectedExpressions,
  jawlineEnabled,
  minJawlineScore,
  minFireScore,
  strictness,
  activePresetId,
  vibeQuery,
  vibeSearching,
  vibeResult,
  fireWeights,
  rescoring,
  matchMode,
  albumLimit,
  enforceDiversity,
  buildingAlbum,
  hasBuiltAlbum,
  albumError,
  onTogglePose,
  onClearPoseKeys,
  onToggleExpression,
  onClearExpressions,
  onToggleJawline,
  onChangeMinJawline,
  onChangeMinFire,
  onChangeStrictness,
  onApplyPreset,
  onChangeVibeQuery,
  onRunVibeSearch,
  onChangeFireWeights,
  onApplyFireWeights,
  onChangeMatchMode,
  onChangeLimit,
  onChangeDiversity,
  onBuildAlbum,
  onResetAll,
  onInspectFrame,
  onUploadAnother,
  onRetryLowFps,
}: FilterSelectScreenProps) {
  const [activeTab, setActiveTab] = useState<FilterCategoryTab>("basic_poses");
  const [filterSearch, setFilterSearch] = useState("");
  const [showWeightsTuner, setShowWeightsTuner] = useState(false);

  const keptFrames = framesResult.frames.filter((f) => f.kept);
  const edgeNotices = framesResult.edge_notices ?? [];
  const warnNotices = edgeNotices.filter((n) => n.severity === "warn");
  const infoNotices = edgeNotices.filter((n) => n.severity !== "warn");
  const hasNoPeopleNotice = edgeNotices.some((n) => n.code === "no_people");
  const fallbackRawFrames =
    keptFrames.length === 0 && framesResult.frames.length > 0
      ? [...framesResult.frames]
          .sort((a, b) => b.quality_score - a.quality_score)
          .slice(0, 6)
      : [];

  const expressionCounts: Record<string, number> = {};
  for (const frame of keptFrames) {
    for (const tag of frame.face_analysis?.main_face?.expression?.tags ?? []) {
      expressionCounts[tag] = (expressionCounts[tag] ?? 0) + 1;
    }
  }

  // Strictness thresholds mirror backend album_query.py monotonically
  const minPoseConfPct = (strictness / 100) * 80;
  const minExprAppeal = (strictness / 100) * 75;
  const minVibeVal = 15 + (strictness / 100) * 40;

  const vibeRankById = new Map(
    (vibeResult?.ranked_frames ?? []).map((rf) => [rf.frame_id, rf]),
  );

  const hasDiscreteSelections =
    selectedPoses.length > 0 ||
    selectedExpressions.length > 0 ||
    jawlineEnabled ||
    minFireScore > 0;

  const previewFrames = keptFrames
    .map((frame) => {
      const poseScores = getFramePoseScores(frame);
      const exprTags = new Set(
        frame.face_analysis?.main_face?.expression?.tags ?? [],
      );
      const exprAppeal =
        frame.face_analysis?.main_face?.expression?.expression_appeal_score ??
        0;
      const jawScore =
        frame.face_analysis?.main_face?.jawline?.jawline_score ?? null;
      const fireScore =
        frame.fire_score_data?.fire_score ?? frame.quality_score;

      const checks: Array<{ passed: boolean; score: number }> = [];
      for (const poseKey of selectedPoses) {
        const sc = poseScores.get(poseKey);
        checks.push({
          passed: sc !== undefined && sc >= minPoseConfPct,
          score: sc ?? 0,
        });
      }
      for (const exprKey of selectedExpressions) {
        checks.push({
          passed: exprTags.has(exprKey) && exprAppeal >= minExprAppeal,
          score: exprTags.has(exprKey) ? exprAppeal : 0,
        });
      }
      if (jawlineEnabled) {
        checks.push({
          passed: jawScore !== null && jawScore >= minJawlineScore,
          score: jawScore ?? 0,
        });
      }
      if (minFireScore > 0) {
        checks.push({ passed: fireScore >= minFireScore, score: fireScore });
      }
      if (vibeQuery.trim() && vibeRankById.has(frame.frame_id)) {
        const vm = vibeRankById.get(frame.frame_id)!;
        const vibePass =
          hasDiscreteSelections || strictness > 55
            ? vm.vibe_score >= minVibeVal
            : true;
        checks.push({ passed: vibePass, score: vm.vibe_score });
      }

      if (checks.length === 0) {
        const vm = vibeRankById.get(frame.frame_id);
        return { frame, passed: true, score: vm ? vm.vibe_score : fireScore };
      }

      const matched = checks.filter((c) => c.passed);
      const passed =
        matchMode === "AND"
          ? matched.length === checks.length
          : matched.length > 0;
      const avgFilter =
        matched.length > 0
          ? matched.reduce((acc, c) => acc + c.score, 0) / matched.length
          : 0;
      return { frame, passed, score: (avgFilter * fireScore) / 100 };
    })
    .filter((entry) => entry.passed)
    .sort((a, b) => {
      if (!hasDiscreteSelections && vibeResult) {
        const ra = vibeRankById.get(a.frame.frame_id)?.rank ?? 9999;
        const rb = vibeRankById.get(b.frame.frame_id)?.rank ?? 9999;
        return ra - rb;
      }
      return b.score - a.score;
    })
    .map((entry) => entry.frame);

  // Unified catalog across all tabs for Search + "Recommended for ur video"
  const jawHighCount = keptFrames.filter(
    (f) => (f.face_analysis?.main_face?.jawline?.jawline_score ?? 0) >= 60,
  ).length;

  const allSearchableChips: SearchableChip[] = [
    ...POSE_FILTER_OPTIONS.map((o) => ({
      kind: "pose" as const,
      key: o.key,
      label: o.label,
      category: "Basic Poses",
      count: framesResult.pose_tag_counts[o.key] ?? 0,
    })),
    ...GESTURE_FILTER_OPTIONS.map((o) => ({
      kind: "pose" as const,
      key: o.key,
      label: o.label,
      category: "Hands",
      count: framesResult.gesture_tag_counts[o.key] ?? 0,
    })),
    ...GYM_FIT_FILTER_OPTIONS.map((o) => ({
      kind: "pose" as const,
      key: o.key,
      label: o.label,
      category: "Gym Fit 💪",
      count: framesResult.gym_fit_tag_counts[o.key] ?? 0,
    })),
    ...UPPER_BODY_FILTER_OPTIONS.map((o) => ({
      kind: "pose" as const,
      key: o.key,
      label: o.label,
      category: "Gym Fit 💪",
      count: framesResult.upper_body_tag_counts[o.key] ?? 0,
    })),
    ...poseLibraryCatalog.map((item) => ({
      kind: "pose" as const,
      key: item.id,
      label: item.display_label,
      category: "Trending",
      count: framesResult.pose_library_tag_counts[item.id] ?? 0,
      title: item.description,
    })),
    ...EXPRESSION_FILTER_OPTIONS.map((o) => ({
      kind: "expression" as const,
      key: o.key,
      label: o.label,
      category: "Expressions",
      count: expressionCounts[o.key] ?? 0,
    })),
    {
      kind: "jawline" as const,
      key: "jawline",
      label: "jaw check 😮‍💨 (angle & lighting)",
      category: "Jawline",
      count: jawHighCount,
    },
  ];

  // Top detected signals in this specific video
  const recommendedChips = [...allSearchableChips]
    .filter((chip) => chip.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 8);

  const searchLower = filterSearch.trim().toLowerCase();
  const searchMatches = searchLower
    ? allSearchableChips.filter(
        (c) =>
          c.label.toLowerCase().includes(searchLower) ||
          c.key.toLowerCase().includes(searchLower) ||
          c.category.toLowerCase().includes(searchLower),
      )
    : [];

  const isChipActive = (chip: SearchableChip): boolean => {
    if (chip.kind === "pose") return selectedPoses.includes(chip.key);
    if (chip.kind === "expression")
      return selectedExpressions.includes(chip.key);
    return jawlineEnabled;
  };

  const toggleChip = (chip: SearchableChip) => {
    if (chip.kind === "pose") onTogglePose(chip.key);
    else if (chip.kind === "expression") onToggleExpression(chip.key);
    else onToggleJawline();
  };

  const tabCount = (tab: FilterCategoryTab): number => {
    switch (tab) {
      case "basic_poses":
        return POSE_FILTER_OPTIONS.filter((o) => selectedPoses.includes(o.key))
          .length;
      case "hands":
        return GESTURE_FILTER_OPTIONS.filter((o) =>
          selectedPoses.includes(o.key),
        ).length;
      case "gym_fit":
        return [...GYM_FIT_FILTER_OPTIONS, ...UPPER_BODY_FILTER_OPTIONS].filter(
          (o) => selectedPoses.includes(o.key),
        ).length;
      case "trending":
        return poseLibraryCatalog.filter((i) => selectedPoses.includes(i.id))
          .length;
      case "expressions":
        return selectedExpressions.length;
      case "jawline":
        return jawlineEnabled ? 1 : 0;
      case "custom_vibe":
        return vibeQuery.trim().length > 0 ? 1 : 0;
    }
  };

  const hasAnyFilter = hasDiscreteSelections || vibeQuery.trim().length > 0;
  const strictnessLabel =
    strictness < 35 ? "chill 😌" : strictness > 70 ? "picky 💎" : "balanced ✨";

  return (
    <div className="filter-workspace screen-enter">
      {/* Edge Case / Video Diagnostics Banner */}
      {edgeNotices.length > 0 && (
        <section
          className="glass-card filter-panel-card"
          aria-label="Clip notices"
        >
          {warnNotices.length > 0 && (
            <div className="conflict-card">
              <strong>👀 quick clip check:</strong>
              {warnNotices.map((n) => (
                <span key={n.code}>• {n.message}</span>
              ))}
              <div className="dock-row" style={{ marginTop: 4 }}>
                {hasNoPeopleNotice && onUploadAnother && (
                  <button
                    type="button"
                    className="btn-glow"
                    onClick={onUploadAnother}
                  >
                    upload a clip w/ u in it 🎬
                  </button>
                )}
                {keptFrames.length === 0 && onRetryLowFps && (
                  <button
                    type="button"
                    className="btn-glass"
                    onClick={onRetryLowFps}
                  >
                    retry @ 2 fps ⚡
                  </button>
                )}
              </div>
            </div>
          )}

          {infoNotices.length > 0 && (
            <div className="sticker-row">
              {infoNotices.map((n) => (
                <span
                  key={n.code}
                  className="sticker-badge sticker-badge--warm"
                >
                  {n.message}
                </span>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Live Count Header Strip */}
      <section className="glass-card stats-strip">
        <div>
          <div className="sticker-row">
            <span
              className="sticker-badge sticker-badge--mint live-count-pill"
              aria-live="polite"
            >
              🎯 {previewFrames.length} / {keptFrames.length} matching frames
            </span>
            <span className="sticker-badge sticker-badge--warm">
              ⚡ all analysis cached
            </span>
          </div>
          <p className="screen-subtitle" style={{ marginTop: 6 }}>
            Tap presets, search tags, or stack filters — updates live with zero
            re-processing.
          </p>
        </div>

        {hasAnyFilter && (
          <button type="button" className="btn-glass" onClick={onResetAll}>
            reset all
          </button>
        )}
      </section>

      {/* One-Tap Presets Row */}
      <section
        className="glass-card filter-panel-card"
        aria-label="One-tap vibe presets"
      >
        <div className="dock-row" style={{ justifyContent: "space-between" }}>
          <strong
            style={{ fontFamily: "var(--font-display)", fontSize: "0.95rem" }}
          >
            ✨ one-tap presets
          </strong>
          <span className="file-selected-size">tap to auto-fill filters</span>
        </div>
        <div className="category-tabs-scroll">
          {ALBUM_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              title={preset.vibeNote}
              className={`preset-pill ${activePresetId === preset.id ? "preset-pill--active" : ""}`}
              onClick={() => onApplyPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </section>

      {/* Recommended for ur video Row */}
      {recommendedChips.length > 0 && (
        <section
          className="glass-card filter-panel-card"
          aria-label="Recommended for your video"
        >
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong
              style={{ fontFamily: "var(--font-display)", fontSize: "0.95rem" }}
            >
              🔮 recommended for ur video
            </strong>
            <span className="file-selected-size">top detected signals</span>
          </div>
          <div className="filter-pills-wrap">
            {recommendedChips.map((chip) => {
              const active = isChipActive(chip);
              return (
                <button
                  key={`rec-${chip.kind}-${chip.key}`}
                  type="button"
                  aria-pressed={active}
                  className={`filter-pill ${active ? "filter-pill--active" : ""}`}
                  onClick={() => toggleChip(chip)}
                >
                  <span>{chip.label}</span>
                  <span className="filter-pill-count">{chip.count}</span>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {/* Search Bar for Filters */}
      <div className="search-bar-box">
        <Search size={16} className="search-bar-icon" aria-hidden="true" />
        <input
          type="search"
          className="search-bar-input"
          value={filterSearch}
          onChange={(e) => setFilterSearch(e.target.value)}
          placeholder="search filters… (mirror, smile, bicep, jawline, glasses)"
          aria-label="Search filters"
        />
        {filterSearch && (
          <button
            type="button"
            className="btn-glass"
            style={{ padding: "4px 8px" }}
            onClick={() => setFilterSearch("")}
            aria-label="Clear filter search"
          >
            <X size={13} />
          </button>
        )}
      </div>

      {/* Conditional Search Results OR 7 Tabbed Categories */}
      {searchLower ? (
        <section
          className="glass-card filter-panel-card"
          aria-label="Matching filter tags"
        >
          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <strong style={{ fontFamily: "var(--font-display)" }}>
              search results for &ldquo;{filterSearch.trim()}&rdquo; (
              {searchMatches.length})
            </strong>
            <button
              type="button"
              className="btn-glass"
              onClick={() => setFilterSearch("")}
            >
              back to tabs
            </button>
          </div>
          {searchMatches.length === 0 ? (
            <span className="screen-subtitle">
              no tag matches that — try Custom Vibe below to search with plain
              words ✨
            </span>
          ) : (
            <div className="filter-pills-wrap">
              {searchMatches.map((chip) => {
                const active = isChipActive(chip);
                return (
                  <button
                    key={`srch-${chip.kind}-${chip.key}`}
                    type="button"
                    title={chip.title || chip.category}
                    aria-pressed={active}
                    className={`filter-pill ${active ? "filter-pill--active" : ""}`}
                    onClick={() => toggleChip(chip)}
                  >
                    <span>{chip.label}</span>
                    <span className="filter-pill-count">{chip.count}</span>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      ) : (
        <>
          <nav
            className="category-tabs-scroll"
            role="tablist"
            aria-label="Filter categories"
          >
            {TAB_DEFS.map((tab) => {
              const cnt = tabCount(tab.id);
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === tab.id}
                  className={`cat-tab ${activeTab === tab.id ? "cat-tab--active" : ""}`}
                  onClick={() => setActiveTab(tab.id)}
                >
                  <span>{tab.label}</span>
                  {cnt > 0 && <span className="cat-count-dot">{cnt}</span>}
                </button>
              );
            })}
          </nav>

          <section className="glass-card filter-panel-card" role="tabpanel">
            {activeTab === "basic_poses" && (
              <>
                <span className="screen-subtitle">
                  Multi-select body angles &amp; stances you want in the album.
                </span>
                <div className="filter-pills-wrap">
                  <button
                    type="button"
                    className={`filter-pill ${
                      tabCount("basic_poses") === 0 ? "filter-pill--active" : ""
                    }`}
                    onClick={() =>
                      onClearPoseKeys(POSE_FILTER_OPTIONS.map((o) => o.key))
                    }
                  >
                    all angles ({keptFrames.length})
                  </button>
                  {POSE_FILTER_OPTIONS.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      aria-pressed={selectedPoses.includes(opt.key)}
                      className={`filter-pill ${
                        selectedPoses.includes(opt.key)
                          ? "filter-pill--active"
                          : ""
                      }`}
                      onClick={() => onTogglePose(opt.key)}
                    >
                      <span>{opt.label}</span>
                      <span className="filter-pill-count">
                        {framesResult.pose_tag_counts[opt.key] ?? 0}
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}

            {activeTab === "hands" && (
              <>
                <span className="screen-subtitle">
                  Hand gestures &amp; effortless candid hand placements.
                </span>
                <div className="filter-pills-wrap">
                  <button
                    type="button"
                    className={`filter-pill ${tabCount("hands") === 0 ? "filter-pill--active" : ""}`}
                    onClick={() =>
                      onClearPoseKeys(GESTURE_FILTER_OPTIONS.map((o) => o.key))
                    }
                  >
                    all hand gestures ({keptFrames.length})
                  </button>
                  {GESTURE_FILTER_OPTIONS.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      aria-pressed={selectedPoses.includes(opt.key)}
                      className={`filter-pill ${
                        selectedPoses.includes(opt.key)
                          ? "filter-pill--active"
                          : ""
                      }`}
                      onClick={() => onTogglePose(opt.key)}
                    >
                      <span>{opt.label}</span>
                      <span className="filter-pill-count">
                        {framesResult.gesture_tag_counts[opt.key] ?? 0}
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}

            {activeTab === "gym_fit" && (
              <>
                <span className="screen-subtitle">
                  Angles &amp; side-lighting that show off your hard work —
                  body-positive always 💪
                </span>
                <div className="setting-label">Physique Poses</div>
                <div className="filter-pills-wrap">
                  {GYM_FIT_FILTER_OPTIONS.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      aria-pressed={selectedPoses.includes(opt.key)}
                      className={`filter-pill ${
                        selectedPoses.includes(opt.key)
                          ? "filter-pill--active"
                          : ""
                      }`}
                      onClick={() => onTogglePose(opt.key)}
                    >
                      <span>{opt.label}</span>
                      <span className="filter-pill-count">
                        {framesResult.gym_fit_tag_counts[opt.key] ?? 0}
                      </span>
                    </button>
                  ))}
                </div>

                <div className="setting-label">
                  Upper-Body Lighting &amp; Definition
                </div>
                <div className="filter-pills-wrap">
                  {UPPER_BODY_FILTER_OPTIONS.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      aria-pressed={selectedPoses.includes(opt.key)}
                      className={`filter-pill ${
                        selectedPoses.includes(opt.key)
                          ? "filter-pill--active"
                          : ""
                      }`}
                      onClick={() => onTogglePose(opt.key)}
                    >
                      <span>{opt.label}</span>
                      <span className="filter-pill-count">
                        {framesResult.upper_body_tag_counts[opt.key] ?? 0}
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}

            {activeTab === "trending" && (
              <>
                <span className="screen-subtitle">
                  Trending TikTok / IG pose catalog powered by{" "}
                  <code>pose_library.json</code>.
                </span>
                <div className="filter-pills-wrap">
                  <button
                    type="button"
                    className={`filter-pill ${
                      tabCount("trending") === 0 ? "filter-pill--active" : ""
                    }`}
                    onClick={() =>
                      onClearPoseKeys(poseLibraryCatalog.map((i) => i.id))
                    }
                  >
                    all trending poses ({keptFrames.length})
                  </button>
                  {poseLibraryCatalog.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      title={item.description}
                      aria-pressed={selectedPoses.includes(item.id)}
                      className={`filter-pill ${
                        selectedPoses.includes(item.id)
                          ? "filter-pill--active"
                          : ""
                      }`}
                      onClick={() => onTogglePose(item.id)}
                    >
                      <span>{item.display_label}</span>
                      <span className="filter-pill-count">
                        {framesResult.pose_library_tag_counts[item.id] ?? 0}
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}

            {activeTab === "expressions" && (
              <>
                <span className="screen-subtitle">
                  Pick the mood — genuine laughs, soft smiles, smirk, or
                  locked-in model face.
                </span>
                <div className="filter-pills-wrap">
                  <button
                    type="button"
                    className={`filter-pill ${
                      selectedExpressions.length === 0
                        ? "filter-pill--active"
                        : ""
                    }`}
                    onClick={onClearExpressions}
                  >
                    all expressions ({keptFrames.length})
                  </button>
                  {EXPRESSION_FILTER_OPTIONS.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      aria-pressed={selectedExpressions.includes(opt.key)}
                      className={`filter-pill ${
                        selectedExpressions.includes(opt.key)
                          ? "filter-pill--active"
                          : ""
                      }`}
                      onClick={() => onToggleExpression(opt.key)}
                    >
                      <span>{opt.label}</span>
                      <span className="filter-pill-count">
                        {expressionCounts[opt.key] ?? 0}
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}

            {activeTab === "jawline" && (
              <>
                <div
                  className="dock-row"
                  style={{ justifyContent: "space-between" }}
                >
                  <button
                    type="button"
                    aria-pressed={jawlineEnabled}
                    className={`filter-pill ${jawlineEnabled ? "filter-pill--active" : ""}`}
                    onClick={onToggleJawline}
                  >
                    😮‍💨 jaw check filter: {jawlineEnabled ? "ON" : "OFF"}
                  </button>
                  {jawlineEnabled && (
                    <span className="sticker-badge sticker-badge--amber">
                      {previewFrames.length} frames ≥ {minJawlineScore}
                    </span>
                  )}
                </div>
                <span className="screen-subtitle">
                  Shows which frames catch the sharpest jaw angle &amp;
                  side-shadow lighting — strictly measuring camera angle and
                  lighting, never worth.
                </span>
                {jawlineEnabled && (
                  <div className="slider-field">
                    <span className="setting-label">Min Jaw Score</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={minJawlineScore}
                      onChange={(e) =>
                        onChangeMinJawline(Number(e.target.value))
                      }
                      className="range-slider"
                    />
                    <span className="range-val">{minJawlineScore}/100</span>
                  </div>
                )}
              </>
            )}

            {activeTab === "custom_vibe" && (
              <>
                <span className="screen-subtitle">
                  Type literally any aesthetic — CLIP + our vibe translator
                  match frames semantically.
                </span>
                <form
                  className="vibe-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    onRunVibeSearch(vibeQuery);
                  }}
                >
                  <input
                    type="text"
                    className="vibe-input"
                    value={vibeQuery}
                    onChange={(e) => onChangeVibeQuery(e.target.value)}
                    placeholder="tell us ur vibe… (e.g. main character energy, clean boy vibes)"
                    aria-label="Tell us your vibe"
                  />
                  <button
                    type="submit"
                    className="btn-glass"
                    disabled={vibeSearching || !vibeQuery.trim()}
                  >
                    <Sparkles size={14} />
                    {vibeSearching ? "vibing..." : "preview vibe"}
                  </button>
                </form>

                <div className="filter-pills-wrap">
                  {TRENDING_VIBE_CHIPS.map((chip) => (
                    <button
                      key={chip}
                      type="button"
                      className={`filter-pill ${vibeQuery === chip ? "filter-pill--active" : ""}`}
                      onClick={() => onRunVibeSearch(chip)}
                    >
                      {chip}
                    </button>
                  ))}
                </div>

                {vibeResult && (
                  <div
                    className="glass-subcard"
                    style={{ padding: "10px 12px", fontSize: "0.8rem" }}
                  >
                    <strong>✨ {vibeResult.translation.summary}</strong>
                  </div>
                )}

                <div
                  style={{
                    borderTop: "1px solid var(--border-glass)",
                    paddingTop: 10,
                  }}
                >
                  <button
                    type="button"
                    className="btn-glass"
                    onClick={() => setShowWeightsTuner((prev) => !prev)}
                  >
                    <SlidersHorizontal size={14} />
                    {showWeightsTuner
                      ? "hide fire score weights"
                      : "tune fire score weights 🔥"}
                  </button>

                  {showWeightsTuner && (
                    <div
                      style={{
                        marginTop: 12,
                        display: "flex",
                        flexDirection: "column",
                        gap: 10,
                      }}
                    >
                      <label
                        className="filter-pill"
                        style={{ width: "fit-content" }}
                      >
                        <input
                          type="checkbox"
                          checked={fireWeights.include_jawline}
                          onChange={(e) =>
                            onChangeFireWeights({
                              ...fireWeights,
                              include_jawline: e.target.checked,
                            })
                          }
                        />
                        <span>include jawline in Fire Score</span>
                      </label>

                      <div className="weights-grid">
                        {WEIGHT_FIELDS.map(({ key, label }) => (
                          <div key={key} className="weight-row">
                            <span>{label}</span>
                            <input
                              type="range"
                              min={0}
                              max={50}
                              step={2}
                              value={Math.round(fireWeights[key] * 100)}
                              onChange={(e) =>
                                onChangeFireWeights({
                                  ...fireWeights,
                                  [key]: Number(e.target.value) / 100,
                                })
                              }
                              className="range-slider"
                            />
                            <span className="range-val">
                              {Math.round(fireWeights[key] * 100)}%
                            </span>
                          </div>
                        ))}
                      </div>

                      <div className="dock-row">
                        <button
                          type="button"
                          className="btn-glass"
                          disabled={rescoring}
                          onClick={() => onApplyFireWeights(fireWeights)}
                        >
                          {rescoring ? "re-scoring..." : "apply weights"}
                        </button>
                        <button
                          type="button"
                          className="btn-glass"
                          disabled={rescoring}
                          onClick={() =>
                            onApplyFireWeights(DEFAULT_FIRE_WEIGHTS)
                          }
                        >
                          reset defaults
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </>
            )}
          </section>
        </>
      )}

      {/* Unified Album Builder Dock */}
      <section
        className="glass-card album-dock"
        aria-label="Build album controls"
      >
        {hasAnyFilter && (
          <div className="filter-pills-wrap">
            {selectedPoses.map((key) => (
              <button
                key={`pose-${key}`}
                type="button"
                className="sticker-badge sticker-badge--warm"
                onClick={() => onTogglePose(key)}
              >
                {key.replace(/_/g, " ")} <X size={12} />
              </button>
            ))}
            {selectedExpressions.map((expr) => (
              <button
                key={`expr-${expr}`}
                type="button"
                className="sticker-badge sticker-badge--pink"
                onClick={() => onToggleExpression(expr)}
              >
                {expr} <X size={12} />
              </button>
            ))}
            {jawlineEnabled && (
              <button
                type="button"
                className="sticker-badge sticker-badge--amber"
                onClick={onToggleJawline}
              >
                jawline ≥ {minJawlineScore} <X size={12} />
              </button>
            )}
            {minFireScore > 0 && (
              <button
                type="button"
                className="sticker-badge sticker-badge--amber"
                onClick={() => onChangeMinFire(0)}
              >
                fire ≥ {minFireScore} <X size={12} />
              </button>
            )}
            {vibeQuery.trim().length > 0 && (
              <button
                type="button"
                className="sticker-badge sticker-badge--mint"
                onClick={() => onChangeVibeQuery("")}
              >
                vibe: {vibeQuery.trim()} <X size={12} />
              </button>
            )}
          </div>
        )}

        {/* Strictness Slider */}
        <div className="slider-field">
          <span className="setting-label">Strictness · {strictnessLabel}</span>
          <input
            type="range"
            min={0}
            max={100}
            step={5}
            value={strictness}
            aria-label="Filter strictness slider"
            onChange={(e) => onChangeStrictness(Number(e.target.value))}
            className="range-slider"
          />
          <span className="range-val">{strictness}%</span>
        </div>

        <div className="dock-controls">
          <div className="dock-row">
            <div className="mode-toggle" role="group" aria-label="Match logic">
              <button
                type="button"
                className={`mode-btn ${matchMode === "AND" ? "mode-btn--active" : ""}`}
                onClick={() => onChangeMatchMode("AND")}
              >
                ALL (AND)
              </button>
              <button
                type="button"
                className={`mode-btn ${matchMode === "OR" ? "mode-btn--active" : ""}`}
                onClick={() => onChangeMatchMode("OR")}
              >
                ANY (OR)
              </button>
            </div>

            <select
              aria-label="Album frame cap"
              className="cap-select"
              value={albumLimit}
              onChange={(e) => onChangeLimit(Number(e.target.value))}
            >
              <option value={20}>Top 20</option>
              <option value={30}>Top 30</option>
              <option value={40}>Top 40</option>
              <option value={50}>Top 50</option>
            </select>

            <label className="filter-pill" style={{ padding: "5px 10px" }}>
              <input
                type="checkbox"
                checked={enforceDiversity}
                onChange={(e) => onChangeDiversity(e.target.checked)}
              />
              <span>diverse shots</span>
            </label>

            <label className="filter-pill" style={{ padding: "5px 10px" }}>
              <span>min 🔥 {minFireScore > 0 ? minFireScore : "off"}</span>
              <input
                type="range"
                min={0}
                max={95}
                step={5}
                value={minFireScore}
                onChange={(e) => onChangeMinFire(Number(e.target.value))}
                style={{ width: 64 }}
                className="range-slider"
              />
            </label>
          </div>

          <button
            type="button"
            className="btn-glow"
            disabled={buildingAlbum}
            onClick={onBuildAlbum}
          >
            <Sparkles size={16} />
            {buildingAlbum
              ? "building ur album..."
              : hasBuiltAlbum
                ? `regenerate (${previewFrames.length} matches) ⚡`
                : `build my album (${previewFrames.length} matches) ✨`}
          </button>
        </div>

        {albumError && <div className="error-banner">{albumError}</div>}
      </section>

      {/* Live Preview Grid */}
      <section
        className="glass-card filter-panel-card"
        aria-label="Live matching preview"
      >
        <div className="dock-row" style={{ justifyContent: "space-between" }}>
          <strong style={{ fontFamily: "var(--font-display)" }}>
            live preview · {previewFrames.length} matching frames
          </strong>
          <span className="file-selected-size">tap any frame to inspect</span>
        </div>

        {keptFrames.length === 0 ? (
          <div className="empty-album-card">
            <p style={{ margin: 0, fontWeight: 600 }}>
              {hasNoPeopleNotice
                ? "bestie this video is giving blank wall 👀 try one with u in it!"
                : "zero crisp frames survived strict lighting/blur checks 😅"}
            </p>
            <span className="screen-subtitle">
              {fallbackRawFrames.length > 0
                ? "we salvaged the sharpest raw frames below so u can still inspect them, or try a fresh clip:"
                : "try uploading a brighter/steadier clip or dropping to 2 fps:"}
            </span>
            <div className="dock-row" style={{ justifyContent: "center" }}>
              {onRetryLowFps && (
                <button
                  type="button"
                  className="btn-glass"
                  onClick={onRetryLowFps}
                >
                  retry @ 2 fps ⚡
                </button>
              )}
              {onUploadAnother && (
                <button
                  type="button"
                  className="btn-glow"
                  onClick={onUploadAnother}
                >
                  upload another clip 🎬
                </button>
              )}
            </div>
            {fallbackRawFrames.length > 0 && (
              <div
                className="frames-grid"
                style={{ width: "100%", marginTop: 10 }}
              >
                {fallbackRawFrames.map((frame) => (
                  <button
                    key={`fallback-${frame.frame_id}`}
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
                      <span className="frame-score-sticker">
                        raw {Math.round(frame.quality_score)}
                      </span>
                    </div>
                    <div className="frame-card-body">
                      <div className="frame-card-meta">
                        <span>{frame.timestamp_seconds.toFixed(2)}s</span>
                        <span>{frame.discard_reason || "low light/blur"}</span>
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : previewFrames.length === 0 ? (
          <div className="empty-album-card">
            <p style={{ margin: 0, fontWeight: 600 }}>
              none of the frames hit every filter at once 😅
            </p>
            <span className="screen-subtitle">
              try sliding Strictness left, switching to ANY (OR) mode, or
              lowering a threshold!
            </span>
          </div>
        ) : (
          <div className="frames-grid">
            {previewFrames.slice(0, 8).map((frame) => {
              const tags = [
                ...(frame.pose_tags?.tag_labels ?? []),
                ...(frame.hand_gestures?.gesture_labels ?? []),
                ...(frame.gym_fit_poses?.tag_labels ?? []),
                ...(frame.pose_library?.match_labels ?? []),
              ];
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
                </button>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
