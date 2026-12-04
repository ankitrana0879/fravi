import { useEffect, useRef, useState } from "react";
import {
  AuthRequiredError,
  CreditGateError,
  DEFAULT_FIRE_WEIGHTS,
  cancelExtraction,
  createAlbum,
  deleteMyAccount,
  fetchAccountMe,
  fetchExtractionProgress,
  fetchJobFrames,
  fetchPoseLibrary,
  getExtractionStreamUrl,
  loadDemoExperience,
  purgeAllUserData,
  rescoreJobFrames,
  resolveApiUrl,
  searchFramesByVibe,
  setAuthToken,
  startExtraction,
  uploadVideo,
  type AlbumMatchMode,
  type AlbumPreset,
  type AlbumResponse,
  type AuthUser,
  type ExtractionProgressResponse,
  type FireScoreWeights,
  type FrameMetadata,
  type JobFramesResponse,
  type PoseLibraryCatalogItem,
  type UploadResponse,
  type VibeSearchResponse,
} from "./api/client";
import { AccountModal } from "./components/AccountModal";
import { AlbumViewScreen } from "./components/AlbumViewScreen";
import { AuthModal } from "./components/AuthModal";
import { FilterSelectScreen } from "./components/FilterSelectScreen";
import { FrameModal } from "./components/FrameModal";
import { Header } from "./components/Header";
import { OutOfCreditsModal } from "./components/OutOfCreditsModal";
import { PricingModal } from "./components/PricingModal";
import { PrivacyScreen } from "./components/PrivacyScreen";
import { UploadScreen } from "./components/UploadScreen";
import {
  SIMPLE_VIBE_OPTIONS,
  VibePickScreen,
  type SimpleVibeOption,
} from "./components/VibePickScreen";

type Screen = "upload" | "vibe" | "album" | "privacy" | "more_options";

function hasDevQueryFlag(): boolean {
  try {
    return new URLSearchParams(window.location.search).get("dev") === "1";
  } catch {
    return false;
  }
}

export function App() {
  const abortRef = useRef<AbortController | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);
  const pendingAutoOpenRef = useRef<boolean>(false);

  const [screen, setScreen] = useState<Screen>("upload");
  const [isAdvanced, setIsAdvanced] = useState<boolean>(hasDevQueryFlag);

  // Account, credits & billing modal state
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [credits, setCredits] = useState<number>(1);
  const [devUnlimited, setDevUnlimited] = useState<boolean>(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalReason, setAuthModalReason] = useState<string | null>(null);
  const [outOfCreditsOpen, setOutOfCreditsOpen] = useState(false);
  const [pricingOpen, setPricingOpen] = useState(false);
  const [pricingSuccessCredits, setPricingSuccessCredits] = useState<number | null>(null);
  const [accountModalOpen, setAccountModalOpen] = useState(false);
  const pendingFileAfterAuthRef = useRef<File | null>(null);

  const refreshAccount = async () => {
    try {
      const me = await fetchAccountMe();
      setAuthUser(me.user);
      setCredits(me.credits);
      setDevUnlimited(me.dev_unlimited);
    } catch {
      // Graceful degradation if auth/billing backend is unreachable
    }
  };

  useEffect(() => {
    void refreshAccount();
  }, []);

  const [poseLibraryCatalog, setPoseLibraryCatalog] = useState<PoseLibraryCatalogItem[]>([]);
  const [ageGateAccepted, setAgeGateAccepted] = useState<boolean>(true);
  const [purging, setPurging] = useState(false);
  const [purgeFeedback, setPurgeFeedback] = useState<string | null>(null);
  const [loadingDemo, setLoadingDemo] = useState(false);

  // Upload & Processing state
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);
  const [extractionProgress, setExtractionProgress] =
    useState<ExtractionProgressResponse | null>(null);
  const [liveFrames, setLiveFrames] = useState<FrameMetadata[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [framesResult, setFramesResult] = useState<JobFramesResponse | null>(null);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = (msg: string) => {
    setToastMessage(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => setToastMessage(null), 2200);
  };

  // Simple Vibe Selection state (Screen 2)
  const [selectedVibeId, setSelectedVibeId] = useState<string>("best");
  const [queuedAutoOpen, setQueuedAutoOpen] = useState<boolean>(false);

  // Underlying filter state (used by Vibe cards & Advanced "More options")
  const [selectedPoses, setSelectedPoses] = useState<string[]>([]);
  const [selectedExpressions, setSelectedExpressions] = useState<string[]>([]);
  const [jawlineEnabled, setJawlineEnabled] = useState(false);
  const [minJawlineScore, setMinJawlineScore] = useState<number>(0);
  const [minFireScore, setMinFireScore] = useState<number>(0);
  const [vibeQuery, setVibeQuery] = useState("");
  const [userTypedText, setUserTypedText] = useState(false);
  const [ignoredRuleIds, setIgnoredRuleIds] = useState<string[]>([]);
  const [vibeSearching, setVibeSearching] = useState(false);
  const [vibeResult, setVibeResult] = useState<VibeSearchResponse | null>(null);
  const [fireWeights, setFireWeights] = useState<FireScoreWeights>(DEFAULT_FIRE_WEIGHTS);
  const [rescoring, setRescoring] = useState(false);
  const [albumMatchModeState, setAlbumMatchModeState] = useState<{
    mode: AlbumMatchMode;
    strictness: number;
    presetId: string | null;
  }>({ mode: "OR", strictness: 45, presetId: null });
  const matchMode = albumMatchModeState.mode;
  const strictness = albumMatchModeState.strictness;
  const activePresetId = albumMatchModeState.presetId;

  const [albumLimit, setAlbumLimit] = useState<number>(30);
  const [enforceDiversity, setEnforceDiversity] = useState<boolean>(true);
  const [buildingAlbum, setBuildingAlbum] = useState(false);
  const [albumResult, setAlbumResult] = useState<AlbumResponse | null>(null);
  const [albumError, setAlbumError] = useState<string | null>(null);
  const [inspectedFrame, setInspectedFrame] = useState<FrameMetadata | null>(null);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (eventSourceRef.current !== null) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
  };

  useEffect(() => {
    let active = true;
    void fetchPoseLibrary()
      .then((items) => {
        if (active) setPoseLibraryCatalog(items);
      })
      .catch(() => {
        // Non-blocking fallback
      });
    return () => {
      active = false;
      stopPolling();
    };
  }, []);

  const resetFiltersToBest = () => {
    setSelectedVibeId("best");
    setSelectedPoses([]);
    setSelectedExpressions([]);
    setJawlineEnabled(false);
    setMinJawlineScore(0);
    setMinFireScore(0);
    setVibeQuery("");
    setVibeResult(null);
    setAlbumMatchModeState({ mode: "OR", strictness: 45, presetId: null });
    setAlbumError(null);
  };

  const resetAllWorkflow = () => {
    stopPolling();
    abortRef.current?.abort();
    pendingAutoOpenRef.current = false;
    setQueuedAutoOpen(false);
    setIsUploading(false);
    setIsProcessing(false);
    setUploadProgress(0);
    setUploadError(null);
    setUploadResult(null);
    setExtractionProgress(null);
    setLiveFrames([]);
    setFramesResult(null);
    setAlbumResult(null);
    resetFiltersToBest();
    setScreen("upload");
  };

  const applySimpleVibe = (vibe: SimpleVibeOption) => {
    setSelectedVibeId(vibe.id);
    setSelectedPoses(vibe.poses);
    setSelectedExpressions(vibe.expressions);
    setJawlineEnabled(vibe.jawlineEnabled);
    setMinJawlineScore(vibe.minJawlineScore);
    setMinFireScore(0);
    setVibeQuery(vibe.customText);
    setUserTypedText(false);
    setIgnoredRuleIds([]);
    setAlbumMatchModeState({ mode: "OR", strictness: 45, presetId: null });
  };

  const buildAlbumForJob = async (
    jobId: string,
    override?: {
      poses?: string[];
      expressions?: string[];
      minJawline?: number | null;
      customText?: string | null;
      ignoredRuleIds?: string[];
    }
  ) => {
    setBuildingAlbum(true);
    setAlbumError(null);
    try {
      const poses = override?.poses ?? selectedPoses;
      const expressions = override?.expressions ?? selectedExpressions;
      const minJaw =
        override?.minJawline !== undefined
          ? override.minJawline
          : jawlineEnabled
            ? Math.max(1, minJawlineScore)
            : null;
      const customText =
        override?.customText !== undefined ? override.customText : vibeQuery.trim() || null;
      const nextIgnoredRuleIds = override?.ignoredRuleIds ?? ignoredRuleIds;

      const payload = {
        poses,
        expressions,
        min_jawline_score: minJaw,
        min_fire_score: minFireScore > 0 ? minFireScore : null,
        custom_text: customText,
        match_mode: matchMode,
        limit: albumLimit,
        enforce_diversity: enforceDiversity,
        strictness,
        use_llm: true,
        ignored_rule_ids: nextIgnoredRuleIds,
      };
      // Never reuse a cached/previous album when text or cards change: always query fresh
      const res = await createAlbum({ job_id: jobId, ...payload });
      setAlbumResult(res);
      setScreen("album");
    } catch (err) {
      if (err instanceof AuthRequiredError) {
        setAuthModalReason("sign in to view and customize ur album.");
        setAuthModalOpen(true);
        return;
      }
      setAlbumError(err instanceof Error ? err.message : "Could not load your photos.");
    } finally {
      setBuildingAlbum(false);
    }
  };

  const handleJobCompleted = async (jobId: string) => {
    stopPolling();
    try {
      const frames = await fetchJobFrames(jobId);
      setFramesResult(frames);
      if (frames.fire_weights) setFireWeights(frames.fire_weights);
      setIsProcessing(false);
      void refreshAccount();
      if (pendingAutoOpenRef.current) {
        pendingAutoOpenRef.current = false;
        setQueuedAutoOpen(false);
        await buildAlbumForJob(jobId);
      }
    } catch (err) {
      setIsProcessing(false);
      void refreshAccount();
      setAlbumError(err instanceof Error ? err.message : "Could not load your photos.");
    }
  };

  const beginExtractionPollingFallback = (jobId: string) => {
    if (pollTimerRef.current !== null) return;
    const pollOnce = async () => {
      try {
        const state = await fetchExtractionProgress(jobId);
        setExtractionProgress(state);
        if (state.status === "completed") {
          await handleJobCompleted(jobId);
        } else if (state.status === "failed" || state.status === "cancelled") {
          stopPolling();
          setIsProcessing(false);
        }
      } catch {
        // Keep polling briefly on transient network hiccup
      }
    };
    void pollOnce();
    pollTimerRef.current = window.setInterval(() => {
      void pollOnce();
    }, 650);
  };

  const beginExtractionStream = (jobId: string) => {
    stopPolling();
    if (typeof EventSource === "undefined") {
      beginExtractionPollingFallback(jobId);
      return;
    }

    const es = new EventSource(getExtractionStreamUrl(jobId));
    eventSourceRef.current = es;

    es.addEventListener("progress", (ev: MessageEvent) => {
      try {
        setExtractionProgress(JSON.parse(ev.data) as ExtractionProgressResponse);
      } catch {
        // Ignore parse glitch
      }
    });

    es.addEventListener("batch", (ev: MessageEvent) => {
      try {
        const payload = JSON.parse(ev.data) as { frames?: FrameMetadata[] };
        const incoming = payload.frames ?? [];
        if (incoming.length > 0) {
          setLiveFrames((prev) => {
            const byId = new Map(prev.map((f) => [f.frame_id, f]));
            for (const f of incoming) {
              byId.set(f.frame_id, {
                ...f,
                url: resolveApiUrl(f.url),
                thumbnail_url: f.thumbnail_url ? resolveApiUrl(f.thumbnail_url) : f.thumbnail_url,
              });
            }
            return Array.from(byId.values()).sort(
              (a, b) =>
                (b.fire_score_data?.fire_score ?? b.quality_score) -
                (a.fire_score_data?.fire_score ?? a.quality_score)
            );
          });
        }
      } catch {
        // Ignore parse glitch
      }
    });

    es.addEventListener("complete", (ev: MessageEvent) => {
      try {
        setExtractionProgress(JSON.parse(ev.data) as ExtractionProgressResponse);
      } catch {
        // Ignore
      }
      void handleJobCompleted(jobId);
    });

    es.addEventListener("cancelled", (ev: MessageEvent) => {
      try {
        setExtractionProgress(JSON.parse(ev.data) as ExtractionProgressResponse);
      } catch {
        // Ignore
      }
      stopPolling();
      setIsProcessing(false);
    });

    es.addEventListener("error", (ev: Event) => {
      const msgEv = ev as MessageEvent;
      if (msgEv.data) {
        try {
          setExtractionProgress(JSON.parse(msgEv.data) as ExtractionProgressResponse);
          stopPolling();
          setIsProcessing(false);
          return;
        } catch {
          // Fall through to polling
        }
      }
      es.close();
      eventSourceRef.current = null;
      beginExtractionPollingFallback(jobId);
    });
  };

  const handlePickAndUpload = async (file: File) => {
    setUploadError(null);
    setUploadProgress(0);
    setIsUploading(true);
    setLiveFrames([]);
    setFramesResult(null);
    setAlbumResult(null);
    resetFiltersToBest();
    pendingAutoOpenRef.current = false;
    setQueuedAutoOpen(false);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const result = await uploadVideo(file, (pct) => setUploadProgress(pct), controller.signal);
      setUploadResult(result);
      setIsUploading(false);
      setIsProcessing(true);
      setScreen("vibe");

      const initialProgress = await startExtraction(result.job_id, {
        sample_fps: 4,
        image_format: "png",
        include_keyframes: true,
      });
      setExtractionProgress(initialProgress);
      void refreshAccount();
      beginExtractionStream(result.job_id);
    } catch (err) {
      setIsUploading(false);
      setIsProcessing(false);
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (err instanceof CreditGateError) {
        if (err.code === "guest_limit_reached") {
          pendingFileAfterAuthRef.current = file;
          setAuthModalReason("make a free account to keep going.");
          setAuthModalOpen(true);
        } else {
          setOutOfCreditsOpen(true);
        }
        setScreen(albumResult ? "album" : "upload");
        return;
      }
      if (err instanceof AuthRequiredError) {
        pendingFileAfterAuthRef.current = file;
        setAuthModalReason("sign in to process more videos.");
        setAuthModalOpen(true);
        setScreen(albumResult ? "album" : "upload");
        return;
      }
      setUploadError(
        err instanceof Error
          ? err.message
          : "Couldn't upload that clip — please try another video."
      );
      setScreen("upload");
    } finally {
      abortRef.current = null;
    }
  };

  const handleCancelUploadOrJob = async () => {
    if (uploadResult && isProcessing) {
      try {
        await cancelExtraction(uploadResult.job_id);
        void refreshAccount();
      } catch {
        // Ignore cancel failure
      }
    }
    resetAllWorkflow();
  };

  const handleTryDemo = async () => {
    setLoadingDemo(true);
    setUploadError(null);
    stopPolling();
    abortRef.current?.abort();
    resetFiltersToBest();
    try {
      const demo = await loadDemoExperience();
      setUploadResult(demo.upload);
      setExtractionProgress(demo.progress);
      setFramesResult(demo.frames);
      setAlbumResult(demo.album);
      if (demo.frames.fire_weights) setFireWeights(demo.frames.fire_weights);
      setIsProcessing(false);
      setScreen("vibe");
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Couldn't load the sample video right now."
      );
    } finally {
      setLoadingDemo(false);
    }
  };

  const handleShowPhotos = () => {
    if (!uploadResult) return;
    if (isProcessing || !framesResult) {
      pendingAutoOpenRef.current = true;
      setQueuedAutoOpen(true);
      return;
    }
    // If Best of everything is selected and demo/cached album already matches best, open directly or regenerate
    void buildAlbumForJob(uploadResult.job_id);
  };

  const handleSkipVibe = () => {
    const best = SIMPLE_VIBE_OPTIONS[0];
    applySimpleVibe(best);
    if (!uploadResult) return;
    if (isProcessing || !framesResult) {
      pendingAutoOpenRef.current = true;
      setQueuedAutoOpen(true);
      return;
    }
    void buildAlbumForJob(uploadResult.job_id, {
      poses: [],
      expressions: [],
      minJawline: null,
      customText: null,
    });
  };

  const handleDeleteEverythingNow = async () => {
    setPurging(true);
    setPurgeFeedback(null);
    stopPolling();
    abortRef.current?.abort();
    try {
      const res = await purgeAllUserData();
      setPurgeFeedback(res.message);
      setUploadResult(null);
      setExtractionProgress(null);
      setFramesResult(null);
      setAlbumResult(null);
      resetFiltersToBest();
      setScreen("privacy");
    } catch (err) {
      setPurgeFeedback(err instanceof Error ? err.message : "Could not delete stored files.");
    } finally {
      setPurging(false);
    }
  };

  const handleApplyPreset = (preset: AlbumPreset) => {
    setSelectedPoses(preset.poses);
    setSelectedExpressions(preset.expressions);
    setJawlineEnabled(preset.jawlineEnabled);
    setMinJawlineScore(preset.minJawlineScore);
    setMinFireScore(preset.minFireScore);
    setVibeQuery(preset.customText);
    setAlbumMatchModeState({
      mode: preset.matchMode,
      strictness: preset.strictness,
      presetId: preset.id,
    });
  };

  const handleRunVibeSearch = async (text: string) => {
    const trimmed = text.trim();
    if (!uploadResult || !trimmed) return;
    setVibeQuery(trimmed);
    setVibeSearching(true);
    try {
      const res = await searchFramesByVibe(uploadResult.job_id, trimmed, 12);
      setVibeResult(res);
    } finally {
      setVibeSearching(false);
    }
  };

  const handleApplyFireWeights = async (nextWeights: FireScoreWeights) => {
    if (!uploadResult) return;
    setRescoring(true);
    try {
      const updated = await rescoreJobFrames(uploadResult.job_id, nextWeights);
      setFramesResult(updated);
      setFireWeights(updated.fire_weights);
    } finally {
      setRescoring(false);
    }
  };

  // Keep resolveApiUrl referenced cleanly
  void resolveApiUrl;

  return (
    <>
      {/* Fixed Living Warm Aurora Background (pure CSS @keyframes, 0% full bloom) */}
      <div
        className={`aurora-backdrop ${screen === "album" ? "aurora-backdrop--dim" : ""}`}
        aria-hidden="true"
      >
        <div className="aurora-blades">
          <div className="aurora-blade aurora-blade--1" />
          <div className="aurora-blade aurora-blade--2" />
          <div className="aurora-blade aurora-blade--3" />
          <div className="aurora-blade aurora-blade--4" />
        </div>
        <div className="aurora-grain" />
        <div className="aurora-vignette" />
      </div>

      <div className="app-shell">
        <Header
          loadingDemo={loadingDemo}
          user={authUser}
          credits={credits}
          devUnlimited={devUnlimited}
          onLogoClick={resetAllWorkflow}
          onHowItWorksClick={() => {
            if (screen !== "upload") {
              setScreen("upload");
              window.setTimeout(() => {
                document.getElementById("how-it-works")?.scrollIntoView({ behavior: "smooth" });
              }, 60);
            } else {
              document.getElementById("how-it-works")?.scrollIntoView({ behavior: "smooth" });
            }
          }}
          onPrivacyClick={() => setScreen("privacy")}
          onTryDemoClick={() => void handleTryDemo()}
          onSignInClick={() => {
            setAuthModalReason(null);
            setAuthModalOpen(true);
          }}
          onCreditsClick={() => {
            setPricingSuccessCredits(null);
            setPricingOpen(true);
          }}
          onMyCreditsClick={() => setAccountModalOpen(true)}
          onSignOutClick={() => {
            setAuthToken(null);
            setAuthUser(null);
            void refreshAccount();
            showToast("signed out");
          }}
          onDeleteAccountClick={() => {
            void deleteMyAccount()
              .then(() => {
                setAuthUser(null);
                setCredits(0);
                resetAllWorkflow();
                showToast("account & videos deleted 🧼");
              })
              .catch(() => showToast("could not delete account right now"));
          }}
        />

      <main className="main-stage">
        {screen === "upload" && (
          <UploadScreen
            isUploading={isUploading}
            uploadProgress={uploadProgress}
            error={uploadError}
            loadingDemo={loadingDemo}
            onPickAndUpload={(file) => void handlePickAndUpload(file)}
            onCancelUpload={() => void handleCancelUploadOrJob()}
            onTryDemo={() => void handleTryDemo()}
            onClearError={() => setUploadError(null)}
          />
        )}

        {screen === "vibe" && (
          <VibePickScreen
            selectedVibeId={selectedVibeId}
            customText={vibeQuery}
            isCustomTextActive={userTypedText && vibeQuery.trim().length > 0}
            isProcessing={isProcessing}
            progress={extractionProgress}
            liveFrames={liveFrames}
            buildingAlbum={buildingAlbum}
            queuedAutoOpen={queuedAutoOpen}
            error={albumError}
            isAdvanced={isAdvanced}
            onSelectVibe={applySimpleVibe}
            onChangeCustomText={(txt) => {
              setVibeQuery(txt);
              setUserTypedText(txt.trim().length > 0);
              setIgnoredRuleIds([]);
            }}
            onShowPhotos={handleShowPhotos}
            onSkip={handleSkipVibe}
            onTryAnotherVideo={resetAllWorkflow}
            onOpenMoreOptions={() => setScreen("more_options")}
          />
        )}

        {screen === "album" && albumResult && (
          <AlbumViewScreen
            albumResult={albumResult}
            framesResult={framesResult}
            extractionProgress={extractionProgress}
            selectedPoses={selectedPoses}
            selectedExpressions={selectedExpressions}
            jawlineEnabled={jawlineEnabled}
            minJawlineScore={minJawlineScore}
            minFireScore={minFireScore}
            vibeQuery={vibeQuery}
            selectedVibeId={selectedVibeId}
            isAdvanced={isAdvanced}
            purging={purging}
            onChangeVibe={() => setScreen("vibe")}
            onNewVideo={resetAllWorkflow}
            onDeleteEverythingNow={() => void handleDeleteEverythingNow()}
            onRemoveParsedRule={(ruleId) => {
              const next = Array.from(new Set([...ignoredRuleIds, ruleId]));
              setIgnoredRuleIds(next);
              const jobId = uploadResult?.job_id ?? albumResult.job_id;
              void buildAlbumForJob(jobId, { ignoredRuleIds: next });
            }}
            onNotifyToast={showToast}
          />
        )}

        {screen === "more_options" && framesResult && (
          <FilterSelectScreen
            framesResult={framesResult}
            poseLibraryCatalog={poseLibraryCatalog}
            selectedPoses={selectedPoses}
            selectedExpressions={selectedExpressions}
            jawlineEnabled={jawlineEnabled}
            minJawlineScore={minJawlineScore}
            minFireScore={minFireScore}
            strictness={strictness}
            activePresetId={activePresetId}
            vibeQuery={vibeQuery}
            vibeSearching={vibeSearching}
            vibeResult={vibeResult}
            fireWeights={fireWeights}
            rescoring={rescoring}
            matchMode={matchMode}
            albumLimit={albumLimit}
            enforceDiversity={enforceDiversity}
            buildingAlbum={buildingAlbum}
            hasBuiltAlbum={albumResult !== null}
            albumError={albumError}
            onTogglePose={(key) =>
              setSelectedPoses((prev) =>
                prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
              )
            }
            onClearPoseKeys={(keys) => {
              const s = new Set(keys);
              setSelectedPoses((prev) => prev.filter((k) => !s.has(k)));
            }}
            onToggleExpression={(key) =>
              setSelectedExpressions((prev) =>
                prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
              )
            }
            onClearExpressions={() => setSelectedExpressions([])}
            onToggleJawline={() => setJawlineEnabled((p) => !p)}
            onChangeMinJawline={setMinJawlineScore}
            onChangeMinFire={setMinFireScore}
            onChangeStrictness={(v) =>
              setAlbumMatchModeState((prev) => ({ ...prev, strictness: v, presetId: null }))
            }
            onApplyPreset={handleApplyPreset}
            onChangeVibeQuery={setVibeQuery}
            onRunVibeSearch={(text) => void handleRunVibeSearch(text)}
            onChangeFireWeights={setFireWeights}
            onApplyFireWeights={(w) => void handleApplyFireWeights(w)}
            onChangeMatchMode={(mode) =>
              setAlbumMatchModeState((prev) => ({ ...prev, mode, presetId: null }))
            }
            onChangeLimit={setAlbumLimit}
            onChangeDiversity={setEnforceDiversity}
            onBuildAlbum={() => uploadResult && void buildAlbumForJob(uploadResult.job_id)}
            onResetAll={resetFiltersToBest}
            onInspectFrame={(frame) => setInspectedFrame(frame)}
            onUploadAnother={resetAllWorkflow}
          />
        )}

        {screen === "privacy" && (
          <PrivacyScreen
            ageGateAccepted={ageGateAccepted}
            purging={purging}
            purgeFeedback={purgeFeedback}
            onToggleAgeGate={setAgeGateAccepted}
            onDeleteEverythingNow={() => void handleDeleteEverythingNow()}
            onBackToUpload={() => setScreen(albumResult ? "album" : "upload")}
          />
        )}
      </main>

      <footer className="footer">
        <span>fravi · ur video deletes automatically in 24h</span>
        <div className="footer-links">
          <button type="button" className="footer-link-btn" onClick={() => setScreen("privacy")}>
            privacy
          </button>
          <button
            type="button"
            className="footer-link-btn"
            onClick={() => setIsAdvanced((prev) => !prev)}
          >
            {isAdvanced ? "hide advanced" : "advanced"}
          </button>
        </div>
      </footer>

      <FrameModal frame={inspectedFrame} onClose={() => setInspectedFrame(null)} />

      <AuthModal
        open={authModalOpen}
        reasonMessage={authModalReason}
        onClose={() => {
          setAuthModalOpen(false);
          pendingFileAfterAuthRef.current = null;
        }}
        onAuthenticated={(user) => {
          setAuthUser(user);
          setCredits(user.credits);
          setAuthModalOpen(false);
          setAuthModalReason(null);
          showToast(`welcome! u got ${user.credits} credits ⚡`);
          const pending = pendingFileAfterAuthRef.current;
          pendingFileAfterAuthRef.current = null;
          if (pending) {
            void handlePickAndUpload(pending);
          }
        }}
      />

      <OutOfCreditsModal
        open={outOfCreditsOpen}
        onGetMoreCredits={() => {
          setOutOfCreditsOpen(false);
          setPricingSuccessCredits(null);
          setPricingOpen(true);
        }}
        onMaybeLater={() => setOutOfCreditsOpen(false)}
      />

      <PricingModal
        open={pricingOpen}
        isSignedIn={authUser !== null}
        successCreditsAdded={pricingSuccessCredits}
        onClose={() => {
          setPricingOpen(false);
          setPricingSuccessCredits(null);
        }}
        onRequireSignIn={() => {
          setPricingOpen(false);
          setAuthModalReason("sign in to grab more credits 🔐");
          setAuthModalOpen(true);
        }}
        onCreditsUpdated={(newBal, added) => {
          setCredits(newBal);
          if (authUser) setAuthUser({ ...authUser, credits: newBal });
          setPricingSuccessCredits(added);
          showToast(`u got ${added} credits ⚡`);
        }}
      />

      <AccountModal
        open={accountModalOpen}
        user={authUser}
        isDev={isAdvanced}
        onClose={() => setAccountModalOpen(false)}
        onOpenUpgrade={() => {
          setAccountModalOpen(false);
          setPricingSuccessCredits(null);
          setPricingOpen(true);
        }}
        onSignOut={() => {
          setAuthToken(null);
          setAuthUser(null);
          setAccountModalOpen(false);
          void refreshAccount();
          showToast("signed out");
        }}
        onAccountDeleted={() => {
          setAuthUser(null);
          setCredits(0);
          setAccountModalOpen(false);
          resetAllWorkflow();
          showToast("account & videos deleted 🧼");
        }}
        onCreditsChanged={(newBal) => {
          setCredits(newBal);
          if (authUser) setAuthUser({ ...authUser, credits: newBal });
        }}
      />

      {toastMessage && (
        <div className="toast-pill" role="status" aria-live="polite">
          {toastMessage}
        </div>
      )}
      </div>
    </>
  );
}

export default App;
