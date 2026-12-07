import { Suspense, lazy, useEffect, useRef, useState } from "react";
import {
  DEFAULT_FIRE_WEIGHTS,
  cancelExtraction,
  createAlbum,
  fetchAlbumById,
  fetchExtractionProgress,
  fetchHealth,
  fetchJobFrames,
  fetchPoseLibrary,
  getExtractionStreamUrl,
  loadDemoExperience,
  purgeAllUserData,
  rescoreJobFrames,
  resolveApiUrl,
  retryExtraction,
  searchFramesByVibe,
  startExtraction,
  uploadVideo,
  type AlbumMatchMode,
  type AlbumPreset,
  type AlbumResponse,
  type ExtractionProgressResponse,
  type FireScoreWeights,
  type FrameMetadata,
  type JobFramesResponse,
  type PoseLibraryCatalogItem,
  type UploadResponse,
  type VibeSearchResponse,
} from "./api/client";
import { AlbumViewScreen } from "./components/AlbumViewScreen";
import { Header } from "./components/Header";
import { UploadScreen } from "./components/UploadScreen";
import {
  VibePickScreen,
  type ProcessingStallStatus,
} from "./components/VibePickScreen";
import { SIMPLE_VIBE_OPTIONS, type SimpleVibeOption } from "./vibeConfig";

const FilterSelectScreen = lazy(() =>
  import("./components/FilterSelectScreen").then((m) => ({
    default: m.FilterSelectScreen,
  })),
);
const FrameModal = lazy(() =>
  import("./components/FrameModal").then((m) => ({ default: m.FrameModal })),
);
const PrivacyScreen = lazy(() =>
  import("./components/PrivacyScreen").then((m) => ({
    default: m.PrivacyScreen,
  })),
);

const SESSION_RECOVERY_KEY = "fravi_active_session_v1";

function detectLowEndDevice(): boolean {
  try {
    const cores = navigator.hardwareConcurrency ?? 8;
    const mem = (navigator as { deviceMemory?: number }).deviceMemory ?? 8;
    return cores <= 4 || mem <= 4;
  } catch {
    return false;
  }
}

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
  const retryTimerRef = useRef<number | null>(null);
  const retryAttemptRef = useRef<number>(0);
  const eventSourceRef = useRef<EventSource | null>(null);
  const pendingAutoOpenRef = useRef<boolean>(false);
  const lastUploadedFileRef = useRef<File | null>(null);

  const [screen, setScreenState] = useState<Screen>("upload");
  const [isAdvanced, setIsAdvanced] = useState<boolean>(hasDevQueryFlag);
  const [isTabHidden, setIsTabHidden] = useState<boolean>(false);
  const [isLowEndDevice] = useState<boolean>(detectLowEndDevice);
  const [backendStatus, setBackendStatus] = useState<
    "checking" | "ready" | "waking"
  >("checking");

  const pingBackendWakeup = () => {
    setBackendStatus("checking");
    void fetchHealth()
      .then(() => setBackendStatus("ready"))
      .catch(() => setBackendStatus("waking"));
  };

  useEffect(() => {
    let active = true;
    void fetchHealth()
      .then(() => {
        if (active) setBackendStatus("ready");
      })
      .catch(() => {
        if (active) setBackendStatus("waking");
      });
    return () => {
      active = false;
    };
  }, []);

  const setScreen = (next: Screen, pushHistory = true) => {
    setScreenState(next);
    if (
      pushHistory &&
      typeof window !== "undefined" &&
      window.history?.pushState
    ) {
      try {
        window.history.pushState({ fraviScreen: next }, "");
      } catch {
        // Ignore history restriction
      }
    }
  };

  const [poseLibraryCatalog, setPoseLibraryCatalog] = useState<
    PoseLibraryCatalogItem[]
  >([]);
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
  const [stallStatus, setStallStatus] = useState<ProcessingStallStatus>("none");
  const [framesResult, setFramesResult] = useState<JobFramesResponse | null>(
    null,
  );
  const lastProgressTimestampRef = useRef<number>(0);
  const lastProgressSigRef = useRef<string>("");
  const sseWatchdogRef = useRef<number | null>(null);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = (msg: string) => {
    setToastMessage(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(
      () => setToastMessage(null),
      2200,
    );
  };

  // Simple Vibe Selection state (Screen 2)
  const [selectedVibeId, setSelectedVibeId] = useState<string>(() => {
    try {
      const raw = window.sessionStorage.getItem(SESSION_RECOVERY_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as { selectedVibeId?: string };
        if (parsed.selectedVibeId) return parsed.selectedVibeId;
      }
    } catch {
      // Ignore invalid sessionStorage
    }
    return "best";
  });
  const [queuedAutoOpen, setQueuedAutoOpen] = useState<boolean>(false);

  // Underlying filter state (used by Vibe cards & Advanced "More options")
  const [selectedPoses, setSelectedPoses] = useState<string[]>([]);
  const [selectedExpressions, setSelectedExpressions] = useState<string[]>([]);
  const [jawlineEnabled, setJawlineEnabled] = useState(false);
  const [minJawlineScore, setMinJawlineScore] = useState<number>(0);
  const [minFireScore, setMinFireScore] = useState<number>(0);
  const [vibeQuery, setVibeQuery] = useState(() => {
    try {
      const raw = window.sessionStorage.getItem(SESSION_RECOVERY_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as { vibeQuery?: string };
        if (parsed.vibeQuery) return parsed.vibeQuery;
      }
    } catch {
      // Ignore invalid sessionStorage
    }
    return "";
  });
  const [userTypedText, setUserTypedText] = useState(false);
  const [ignoredRuleIds, setIgnoredRuleIds] = useState<string[]>([]);
  const [vibeSearching, setVibeSearching] = useState(false);
  const [vibeResult, setVibeResult] = useState<VibeSearchResponse | null>(null);
  const [fireWeights, setFireWeights] =
    useState<FireScoreWeights>(DEFAULT_FIRE_WEIGHTS);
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
  const [inspectedFrame, setInspectedFrame] = useState<FrameMetadata | null>(
    null,
  );

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    retryAttemptRef.current = 0;
    if (sseWatchdogRef.current !== null) {
      window.clearTimeout(sseWatchdogRef.current);
      sseWatchdogRef.current = null;
    }
    if (eventSourceRef.current !== null) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
  };

  const highestProgressRef = useRef<{ jobId: string; progress: number }>({
    jobId: "",
    progress: 0,
  });

  const markProgressActivity = (
    next: ExtractionProgressResponse,
    frameCount?: number,
  ) => {
    const count = frameCount ?? liveFrames.length;
    let effectiveProgress = next.progress;
    if (
      highestProgressRef.current.jobId === next.job_id &&
      next.status !== "completed" &&
      next.status !== "failed" &&
      next.status !== "cancelled"
    ) {
      effectiveProgress = Math.max(
        highestProgressRef.current.progress,
        next.progress,
      );
    }
    highestProgressRef.current = {
      jobId: next.job_id,
      progress: effectiveProgress,
    };
    const monotonicNext =
      effectiveProgress === next.progress
        ? next
        : { ...next, progress: effectiveProgress };

    const sig = `${monotonicNext.status}|${monotonicNext.progress}|${monotonicNext.frames_extracted}|${count}`;
    if (sig !== lastProgressSigRef.current) {
      lastProgressSigRef.current = sig;
      lastProgressTimestampRef.current = Date.now();
      setStallStatus("none");
      setAlbumError(null);
    }
    setExtractionProgress(monotonicNext);
  };

  useEffect(() => {
    const onPopState = (ev: PopStateEvent) => {
      const targetScreen = (ev.state as { fraviScreen?: Screen } | null)
        ?.fraviScreen;
      if (targetScreen) {
        setScreenState(targetScreen);
      } else {
        setScreenState("upload");
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  // Restore job/album on page refresh while the job still exists
  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(SESSION_RECOVERY_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw) as {
        jobId?: string;
        albumId?: string;
        selectedVibeId?: string;
        vibeQuery?: string;
      };
      if (saved.albumId) {
        void fetchAlbumById(saved.albumId)
          .then((alb) => {
            setAlbumResult(alb);
            setScreenState("album");
          })
          .catch(() => window.sessionStorage.removeItem(SESSION_RECOVERY_KEY));
      } else if (saved.jobId) {
        void fetchJobFrames(saved.jobId)
          .then((frames) => {
            setFramesResult(frames);
            setScreenState("vibe");
          })
          .catch(() => window.sessionStorage.removeItem(SESSION_RECOVERY_KEY));
      }
    } catch {
      // Ignore invalid sessionStorage
    }
  }, []);

  useEffect(() => {
    try {
      if (albumResult || uploadResult) {
        window.sessionStorage.setItem(
          SESSION_RECOVERY_KEY,
          JSON.stringify({
            jobId: uploadResult?.job_id ?? albumResult?.job_id,
            albumId: albumResult?.album_id,
            selectedVibeId,
            vibeQuery,
          }),
        );
      }
    } catch {
      // Ignore storage quota
    }
  }, [albumResult, selectedVibeId, uploadResult, vibeQuery]);

  // Pause aurora when tab is hidden & reconnect/check progress when returning from phone sleep
  useEffect(() => {
    const onVisChange = () => {
      const hidden = document.visibilityState === "hidden";
      setIsTabHidden(hidden);
    };
    document.addEventListener("visibilitychange", onVisChange);
    return () => document.removeEventListener("visibilitychange", onVisChange);
  }, []);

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
    setStallStatus("none");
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
    },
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
        override?.customText !== undefined
          ? override.customText
          : vibeQuery.trim() || null;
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
      setAlbumError(
        err instanceof Error ? err.message : "Could not load your photos.",
      );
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
      if (pendingAutoOpenRef.current) {
        pendingAutoOpenRef.current = false;
        setQueuedAutoOpen(false);
        await buildAlbumForJob(jobId);
      }
    } catch (err) {
      setIsProcessing(false);
      setAlbumError(
        err instanceof Error ? err.message : "Could not load your photos.",
      );
    }
  };

  const RETRY_BACKOFF_MS = [2000, 4000, 8000, 8000, 8000];

  const beginExtractionPollingFallback = (jobId: string) => {
    if (pollTimerRef.current !== null || retryTimerRef.current !== null) return;

    const scheduleRestartRetry = () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
      const attempt = retryAttemptRef.current;
      if (attempt >= RETRY_BACKOFF_MS.length) {
        stopPolling();
        setIsProcessing(false);
        setStallStatus("error");
        setAlbumError("something went wrong on our side, try again");
        return;
      }
      const delayMs = RETRY_BACKOFF_MS[attempt];
      retryAttemptRef.current = attempt + 1;
      setStallStatus("restarting");
      retryTimerRef.current = window.setTimeout(() => {
        retryTimerRef.current = null;
        void pollOnce();
      }, delayMs);
    };

    const pollOnce = async () => {
      try {
        const state = await fetchExtractionProgress(jobId);
        if (state.status === "interrupted") {
          if (state.can_retry) {
            setStallStatus("restarting");
            try {
              const resumed = await retryExtraction(jobId, {
                sample_fps: 2,
                image_format: "jpg",
                include_keyframes: true,
              });
              retryAttemptRef.current = 0;
              markProgressActivity(resumed);
              if (pollTimerRef.current === null) {
                pollTimerRef.current = window.setInterval(() => {
                  void pollOnce();
                }, 1500);
              }
              return;
            } catch {
              scheduleRestartRetry();
              return;
            }
          }
          scheduleRestartRetry();
          return;
        }

        retryAttemptRef.current = 0;
        markProgressActivity(state);
        if (state.status === "completed") {
          await handleJobCompleted(jobId);
        } else if (state.status === "failed" || state.status === "cancelled") {
          stopPolling();
          setIsProcessing(false);
          if (state.status === "failed") {
            setStallStatus("error");
            setAlbumError(
              state.error ||
                state.message ||
                "something went wrong on our side, try again",
            );
          }
        } else if (pollTimerRef.current === null) {
          pollTimerRef.current = window.setInterval(() => {
            void pollOnce();
          }, 1500);
        }
      } catch {
        scheduleRestartRetry();
      }
    };

    void pollOnce();
    if (pollTimerRef.current === null && retryTimerRef.current === null) {
      pollTimerRef.current = window.setInterval(() => {
        void pollOnce();
      }, 1500);
    }
  };

  const beginExtractionStream = (jobId: string) => {
    stopPolling();
    lastProgressTimestampRef.current = Date.now();
    lastProgressSigRef.current = "";
    setStallStatus("none");

    if (typeof EventSource === "undefined") {
      beginExtractionPollingFallback(jobId);
      return;
    }

    const es = new EventSource(getExtractionStreamUrl(jobId));
    eventSourceRef.current = es;

    let receivedProgressUpdate = false;
    sseWatchdogRef.current = window.setTimeout(() => {
      if (!receivedProgressUpdate) {
        beginExtractionPollingFallback(jobId);
      }
    }, 4000);

    es.addEventListener("progress", (ev: MessageEvent) => {
      try {
        const parsed = JSON.parse(ev.data) as ExtractionProgressResponse;
        if (parsed.status !== "queued" || parsed.progress > 2) {
          receivedProgressUpdate = true;
        }
        markProgressActivity(parsed);
      } catch {
        // Ignore parse glitch
      }
    });

    es.addEventListener("batch", (ev: MessageEvent) => {
      try {
        const payload = JSON.parse(ev.data) as { frames?: FrameMetadata[] };
        const incoming = payload.frames ?? [];
        if (incoming.length > 0) {
          receivedProgressUpdate = true;
          lastProgressTimestampRef.current = Date.now();
          setStallStatus("none");
          setLiveFrames((prev) => {
            const byId = new Map(prev.map((f) => [f.frame_id, f]));
            for (const f of incoming) {
              byId.set(f.frame_id, {
                ...f,
                url: resolveApiUrl(f.url),
                thumbnail_url: f.thumbnail_url
                  ? resolveApiUrl(f.thumbnail_url)
                  : f.thumbnail_url,
              });
            }
            return Array.from(byId.values()).sort(
              (a, b) =>
                (b.fire_score_data?.fire_score ?? b.quality_score) -
                (a.fire_score_data?.fire_score ?? a.quality_score),
            );
          });
        }
      } catch {
        // Ignore parse glitch
      }
    });

    es.addEventListener("complete", (ev: MessageEvent) => {
      receivedProgressUpdate = true;
      try {
        markProgressActivity(JSON.parse(ev.data) as ExtractionProgressResponse);
      } catch {
        // Ignore
      }
      void handleJobCompleted(jobId);
    });

    es.addEventListener("cancelled", (ev: MessageEvent) => {
      receivedProgressUpdate = true;
      try {
        markProgressActivity(JSON.parse(ev.data) as ExtractionProgressResponse);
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
          const parsed = JSON.parse(msgEv.data) as ExtractionProgressResponse;
          markProgressActivity(parsed);
          stopPolling();
          setIsProcessing(false);
          setAlbumError(
            parsed.error || parsed.message || "we couldn't finish this video.",
          );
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

  // Stall detector: 30s -> "taking longer than usual, hang tight…", 90s -> error state
  useEffect(() => {
    if (!isProcessing || !uploadResult?.job_id) return;
    const jobId = uploadResult.job_id;
    if (lastProgressTimestampRef.current === 0) {
      lastProgressTimestampRef.current = Date.now();
    }
    const timer = window.setInterval(() => {
      const idleMs = Date.now() - lastProgressTimestampRef.current;
      if (idleMs >= 90_000) {
        stopPolling();
        setIsProcessing(false);
        setStallStatus("timeout");
        setAlbumError("something went wrong on our side, try again");
        void cancelExtraction(jobId).catch(() => {});
      } else if (idleMs >= 30_000) {
        setStallStatus((prev) => (prev === "restarting" ? prev : "slow"));
        beginExtractionPollingFallback(jobId);
      }
    }, 1000);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- polling helper uses stable refs
  }, [isProcessing, uploadResult?.job_id]);

  const handleRetryExtraction = async () => {
    const jobId = uploadResult?.job_id;
    if (!jobId) {
      if (lastUploadedFileRef.current) {
        void handlePickAndUpload(lastUploadedFileRef.current);
      } else {
        resetAllWorkflow();
      }
      return;
    }
    setAlbumError(null);
    setStallStatus("none");
    setIsProcessing(true);
    lastProgressTimestampRef.current = 0;
    lastProgressSigRef.current = "";
    try {
      const initial = await retryExtraction(jobId, {
        sample_fps: 2,
        image_format: "jpg",
        include_keyframes: true,
      });
      markProgressActivity(initial);
      beginExtractionStream(jobId);
    } catch {
      if (lastUploadedFileRef.current) {
        void handlePickAndUpload(lastUploadedFileRef.current);
      } else {
        setIsProcessing(false);
        setStallStatus("error");
        setAlbumError("something went wrong on our side, try again");
      }
    }
  };

  const handlePickAndUpload = async (file: File) => {
    lastUploadedFileRef.current = file;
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
      const result = await uploadVideo(
        file,
        (pct) => setUploadProgress(pct),
        controller.signal,
      );
      setUploadResult(result);
      setIsUploading(false);
      setIsProcessing(true);
      setScreen("vibe");

      const initialProgress = await startExtraction(result.job_id, {
        sample_fps: 2,
        image_format: "jpg",
        include_keyframes: true,
      });
      setExtractionProgress(initialProgress);
      beginExtractionStream(result.job_id);
    } catch (err) {
      setIsUploading(false);
      setIsProcessing(false);
      if (err instanceof DOMException && err.name === "AbortError") return;
      setUploadError(
        err instanceof Error
          ? err.message
          : "server is waking up, retry in a moment",
      );
      if (backendStatus !== "ready") {
        setUploadError("server is waking up, retry in a moment");
      }
      setScreen("upload");
    } finally {
      abortRef.current = null;
    }
  };

  const handleCancelUploadOrJob = async () => {
    if (uploadResult && isProcessing) {
      try {
        await cancelExtraction(uploadResult.job_id);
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
        err instanceof Error
          ? err.message
          : "Couldn't load the sample video right now.",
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
      setPurgeFeedback(
        err instanceof Error ? err.message : "Could not delete stored files.",
      );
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
        className={`aurora-backdrop ${screen === "album" ? "aurora-backdrop--dim" : ""} ${
          isTabHidden ? "aurora-paused" : ""
        } ${isLowEndDevice ? "low-end-device" : ""}`}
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
          onLogoClick={resetAllWorkflow}
          onHowItWorksClick={() => {
            if (screen !== "upload") {
              setScreen("upload");
              window.setTimeout(() => {
                document
                  .getElementById("how-it-works")
                  ?.scrollIntoView({ behavior: "smooth" });
              }, 60);
            } else {
              document
                .getElementById("how-it-works")
                ?.scrollIntoView({ behavior: "smooth" });
            }
          }}
          onPrivacyClick={() => setScreen("privacy")}
          onTryDemoClick={() => void handleTryDemo()}
        />

        <main className="main-stage">
          {screen === "upload" && (
            <UploadScreen
              isUploading={isUploading}
              uploadProgress={uploadProgress}
              error={uploadError}
              loadingDemo={loadingDemo}
              backendStatus={backendStatus}
              onRetryBackend={() => void pingBackendWakeup()}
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
              stallStatus={stallStatus}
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
              onRetryExtraction={() => void handleRetryExtraction()}
              onTryDemo={() => void handleTryDemo()}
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
            <Suspense fallback={null}>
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
                    prev.includes(key)
                      ? prev.filter((k) => k !== key)
                      : [...prev, key],
                  )
                }
                onClearPoseKeys={(keys) => {
                  const s = new Set(keys);
                  setSelectedPoses((prev) => prev.filter((k) => !s.has(k)));
                }}
                onToggleExpression={(key) =>
                  setSelectedExpressions((prev) =>
                    prev.includes(key)
                      ? prev.filter((k) => k !== key)
                      : [...prev, key],
                  )
                }
                onClearExpressions={() => setSelectedExpressions([])}
                onToggleJawline={() => setJawlineEnabled((p) => !p)}
                onChangeMinJawline={setMinJawlineScore}
                onChangeMinFire={setMinFireScore}
                onChangeStrictness={(v) =>
                  setAlbumMatchModeState((prev) => ({
                    ...prev,
                    strictness: v,
                    presetId: null,
                  }))
                }
                onApplyPreset={handleApplyPreset}
                onChangeVibeQuery={setVibeQuery}
                onRunVibeSearch={(text) => void handleRunVibeSearch(text)}
                onChangeFireWeights={setFireWeights}
                onApplyFireWeights={(w) => void handleApplyFireWeights(w)}
                onChangeMatchMode={(mode) =>
                  setAlbumMatchModeState((prev) => ({
                    ...prev,
                    mode,
                    presetId: null,
                  }))
                }
                onChangeLimit={setAlbumLimit}
                onChangeDiversity={setEnforceDiversity}
                onBuildAlbum={() =>
                  uploadResult && void buildAlbumForJob(uploadResult.job_id)
                }
                onResetAll={resetFiltersToBest}
                onInspectFrame={(frame) => setInspectedFrame(frame)}
                onUploadAnother={resetAllWorkflow}
              />
            </Suspense>
          )}

          {screen === "privacy" && (
            <Suspense fallback={null}>
              <PrivacyScreen
                ageGateAccepted={ageGateAccepted}
                purging={purging}
                purgeFeedback={purgeFeedback}
                onToggleAgeGate={setAgeGateAccepted}
                onDeleteEverythingNow={() => void handleDeleteEverythingNow()}
                onBackToUpload={() =>
                  setScreen(albumResult ? "album" : "upload")
                }
              />
            </Suspense>
          )}
        </main>

        <footer className="footer">
          <span>fravi · ur video deletes automatically in 24h</span>
          <div className="footer-links">
            <button
              type="button"
              className="footer-link-btn"
              onClick={() => setScreen("privacy")}
            >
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

        <Suspense fallback={null}>
          <FrameModal
            frame={inspectedFrame}
            onClose={() => setInspectedFrame(null)}
          />
        </Suspense>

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
