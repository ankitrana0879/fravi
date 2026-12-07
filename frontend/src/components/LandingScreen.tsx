import {
  ArrowRight,
  Play,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
} from "lucide-react";

interface LandingScreenProps {
  onStart: () => void;
  onTryDemo: () => void;
  loadingDemo: boolean;
  demoError: string | null;
  hasExistingJob: boolean;
  onResumeFilters: () => void;
}

const HOW_IT_WORKS_STEPS = [
  {
    step: "01",
    emoji: "🎬",
    title: "upload",
    copy: "Drop any raw clip or hit Try Demo — zero formatting stress, 100% private.",
  },
  {
    step: "02",
    emoji: "🧠",
    title: "we analyze",
    copy: "FFmpeg, Pose, Hands, Face Mesh & CLIP fire-score every crisp angle in parallel.",
  },
  {
    step: "03",
    emoji: "🔥",
    title: "get ur album",
    copy: "Browse diverse Top Picks, Jawline Hits & Vibe Matches — download in native res.",
  },
];

const HIGHLIGHTS = [
  {
    emoji: "😮‍💨",
    title: "angle & light check",
    copy: "Scores jawline contour, lighting & pose energy — measures camera angles, never worth.",
  },
  {
    emoji: "✨",
    title: "say ur aesthetic",
    copy: 'Type "clean boy vibes" or "main character energy" and CLIP finds the exact frames.',
  },
  {
    emoji: "🎞️",
    title: "zero clone clutter",
    copy: "Auto-picks 20–50 diverse shots grouped into Top Picks, Jawline Hits, Gym Fit & Candid Gold.",
  },
];

export function LandingScreen({
  onStart,
  onTryDemo,
  loadingDemo,
  demoError,
  hasExistingJob,
  onResumeFilters,
}: LandingScreenProps) {
  return (
    <div className="main-stage screen-enter">
      {/* Animated Kinetic Hero */}
      <section className="glass-card landing-hero">
        <div className="hero-aura hero-aura--1" aria-hidden="true" />
        <div className="hero-aura hero-aura--2" aria-hidden="true" />

        <div className="hero-layout">
          <div className="hero-copy-col">
            <div className="sticker-row" aria-hidden="true">
              <span className="sticker-badge sticker-badge--warm sticker-badge--tilt-left sticker-badge--float">
                ✨ main character energy
              </span>
              <span className="sticker-badge sticker-badge--pink sticker-badge--tilt-right">
                📸 candid gold
              </span>
              <span className="sticker-badge sticker-badge--amber sticker-badge--tilt-left">
                😮‍💨 jaw check
              </span>
              <span className="sticker-badge sticker-badge--mint sticker-badge--tilt-right">
                💪 gym fit
              </span>
            </div>

            <h1 className="landing-headline">
              stop pausing 400 times for{" "}
              <span className="gradient-text">one fire screenshot</span>
            </h1>

            <p className="landing-sub">
              Drop any raw clip and let Fravi pull native-res frames, score
              poses &amp; lighting, and curate a diverse album of your best
              angles — in seconds.
            </p>

            <div className="landing-actions">
              <button
                type="button"
                className="btn-glow btn-demo-pulse"
                disabled={loadingDemo}
                onClick={onTryDemo}
              >
                <Play size={16} fill="currentColor" />
                {loadingDemo
                  ? "loading demo bangers…"
                  : "try demo ⚡ (instant results)"}
              </button>

              <button type="button" className="btn-glass" onClick={onStart}>
                <Sparkles size={16} />
                upload my clip
                <ArrowRight size={15} />
              </button>

              {hasExistingJob && (
                <button
                  type="button"
                  className="btn-glass"
                  onClick={onResumeFilters}
                >
                  back to my frames 🔥
                </button>
              )}
            </div>

            {demoError && (
              <div className="error-banner" role="alert">
                <span>{demoError}</span>
              </div>
            )}

            <span className="landing-note">
              🔒 ur video stays private · 13+ only · zero biometric templates
              stored · auto-deletes after 24h
            </span>
          </div>

          {/* Animated Studio Scanner Visual */}
          <div className="hero-visual-stage" aria-hidden="true">
            <div className="hero-mock-card hero-mock-card--back">
              <span className="mini-tag">Gym Fit · 🔥 92</span>
            </div>
            <div className="hero-mock-card hero-mock-card--front">
              <div className="hero-scan-beam" />
              <div className="hero-mock-top">
                <span className="sticker-badge sticker-badge--mint">
                  🎯 native 1080p
                </span>
                <span className="sticker-badge sticker-badge--amber">
                  🔥 96
                </span>
              </div>
              <div className="hero-mock-silhouette" />
              <div className="hero-mock-bottom">
                <span className="mini-tag">3/4 turn ✨</span>
                <span className="mini-tag">jaw 93</span>
                <span className="mini-tag">main character</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Short How-It-Works 3-Step Flow */}
      <section
        className="glass-card how-it-works-section"
        aria-label="How Fravi works"
      >
        <div className="dock-row" style={{ justifyContent: "space-between" }}>
          <strong
            style={{ fontFamily: "var(--font-display)", fontSize: "1.02rem" }}
          >
            ⚡ how it works
          </strong>
          <span className="file-selected-size">
            upload → we analyze → get ur album
          </span>
        </div>

        <div className="how-steps-grid">
          {HOW_IT_WORKS_STEPS.map((item, idx) => (
            <article key={item.step} className="glass-subcard how-step-card">
              <div
                className="dock-row"
                style={{ justifyContent: "space-between" }}
              >
                <span className="how-step-num">{item.step}</span>
                <span style={{ fontSize: "1.35rem" }}>{item.emoji}</span>
              </div>
              <h2
                className="bento-title"
                style={{ display: "flex", alignItems: "center", gap: 6 }}
              >
                {idx === 0 && <UploadCloud size={15} color="#ffb347" />}
                {idx === 1 && <SlidersHorizontal size={15} color="#ff6b4a" />}
                {idx === 2 && <Sparkles size={15} color="#ff2f3a" />}
                {item.title}
              </h2>
              <p className="bento-copy">{item.copy}</p>
            </article>
          ))}
        </div>
      </section>

      {/* Feature Bento Grid */}
      <section className="bento-grid" aria-label="What Fravi does">
        {HIGHLIGHTS.map((item) => (
          <article key={item.title} className="glass-card bento-card">
            <span className="bento-emoji" aria-hidden="true">
              {item.emoji}
            </span>
            <h2 className="bento-title">{item.title}</h2>
            <p className="bento-copy">{item.copy}</p>
          </article>
        ))}
      </section>
    </div>
  );
}
