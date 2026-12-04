import { useEffect, useState } from "react";
import { ShieldCheck, Trash2 } from "lucide-react";
import { fetchPrivacyPolicy, type PrivacyPolicyResponse } from "../api/client";

const FALLBACK_CARDS = [
  {
    emoji: "🔒",
    title: "ur video stays private",
    body: "Footage stays strictly inside your active Fravi session. Nothing is sold, published, or used to train external AI models.",
  },
  {
    emoji: "🧬",
    title: "zero biometric templates stored",
    body: "Face landmarks run ephemerally in RAM just to read lighting, eye blinks, and camera angles, then dense face-mesh coordinates are stripped before saving frame metadata. No FaceID-style biometric templates or identity profiles are retained beyond your session.",
  },
  {
    emoji: "⏳",
    title: "24-hour auto-wipe + instant delete",
    body: "Uploaded videos, extracted frames, thumbnails, CLIP caches, and albums automatically self-destruct after 24 hours — or hit 'delete everything now' anytime to wipe every byte instantly.",
  },
  {
    emoji: "👤",
    title: "minimal account data only",
    body: "If you sign in, we store only your email, credit balance, and purchase history. Your video content is never kept permanently, and deleting your account wipes all account records and active clips immediately.",
  },
  {
    emoji: "🔞",
    title: "13+ age requirement",
    body: "You must be at least 13 years old (or meet your region's minimum digital consent age) before uploading footage to Fravi.",
  },
  {
    emoji: "✨",
    title: "angles & lighting, never judgment",
    body: "Jawline Check and Gym Fit scores measure camera angle, shadow definition, and posture — never your worth, attractiveness, or body value.",
  },
];

interface PrivacyScreenProps {
  ageGateAccepted: boolean;
  purging: boolean;
  purgeFeedback: string | null;
  onToggleAgeGate: (next: boolean) => void;
  onDeleteEverythingNow: () => void;
  onBackToUpload: () => void;
}

export function PrivacyScreen({
  ageGateAccepted,
  purging,
  purgeFeedback,
  onToggleAgeGate,
  onDeleteEverythingNow,
  onBackToUpload,
}: PrivacyScreenProps) {
  const [policy, setPolicy] = useState<PrivacyPolicyResponse | null>(null);

  useEffect(() => {
    void fetchPrivacyPolicy()
      .then(setPolicy)
      .catch(() => {
        // Fallback copy below matches backend 1:1
      });
  }, []);

  const cards = policy?.cards ?? FALLBACK_CARDS;
  const retentionHours = policy?.retention_hours ?? 24;

  return (
    <div className="filter-workspace screen-enter">
      <section className="glass-card upload-panel" aria-label="Privacy policy and controls">
        <div className="screen-header">
          <div className="sticker-row">
            <span className="sticker-badge sticker-badge--mint">
              <ShieldCheck size={14} /> ur video stays private 🔒
            </span>
            <span className="sticker-badge sticker-badge--warm">
              0 biometric templates stored
            </span>
            <span className="sticker-badge sticker-badge--amber">
              {retentionHours}h auto-delete
            </span>
          </div>

          <h1 className="screen-title">
            the <span className="gradient-text">30-second privacy promise</span> (no legalese traps)
          </h1>
          <p className="screen-subtitle">
            Short, honest, and legally clear: we analyze your clip for framing, lighting, and pose
            angles, keep zero biometric templates, and auto-delete everything within{" "}
            {retentionHours} hours.
          </p>
        </div>

        <div className="bento-grid">
          {cards.map((card) => (
            <article key={card.title} className="glass-subcard bento-card">
              <span className="bento-emoji" aria-hidden="true">
                {card.emoji}
              </span>
              <h2 className="bento-title">{card.title}</h2>
              <p className="bento-copy">{card.body}</p>
            </article>
          ))}
        </div>

        {/* Interactive Age Gate & Instant Wipe Controls */}
        <div className="glass-subcard" style={{ padding: 16, display: "flex", flexDirection: "column", gap: 12 }}>
          <label className="filter-pill" style={{ width: "fit-content" }}>
            <input
              type="checkbox"
              checked={ageGateAccepted}
              onChange={(e) => onToggleAgeGate(e.target.checked)}
            />
            <span>I confirm I am 13+ years old and agree to session-only processing ✅</span>
          </label>

          <div className="dock-row" style={{ justifyContent: "space-between" }}>
            <button
              type="button"
              className="btn-glow"
              disabled={purging}
              onClick={onDeleteEverythingNow}
              style={{
                background: "linear-gradient(135deg, #e11d48 0%, #f97316 100%)",
              }}
            >
              <Trash2 size={15} />
              {purging ? "wiping storage..." : "delete everything now"}
            </button>

            <button type="button" className="btn-glass" onClick={onBackToUpload}>
              back to upload 🎬
            </button>
          </div>

          {purgeFeedback && (
            <div className="sticker-badge sticker-badge--mint" role="status">
              {purgeFeedback}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
