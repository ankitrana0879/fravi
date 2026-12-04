import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Loader2, Mail, X } from "lucide-react";
import { signInWithGoogle, signInWithMagicLink, type AuthUser } from "../api/client";

interface AuthModalProps {
  open: boolean;
  reasonMessage?: string | null;
  onClose: () => void;
  onAuthenticated: (user: AuthUser) => void;
}

export function AuthModal({ open, reasonMessage, onClose, onAuthenticated }: AuthModalProps) {
  const [email, setEmail] = useState("");
  const [loadingGoogle, setLoadingGoogle] = useState(false);
  const [loadingMagic, setLoadingMagic] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleGoogle = async () => {
    setError(null);
    setLoadingGoogle(true);
    try {
      const res = await signInWithGoogle();
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Google sign-in failed.");
    } finally {
      setLoadingGoogle(false);
    }
  };

  const handleMagicLink = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.trim()) return;
    setError(null);
    setLoadingMagic(true);
    try {
      const res = await signInWithMagicLink(email.trim());
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not send magic link.");
    } finally {
      setLoadingMagic(false);
    }
  };

  return createPortal(
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Sign in"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel warm-glass-modal" style={{ maxWidth: 420 }}>
        <div className="modal-head-row">
          <h2 className="modal-title">sign in to save ur pics 🔐</h2>
          <button
            type="button"
            className="fs-icon-circle"
            style={{ width: 34, height: 34 }}
            onClick={onClose}
            aria-label="Close sign in modal"
          >
            <X size={16} />
          </button>
        </div>

        <p className="screen-subtitle" style={{ marginTop: 4 }}>
          {reasonMessage || "get 3 free credits when you join — no passwords needed."}
        </p>

        <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 18 }}>
          {/* Choice 1: Continue with Google */}
          <button
            type="button"
            className="btn-keycap"
            style={{ width: "100%" }}
            disabled={loadingGoogle || loadingMagic}
            onClick={() => void handleGoogle()}
          >
            {loadingGoogle && <Loader2 size={15} className="spin-icon" />}
            <span>Continue with Google</span>
          </button>

          <div className="modal-divider">
            <span>or email magic link</span>
          </div>

          {/* Choice 2: Email magic link */}
          <form onSubmit={(e) => void handleMagicLink(e)} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <input
              type="email"
              className="launcher-input modal-text-input"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@email.com"
              aria-label="Email address"
              required
            />
            <button
              type="submit"
              className="btn-secondary"
              style={{ width: "100%", justifyContent: "center" }}
              disabled={loadingGoogle || loadingMagic}
            >
              {loadingMagic ? <Loader2 size={15} className="spin-icon" /> : <Mail size={15} />}
              <span>{loadingMagic ? "sending link…" : "send magic link"}</span>
            </button>
          </form>

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button type="button" className="btn-secondary" onClick={() => setError(null)}>
                retry
              </button>
            </div>
          )}
        </div>
      </div>
    </div>,
    document.body
  );
}
