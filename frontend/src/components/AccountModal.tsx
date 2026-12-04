import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { ExternalLink, Loader2, LogOut, Trash2, X, Zap } from "lucide-react";
import {
  createCustomerPortal,
  deleteMyAccount,
  fetchBillingSummary,
  grantDev50Credits,
  type AuthUser,
  type BillingSummaryResponse,
} from "../api/client";

interface AccountModalProps {
  open: boolean;
  user: AuthUser | null;
  isDev: boolean;
  onClose: () => void;
  onOpenUpgrade: () => void;
  onSignOut: () => void;
  onAccountDeleted: () => void;
  onCreditsChanged: (newCredits: number) => void;
}

export function AccountModal({
  open,
  user,
  isDev,
  onClose,
  onOpenUpgrade,
  onSignOut,
  onAccountDeleted,
  onCreditsChanged,
}: AccountModalProps) {
  const [summary, setSummary] = useState<BillingSummaryResponse | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !user) return;
    fetchBillingSummary()
      .then((res) => {
        setSummary(res);
        onCreditsChanged(res.credits);
      })
      .catch(() => {
        // Non-fatal: still show account controls
      });
  }, [open, user, onCreditsChanged]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open || !user) return null;

  const handlePortal = async () => {
    setBusyAction("portal");
    setError(null);
    try {
      const res = await createCustomerPortal();
      if (res.portal_url.includes("portal=test_mode")) {
        setError("Customer portal runs in live Stripe mode — test mode active.");
      } else {
        window.location.href = res.portal_url;
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open portal.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleDeleteAccount = async () => {
    setBusyAction("delete");
    setError(null);
    try {
      await deleteMyAccount();
      onAccountDeleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete account.");
      setBusyAction(null);
    }
  };

  const handleDevGrant = async () => {
    setBusyAction("dev");
    setError(null);
    try {
      const res = await grantDev50Credits();
      onCreditsChanged(res.credits);
      const updated = await fetchBillingSummary();
      setSummary(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dev grant failed.");
    } finally {
      setBusyAction(null);
    }
  };

  const credits = summary?.credits ?? user.credits;

  return createPortal(
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="My credits and account"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel warm-glass-modal" style={{ maxWidth: 480 }}>
        <div className="modal-head-row">
          <div>
            <h2 className="modal-title">my credits ⚡</h2>
            <p className="screen-subtitle" style={{ marginTop: 2 }}>
              {user.email} · {user.plan_tier === "pro" ? "Pro" : "Free"}
            </p>
          </div>
          <button
            type="button"
            className="fs-icon-circle"
            style={{ width: 34, height: 34 }}
            onClick={onClose}
            aria-label="Close account modal"
          >
            <X size={16} />
          </button>
        </div>

        <div className="account-balance-box">
          <div>
            <div className="mono-caption">available balance</div>
            <div className="account-balance-num">⚡ {credits} credits</div>
          </div>
          <button type="button" className="btn-keycap" onClick={onOpenUpgrade}>
            upgrade
          </button>
        </div>

        {/* Purchase history */}
        <div style={{ marginTop: 16 }}>
          <div className="mono-caption" style={{ marginBottom: 8 }}>
            purchase history
          </div>
          {summary && summary.purchases.length > 0 ? (
            <div className="purchase-list">
              {summary.purchases.slice(0, 6).map((p) => (
                <div key={p.id} className="purchase-row">
                  <span>{new Date(p.created_at).toLocaleDateString()}</span>
                  <span>{p.plan_id}</span>
                  <span>+{p.credits_added} credits</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="screen-subtitle">no purchases yet — using free credits.</p>
          )}
        </div>

        {isDev && (
          <div style={{ marginTop: 14 }}>
            <button
              type="button"
              className="btn-secondary"
              style={{ width: "100%", justifyContent: "center" }}
              disabled={busyAction !== null}
              onClick={() => void handleDevGrant()}
            >
              {busyAction === "dev" ? <Loader2 size={14} className="spin-icon" /> : <Zap size={14} />}
              <span>give me 50 credits (dev)</span>
            </button>
          </div>
        )}

        <div className="account-footer-actions">
          {user.plan_tier === "pro" && (
            <button
              type="button"
              className="btn-secondary"
              disabled={busyAction !== null}
              onClick={() => void handlePortal()}
            >
              <ExternalLink size={14} />
              <span>manage subscription</span>
            </button>
          )}
          <button type="button" className="btn-secondary" onClick={onSignOut}>
            <LogOut size={14} />
            <span>sign out</span>
          </button>
          <button
            type="button"
            className="btn-danger"
            disabled={busyAction !== null}
            onClick={() => void handleDeleteAccount()}
          >
            {busyAction === "delete" ? <Loader2 size={14} className="spin-icon" /> : <Trash2 size={14} />}
            <span>delete my account</span>
          </button>
        </div>

        {error && (
          <div className="error-banner" role="alert" style={{ marginTop: 12 }}>
            <span>{error}</span>
          </div>
        )}
      </div>
    </div>,
    document.body
  );
}
