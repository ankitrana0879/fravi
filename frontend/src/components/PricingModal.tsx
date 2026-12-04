import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Check, Loader2, X, Zap } from "lucide-react";
import {
  confirmTestCheckout,
  createCheckoutSession,
  fetchPricingPlans,
  type PricingPlanItem,
} from "../api/client";

const FALLBACK_PLANS: PricingPlanItem[] = [
  {
    id: "free",
    name: "Free",
    tagline: "Try it out on ur clips",
    price_display: "$0",
    price_cents: 0,
    currency: "usd",
    billing_period: "free",
    credits: 3,
    max_video_seconds: 60,
    priority_processing: false,
    badge: null,
    features: ["3 credits when you join", "Videos up to 60s", "Free filter & vibe re-picks"],
  },
  {
    id: "pack_20",
    name: "Credit pack",
    tagline: "One-time top-up, never expires",
    price_display: "$9",
    price_cents: 900,
    currency: "usd",
    billing_period: "one_time",
    credits: 20,
    max_video_seconds: 180,
    priority_processing: false,
    badge: null,
    features: ["20 video credits", "Full-res original downloads", "Free re-filtering & downloads"],
  },
  {
    id: "pro_monthly",
    name: "Pro",
    tagline: "For creators & daily dumps",
    price_display: "$19/mo",
    price_cents: 1900,
    currency: "usd",
    billing_period: "monthly",
    credits: 100,
    max_video_seconds: 180,
    priority_processing: true,
    badge: "most popular",
    features: ["100 credits every month", "Longer videos up to 3 min", "Priority processing queue"],
  },
];

interface PricingModalProps {
  open: boolean;
  isSignedIn: boolean;
  successCreditsAdded?: number | null;
  onClose: () => void;
  onRequireSignIn: () => void;
  onCreditsUpdated: (newBalance: number, addedCredits: number) => void;
}

export function PricingModal({
  open,
  isSignedIn,
  successCreditsAdded = null,
  onClose,
  onRequireSignIn,
  onCreditsUpdated,
}: PricingModalProps) {
  const [plans, setPlans] = useState<PricingPlanItem[]>(FALLBACK_PLANS);
  const [testMode, setTestMode] = useState(true);
  const [loadingPlanId, setLoadingPlanId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    fetchPricingPlans()
      .then((res) => {
        if (res.plans.length > 0) setPlans(res.plans.slice(0, 3));
        setTestMode(res.test_mode);
      })
      .catch(() => {
        // Fallback plans already rendered
      });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSelectPlan = async (plan: PricingPlanItem) => {
    if (plan.price_cents <= 0) {
      if (!isSignedIn) onRequireSignIn();
      else onClose();
      return;
    }
    if (!isSignedIn) {
      onRequireSignIn();
      return;
    }

    setError(null);
    setLoadingPlanId(plan.id);
    try {
      const checkout = await createCheckoutSession(plan.id);
      if (checkout.checkout_url.includes("checkout=test_confirm")) {
        const confirmed = await confirmTestCheckout(checkout.session_id, plan.id);
        onCreditsUpdated(confirmed.credits, confirmed.credits_added);
      } else {
        window.location.href = checkout.checkout_url;
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start checkout.");
    } finally {
      setLoadingPlanId(null);
    }
  };

  return createPortal(
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Get more credits"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel warm-glass-modal" style={{ maxWidth: 820 }}>
        <div className="modal-head-row">
          <div>
            <h2 className="modal-title">
              {successCreditsAdded
                ? `u got ${successCreditsAdded} credits ⚡`
                : "get more credits ⚡"}
            </h2>
            <p className="screen-subtitle" style={{ marginTop: 4 }}>
              {successCreditsAdded
                ? "ur balance updated — ready to drop ur next clip."
                : `1 credit = 1 video up to 60s · re-filtering & downloads are always free.${
                    testMode ? " (test mode)" : ""
                  }`}
            </p>
          </div>
          <button
            type="button"
            className="fs-icon-circle"
            style={{ width: 34, height: 34 }}
            onClick={onClose}
            aria-label="Close pricing"
          >
            <X size={16} />
          </button>
        </div>

        {successCreditsAdded ? (
          <div style={{ marginTop: 20, display: "flex", justifyContent: "flex-end" }}>
            <button type="button" className="btn-keycap" onClick={onClose}>
              <Zap size={16} />
              <span>back to fravi</span>
            </button>
          </div>
        ) : (
          <div className="pricing-grid">
            {plans.map((plan) => {
              const isPopular = Boolean(plan.badge);
              const isBusy = loadingPlanId === plan.id;
              return (
                <article
                  key={plan.id}
                  className={`pricing-card ${isPopular ? "pricing-card--popular" : ""}`}
                >
                  {isPopular && <span className="pricing-badge">{plan.badge}</span>}
                  <div className="pricing-card-head">
                    <h3 className="pricing-name">{plan.name}</h3>
                    <div className="pricing-price">{plan.price_display}</div>
                    <p className="screen-subtitle">{plan.tagline}</p>
                  </div>

                  <ul className="pricing-features">
                    {plan.features.map((feat) => (
                      <li key={feat}>
                        <Check size={14} className="pricing-check" />
                        <span>{feat}</span>
                      </li>
                    ))}
                  </ul>

                  <button
                    type="button"
                    className={plan.price_cents > 0 ? "btn-keycap" : "btn-secondary"}
                    style={{ width: "100%", justifyContent: "center", marginTop: "auto" }}
                    disabled={loadingPlanId !== null}
                    onClick={() => void handleSelectPlan(plan)}
                  >
                    {isBusy && <Loader2 size={15} className="spin-icon" />}
                    {plan.price_cents === 0
                      ? isSignedIn
                        ? "current base"
                        : "join free"
                      : isBusy
                        ? "opening checkout…"
                        : `get ${plan.credits} credits`}
                  </button>
                </article>
              );
            })}
          </div>
        )}

        {error && (
          <div className="error-banner" role="alert" style={{ marginTop: 14 }}>
            <span>{error}</span>
            <button type="button" className="btn-secondary" onClick={() => setError(null)}>
              dismiss
            </button>
          </div>
        )}
      </div>
    </div>,
    document.body
  );
}
