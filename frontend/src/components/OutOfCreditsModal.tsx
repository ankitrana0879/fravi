import { useEffect } from "react";
import { createPortal } from "react-dom";
import { X, Zap } from "lucide-react";

interface OutOfCreditsModalProps {
  open: boolean;
  onGetMoreCredits: () => void;
  onMaybeLater: () => void;
}

export function OutOfCreditsModal({
  open,
  onGetMoreCredits,
  onMaybeLater,
}: OutOfCreditsModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onMaybeLater();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onMaybeLater]);

  if (!open) return null;

  return createPortal(
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Out of credits"
      onClick={(e) => {
        if (e.target === e.currentTarget) onMaybeLater();
      }}
    >
      <div className="modal-panel warm-glass-modal" style={{ maxWidth: 410 }}>
        <div className="modal-head-row">
          <h2 className="modal-title">out of credits 😮‍💨</h2>
          <button
            type="button"
            className="fs-icon-circle"
            style={{ width: 34, height: 34 }}
            onClick={onMaybeLater}
            aria-label="Close"
          >
            <X size={16} />
          </button>
        </div>

        <p className="screen-subtitle" style={{ marginTop: 6 }}>
          u can still browse, filter, and download ur current album for free — grab more credits
          to process a new video.
        </p>

        <div style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: 18 }}>
          <button type="button" className="btn-keycap" onClick={onGetMoreCredits}>
            <Zap size={16} />
            <span>get more credits</span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            style={{ justifyContent: "center" }}
            onClick={onMaybeLater}
          >
            maybe later
          </button>
        </div>
      </div>
    </div>,
    document.body
  );
}
