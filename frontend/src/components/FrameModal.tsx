import { useEffect } from "react";
import { Download, X } from "lucide-react";
import type { AlbumRankedFrame, FrameMetadata } from "../api/client";

interface FrameModalProps {
  frame: FrameMetadata | null;
  albumFrame?: AlbumRankedFrame | null;
  onClose: () => void;
}

export function FrameModal({ frame, albumFrame, onClose }: FrameModalProps) {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  if (!frame && !albumFrame) return null;

  const imageUrl = albumFrame?.url ?? frame?.url ?? "";
  const filename = albumFrame?.filename ?? frame?.filename ?? "frame.png";
  const timestamp =
    albumFrame?.timestamp_seconds ?? frame?.timestamp_seconds ?? 0;
  const fire = frame?.fire_score_data;
  const jaw = frame?.face_analysis?.main_face?.jawline;
  const expr = frame?.face_analysis?.main_face?.expression;

  const tagList = albumFrame?.all_tags.length
    ? albumFrame.all_tags
    : [
        ...(expr?.tags ?? []),
        ...(frame?.pose_tags?.tag_labels ?? []),
        ...(frame?.hand_gestures?.gesture_labels ?? []),
        ...(frame?.gym_fit_poses?.tag_labels ?? []),
        ...(frame?.upper_body_angles?.tag_labels ?? []),
        ...(frame?.pose_library?.match_labels ?? []),
      ];

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Frame details"
      onClick={onClose}
    >
      <div
        className="glass-card modal-sheet"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="album-title-row">
          <div
            style={{
              display: "flex",
              gap: 8,
              alignItems: "center",
              flexWrap: "wrap",
            }}
          >
            {albumFrame && (
              <span className="sticker-badge sticker-badge--warm">
                #{albumFrame.rank} · Album {Math.round(albumFrame.album_score)}
              </span>
            )}
            {fire && (
              <span className="sticker-badge sticker-badge--amber">
                🔥 {Math.round(fire.fire_score)} ({fire.tier})
              </span>
            )}
            <span className="file-selected-size">{timestamp.toFixed(2)}s</span>
          </div>

          <div style={{ display: "flex", gap: 8 }}>
            <a
              href={imageUrl}
              download={filename}
              className="btn-glass"
              style={{ textDecoration: "none" }}
            >
              <Download size={14} />
              save frame
            </a>
            <button
              type="button"
              className="btn-glass"
              onClick={onClose}
              aria-label="Close modal"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        <img className="modal-image" src={imageUrl} alt={filename} />

        {jaw && (
          <div
            className="glass-subcard"
            style={{ padding: "10px 12px", fontSize: "0.82rem" }}
          >
            <strong>😮‍💨 Jaw check {Math.round(jaw.jawline_score)}/100</strong>
            <div style={{ color: "var(--text-secondary)", marginTop: 3 }}>
              {jaw.angle_note} · measures camera angle &amp; lighting
              definition, never worth.
            </div>
          </div>
        )}

        {fire && (
          <div className="filter-pills-wrap">
            <span className="mini-tag">
              Tech {Math.round(fire.components.technical_quality)}
            </span>
            <span className="mini-tag">
              Comp {Math.round(fire.components.composition)}
            </span>
            <span className="mini-tag">
              Light {Math.round(fire.components.lighting)}
            </span>
            {fire.components.expression !== null && (
              <span className="mini-tag">
                Expr {Math.round(fire.components.expression)}
              </span>
            )}
            <span className="mini-tag">
              Pose {Math.round(fire.components.pose_confidence)}
            </span>
            {fire.components.laion_aesthetic !== null && (
              <span className="mini-tag">
                Aesthetic {Math.round(fire.components.laion_aesthetic)}
              </span>
            )}
          </div>
        )}

        {tagList.length > 0 && (
          <div className="filter-pills-wrap">
            {tagList.map((tag) => (
              <span key={tag} className="sticker-badge">
                {tag}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
