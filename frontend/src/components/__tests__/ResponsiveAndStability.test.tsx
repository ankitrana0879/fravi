// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { AlbumViewScreen } from "../AlbumViewScreen";
import { ErrorBoundary } from "../ErrorBoundary";
import { UploadScreen } from "../UploadScreen";
import type { AlbumRankedFrame, AlbumResponse } from "../../api/client";

function makeManyFrames(count: number): AlbumRankedFrame[] {
  return Array.from({ length: count }, (_, idx) => ({
    frame_id: `pf_${idx + 1}`,
    filename: `frame_${idx + 1}.png`,
    url: `/api/jobs/job-perf/frames/frame_${idx + 1}.png`,
    thumbnail_url: `/api/jobs/job-perf/thumbs/pf_${idx + 1}.jpg`,
    timestamp_seconds: idx * 0.25,
    rank: idx + 1,
    album_score: 95 - (idx % 30),
    selected_filter_score: 90,
    overall_fire_score: 90,
    matched_filters: [],
    all_tags: [],
    vibe_score: null,
    diversity_cluster_id: `c_${idx}`,
    section_keys: ["top_picks"],
  }));
}

describe("Responsive, touch, pagination & ErrorBoundary stability", () => {
  afterEach(() => {
    cleanup();
  });

  it("checks zero horizontal overflow across 360px, 390px, 768px, 1440px, and 3840px viewports", () => {
    const widths = [360, 390, 768, 1440, 3840];
    for (const w of widths) {
      Object.defineProperty(window, "innerWidth", {
        writable: true,
        configurable: true,
        value: w,
      });
      render(
        <UploadScreen
          isUploading={false}
          uploadProgress={0}
          error={null}
          loadingDemo={false}
          onPickAndUpload={vi.fn()}
          onCancelUpload={vi.fn()}
          onTryDemo={vi.fn()}
          onClearError={vi.fn()}
        />,
      );
      expect(document.documentElement.scrollWidth).toBeLessThanOrEqual(
        window.innerWidth,
      );
      cleanup();
    }
  });

  it("paginates grids larger than 60 photos and expands on show more photos", () => {
    const frames = makeManyFrames(75);
    const album: AlbumResponse = {
      album_id: "alb_75",
      job_id: "job-perf",
      title: "Big Album",
      created_at: "2026-12-04T00:00:00Z",
      match_mode: "OR",
      status: "ok",
      total_matches: 75,
      returned_count: 75,
      truncated: false,
      conflicts: [],
      empty_message: null,
      relax_suggestions: [],
      vibe_summary: null,
      enforce_diversity: true,
      diversity_clusters_represented: 20,
      diversity_suppressed_count: 0,
      used_cached_analysis: true,
      regenerated_from_album_id: null,
      fallback_tier: 1,
      fallback_message: null,
      parsed_rules: [],
      sections: [],
      ranked_frames: frames,
    };

    render(
      <AlbumViewScreen
        albumResult={album}
        framesResult={null}
        onChangeVibe={vi.fn()}
        onNewVideo={vi.fn()}
      />,
    );

    expect(
      screen.getAllByRole("button", { name: /View photo \d+ full size/ })
        .length,
    ).toBe(60);
    fireEvent.click(
      screen.getByRole("button", { name: "show more photos (15 left)" }),
    );
    expect(
      screen.getAllByRole("button", { name: /View photo \d+ full size/ })
        .length,
    ).toBe(75);
  });

  it("catches component errors in ErrorBoundary with friendly retry UI", () => {
    const Bomb = () => {
      throw new Error("boom");
    };
    const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      render(
        <ErrorBoundary>
          <Bomb />
        </ErrorBoundary>,
      );
      expect(screen.getByText("something broke, try again")).toBeTruthy();
      expect(screen.getByRole("button", { name: "try again" })).toBeTruthy();
    } finally {
      errSpy.mockRestore();
    }
  });
});
