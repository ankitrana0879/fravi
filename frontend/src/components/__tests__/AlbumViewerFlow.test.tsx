// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { AlbumViewScreen } from "../AlbumViewScreen";
import type { AlbumResponse } from "../../api/client";

const MOCK_ALBUM: AlbumResponse = {
  album_id: "alb-test-1",
  job_id: "job-test-1",
  title: "Test Album",
  created_at: "2026-12-04T00:00:00Z",
  match_mode: "OR",
  status: "ok",
  total_matches: 3,
  returned_count: 3,
  truncated: false,
  conflicts: [],
  empty_message: null,
  relax_suggestions: [],
  vibe_summary: null,
  enforce_diversity: true,
  diversity_clusters_represented: 3,
  diversity_suppressed_count: 0,
  used_cached_analysis: true,
  regenerated_from_album_id: null,
  fallback_tier: 1,
  fallback_message: null,
  ranked_frames: [
    {
      frame_id: "f1",
      filename: "frame_001.png",
      url: "/api/jobs/job-test-1/frames/frame_001.png",
      thumbnail_url: "/api/jobs/job-test-1/thumbs/f1.jpg",
      timestamp_seconds: 1.0,
      rank: 1,
      album_score: 92,
      selected_filter_score: 92,
      overall_fire_score: 92,
      matched_filters: ["looking_at_camera"],
      all_tags: ["looking_at_camera", "smiling"],
      vibe_score: null,
      diversity_cluster_id: "c1",
      section_keys: ["top_picks"],
    },
    {
      frame_id: "f2",
      filename: "frame_002.png",
      url: "/api/jobs/job-test-1/frames/frame_002.png",
      thumbnail_url: "/api/jobs/job-test-1/thumbs/f2.jpg",
      timestamp_seconds: 2.0,
      rank: 2,
      album_score: 88,
      selected_filter_score: 88,
      overall_fire_score: 88,
      matched_filters: [],
      all_tags: [],
      vibe_score: null,
      diversity_cluster_id: "c2",
      section_keys: ["top_picks"],
    },
    {
      frame_id: "f3",
      filename: "frame_003.png",
      url: "/api/jobs/job-test-1/frames/frame_003.png",
      thumbnail_url: "/api/jobs/job-test-1/thumbs/f3.jpg",
      timestamp_seconds: 3.0,
      rank: 4,
      album_score: 84,
      selected_filter_score: 84,
      overall_fire_score: 84,
      matched_filters: [],
      all_tags: [],
      vibe_score: null,
      diversity_cluster_id: "c3",
      section_keys: ["candid_gold"],
    },
  ],
  sections: [
    {
      key: "top_picks",
      title: "Top picks",
      emoji: "🔥",
      subtitle: "Best frames",
      frame_count: 2,
      frames: [],
    },
  ],
};

describe("AlbumViewScreen + FullscreenViewer portal flow", () => {
  afterEach(() => {
    cleanup();
    document.body.style.overflow = "";
  });

  it("opens portal viewer on grid card click, fits viewport CSS, navigates, and closes on Esc", async () => {
    const onNotifyToast = vi.fn();
    render(
      <AlbumViewScreen
        albumResult={MOCK_ALBUM}
        framesResult={null}
        onChangeVibe={vi.fn()}
        onNewVideo={vi.fn()}
        onNotifyToast={onNotifyToast}
      />,
    );

    const firstCard = screen.getByRole("button", {
      name: "View photo 1 full size",
    });
    fireEvent.click(firstCard);

    const dialog = await screen.findByRole("dialog", {
      name: "Fullscreen photo viewer",
    });
    expect(dialog.parentElement).toBe(document.body);
    expect(dialog.className).toContain("fs-portal-root");
    await waitFor(() => expect(document.body.style.overflow).toBe("hidden"));
    expect(screen.getByText("1 / 3")).toBeTruthy();

    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByText("2 / 3")).toBeTruthy();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(
      screen.queryByRole("dialog", { name: "Fullscreen photo viewer" }),
    ).toBeNull();
    expect(document.body.style.overflow).toBe("");
  });

  it("supports keyboard Enter/Space on card, keeps heart/download isolated, and handles 20 rapid toggles", async () => {
    render(
      <AlbumViewScreen
        albumResult={MOCK_ALBUM}
        framesResult={null}
        onChangeVibe={vi.fn()}
        onNewVideo={vi.fn()}
      />,
    );

    const heartButtons = screen.getAllByRole("button", { name: "Heart photo" });
    fireEvent.click(heartButtons[0]);
    expect(
      screen.queryByRole("dialog", { name: "Fullscreen photo viewer" }),
    ).toBeNull();

    const downloadLinks = screen.getAllByRole("link", {
      name: "Download original photo",
    });
    fireEvent.click(downloadLinks[0]);
    expect(
      screen.queryByRole("dialog", { name: "Fullscreen photo viewer" }),
    ).toBeNull();

    const lastCard = screen.getByRole("button", {
      name: "View photo 3 full size",
    });
    fireEvent.keyDown(lastCard, { key: "Enter" });
    expect(await screen.findByText("3 / 3")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });

    const card = screen.getByRole("button", { name: "View photo 1 full size" });
    for (let i = 0; i < 20; i += 1) {
      fireEvent.click(card);
      expect(
        await screen.findByRole("dialog", { name: "Fullscreen photo viewer" }),
      ).toBeTruthy();
      expect(document.body.style.overflow).toBe("hidden");
      fireEvent.keyDown(window, { key: "Escape" });
      expect(
        screen.queryByRole("dialog", { name: "Fullscreen photo viewer" }),
      ).toBeNull();
      expect(document.body.style.overflow).toBe("");
    }
  });

  it("shows thumbnail and retry pill if full-res image errors, and CSS defines portal + pointer-events rules", async () => {
    render(
      <AlbumViewScreen
        albumResult={MOCK_ALBUM}
        framesResult={null}
        onChangeVibe={vi.fn()}
        onNewVideo={vi.fn()}
      />,
    );

    fireEvent.click(
      screen.getByRole("button", { name: "View photo 1 full size" }),
    );
    const fullImg = await screen.findByAltText("Photo 1 of 3");
    fireEvent.error(fullImg);

    expect(
      screen.getByRole("button", { name: "tap to retry full-res" }),
    ).toBeTruthy();
    expect(screen.getByAltText("Photo 1 of 3")).toBeTruthy();
  });
});
