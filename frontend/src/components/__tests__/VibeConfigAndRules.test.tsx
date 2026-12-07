// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { AlbumViewScreen } from "../AlbumViewScreen";
import { VibePickScreen } from "../VibePickScreen";
import App from "../../App";
import { SIMPLE_VIBE_OPTIONS } from "../../vibeConfig";
import type { AlbumRankedFrame, AlbumResponse } from "../../api/client";

function makeRankedFrames(count: number): AlbumRankedFrame[] {
  return Array.from({ length: count }, (_, idx) => ({
    frame_id: `vf_${idx + 1}`,
    filename: `frame_${idx + 1}.png`,
    url: `/api/jobs/job-vibe/frames/frame_${idx + 1}.png`,
    thumbnail_url: `/api/jobs/job-vibe/thumbs/vf_${idx + 1}.jpg`,
    timestamp_seconds: idx * 0.5,
    rank: idx + 1,
    album_score: 90 - idx,
    selected_filter_score: 90 - idx,
    overall_fire_score: 90 - idx,
    matched_filters: [],
    all_tags: [],
    vibe_score: null,
    diversity_cluster_id: `c_${idx}`,
    section_keys: ["top_picks"],
  }));
}

describe("BUG 2 & BUG 1 UI: Vibe config copy & parsed rule chips", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders non-empty headline, tab label, and >= 8 photos for every vibe card including Jawline and Candid", () => {
    const frames = makeRankedFrames(8);

    for (const vibe of SIMPLE_VIBE_OPTIONS) {
      const album: AlbumResponse = {
        album_id: `alb_${vibe.id}`,
        job_id: "job-vibe",
        title: vibe.cardTitle,
        created_at: "2026-12-04T00:00:00Z",
        match_mode: "OR",
        status: "ok",
        total_matches: 8,
        returned_count: 8,
        truncated: false,
        conflicts: [],
        empty_message: null,
        relax_suggestions: [],
        vibe_summary: null,
        enforce_diversity: true,
        diversity_clusters_represented: 8,
        diversity_suppressed_count: 0,
        used_cached_analysis: true,
        regenerated_from_album_id: null,
        fallback_tier: 1,
        fallback_message: null,
        parsed_rules: [],
        sections: [
          {
            key: vibe.sectionKey,
            title: vibe.sectionTabLabel,
            emoji: vibe.emoji,
            subtitle: vibe.emptyStateMessage,
            frame_count: 8,
            frames,
          },
          {
            key: vibe.sectionKey === "top_picks" ? "vibe_match" : "top_picks",
            title:
              vibe.sectionKey === "top_picks" ? "Matches ur vibe" : "Top picks",
            emoji: "✨",
            subtitle: "Secondary section",
            frame_count: 8,
            frames,
          },
          {
            key: "empty_sec",
            title: "Should be hidden",
            emoji: "",
            subtitle: "",
            frame_count: 0,
            frames: [],
          },
        ],
        ranked_frames: frames,
      };

      render(
        <AlbumViewScreen
          albumResult={album}
          framesResult={null}
          selectedVibeId={vibe.id}
          onChangeVibe={vi.fn()}
          onNewVideo={vi.fn()}
        />,
      );

      expect(vibe.cardTitle.length).toBeGreaterThan(0);
      expect(vibe.resultHeadline.length).toBeGreaterThan(0);
      expect(vibe.sectionTabLabel.length).toBeGreaterThan(0);
      expect(vibe.emptyStateMessage.length).toBeGreaterThan(0);

      const heading = screen.getByRole("heading", { level: 1 });
      expect(heading.textContent).toContain(vibe.resultHeadline);

      // Non-empty section tab present, empty section hidden
      const tabs = screen.getAllByRole("tab");
      expect(
        tabs.some((t) => t.textContent && t.textContent.trim().length > 0),
      ).toBe(true);
      expect(
        screen.queryByRole("tab", { name: "Should be hidden" }),
      ).toBeNull();

      // At least 8 photo cards rendered
      const cards = screen.getAllByRole("button", {
        name: /View photo \d+ full size/,
      });
      expect(cards.length).toBeGreaterThanOrEqual(8);

      cleanup();
    }
  });

  it("displays parsed text rule chips and lets user remove a rule with x", () => {
    const onRemoveParsedRule = vi.fn();
    const frames = makeRankedFrames(8);
    const album: AlbumResponse = {
      album_id: "alb_rules",
      job_id: "job-vibe",
      title: "Rules",
      created_at: "2026-12-04T00:00:00Z",
      match_mode: "OR",
      status: "ok",
      total_matches: 8,
      returned_count: 8,
      truncated: false,
      conflicts: [],
      empty_message: null,
      relax_suggestions: [],
      vibe_summary: null,
      enforce_diversity: true,
      diversity_clusters_represented: 8,
      diversity_suppressed_count: 0,
      used_cached_analysis: true,
      regenerated_from_album_id: null,
      fallback_tier: 1,
      fallback_message: null,
      parsed_rules: [
        {
          rule_id: "eyes_open",
          label: "eyes open",
          source_phrase: "eyes open",
        },
        { rule_id: "smiling", label: "smiling", source_phrase: "smiling" },
      ],
      sections: [],
      ranked_frames: frames,
    };

    render(
      <AlbumViewScreen
        albumResult={album}
        framesResult={null}
        selectedVibeId="best"
        onChangeVibe={vi.fn()}
        onNewVideo={vi.fn()}
        onRemoveParsedRule={onRemoveParsedRule}
      />,
    );

    expect(screen.getByText("what we got from ur text:")).toBeTruthy();
    expect(screen.getByText("eyes open ✓")).toBeTruthy();
    expect(screen.getByText("smiling ✓")).toBeTruthy();

    fireEvent.click(
      screen.getByRole("button", { name: "Remove eyes open rule" }),
    );
    expect(onRemoveParsedRule).toHaveBeenCalledWith("eyes_open");
  });

  it("dims cards when custom text is typed, submits on Enter, and shows error retry banner", () => {
    const onShowPhotos = vi.fn();
    const onChangeCustomText = vi.fn();

    render(
      <VibePickScreen
        selectedVibeId="jawline"
        customText="eyes open"
        isCustomTextActive={true}
        isProcessing={false}
        progress={null}
        buildingAlbum={false}
        queuedAutoOpen={false}
        error="Network error"
        isAdvanced={false}
        onSelectVibe={vi.fn()}
        onChangeCustomText={onChangeCustomText}
        onShowPhotos={onShowPhotos}
        onSkip={vi.fn()}
        onTryAnotherVideo={vi.fn()}
        onOpenMoreOptions={vi.fn()}
      />,
    );

    const input = screen.getByRole("textbox", {
      name: "Describe what you want",
    }) as HTMLInputElement;
    expect(input.value).toBe("eyes open");

    // Cards are dimmed and none are highlighted active when custom text is active
    const radiogroup = screen.getByRole("radiogroup", { name: "Vibe options" });
    expect(radiogroup.className).toContain("launcher-rows--dimmed");
    expect(
      screen.getByText("using ur typed text · ↵ show photos"),
    ).toBeTruthy();

    // Error banner has a retry button
    fireEvent.click(screen.getByRole("button", { name: "retry" }));
    expect(onShowPhotos).toHaveBeenCalledTimes(1);

    // Pressing Enter submits
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onShowPhotos).toHaveBeenCalledTimes(2);
  });

  it("sends the exact typed text in the POST /api/albums request payload", async () => {
    const frames = makeRankedFrames(8);
    const sampleAlbum: AlbumResponse = {
      album_id: "alb_demo",
      job_id: "job_demo",
      title: "Demo",
      created_at: "2026-12-04T00:00:00Z",
      match_mode: "OR",
      status: "ok",
      total_matches: 8,
      returned_count: 8,
      truncated: false,
      conflicts: [],
      empty_message: null,
      relax_suggestions: [],
      vibe_summary: null,
      enforce_diversity: true,
      diversity_clusters_represented: 8,
      diversity_suppressed_count: 0,
      used_cached_analysis: true,
      regenerated_from_album_id: null,
      fallback_tier: 1,
      fallback_message: null,
      parsed_rules: [
        {
          rule_id: "eyes_open",
          label: "eyes open",
          source_phrase: "eyes open",
        },
      ],
      sections: [],
      ranked_frames: frames,
    };

    const fetchSpy = vi.fn(async (url: string, _init?: RequestInit) => {
      if (url.includes("/demo/load")) {
        return new Response(
          JSON.stringify({
            upload: {
              job_id: "job_demo",
              filename: "demo.mp4",
              size_bytes: 1000,
              content_type: "video/mp4",
            },
            progress: {
              job_id: "job_demo",
              status: "completed",
              progress: 100,
              stage: "done",
            },
            frames: {
              job_id: "job_demo",
              total_frames: 8,
              kept_frames: 8,
              discarded_frames: 0,
              frames: [],
            },
            album: sampleAlbum,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/albums")) {
        return new Response(JSON.stringify(sampleAlbum), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    vi.stubGlobal("fetch", fetchSpy);
    try {
      render(<App />);
      fireEvent.click(screen.getByRole("button", { name: "try demo" }));

      const input = (await screen.findByRole("textbox", {
        name: "Describe what you want",
      })) as HTMLInputElement;
      fireEvent.change(input, { target: { value: "eyes open and smiling" } });
      expect(input.value).toBe("eyes open and smiling");

      fireEvent.click(screen.getByRole("button", { name: "show my photos" }));
      await screen.findByText("what we got from ur text:");

      const albumCall = fetchSpy.mock.calls.find(([u]) =>
        String(u).endsWith("/api/albums"),
      );
      expect(albumCall).toBeTruthy();
      const body = JSON.parse(String(albumCall?.[1]?.body || "{}"));
      expect(body.custom_text).toBe("eyes open and smiling");
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
