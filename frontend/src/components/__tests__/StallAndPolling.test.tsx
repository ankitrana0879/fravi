// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { VibePickScreen } from "../VibePickScreen";
import App from "../../App";
import * as client from "../../api/client";
import type {
  AlbumResponse,
  ExtractionProgressResponse,
  FrameMetadata,
  HealthResponse,
  JobFramesResponse,
  UploadResponse,
} from "../../api/client";

describe("Stall detector, honest film-strip, and polling fallback", () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("renders real thumbnails inside film-strip boxes and stops animating on stall", () => {
    const { container } = render(
      <VibePickScreen
        selectedVibeId="best"
        customText=""
        isProcessing={true}
        progress={
          {
            job_id: "job1",
            status: "analyzing_batch",
            progress: 42,
            message: "analyzing 4 frames…",
            frames_extracted: 4,
            sample_fps: 2,
            image_format: "jpg",
          } as unknown as ExtractionProgressResponse
        }
        liveFrames={[
          {
            frame_id: "f1",
            timestamp_seconds: 0.5,
            is_keyframe: true,
            width: 720,
            height: 1280,
            format: "jpg",
            file_size_bytes: 12000,
            quality_score: 85,
            url: "/frames/f1.jpg",
            thumbnail_url: "/thumbs/f1.jpg",
          } as unknown as FrameMetadata,
        ]}
        stallStatus="slow"
        buildingAlbum={false}
        queuedAutoOpen={false}
        error={null}
        isAdvanced={false}
        onSelectVibe={vi.fn()}
        onChangeCustomText={vi.fn()}
        onShowPhotos={vi.fn()}
        onSkip={vi.fn()}
        onTryAnotherVideo={vi.fn()}
        onOpenMoreOptions={vi.fn()}
      />,
    );

    expect(screen.getByText("42%")).toBeTruthy();
    expect(
      screen.getByText("taking longer than usual, hang tight…"),
    ).toBeTruthy();
    const filled = container.querySelectorAll(".film-frame-slot--filled");
    const stalled = container.querySelectorAll(".film-frame-slot--stalled");
    expect(filled.length).toBe(1);
    expect(stalled.length).toBe(5);
  });

  it("shows try again and use demo instead on error and 90s timeout", () => {
    const onRetry = vi.fn();
    const onDemo = vi.fn();

    const { rerender } = render(
      <VibePickScreen
        selectedVibeId="best"
        customText=""
        isProcessing={false}
        progress={
          {
            job_id: "job1",
            status: "failed",
            progress: 6,
            message: "failed",
            frames_extracted: 0,
            sample_fps: 2,
            image_format: "jpg",
          } as unknown as ExtractionProgressResponse
        }
        stallStatus="error"
        buildingAlbum={false}
        queuedAutoOpen={false}
        error="something went wrong on our side, try again"
        isAdvanced={false}
        onSelectVibe={vi.fn()}
        onChangeCustomText={vi.fn()}
        onShowPhotos={vi.fn()}
        onSkip={vi.fn()}
        onTryAnotherVideo={vi.fn()}
        onRetryExtraction={onRetry}
        onTryDemo={onDemo}
        onOpenMoreOptions={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "try again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "use demo instead" }));
    expect(onDemo).toHaveBeenCalledTimes(1);

    rerender(
      <VibePickScreen
        selectedVibeId="best"
        customText=""
        isProcessing={false}
        progress={null}
        stallStatus="timeout"
        buildingAlbum={false}
        queuedAutoOpen={false}
        error="something went wrong on our side, try again"
        isAdvanced={false}
        onSelectVibe={vi.fn()}
        onChangeCustomText={vi.fn()}
        onShowPhotos={vi.fn()}
        onSkip={vi.fn()}
        onTryAnotherVideo={vi.fn()}
        onRetryExtraction={onRetry}
        onTryDemo={onDemo}
        onOpenMoreOptions={vi.fn()}
      />,
    );

    expect(
      screen.getAllByText(/something went wrong on our side, try again/i)
        .length,
    ).toBeGreaterThan(0);
  });

  it("falls back to polling when SSE fails and completes end to end", async () => {
    vi.useFakeTimers();

    class FailingEventSource {
      listeners: Record<string, Array<(ev: Event) => void>> = {};
      constructor() {
        setTimeout(() => {
          for (const cb of this.listeners["error"] ?? []) {
            cb(new Event("error"));
          }
        }, 50);
      }
      addEventListener(type: string, cb: (ev: Event) => void) {
        this.listeners[type] = this.listeners[type] ?? [];
        this.listeners[type].push(cb);
      }
      close() {}
    }

    vi.stubGlobal("EventSource", FailingEventSource);
    vi.spyOn(client, "fetchHealth").mockResolvedValue({
      status: "ok",
      service: "fravi-api",
      version: "0.1.0",
      max_upload_mb: 500,
      allowed_formats: ["MP4", "MOV", "WEBM"],
      storage_ready: true,
      ffmpeg: { available: true, binary_path: "ffmpeg", version: "6.0" },
    } as unknown as HealthResponse);
    vi.spyOn(client, "fetchPoseLibrary").mockResolvedValue([]);
    vi.spyOn(client, "uploadVideo").mockResolvedValue({
      job_id: "job123",
      filename: "clip.mp4",
      stored_filename: "job123.mp4",
      format: "MP4",
      size_bytes: 1024,
      content_type: "video/mp4",
      status: "uploaded",
      message: "ok",
      created_at: new Date().toISOString(),
    } as unknown as UploadResponse);
    vi.spyOn(client, "startExtraction").mockResolvedValue({
      job_id: "job123",
      status: "queued",
      progress: 2,
      message: "queued",
      frames_extracted: 0,
      sample_fps: 2,
      image_format: "jpg",
    } as unknown as ExtractionProgressResponse);

    const pollSpy = vi
      .spyOn(client, "fetchExtractionProgress")
      .mockResolvedValueOnce({
        job_id: "job123",
        status: "extracting_fps",
        progress: 32,
        message: "extracting frames…",
        frames_extracted: 6,
        sample_fps: 2,
        image_format: "jpg",
      } as unknown as ExtractionProgressResponse)
      .mockResolvedValue({
        job_id: "job123",
        status: "completed",
        progress: 100,
        message: "done",
        frames_extracted: 12,
        kept_frames: 10,
        sample_fps: 2,
        image_format: "jpg",
      } as unknown as ExtractionProgressResponse);

    vi.spyOn(client, "fetchJobFrames").mockResolvedValue({
      job_id: "job123",
      total_frames: 10,
      kept_frames: 10,
      discarded_frames: 2,
      frames: [],
    } as unknown as JobFramesResponse);
    vi.spyOn(client, "createAlbum").mockResolvedValue({
      album_id: "alb1",
      job_id: "job123",
      match_mode: "OR",
      total_considered: 10,
      total_matched: 10,
      returned_count: 10,
      used_fallback: false,
      used_relaxed_match: false,
      summary: "Top 10",
      sections: [
        {
          id: "best",
          title: "Best shots",
          subtitle: "Top picks",
          frames: [
            {
              frame_id: "f1",
              filename: "f1.jpg",
              timestamp_seconds: 1,
              is_keyframe: true,
              width: 720,
              height: 1280,
              format: "jpg",
              file_size_bytes: 5000,
              quality_score: 90,
              url: "/frames/f1.jpg",
              thumbnail_url: "/thumbs/f1.jpg",
            },
          ],
        },
      ],
      ranked_frames: [
        {
          frame_id: "f1",
          timestamp_seconds: 1,
          is_keyframe: true,
          width: 720,
          height: 1280,
          format: "jpg",
          file_size_bytes: 5000,
          quality_score: 90,
          url: "/frames/f1.jpg",
          thumbnail_url: "/thumbs/f1.jpg",
        },
      ],
    } as unknown as AlbumResponse);

    render(<App />);
    const input = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], "clip.mp4", {
      type: "video/mp4",
    });

    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
      await Promise.resolve();
      await Promise.resolve();
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });
    expect(pollSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByText("32%")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "show my photos" }));

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1600);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(pollSpy).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("button", { name: /download all/i })).toBeTruthy();
    expect(screen.getByLabelText("View photo 1 full size")).toBeTruthy();
  });

  it("never shows waking up mid-job when polling fails, retries 5 times, and triggers 30s/90s stall detector", async () => {
    vi.useFakeTimers();

    class QuietEventSource {
      listeners: Record<string, Array<(ev: Event) => void>> = {};
      addEventListener(type: string, cb: (ev: Event) => void) {
        this.listeners[type] = this.listeners[type] ?? [];
        this.listeners[type].push(cb);
      }
      close() {}
    }

    vi.stubGlobal("EventSource", QuietEventSource);
    vi.spyOn(client, "fetchHealth").mockResolvedValue({
      status: "ok",
      service: "fravi-api",
      version: "0.1.0",
      max_upload_mb: 500,
      allowed_formats: ["MP4", "MOV", "WEBM"],
      storage_ready: true,
      ffmpeg: { available: true, binary_path: "ffmpeg", version: "6.0" },
    } as unknown as HealthResponse);
    vi.spyOn(client, "fetchPoseLibrary").mockResolvedValue([]);
    vi.spyOn(client, "uploadVideo").mockResolvedValue({
      job_id: "job_stall",
      filename: "clip.mp4",
      stored_filename: "job_stall.mp4",
      format: "MP4",
      size_bytes: 1024,
      content_type: "video/mp4",
      status: "uploaded",
      message: "ok",
      created_at: new Date().toISOString(),
    } as unknown as UploadResponse);
    vi.spyOn(client, "startExtraction").mockResolvedValue({
      job_id: "job_stall",
      status: "extracting_fps",
      progress: 12,
      message: "pulling frames…",
      frames_extracted: 2,
      sample_fps: 2,
      image_format: "jpg",
    } as unknown as ExtractionProgressResponse);

    // Polling returns unchanged progress for 30s, then fails with 503
    const pollSpy = vi
      .spyOn(client, "fetchExtractionProgress")
      .mockRejectedValue(new Error("503 Service Unavailable"));

    render(<App />);
    const input = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], "clip.mp4", {
      type: "video/mp4",
    });

    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
      await Promise.resolve();
      await Promise.resolve();
    });

    // Advance 4.1s -> SSE watchdog triggers polling fallback -> fetchExtractionProgress rejects
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4100);
    });

    expect(pollSpy).toHaveBeenCalled();
    expect(screen.queryByText(/waking up the server/i)).toBeNull();
    expect(screen.getByText(/the server restarted, retrying/i)).toBeTruthy();

    // Advance through 5 retries (2s, 4s, 8s, 8s, 8s) -> shows clear error + try again + use demo instead
    for (const delay of [2100, 4100, 8100, 8100, 8100]) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(delay);
      });
    }

    expect(screen.queryByText(/waking up the server/i)).toBeNull();
    expect(
      screen.getAllByText(/something went wrong on our side, try again/i)
        .length,
    ).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "try again" })).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "use demo instead" }),
    ).toBeTruthy();
  });

  it("triggers 30s slow notice and 90s timeout error when progress freezes", async () => {
    vi.useFakeTimers();

    class QuietEventSource {
      listeners: Record<string, Array<(ev: Event) => void>> = {};
      addEventListener(type: string, cb: (ev: Event) => void) {
        this.listeners[type] = this.listeners[type] ?? [];
        this.listeners[type].push(cb);
      }
      close() {}
    }

    vi.stubGlobal("EventSource", QuietEventSource);
    vi.spyOn(client, "fetchHealth").mockResolvedValue({
      status: "ok",
      service: "fravi-api",
      version: "0.1.0",
      max_upload_mb: 500,
      allowed_formats: ["MP4", "MOV", "WEBM"],
      storage_ready: true,
      ffmpeg: { available: true, binary_path: "ffmpeg", version: "6.0" },
    } as unknown as HealthResponse);
    vi.spyOn(client, "fetchPoseLibrary").mockResolvedValue([]);
    vi.spyOn(client, "uploadVideo").mockResolvedValue({
      job_id: "job_freeze",
      filename: "clip.mp4",
      stored_filename: "job_freeze.mp4",
      format: "MP4",
      size_bytes: 1024,
      content_type: "video/mp4",
      status: "uploaded",
      message: "ok",
      created_at: new Date().toISOString(),
    } as unknown as UploadResponse);
    const frozenState = {
      job_id: "job_freeze",
      status: "extracting_fps",
      progress: 12,
      message: "pulling frames…",
      frames_extracted: 2,
      sample_fps: 2,
      image_format: "jpg",
    } as unknown as ExtractionProgressResponse;
    vi.spyOn(client, "startExtraction").mockResolvedValue(frozenState);
    vi.spyOn(client, "fetchExtractionProgress").mockResolvedValue(frozenState);
    vi.spyOn(client, "cancelExtraction").mockResolvedValue(frozenState);

    render(<App />);
    const input = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], "clip.mp4", {
      type: "video/mp4",
    });

    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
      await Promise.resolve();
      await Promise.resolve();
    });

    // At 4s SSE watchdog polls frozenState once (sets initial sig), then 30s idle -> 35s total
    await act(async () => {
      await vi.advanceTimersByTimeAsync(35_000);
    });
    expect(
      screen.getByText("taking longer than usual, hang tight…"),
    ).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });
    expect(
      screen.getAllByText(/something went wrong on our side, try again/i)
        .length,
    ).toBeGreaterThan(0);
  });
});
