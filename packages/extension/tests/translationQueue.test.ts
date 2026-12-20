import { describe, expect, it } from "vitest";
import type { CaptionCue } from "@youtube4all/sign-dsl";
import { TranslationService } from "@/core/background/translationService";
import { ClipStore } from "@/core/content/clipStore";
import { type QueueStatus, TranslationQueue } from "@/core/content/translationQueue";
import { LocalTransport, type TranslationTransport } from "@/core/content/transport";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { FIXTURE_REQUEST } from "@/core/mock/fixtures";
import { mockStreamTranslate } from "@/core/mock/mockTranslator";
import { DEFAULT_SETTINGS, type ExtensionSettings } from "@/core/settings";

const flush = async () => {
  for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0));
};

function setup(mode: ExtensionSettings["mode"] = "mock", fetchImpl?: typeof fetch) {
  const settings = { ...DEFAULT_SETTINGS, mode };
  const service = new TranslationService(async () => settings, fetchImpl, { mockLatencyMs: 0 });
  const transport: TranslationTransport = new LocalTransport(service);
  const clips = new ClipStore((p, s) => transport.getClip(p, s), "asl-starter");
  const scheduler = new MotionScheduler({ clips });
  const statuses: QueueStatus[] = [];
  let wall = 0;
  let video = 0;
  const queue = new TranslationQueue({
    transport,
    scheduler,
    clips,
    packId: "asl-starter",
    targetLanguage: "ASL",
    lookaheadMs: 10_000,
    batchSize: 2,
    now: () => wall,
    videoNow: () => video,
    onStatus: (s) => statuses.push(s),
  });
  return { queue, scheduler, clips, statuses, setWall: (w: number) => (wall = w), setVideo: (v: number) => (video = v) };
}

const cues = (n: number, spacing = 3000): CaptionCue[] =>
  Array.from({ length: n }, (_, i) => ({ cue_id: `c${i}`, start_ms: i * spacing, end_ms: i * spacing + 2500, text: `Hello you ${i}` }));

describe("TranslationQueue (end-to-end in mock mode, no backend)", () => {
  it("plays the golden request end-to-end: queue -> mock SSE -> clips -> scheduler", async () => {
    const { queue, scheduler, clips } = setup();
    queue.reset("demo-video-001", "en");
    queue.setTrack(FIXTURE_REQUEST.cues, "en");
    queue.tick(0);
    await flush();
    expect(scheduler.getSegments().map((s) => s.label)).toEqual(["HELLO", "YOU", "WANT", "#YOUTUBE"]);
    expect(clips.getClip("HELLO")).toBeDefined();
    expect(scheduler.describe(1200)?.sourceText).toBe(FIXTURE_REQUEST.cues[0]!.text);
  });

  it("translates in batches within the lookahead window and follows seeks", async () => {
    const { queue, scheduler } = setup();
    queue.reset("v", "en");
    queue.setTrack(cues(20), "en");
    queue.tick(0);
    await flush();
    expect(new Set(scheduler.getSegments().map((s) => s.cueId))).toEqual(new Set(["c0", "c1"]));
    queue.tick(0);
    await flush();
    expect(new Set(scheduler.getSegments().map((s) => s.cueId)).size).toBe(4);
    // Seek far ahead: the next batch starts at the new playhead.
    queue.tick(45_000);
    await flush();
    const ids = new Set(scheduler.getSegments().map((s) => s.cueId));
    expect(ids.has("c15")).toBe(true);
    expect(ids.has("c4")).toBe(false);
  });

  it("re-times late live (DOM) cues to the current video time", async () => {
    const { queue, scheduler, setVideo } = setup();
    queue.reset("v", "en");
    setVideo(7000);
    queue.addLiveCue({ cue_id: "dom-5000-0", start_ms: 5000, end_ms: 7000, text: "hello" });
    queue.tick(7000);
    await flush();
    expect(scheduler.getSegments()[0]!.start).toBeGreaterThanOrEqual(7000);
  });

  it("ignores live cues once a full track is installed", async () => {
    const { queue, scheduler } = setup();
    queue.reset("v", "en");
    queue.setTrack(cues(1), "en");
    queue.addLiveCue({ cue_id: "dom-1", start_ms: 0, end_ms: 1000, text: "zzz" });
    queue.tick(0);
    await flush();
    expect(scheduler.getSegments().every((s) => s.cueId === "c0")).toBe(true);
  });

  it("reports backend failures in live mode and retries after a back-off", async () => {
    let calls = 0;
    const failing = (async () => {
      calls++;
      throw new TypeError("Failed to fetch");
    }) as unknown as typeof fetch;
    const { queue, statuses, setWall } = setup("live", failing);
    queue.reset("v", "en");
    queue.setTrack(cues(1), "en");
    queue.tick(0);
    await flush();
    expect(statuses.at(-1)).toMatchObject({ kind: "error" });
    queue.tick(0);
    await flush();
    expect(calls).toBe(1);
    setWall(60_000);
    queue.tick(0);
    await flush();
    expect(calls).toBe(2);
  });

  it("retries only the unanswered cues when a stream is cut short", async () => {
    const service = new TranslationService(async () => DEFAULT_SETTINGS, undefined, { mockLatencyMs: 0 });
    const calls: string[][] = [];
    // First stream answers c0 (score) and c1 (error), then dies before c2..c3 and `done`.
    const transport: TranslationTransport = {
      getClip: (p, s) => service.getClip(p, s),
      translate(request, handlers) {
        calls.push(request.cues.map((c) => c.cue_id));
        if (calls.length > 1) return { cancel() {}, done: mockStreamTranslate(request, handlers, { latencyMs: 0 }).then(() => undefined) };
        const done = (async () => {
          await mockStreamTranslate({ ...request, cues: request.cues.slice(0, 1) }, { onScore: handlers.onScore }, { latencyMs: 0 });
          handlers.onError?.({ cue_id: "c1", code: "LLM_TIMEOUT", message: "timed out" });
          throw new Error("translation stream ended before it finished");
        })();
        return { cancel() {}, done };
      },
    };
    const clips = new ClipStore((p, s) => transport.getClip(p, s), "asl-starter");
    const scheduler = new MotionScheduler({ clips });
    const statuses: QueueStatus[] = [];
    let wall = 0;
    const queue = new TranslationQueue({
      transport, scheduler, clips, packId: "asl-starter", targetLanguage: "ASL",
      lookaheadMs: 20_000, batchSize: 4, now: () => wall, onStatus: (s) => statuses.push(s),
    });
    queue.reset("v", "en");
    queue.setTrack(cues(4), "en");
    queue.tick(0);
    await flush();
    expect(statuses.at(-1)).toMatchObject({ kind: "error" });
    expect(new Set(scheduler.getSegments().map((s) => s.cueId))).toEqual(new Set(["c0"]));
    wall = 60_000;
    queue.tick(0);
    await flush();
    expect(calls).toEqual([["c0", "c1", "c2", "c3"], ["c2", "c3"]]);
    expect(new Set(scheduler.getSegments().map((s) => s.cueId))).toEqual(new Set(["c0", "c2", "c3"]));
  });

  it("treats a live stream that ends without `done` as a failure", async () => {
    const enc = new TextEncoder();
    const cut = (async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(enc.encode('event: error\ndata: {"cue_id":"c0","code":"X","message":"m"}\n\n'));
            c.close();
          },
        }),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      )) as unknown as typeof fetch;
    const settings = { ...DEFAULT_SETTINGS, mode: "live" as const };
    const service = new TranslationService(async () => settings, cut, { mockLatencyMs: 0 });
    await expect(service.translate({ ...FIXTURE_REQUEST, cues: cues(1) }, { onScore: () => {} })).rejects.toThrow(
      "ended before it finished",
    );
  });

  it("drops stale results after a video change", async () => {
    const { queue, scheduler } = setup();
    queue.reset("v1", "en");
    queue.setTrack(cues(2), "en");
    queue.tick(0);
    queue.reset("v2", "en");
    await flush();
    expect(scheduler.getSegments()).toHaveLength(0);
  });
});
