/**
 * TranslationQueue — requests translations for caption cues just ahead of
 * the playhead, in small chronological batches, and feeds resulting scores
 * (with their clips preloaded) into the MotionScheduler.
 *
 * - Full tracks (timedtext): keeps `lookaheadMs` of video translated ahead.
 * - Live cues (DOM fallback): translated immediately; scores arriving after
 *   their cue started are shifted to "now" so the signing is not skipped.
 * - Seeks simply re-target the next batch; nothing already translated is lost.
 * - Fatal errors (backend offline, stream cut short) back off, then retry the
 *   cues that got no answer.
 */

import type { CaptionCue, SignLanguageCode, SignScore, SseErrorPayload } from "@youtube4all/sign-dsl";
import { isSoundOnly } from "../captions/timedtext";
import { TrackPacer } from "../engine/pacing";
import type { MotionScheduler } from "../engine/motionScheduler";
import type { ClipStore } from "./clipStore";
import type { TranslationHandle, TranslationTransport } from "./transport";

export type QueueStatus =
  | { kind: "idle" }
  | { kind: "translating"; pending: number }
  | { kind: "ready"; translated: number }
  | { kind: "error"; message: string };

export interface QueueOptions {
  transport: TranslationTransport;
  scheduler: MotionScheduler;
  clips: ClipStore;
  packId: string;
  targetLanguage: SignLanguageCode;
  lookaheadMs?: number;
  batchSize?: number;
  retryDelayMs?: number;
  /** Wall clock (ms) used for retry back-off. */
  now?: () => number;
  /** Current video time (ms), used to re-time late live cues. */
  videoNow?: () => number;
  onStatus?(status: QueueStatus): void;
  onCueError?(err: SseErrorPayload): void;
}

interface Context {
  videoId: string;
  sourceLanguage: string;
  generation: number;
}

export class TranslationQueue {
  private cues: CaptionCue[] = [];
  private readonly requested = new Set<string>();
  private readonly live = new Set<string>();
  private liveQueue: CaptionCue[] = [];
  private inflight: TranslationHandle | null = null;
  private ctx: Context = { videoId: "", sourceLanguage: "en", generation: 0 };
  private blockedUntil = 0;
  private translated = 0;
  private readonly lookaheadMs: number;
  private readonly batchSize: number;
  private readonly retryDelayMs: number;
  private readonly wallNow: () => number;
  private packId: string;
  private readonly pacer: TrackPacer;

  constructor(private readonly opts: QueueOptions) {
    this.packId = opts.packId;
    this.lookaheadMs = opts.lookaheadMs ?? 30_000;
    this.batchSize = opts.batchSize ?? 8;
    this.retryDelayMs = opts.retryDelayMs ?? 8_000;
    this.wallNow = opts.now ?? (() => Date.now());
    this.pacer = new TrackPacer((id) => opts.clips.getClip(id));
  }

  /** Language pack for the next requests; call `reset` to redo earlier ones. */
  setPack(packId: string): void {
    this.packId = packId;
  }

  /** Starts a new video/track context; drops all pending work. */
  reset(videoId: string, sourceLanguage = "en"): void {
    this.inflight?.cancel();
    this.inflight = null;
    this.cues = [];
    this.requested.clear();
    this.live.clear();
    this.liveQueue = [];
    this.translated = 0;
    this.blockedUntil = 0;
    this.ctx = { videoId, sourceLanguage, generation: this.ctx.generation + 1 };
    this.opts.scheduler.clear();
    this.pacer.clear();
    this.opts.onStatus?.({ kind: "idle" });
  }

  get videoId(): string {
    return this.ctx.videoId;
  }

  get hasTrack(): boolean {
    return this.cues.length > 0;
  }

  /** Installs a complete caption track for the current video. */
  setTrack(cues: CaptionCue[], sourceLanguage: string): void {
    if (this.inflight) {
      this.inflight.cancel();
      this.inflight = null;
    }
    this.ctx = { ...this.ctx, sourceLanguage, generation: this.ctx.generation + 1 };
    this.cues = [...cues].sort((a, b) => a.start_ms - b.start_ms);
    this.requested.clear();
    this.opts.scheduler.clear();
    this.pacer.clear();
    this.translated = 0;
  }

  /** Adds a live (DOM fallback) cue; ignored when a full track is present. */
  addLiveCue(cue: CaptionCue): void {
    if (this.hasTrack || this.live.has(cue.cue_id) || isSoundOnly(cue.text)) return;
    this.live.add(cue.cue_id);
    this.liveQueue.push(cue);
  }

  /** Call regularly (e.g. every 250 ms) with the current video time. */
  tick(videoMs: number): void {
    if (this.inflight || this.wallNow() < this.blockedUntil) return;
    const batch = this.liveQueue.length > 0 ? this.takeLive() : this.nextBatch(videoMs);
    if (batch.length === 0) return;
    this.dispatch(batch, videoMs);
  }

  dispose(): void {
    this.inflight?.cancel();
    this.inflight = null;
  }

  // --- internals --------------------------------------------------------------

  private takeLive(): CaptionCue[] {
    const batch = this.liveQueue.slice(0, this.batchSize);
    this.liveQueue = this.liveQueue.slice(batch.length);
    return batch;
  }

  private nextBatch(videoMs: number): CaptionCue[] {
    const out: CaptionCue[] = [];
    const horizon = videoMs + this.lookaheadMs;
    for (const c of this.cues) {
      if (c.end_ms < videoMs - 250) continue;
      if (c.start_ms > horizon) break;
      if (this.requested.has(c.cue_id)) continue;
      out.push(c);
      if (out.length >= this.batchSize) break;
    }
    return out;
  }

  private dispatch(batch: CaptionCue[], videoMsAtRequest: number): void {
    const ctx = this.ctx;
    for (const c of batch) this.requested.add(c.cue_id);
    const byId = new Map(batch.map((c) => [c.cue_id, c]));
    this.opts.onStatus?.({ kind: "translating", pending: batch.length });

    const accept = async (score: SignScore) => {
      await this.opts.clips.ensureForScore(score);
      if (ctx.generation !== this.ctx.generation) return;
      const cue = byId.get(score.cue_id);
      let shift = 0;
      if (cue && this.live.has(cue.cue_id)) {
        // Live captions are translated after they appear: play them now.
        const nowVideo = this.opts.videoNow?.() ?? videoMsAtRequest;
        shift = Math.max(0, nowVideo - score.cue_start_ms);
      }
      // Paced as a chain with the captions around it: this one may move later ones.
      for (const paced of this.pacer.add(shiftScore(score, shift))) this.opts.scheduler.addScore(paced);
      this.translated++;
    };

    const pending: Promise<void>[] = [];
    // Cues the server answered (a score or a per-cue error): not retried.
    const answered = new Set<string>();
    this.inflight = this.opts.transport.translate(
      {
        video_id: ctx.videoId || "unknown",
        pack_id: this.packId,
        source_language: ctx.sourceLanguage,
        target_language: this.opts.targetLanguage,
        cues: batch,
      },
      {
        onScore: (score) => {
          answered.add(score.cue_id);
          pending.push(accept(score));
        },
        onError: (err) => {
          if (err.cue_id) answered.add(err.cue_id);
          this.opts.onCueError?.(err);
        },
      },
    );
    const handle = this.inflight;
    handle.done
      .then(async () => {
        await Promise.all(pending);
        if (ctx.generation !== this.ctx.generation) return;
        this.opts.onStatus?.({ kind: "ready", translated: this.translated });
      })
      .catch((err: unknown) => {
        if (ctx.generation !== this.ctx.generation) return;
        // Retry the cues that got no answer after a back-off; the ones already
        // played stay as they are.
        const missing = batch.filter((c) => !answered.has(c.cue_id));
        for (const c of missing) this.requested.delete(c.cue_id);
        const liveMissing = missing.filter((c) => this.live.has(c.cue_id));
        if (liveMissing.length > 0) this.liveQueue.unshift(...liveMissing);
        this.blockedUntil = this.wallNow() + this.retryDelayMs;
        this.opts.onStatus?.({ kind: "error", message: err instanceof Error ? err.message : String(err) });
      })
      .finally(() => {
        if (this.inflight === handle) this.inflight = null;
      });
  }
}

/** The score moved later in video time by `shiftMs`. */
function shiftScore(score: SignScore, shiftMs: number): SignScore {
  if (shiftMs === 0) return score;
  return {
    ...score,
    cue_start_ms: score.cue_start_ms + shiftMs,
    cue_end_ms: score.cue_end_ms + shiftMs,
    clauses: score.clauses.map((c) => ({
      ...c,
      tokens: c.tokens.map((t) => ({ ...t, start_ms: t.start_ms + shiftMs, end_ms: t.end_ms + shiftMs })),
    })),
  };
}
