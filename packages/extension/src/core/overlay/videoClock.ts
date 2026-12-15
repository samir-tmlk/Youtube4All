/**
 * VideoClock — exposes the playback position of a `<video>` element in ms,
 * smoothly extrapolated between `timeupdate`-granularity changes of
 * `currentTime`, and notifies listeners on play / pause / seek / rate
 * changes. The element can be swapped (YouTube replaces it for ads/SPA).
 */

export type ClockEvent = "play" | "pause" | "seeking" | "seeked" | "ratechange" | "emptied";

/** Anything that behaves like a media element (real or simulated). */
export interface MediaLike {
  currentTime: number;
  paused: boolean;
  playbackRate: number;
  addEventListener(type: string, cb: () => void): void;
  removeEventListener(type: string, cb: () => void): void;
}

const EVENTS: ClockEvent[] = ["play", "pause", "seeking", "seeked", "ratechange", "emptied"];

/** Maximum extrapolation beyond the last observed `currentTime` change. */
const MAX_EXTRAPOLATION_MS = 300;

export class VideoClock {
  private media: MediaLike | null = null;
  private lastMediaMs = 0;
  private lastWallMs = 0;
  private readonly listeners = new Set<(e: ClockEvent) => void>();
  private readonly handlers = new Map<ClockEvent, () => void>();

  constructor(
    media?: MediaLike | null,
    private readonly wallClock: () => number = () => performance.now(),
  ) {
    for (const e of EVENTS) {
      this.handlers.set(e, () => {
        this.resync();
        for (const l of this.listeners) l(e);
      });
    }
    if (media) this.attach(media);
  }

  get element(): MediaLike | null {
    return this.media;
  }

  attach(media: MediaLike): void {
    if (this.media === media) return;
    this.detach();
    this.media = media;
    for (const [e, h] of this.handlers) media.addEventListener(e, h);
    this.resync();
  }

  detach(): void {
    if (!this.media) return;
    for (const [e, h] of this.handlers) this.media.removeEventListener(e, h);
    this.media = null;
  }

  on(cb: (e: ClockEvent) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  get playing(): boolean {
    return !!this.media && !this.media.paused;
  }

  get rate(): number {
    return this.media?.playbackRate ?? 1;
  }

  /** Current media time in ms (monotonic while playing, exact while paused). */
  nowMs(): number {
    const m = this.media;
    if (!m) return 0;
    const mediaMs = m.currentTime * 1000;
    const wall = this.wallClock();
    if (mediaMs !== this.lastMediaMs) {
      this.lastMediaMs = mediaMs;
      this.lastWallMs = wall;
      return mediaMs;
    }
    if (m.paused) return mediaMs;
    const ahead = Math.min(MAX_EXTRAPOLATION_MS, (wall - this.lastWallMs) * m.playbackRate);
    return mediaMs + Math.max(0, ahead);
  }

  private resync(): void {
    if (!this.media) return;
    this.lastMediaMs = this.media.currentTime * 1000;
    this.lastWallMs = this.wallClock();
  }
}
