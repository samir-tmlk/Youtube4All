/**
 * A wall-clock-driven stand-in for `<video>` implementing `MediaLike`, used by
 * the playground page and tests to exercise the engine without YouTube.
 */

import type { MediaLike } from "./videoClock";

export class SimulatedMedia implements MediaLike {
  private baseMediaMs = 0;
  private baseWallMs = 0;
  private _paused = true;
  private _rate = 1;
  private readonly listeners = new Map<string, Set<() => void>>();

  constructor(
    readonly durationMs = 60_000,
    private readonly wall: () => number = () => performance.now(),
  ) {}

  get currentTime(): number {
    return this.positionMs() / 1000;
  }

  set currentTime(seconds: number) {
    this.emit("seeking");
    this.baseMediaMs = Math.max(0, Math.min(this.durationMs, seconds * 1000));
    this.baseWallMs = this.wall();
    this.emit("seeked");
  }

  get paused(): boolean {
    return this._paused;
  }

  get playbackRate(): number {
    return this._rate;
  }

  set playbackRate(rate: number) {
    this.rebase();
    this._rate = rate;
    this.emit("ratechange");
  }

  play(): void {
    if (!this._paused) return;
    if (this.positionMs() >= this.durationMs) this.baseMediaMs = 0;
    this.baseWallMs = this.wall();
    this._paused = false;
    this.emit("play");
  }

  pause(): void {
    if (this._paused) return;
    this.rebase();
    this._paused = true;
    this.emit("pause");
  }

  addEventListener(type: string, cb: () => void): void {
    let set = this.listeners.get(type);
    if (!set) this.listeners.set(type, (set = new Set()));
    set.add(cb);
  }

  removeEventListener(type: string, cb: () => void): void {
    this.listeners.get(type)?.delete(cb);
  }

  private positionMs(): number {
    if (this._paused) return this.baseMediaMs;
    const pos = this.baseMediaMs + (this.wall() - this.baseWallMs) * this._rate;
    if (pos >= this.durationMs) {
      this.baseMediaMs = this.durationMs;
      this._paused = true;
      queueMicrotask(() => this.emit("pause"));
      return this.durationMs;
    }
    return pos;
  }

  private rebase(): void {
    this.baseMediaMs = this.positionMs();
    this.baseWallMs = this.wall();
  }

  private emit(type: string): void {
    for (const cb of this.listeners.get(type) ?? []) cb();
  }
}
