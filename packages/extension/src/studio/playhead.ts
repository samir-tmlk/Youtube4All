/** A looping, rate-adjustable playback position driven by `tick(wallMs)`. */
export class Playhead {
  private pos = 0;
  private lastWall: number | null = null;
  private isPlaying = false;
  durationMs = 0;
  rate = 1;
  loop = true;

  get playing(): boolean {
    return this.isPlaying;
  }

  get ms(): number {
    return this.pos;
  }

  load(durationMs: number): void {
    this.durationMs = Math.max(0, durationMs);
    this.pos = 0;
    this.lastWall = null;
  }

  play(): void {
    if (this.pos >= this.durationMs) this.pos = 0;
    this.isPlaying = true;
    this.lastWall = null;
  }

  pause(): void {
    this.isPlaying = false;
  }

  seek(ms: number): void {
    this.pos = Math.min(this.durationMs, Math.max(0, ms));
  }

  /** Advances by the wall time since the previous tick; returns the position. */
  tick(wallMs: number): number {
    const dt = this.lastWall === null ? 0 : Math.max(0, wallMs - this.lastWall);
    this.lastWall = wallMs;
    if (!this.isPlaying || this.durationMs <= 0) return this.pos;
    this.pos += dt * this.rate;
    if (this.pos >= this.durationMs) {
      if (this.loop) this.pos %= this.durationMs;
      else {
        this.pos = this.durationMs;
        this.isPlaying = false;
      }
    }
    return this.pos;
  }
}
