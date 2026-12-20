/**
 * Content-side clip cache implementing the scheduler's synchronous
 * `ClipResolver`. Clips are fetched ahead of time (before a score is added to
 * the timeline); unavailable signs are negatively cached so the scheduler
 * immediately falls back to fingerspelling them.
 */

import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import type { ClipResolver } from "../engine/motionScheduler";

export type ClipFetcher = (packId: string, signId: string) => Promise<SignClip>;

export class ClipStore implements ClipResolver {
  private readonly clips = new Map<string, SignClip>();
  private readonly missing = new Set<string>();
  private readonly inflight = new Map<string, Promise<void>>();
  /** Changes on every `clear`, so answers to older requests are dropped. */
  private generation = 0;

  constructor(
    private readonly fetchClip: ClipFetcher,
    private packId: string,
  ) {}

  setPack(packId: string): void {
    if (packId === this.packId) return;
    this.packId = packId;
    this.clear();
  }

  clear(): void {
    this.generation++;
    this.clips.clear();
    this.missing.clear();
    this.inflight.clear();
  }

  getClip(signId: string): SignClip | undefined {
    return this.clips.get(signId.toUpperCase());
  }

  isMissing(signId: string): boolean {
    return this.missing.has(signId.toUpperCase());
  }

  /** Loads every clip referenced by `score` (never rejects). */
  async ensureForScore(score: SignScore): Promise<void> {
    const ids = new Set<string>();
    for (const c of score.clauses) for (const t of c.tokens) if (t.kind === "sign") ids.add(t.sign_id.toUpperCase());
    await Promise.all([...ids].map((id) => this.ensure(id)));
  }

  ensure(signId: string): Promise<void> {
    const id = signId.toUpperCase();
    if (this.clips.has(id) || this.missing.has(id)) return Promise.resolve();
    const existing = this.inflight.get(id);
    if (existing) return existing;
    const generation = this.generation;
    const p = this.fetchClip(this.packId, id)
      .then((clip) => {
        if (generation !== this.generation) return;
        if (clip && clip.bone_tracks && Object.keys(clip.bone_tracks).length > 0) this.clips.set(id, clip);
        else this.missing.add(id);
      })
      .catch(() => {
        if (generation === this.generation) this.missing.add(id);
      })
      .finally(() => {
        if (this.inflight.get(id) === p) this.inflight.delete(id);
      });
    this.inflight.set(id, p);
    return p;
  }
}
