/**
 * Gloss debugger snapshot: a serializable view of what the engine is doing
 * around the current video time. Built by the content script on request from
 * the side panel (`tabs.sendMessage`), so nothing is computed while the panel
 * is closed.
 */

import type { DominantHand, NonManualMarkers, SpatialLocus } from "@youtube4all/sign-dsl";
import type { ActiveInfo, MotionScheduler } from "./engine/motionScheduler";
import type { StrokeSource } from "./engine/stroke";
import type { TranslationMode } from "./settings";

export interface DebugSegment {
  cueId: string;
  start: number;
  end: number;
  label: string;
  kind: "clip" | "fingerspell";
  locus: SpatialLocus;
  hand: DominantHand;
  /** Lexical sign replaced by fingerspelling because its clip is unavailable. */
  fallback: boolean;
  /** How the clip's played window was chosen (clips only). */
  stroke: StrokeSource | null;
  /** Played clip-time window [start, end] in ms (clips only). */
  clipWindow: [number, number] | null;
  clipDurationMs: number | null;
}

export interface DebugClause {
  cueId: string;
  start: number;
  end: number;
  nm: NonManualMarkers;
}

export interface DebugSnapshot {
  videoId: string | null;
  nowMs: number;
  playing: boolean;
  playbackRate: number;
  mode: TranslationMode;
  status: string;
  active: ActiveInfo | null;
  segments: DebugSegment[];
  clauses: DebugClause[];
  /** Last scheduled time (ms) or null when nothing is scheduled. */
  scheduledUntilMs: number | null;
}

export interface SnapshotInput {
  scheduler: MotionScheduler;
  videoId: string | null;
  nowMs: number;
  playing: boolean;
  playbackRate: number;
  mode: TranslationMode;
  status: string;
  /** Visible window around `nowMs`: [now - before, now + after]. */
  beforeMs?: number;
  afterMs?: number;
}

export function buildDebugSnapshot(input: SnapshotInput): DebugSnapshot {
  const before = input.beforeMs ?? 4000;
  const after = input.afterMs ?? 12000;
  const lo = input.nowMs - before;
  const hi = input.nowMs + after;
  const segments: DebugSegment[] = input.scheduler
    .getSegments()
    .filter((s) => s.end >= lo && s.start <= hi)
    .map((s) => ({
      cueId: s.cueId,
      start: s.start,
      end: s.end,
      label: s.label,
      kind: s.kind,
      locus: s.locus,
      hand: s.hand,
      fallback: s.fallback,
      stroke: s.window?.source ?? null,
      clipWindow: s.window ? [s.window.start, s.window.end] : null,
      clipDurationMs: s.clip?.duration_ms ?? null,
    }));
  const clauses: DebugClause[] = input.scheduler
    .getClauses()
    .filter((c) => c.end >= lo && c.start <= hi)
    .map((c) => ({ cueId: c.cueId, start: c.start, end: c.end, nm: { ...c.nm } }));
  const last = input.scheduler.lastScheduledMs();
  return {
    videoId: input.videoId,
    nowMs: input.nowMs,
    playing: input.playing,
    playbackRate: input.playbackRate,
    mode: input.mode,
    status: input.status,
    active: input.scheduler.describe(input.nowMs),
    segments,
    clauses,
    scheduledUntilMs: Number.isFinite(last) ? last : null,
  };
}
