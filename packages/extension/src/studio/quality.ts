/**
 * Automated recording checks shown in Sign Studio.
 *
 * They measure the *recording* (hand tracking, trimming, joint speed), never
 * whether a sign is linguistically correct: only fluent signers can judge that.
 */

import type { SignClip } from "@youtube4all/sign-dsl";
import { type Side, armBones } from "@/core/engine/bones";
import { resolveStroke } from "@/core/engine/stroke";
import { angleBetween } from "@/core/math/quat";

export type IssueLevel = "problem" | "check";

export interface QualityIssue {
  level: IssueLevel;
  code: "tracking" | "short" | "long" | "speed";
  title: string;
  detail: string;
}

export interface TimeRange {
  start: number;
  end: number;
}

export interface ClipQuality {
  strokeMs: number;
  /** Share (0..1) of the stroke with a tracked signing hand; null for authored clips. */
  tracking: number | null;
  /** Clip-time ranges of the stroke in which the signing hand was not tracked. */
  untracked: TimeRange[];
  /** Fastest arm, wrist or head rotation between stroke keyframes (rad/s). */
  peakJointSpeed: number;
  issues: QualityIssue[];
}

export const LIMITS = {
  trackingProblem: 0.5,
  trackingCheck: 0.8,
  minStrokeMs: 250,
  maxStrokeMs: 3000,
  /** Same limit as the motion pipeline's QC (DEFAULT_MAX_ANGULAR_VELOCITY_RAD_S). */
  maxJointSpeed: 18,
} as const;

/** A frame counts as tracked when a hand keyframe lies within this distance. */
const KEY_REACH_MS = 50;

function signingSides(clip: SignClip): Side[] {
  const hand = clip.anchor_hand ?? "right";
  return hand === "both" ? ["right", "left"] : [hand];
}

function trackingOf(clip: SignClip, stroke: TimeRange): Pick<ClipQuality, "tracking" | "untracked"> {
  if (clip.source === "procedural") return { tracking: null, untracked: [] };
  const keys = signingSides(clip).map((s) => (clip.bone_tracks[armBones(s).hand] ?? []).map((k) => k.t_ms));
  const step = 1000 / clip.fps;
  const frames = Math.max(1, Math.round((stroke.end - stroke.start) / step));
  const untracked: TimeRange[] = [];
  let tracked = 0;
  for (let i = 0; i < frames; i++) {
    const t = stroke.start + (i + 0.5) * step;
    if (keys.every((ks) => ks.some((k) => Math.abs(k - t) <= KEY_REACH_MS))) {
      tracked++;
      continue;
    }
    const start = stroke.start + i * step;
    const end = Math.min(stroke.end, start + step);
    const last = untracked[untracked.length - 1];
    if (last && start - last.end < 1) last.end = end;
    else untracked.push({ start, end });
  }
  return { tracking: tracked / frames, untracked };
}

function peakJointSpeed(clip: SignClip, stroke: TimeRange): number {
  const arms = (["right", "left"] as const).flatMap((s) => {
    const b = armBones(s);
    return [b.upperArm, b.lowerArm, b.hand];
  });
  let peak = 0;
  for (const bone of ["head", "neck", ...arms]) {
    const track = clip.bone_tracks[bone] ?? [];
    for (let i = 1; i < track.length; i++) {
      const a = track[i - 1]!;
      const b = track[i]!;
      if (a.t_ms < stroke.start || b.t_ms > stroke.end || b.t_ms <= a.t_ms) continue;
      peak = Math.max(peak, (1000 * angleBetween(a.q, b.q)) / (b.t_ms - a.t_ms));
    }
  }
  return peak;
}

export function analyzeClip(clip: SignClip): ClipQuality {
  const w = resolveStroke(clip);
  const stroke = { start: w.start, end: w.end };
  const strokeMs = stroke.end - stroke.start;
  const { tracking, untracked } = trackingOf(clip, stroke);
  const speed = peakJointSpeed(clip, stroke);
  const issues: QualityIssue[] = [];

  if (tracking !== null && tracking < LIMITS.trackingCheck) {
    issues.push({
      level: tracking < LIMITS.trackingProblem ? "problem" : "check",
      code: "tracking",
      title: `Hand tracked for ${Math.round(tracking * 100)}% of the sign`,
      detail: "The gaps are filled in by interpolation, so the handshape may be wrong there.",
    });
  }
  if (strokeMs < LIMITS.minStrokeMs) {
    issues.push({
      level: tracking === null ? "check" : "problem",
      code: "short",
      title: `Only ${Math.round(strokeMs)} ms long`,
      detail: tracking === null ? "This sign may be too quick to read." : "The recording may be cut short.",
    });
  } else if (strokeMs > LIMITS.maxStrokeMs) {
    issues.push({
      level: "problem",
      code: "long",
      title: `${(strokeMs / 1000).toFixed(1)} s long`,
      detail: "The recording may not be trimmed to a single sign.",
    });
  }
  // Keyframe times are rounded to whole ms, which skews speeds by up to ~3%.
  if (speed > LIMITS.maxJointSpeed * 1.03) {
    issues.push({
      level: "check",
      code: "speed",
      title: `Joint speed peaks at ${speed.toFixed(0)} rad/s`,
      detail: `Above the ${LIMITS.maxJointSpeed} rad/s limit, which usually means tracking jitter.`,
    });
  }
  return { strokeMs, tracking, untracked, peakJointSpeed: speed, issues };
}
