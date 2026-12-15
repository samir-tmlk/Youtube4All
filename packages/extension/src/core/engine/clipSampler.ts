/**
 * Samples `.signclip.json` quaternion and scalar tracks at arbitrary times.
 *
 * Two interpolation modes are supported:
 *  - "slerp":   shortest-arc spherical interpolation between keyframes.
 *  - "hermite": non-uniform Catmull-Rom tangents fed into a cubic Hermite
 *               spline (C1-continuous through keyframes), renormalized.
 */

import type { QuaternionKeyframe, ScalarKeyframe, SignClip } from "@youtube4all/sign-dsl";
import {
  type Quat,
  alignHemisphere,
  clamp01,
  hermiteQuat,
  hermiteScalar,
  normalize,
  slerp,
} from "../math/quat";
import { type Pose, emptyPose } from "./pose";

export type InterpolationMode = "slerp" | "hermite";

/** Index of the last keyframe with `t_ms <= t` (or -1 if `t` precedes all keys). */
function findKey<T extends { t_ms: number }>(track: readonly T[], t: number): number {
  let lo = 0;
  let hi = track.length - 1;
  if (t < track[0]!.t_ms) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (track[mid]!.t_ms <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function sampleQuatTrack(
  track: readonly QuaternionKeyframe[],
  t: number,
  mode: InterpolationMode = "hermite",
): Quat {
  if (track.length === 0) return [0, 0, 0, 1];
  const i = findKey(track, t);
  if (i < 0) return normalize(track[0]!.q);
  if (i >= track.length - 1) return normalize(track[track.length - 1]!.q);
  const k1 = track[i]!;
  const k2 = track[i + 1]!;
  const span = k2.t_ms - k1.t_ms;
  const u = span > 0 ? clamp01((t - k1.t_ms) / span) : 1;
  const p1 = normalize(k1.q);
  const p2 = alignHemisphere(p1, normalize(k2.q));
  if (mode === "slerp" || track.length < 3) return slerp(p1, p2, u);

  const k0 = track[Math.max(0, i - 1)]!;
  const k3 = track[Math.min(track.length - 1, i + 2)]!;
  const p0 = alignHemisphere(p1, normalize(k0.q));
  const p3 = alignHemisphere(p2, normalize(k3.q));
  const m1 = tangent(p0, p2, k0.t_ms, k2.t_ms, span);
  const m2 = tangent(p1, p3, k1.t_ms, k3.t_ms, span);
  return hermiteQuat(p1, m1, p2, m2, u);
}

/** Catmull-Rom tangent scaled into the [0,1] parameter space of the current segment. */
function tangent(a: Quat, b: Quat, ta: number, tb: number, span: number): Quat {
  const dt = tb - ta;
  if (dt <= 0) return [0, 0, 0, 0];
  const s = span / dt;
  return [(b[0] - a[0]) * s, (b[1] - a[1]) * s, (b[2] - a[2]) * s, (b[3] - a[3]) * s];
}

export function sampleScalarTrack(
  track: readonly ScalarKeyframe[],
  t: number,
  mode: InterpolationMode = "hermite",
): number {
  if (track.length === 0) return 0;
  const i = findKey(track, t);
  if (i < 0) return track[0]!.v;
  if (i >= track.length - 1) return track[track.length - 1]!.v;
  const k1 = track[i]!;
  const k2 = track[i + 1]!;
  const span = k2.t_ms - k1.t_ms;
  const u = span > 0 ? clamp01((t - k1.t_ms) / span) : 1;
  if (mode === "slerp" || track.length < 3) return k1.v + (k2.v - k1.v) * u;
  const k0 = track[Math.max(0, i - 1)]!;
  const k3 = track[Math.min(track.length - 1, i + 2)]!;
  const m1 = k2.t_ms - k0.t_ms > 0 ? ((k2.v - k0.v) * span) / (k2.t_ms - k0.t_ms) : 0;
  const m2 = k3.t_ms - k1.t_ms > 0 ? ((k3.v - k1.v) * span) / (k3.t_ms - k1.t_ms) : 0;
  return clamp01(hermiteScalar(k1.v, m1, k2.v, m2, u));
}

/** Samples every track of a clip at clip-local time `tMs`. */
export function sampleClip(clip: SignClip, tMs: number, mode: InterpolationMode = "hermite"): Pose {
  const pose = emptyPose();
  const t = Math.max(0, Math.min(clip.duration_ms, tMs));
  for (const [bone, track] of Object.entries(clip.bone_tracks)) {
    if (track.length > 0) pose.bones[bone] = sampleQuatTrack(track, t, mode);
  }
  if (clip.expression_tracks) {
    for (const [name, track] of Object.entries(clip.expression_tracks)) {
      const v = sampleScalarTrack(track, t, mode);
      if (v > 1e-4) pose.expressions[name] = v;
    }
  }
  return pose;
}
