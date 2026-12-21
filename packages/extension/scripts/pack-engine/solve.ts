/**
 * Smooth local arm offsets that clear visible collisions and restore hand contact.
 *
 * Each solved bone gets one rotation (a rotation vector in degrees), left-multiplied onto its
 * keys with full weight inside a window of clip time and a smoothstep falloff around it, so the
 * rest of the sign keeps its recorded motion. The rotations minimise, over the whole playback
 * (with the way there and back):
 * - contact targets: at the reference's contact frames, each listed channel inside [lo, hi];
 * - visible overlaps deeper than `cap_m`, and a hand more than 1 cm into the other forearm;
 * - the size of the rotations, with a steep rise past `max_deg` per bone.
 * The search is a fixed Nelder-Mead schedule, so the same job always gives the same clip.
 */

import type { SignClip } from "@youtube4all/sign-dsl";
import { fromAxisAngle, multiply, normalize, smoothstep, type Quat, type Vec3 } from "@/core/math/quat";
import { AROUND_MS, CHANNELS, type Channel, type Frame, OVERLAP_KINDS, type Probe, VISIBLE_M } from "./probe";

export interface ContactTarget {
  channel: Channel;
  lo: number;
  hi: number;
}

export interface SolveJob {
  sign: string;
  /** The clip to change. */
  clip: SignClip;
  /** Where the contact frames come from (the clip before the repair); defaults to `clip`. */
  ref?: SignClip;
  bones: string[];
  targets: ContactTarget[];
  /** Overlaps deeper than this (m) are penalised. */
  cap_m: number;
  /** "targets": the window spans the reference's contact frames; "overlap": the clip's frames deeper than `cap_m`. */
  window: "targets" | "overlap";
  max_deg: number;
  falloff_ms: number;
  penalty: number;
  iterations: number;
  step_ms: number;
  /** A frame is a contact frame when the channel is within this (m) of its stroke minimum. */
  contact_band_m: number;
}

export interface SolveResult {
  clip: SignClip;
  offsets_deg: Record<string, [number, number, number]>;
  window_clip_ms: [number, number] | null;
  contact_frames: number;
  evaluations: number;
  cost: { before: number; after: number };
  /** How far past the smallest working rotations the result is (1: no margin was found). */
  margin: number;
}

const MARGIN_SCALES = [1.15, 1.3, 1.5];
const MARGIN_TOLERANCE = 1e-4;

/** Rotates each bone by its offset, fully inside `window` and fading out over `falloffMs`. */
export function applyOffsets(clip: SignClip, bones: string[], params: number[], window: [number, number], falloffMs: number): SignClip {
  const out = structuredClone(clip);
  bones.forEach((bone, i) => {
    const r = params.slice(3 * i, 3 * i + 3);
    const deg = Math.hypot(r[0]!, r[1]!, r[2]!);
    const track = out.bone_tracks[bone];
    if (deg < 1e-9 || !track) return;
    const axis: Vec3 = [r[0]! / deg, r[1]! / deg, r[2]! / deg];
    for (const key of track) {
      const t = key.t_ms;
      const outside = t < window[0] ? window[0] - t : t > window[1] ? t - window[1] : 0;
      const w = outside === 0 ? 1 : smoothstep(1 - outside / falloffMs);
      if (w <= 0) continue;
      key.q = normalize(multiply(fromAxisAngle(axis, (deg * w * Math.PI) / 180), key.q as Quat));
    }
  });
  return out;
}

interface Point {
  x: number[];
  fx: number;
}

/** Plain Nelder-Mead (reflection 1, expansion 2, contraction 0.5, shrink 0.5). */
export function nelderMead(f: (x: number[]) => number, x0: number[], step: number, iterations: number): Point {
  const n = x0.length;
  let simplex: Point[] = [x0, ...x0.map((_, i) => x0.map((v, j) => (i === j ? v + step : v)))].map((x) => ({ x, fx: f(x) }));
  for (let k = 0; k < iterations; k++) {
    simplex.sort((a, b) => a.fx - b.fx);
    const best = simplex[0]!;
    const worst = simplex[n]!;
    const second = simplex[n - 1]!;
    const centroid = x0.map((_, j) => simplex.slice(0, n).reduce((s, p) => s + p.x[j]!, 0) / n);
    const along = (c: number) => centroid.map((v, j) => v + c * (worst.x[j]! - v));
    const xr = along(-1);
    const fr = f(xr);
    if (fr < best.fx) {
      const xe = along(-2);
      const fe = f(xe);
      simplex[n] = fe < fr ? { x: xe, fx: fe } : { x: xr, fx: fr };
    } else if (fr < second.fx) {
      simplex[n] = { x: xr, fx: fr };
    } else {
      const xc = along(0.5);
      const fc = f(xc);
      if (fc < worst.fx) simplex[n] = { x: xc, fx: fc };
      else simplex = simplex.map((p, i) => (i === 0 ? p : ((x) => ({ x, fx: f(x) }))(p.x.map((v, j) => best.x[j]! + 0.5 * (v - best.x[j]!)))));
    }
    const spread = Math.max(...simplex.map((p) => Math.abs(p.fx - simplex[0]!.fx)));
    if (spread < 1e-10 && k > 30) break;
  }
  simplex.sort((a, b) => a.fx - b.fx);
  return simplex[0]!;
}

function deepest(frame: Frame): number {
  return Math.max(...OVERLAP_KINDS.map((k) => frame.overlaps[k].depth));
}

export function solve(probe: Probe, job: SolveJob): SolveResult {
  // Contact frames are matched by time between a playback without the way there and back and one
  // with it: both share the same times only when the step divides AROUND_MS.
  if (!(job.step_ms > 0) || AROUND_MS % job.step_ms !== 0) {
    throw new Error(`${job.sign}: step_ms must divide ${AROUND_MS} ms (got ${job.step_ms})`);
  }
  const ref = job.ref ?? job.clip;
  const refFrames = probe.play(ref, job.step_ms, 0);
  const contactTimes = new Set<number>();
  for (const { channel } of job.targets) {
    const stroke = refFrames.filter((f) => f.inStroke);
    const low = Math.min(...stroke.map((f) => f.channels[channel]));
    for (const f of stroke) if (f.channels[channel] <= low + job.contact_band_m) contactTimes.add(f.t);
  }
  let window: [number, number] | null = null;
  if (job.window === "targets") {
    const times = refFrames.filter((f) => contactTimes.has(f.t)).map((f) => f.tClip);
    if (times.length) window = [Math.min(...times), Math.max(...times)];
  } else {
    const times = probe.play(job.clip, job.step_ms).filter((f) => deepest(f) > job.cap_m).map((f) => f.tClip);
    if (times.length) window = [Math.min(...times), Math.max(...times)];
  }
  const params0 = new Array(3 * job.bones.length).fill(0);
  if (!window) {
    return { clip: job.clip, offsets_deg: {}, window_clip_ms: null, contact_frames: contactTimes.size, evaluations: 0, cost: { before: 0, after: 0 }, margin: 1 };
  }
  const win = window;
  let evaluations = 0;
  const cost = (p: number[]): number => {
    evaluations++;
    const frames = probe.play(applyOffsets(job.clip, job.bones, p, win, job.falloff_ms), job.step_ms);
    let error = 0;
    let n = 0;
    let penalty = 0;
    for (const f of frames) {
      if (contactTimes.has(f.t)) {
        for (const { channel, lo, hi } of job.targets) {
          const d = f.channels[channel];
          error += Math.max(0, d - hi) ** 2 + 4 * Math.max(0, lo - d) ** 2;
        }
        n++;
      }
      for (const k of OVERLAP_KINDS) penalty += Math.max(0, f.overlaps[k].depth - job.cap_m) ** 2;
      for (const c of ["right_on_left_forearm", "left_on_right_forearm"] as const) penalty += Math.max(0, -f.channels[c] - VISIBLE_M) ** 2;
    }
    let reg = p.reduce((s, v) => s + v * v, 0) * 2e-7;
    for (let i = 0; i < p.length; i += 3) reg += 1e-3 * Math.max(0, Math.hypot(p[i]!, p[i + 1]!, p[i + 2]!) - job.max_deg) ** 2;
    return error / Math.max(1, n) + job.penalty * penalty + reg;
  };
  const before = cost(params0);
  let best = nelderMead(cost, params0, 3, job.iterations);
  best = nelderMead(cost, best.x, 5, job.iterations);
  best = nelderMead(cost, best.x, 1, job.iterations);
  // The smallest rotations sit right at the edge of what works, and the engine's own arm
  // separation switches on discretely: step past the edge so the result does not hang on it.
  let x = best.x;
  let margin = 1;
  for (const scale of MARGIN_SCALES) {
    const scaled = best.x.map((v) => v * scale);
    if (cost(scaled) <= best.fx + MARGIN_TOLERANCE) {
      x = scaled;
      margin = scale;
      break;
    }
  }
  const round = (v: number) => Math.round(v * 1000) / 1000;
  return {
    clip: applyOffsets(job.clip, job.bones, x, win, job.falloff_ms),
    offsets_deg: Object.fromEntries(job.bones.map((bone, i) => [bone, x.slice(3 * i, 3 * i + 3).map(round) as [number, number, number]])),
    margin,
    window_clip_ms: [round(win[0]), round(win[1])],
    contact_frames: contactTimes.size,
    evaluations,
    cost: { before, after: cost(x) },
  };
}

export { CHANNELS };
