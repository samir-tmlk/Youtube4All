/**
 * Finds the joint angles of a letter: close to the angles it was described
 * with, its contacts made, no finger inside another, every joint within its
 * natural range. Damped least squares from several starting points.
 */

import {
  type FingerAngles,
  type HandAngles,
  type HandSegment,
  type ThumbAngles,
  handBones,
  handOverlaps,
  handSegments,
} from "../../src/core/engine/handModel";
import type { FingerName } from "../../src/core/engine/bones";
import { type Vec3, lerp, vAdd, vLength, vScale, vSub } from "../../src/core/math/quat";
import type { Goal, Letter, Spot } from "./letters";

const FINGER_LIMITS: readonly [number, number][] = [[-5, 92], [-20, 20], [0, 108], [0, 68]];
const THUMB_LIMITS: readonly [number, number][] = [[-12, 85], [0, 70], [-35, 45], [-5, 60], [-15, 75]];
/** Degrees a joint may stray for the same cost as a contact missed by 1 mm. */
const FINGER_EASE = [12, 2.5, 12, 10];
const THUMB_EASE = [25, 25, 25, 25, 30];
const ORDER: readonly FingerName[] = ["Index", "Middle", "Ring", "Little", "Thumb"];
/** Soft tissue gives way this much before it counts as an overlap (m). */
const SOFT = 0.0008;

const pack = (h: HandAngles): number[] => [...h.index, ...h.middle, ...h.ring, ...h.little, ...h.thumb];
const unpack = (x: readonly number[]): HandAngles => ({
  index: x.slice(0, 4) as unknown as FingerAngles,
  middle: x.slice(4, 8) as unknown as FingerAngles,
  ring: x.slice(8, 12) as unknown as FingerAngles,
  little: x.slice(12, 16) as unknown as FingerAngles,
  thumb: x.slice(16, 21) as unknown as ThumbAngles,
});

const LIMITS = [...ORDER.slice(0, 4).flatMap(() => FINGER_LIMITS), ...THUMB_LIMITS];
const clampAll = (x: number[]) => x.map((v, i) => Math.min(LIMITS[i]![1], Math.max(LIMITS[i]![0], v)));

function find(segments: readonly HandSegment[], [finger, joint, along]: Spot): { seg: HandSegment; center: Vec3; skin: Vec3 } {
  const seg = segments.find((s) => s.finger === finger && s.joint === joint)!;
  const [a, b] = seg.line;
  const center: Vec3 = [lerp(a[0], b[0], along), lerp(a[1], b[1], along), lerp(a[2], b[2], along)];
  return { seg, center, skin: vAdd(center, vScale(seg.pad, seg.radius)) };
}

/** How far a goal is from being met, in millimeters. */
export function goalErrors(goal: Goal, segments: readonly HandSegment[]): number[] {
  const mm = (v: Vec3) => v.map((c) => c * 1000);
  if ("touch" in goal) {
    const [a, b] = goal.touch.map((s) => find(segments, s)) as [ReturnType<typeof find>, ReturnType<typeof find>];
    return [1000 * (vLength(vSub(a.center, b.center)) - a.seg.radius - b.seg.radius - (goal.gap ?? 0))];
  }
  if ("pinch" in goal) {
    const [a, b] = goal.pinch.map((s) => find(segments, s)) as [ReturnType<typeof find>, ReturnType<typeof find>];
    const apart = vLength(vSub(a.center, b.center)) - a.seg.radius - b.seg.radius;
    return [1000 * (apart - (goal.gap ?? 0)), ...mm(vSub(a.skin, b.skin)).map((c) => (goal.gap ? 0 : 0.25 * c)), ...vAdd(a.seg.pad, b.seg.pad).map((c) => 1.5 * c)];
  }
  if ("point" in goal) return vSub(find(segments, goal.point).seg.along, vScale(goal.dir, 1 / vLength(goal.dir))).map((c) => 10 * (goal.weight ?? 1) * c);
  return mm(vSub(find(segments, goal.at).center, goal.place)).map((c) => 0.5 * c);
}

export function solveLetter(letter: Letter): { hand: HandAngles; cost: number } {
  const wish = pack(letter);
  const ease = ORDER.flatMap((f) => (f === "Thumb" ? THUMB_EASE : FINGER_EASE).map((e, i) => (f !== "Thumb" && i === 1 ? e : e * (letter.loose?.[f] ?? 1))));
  const residuals = (x: number[]): number[] => {
    const segments = handSegments(handBones(unpack(x)));
    // One row per pair that could collide keeps the problem the same size throughout.
    const overlap = new Map(handOverlaps(segments).map((o) => [o.parts, o.depth]));
    const pairs = allPairs(segments).map((p) => 2000 * Math.max(0, (overlap.get(p) ?? 0) - SOFT));
    return [...letter.goals.flatMap((g) => goalErrors(g, segments)), ...pairs, ...x.map((v, i) => (v - wish[i]!) / ease[i]!)];
  };
  let best = { x: wish, cost: Infinity };
  // Other ways round for the thumb: the first guess can be on the wrong side of a finger.
  for (const [out, down, bend] of [[0, 0, 0], [-15, 10, 0], [15, 10, 0], [0, 18, 20], [0, -20, 0], [-15, -10, 25], [10, 20, -15]] as const) {
    const start = [...wish];
    start[16]! += out;
    start[17]! += down;
    start[19]! += bend;
    const found = descend(clampAll(start), residuals, clampAll);
    if (found.cost < best.cost) best = found;
  }
  return { hand: unpack(best.x.map((v) => Math.round(v * 10) / 10)), cost: best.cost };
}

let pairNames: string[] | null = null;
function allPairs(segments: readonly HandSegment[]): string[] {
  if (!pairNames) {
    const names = segments.map((s) => `${s.finger}${s.joint}`);
    pairNames = names.flatMap((a, i) => [...names.slice(i + 1).map((b) => `${a}/${b}`), `${a}/palm`]);
  }
  return pairNames;
}

/** For the derivatives; angles are in degrees. */
const STEP = 0.05;

/** Levenberg-Marquardt with numerical derivatives. */
export function descend(start: number[], residuals: (x: number[]) => number[], clampAll = (x: number[]) => x): { x: number[]; cost: number } {
  const sum = (r: number[]) => r.reduce((s, v) => s + v * v, 0);
  let x = start;
  let r = residuals(x);
  let cost = sum(r);
  let damping = 0.01;
  for (let step = 0; step < 120 && damping < 1e6; step++) {
    const J = x.map((_, i) => {
      const y = [...x];
      y[i]! += STEP;
      return residuals(y).map((v, k) => (v - r[k]!) / STEP);
    });
    const A = J.map((a) => J.map((b) => a.reduce((s, v, k) => s + v * b[k]!, 0)));
    const g = J.map((a) => a.reduce((s, v, k) => s + v * r[k]!, 0));
    let moved = false;
    while (damping < 1e6) {
      const d = solveLinear(A.map((row, i) => row.map((v, j) => (i === j ? v * (1 + damping) + 1e-9 : v))), g);
      const next = clampAll(x.map((v, i) => v - d[i]!));
      const nr = residuals(next);
      const nc = sum(nr);
      if (nc < cost) {
        moved = cost - nc > 1e-5 * cost;
        x = next;
        r = nr;
        cost = nc;
        damping = Math.max(1e-6, damping / 4);
        break;
      }
      damping *= 4;
    }
    if (!moved) break;
  }
  return { x, cost };
}

function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let i = c + 1; i < n; i++) if (Math.abs(M[i]![c]!) > Math.abs(M[p]![c]!)) p = i;
    [M[c], M[p]] = [M[p]!, M[c]!];
    for (let i = c + 1; i < n; i++) {
      const f = M[i]![c]! / M[c]![c]!;
      for (let j = c; j <= n; j++) M[i]![j]! -= f * M[c]![j]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) x[i] = (M[i]![n]! - M[i]!.slice(i + 1, n).reduce((s, v, j) => s + v * x[i + 1 + j]!, 0)) / M[i]![i]!;
  return x;
}
