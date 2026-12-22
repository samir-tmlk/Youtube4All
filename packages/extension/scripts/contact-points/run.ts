/**
 * Trial: do signs that touch the body touch the right place, and can the arm be solved so they do?
 *
 *   node scripts/contact-points.mjs --out DIR [--signs MOM,DAD]
 *
 * For every sign of `CONTACTS`, plays its clip through the motion engine on the realistic avatar
 * and finds when the hand is meant to touch: its nearest approaches to the body point. Then it
 * - picks the point of the finger's (or palm's) surface that faces the body there,
 * - gives that point a path that reaches the body at every touch and stays on it while held, and
 *   keeps the recorded movement in between,
 * - solves shoulder, elbow and wrist for that path at every key of the clip, with the hand facing
 *   the way it was recorded.
 * Writes the corrected clips, a pack manifest and report.json to DIR.
 */

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { Quaternion, Vector3 } from "three";
import { armBones } from "@/core/engine/bones";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import type { Pose } from "@/core/engine/pose";
import { resolveStroke } from "@/core/engine/stroke";
import { type Quat, type Vec3, angleBetween, conjugate, fromAxisAngle, multiply, normalize, rotateVec, slerp, smoothstep, vAdd, vLength, vScale, vSub } from "@/core/math/quat";
import { CUE_START_MS, measure, OVERLAP_KINDS, Probe } from "../pack-engine/probe";
import { reach } from "./armSolve";
import { type BodyPoint, ContactBody, type HandPart, type MeshPoint, type Side } from "./points";

/**
 * What touches where. From descriptions of the signs: to be checked by a fluent signer.
 * HEAR is left out: the recording uses both hands and stays 20 cm from the ears.
 */
export const CONTACTS: Record<string, [HandPart, BodyPoint]> = {
  MOM: ["thumb", "chin"],
  DAD: ["thumb", "forehead"],
  GRANDMA: ["thumb", "chin"],
  GRANDPA: ["thumb", "forehead"],
  COW: ["thumb", "temple"],
  HORSE: ["thumb", "temple"],
  DONKEY: ["thumb", "temple"],
  EYE: ["index", "under_eye"],
  NOSE: ["index", "nose_tip"],
  MOUTH: ["index", "mouth"],
  LIPS: ["index", "mouth"],
  CHIN: ["index", "chin"],
  CHEEK: ["index", "cheek"],
  EAR: ["index", "ear"],
  THINK: ["index", "temple"],
  RED: ["index", "chin"],
  I: ["index", "chest"],
  WATER: ["index_side", "chin"],
  APPLE: ["index_knuckle", "cheek"],
  THANK_YOU: ["fingertips", "chin"],
  GOOD: ["fingertips", "chin"],
  FOOD: ["fingertips", "mouth"],
  FLOWER: ["fingertips", "nose_side"],
  KNOW: ["fingertips", "temple"],
  HEAD: ["fingertips", "temple"],
  FEEL: ["middle", "chest"],
  PLEASE: ["palm", "chest"],
  MINEMY: ["palm", "chest"],
};
/** These touch the chest anywhere and may slide over it, instead of meeting one point. */
const SLIDING = new Set(["PLEASE", "MINEMY", "FEEL", "I"]);

const PARTS: HandPart[] = ["thumb", "index", "middle", "index_knuckle", "palm"];
const STEP_MS = 10;
/** Within this (m) of a nearest approach the hand is meant to be touching: tracking noise is about this large. */
const HOLD_M = 0.012;
/** Another approach is a touch of its own when the hand came back this near (m) after leaving by `LEAVE_M`. */
const TAP_M = 0.035;
const LEAVE_M = 0.01;
/** Lead-in and lead-out times to try, shortest first. */
const FADES_MS = [120, 180, 260, 360, 500, 700];
/** Accepted top speed of the hand: this much above the recording (factor, and m/s). */
const SPEED_FACTOR = 1.25;
const SPEED_EXTRA = 0.25;
/**
 * Passes over the clip. The head and body of the avatar move a little with the arm, and the engine
 * keeps hands off the torso, so the target is read again and the arm solved again.
 */
const ROUNDS = 20;
/** Last passes, in which the touches are no longer smoothed. */
const SETTLE_ROUNDS = 6;
/** Passes this much (m) worse than the best still count as as good: later ones clear the body better. */
const CLOSE_M = 0.0005;
/** A solution that turns the arm more than this, or makes the hand this much faster than accepted, is not used. */
const MAX_TURN_DEG = 75;
const GOOD = { mean: 0.003, worst: 0.008, inside: 0.01 } as const;
const MAX_OVER_SPEED = 1.6;
const FINE_SPEED = 1.5;
/** Spacing of the arm keys (ms): one per frame at 60 frames per second. */
const KEY_MS = 16.7;
/** Contact points to try on the finger or palm, and how many of them get the wrist search. */
const CANDIDATES = 9;
const FINALISTS = 3;

interface Sample {
  t: number;
  tClip: number;
  pose: Pose;
}

/** The poses of one sign's stroke, as the overlay plays them. */
function play(clip: SignClip): Sample[] {
  const stroke = resolveStroke(clip);
  const length = Math.max(250, stroke.end - stroke.start);
  const scale = (stroke.end - stroke.start) / length;
  const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
  scheduler.addScore({
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: CUE_START_MS,
    cue_end_ms: CUE_START_MS + length,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens: [{ kind: "sign", sign_id: clip.sign_id, start_ms: CUE_START_MS, end_ms: CUE_START_MS + length, locus: "center", dominant_hand: clip.anchor_hand ?? "right" }],
      },
    ],
  });
  const out: Sample[] = [];
  for (let t = 0; t <= length; t += STEP_MS) out.push({ t, tClip: stroke.start + t * scale, pose: scheduler.sample(CUE_START_MS + t) });
  return out;
}

class Stage {
  private posed = new Set<string>();
  constructor(readonly body: ContactBody) {}

  pose(pose: Pose): void {
    for (const name of this.posed) if (!(name in pose.bones)) this.body.rig.getBone(name)?.quaternion.identity();
    this.posed = new Set(Object.keys(pose.bones));
    this.body.pose(pose);
  }

}

/** When the hand touches, and the path its contact point should take. */
interface Plan {
  hand: MeshPoint;
  /** Times (ms, on the sample grid) from the start of the first touch to the end of the last one. */
  from: number;
  to: number;
  /** Per sample: recorded contact point, where it should be, and whether it should be touching. */
  recorded: Vector3[];
  goal: Vector3[];
  surface: Vector3[];
  touching: boolean[];
  /** How the hand faces in the recording (world rotation). */
  facing: Quat[];
  touches: number;
}

const vec = (v: Vector3): Vec3 => [v.x, v.y, v.z];
const quat = (q: Quaternion): Quat => [q.x, q.y, q.z, q.w];
const NONE: Quat = [0, 0, 0, 1];
const meshOf = (target: BodyPoint) => (target === "chest" ? "outfit" : "face");
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);

/** Indices of the nearest approaches: every separate time the hand comes back to the body. */
function approaches(distance: number[]): number[] {
  const low = Math.min(...distance);
  const out: number[] = [];
  let best = -1;
  let high = Infinity;
  distance.forEach((d, i) => {
    if (d <= low + TAP_M && (best < 0 || d < distance[best]!)) best = i;
    high = best < 0 ? Infinity : i === best ? d : Math.max(high === Infinity ? d : high, d);
    if (best >= 0 && d > distance[best]! + LEAVE_M + HOLD_M) {
      if (out.at(-1) !== best) out.push(best);
      best = -1;
    }
  });
  if (best >= 0) out.push(best);
  return out.length ? out : [distance.indexOf(low)];
}

function plan(stage: Stage, samples: Sample[], side: Side, part: HandPart, target: BodyPoint, sliding: boolean, hand?: MeshPoint): Plan {
  const { body } = stage;
  const seen = (s: Sample, point: MeshPoint) => {
    stage.pose(s.pose);
    const at = body.place(point).position;
    return { at, surface: surfaceFor(stage, point, side, target, sliding) };
  };
  let point = hand;
  if (!point) {
    // The part of the finger that faces the body at the nearest approach.
    let nearest = Infinity;
    for (const s of samples) {
      stage.pose(s.pose);
      const to = body.at(side, target).position;
      const candidate = body.nearestOnHand(side, part, to);
      const d = body.place(candidate).position.distanceTo(to);
      if (d < nearest) [nearest, point] = [d, candidate];
    }
  }
  const track = samples.map((s) => seen(s, point!));
  const distance = track.map(({ at, surface }) => at.distanceTo(surface));
  const taps = approaches(distance);
  const base = samples.map((_, i) => {
    const next = taps.findIndex((t) => t >= i);
    if (next === 0) return distance[taps[0]!]!;
    if (next < 0) return distance[taps.at(-1)!]!;
    const [a, b] = [taps[next - 1]!, taps[next]!];
    return distance[a]! + ((distance[b]! - distance[a]!) * (i - a)) / (b - a);
  });
  const beyond = distance.map((d, i) => Math.max(0, d - base[i]!));
  const touching = beyond.map((e, i) => e < HOLD_M && taps.some((t) => beyond.slice(Math.min(i, t), Math.max(i, t) + 1).every((x) => x < HOLD_M)));
  const goal = track.map(({ at, surface }, i) => {
    // Small wobbles during a touch are noise: stay on the body, and leave real movement as it is.
    const e = beyond[i]! * smoothstep(Math.min(1, Math.max(0, beyond[i]! / HOLD_M - 1)));
    return surface.clone().addScaledVector(at.clone().sub(surface), distance[i]! > 1e-6 ? e / distance[i]! : 0);
  });
  return {
    hand: point!,
    from: samples[touching.indexOf(true)]!.t,
    to: samples[touching.lastIndexOf(true)]!.t,
    recorded: track.map((t) => t.at),
    goal,
    surface: track.map((t) => t.surface),
    touching,
    facing: samples.map((s) => {
      stage.pose(s.pose);
      return quat(body.rig.getBone(armBones(side).hand)!.getWorldQuaternion(new Quaternion()));
    }),
    touches: taps.length,
  };
}

/** Where on the body the hand point should be, in the current pose. */
function surfaceFor(stage: Stage, hand: MeshPoint, side: Side, target: BodyPoint, sliding: boolean): Vector3 {
  const { body } = stage;
  return sliding ? body.place(body.nearestOnBody(meshOf(target), body.place(hand).position)).position : body.at(side, target).position;
}

const share = (t: number, from: number, to: number, fade: number) => smoothstep(Math.max(0, 1 - Math.max(0, from - t, t - to) / fade));

/**
 * New rotations of upper arm, forearm and hand that bring the hand point to `goal` with the hand
 * turned to `facing` (world rotation). The direction of the palm is part of a sign, so it is the
 * hand's direction in space that is kept, not the bend of the wrist: the first case of McDonald
 * et al. The wrist then has one place to be, and the arm is solved for it.
 */
function armFor(stage: Stage, pose: Pose, side: Side, hand: MeshPoint, goal: Vector3, facing: Quat): Record<string, Quat> {
  stage.pose(pose);
  const names = armBones(side);
  const bone = (name: string) => stage.body.rig.getBone(name)!;
  const position = (name: string) => vec(bone(name).getWorldPosition(new Vector3()));
  const rotation = (name: string) => quat(bone(name).getWorldQuaternion(new Quaternion()));
  const parent = quat(bone(names.upperArm).parent!.getWorldQuaternion(new Quaternion()));
  const wrist = position(names.hand);
  // The hand is rigid: where its point will be, seen from the wrist, once it is turned.
  const fromWrist = rotateVec(multiply(facing, conjugate(rotation(names.hand))), vSub(vec(stage.body.place(hand).position), wrist));
  const solved = reach(
    { shoulder: position(names.upperArm), elbow: position(names.lowerArm), wrist, parent, upper: rotation(names.upperArm), lower: rotation(names.lowerArm), hinge: side === "right" ? [0, 1, 0] : [0, -1, 0] },
    wrist,
    vSub(vec(goal), fromWrist),
  );
  const fore = multiply(parent, multiply(solved.upper, solved.lower));
  return { [names.upperArm]: solved.upper, [names.lowerArm]: solved.lower, [names.hand]: normalize(multiply(conjugate(fore), facing)) };
}

const degrees = (a: Quat, b: Quat) => (angleBetween(a, b) * 180) / Math.PI;

/** Most that the hand may face another way than recorded: the direction of the palm is part of a sign. */
const MAX_FACING_DEG = 20;
const NEIGHBOURS = [-1, 0, 1].flatMap((a) => [-1, 0, 1].flatMap((b) => [-1, 0, 1].map((c) => [a, b, c] as Vec3))).filter((n) => n.some(Boolean));
/** Depth (m) that skin gives way, and what turning the hand, wrist and arm costs (m per degree). */
const SOFT_M = 0.003;
const FACING_COST = 0.00015;
const WRIST_COST = 0.00005;
const ARM_COST = 0.00003;
/** Wrists bend this far from the recorded pose without looking forced (degrees). */
const EASY_WRIST_DEG = 25;

/** A turn in space given as a rotation vector in degrees. */
function spin(v: Vec3): Quat {
  const angle = vLength(v);
  return angle < 1e-9 ? NONE : fromAxisAngle(vScale(v, 1 / angle), (angle * Math.PI) / 180);
}

/** What the plan needs to know about one moment. */
interface Moment {
  pose: Pose;
  goal: Vector3;
  /** How the hand faced in the recording. */
  facing: Quat;
}

/**
 * The least turn of the hand that keeps the rest of it out of the body while the contact stays in
 * place, at all the given moments of the touch. McDonald et al. leave this freedom to the animator.
 */
function chooseFacing(stage: Stage, moments: Moment[], side: Side, hand: MeshPoint, target: BodyPoint, search: boolean): { cost: number; turn: Vec3 } {
  const names = armBones(side);
  const cost = (turn: Vec3, limit: number): number => {
    let sum = vLength(turn) * FACING_COST;
    for (const { pose, goal, facing } of moments) {
      if (sum >= limit) break;
      const next = armFor(stage, pose, side, hand, goal, multiply(spin(turn), facing));
      const was = (name: string) => (pose.bones[name] ?? NONE) as Quat;
      sum += (degrees(was(names.upperArm), next[names.upperArm]!) + degrees(was(names.lowerArm), next[names.lowerArm]!)) * ARM_COST;
      sum += Math.max(0, degrees(was(names.hand), next[names.hand]!) - EASY_WRIST_DEG) * WRIST_COST;
      stage.pose({ ...pose, bones: { ...pose.bones, ...next } });
      sum += Math.max(0, stage.body.handDepth(side, meshOf(target)).depth - SOFT_M);
      sum += stage.body.place(hand).position.distanceTo(goal);
    }
    return sum;
  };
  let best = { cost: cost([0, 0, 0], Infinity), turn: [0, 0, 0] as Vec3 };
  if (!search) return best;
  for (const step of [8, 4, 2]) {
    for (let moved = true; moved; ) {
      moved = false;
      const from = best.turn;
      for (const n of NEIGHBOURS) {
        const turn = vAdd(from, vScale(n, step));
        if (vLength(turn) > MAX_FACING_DEG) continue;
        const c = cost(turn, best.cost);
        if (c < best.cost - 1e-6) {
          best = { cost: c, turn };
          moved = true;
        }
      }
    }
  }
  return best;
}

/** Adds keys to the arm where the clip has few, so that the arm can follow a path between them. */
function densify(clip: SignClip, bones: string[]): SignClip {
  const out = structuredClone(clip);
  for (const bone of bones) {
    const track = out.bone_tracks[bone];
    if (!track) continue;
    out.bone_tracks[bone] = track.flatMap((key, i) => {
      const next = track[i + 1];
      if (!next) return [key];
      const parts = Math.max(1, Math.round((next.t_ms - key.t_ms) / KEY_MS));
      return Array.from({ length: parts }, (_, k) => ({
        ...key,
        t_ms: Math.round(key.t_ms + ((next.t_ms - key.t_ms) * k) / parts),
        q: slerp(key.q as Quat, next.q as Quat, k / parts),
      }));
    });
  }
  return out;
}

/** Turns every key of the arm so that the hand point follows the planned path, facing as recorded but for `turn`. */
function follow(stage: Stage, clip: SignClip, p: Plan, side: Side, target: BodyPoint, sliding: boolean, turn: Vec3, fade: number): SignClip {
  const names = armBones(side);
  const arm = [names.upperArm, names.lowerArm, names.hand];
  const stroke = resolveStroke(clip);
  const scale = (stroke.end - stroke.start) / Math.max(250, stroke.end - stroke.start);
  const time = (tClip: number) => Math.min(p.goal.length - 1, Math.max(0, (tClip - stroke.start) / scale / STEP_MS));
  const recorded = densify(clip, arm);
  let out = recorded;
  let best = { left: Infinity, clip: out };
  /** Per key: the smallest error so far, the rotations that gave it, and how boldly to go on from there. */
  const keys = new Map<number, { error: number; arm: Quat[]; step: number }>();
  /** Moves the path out of the body where the hand passes through it on its way to or from a touch. */
  const clear = p.goal.map(() => new Vector3());
  for (let round = 0; round < ROUNDS; round++) {
    const samples = play(out);
    const next = structuredClone(out);
    let left = 0;
    const [upper, lower, wrist] = arm.map((b) => new Map((next.bone_tracks[b] ?? []).map((k) => [k.t_ms, k])));
    for (const [t, key] of upper!) {
      const i = Math.round(time(t));
      const w = share(i * STEP_MS, p.from, p.to, fade);
      const own = [key, lower!.get(t), wrist!.get(t)];
      if (w <= 0 || own.some((k) => !k)) continue;
      const { pose } = samples[i]!;
      stage.pose(pose);
      if (!p.touching[i]) {
        const { depth, out: way } = stage.body.handDepth(side, meshOf(target));
        if (depth > SOFT_M) clear[i]!.addScaledVector(way, depth - SOFT_M / 2);
      }
      const surface = surfaceFor(stage, p.hand, side, target, sliding);
      const goal = p.recorded[i]!.clone().lerp(surface.add(p.goal[i]!).sub(p.surface[i]!), w).add(clear[i]!);
      const error = stage.body.place(p.hand).position.distanceTo(goal);
      if (p.touching[i]) left = Math.max(left, error);
      const known = keys.get(t);
      if (known && round > 1 && error > known.error * 1.2 + 0.001) {
        // The engine did not let the arm go there (its limits, or the body in the way): back, and more gently.
        known.step *= 0.5;
        // From now on compared with what is possible here, which changes as the head follows the hand.
        known.error = 0.5 * (known.error + error);
        own.forEach((k, n) => (k!.q = known.arm[n]!));
        continue;
      }
      // Boldly again once it works.
      const step = !known ? 1 : error < known.error ? Math.min(1, known.step * 1.6) : known.step;
      if (!known || error < known.error) keys.set(t, { error, arm: own.map((k) => k!.q as Quat), step });
      const wanted = armFor(stage, pose, side, p.hand, goal, multiply(slerp(NONE, spin(turn), w), p.facing[i]!));
      own.forEach((k, n) => {
        // The engine adds its own corrections to the clip: change the clip by what is missing in the pose.
        const change = multiply(wanted[arm[n]!]!, conjugate((pose.bones[arm[n]!] ?? NONE) as Quat));
        k!.q = normalize(multiply(slerp(NONE, change, step), k!.q as Quat));
      });
    }
    if (round >= ROUNDS - SETTLE_ROUNDS && left <= best.left + CLOSE_M) best = { left: Math.min(left, best.left), clip: out };
    smoothPath(clear, p.touching);
    evenOut(next, recorded, arm, (t) => round < ROUNDS - SETTLE_ROUNDS || !p.touching[Math.round(time(t))]);
    out = next;
  }
  return best.clip;
}

/**
 * Smooths what was added to the recording over neighbouring keys: each key is solved on its own,
 * and small differences between them would make the arm tremble. The recording itself is not smoothed.
 */
function evenOut(clip: SignClip, recorded: SignClip, bones: string[], where: (t: number) => boolean): void {
  for (const bone of bones) {
    const track = clip.bone_tracks[bone] ?? [];
    const base = recorded.bone_tracks[bone] ?? [];
    const added = track.map((k, i) => multiply(k.q as Quat, conjugate(base[i]!.q as Quat)));
    track.forEach((k, i) => {
      if (!where(k.t_ms) || i === 0 || i === track.length - 1) return;
      const around = slerp(added[i - 1]!, added[i + 1]!, 0.5);
      k.q = normalize(multiply(slerp(added[i]!, around, 0.5), base[i]!.q as Quat));
    });
  }
}

/** Evens out the detours, which start and end at the touches. */
function smoothPath(path: Vector3[], fixed: boolean[]): void {
  for (let pass = 0; pass < 4; pass++) {
    const before = path.map((v) => v.clone());
    path.forEach((v, i) => {
      if (fixed[i]) v.set(0, 0, 0);
      else v.multiplyScalar(0.5).addScaledVector(before[i - 1] ?? before[i]!, 0.25).addScaledVector(before[i + 1] ?? before[i]!, 0.25);
    });
  }
}

interface Result {
  /** Distance to the body over the frames where the hand should touch (m). */
  mean: number;
  worst: number;
  /** Share of those frames within 5 mm. */
  held: number;
  /** Deepest that any part of the hand goes into the body in the whole stroke (m). */
  inside: number;
  speed: number;
}

function assess(stage: Stage, clip: SignClip, p: Plan, side: Side, target: BodyPoint, sliding: boolean): Result {
  const gaps: number[] = [];
  let inside = 0;
  let speed = 0;
  let last: Vector3 | null = null;
  play(clip).forEach((s, i) => {
    stage.pose(s.pose);
    const at = stage.body.place(p.hand).position;
    if (p.touching[i]) {
      gaps.push(at.distanceTo(surfaceFor(stage, p.hand, side, target, sliding)));
    }
    if (i % 3 === 0) inside = Math.max(inside, stage.body.handDepth(side, meshOf(target)).depth);
    if (last) speed = Math.max(speed, (at.distanceTo(last) * 1000) / STEP_MS);
    last = at;
  });
  return { mean: mean(gaps), worst: Math.max(...gaps), held: gaps.filter((g) => g <= 0.005).length / gaps.length, inside, speed };
}

const mm = (m: number) => Math.round(m * 10000) / 10;

export function main(args: string[]): void {
  const option = (name: string) => (args.includes(`--${name}`) ? args[args.indexOf(`--${name}`) + 1] : undefined);
  const pack = resolve(option("pack") ?? "../../packs/asl-starter");
  const out = resolve(option("out") ?? "dist/contact-points");
  const avatar = resolve("../../packs/asl-starter/avatars/woman-a.glb");
  const manifest = JSON.parse(readFileSync(join(pack, "manifest.json"), "utf8"));
  const wanted = option("signs")?.split(",") ?? Object.keys(CONTACTS);
  /** Another set of clips to measure in the same way, e.g. an earlier version of the correction. */
  const compare = option("compare");
  const stage = new Stage(new ContactBody(avatar));
  const probe = new Probe(avatar);
  mkdirSync(join(out, "clips"), { recursive: true });

  const report: Record<string, unknown> = {};
  for (const sign of wanted) {
    const [part, target] = CONTACTS[sign]!;
    const sliding = SLIDING.has(sign);
    const entry = manifest.signs.find((s: { sign_id: string }) => s.sign_id === sign);
    const read = (dir: string) => JSON.parse(readFileSync(join(dir, entry.clip_path), "utf8")) as SignClip;
    const clip = read(pack);
    const side: Side = clip.anchor_hand === "left" ? "left" : "right";
    const samples = play(clip);
    let p = plan(stage, samples, side, part, target, sliding);
    // Any point of the part may make the contact: take the one that needs the least turning and
    // leaves the hand outside the body.
    const moments = (q: Plan) => {
      const on = q.touching.flatMap((t, i) => (t ? [i] : []));
      return [...new Set([0, 0.25, 0.5, 0.75, 1].map((f) => on[Math.floor(f * (on.length - 1))]!))].map((i) => ({ pose: samples[i]!.pose, goal: q.goal[i]!, facing: q.facing[i]! }));
    };
    stage.pose(samples[p.touching.indexOf(true)]!.pose);
    const options = [p.hand, ...stage.body.spread(side, part, CANDIDATES)].map((point) => {
      const q = plan(stage, samples, side, part, target, sliding, point);
      return { q, cost: chooseFacing(stage, moments(q), side, point, target, false).cost };
    });
    const best = options
      .sort((a, b) => a.cost - b.cost)
      .slice(0, FINALISTS)
      .map(({ q }) => ({ q, ...chooseFacing(stage, moments(q), side, q.hand, target, true) }))
      .sort((a, b) => a.cost - b.cost)[0]!;
    p = best.q;
    const { turn } = best;
    const on = p.touching.flatMap((t, i) => (t ? [i] : []));
    const at = samples[on[Math.floor(on.length / 2)]!]!;
    const before = assess(stage, clip, p, side, target, sliding);

    const limit = Math.max(before.speed * SPEED_FACTOR, before.speed + SPEED_EXTRA);
    let chosen: { clip: SignClip; result: Result; fade: number } | null = null;
    for (const fade of FADES_MS) {
      const fixed = follow(stage, clip, p, side, target, sliding, turn, fade);
      const result = assess(stage, fixed, p, side, target, sliding);
      const good = (x: Result) => x.mean <= GOOD.mean && x.worst <= GOOD.worst && x.inside <= GOOD.inside;
      if (!chosen || (good(result) && !good(chosen.result)) || (good(result) === good(chosen.result) && result.speed < chosen.result.speed - 0.02)) chosen = { clip: fixed, result, fade };
      if (result.speed <= limit && good(result)) break;
    }
    const names = armBones(side);
    let { clip: fixed, result: after } = chosen!;
    const { fade } = chosen!;
    const turned = [names.upperArm, names.lowerArm, names.hand].map((b) =>
      Math.max(0, ...(clip.bone_tracks[b] ?? []).map((k) => (angleBetween(k.q as Quat, fixed.bone_tracks[b]!.find((f) => f.t_ms === k.t_ms)!.q as Quat) * 180) / Math.PI)),
    );
    const problems = [
      after.mean > GOOD.mean || after.worst > GOOD.worst ? `off by ${mm(after.mean)} (${mm(after.worst)}) mm` : "",
      after.inside > GOOD.inside ? `${mm(after.inside)} mm inside` : "",
      Math.max(...turned) > MAX_TURN_DEG ? `arm turned ${Math.round(Math.max(...turned))} degrees` : "",
      after.speed > Math.max(FINE_SPEED, limit * MAX_OVER_SPEED) ? `${after.speed.toFixed(1)} m/s` : "",
    ].filter(Boolean);
    const solved = problems.length === 0;
    if (!solved) [fixed, after] = [clip, before];
    stage.pose(at.pose);
    const place = stage.body.at(side, target).position;
    const parts = Object.fromEntries([...new Set([part, ...PARTS])].map((h) => [h, mm(stage.body.place(stage.body.nearestOnHand(side, h, place)).position.distanceTo(place))]));
    // How differently the hand faces while it touches.
    const facing = Math.round(
      Math.max(
        ...play(fixed).map((s, i) => {
          stage.pose(s.pose);
          return p.touching[i] ? degrees(p.facing[i]!, quat(stage.body.rig.getBone(names.hand)!.getWorldQuaternion(new Quaternion()))) : 0;
        }),
      ),
    );
    const checks = [clip, fixed].map((c) => measure(probe, c));
    const numbers = (r: Result) => ({ mean_mm: mm(r.mean), worst_mm: mm(r.worst), held: Math.round(r.held * 100) / 100, inside_mm: mm(r.inside), top_speed: Math.round(r.speed * 100) / 100 });
    const earlier = compare ? numbers(assess(stage, read(compare), p, side, target, sliding)) : undefined;
    report[sign] = {
      part,
      target,
      sliding,
      side,
      solved,
      problems,
      touches: p.touches,
      touching_ms: p.touching.filter(Boolean).length * STEP_MS,
      at_ms: at.t,
      fade_ms: fade,
      facing_deg: facing,
      before: numbers(before),
      ...(earlier ? { earlier } : {}),
      after: numbers(after),
      hand_parts_mm: parts,
      turned_deg: turned.map((d) => Math.round(d * 10) / 10),
      overlap_mm: Object.fromEntries(OVERLAP_KINDS.map((k) => [k, checks.map((c) => mm(c.overlaps[k].depth_m))])),
    };
    writeFileSync(join(out, entry.clip_path), `${JSON.stringify(fixed)}\n`);
    const line = (r: ReturnType<typeof numbers>) => `${String(r.mean_mm).padStart(5)} mean ${String(r.worst_mm).padStart(5)} worst ${String(Math.round(r.held * 100)).padStart(3)}% in ${r.inside_mm} v ${r.top_speed}`;
    console.log(`${sign.padEnd(10)} x${p.touches} ${String(p.touching.filter(Boolean).length * STEP_MS).padStart(4)}ms | ${line(numbers(before))} |${earlier ? ` ${line(earlier)} |` : ""} ${line(numbers(after))} | ${solved ? "" : `NOT USED: ${problems.join(", ")} `}fade ${fade} facing ${facing} deg ${turned.map((d) => d.toFixed(0)).join(",")}`);
  }
  writeFileSync(join(out, "report.json"), `${JSON.stringify(report, null, 1)}\n`);
  const signs = manifest.signs.filter((s: { sign_id: string }) => wanted.includes(s.sign_id));
  writeFileSync(join(out, "manifest.json"), `${JSON.stringify({ ...manifest, signs }, null, 1)}\n`);
}
