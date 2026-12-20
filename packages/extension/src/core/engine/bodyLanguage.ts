/**
 * Everything a signer's body does besides the arms: the torso and shoulders
 * follow the hands, the eyes hold contact with the viewer while the head moves,
 * and small idle movements (breathing, sway, blinks) never stop.
 *
 * All of it is a function of the pose and the video time, so any moment can be
 * drawn on its own. The torso carries the arms and the head along, and raised
 * shoulders are compensated in the arm: where hands touch each other, the body
 * or the face does not change.
 */

import { type Quat, IDENTITY, clamp, clamp01, conjugate, fromEuler, multiply, rotateVec, slerp, smoothstep, vLength, vSub } from "../math/quat";
import { type Side, armBones } from "./bones";
import { solveArmIk } from "./ik";
import { palmPosition, worldTransform } from "./kinematics";
import type { Pose } from "./pose";

type Bones = Pose["bones"];

const SIDES = ["right", "left"] as const;
/** How a turn of the torso is shared along the spine. */
const SPINE_SHARE = { spine: 0.3, chest: 0.35, upperChest: 0.35 } as const;
export const EYE_BONES = ["leftEye", "rightEye"] as const;

// --- torso and shoulders follow the hands -----------------------------------

/** What the arms ask of the body. Angles in radians. */
export interface Posture {
  /** Forward lean. */
  pitch: number;
  /** Turn towards the signer's left. */
  yaw: number;
  /** Bend towards the signer's left. */
  roll: number;
  raiseRight: number;
  raiseLeft: number;
  reachRight: number;
  reachLeft: number;
  /** 1 when a hand is at the face: the head then stays with the torso. */
  atFace: number;
}

export const POSTURE_KEYS = ["pitch", "yaw", "roll", "raiseRight", "raiseLeft", "reachRight", "reachLeft", "atFace"] as const satisfies readonly (keyof Posture)[];

/** Center of the face above the head joint (m). */
const FACE_ABOVE_HEAD_JOINT_M = 0.08;
/** Palm-to-face distances between which the head gets tied to the torso. */
const FACE_NEAR_M = 0.3;
const FACE_FAR_M = 0.46;

/** Below the waist and close to the body, a hand asks nothing of the torso. */
const RAISED_ABOVE_Y_M = 0.96;
const REACHING_BEYOND_Z_M = 0.31;

/** Reads the posture from where the palms are. `rest` is the idle pose. */
export function postureOf(bones: Bones, rest: Bones): Posture {
  const head = worldTransform("head", bones).position;
  head[1] += FACE_ABOVE_HEAD_JOINT_M;
  const side = (s: Side) => {
    const palm = palmPosition(s, bones);
    const dx = palm[0] - palmPosition(s, rest)[0];
    return { dx, dy: Math.max(0, palm[1] - RAISED_ABOVE_Y_M), dz: Math.max(0, palm[2] - REACHING_BEYOND_Z_M), face: vLength(vSub(palm, head)) };
  };
  const r = side("right");
  const l = side("left");
  const raise = (dy: number) => 0.15 * smoothstep((dy - 0.15) / 0.65);
  // Reaching across the body pulls the shoulder forward as well.
  const reach = (dz: number, across: number) => clamp(0.2 * dz + 0.16 * Math.max(0, across), 0, 0.16);
  return {
    pitch: clamp(0.09 * (r.dz + l.dz) - 0.03 * (r.dy + l.dy), -0.04, 0.06),
    yaw: clamp(0.2 * (r.dz - l.dz) + 0.1 * (r.dx + l.dx), -0.11, 0.11),
    roll: clamp(-0.075 * (r.dy - l.dy), -0.06, 0.06),
    raiseRight: raise(r.dy),
    raiseLeft: raise(l.dy),
    reachRight: reach(r.dz, r.dx),
    reachLeft: reach(l.dz, -l.dx),
    atFace: smoothstep((FACE_FAR_M - Math.min(r.face, l.face)) / (FACE_FAR_M - FACE_NEAR_M)),
  };
}

/** Distance between posture samples (ms). Larger is calmer. */
const POSTURE_STEP_MS = 130;
const POSTURE_CACHE = 48;

/**
 * Smooths the posture over about half a second, so the heavy torso glides where
 * the hands snap: a cubic B-spline through samples on a fixed time grid.
 */
export class PostureTrack {
  private readonly samples = new Map<number, Posture>();

  constructor(private readonly read: (t: number) => Posture) {}

  /** Forget everything, after the timeline has changed. */
  reset(): void {
    this.samples.clear();
  }

  at(t: number): Posture {
    const x = t / POSTURE_STEP_MS;
    const i = Math.floor(x);
    const f = x - i;
    const weights = [(1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6, (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6];
    const out = Object.fromEntries(POSTURE_KEYS.map((k) => [k, 0])) as unknown as Posture;
    weights.forEach((w, n) => {
      const p = this.sample(i - 1 + n);
      for (const k of POSTURE_KEYS) out[k] += w * p[k];
    });
    return out;
  }

  private sample(i: number): Posture {
    let p = this.samples.get(i);
    if (!p) {
      p = this.read(i * POSTURE_STEP_MS);
      if (this.samples.size >= POSTURE_CACHE) this.samples.delete(this.samples.keys().next().value!);
      this.samples.set(i, p);
    }
    return p;
  }
}

/** Leans and turns the torso; the head turns back so that the face stays on the viewer. */
export function applyPosture(bones: Bones, p: Posture): void {
  for (const side of SIDES) {
    const raise = side === "right" ? p.raiseRight : p.raiseLeft;
    const reach = side === "right" ? p.reachRight : p.reachLeft;
    if (raise > 1e-4 || reach > 1e-4) moveShoulder(bones, side, raise, reach);
  }
  leanTorso(bones, p.pitch, p.yaw, p.roll, 0.75 * (1 - p.atFace));
}

/** The hips turn partly against a lean, which keeps the torso from tipping over like a board. */
const HIP_COUNTER = 0.3;
const HIP_TURN = 0.2;

/** Turns the spine; `steady` (0..1) is how much of the turn the head takes back. */
function leanTorso(bones: Bones, pitch: number, yaw: number, roll: number, steady: number): void {
  let turn: Quat = fromEuler(-HIP_COUNTER * pitch, HIP_TURN * yaw, -HIP_COUNTER * roll);
  bones.hips = multiply(bones.hips ?? IDENTITY, turn);
  for (const [bone, share] of Object.entries(SPINE_SHARE)) {
    const q = fromEuler((1 + HIP_COUNTER) * pitch * share, (1 - HIP_TURN) * yaw * share, (1 + HIP_COUNTER) * roll * share);
    bones[bone] = multiply(bones[bone] ?? IDENTITY, q);
    turn = multiply(turn, q);
  }
  const back = slerp(IDENTITY, conjugate(turn), steady * 0.5);
  for (const bone of ["neck", "head"]) bones[bone] = multiply(back, bones[bone] ?? IDENTITY);
}

/** Moves a shoulder up and forward while the hand stays exactly where it is. */
function moveShoulder(bones: Bones, side: Side, up: number, forward: number): void {
  const b = armBones(side);
  const sign = side === "right" ? 1 : -1;
  const wrist = worldTransform(b.hand, bones).position;
  const before = bones[b.shoulder] ?? IDENTITY;
  const after = multiply(fromEuler(0, sign * forward, -sign * up), before);
  bones[b.upperArm] = multiply(multiply(conjugate(after), before), bones[b.upperArm] ?? IDENTITY);
  bones[b.shoulder] = after;
  Object.assign(bones, solveArmIk(side, bones, wrist).bones);
}

// --- idle life --------------------------------------------------------------

/** Pseudo-random number in 0..1 for an integer. */
function hash(n: number): number {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

/** Slow drift in about -1..1 that never visibly repeats. */
function drift(t: number, seed: number): number {
  const s = t / 1000;
  return 0.5 * Math.sin(s * 0.71 + seed) + 0.3 * Math.sin(s * 1.13 + 2.3 * seed) + 0.2 * Math.sin(s * 1.93 + 4.1 * seed);
}

const BREATH_MS = 3900;
const INHALE_SHARE = 0.42;
const BREATH_CHEST_RAD = 0.014;
const BREATH_SHOULDER_RAD = 0.018;

/** How full the lungs are, 0..1. Breathing out takes longer than breathing in. */
function breath(t: number): number {
  const phase = t / BREATH_MS - Math.floor(t / BREATH_MS);
  return phase < INHALE_SHARE ? smoothstep(phase / INHALE_SHARE) : 1 - smoothstep((phase - INHALE_SHARE) / (1 - INHALE_SHARE));
}

const STANCE_MS = 6500;
const STANCE_CHANGE_MS = 2200;

/**
 * Which leg carries the weight: about 1 for the left, -1 for the right. People
 * who stand change legs every few seconds, at irregular moments and never by
 * quite the same amount.
 */
export function stance(t: number): number {
  const i = Math.floor(t / STANCE_MS);
  const side = (n: number) => (n % 2 === 0 ? 1 : -1) * (0.55 + 0.45 * hash(n + 900));
  const change = (i + 0.6 * hash(i + 700)) * STANCE_MS;
  return side(i - 1) + (side(i) - side(i - 1)) * smoothstep((t - change) / STANCE_CHANGE_MS);
}

/** Tilt of the pelvis with all weight on one leg (rad); the hip above that leg is the higher one. */
const PELVIS_TILT_RAD = 0.042;
const PELVIS_TURN_RAD = 0.022;
/** The movement starts in the hips and travels up: how much later each part follows (ms). */
const FOLLOWS_MS = { spine: 110, chest: 220, upperChest: 330, head: 480 } as const;
/** The spine bends back by a little more than the pelvis tilts, so the shoulders slope the other way. */
const COUNTER_BEND = 1.35;
/** How much of the torso's tilt a hanging arm does not take part in: gravity keeps it upright. */
const ARM_HANGS = 0.8;

/**
 * What a standing body does all the time: breathing and changing the leg it
 * stands on. While signing (`signing` 0..1) some restless sway comes on top.
 * `atFace` as in `Posture`.
 */
export function applyStanding(bones: Bones, t: number, atFace: number, signing: number): void {
  const air = breath(t);
  let turn: Quat = fromEuler(0, PELVIS_TURN_RAD * stance(t), PELVIS_TILT_RAD * stance(t));
  bones.hips = multiply(bones.hips ?? IDENTITY, turn);
  for (const [bone, share] of Object.entries(SPINE_SHARE) as [keyof typeof SPINE_SHARE, number][]) {
    const w = -COUNTER_BEND * share * stance(t - FOLLOWS_MS[bone]);
    const sway = (seed: number) => share * signing * drift(t, seed);
    const q = fromEuler(
      -BREATH_CHEST_RAD * share * (air - 0.5) + 0.008 * sway(1),
      PELVIS_TURN_RAD * w + 0.016 * sway(2),
      PELVIS_TILT_RAD * w + 0.01 * sway(3),
    );
    bones[bone] = multiply(bones[bone] ?? IDENTITY, q);
    turn = multiply(turn, q);
  }
  const free = 1 - atFace;
  // The head comes to rest last, nearly level.
  const late = PELVIS_TILT_RAD * (COUNTER_BEND - 1) * 0.3 * stance(t - FOLLOWS_MS.head);
  const back = slerp(IDENTITY, conjugate(turn), 0.45 * free);
  for (const bone of ["neck", "head"]) bones[bone] = multiply(back, bones[bone] ?? IDENTITY);
  const still = signing * free;
  const nod = fromEuler(0.016 * still * drift(t, 4), 0.024 * still * drift(t, 5), 0.014 * still * drift(t, 6) - free * late);
  bones.head = multiply(bones.head ?? IDENTITY, nod);

  for (const side of SIDES) {
    const b = armBones(side);
    const raise = BREATH_SHOULDER_RAD * free * air;
    const shrug = fromEuler(0, 0, side === "right" ? -raise : raise);
    bones[b.shoulder] = multiply(shrug, bones[b.shoulder] ?? IDENTITY);
    bones[b.upperArm] = multiply(conjugate(shrug), bones[b.upperArm] ?? IDENTITY);
  }
}

/** Lets idle arms hang from the shoulders instead of following every turn of the torso. `hanging` is 0..1 per arm. */
export function applyGravity(bones: Bones, hanging: Record<Side, number>): void {
  const upright = conjugate(worldTransform("upperChest", bones).rotation);
  for (const side of SIDES) {
    if (hanging[side] <= 0) continue;
    const { shoulder, upperArm } = armBones(side);
    const inShoulder = multiply(multiply(conjugate(bones[shoulder] ?? IDENTITY), slerp(IDENTITY, upright, ARM_HANGS * hanging[side])), bones[shoulder] ?? IDENTITY);
    bones[upperArm] = multiply(inShoulder, bones[upperArm] ?? IDENTITY);
  }
}

const BLINK_CLOSE_MS = 75;
const BLINK_SHUT_MS = 45;
const BLINK_OPEN_MS = 170;
const BLINK_MS = BLINK_CLOSE_MS + BLINK_SHUT_MS + BLINK_OPEN_MS;
/** On average one spontaneous blink per this time. */
const BLINK_EVERY_MS = 3800;
/** No spontaneous blink this close to one at the end of a clause. */
const BLINK_APART_MS = 1100;
/** Of clauses that follow each other faster than this, only the last gets a blink. */
const SHORT_CLAUSE_MS = 1500;

function lid(sinceStart: number): number {
  if (sinceStart <= 0 || sinceStart >= BLINK_MS) return 0;
  if (sinceStart < BLINK_CLOSE_MS) return smoothstep(sinceStart / BLINK_CLOSE_MS);
  return 1 - smoothstep((sinceStart - BLINK_CLOSE_MS - BLINK_SHUT_MS) / BLINK_OPEN_MS);
}

/**
 * How closed the eyes are (0..1). Signers blink where a clause ends, so those
 * blinks come first; the others fill the time in between irregularly.
 */
export function blinkAt(t: number, clauseEnds: readonly number[]): number {
  const ends = clauseEnds.filter((end) => !clauseEnds.some((later) => later > end && later - end < SHORT_CLAUSE_MS));
  let closed = 0;
  for (const end of ends) closed = Math.max(closed, lid(t - end));
  const cell = Math.floor(t / BLINK_EVERY_MS);
  for (const c of [cell - 1, cell]) {
    const start = (c + 0.1 + 0.75 * hash(c)) * BLINK_EVERY_MS;
    if (ends.every((end) => Math.abs(end - start) > BLINK_APART_MS)) closed = Math.max(closed, lid(t - start));
  }
  return closed;
}

// --- eyes -------------------------------------------------------------------

const MAX_EYE_YAW = 0.42;
const MAX_EYE_PITCH = 0.3;
/** Full weight of an ARKit `eyeLook*` shape, as an eye rotation. */
const LOOK_SHAPE_RAD = 0.45;
const FIXATION_MS = 1300;
const SACCADE_MS = 45;

/** Tiny jumps of the eyes between points on the viewer's face. */
function fixation(t: number, seed: number): number {
  const i = Math.floor(t / FIXATION_MS);
  const point = (n: number) => 0.022 * (2 * hash(n * 2 + seed) - 1);
  const jump = (i + 0.6 * hash(i + 50)) * FIXATION_MS;
  return point(i - 1) + (point(i) - point(i - 1)) * smoothstep((t - jump) / SACCADE_MS);
}

const soft = (v: number, max: number) => max * Math.tanh(v / max);

/**
 * Keeps the eyes on their target while the head moves. Before this, the eye
 * bones hold the direction to look in (identity: the viewer); afterwards they
 * hold rotations relative to the head, within what eyes can do. `restless`
 * (0..1) scales the tiny jumps of the eyes.
 */
export function applyGaze(pose: Pose, t: number, restless: number): void {
  const toHead = conjugate(worldTransform("head", pose.bones).rotation);
  const look = (name: string) => {
    const v = pose.expressions[name] ?? 0;
    delete pose.expressions[name];
    return LOOK_SHAPE_RAD * v;
  };
  for (const bone of EYE_BONES) {
    const left = bone === "leftEye";
    const side = left ? "Left" : "Right";
    const d = rotateVec(multiply(toHead, pose.bones[bone] ?? IDENTITY), [0, 0, 1]);
    let yaw = Math.atan2(d[0], d[2]);
    let pitch = -Math.atan2(d[1], Math.hypot(d[0], d[2]));
    const out = look(`eyeLookOut${side}`) - look(`eyeLookIn${side}`);
    yaw += left ? out : -out;
    pitch += look(`eyeLookDown${side}`) - look(`eyeLookUp${side}`);
    if (restless > 0) {
      yaw += restless * fixation(t, 0);
      pitch += restless * 0.6 * fixation(t, 1);
    }
    pose.bones[bone] = fromEuler(soft(pitch, MAX_EYE_PITCH), soft(yaw, MAX_EYE_YAW), 0);
  }
}

/** Closes the lids by `closed` (0..1) on top of the sign's own expression. */
export function applyBlink(expressions: Record<string, number>, closed: number): void {
  if (closed <= 0) return;
  for (const side of ["Left", "Right"]) {
    expressions[`eyeBlink${side}`] = clamp01(Math.max(expressions[`eyeBlink${side}`] ?? 0, closed));
    for (const open of [`eyeWide${side}`, `eyeSquint${side}`]) if (expressions[open]) expressions[open]! *= 1 - closed;
  }
}

/** Leans the torso with a clause (questions lean in). */
export function applyClauseLean(bones: Bones, pitch: number, atFace: number): void {
  if (Math.abs(pitch) > 1e-4) leanTorso(bones, pitch, 0, 0, 0.5 * (1 - atFace));
}
