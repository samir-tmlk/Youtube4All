/**
 * Turns a described sign (see signs.ts) into a clip. For each key the arm is solved on the realistic
 * avatar, after the corrections that playback applies, so that the named point of the hand really is
 * where the description puts it. Between keys the palm moves and turns evenly.
 */

import type { SignClip } from "@youtube4all/sign-dsl";
import { Vector3 } from "three";
import { ALPHABET } from "@/core/engine/alphabet";
import { type HandAngles, handBones } from "@/core/engine/handModel";
import { worldTransform } from "@/core/engine/kinematics";
import { REST_POSE, mirrorPose } from "@/core/engine/pose";
import { constrainToSigningSpace, resolveTorsoContact } from "@/core/engine/signingSpace";
import { type Quat, type Vec3, conjugate, fromEuler, multiply, slerp, smoothstep, vAdd, vScale, vSub } from "@/core/math/quat";
import { AvatarBody } from "../../tests/helpers/avatarBody";
import { handRotation, strain } from "../alphabet/arms";
import { descend } from "../alphabet/solve";
import { type Hold, type Key, type Point, SHAPES, type SignSpec } from "./signs";

type Bones = Record<string, Quat>;
type Side = "right" | "left";
type Points = Record<Point, Vec3>;

const DEG = 180 / Math.PI;
const STEP_MS = 50;
/** Time from rest to the sign and back; playback replaces both by its own movements between signs. */
const LEAD_MS = 250;
/** Deepest that hands which touch may sink into each other: skin gives way a little. */
const TOUCH_M = 0.003;
/**
 * Least distance of the elbow to the side of the body's middle. Closer in, the upper arm goes behind the body and the
 * hand looks cut off. In signs copied from videos, about 95% of frames with a raised hand keep to it or come within 2 cm.
 */
const ELBOW_OUT_M = 0.2;
const START = [25.9, 51.3, 44.5, 105.5];
const FINGERS = ["index", "middle", "ring", "pinky"] as const;

const euler = (v: readonly number[]) => fromEuler(v[0]! / DEG, v[1]! / DEG, v[2]! / DEG);
const mirror = (v: Readonly<Vec3>): Vec3 => [-v[0], v[1], v[2]];
const mean = (v: Vec3[]): Vec3 => vScale(v.reduce((a, b) => vAdd(a, b)), 1 / v.length);

interface Arm {
  x: number[];
  bones: Bones;
  hand: Quat;
  points: Points;
  off_mm: number;
  bend: number;
}

function settle(bones: Bones): Bones {
  const out = { ...bones };
  constrainToSigningSpace(out);
  resolveTorsoContact(out);
  return out;
}

export class Solver {
  readonly body: AvatarBody;

  constructor(avatar: string) {
    this.body = new AvatarBody(avatar);
  }

  private pointsOf(bones: Bones): Points {
    this.body.pose({ bones: settle({ ...(REST_POSE.bones as Bones), ...bones }), expressions: {} });
    const at = (name: string): Vec3 => this.body.joint(`r_${name}`).getWorldPosition(new Vector3()).toArray() as Vec3;
    const wrist = at("wrist");
    const knuckles = mean(FINGERS.map((f) => at(`${f}1`)));
    const [index, middle, ring, little] = FINGERS.map((f) => at(`${f}_null`)) as [Vec3, Vec3, Vec3, Vec3];
    const thumb = at("thumb_null");
    return {
      wrist,
      knuckles,
      palm: mean([wrist, knuckles, knuckles]),
      index,
      middle,
      thumb,
      little,
      heel: vAdd(wrist, vScale(vSub(at("pinky1"), wrist), 0.4)),
      edge: mean([at("pinky1"), wrist]),
      tips: mean([index, middle, ring, little]),
      pinch: mean([thumb, index, middle]),
      ring: mean([thumb, index]),
      hook: mean([at("index2"), at("index3")]),
    };
  }

  /** The right arm that puts `point` at `goal` with the hand turned as asked. */
  private arm(hand: Quat, fingers: Bones, point: Point, goal: Vec3, elbow: number, near?: readonly number[], loose = near ? 25 : 60): Arm {
    const bonesOf = (x: readonly number[]): Bones => {
      const bones: Bones = { ...fingers, rightUpperArm: euler(x.slice(0, 3)), rightLowerArm: euler([-44.9, x[3]!, 0]) };
      bones.rightHand = multiply(conjugate(worldTransform("rightLowerArm", bones).rotation), hand);
      return bones;
    };
    const over = (v: number, max: number) => Math.max(0, Math.abs(v) - max);
    const start = near ?? START;
    const x = descend([...start], (x) => {
      const bones = bonesOf(x);
      const { turn, bend } = strain(bones.rightHand!);
      const at = worldTransform("rightLowerArm", bones).position;
      return [
        ...vSub(this.pointsOf(bones)[point], goal).map((v) => v * 700),
        bend / 14,
        over(bend, 65) / 4,
        over(turn, 70) / 4,
        over(x[3]! - 75, 65) / 3,
        Math.max(0, at[1] - elbow) * 60,
        Math.max(0, 0 - at[2]) * 60,
        Math.max(0, ELBOW_OUT_M + at[0]) * 120,
        ...x.map((v, i) => (v - start[i]!) / loose),
      ];
    }).x;
    const bones = bonesOf(x);
    const points = this.pointsOf(bones);
    return { x, bones, hand, points, off_mm: 1000 * Math.hypot(...vSub(points[point], goal)), bend: strain(bones.rightHand!).bend };
  }

  /** How deep the hands are in each other. */
  private overlap(bones: Bones): number {
    const settled = settle({ ...(REST_POSE.bones as Bones), ...bones });
    this.body.pose({ bones: settled, expressions: {} });
    return this.body.handsOverlap().depth;
  }

  private hold(side: Side, h: Hold, other: Arm | undefined, near?: readonly number[]): Arm {
    const m = side === "left" ? mirror : (v: Readonly<Vec3>): Vec3 => [...v] as Vec3;
    let at: Vec3 = h.at as Vec3;
    if (h.on) {
      if (!other) throw new Error("`on` needs the other hand");
      at = vAdd(side === "right" ? mirror(other.points[h.on]) : other.points[h.on], h.at);
    }
    const fingers = handBones(SHAPES[h.shape] ?? (ALPHABET[h.shape] as HandAngles));
    return this.arm(handRotation({ fingers: m(h.fingers), palm: m(h.palm), at }), fingers, h.point ?? "palm", m(at), h.elbow ?? 1.2, near);
  }

  build(spec: SignSpec): { clip: SignClip; report: string } {
    const last = spec.keys[spec.keys.length - 1]!.t;
    const sides = (["left", "right"] as const).filter((s) => spec.keys.some((k) => k[s]));
    const keys: Partial<Record<Side, Arm>>[] = [];
    const seen = new Map<string, Partial<Record<Side, Arm>>>();
    for (const i of spec.keys.keys()) {
      // A position that comes back is held by the same arm as the first time.
      const name = JSON.stringify(sides.map((s) => ({ ...lastHold(spec.keys, i, s), arc: undefined })));
      const before = seen.get(name);
      if (before) {
        keys.push(before);
        continue;
      }
      const done: Partial<Record<Side, Arm>> = {};
      const holdOf = (s: Side): Hold => lastHold(spec.keys, i, s);
      // A hand placed on the other one is solved second.
      const order = [...sides].sort((a, b) => Number(Boolean(holdOf(a).on)) - Number(Boolean(holdOf(b).on)));
      for (const s of order) done[s] = this.hold(s, holdOf(s), done[s === "left" ? "right" : "left"], keys[i - 1]?.[s]?.x);
      if (sides.some((s) => holdOf(s).clear)) {
        for (let back = 0.002; back < 0.07 && this.overlap(posed(done)) > TOUCH_M; back += 0.002) {
          for (const s of order) {
            const h = holdOf(s);
            const at = h.clear ? vAdd(h.at, vScale(h.clear, back)) : h.at;
            done[s] = this.hold(s, { ...h, at }, done[s === "left" ? "right" : "left"], done[s]!.x);
          }
        }
      }
      seen.set(name, done);
      keys.push(done);
    }

    const times: number[] = [];
    for (let i = 0; i < spec.keys.length; i++) {
      const a = spec.keys[i]!.t;
      const b = spec.keys[i + 1]?.t ?? a;
      const n = Math.max(1, Math.round((b - a) / STEP_MS));
      if (b === a) times.push(a);
      else for (let k = 0; k < n; k++) times.push(a + ((b - a) * k) / n);
    }
    const frames: { t: number; bones: Bones }[] = [];
    let worst = { hands: 0, body: 0, what: "", bodyWhat: "" };
    for (const t of times) {
      let i = spec.keys.findIndex((_, j) => (spec.keys[j + 1]?.t ?? Infinity) > t);
      if (i < 0) i = spec.keys.length - 1;
      const a = keys[i]!;
      const b = keys[i + 1];
      const k = b ? smoothstep((t - spec.keys[i]!.t) / (spec.keys[i + 1]!.t - spec.keys[i]!.t)) : 0;
      const clearOf = (s: Side) => (b && lastHold(spec.keys, i + 1, s).clear) || lastHold(spec.keys, i, s).clear;
      const at = (back: number): Partial<Record<Side, Arm>> => {
        const arms: Partial<Record<Side, Arm>> = {};
        for (const s of sides) {
          const from = a[s]!;
          if (!b || k === 0) {
            arms[s] = from;
            continue;
          }
          const to = b[s]!;
          const own = s === "left" ? mirror : (v: Readonly<Vec3>): Vec3 => [...v] as Vec3;
          const fingers: Bones = {};
          for (const name of Object.keys(from.bones)) if (!/Arm|Hand$/.test(name)) fingers[name] = slerp(from.bones[name]!, to.bones[name]!, k);
          let palm = vAdd(from.points.palm, vScale(vSub(to.points.palm, from.points.palm), k));
          const arc = spec.keys[i + 1]![s]?.arc;
          if (arc) palm = vAdd(palm, vScale(own(arc), Math.sin(Math.PI * k)));
          const clear = clearOf(s);
          if (clear) palm = vAdd(palm, vScale(own(clear), back));
          arms[s] = this.arm(slerp(from.hand, to.hand, k), fingers, "palm", palm, lastHold(spec.keys, i, s).elbow ?? 1.2, from.x.map((v, j) => v + (to.x[j]! - v) * k), 10);
        }
        return arms;
      };
      let arms = at(0);
      if (b && k > 0 && sides.some(clearOf)) for (let back = 0.002; back < 0.07 && this.overlap(posed(arms)) > TOUCH_M; back += 0.002) arms = at(back);
      const bones = posed(arms);
      this.body.pose({ bones: settle({ ...(REST_POSE.bones as Bones), ...bones }), expressions: {} });
      const h = this.body.handsOverlap();
      const o = this.body.bodyOverlap();
      if (sides.length > 1 && h.depth > worst.hands) worst = { ...worst, hands: h.depth, what: `${h.parts} @${Math.round(t)}` };
      if (o.depth > worst.body) worst = { ...worst, body: o.depth, bodyWhat: `${o.parts} @${Math.round(t)}` };
      frames.push({ t: LEAD_MS + t, bones });
    }

    const duration = last + 2 * LEAD_MS;
    const tracks: Record<string, { t_ms: number; q: Quat }[]> = {};
    const rest = REST_POSE.bones as Bones;
    for (const bone of Object.keys(frames[0]!.bones)) {
      const r = rest[bone] ?? ([0, 0, 0, 1] as Quat);
      const track = [{ t: 0, q: r }, ...frames.map((f) => ({ t: f.t, q: f.bones[bone]! })), { t: duration, q: r }];
      let before = track[0]!.q;
      tracks[bone] = track.map(({ t, q }) => {
        const same = q[0] * before[0] + q[1] * before[1] + q[2] * before[2] + q[3] * before[3] < 0 ? (q.map((v) => -v) as Quat) : q;
        before = same;
        return { t_ms: Math.round(t), q: same.map((v) => +v.toFixed(5)) as Quat };
      });
    }
    const offs = keys.flatMap((k) => sides.map((s) => k[s]!));
    const report = [
      spec.id.padEnd(11),
      `off ${Math.max(...offs.map((a) => a.off_mm)).toFixed(0).padStart(3)} mm`,
      `wrist ${Math.max(...offs.map((a) => a.bend)).toFixed(0).padStart(3)}°`,
      `hands ${(worst.hands * 1000).toFixed(0).padStart(3)} mm ${worst.what}`,
      `body ${(worst.body * 1000).toFixed(0).padStart(3)} mm ${worst.bodyWhat}`,
    ].join("  ");
    const clip = {
      version: "1.0",
      sign_id: spec.id,
      language: "ASL",
      fps: 30,
      duration_ms: duration,
      license: "CC0-1.0",
      source: "procedural",
      anchor_hand: sides.length > 1 ? "both" : "right",
      stroke: { start_ms: LEAD_MS, end_ms: LEAD_MS + last },
      bone_tracks: tracks,
      expression_tracks: spec.face ? Object.fromEntries(Object.entries(spec.face).map(([k, v]) => [k, [{ t_ms: 0, v: 0 }, { t_ms: LEAD_MS, v }, { t_ms: LEAD_MS + last, v }, { t_ms: duration, v: 0 }]])) : {},
    } as unknown as SignClip;
    return { clip, report };
  }
}

/** Both arms as the avatar holds them. */
function posed(arms: Partial<Record<Side, Arm>>): Bones {
  return { ...arms.right?.bones, ...(arms.left ? mirrorPose({ bones: arms.left.bones, expressions: {} }).bones : {}) };
}

/** A hand that a key leaves out stays as it was. */
function lastHold(keys: readonly Key[], i: number, side: Side): Hold {
  for (let j = i; j >= 0; j--) if (keys[j]![side]) return keys[j]![side]!;
  return keys.find((k) => k[side])![side]!;
}
