/**
 * Plays one sign clip through the real scheduler on the realistic avatar and measures every frame:
 * - the visible-collision depths of tests/signCheck.test.ts (hands, body, legs);
 * - seven contact channels: how far each hand is from the head, the torso, the other hand and
 *   the other forearm (m, surface to surface, negative when inside).
 */

import type { SignClip } from "@youtube4all/sign-dsl";
import { Vector3 } from "three";
import { segmentDistance } from "@/core/engine/armContact";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { resolveStroke } from "@/core/engine/stroke";
import type { Vec3 } from "@/core/math/quat";
import { AvatarBody } from "../../tests/helpers/avatarBody";

/** Same as tests/signCheck.test.ts: the cue starts here and the way there and back is checked too. */
export const CUE_START_MS = 1000;
export const AROUND_MS = 900;
/** Skin gives way a little on contact; deeper than this looks like a collision (signCheck). */
export const VISIBLE_M = 0.01;
/** Radius of the forearm for the hand-on-forearm channels. */
const FOREARM_RADIUS_M = 0.03;

export const CHANNELS = [
  "right_head",
  "left_head",
  "right_torso",
  "left_torso",
  "hands",
  "right_on_left_forearm",
  "left_on_right_forearm",
] as const;
export type Channel = (typeof CHANNELS)[number];
export const OVERLAP_KINDS = ["hands", "body", "legs"] as const;
export type OverlapKind = (typeof OVERLAP_KINDS)[number];

export interface Frame {
  /** Time from the cue start (ms); negative on the way there. */
  t: number;
  /** Inside the cue, where the sign's stroke plays. */
  inStroke: boolean;
  /**
   * The clip time whose pose this frame depends on: inside the cue, the stroke time it plays;
   * on the way there and back, the stroke's first or last pose, which the scheduler blends from rest.
   */
  tClip: number;
  channels: Record<Channel, number>;
  overlaps: Record<OverlapKind, { depth: number; parts: string }>;
}

/** Private parts of the avatar body this probe reads (the same outlines the overlaps use). */
interface BodyParts {
  rig: { getBone(name: string): { matrixWorld: import("three").Matrix4 } | null };
  joint(name: string): import("three").Object3D;
  segments(side: "right" | "left"): { finger: string; radius: number; line: [Vec3, Vec3] }[];
  torso: Map<string, number>;
  head: Map<string, number>;
  headCenter: Vector3;
  chestRest: import("three").Matrix4;
}

export class Probe {
  readonly body: AvatarBody;
  private readonly parts: BodyParts;

  constructor(avatarPath: string) {
    this.body = new AvatarBody(avatarPath);
    this.parts = this.body as unknown as BodyParts;
  }

  /** Every `stepMs` from `AROUND_MS` before the cue to `AROUND_MS` after it. */
  play(clip: SignClip, stepMs: number, around = AROUND_MS, withChannels = true): Frame[] {
    const stroke = resolveStroke(clip);
    const length = Math.max(250, stroke.end - stroke.start);
    const end = CUE_START_MS + length;
    const scale = (stroke.end - stroke.start) / length;
    const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
    scheduler.addScore({
      version: "1.0",
      language: "ASL",
      cue_id: "c",
      cue_start_ms: CUE_START_MS,
      cue_end_ms: end,
      source_text: "",
      clauses: [
        {
          non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
          tokens: [{ kind: "sign", sign_id: clip.sign_id, start_ms: CUE_START_MS, end_ms: end, locus: "center", dominant_hand: clip.anchor_hand ?? "right" }],
        },
      ],
    });
    const frames: Frame[] = [];
    for (let t = CUE_START_MS - around; t <= end + around; t += stepMs) {
      this.body.pose(scheduler.sample(t));
      const clipT = stroke.start + (t - CUE_START_MS) * scale;
      frames.push({
        t: t - CUE_START_MS,
        inStroke: t >= CUE_START_MS && t <= end,
        tClip: Math.min(stroke.end, Math.max(stroke.start, clipT)),
        channels: withChannels ? this.channels() : (Object.fromEntries(CHANNELS.map((c) => [c, Infinity])) as Record<Channel, number>),
        overlaps: { hands: this.body.handsOverlap(), body: this.body.bodyOverlap(), legs: this.body.legOverlap() },
      });
    }
    return frames;
  }

  private channels(): Record<Channel, number> {
    const p = this.parts;
    const toHead = p.joint("c_head").matrixWorld.clone().invert();
    const untilt = p.rig.getBone("upperChest")!.matrixWorld.clone().invert().premultiply(p.chestRest);
    const segments = { right: p.segments("right"), left: p.segments("left") };
    const out = {} as Record<Channel, number>;
    for (const side of ["right", "left"] as const) {
      const other = side === "right" ? "l" : "r";
      const forearm: [Vec3, Vec3] = [
        p.joint(`${other}_lowarm`).getWorldPosition(new Vector3()).toArray(),
        p.joint(`${other}_wrist`).getWorldPosition(new Vector3()).toArray(),
      ];
      let head = Infinity;
      let torso = Infinity;
      let arm = Infinity;
      for (const { line, radius } of segments[side]) {
        for (const f of [0, 0.5, 1]) {
          const point = new Vector3(...line[0]).lerp(new Vector3(...line[1]), f);
          const upright = point.clone().applyMatrix4(untilt);
          const torsoSurface = p.torso.get(torsoKey(upright));
          if (torsoSurface !== undefined) torso = Math.min(torso, Math.hypot(upright.x, upright.z) - torsoSurface - radius);
          const local = point.clone().applyMatrix4(toHead).sub(p.headCenter);
          const headSurface = p.head.get(directionKey(local));
          if (headSurface !== undefined) head = Math.min(head, local.length() - headSurface - radius);
        }
        arm = Math.min(arm, segmentDistance(line, forearm) - radius - FOREARM_RADIUS_M);
      }
      out[`${side}_head`] = head;
      out[`${side}_torso`] = torso;
      out[side === "right" ? "right_on_left_forearm" : "left_on_right_forearm"] = arm;
    }
    let hands = Infinity;
    for (const a of segments.right) for (const b of segments.left) hands = Math.min(hands, segmentDistance(a.line, b.line) - a.radius - b.radius);
    out.hands = hands;
    return out;
  }
}

/** The sign check's verdict and the closest approach of each contact channel inside the stroke. */
export interface Measurement {
  stroke_ms: [number, number];
  /** Deepest overlap per kind, and for how long it was visible (ms), as in signCheck. */
  overlaps: Record<OverlapKind, { depth_m: number; visible_ms: number; parts: string }>;
  contact_min_m: Record<Channel, number>;
}

/**
 * The sign check at its own 30 ms step (so counts match `npm run check:signs`), and the contact
 * channels every 10 ms inside the stroke.
 */
export function measure(probe: Probe, clip: SignClip): Measurement {
  const stroke = resolveStroke(clip);
  const overlaps = Object.fromEntries(OVERLAP_KINDS.map((k) => [k, { depth_m: 0, visible_ms: 0, parts: "" }])) as Measurement["overlaps"];
  for (const frame of probe.play(clip, 30, AROUND_MS, false)) {
    for (const kind of OVERLAP_KINDS) {
      const { depth, parts } = frame.overlaps[kind];
      if (depth > VISIBLE_M) overlaps[kind].visible_ms += 30;
      if (depth > overlaps[kind].depth_m) Object.assign(overlaps[kind], { depth_m: depth, parts });
    }
  }
  const contact = Object.fromEntries(CHANNELS.map((c) => [c, Infinity])) as Record<Channel, number>;
  for (const frame of probe.play(clip, 10, 0)) {
    if (!frame.inStroke) continue;
    for (const c of CHANNELS) contact[c] = Math.min(contact[c], frame.channels[c]);
  }
  return { stroke_ms: [stroke.start, stroke.end], overlaps, contact_min_m: contact };
}

// Same binning as tests/helpers/avatarBody.ts, which does not export it.
const ANGLE_BINS = 24;
const HEIGHT_BIN_M = 0.025;
const TILT_BINS = 12;

function angleBin(x: number, z: number): number {
  return Math.floor(((Math.atan2(x, z) + Math.PI) / (2 * Math.PI)) * ANGLE_BINS) % ANGLE_BINS;
}

function torsoKey(p: Vector3): string {
  return `${Math.floor(p.y / HEIGHT_BIN_M)}:${angleBin(p.x, p.z)}`;
}

function directionKey(d: Vector3): string {
  const tilt = Math.min(TILT_BINS - 1, Math.floor((Math.acos(d.y / (d.length() || 1)) / Math.PI) * TILT_BINS));
  return `${tilt}:${angleBin(d.x, d.z)}`;
}
