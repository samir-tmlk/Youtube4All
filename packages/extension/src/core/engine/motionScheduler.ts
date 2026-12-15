/**
 * MotionScheduler — turns streamed `SignScore`s into a continuous, sampleable
 * performance timeline in video time.
 *
 * Responsibilities:
 *  - Compile tokens into timeline segments (lexical clips, fingerspelling;
 *    pauses become gaps). Signs without a loaded clip gracefully degrade to
 *    fingerspelling their gloss.
 *  - Time-stretch clips into their token window and sample them with SLERP
 *    or cubic Hermite interpolation.
 *  - Blend between segments with Hermite-eased SLERP transitions, holding
 *    briefly after a sign and returning to rest during long gaps.
 *  - Bow transitions forward ("torso-avoidance arcs") and clamp any hand
 *    position that would penetrate the torso.
 *  - Apply spatial loci, handedness (mirroring / two-handed symmetry) and
 *    clause-level non-manual markers (eyebrows, head motion, mouth morphemes).
 *
 * `sample(t)` is a pure function of the loaded scores and `t`, so seeking,
 * pausing and playback-rate changes need no special handling.
 */

import type {
  DominantHand,
  NonManualMarkers,
  SignClip,
  SignScore,
  SpatialLocus,
} from "@youtube4all/sign-dsl";
import {
  type Quat,
  IDENTITY,
  angleBetween,
  clamp01,
  conjugate,
  fromEuler,
  multiply,
  normalize,
  smoothstep,
} from "../math/quat";
import { type Side, armBones } from "./bones";
import { type InterpolationMode, sampleClip } from "./clipSampler";
import { fingerspellFrame, normalizeFingerspellText, relaxedHandBones } from "./fingerspeller";
import { resolveTorsoCollision, swingArmForward, worldTransform } from "./kinematics";
import { nonManualEnvelope, nonManualFrame } from "./nonManual";
import { type Pose, REST_POSE, blendPoses, clonePose, mergeExpressionsMax, mirrorPose } from "./pose";

export interface ClipResolver {
  getClip(signId: string): SignClip | undefined;
}

export interface SchedulerOptions {
  clips: ClipResolver;
  interpolation?: InterpolationMode;
  /** Maximum blend-in duration at the start of each segment. */
  transitionMs?: number;
  /** How long the last pose is held after a segment before relaxing. */
  holdMs?: number;
  /** Duration of the return-to-rest motion during gaps. */
  restReturnMs?: number;
  /** Forward arc amplitude as a fraction of the upper-arm travel angle. */
  arcStrength?: number;
  /**
   * Gaps up to this length are bridged by a single movement-epenthesis
   * transition that starts as soon as the previous sign ends (coarticulation)
   * instead of holding and then returning to rest.
   */
  coarticulationGapMs?: number;
  /** Enables subtle idle breathing on the upper chest. */
  breathing?: boolean;
}

export type SegmentKind = "clip" | "fingerspell";

export interface Segment {
  cueId: string;
  start: number;
  end: number;
  kind: SegmentKind;
  clip?: SignClip;
  text?: string;
  /** Human-readable label for gloss inspectors (sign_id or #WORD). */
  label: string;
  locus: SpatialLocus;
  hand: DominantHand;
  /** True when a lexical sign was replaced by fingerspelling (missing clip). */
  fallback: boolean;
  /** Lazily cached pose at `end`. */
  endPose?: Pose;
}

interface ClauseSpan {
  cueId: string;
  start: number;
  end: number;
  nm: NonManualMarkers;
}

export interface ActiveInfo {
  cueId: string;
  sourceText: string;
  label: string | null;
  letter: string | null;
}

interface LocusSwing {
  yaw: number;
  pitch: number;
}

/** Shoulder-pivot swings toward each spatial locus ("left" = signer's left, +X). */
const LOCUS_SWING: Record<SpatialLocus, LocusSwing> = {
  center: { yaw: 0, pitch: 0 },
  left_near: { yaw: 0.18, pitch: 0 },
  left_far: { yaw: 0.36, pitch: -0.05 },
  right_near: { yaw: -0.18, pitch: 0 },
  right_far: { yaw: -0.36, pitch: -0.05 },
  high_center: { yaw: 0, pitch: -0.22 },
  signer_self: { yaw: 0, pitch: 0.08 },
  addressee: { yaw: 0, pitch: -0.05 },
};

function buildRestPose(): Pose {
  const pose = clonePose(REST_POSE as Pose);
  Object.assign(pose.bones, relaxedHandBones("right"), relaxedHandBones("left"));
  return pose;
}

export const REST_WITH_HANDS: Readonly<Pose> = Object.freeze(buildRestPose());

function withBaseline(pose: Pose): Pose {
  for (const [k, v] of Object.entries(REST_WITH_HANDS.bones)) {
    if (!pose.bones[k]) pose.bones[k] = [...v] as Quat;
  }
  return pose;
}

function sidesOf(hand: DominantHand): Side[] {
  return hand === "both" ? ["right", "left"] : [hand];
}

function applyHandedness(pose: Pose, hand: DominantHand, anchor: DominantHand): Pose {
  if (hand === anchor || anchor === "both") return pose;
  if (hand === "both") {
    const mirrored = mirrorPose(pose);
    for (const [k, v] of Object.entries(mirrored.bones)) {
      if (!pose.bones[k]) pose.bones[k] = v;
    }
    return pose;
  }
  return mirrorPose(pose);
}

/** Pre-multiplies a world-space rotation onto a bone's local rotation. */
function rotateBoneInWorld(pose: Pose, bone: string, parentBone: string, delta: Quat): void {
  const local = pose.bones[bone] ?? IDENTITY;
  const parent = worldTransform(parentBone, pose.bones).rotation;
  pose.bones[bone] = normalize(multiply(conjugate(parent), multiply(delta, multiply(parent, local))));
}

export class MotionScheduler {
  private readonly clips: ClipResolver;
  private segments: Segment[] = [];
  private clauses: ClauseSpan[] = [];
  private readonly sources = new Map<string, string>();
  private readonly opts: Required<Omit<SchedulerOptions, "clips">>;

  constructor(options: SchedulerOptions) {
    this.clips = options.clips;
    this.opts = {
      interpolation: options.interpolation ?? "hermite",
      transitionMs: options.transitionMs ?? 180,
      holdMs: options.holdMs ?? 180,
      restReturnMs: options.restReturnMs ?? 380,
      arcStrength: options.arcStrength ?? 0.35,
      coarticulationGapMs: options.coarticulationGapMs ?? 400,
      breathing: options.breathing ?? true,
    };
  }

  setInterpolation(mode: InterpolationMode): void {
    this.opts.interpolation = mode;
    for (const s of this.segments) delete s.endPose;
  }

  /**
   * Adds (or replaces, by `cue_id`) a score. `shiftMs` offsets the whole score
   * in video time, used when a live caption's translation arrives late.
   */
  addScore(score: SignScore, shiftMs = 0): void {
    this.removeCue(score.cue_id);
    this.sources.set(score.cue_id, score.source_text);
    for (const clause of score.clauses) {
      let clauseStart = Infinity;
      let clauseEnd = -Infinity;
      for (const tok of clause.tokens) {
        const start = tok.start_ms + shiftMs;
        const end = tok.end_ms + shiftMs;
        if (!(end > start)) continue;
        clauseStart = Math.min(clauseStart, start);
        clauseEnd = Math.max(clauseEnd, end);
        const base = {
          cueId: score.cue_id,
          start,
          end,
          locus: tok.locus,
          hand: tok.dominant_hand ?? "right",
        } as const;
        if (tok.kind === "sign") {
          const clip = this.clips.getClip(tok.sign_id);
          if (clip) {
            this.segments.push({ ...base, kind: "clip", clip, label: tok.sign_id, fallback: false });
          } else {
            const text = tok.sign_id.replace(/_/g, "");
            this.segments.push({ ...base, kind: "fingerspell", text, label: `#${text}`, fallback: true });
          }
        } else if (tok.kind === "fingerspell") {
          if (normalizeFingerspellText(tok.text).length === 0) continue;
          this.segments.push({ ...base, kind: "fingerspell", text: tok.text, label: `#${tok.text.toUpperCase()}`, fallback: false });
        }
      }
      if (clauseEnd > clauseStart) {
        this.clauses.push({ cueId: score.cue_id, start: clauseStart, end: clauseEnd, nm: clause.non_manual });
      }
    }
    this.normalizeTimeline();
  }

  removeCue(cueId: string): void {
    this.segments = this.segments.filter((s) => s.cueId !== cueId);
    this.clauses = this.clauses.filter((c) => c.cueId !== cueId);
    this.sources.delete(cueId);
  }

  /** Drops everything that ended before `tMs` (memory hygiene for long videos). */
  pruneBefore(tMs: number): void {
    const keep = new Set<string>();
    this.segments = this.segments.filter((s) => s.end >= tMs);
    this.clauses = this.clauses.filter((c) => c.end + 1000 >= tMs);
    for (const s of this.segments) keep.add(s.cueId);
    for (const c of this.clauses) keep.add(c.cueId);
    for (const id of [...this.sources.keys()]) if (!keep.has(id)) this.sources.delete(id);
  }

  clear(): void {
    this.segments = [];
    this.clauses = [];
    this.sources.clear();
  }

  getSegments(): readonly Segment[] {
    return this.segments;
  }

  hasCue(cueId: string): boolean {
    return this.sources.has(cueId);
  }

  /** Coverage end (ms) of the scheduled timeline, or -Infinity when empty. */
  lastScheduledMs(): number {
    const last = this.segments[this.segments.length - 1];
    return last ? last.end : -Infinity;
  }

  /** Samples the full avatar pose at video time `t` (ms). */
  sample(t: number): Pose {
    const idx = this.findSegment(t);
    const seg = idx >= 0 ? this.segments[idx] : undefined;
    const prev = idx > 0 ? this.segments[idx - 1] : undefined;
    let pose: Pose;
    if (seg && t < seg.end) {
      const target = this.segmentPose(seg, t);
      const windowEnd = seg.start + this.blendInMs(seg);
      if (t < windowEnd) {
        if (prev && this.coarticulated(prev, seg)) {
          // One continuous epenthesis movement from the previous sign's end.
          const s = (t - prev.end) / (windowEnd - prev.end);
          pose = this.transition(this.segmentPose(prev, prev.end), target, s);
        } else {
          const from = this.idlePose(prev, seg.start);
          pose = this.transition(from, target, (t - seg.start) / (windowEnd - seg.start));
        }
      } else {
        pose = target;
      }
    } else {
      const next = this.segments[idx + 1];
      if (seg && next && this.coarticulated(seg, next)) {
        // Inside a short gap: already moving toward the next sign's first frame.
        const windowEnd = next.start + this.blendInMs(next);
        const s = (t - seg.end) / (windowEnd - seg.end);
        pose = this.transition(this.segmentPose(seg, seg.end), this.segmentPose(next, next.start), s);
      } else {
        pose = this.idlePose(seg, t);
      }
    }
    pose = clonePose(pose);

    this.applyNonManuals(pose, t);
    if (this.opts.breathing) {
      const breath = fromEuler(0.012 * Math.sin((2 * Math.PI * t) / 4200), 0, 0);
      pose.bones.upperChest = multiply(pose.bones.upperChest ?? IDENTITY, breath);
    }
    resolveTorsoCollision("right", pose.bones);
    resolveTorsoCollision("left", pose.bones);
    return pose;
  }

  /** What is being signed at `t` (for gloss inspectors and captions). */
  describe(t: number): ActiveInfo | null {
    const idx = this.findSegment(t);
    const seg = idx >= 0 ? this.segments[idx] : undefined;
    if (seg && t < seg.end) {
      let letter: string | null = null;
      if (seg.kind === "fingerspell" && seg.text) {
        letter = fingerspellFrame(seg.text, (t - seg.start) / (seg.end - seg.start)).letter;
      }
      return { cueId: seg.cueId, sourceText: this.sources.get(seg.cueId) ?? "", label: seg.label, letter };
    }
    const clause = this.clauses.find((c) => t >= c.start && t <= c.end);
    if (clause) {
      return { cueId: clause.cueId, sourceText: this.sources.get(clause.cueId) ?? "", label: null, letter: null };
    }
    return null;
  }

  // --- internals ------------------------------------------------------------

  private normalizeTimeline(): void {
    this.segments.sort((a, b) => a.start - b.start || a.end - b.end);
    // Enforce non-overlap (the contract forbids it, but be defensive).
    const out: Segment[] = [];
    for (const s of this.segments) {
      const prev = out[out.length - 1];
      if (prev && prev.end > s.start) {
        prev.end = s.start;
        delete prev.endPose;
        if (prev.end - prev.start < 40) out.pop();
      }
      out.push(s);
    }
    this.segments = out;
    this.clauses.sort((a, b) => a.start - b.start);
  }

  private blendInMs(seg: Segment): number {
    return Math.min(this.opts.transitionMs, 0.35 * (seg.end - seg.start));
  }

  private coarticulated(a: Segment, b: Segment): boolean {
    return b.start - a.end <= this.opts.coarticulationGapMs;
  }

  /** Index of the last segment with `start <= t`, or -1. */
  private findSegment(t: number): number {
    let lo = 0;
    let hi = this.segments.length - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (this.segments[mid]!.start <= t) {
        found = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return found;
  }

  private segmentPose(seg: Segment, t: number): Pose {
    if (t >= seg.end && seg.endPose) return seg.endPose;
    const progress = clamp01((t - seg.start) / (seg.end - seg.start));
    let pose: Pose;
    if (seg.kind === "clip" && seg.clip) {
      pose = sampleClip(seg.clip, progress * seg.clip.duration_ms, this.opts.interpolation);
      pose = applyHandedness(pose, seg.hand, seg.clip.anchor_hand ?? "right");
    } else {
      pose = fingerspellFrame(seg.text ?? "", progress, seg.hand === "left" ? "left" : "right").pose;
    }
    withBaseline(pose);
    this.applyLocus(pose, seg);
    if (t >= seg.end) seg.endPose = pose;
    return pose;
  }

  private applyLocus(pose: Pose, seg: Segment): void {
    const swing = LOCUS_SWING[seg.locus] ?? LOCUS_SWING.center;
    if (swing.yaw === 0 && swing.pitch === 0) return;
    const delta = fromEuler(swing.pitch, swing.yaw, 0);
    for (const side of sidesOf(seg.hand)) {
      const bones = armBones(side);
      rotateBoneInWorld(pose, bones.upperArm, bones.shoulder, delta);
    }
    // Eye gaze / head orientation follows the locus.
    pose.bones.head = multiply(pose.bones.head ?? IDENTITY, fromEuler(-swing.pitch * 0.3, swing.yaw * 0.35, 0));
  }

  private idlePose(prev: Segment | undefined, t: number): Pose {
    if (!prev) return REST_WITH_HANDS as Pose;
    const held = this.segmentPose(prev, prev.end);
    const elapsed = t - prev.end;
    if (elapsed <= this.opts.holdMs) return held;
    const s = (elapsed - this.opts.holdMs) / this.opts.restReturnMs;
    if (s >= 1) return REST_WITH_HANDS as Pose;
    return this.transition(held, REST_WITH_HANDS as Pose, s);
  }

  /** Hermite-eased SLERP between two poses, with forward arcs on the arms. */
  private transition(a: Pose, b: Pose, s: number): Pose {
    const e = smoothstep(s);
    const pose = blendPoses(a, b, e);
    const bulge = Math.sin(Math.PI * e);
    if (bulge > 1e-3) {
      for (const side of ["right", "left"] as const) {
        const ua = armBones(side).upperArm;
        const qa = a.bones[ua] ?? REST_WITH_HANDS.bones[ua] ?? IDENTITY;
        const qb = b.bones[ua] ?? REST_WITH_HANDS.bones[ua] ?? IDENTITY;
        const arc = Math.min(0.45, angleBetween(qa, qb) * this.opts.arcStrength) * bulge;
        if (arc > 1e-3) pose.bones[ua] = swingArmForward(side, pose.bones, arc);
      }
    }
    return pose;
  }

  private applyNonManuals(pose: Pose, t: number): void {
    let head: Quat = [0, 0, 0, 1];
    let neck: Quat = [0, 0, 0, 1];
    let active = false;
    for (const c of this.clauses) {
      if (c.start > t) break;
      const env = nonManualEnvelope(t, c.start, c.end);
      if (env <= 0) continue;
      const frame = nonManualFrame(c.nm, t - c.start, env);
      mergeExpressionsMax(pose.expressions, frame.expressions);
      head = multiply(head, frame.head);
      neck = multiply(neck, frame.neck);
      active = true;
    }
    if (active) {
      pose.bones.head = multiply(pose.bones.head ?? IDENTITY, head);
      pose.bones.neck = multiply(pose.bones.neck ?? IDENTITY, neck);
    }
  }
}
