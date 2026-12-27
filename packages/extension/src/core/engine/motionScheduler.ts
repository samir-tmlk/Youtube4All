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
 *  - Blend between segments with Hermite-eased SLERP transitions. Short pauses
 *    hold the last sign; in longer ones the avatar returns to rest and waits
 *    there: breathing, blinking and now and then changing the leg that carries it.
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
  type Vec3,
  IDENTITY,
  angleBetween,
  clamp01,
  fromEuler,
  multiply,
  smoothstep,
  vLength,
  vScale,
  vSub,
} from "../math/quat";
import {
  type Posture,
  EYE_BONES,
  PostureTrack,
  applyBlink,
  applyClauseLean,
  applyGaze,
  applyGravity,
  applyPosture,
  applyStanding,
  blinkAt,
  postureOf,
} from "./bodyLanguage";
import { type Side, armBones } from "./bones";
import { type InterpolationMode, sampleClip } from "./clipSampler";
import { fingerspellFrame, normalizeFingerspellText, relaxedHandBones } from "./fingerspeller";
import { palmPosition, swingArmForward, worldTransform } from "./kinematics";
import { type ArmSeparation, type Steps, applySeparation, finish, separationSearch } from "./armContact";
import { handSpreadSearch, spreadHands } from "./handContact";
import { sentenceRest, SENTENCE_REST_MS } from "./pacing";
import { offsetArm } from "./ik";
import { nonManualEnvelope, nonManualFrame } from "./nonManual";
import { constrainToSigningSpace, hanging, resolveTorsoContact } from "./signingSpace";
import { type StrokeWindow, resolveStroke } from "./stroke";
import { type BlendRoute, type Pose, REST_POSE, blendPoses, clonePose, mergeExpressionsMax, mirrorPose } from "./pose";

export interface ClipResolver {
  getClip(signId: string): SignClip | undefined;
}

export interface SchedulerOptions {
  clips: ClipResolver;
  interpolation?: InterpolationMode;
  /** Transition duration, using the gap before borrowing any stroke time. */
  transitionMs?: number;
  /** How long the last pose is held after a segment before relaxing. */
  holdMs?: number;
  /** Duration of the return-to-rest motion during gaps. */
  restReturnMs?: number;
  /** Forward arc amplitude as a fraction of the upper-arm travel angle. */
  arcStrength?: number;
  /**
   * Gaps up to this length are bridged by a single movement-epenthesis
   * transition after any sentence hold (coarticulation)
   * instead of holding and then returning to rest.
   */
  coarticulationGapMs?: number;
  /** Enables breathing, blinks and weight shifts, and while signing also sway and small eye movements. */
  breathing?: boolean;
  /** Lets the torso, shoulders and eyes follow what the arms and the head do. */
  bodyLanguage?: boolean;
  /**
   * Duration of the synthesized preparation movement (rest -> first frame of
   * the stroke). It is placed in the gap *before* the token so the stroke
   * itself lines up with the token's start time.
   */
  prepMs?: number;
  /**
   * Average palm speed (m/s) for synthesized preparation / rest-return
   * movements. Long trips (rest at the hip -> forehead) get proportionally
   * more time, up to `maxTransitMs` and the available gap, so the hands never
   * whip faster than a human signer (peak ~1.5x the average).
   */
  transitSpeed?: number;
  /** Upper bound for distance-scaled preparation / rest-return (ms). */
  maxTransitMs?: number;
  /**
   * Play only each clip's stroke window (`SignClip.stroke`, or detected
   * rest-pose bookends) and let the engine synthesize prep/retraction.
   */
  useStroke?: boolean;
}

/** `SignClip.source` of signs copied with body and hand models, whose contacts were fitted on the realistic avatar. */
const FITTED_SOURCE = "mocap_smplerx_wilor";
/** Signs written by `scripts/coded-signs`: their hands touch exactly on the avatar too, but crossed arms (LOVE) still need room. */
const HANDS_FITTED_SOURCE = "procedural";
/** Time over which the generic distance to the chest comes back after such a sign (ms). */
const FITTED_FADE_MS = 240;

export type SegmentKind = "clip" | "fingerspell";

/** Corrections of a movement between signs, faded in and out (null: not needed). */
export interface MovementContact {
  /** Keeps the hands from passing through each other (see `spreadHands`). */
  handSpread: Vec3 | null;
  /** Keeps crossed arms apart (see `applySeparation`). */
  separation: ArmSeparation | null;
}

export interface Segment {
  cueId: string;
  start: number;
  end: number;
  kind: SegmentKind;
  clip?: SignClip;
  /** Clip-time window played across [start, end] (the stroke, or the whole clip). */
  window?: StrokeWindow;
  text?: string;
  /** Human-readable label for gloss inspectors (sign_id or #WORD). */
  label: string;
  locus: SpatialLocus;
  hand: DominantHand;
  /** True when a lexical sign was replaced by fingerspelling (missing clip). */
  fallback: boolean;
  restBefore?: boolean;
  /** Lazily cached pose at `end`. */
  endPose?: Pose;
  /** Lazily cached distance-scaled durations (see `transitSpeed`). */
  prepFor?: { prev: Segment | undefined; ms: number };
  returnMs?: number;
  /** Lazily cached offset that lets hands touch without overlapping (null: not needed). */
  handSpread?: Vec3 | null;
  /** Lazily cached offset that keeps crossed arms apart (null: not needed). */
  separation?: ArmSeparation | null;
  /** Same, for the movement that leads here (`from`) and the one back to rest. */
  arrival?: { from: Segment | undefined } & MovementContact;
  departure?: MovementContact;
}

export interface ClauseSpan {
  cueId: string;
  start: number;
  end: number;
  /** From the first to the last sign (an empty span if the clause is only a pause). */
  signedStart: number;
  signedEnd: number;
  nm: NonManualMarkers;
}

export interface ActiveInfo {
  cueId: string;
  sourceText: string;
  label: string | null;
  letter: string | null;
}

/**
 * Where each spatial locus moves the signing hand(s), as a world-space offset
 * in meters ("left" = signer's left = +X, +Z toward the viewer). Applied with
 * analytical two-bone IK so handshape orientation is preserved.
 */
export const LOCUS_OFFSET: Record<SpatialLocus, Vec3> = {
  center: [0, 0, 0],
  left_near: [0.12, 0, 0.02],
  left_far: [0.25, 0.02, 0.06],
  right_near: [-0.12, 0, 0.02],
  right_far: [-0.25, 0.02, 0.06],
  high_center: [0, 0.15, 0.03],
  signer_self: [0, -0.02, -0.06],
  addressee: [0, 0, 0.1],
};

const SPINE = ["spine", "chest", "upperChest"] as const;

/** Poses checked per sign for crossed arms. */
const SEPARATION_SAMPLES = 12;
/** Hands brush past each other in a few tens of ms: movements are checked more densely for them. */
const MOVEMENT_HAND_SAMPLES = 32;

/** How far ahead contact searches are done. */
const PREPARE_AHEAD_MS = 4000;

/** Hands only go down between two signs when they can stay there at least this long. */
const MIN_REST_MS = 300;

/** How long after a sign (and before the next) the sway goes on, and how long it takes to fade. */
const SWAY_STAYS_MS = 300;
const SWAY_FADE_MS = 700;

/** Gaze follows the locus: distance (m) of the virtual gaze target in front of the face. */
const GAZE_DISTANCE_M = 0.6;

/** A movement between two poses, for s in 0..1. */
type Movement = (s: number) => Pose;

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

export class MotionScheduler {
  private readonly clips: ClipResolver;
  private segments: Segment[] = [];
  private clauses: ClauseSpan[] = [];
  private readonly sources = new Map<string, string>();
  private readonly opts: Required<Omit<SchedulerOptions, "clips">>;
  private readonly posture = new PostureTrack((t) => this.postureAt(t));
  /** Contact search in progress (see `prepare`). */
  private work: Steps<void> | null = null;

  constructor(options: SchedulerOptions) {
    this.clips = options.clips;
    this.opts = {
      interpolation: options.interpolation ?? "hermite",
      transitionMs: options.transitionMs ?? 240,
      holdMs: options.holdMs ?? 180,
      restReturnMs: options.restReturnMs ?? 380,
      arcStrength: options.arcStrength ?? 0.35,
      coarticulationGapMs: options.coarticulationGapMs ?? 400,
      breathing: options.breathing ?? true,
      bodyLanguage: options.bodyLanguage ?? true,
      prepMs: options.prepMs ?? 300,
      transitSpeed: options.transitSpeed ?? 1.5,
      maxTransitMs: options.maxTransitMs ?? 650,
      useStroke: options.useStroke ?? true,
    };
  }

  setInterpolation(mode: InterpolationMode): void {
    this.opts.interpolation = mode;
    this.work = null;
    this.posture.reset();
    for (const s of this.segments) {
      delete s.endPose;
      delete s.prepFor;
      delete s.returnMs;
      delete s.handSpread;
      delete s.separation;
      delete s.arrival;
      delete s.departure;
    }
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
      // Facial grammar and head movement belong to what is signed, not to pauses around it.
      let signedStart = Infinity;
      let signedEnd = -Infinity;
      for (const tok of clause.tokens) {
        const start = tok.start_ms + shiftMs;
        const end = tok.end_ms + shiftMs;
        if (!(end > start)) continue;
        clauseStart = Math.min(clauseStart, start);
        clauseEnd = Math.max(clauseEnd, end);
        const base = {
          cueId: score.cue_id,
          restBefore: sentenceRest in tok,
          start,
          end,
          locus: tok.locus,
          hand: tok.dominant_hand ?? "right",
        } as const;
        if (tok.kind === "sign") {
          const clip = this.clips.getClip(tok.sign_id);
          if (clip) {
            const window: StrokeWindow = this.opts.useStroke
              ? resolveStroke(clip)
              : { start: 0, end: clip.duration_ms, source: "full" };
            this.segments.push({ ...base, kind: "clip", clip, window, label: tok.sign_id, fallback: false });
          } else {
            const text = tok.sign_id.replace(/_/g, "");
            this.segments.push({ ...base, kind: "fingerspell", text, label: `#${text}`, fallback: true });
          }
        } else if (tok.kind === "fingerspell") {
          if (normalizeFingerspellText(tok.text).length === 0) continue;
          this.segments.push({ ...base, kind: "fingerspell", text: tok.text, label: `#${tok.text.toUpperCase()}`, fallback: false });
        } else continue;
        signedStart = Math.min(signedStart, start);
        signedEnd = Math.max(signedEnd, end);
      }
      if (clauseEnd > clauseStart) {
        this.clauses.push({ cueId: score.cue_id, start: clauseStart, end: clauseEnd, signedStart, signedEnd, nm: clause.non_manual });
      }
    }
    this.normalizeTimeline();
  }

  removeCue(cueId: string): void {
    this.work = null;
    this.posture.reset();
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
    this.work = null;
    this.posture.reset();
    this.segments = [];
    this.clauses = [];
    this.sources.clear();
  }

  getSegments(): readonly Segment[] {
    return this.segments;
  }

  getClauses(): readonly Readonly<ClauseSpan>[] {
    return this.clauses;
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
    const pose = clonePose(this.armsPose(t));
    const recordedTorso = SPINE.some((bone) => pose.bones[bone]);
    const lean = this.applyNonManuals(pose, t);
    settle(pose.bones, 1 - this.fittedAt(t));
    const hangs = { right: hanging(palmPosition("right", pose.bones)), left: hanging(palmPosition("left", pose.bones)) };
    let atFace = 0;
    if (this.opts.bodyLanguage) {
      const posture = this.posture.at(t);
      // Never let the head drift away from a hand that has just reached the face.
      atFace = posture.atFace = Math.max(posture.atFace, postureOf(pose.bones, REST_WITH_HANDS.bones).atFace);
      if (!recordedTorso) {
        applyPosture(pose.bones, posture);
        applyClauseLean(pose.bones, lean, atFace);
      }
    }
    const signing = this.opts.breathing ? this.signingAt(t) : 0;
    if (this.opts.breathing) {
      applyStanding(pose.bones, t, atFace, signing);
      applyBlink(pose.expressions, blinkAt(t, this.clauses.filter((c) => c.signedEnd > c.signedStart).map((c) => c.signedEnd)));
    }
    if ((this.opts.bodyLanguage && !recordedTorso) || this.opts.breathing) applyGravity(pose.bones, hangs);
    if (this.opts.bodyLanguage) applyGaze(pose, t, signing);
    return pose;
  }

  /** 1 during and around signs, 0 while waiting for the next one. */
  private signingAt(t: number): number {
    const idx = this.findSegment(t);
    const since = idx >= 0 ? t - this.segments[idx]!.end : Infinity;
    const until = (this.segments[idx + 1]?.start ?? Infinity) - t;
    return 1 - smoothstep((Math.min(since, until) - SWAY_STAYS_MS) / SWAY_FADE_MS);
  }

  /** 1 during signs fitted on the avatar's own body, fading to 0 in the movements around them. */
  private fittedAt(t: number): number {
    const idx = this.findSegment(t);
    const share = (seg: Segment | undefined, away: number): number =>
      seg?.clip?.source === FITTED_SOURCE ? 1 - smoothstep(away / FITTED_FADE_MS) : 0;
    const now = this.segments[idx];
    const next = this.segments[idx + 1];
    return Math.max(share(now, Math.max(0, t - (now?.end ?? 0))), share(next, (next?.start ?? 0) - t));
  }

  private postureAt(t: number): Posture {
    return postureOf(this.armsPose(t).bones, REST_WITH_HANDS.bones);
  }

  /** Arms, hands and recorded expressions at `t`. May be a cached pose: do not change it. */
  private armsPose(t: number): Pose {
    const idx = this.findSegment(t);
    const seg = idx >= 0 ? this.segments[idx] : undefined;
    const prev = idx > 0 ? this.segments[idx - 1] : undefined;
    if (seg && t < seg.end) {
      if (prev && this.coarticulated(prev, seg) && t < seg.start + this.blendInMs(prev, seg)) return this.passagePose(prev, seg, t);
      // Otherwise the preparation already happened before `seg.start`.
      return this.segmentPose(seg, t);
    }
    const next = this.segments[idx + 1];
    // Inside a short gap: already moving toward the next sign's first frame.
    if (seg && next && this.coarticulated(seg, next)) return this.passagePose(seg, next, t);
    const prep = next ? this.prepMs(seg, next) : 0;
    if (!next || t < next.start - prep) return this.idlePose(seg, t, next);
    // Preparation: from wherever the idle motion is toward the stroke start.
    const at = this.preparation(seg, next, prep);
    if (!next.arrival || next.arrival.from !== seg) finish(this.arrivalSearch(seg, next, at));
    return separated(at, (t - (next.start - prep)) / prep, next.arrival!);
  }

  /**
   * Runs the contact searches of the signs coming up after `t`, so they do not
   * hold up the frame that first shows them. Works in short steps for as long as
   * `hasTime` allows and picks up there on the next call. Never changes what
   * `sample` returns. True once everything within `aheadMs` is ready.
   */
  prepare(t: number, hasTime: () => boolean, aheadMs = PREPARE_AHEAD_MS): boolean {
    for (;;) {
      this.work ??= this.nextSearch(t, t + aheadMs);
      if (!this.work) return true;
      while (hasTime()) {
        if (this.work.next().done) {
          this.work = null;
          break;
        }
      }
      if (this.work) return false;
    }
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
    this.work = null;
    this.posture.reset();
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

  private passageStart(prev: Segment, next: Segment): number {
    return next.restBefore ? Math.min(next.start, prev.end + SENTENCE_REST_MS) : prev.end;
  }

  private blendInMs(prev: Segment, seg: Segment): number {
    return Math.min(Math.max(0, this.opts.transitionMs - (seg.start - this.passageStart(prev, seg))), 0.35 * (seg.end - seg.start));
  }

  private prepMs(prev: Segment | undefined, next: Segment): number {
    const room = prev ? next.start - this.passageStart(prev, next) : Infinity;
    let cached = next.prepFor;
    if (!cached || cached.prev !== prev) {
      // Conservative trip length: from rest or from the previous sign's hold.
      const to = this.segmentPose(next, next.start);
      let dist = palmDistance(REST_WITH_HANDS as Pose, to);
      if (prev) dist = Math.max(dist, palmDistance(this.segmentPose(prev, prev.end), to));
      cached = next.prepFor = { prev, ms: this.transitMs(dist, this.opts.prepMs) };
    }
    return Math.max(1, Math.min(cached.ms, room));
  }

  private restReturnMs(seg: Segment): number {
    seg.returnMs ??= this.transitMs(palmDistance(this.segmentPose(seg, seg.end), REST_WITH_HANDS as Pose), this.opts.restReturnMs);
    return seg.returnMs;
  }

  private transitMs(distM: number, minMs: number): number {
    return Math.min(Math.max(minMs, this.opts.maxTransitMs), Math.max(minMs, (1000 * distM) / this.opts.transitSpeed));
  }

  private coarticulated(a: Segment, b: Segment): boolean {
    return b.start - this.passageStart(a, b) <= this.opts.coarticulationGapMs;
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
    const pose = this.rawSegmentPose(seg, clamp01((t - seg.start) / (seg.end - seg.start)));
    if (seg.kind === "clip") {
      if (seg.separation === undefined) finish(this.contactSearch(seg));
      if (seg.handSpread) spreadHands(pose.bones, seg.handSpread);
      if (seg.separation) applySeparation(pose.bones, seg.separation);
    }
    if (t >= seg.end) seg.endPose = pose;
    return pose;
  }

  /** Checks poses spread over the whole sign for hands or arms that pass through each other. */
  private *contactSearch(seg: Segment): Steps<void> {
    // These signs already touch exactly on the avatar; the generic skeleton used here has another build
    // and would see collisions that are not there, and hold the hands apart (ON, HELICOPTER, RIDE).
    if (seg.clip?.source === FITTED_SOURCE) {
      seg.handSpread = null;
      seg.separation = null;
      return;
    }
    const poses: Pose["bones"][] = [];
    for (let i = 0; i <= SEPARATION_SAMPLES; i++) {
      poses.push(this.rawSegmentPose(seg, i / SEPARATION_SAMPLES).bones);
    }
    yield;
    const handSpread = seg.clip?.source === HANDS_FITTED_SOURCE ? null : yield* handSpreadSearch(poses, settle);
    if (handSpread) for (const bones of poses) spreadHands(bones, handSpread);
    const separation = yield* separationSearch(poses, settle);
    seg.handSpread = handSpread;
    seg.separation = separation;
  }

  /**
   * One continuous epenthesis movement from the end of `prev`, converging onto
   * the (already moving) stroke of `next`. Arms that would cross on the way are
   * led around each other.
   */
  private passagePose(prev: Segment, next: Segment, t: number): Pose {
    const begin = this.passageStart(prev, next);
    if (t < begin) return this.segmentPose(prev, prev.end);
    const at = this.passage(prev, next);
    if (!next.arrival || next.arrival.from !== prev) finish(this.arrivalSearch(prev, next, at));
    return separated(at, (t - begin) / (next.start + this.blendInMs(prev, next) - begin), next.arrival!);
  }

  /** The movement `passagePose` follows, for s in 0..1. */
  private passage(prev: Segment, next: Segment): Movement {
    const begin = this.passageStart(prev, next);
    const windowEnd = next.start + this.blendInMs(prev, next);
    const route = { from: this.segmentPose(prev, prev.end), to: this.segmentPose(next, next.start) };
    return (s) => {
      const time = begin + s * (windowEnd - begin);
      return this.transition(route.from, this.segmentPose(next, Math.max(time, next.start)), s, route);
    };
  }

  /** The movement from the idle pose after `prev` to the start of `next`, for s in 0..1. */
  private preparation(prev: Segment | undefined, next: Segment, prepMs: number): Movement {
    const begin = next.start - prepMs;
    const route = { from: this.idlePose(prev, begin, next), to: this.segmentPose(next, next.start) };
    return (s) => this.transition(this.idlePose(prev, begin + s * prepMs, next), route.to, s, route);
  }

  /** The movement back to rest after `seg`, for s in 0..1. */
  private retraction(seg: Segment): Movement {
    const held = this.segmentPose(seg, seg.end);
    return (s) => this.transition(held, REST_WITH_HANDS as Pose, s);
  }

  /** The first search still to be done for what is shown between `from` and `to` (ms). */
  private nextSearch(from: number, to: number): Steps<void> | null {
    for (let i = Math.max(0, this.findSegment(from)); i < this.segments.length; i++) {
      const seg = this.segments[i]!;
      if (seg.start - this.opts.maxTransitMs > to) break;
      if (seg.kind === "clip" && seg.separation === undefined) return this.contactSearch(seg);
      const prev = this.segments[i - 1];
      const joined = prev !== undefined && this.coarticulated(prev, seg);
      // The way back to rest of `prev` is part of the way here: search it first.
      if (prev && !joined && !prev.departure && !this.staysUp(prev, seg)) return this.departureSearch(prev);
      if (from < seg.end && (!seg.arrival || seg.arrival.from !== prev)) {
        // Contacts of `prev` are only missing after a seek; `sample` fills them in.
        if (prev?.kind === "clip" && prev.separation === undefined) return this.contactSearch(prev);
        return this.arrivalSearch(prev, seg, joined ? this.passage(prev, seg) : this.preparation(prev, seg, this.prepMs(prev, seg)));
      }
    }
    return null;
  }

  private *arrivalSearch(prev: Segment | undefined, next: Segment, at: Movement): Steps<void> {
    next.arrival = { from: prev, ...(yield* this.movementSearch(at)) };
  }

  private *departureSearch(seg: Segment): Steps<void> {
    seg.departure = yield* this.movementSearch(this.retraction(seg));
  }

  /** Checks a movement `at(0..1)` for hands or arms that pass through each other on the way. */
  private *movementSearch(at: Movement): Steps<MovementContact> {
    const sample = (n: number, weight: (s: number) => number) => {
      const poses: Pose["bones"][] = [];
      const weights: number[] = [];
      for (let i = 0; i <= n; i++) {
        poses.push(at(i / n).bones);
        weights.push(weight(i / n));
      }
      return { poses, weights };
    };
    const hands = sample(MOVEMENT_HAND_SAMPLES, handSpreadWeight);
    yield;
    const handSpread = yield* handSpreadSearch(hands.poses, settle, hands.weights);
    const arms = sample(SEPARATION_SAMPLES, movementWeight);
    if (handSpread) arms.poses.forEach((bones, i) => spreadHands(bones, vScale(handSpread, handSpreadWeight(i / SEPARATION_SAMPLES))));
    yield;
    const separation = yield* separationSearch(arms.poses, settle, arms.weights);
    return { handSpread, separation };
  }

  /** The sign's pose at `progress` (0..1), before arm separation. */
  private rawSegmentPose(seg: Segment, progress: number): Pose {
    let pose: Pose;
    if (seg.kind === "clip" && seg.clip) {
      const w = seg.window ?? { start: 0, end: seg.clip.duration_ms };
      pose = sampleClip(seg.clip, w.start + progress * (w.end - w.start), this.opts.interpolation);
      pose = applyHandedness(pose, seg.hand, seg.clip.anchor_hand ?? "right");
    } else {
      pose = fingerspellFrame(seg.text ?? "", progress, seg.hand === "left" ? "left" : "right", {
        durationMs: seg.end - seg.start,
      }).pose;
    }
    withBaseline(pose);
    this.applyLocus(pose, seg);
    return pose;
  }

  private applyLocus(pose: Pose, seg: Segment): void {
    const off = LOCUS_OFFSET[seg.locus] ?? LOCUS_OFFSET.center;
    if (off[0] === 0 && off[1] === 0 && off[2] === 0) return;
    for (const side of sidesOf(seg.hand)) {
      Object.assign(pose.bones, offsetArm(side, pose.bones, off).bones);
    }
    // The eyes go to the locus and the head follows part of the way.
    const yaw = Math.atan2(off[0], GAZE_DISTANCE_M);
    const pitch = -Math.atan2(off[1], GAZE_DISTANCE_M);
    pose.bones.head = multiply(pose.bones.head ?? IDENTITY, fromEuler(pitch * 0.5, yaw * 0.6, 0));
    for (const bone of EYE_BONES) pose.bones[bone] = fromEuler(pitch, yaw, 0);
  }

  /** Whether the pause is too short for the hands to go down, rest and come up again. */
  private staysUp(prev: Segment, next: Segment): boolean {
    const trip = this.opts.holdMs + this.restReturnMs(prev) + this.prepMs(prev, next);
    return next.start - prev.end < trip + MIN_REST_MS;
  }

  private idlePose(prev: Segment | undefined, t: number, next?: Segment): Pose {
    if (!prev) return REST_WITH_HANDS as Pose;
    const held = this.segmentPose(prev, prev.end);
    if (next && this.staysUp(prev, next)) return held;
    const elapsed = t - prev.end;
    if (elapsed <= this.opts.holdMs) return held;
    const s = (elapsed - this.opts.holdMs) / this.restReturnMs(prev);
    if (s >= 1) return REST_WITH_HANDS as Pose;
    if (!prev.departure) finish(this.departureSearch(prev));
    return separated(this.retraction(prev), s, prev.departure!);
  }

  /** Hermite-eased SLERP between two poses, with forward arcs on the arms. */
  private transition(a: Pose, b: Pose, s: number, route?: BlendRoute): Pose {
    const e = smoothstep(s);
    const pose = blendPoses(a, b, e, route);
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

  /** Adds facial grammar and head movement. Returns how far the torso leans with it (rad). */
  private applyNonManuals(pose: Pose, t: number): number {
    let lean = 0;
    let head: Quat = [0, 0, 0, 1];
    let neck: Quat = [0, 0, 0, 1];
    let active = false;
    for (const c of this.clauses) {
      if (c.start > t) break;
      const env = nonManualEnvelope(t, c.signedStart, c.signedEnd);
      if (env <= 0) continue;
      const frame = nonManualFrame(c.nm, t - c.signedStart, env);
      mergeExpressionsMax(pose.expressions, frame.expressions);
      head = multiply(head, frame.head);
      neck = multiply(neck, frame.neck);
      lean += frame.lean;
      active = true;
    }
    if (active) {
      pose.bones.head = multiply(pose.bones.head ?? IDENTITY, head);
      pose.bones.neck = multiply(pose.bones.neck ?? IDENTITY, neck);
    }
    return lean;
  }
}

/**
 * Final corrections of every pose: inside the signing space, outside the torso. `torso` is the share of
 * the second one: none in signs that already rest on the avatar's own chest (see `FITTED_SOURCE`).
 */
function settle(bones: Pose["bones"], torso = 1): void {
  constrainToSigningSpace(bones);
  if (torso > 0) resolveTorsoContact(bones, undefined, torso);
}

/** Share of the arm separation applied during a movement: full in the middle, none at either sign. */
function movementWeight(s: number): number {
  return smoothstep(Math.min(s, 1 - s) / 0.3);
}

/**
 * Share of the hand spread applied during a movement. It comes in faster than the arm separation:
 * hands that meet in a sign usually brush past each other right as they leave it, and the offset
 * is only a few centimetres.
 */
function handSpreadWeight(s: number): number {
  return smoothstep(Math.min(s, 1 - s) / 0.12);
}

function separated(at: Movement, s: number, { handSpread, separation }: MovementContact): Pose {
  const pose = at(s);
  const weight = handSpreadWeight(s);
  if (handSpread && weight > 0) spreadHands(pose.bones, vScale(handSpread, weight));
  if (separation) applySeparation(pose.bones, separation, movementWeight(s));
  return pose;
}

/** Largest palm displacement (m) between two poses, over both hands. */
function palmDistance(a: Pose, b: Pose): number {
  let d = 0;
  for (const side of ["right", "left"] as const) {
    d = Math.max(d, vLength(vSub(palmPosition(side, a.bones), palmPosition(side, b.bones))));
  }
  return d;
}
