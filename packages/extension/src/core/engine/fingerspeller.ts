/**
 * Built-in procedural ASL fingerspeller for `kind: "fingerspell"` tokens.
 *
 * Produces a full right-arm pose (or its mirror for a left-dominant signer)
 * for any point in a fingerspelled word: letter handshapes with eased
 * transitions, hand orientation changes (G/H/P/Q/numbers), traced motions for
 * J and Z, a sideways slide on doubled letters and a slight outward drift
 * across the word, as in natural ASL fingerspelling.
 */

import {
  type Quat,
  conjugate,
  fromEuler,
  multiply,
  normalize,
  slerp,
  smoothstep,
  clamp01,
} from "../math/quat";
import { type Side, armBones } from "./bones";
import {
  type HandOrientation,
  type Handshape,
  RELAXED_HAND,
  getHandshape,
  handshapeToBones,
} from "./handshapes";
import { worldTransform } from "./kinematics";
import { type Pose, emptyPose, mirrorPose } from "./pose";

/**
 * Right-arm pose holding the hand beside the chin, palm toward the viewer and
 * fingers up. Solved numerically against the canonical skeleton
 * (palm center ≈ 0.27 m in front of the body at chin height).
 */
export const FINGERSPELL_ARM_RIGHT: Readonly<Record<string, Quat>> = Object.freeze({
  rightUpperArm: fromEuler(0.452, 0.895, 0.776),
  rightLowerArm: fromEuler(-0.784, 1.841, 0),
  rightHand: fromEuler(1.083, -0.326, -1.172),
});

/** World-space hand rotations relative to the default fingerspelling orientation. */
const ORIENTATION_DELTAS: Record<HandOrientation, Quat> = {
  up_forward: [0, 0, 0, 1],
  up_inward: fromEuler(0, Math.PI * 0.85, 0),
  side: fromEuler(0, 0, -1.35),
  down: fromEuler(2.0, 0, 0),
  quarter_turn: fromEuler(0, 0.9, 0),
};

/** Fraction of each letter slot spent transitioning from the previous letter. */
const TRANSITION_FRACTION = 0.5;
/** With a known duration: each letter morphs in over this long, then dwells (ms). */
const TRANSITION_MS = 120;
/** ...but never more than this share of the letter's slot. */
const MAX_TRANSITION_SHARE = 0.6;
/**
 * Letter durations (ms) between which traced motions (J, Z), the
 * double-letter slide and the word drift fade from reduced to full amplitude:
 * when a cue is too tight, big motions would only read as jitter.
 */
const TEMPO_TIGHT_MS = 90;
const TEMPO_RELAXED_MS = 220;
const MIN_MOTION_SCALE = 0.35;
/** Wrist re-orientations (e.g. P, Q, G, H) take at least this long when letters are short (ms). */
const ORIENT_MS = 200;

/** Keeps only characters the manual alphabet can render (A–Z, 0–9). */
export function normalizeFingerspellText(text: string): string[] {
  return Array.from(text.toUpperCase()).filter((c) => /^[A-Z0-9]$/.test(c));
}

let cachedForearmWorld: Quat | null = null;
function forearmWorldRotation(): Quat {
  if (!cachedForearmWorld) {
    cachedForearmWorld = worldTransform("rightLowerArm", FINGERSPELL_ARM_RIGHT).rotation;
  }
  return cachedForearmWorld;
}

/** Applies a world-space rotation `delta` to a local bone rotation whose parent has world rotation `parent`. */
function applyWorldDelta(local: Readonly<Quat>, parent: Readonly<Quat>, delta: Readonly<Quat>): Quat {
  return normalize(multiply(conjugate(parent), multiply(delta, multiply(parent, local))));
}

interface ArmSwing {
  /** Rotation about world Y (positive moves the hand toward the avatar's left, +X). */
  yaw: number;
  /** Rotation about world X (negative raises a forward-held hand). */
  pitch: number;
}

/** Shoulder-pivoted path for the traced letters (viewer sees a proper "Z"). */
function motionSwing(motion: Handshape["motion"], u: number): ArmSwing {
  if (motion === "Z") {
    // Top stroke (viewer's left → right), diagonal back, bottom stroke.
    const pts: Array<[number, number]> = [
      [-1, 1],
      [1, 1],
      [-1, -1],
      [1, -1],
    ];
    const seg = Math.min(2, Math.floor(u * 3));
    const local = u * 3 - seg;
    const a = pts[seg]!;
    const b = pts[seg + 1]!;
    const h = a[0] + (b[0] - a[0]) * local;
    const v = a[1] + (b[1] - a[1]) * local;
    return { yaw: 0.16 * h, pitch: -0.12 * v };
  }
  if (motion === "J") {
    // Drop down, then hook toward the signer's midline.
    const down = smoothstep(Math.min(1, u * 1.6));
    const hook = smoothstep(Math.max(0, (u - 0.45) / 0.55));
    return { yaw: 0.14 * hook, pitch: 0.16 * down - 0.05 * hook };
  }
  return { yaw: 0, pitch: 0 };
}

function motionTwist(motion: Handshape["motion"], u: number): Quat {
  if (motion === "J") return fromEuler(0, -1.4 * smoothstep(u), 0);
  return [0, 0, 0, 1];
}

function swingUpperArm(local: Readonly<Quat>, swing: ArmSwing): Quat {
  if (Math.abs(swing.yaw) < 1e-6 && Math.abs(swing.pitch) < 1e-6) return [...local] as Quat;
  // The shoulder's parent chain is identity in the fingerspelling pose, so a
  // world rotation can be pre-multiplied directly.
  return normalize(multiply(fromEuler(swing.pitch, swing.yaw, 0), local));
}

function blendBoneMaps(
  a: Record<string, Quat>,
  b: Record<string, Quat>,
  t: number,
): Record<string, Quat> {
  const out: Record<string, Quat> = {};
  for (const k of Object.keys(b)) {
    const qa = a[k];
    out[k] = qa ? slerp(qa, b[k]!, t) : b[k]!;
  }
  return out;
}

export interface FingerspellFrame {
  pose: Pose;
  /** Index of the letter currently being formed, or -1 when nothing to spell. */
  letterIndex: number;
  letter: string | null;
}

/**
 * Samples the fingerspelling pose at `progress` (0..1) through `text`.
 * `side` selects the dominant hand; "left" mirrors the right-hand result.
 */
export interface FingerspellOptions {
  /**
   * Total duration (ms) of the spelled token. Enables absolute-time letter
   * dwell (short morph, readable hold) and damps motions when letters are
   * very short. Without it, timing is proportional (legacy behavior).
   */
  durationMs?: number;
}

export function fingerspellFrame(
  text: string,
  progress: number,
  side: Side = "right",
  options: FingerspellOptions = {},
): FingerspellFrame {
  const letters = normalizeFingerspellText(text);
  if (letters.length === 0) {
    return { pose: emptyPose(), letterIndex: -1, letter: null };
  }
  const p = clamp01(progress);
  const n = letters.length;
  const i = Math.min(n - 1, Math.floor(p * n));
  const u = p * n - i;
  const letter = letters[i]!;
  const current = getHandshape(letter) ?? RELAXED_HAND;
  const previous = i > 0 ? (getHandshape(letters[i - 1]!) ?? RELAXED_HAND) : current;

  const letterMs = options.durationMs && options.durationMs > 0 ? options.durationMs / n : null;
  const transition = letterMs ? Math.min(MAX_TRANSITION_SHARE, TRANSITION_MS / letterMs) : TRANSITION_FRACTION;
  const motionScale = letterMs
    ? MIN_MOTION_SCALE + (1 - MIN_MOTION_SCALE) * smoothstep(clamp01((letterMs - TEMPO_TIGHT_MS) / (TEMPO_RELAXED_MS - TEMPO_TIGHT_MS)))
    : 1;

  const blend = i > 0 && u < transition ? smoothstep(u / transition) : 1;
  // Wrist orientation is the largest, heaviest change between letters: give it
  // at least ORIENT_MS (up to the whole slot) and damp it at tight tempo.
  const orientShare = letterMs ? Math.min(1, Math.max(transition, ORIENT_MS / letterMs)) : transition;
  const orientBlend = i > 0 && u < orientShare ? smoothstep(u / orientShare) : 1;
  const hold = clamp01((u - transition) / (1 - transition));
  // Short letters trace their motion (J, Z) across the whole slot, not just the hold.
  const trace = letterMs !== null && letterMs < TEMPO_RELAXED_MS ? u : hold;

  const fingers = blendBoneMaps(handshapeToBones(previous), handshapeToBones(current), blend);

  // Hand orientation (world-space delta on the wrist), with traced-letter twist.
  const neutral: Quat = [0, 0, 0, 1];
  const prevDelta = slerp(neutral, ORIENTATION_DELTAS[previous.orientation ?? "up_forward"], motionScale);
  const curDelta = slerp(neutral, ORIENTATION_DELTAS[current.orientation ?? "up_forward"], motionScale);
  // Traced motions continue from where the previous letter's trace ended (a J
  // twist or Z stroke must not snap back when the next letter starts).
  const prevTwist = slerp(neutral, motionTwist(previous.motion, 1), motionScale);
  const curTwist = slerp(neutral, motionTwist(current.motion, trace), motionScale);
  const twist = i > 0 ? slerp(prevTwist, curTwist, orientBlend) : curTwist;
  const delta = multiply(twist, slerp(prevDelta, curDelta, orientBlend));
  const hand = applyWorldDelta(FINGERSPELL_ARM_RIGHT.rightHand!, forearmWorldRotation(), delta);

  // Arm swing: outward drift across the word, double-letter slide, traced motion.
  const curSwing = motionSwing(current.motion, trace);
  const prevSwing = motionSwing(previous.motion, 1);
  const k = i > 0 ? orientBlend : 1;
  const swing = {
    yaw: motionScale * (prevSwing.yaw + (curSwing.yaw - prevSwing.yaw) * k),
    pitch: motionScale * (prevSwing.pitch + (curSwing.pitch - prevSwing.pitch) * k),
  };
  swing.yaw -= 0.1 * p * motionScale;
  // Double letters slide sideways, and the hand eases back during the next letter.
  const isDouble = (j: number) => j > 0 && letters[j - 1] === letters[j];
  if (isDouble(i)) swing.yaw -= 0.1 * smoothstep(u) * motionScale;
  else if (isDouble(i - 1)) swing.yaw -= 0.1 * (1 - orientBlend) * motionScale;

  const pose = emptyPose();
  const arm = armBones("right");
  pose.bones[arm.upperArm] = swingUpperArm(FINGERSPELL_ARM_RIGHT.rightUpperArm!, swing);
  pose.bones[arm.lowerArm] = [...FINGERSPELL_ARM_RIGHT.rightLowerArm!] as Quat;
  pose.bones[arm.hand] = hand;
  Object.assign(pose.bones, fingers);

  return {
    pose: side === "left" ? mirrorPose(pose) : pose,
    letterIndex: i,
    letter,
  };
}

/** Finger bone rotations for a relaxed hand on the given side. */
export function relaxedHandBones(side: Side): Record<string, Quat> {
  const right = handshapeToBones(RELAXED_HAND);
  if (side === "right") return right;
  return mirrorPose({ bones: right, expressions: {} }).bones;
}

/** Finger bone rotations for any named handshape on the given side. */
export function handshapeBones(ch: string, side: Side): Record<string, Quat> {
  const hs = getHandshape(ch) ?? RELAXED_HAND;
  const right = handshapeToBones(hs);
  if (side === "right") return right;
  return mirrorPose({ bones: right, expressions: {} }).bones;
}
