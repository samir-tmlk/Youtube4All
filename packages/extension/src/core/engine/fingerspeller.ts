/**
 * Built-in ASL fingerspeller for `kind: "fingerspell"` tokens.
 *
 * Produces a full right-arm pose (or its mirror for a left-dominant signer)
 * for any point in a fingerspelled word. The letters themselves (`alphabet.ts`)
 * are solved on the avatar's hand; this file is about getting from one to the
 * next the way signers do: a letter starts forming before the previous one is
 * over, fingers open before others close, the thumb goes around them, J and Z
 * are traced, and the last letter stays a little longer.
 */

import { type Quat, clamp01, fromEuler, multiply, normalize, slerp, smoothstep } from "../math/quat";
import { ALPHABET, LETTER_ROUTES, SPELLING_ARMS } from "./alphabet";
import { type Side, armBones } from "./bones";
import { handBones } from "./handModel";
import { RELAXED_HAND, handshapeToBones } from "./handshapes";
import { ROUTES, travel } from "./handTravel";
import { type Pose, emptyPose, mirrorPose } from "./pose";

type Bones = Record<string, Quat>;
type ArmPose = keyof typeof SPELLING_ARMS;

const ARM = armBones("right");
const ARM_BONES = [ARM.upperArm, ARM.lowerArm, ARM.hand] as const;

const ARMS = Object.fromEntries(
  Object.entries(SPELLING_ARMS).map(([name, pose]) => [
    name,
    Object.fromEntries(([["upperArm", ARM.upperArm], ["lowerArm", ARM.lowerArm], ["hand", ARM.hand]] as const).map(([k, bone]) => {
      const [x, y, z] = pose[k].map((deg) => (deg * Math.PI) / 180) as [number, number, number];
      return [bone, fromEuler(x, y, z)];
    })),
  ]),
) as Record<ArmPose, Bones>;

/** Right-arm pose of most letters: hand beside the face, fingers up, palm to the viewer. */
export const FINGERSPELL_ARM_RIGHT: Readonly<Bones> = Object.freeze(ARMS.front);

/** Letters held differently from the rest. */
const HELD: Readonly<Record<string, ArmPose>> = {
  C: "open", O: "open", "0": "open",
  G: "side", H: "side",
  P: "over", Q: "down",
  "1": "back", "2": "back", "3": "back", "4": "back", "5": "back",
};

/** Letter duration assumed when the word's is unknown (ms). */
const LETTER_MS = 300;
/** Longest change from one letter to the next, and its largest share of a letter. */
const CHANGE_MS = 240;
const CHANGE_SHARE = 0.8;
/** The arm is heavier than the fingers: it may take as long as a letter lasts. */
const ARM_CHANGE_MS = 260;
/** ...but less around a traced letter, which needs the time for its strokes. */
const TRACED_CHANGE_SHARE = 0.7;
/** Part of a change that happens before the letter's turn comes. */
const EARLY = 0.45;
/** Time a letter takes compared with an ordinary one. */
const TRACED_WEIGHT = 2;
const LAST_WEIGHT = 1.3;
/**
 * Letter durations (ms) between which traced motions (J, Z), turned hands, the
 * double-letter slide and the word drift fade from reduced to full amplitude:
 * when a cue is too tight, big motions would only read as jitter.
 */
const TEMPO_TIGHT_MS = 90;
const TEMPO_RELAXED_MS = 220;
const MIN_MOTION_SCALE = 0.15;
/** Part of a traced letter left for the strokes themselves. */
const TRACE_SHARE = 0.7;
/** Sideways travel of the arm (radians at the shoulder): over the word, and per doubled letter. */
const DRIFT = 0.1;
const DOUBLE_SLIDE = 0.09;
/** The wrist bends back a little as the fingers close, and gives as they open (radians). */
const WRIST_GIVE = 0.14;

/** Keeps only characters the manual alphabet can render (A–Z, 0–9). */
export function normalizeFingerspellText(text: string): string[] {
  return Array.from(text.toUpperCase()).filter((c) => /^[A-Z0-9]$/.test(c));
}

// --- fingers ----------------------------------------------------------------

const RELAXED = handshapeToBones(RELAXED_HAND);

/** Finger bones of a letter or number, right hand. */
export function letterBones(ch: string): Bones {
  const hand = ALPHABET[ch];
  return hand ? handBones(hand) : { ...RELAXED };
}

/** How closed the hand is, 0 to 1. */
function fistness(ch: string): number {
  const { index, middle, ring, little } = ALPHABET[ch]!;
  return [index, middle, ring, little].reduce((sum, f) => sum + f[0] + f[2], 0) / 720;
}

/** Fingers on the way from one letter to another, `t` from 0 to 1. */
export function betweenLetters(from: string, to: string, t: number): Bones {
  if (from === to || t >= 1) return letterBones(to);
  const order = Object.keys(LETTER_ROUTES);
  const route = ROUTES[LETTER_ROUTES[from]![order.indexOf(to)]!]!;
  return handBones(travel(ALPHABET[from]!, ALPHABET[to]!, route, t));
}

// --- arm --------------------------------------------------------------------

const blendArm = (a: Bones, b: Bones, t: number): Bones => Object.fromEntries(ARM_BONES.map((k) => [k, slerp(a[k]!, b[k]!, t)]));

/** The arm holding letter `ch`; J and Z are traced as `u` goes from 0 to 1. */
function armOf(ch: string, u: number, scale: number): Bones {
  let pose: Bones;
  if (ch === "J") {
    // A curve pulled towards the two middle poses: down, then around the hook.
    const t = smoothstep(u);
    const { front, j1, j2, j3 } = ARMS;
    const mid = blendArm(j1, j2, t);
    pose = blendArm(blendArm(blendArm(front, j1, t), mid, t), blendArm(mid, blendArm(j2, j3, t), t), t);
  } else if (ch === "Z") {
    const corners = [ARMS.z0, ARMS.z1, ARMS.z2, ARMS.z3];
    const stroke = Math.min(2, Math.floor(u * 3));
    pose = blendArm(corners[stroke]!, corners[stroke + 1]!, smoothstep(u * 3 - stroke));
  } else pose = ARMS[HELD[ch] ?? "front"];
  return scale < 1 ? blendArm(ARMS.front, pose, scale) : pose;
}

// --- the word ---------------------------------------------------------------

export interface FingerspellFrame {
  pose: Pose;
  /** Index of the letter currently being formed, or -1 when nothing to spell. */
  letterIndex: number;
  letter: string | null;
}

export interface FingerspellOptions {
  /** Total duration (ms) of the spelled token. */
  durationMs?: number;
}

const motionScale = (letterMs: number) => MIN_MOTION_SCALE + (1 - MIN_MOTION_SCALE) * smoothstep(clamp01((letterMs - TEMPO_TIGHT_MS) / (TEMPO_RELAXED_MS - TEMPO_TIGHT_MS)));

const isTraced = (ch: string) => ch === "J" || ch === "Z";

/**
 * Samples the fingerspelling pose at `progress` (0..1) through `text`.
 * `side` selects the dominant hand; "left" mirrors the right-hand result.
 */
export function fingerspellFrame(
  text: string,
  progress: number,
  side: Side = "right",
  options: FingerspellOptions = {},
): FingerspellFrame {
  const letters = normalizeFingerspellText(text);
  const n = letters.length;
  if (n === 0) return { pose: emptyPose(), letterIndex: -1, letter: null };
  const weights = letters.map((ch, k) => (isTraced(ch) ? TRACED_WEIGHT : 1) * (k === n - 1 && n > 1 ? LAST_WEIGHT : 1));
  const parts = weights.reduce((a, b) => a + b, 0);
  const total = options.durationMs && options.durationMs > 0 ? options.durationMs : parts * LETTER_MS;
  const now = clamp01(progress) * total;
  const unit = total / parts;
  // When each letter's turn starts.
  const starts = [0];
  for (const w of weights) starts.push(starts[starts.length - 1]! + w * unit);
  let index = n - 1;
  while (index > 0 && now < starts[index]!) index--;

  const scale = motionScale(unit);
  const armAt = (k: number, u: number) => armOf(letters[k]!, u, isTraced(letters[k]!) ? motionScale(unit * TRACED_WEIGHT * TRACE_SHARE) : scale);

  /** The change into letter `k`: when it starts and ends (ms). */
  const change = (k: number, longest: number, share: number): [from: number, to: number] => {
    const ms = Math.min(longest, share * unit);
    return [starts[k]! - EARLY * ms, starts[k]! + (1 - EARLY) * ms];
  };
  const part = (k: number, longest: number, share: number): number => {
    if (k === 0) return 1;
    const [from, to] = change(k, longest, share);
    return clamp01((now - from) / (to - from));
  };
  const armShare = (k: number) => (isTraced(letters[k]!) || (k > 0 && isTraced(letters[k - 1]!)) ? TRACED_CHANGE_SHARE : 1);
  /** The letter being formed: a change starts before the letter's own turn. */
  const forming = (longest: number, share: (k: number) => number) => (index + 1 < n && part(index + 1, longest, share(index + 1)) > 0 ? index + 1 : index);

  const f = forming(CHANGE_MS, () => CHANGE_SHARE);
  const fingers = f > 0 ? betweenLetters(letters[f - 1]!, letters[f]!, part(f, CHANGE_MS, CHANGE_SHARE)) : letterBones(letters[0]!);

  const trace = (k: number): number => {
    const from = k > 0 ? change(k, ARM_CHANGE_MS, armShare(k))[1] : starts[1]! * 0.15;
    const to = k + 1 < n ? change(k + 1, ARM_CHANGE_MS, armShare(k + 1))[0] : starts[n]! - 0.08 * unit;
    return clamp01((now - from) / Math.max(1, to - from));
  };
  const a = forming(ARM_CHANGE_MS, armShare);
  const k = smoothstep(part(a, ARM_CHANGE_MS, armShare(a)));
  const held = armAt(a, isTraced(letters[a]!) ? trace(a) : 0);
  const arm = k < 1 ? blendArm(armAt(a - 1, 1), held, k) : { ...held };

  const grip = fistness(letters[a]!);
  const give = k < 1 ? fistness(letters[a - 1]!) * (1 - k) + grip * k : grip;
  arm[ARM.hand] = multiply(arm[ARM.hand]!, fromEuler(0, 0, -WRIST_GIVE * (give - 0.5) * scale));

  let slide = DRIFT * (now / total);
  for (let j = 1; j <= a; j++) {
    if (letters[j] === letters[j - 1]) slide += DOUBLE_SLIDE * smoothstep(part(j, ARM_CHANGE_MS, armShare(j)));
  }
  // The shoulder's parents do not turn in this pose: a turn in world space goes first.
  arm[ARM.upperArm] = normalize(multiply(fromEuler(0, -slide * scale, 0), arm[ARM.upperArm]!));

  const pose = emptyPose();
  Object.assign(pose.bones, arm, fingers);
  return { pose: side === "left" ? mirrorPose(pose) : pose, letterIndex: index, letter: letters[index]! };
}

/** Finger bone rotations for a relaxed hand on the given side. */
export function relaxedHandBones(side: Side): Record<string, Quat> {
  const right = { ...RELAXED };
  if (side === "right") return right;
  return mirrorPose({ bones: right, expressions: {} }).bones;
}
