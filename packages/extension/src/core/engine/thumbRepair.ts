/**
 * Repairs the thumbs of recorded signs.
 *
 * The motion pipeline turns recorded thumbs about `thumb_opposition_axis`, whose
 * sign is inverted in the shared conventions: positive angles swing the thumb
 * away from the fingers. Closed thumbs therefore stick out backwards (often into
 * the chest) and open ones fold in. The recorded angles themselves are sound, so
 * they are read back here and rebuilt with the engine's own thumb model.
 *
 * Only thumbs that bend backwards are touched, which no
 * real thumb does: clips made after the pipeline is fixed pass through as is.
 */

import type { QuaternionKeyframe, SignClip } from "@youtube4all/sign-dsl";
import { type Quat, clamp01, mirrorX, smoothstep } from "../math/quat";
import { type Side, fingerBone } from "./bones";
import { sampleQuatTrack } from "./clipSampler";
import { type ThumbShape, thumbToBones } from "./handshapes";

const DEG = Math.PI / 180;

/** The pipeline measures the sweep from this angle in front of the thumb side... */
const SWEEP_OFFSET = 0.3;
/** ...and cuts it off here, which happens in 75% of recorded frames. */
const SWEEP_LIMIT = 48 * DEG;
/** Angle between an adducted thumb (`abduct` 0) and the thumb side; `abduct` 1 is `RANGE` less. */
const ADDUCTED = 72 * DEG;
const RANGE = 66 * DEG;
/** Joint bends at `curl` 1. */
const FULL_CURL = 31.5 * DEG;
const FULL_TIP_CURL = 36 * DEG;
/** Mean backward bend, both joints together, that marks a clip as affected. */
const BACKWARD = 1 * DEG;

/** Rotation of `q` about one of its axes, in radians. */
function about(q: Readonly<Quat>, axis: 0 | 1): number {
  return 2 * Math.atan2(q[axis], q[3]);
}

/** Reads the pipeline's angles (radians, thumb-away positive) back into a thumb shape. */
export function decodeThumb(palmar: number, sweep: number, bend: number, tipBend: number): { shape: ThumbShape; tipCurl: number } {
  // The sweep describes the middle bone, so the bend before it has to come off.
  const metacarpal = sweep + SWEEP_OFFSET - bend;
  // At the cut-off the real angle is unknown but large: the thumb lies along the hand.
  const cutOff = smoothstep((sweep - (SWEEP_LIMIT - 8 * DEG)) / (8 * DEG));
  const abduct = clamp01((ADDUCTED - metacarpal) / RANGE) * (1 - cutOff);
  // The thumb's base sits below the palm, which shows as 25-34 degrees even without opposition.
  const oppose = clamp01((palmar - (34 - 9 * abduct) * DEG) / (18 * DEG));
  return { shape: { abduct, oppose, curl: Math.min(1.4, bend / FULL_CURL) }, tipCurl: Math.min(1.8, tipBend / FULL_TIP_CURL) };
}

function repairSide(clip: SignClip, side: Side): SignClip["bone_tracks"] | null {
  const names = ([0, 1, 2] as const).map((j) => fingerBone(side, "Thumb", j));
  const tracks = names.map((n) => clip.bone_tracks[n]);
  if (tracks.some((t) => !t?.length)) return null;
  const [base, middle, tip] = tracks as [QuaternionKeyframe[], QuaternionKeyframe[], QuaternionKeyframe[]];
  const away = side === "right" ? 1 : -1;
  const meanBend = (t: QuaternionKeyframe[]) => t.reduce((sum, k) => sum + about(k.q, 1) * away, 0) / t.length;
  if (Math.min(meanBend(middle), meanBend(tip)) < 0 || meanBend(middle) + meanBend(tip) < BACKWARD) return null;

  const out: QuaternionKeyframe[][] = [[], [], []];
  for (const { t_ms, q } of base) {
    const bendAt = (t: QuaternionKeyframe[]) => Math.max(0, about(sampleQuatTrack(t, t_ms, "slerp"), 1) * away);
    const { shape, tipCurl } = decodeThumb(about(q, 0), Math.max(0, about(q, 1) * away), bendAt(middle), bendAt(tip));
    const right = thumbToBones(shape, tipCurl);
    ([0, 1, 2] as const).forEach((j) => {
      const r = right[fingerBone("right", "Thumb", j)]!;
      out[j]!.push({ t_ms, q: side === "right" ? r : mirrorX(r) });
    });
  }
  return Object.fromEntries(names.map((n, j) => [n, out[j]!]));
}

const repaired = new WeakMap<SignClip, SignClip>();

/** The clip with sound thumbs (the same object when there is nothing to repair). */
export function repairThumbs(clip: SignClip): SignClip {
  let result = repaired.get(clip);
  if (!result) {
    const right = repairSide(clip, "right");
    const left = repairSide(clip, "left");
    result = right || left ? { ...clip, bone_tracks: { ...clip.bone_tracks, ...right, ...left } } : clip;
    repaired.set(clip, result);
  }
  return result;
}
