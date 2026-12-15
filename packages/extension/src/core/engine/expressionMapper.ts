/**
 * ExpressionMapper — resolves engine expression weights (ARKit 52 blendshape
 * names and/or VRM 1.0 preset names) onto what the active avatar supports.
 *
 * Resolution order per input name:
 *  1. Exact (case-insensitive) match on the avatar, e.g. "perfect sync" VRM
 *     models that ship all 52 ARKit blendshapes as custom expressions.
 *  2. Graceful fallback to standard VRM 1.0 presets via a weighted table
 *     (e.g. `browInnerUp` -> `surprised`, `jawOpen` -> `aa`).
 *
 * Multiple inputs contributing to one output are combined with `max` so that
 * presets never oversaturate.
 */

export const ARKIT_BLENDSHAPES = [
  "browDownLeft",
  "browDownRight",
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "cheekPuff",
  "cheekSquintLeft",
  "cheekSquintRight",
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "eyeLookDownLeft",
  "eyeLookDownRight",
  "eyeLookInLeft",
  "eyeLookInRight",
  "eyeLookOutLeft",
  "eyeLookOutRight",
  "eyeLookUpLeft",
  "eyeLookUpRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "eyeWideLeft",
  "eyeWideRight",
  "jawForward",
  "jawLeft",
  "jawOpen",
  "jawRight",
  "mouthClose",
  "mouthDimpleLeft",
  "mouthDimpleRight",
  "mouthFrownLeft",
  "mouthFrownRight",
  "mouthFunnel",
  "mouthLeft",
  "mouthLowerDownLeft",
  "mouthLowerDownRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthPucker",
  "mouthRight",
  "mouthRollLower",
  "mouthRollUpper",
  "mouthShrugLower",
  "mouthShrugUpper",
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthStretchLeft",
  "mouthStretchRight",
  "mouthUpperUpLeft",
  "mouthUpperUpRight",
  "noseSneerLeft",
  "noseSneerRight",
  "tongueOut",
] as const;

export type ArkitBlendshape = (typeof ARKIT_BLENDSHAPES)[number];

export const VRM_PRESETS = [
  "happy",
  "angry",
  "sad",
  "relaxed",
  "surprised",
  "aa",
  "ih",
  "ou",
  "ee",
  "oh",
  "blink",
  "blinkLeft",
  "blinkRight",
  "lookUp",
  "lookDown",
  "lookLeft",
  "lookRight",
  "neutral",
] as const;

export type VrmPreset = (typeof VRM_PRESETS)[number];

type Contribution = readonly [VrmPreset, number];

/**
 * ARKit -> VRM 1.0 preset fallback table. Every ARKit name has an entry;
 * an empty list means "no sensible preset equivalent" (silently dropped).
 */
export const ARKIT_TO_VRM_FALLBACK: Readonly<Record<ArkitBlendshape, readonly Contribution[]>> = {
  browDownLeft: [["angry", 0.5]],
  browDownRight: [["angry", 0.5]],
  browInnerUp: [["surprised", 0.55]],
  browOuterUpLeft: [["surprised", 0.35]],
  browOuterUpRight: [["surprised", 0.35]],
  cheekPuff: [["ou", 0.35]],
  cheekSquintLeft: [["happy", 0.3]],
  cheekSquintRight: [["happy", 0.3]],
  eyeBlinkLeft: [["blinkLeft", 1]],
  eyeBlinkRight: [["blinkRight", 1]],
  eyeLookDownLeft: [["lookDown", 0.5]],
  eyeLookDownRight: [["lookDown", 0.5]],
  eyeLookInLeft: [["lookRight", 0.5]],
  eyeLookInRight: [["lookLeft", 0.5]],
  eyeLookOutLeft: [["lookLeft", 0.5]],
  eyeLookOutRight: [["lookRight", 0.5]],
  eyeLookUpLeft: [["lookUp", 0.5]],
  eyeLookUpRight: [["lookUp", 0.5]],
  eyeSquintLeft: [["angry", 0.2]],
  eyeSquintRight: [["angry", 0.2]],
  eyeWideLeft: [["surprised", 0.25]],
  eyeWideRight: [["surprised", 0.25]],
  jawForward: [],
  jawLeft: [],
  jawOpen: [["aa", 0.9]],
  jawRight: [],
  mouthClose: [],
  mouthDimpleLeft: [["happy", 0.15]],
  mouthDimpleRight: [["happy", 0.15]],
  mouthFrownLeft: [["sad", 0.5]],
  mouthFrownRight: [["sad", 0.5]],
  mouthFunnel: [["oh", 0.8]],
  mouthLeft: [],
  mouthLowerDownLeft: [["ee", 0.3]],
  mouthLowerDownRight: [["ee", 0.3]],
  mouthPressLeft: [["neutral", 0.3]],
  mouthPressRight: [["neutral", 0.3]],
  mouthPucker: [["ou", 0.9]],
  mouthRight: [],
  mouthRollLower: [],
  mouthRollUpper: [],
  mouthShrugLower: [["sad", 0.2]],
  mouthShrugUpper: [],
  mouthSmileLeft: [["happy", 0.6]],
  mouthSmileRight: [["happy", 0.6]],
  mouthStretchLeft: [["ih", 0.5]],
  mouthStretchRight: [["ih", 0.5]],
  mouthUpperUpLeft: [["ee", 0.2]],
  mouthUpperUpRight: [["ee", 0.2]],
  noseSneerLeft: [["angry", 0.3]],
  noseSneerRight: [["angry", 0.3]],
  tongueOut: [],
};

const ARKIT_LOWER = new Map<string, ArkitBlendshape>(ARKIT_BLENDSHAPES.map((n) => [n.toLowerCase(), n]));

export class ExpressionMapper {
  /** lower-case name -> exact avatar expression name */
  private readonly available = new Map<string, string>();

  constructor(avatarExpressionNames: Iterable<string>) {
    for (const name of avatarExpressionNames) this.available.set(name.toLowerCase(), name);
  }

  /** True when the avatar exposes every ARKit blendshape ("perfect sync"). */
  get supportsFullArkit(): boolean {
    return ARKIT_BLENDSHAPES.every((n) => this.available.has(n.toLowerCase()));
  }

  /** Names of the avatar expressions that this mapper may write to. */
  get outputNames(): string[] {
    return [...this.available.values()];
  }

  map(input: Readonly<Record<string, number>>): Record<string, number> {
    const out: Record<string, number> = {};
    const put = (name: string, v: number) => {
      const w = Math.max(0, Math.min(1, v));
      if (w > (out[name] ?? 0)) out[name] = w;
    };
    for (const [rawName, weight] of Object.entries(input)) {
      if (!(weight > 0)) continue;
      const lower = rawName.toLowerCase();
      const direct = this.available.get(lower);
      if (direct) {
        put(direct, weight);
        continue;
      }
      const arkit = ARKIT_LOWER.get(lower);
      if (!arkit) continue;
      for (const [preset, factor] of ARKIT_TO_VRM_FALLBACK[arkit]) {
        const target = this.available.get(preset.toLowerCase());
        if (target) put(target, weight * factor);
      }
    }
    return out;
  }
}
