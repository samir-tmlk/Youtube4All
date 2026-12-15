/**
 * VRM 1.0 humanoid bone names used by the sign engine (camelCase, matching
 * `@pixiv/three-vrm` `VRMHumanBoneName` and `.signclip.json` `bone_tracks`).
 */

export const FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"] as const;
export type FingerName = (typeof FINGER_NAMES)[number];

export type Side = "left" | "right";

/** Finger joint suffixes per finger, proximal to distal (VRM 1.0 naming). */
export const FINGER_JOINTS: Record<FingerName, readonly [string, string, string]> = {
  Thumb: ["Metacarpal", "Proximal", "Distal"],
  Index: ["Proximal", "Intermediate", "Distal"],
  Middle: ["Proximal", "Intermediate", "Distal"],
  Ring: ["Proximal", "Intermediate", "Distal"],
  Little: ["Proximal", "Intermediate", "Distal"],
};

export function fingerBone(side: Side, finger: FingerName, joint: 0 | 1 | 2): string {
  return `${side}${finger}${FINGER_JOINTS[finger][joint]}`;
}

export function armBones(side: Side) {
  return {
    shoulder: `${side}Shoulder`,
    upperArm: `${side}UpperArm`,
    lowerArm: `${side}LowerArm`,
    hand: `${side}Hand`,
  } as const;
}

export const SPINE_BONES = ["hips", "spine", "chest", "upperChest", "neck", "head"] as const;

function sideBones(side: Side): string[] {
  const arm = armBones(side);
  const out: string[] = [arm.shoulder, arm.upperArm, arm.lowerArm, arm.hand];
  for (const f of FINGER_NAMES) {
    for (const j of [0, 1, 2] as const) out.push(fingerBone(side, f, j));
  }
  return out;
}

/** Every bone the engine may drive. */
export const ENGINE_BONES: readonly string[] = [
  ...SPINE_BONES,
  ...sideBones("left"),
  ...sideBones("right"),
];

/** Swaps the `left` / `right` prefix of a bone name (no-op for center bones). */
export function mirrorBoneName(name: string): string {
  if (name.startsWith("left")) return `right${name.slice(4)}`;
  if (name.startsWith("right")) return `left${name.slice(5)}`;
  return name;
}

export function boneSide(name: string): Side | null {
  if (name.startsWith("left")) return "left";
  if (name.startsWith("right")) return "right";
  return null;
}
