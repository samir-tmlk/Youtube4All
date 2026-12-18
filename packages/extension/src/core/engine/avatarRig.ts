/**
 * Renderer-facing avatar abstraction. Both VRM 1.0 skins and the built-in
 * procedural mannequin implement this interface, so the engine can swap
 * skins at runtime without touching animation code.
 */

import type { Object3D } from "three";

export interface AvatarRig {
  readonly skinId: string;
  /** Root object added to the scene. */
  readonly root: Object3D;
  /** Expression names the avatar can display (ARKit and/or VRM presets). */
  readonly expressionNames: readonly string[];
  /** Photographic textures need studio lighting; flat-coloured avatars omit this. */
  readonly look?: "studio";
  /** World-space height of the eyes, used for camera framing (meters). */
  readonly eyeHeight: number;
  /** Returns the normalized humanoid bone node, or null when absent. */
  getBone(name: string): Object3D | null;
  setExpression(name: string, weight: number): void;
  /** Advances spring bones / expression updates. */
  update(deltaSeconds: number): void;
  dispose(): void;
}
