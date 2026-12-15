/**
 * VRM skin loader (VRM 1.0 first-class; VRM 0.x auto-rotated to the 1.0
 * convention by three-vrm). The engine drives three-vrm's *normalized*
 * humanoid bones, which share the identity-rest, +Z-facing frame of
 * `.signclip.json` quaternion tracks.
 */

import { VRMLoaderPlugin, VRMUtils, type VRM } from "@pixiv/three-vrm";
import { Vector3, type Object3D } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { AvatarRig } from "./avatarRig";
import type { SkinLoader } from "./skinRegistry";

export class VrmAvatar implements AvatarRig {
  readonly root: Object3D;
  readonly expressionNames: readonly string[];
  readonly eyeHeight: number;

  constructor(
    readonly skinId: string,
    private readonly vrm: VRM,
  ) {
    this.root = vrm.scene;
    this.expressionNames = (vrm.expressionManager?.expressions ?? []).map((e) => e.expressionName);
    vrm.scene.updateMatrixWorld(true);
    const head = vrm.humanoid.getNormalizedBoneNode("head");
    const pos = head ? head.getWorldPosition(new Vector3()) : new Vector3(0, 1.5, 0);
    this.eyeHeight = pos.y + 0.07;
    // Animated by us; disable frustum culling glitches on skinned meshes.
    vrm.scene.traverse((o) => {
      o.frustumCulled = false;
    });
  }

  /** VRM meta (license / author information) for display in the UI. */
  get meta(): VRM["meta"] {
    return this.vrm.meta;
  }

  getBone(name: string): Object3D | null {
    // Names come from clips: ignore anything that is not a VRM humanoid bone.
    try {
      return this.vrm.humanoid.getNormalizedBoneNode(name as never) ?? null;
    } catch {
      return null;
    }
  }

  setExpression(name: string, weight: number): void {
    this.vrm.expressionManager?.setValue(name, weight);
  }

  update(deltaSeconds: number): void {
    this.vrm.update(deltaSeconds);
  }

  dispose(): void {
    this.vrm.scene.removeFromParent();
    VRMUtils.deepDispose(this.vrm.scene);
  }
}

export async function loadVrmFromUrl(skinId: string, url: string): Promise<VrmAvatar> {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  const gltf = await loader.loadAsync(url);
  const vrm = gltf.userData.vrm as VRM | undefined;
  if (!vrm) throw new Error("file is not a VRM model");
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  VRMUtils.rotateVRM0(vrm);
  return new VrmAvatar(skinId, vrm);
}

export const vrmSkinLoader: SkinLoader = (entry, ctx) => {
  const url = entry.url ?? (entry.file ? ctx.resolveFile(entry.file) : null);
  if (!url) return Promise.reject(new Error("vrm skin has no file or url"));
  return loadVrmFromUrl(entry.skin_id, url);
};
