/**
 * Built-in procedural mannequin skin (CC0).
 *
 * A dependency-free humanoid assembled from primitives whose bone hierarchy
 * mirrors the VRM 1.0 normalized humanoid (identity rest rotations, facing
 * +Z), so it accepts exactly the same poses as a real VRM avatar. It renders
 * a subset of ARKit blendshapes natively (brows, eyes, mouth, cheeks), which
 * exercises the "direct ARKit" path of the ExpressionMapper.
 */

import {
  CapsuleGeometry,
  Color,
  Group,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  Quaternion,
  SphereGeometry,
  BoxGeometry,
  TorusGeometry,
  CircleGeometry,
  Vector3,
  type Material,
  type BufferGeometry,
} from "three";
import type { AvatarRig } from "./avatarRig";
import { type Side, FINGER_NAMES, fingerBone } from "./bones";
import { CANONICAL_SKELETON } from "./kinematics";

export const MANNEQUIN_EXPRESSIONS = [
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "browDownLeft",
  "browDownRight",
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "eyeWideLeft",
  "eyeWideRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "jawOpen",
  "mouthPucker",
  "mouthFunnel",
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthFrownLeft",
  "mouthFrownRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthStretchLeft",
  "mouthStretchRight",
  "cheekPuff",
] as const;

interface FingerLayout {
  base: [number, number, number];
  dir: [number, number, number];
  lengths: [number, number, number];
  radius: number;
}

/** Right-hand finger layout relative to the hand joint (left is mirrored). */
const RIGHT_FINGERS: Record<(typeof FINGER_NAMES)[number], FingerLayout> = {
  Thumb: { base: [-0.02, -0.006, 0.026], dir: [-0.6, -0.15, 0.78], lengths: [0.04, 0.032, 0.028], radius: 0.0105 },
  Index: { base: [-0.088, 0, 0.026], dir: [-1, 0, 0], lengths: [0.044, 0.027, 0.022], radius: 0.0095 },
  Middle: { base: [-0.092, 0, 0.008], dir: [-1, 0, 0], lengths: [0.048, 0.03, 0.023], radius: 0.0095 },
  Ring: { base: [-0.088, 0, -0.01], dir: [-1, 0, 0], lengths: [0.045, 0.028, 0.022], radius: 0.009 },
  Little: { base: [-0.08, 0, -0.027], dir: [-1, 0, 0], lengths: [0.036, 0.022, 0.019], radius: 0.008 },
};

const UP = new Vector3(0, 1, 0);

export class MannequinAvatar implements AvatarRig {
  readonly root = new Group();
  readonly expressionNames: readonly string[] = MANNEQUIN_EXPRESSIONS;
  readonly eyeHeight = 1.65;

  private readonly bones = new Map<string, Object3D>();
  private readonly weights = new Map<string, number>();
  private readonly geometries: BufferGeometry[] = [];
  private readonly materials: Material[] = [];
  private readonly face: {
    browL: Object3D;
    browR: Object3D;
    eyeL: Object3D;
    eyeR: Object3D;
    mouth: Object3D;
    cheekL: Object3D;
    cheekR: Object3D;
    cavity: Object3D;
  };

  constructor(readonly skinId = "mannequin", palette = { skin: "#d9c2a7", shirt: "#2f6fde", feature: "#2a2a35" }) {
    this.root.name = "Youtube4AllMannequin";
    const skin = this.material(palette.skin, 0.65);
    const shirt = this.material(palette.shirt, 0.8);
    const feature = this.material(palette.feature, 0.4);

    // Skeleton (positions only: rest rotations are identity, as in VRM normalized space).
    for (const [name, def] of Object.entries(CANONICAL_SKELETON)) {
      const node = new Object3D();
      node.name = name;
      node.position.set(...def.offset);
      this.bones.set(name, node);
    }
    for (const [name, def] of Object.entries(CANONICAL_SKELETON)) {
      const node = this.bones.get(name)!;
      if (def.parent) this.bones.get(def.parent)!.add(node);
      else this.root.add(node);
    }
    for (const side of ["left", "right"] as const) this.buildHand(side, skin);

    // Body volumes.
    const torso = this.mesh(new CapsuleGeometry(0.12, 0.3, 6, 16), shirt);
    torso.scale.set(1.3, 1, 0.85);
    torso.position.set(0, 0.17, 0);
    this.bone("spine").add(torso);
    const pelvis = this.mesh(new CapsuleGeometry(0.11, 0.08, 6, 16), shirt);
    pelvis.scale.set(1.35, 1, 0.85);
    pelvis.position.set(0, -0.02, 0);
    this.bone("hips").add(pelvis);
    const shoulders = this.mesh(new CapsuleGeometry(0.06, 0.26, 6, 12), shirt);
    shoulders.rotation.z = Math.PI / 2;
    shoulders.position.set(0, 0.08, 0);
    this.bone("upperChest").add(shoulders);
    this.limb("neck", [0, 0.09, 0], 0.045, skin);

    for (const side of ["left", "right"] as const) {
      const s = side === "left" ? 1 : -1;
      this.limb(`${side}UpperArm`, [s * 0.27, 0, 0], 0.045, shirt);
      this.limb(`${side}LowerArm`, [s * 0.24, 0, 0], 0.037, skin);
      const palm = this.mesh(new BoxGeometry(0.085, 0.024, 0.075), skin);
      palm.position.set(s * 0.05, 0, 0);
      this.bone(`${side}Hand`).add(palm);
    }

    // Head and face.
    const head = this.bone("head");
    const skull = this.mesh(new SphereGeometry(0.1, 32, 24), skin);
    skull.scale.set(0.92, 1.12, 0.98);
    skull.position.set(0, 0.1, 0);
    head.add(skull);
    const eyeGeo = new SphereGeometry(0.012, 16, 12);
    // Bold brows and a mouth with an inner cavity: non-manual markers (raised /
    // furrowed brows, mouth morphemes) must read at overlay size.
    const browGeo = new BoxGeometry(0.044, 0.0105, 0.01);
    const mk = (geo: BufferGeometry, x: number, y: number, z: number) => {
      const m = this.mesh(geo, feature);
      m.position.set(x, y, z);
      head.add(m);
      return m;
    };
    const eyeL = mk(eyeGeo, 0.035, 0.115, 0.088);
    const eyeR = mk(eyeGeo, -0.035, 0.115, 0.088);
    const browL = mk(browGeo, 0.036, 0.143, 0.092);
    const browR = mk(browGeo, -0.036, 0.143, 0.092);
    const mouth = this.mesh(new TorusGeometry(0.018, 0.0045, 8, 24), feature);
    mouth.position.set(0, 0.052, 0.092);
    head.add(mouth);
    const cavity = this.mesh(new CircleGeometry(0.017, 24), this.material("#4a1f24", 0.9));
    cavity.position.set(0, 0.052, 0.0905);
    head.add(cavity);
    const cheekGeo = new SphereGeometry(0.03, 16, 12);
    const cheekL = this.mesh(cheekGeo, skin);
    const cheekR = this.mesh(cheekGeo, skin);
    cheekL.position.set(0.045, 0.06, 0.06);
    cheekR.position.set(-0.045, 0.06, 0.06);
    cheekL.scale.setScalar(0.01);
    cheekR.scale.setScalar(0.01);
    head.add(cheekL, cheekR);
    this.face = { browL, browR, eyeL, eyeR, mouth, cheekL, cheekR, cavity };
    this.update(0);
  }

  getBone(name: string): Object3D | null {
    return this.bones.get(name) ?? null;
  }

  setExpression(name: string, weight: number): void {
    this.weights.set(name, weight);
  }

  update(_deltaSeconds: number): void {
    const w = (n: string) => this.weights.get(n) ?? 0;
    const { browL, browR, eyeL, eyeR, mouth, cheekL, cheekR, cavity } = this.face;
    for (const [brow, side] of [
      [browL, "Left"],
      [browR, "Right"],
    ] as const) {
      const up = Math.max(w("browInnerUp") * 0.8, w(`browOuterUp${side}`));
      const down = w(`browDown${side}`);
      brow.position.y = 0.143 + 0.022 * up - 0.011 * down;
      // Furrow: inner ends drop and pull together; raise: gentle arch.
      brow.position.x = (side === "Left" ? 1 : -1) * (0.036 - 0.006 * down);
      const sign = side === "Left" ? 1 : -1;
      brow.rotation.z = sign * (0.5 * down - 0.25 * w("browInnerUp"));
    }
    for (const [eye, side] of [
      [eyeL, "Left"],
      [eyeR, "Right"],
    ] as const) {
      const open = 1 - w(`eyeBlink${side}`) - 0.4 * w(`eyeSquint${side}`) + 0.35 * w(`eyeWide${side}`);
      eye.scale.set(1, Math.max(0.08, open), 1);
    }
    const jaw = w("jawOpen");
    const pucker = Math.max(w("mouthPucker"), w("mouthFunnel"));
    const smile = (w("mouthSmileLeft") + w("mouthSmileRight")) / 2;
    const frown = (w("mouthFrownLeft") + w("mouthFrownRight")) / 2;
    const press = (w("mouthPressLeft") + w("mouthPressRight")) / 2;
    const stretch = (w("mouthStretchLeft") + w("mouthStretchRight")) / 2;
    const roll = w("mouthRollLower");
    const sx = Math.max(0.4, 1 + 0.6 * smile + 0.5 * stretch - 0.55 * pucker + 0.15 * press);
    // Pressed lips ("mm", "tight") flatten to a line; jaw opening ("cha") is tall.
    const sy = Math.max(0.1, 0.35 + 1.7 * jaw + 0.55 * pucker - 0.3 * press - 0.15 * roll);
    mouth.scale.set(sx, sy, 1);
    mouth.position.y = 0.052 + 0.005 * smile - 0.005 * frown - 0.008 * jaw;
    // The dark cavity shows only when the mouth is open.
    const open = Math.max(0, sy - 0.45) / 1.6;
    cavity.visible = open > 0.02;
    cavity.scale.set(sx * 0.85, Math.min(1, open) * 1.6 * 0.85, 1);
    cavity.position.y = mouth.position.y;
    const puff = w("cheekPuff");
    cheekL.scale.setScalar(0.01 + puff);
    cheekR.scale.setScalar(0.01 + puff);
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.root.removeFromParent();
  }

  // --- construction helpers ---------------------------------------------------

  private bone(name: string): Object3D {
    const b = this.bones.get(name);
    if (!b) throw new Error(`Mannequin bone missing: ${name}`);
    return b;
  }

  private material(color: string, roughness: number): MeshStandardMaterial {
    const m = new MeshStandardMaterial({ color: new Color(color), roughness, metalness: 0 });
    this.materials.push(m);
    return m;
  }

  private mesh(geo: BufferGeometry, mat: Material): Mesh {
    this.geometries.push(geo);
    return new Mesh(geo, mat);
  }

  /** Adds a capsule spanning from a bone's origin along `offset`. */
  private limb(boneName: string, offset: [number, number, number], radius: number, mat: Material): void {
    const dir = new Vector3(...offset);
    const len = dir.length();
    const m = this.mesh(new CapsuleGeometry(radius, Math.max(0.001, len - radius), 6, 12), mat);
    m.position.copy(dir.clone().multiplyScalar(0.5));
    m.quaternion.copy(new Quaternion().setFromUnitVectors(UP, dir.clone().normalize()));
    this.bone(boneName).add(m);
  }

  private buildHand(side: Side, mat: Material): void {
    const mirror = side === "left" ? -1 : 1;
    const hand = this.bone(`${side}Hand`);
    for (const finger of FINGER_NAMES) {
      const layout = RIGHT_FINGERS[finger];
      const dir = new Vector3(layout.dir[0] * mirror, layout.dir[1], layout.dir[2]).normalize();
      let parent: Object3D = hand;
      let offset = new Vector3(layout.base[0] * mirror, layout.base[1], layout.base[2]);
      for (const j of [0, 1, 2] as const) {
        const node = new Object3D();
        node.name = fingerBone(side, finger, j);
        node.position.copy(offset);
        parent.add(node);
        this.bones.set(node.name, node);
        const len = layout.lengths[j];
        const seg = this.mesh(new CapsuleGeometry(layout.radius, Math.max(0.001, len - layout.radius), 4, 8), mat);
        seg.position.copy(dir.clone().multiplyScalar(len / 2));
        seg.quaternion.copy(new Quaternion().setFromUnitVectors(UP, dir));
        node.add(seg);
        parent = node;
        offset = dir.clone().multiplyScalar(len);
      }
    }
  }
}

export function createMannequin(skinId = "mannequin"): MannequinAvatar {
  return new MannequinAvatar(skinId);
}
