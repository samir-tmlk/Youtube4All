import { readFileSync } from "node:fs";
import { BufferGeometry, Mesh, Object3D, Quaternion, Vector3 } from "three";
import { beforeEach, describe, expect, it } from "vitest";
import { MhrAvatar } from "@/core/engine/mhrAvatar";
import { AVATARS } from "./helpers/avatars";

interface GltfNode {
  name: string;
  mesh?: number;
  translation?: [number, number, number];
  children?: number[];
}

interface Gltf {
  nodes: GltfNode[];
  meshes: { name: string; extras: { targetNames: string[] } }[];
}

function readGltf(path: string): Gltf {
  const file = readFileSync(path);
  return JSON.parse(file.subarray(20, 20 + file.readUInt32LE(12)).toString("utf8")) as Gltf;
}

/** The shipped skeleton, without meshes and textures (Node has no image decoder). */
function skeleton(gltf: Gltf): Object3D {
  const nodes = gltf.nodes.map((n) => {
    const o = new Object3D();
    o.name = n.name;
    if (n.translation) o.position.set(...n.translation);
    return o;
  });
  gltf.nodes.forEach((n, i) => n.children?.forEach((c) => nodes[i]!.add(nodes[c]!)));
  return nodes[0]!;
}

describe.each(AVATARS)("MhrAvatar $id", ({ id, path }) => {
  const gltf = readGltf(path);
  let model: Object3D;
  let avatar: MhrAvatar;
  const at = (n: string) => model.getObjectByName(n)!.getWorldPosition(new Vector3());
  const turn = (n: string) => model.getObjectByName(n)!.getWorldQuaternion(new Quaternion());

  beforeEach(() => {
    model = skeleton(gltf);
    avatar = new MhrAvatar(id, model);
  });

  it("rests in the engine's T-pose with straight fingers", () => {
    for (const [s, x] of [["r", -1], ["l", 1]] as const) {
      for (const [a, b] of [["uparm", "lowarm"], ["lowarm", "wrist"], ["index1", "index2"], ["pinky2", "pinky3"]] as const) {
        const d = at(`${s}_${b}`).sub(at(`${s}_${a}`)).normalize();
        expect(d.x * x, `${s}_${a}`).toBeGreaterThan(0.9999);
      }
    }
    expect(avatar.eyeHeight).toBeGreaterThan(1.5);
  });

  it("keeps every joint on its proxy when posed", () => {
    avatar.getBone("rightUpperArm")!.quaternion.setFromAxisAngle(new Vector3(0, 0, 1), 1.1);
    avatar.getBone("rightLowerArm")!.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), 1.4);
    avatar.getBone("rightHand")!.quaternion.setFromAxisAngle(new Vector3(1, 0, 0), 1.3);
    avatar.update();
    for (const [bone, joint] of [["rightHand", "r_wrist"], ["rightIndexDistal", "r_index3"]] as const) {
      expect(avatar.getBone(bone)!.getWorldPosition(new Vector3()).distanceTo(at(joint))).toBeLessThan(1e-4);
    }
  });

  it("spreads a turned wrist along the forearm, so the skin does not pinch", () => {
    const helpers = ["r_lowarm_twist1_proc", "r_lowarm_twist4_proc", "r_wrist_twist", "r_wrist"];
    const before = helpers.map(turn);
    avatar.getBone("rightHand")!.quaternion.setFromAxisAngle(new Vector3(1, 0, 0), 1.5);
    avatar.update();
    const angles = helpers.map((h, i) => before[i]!.angleTo(turn(h)));
    [0.3, 1.2, 1.5, 1.5].forEach((want, i) => expect(angles[i], helpers[i]).toBeCloseTo(want, 3));
  });

  it("ships the face shapes that carry ASL grammar", () => {
    const names = gltf.meshes.find((m) => m.name === "face")!.extras.targetNames;
    for (const n of ["browInnerUp", "browDownLeft", "browOuterUpRight", "eyeBlinkLeft", "eyeSquintRight", "jawOpen", "mouthPucker", "cheekPuff"]) {
      expect(names).toContain(n);
    }
  });

  it("turns real eyeballs, which the lids follow", () => {
    const meshes = gltf.meshes.map((m) => m.name);
    expect(meshes).toContain("eyes");
    const before = turn("l_eye");
    avatar.getBone("leftEye")!.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), 0.3);
    avatar.update();
    expect(before.angleTo(turn("l_eye"))).toBeCloseTo(0.3, 3);
  });

  it("closes the lips only as far as the jaw is open", () => {
    const face = new Mesh(new BufferGeometry());
    face.morphTargetDictionary = { jawOpen: 0, mouthClose: 1 };
    face.morphTargetInfluences = [0, 0];
    const model = skeleton(gltf);
    model.add(face);
    const a = new MhrAvatar("face", model);
    const closed = (jaw: number) => {
      a.setExpression("jawOpen", jaw);
      a.setExpression("mouthClose", 0.3);
      a.update();
      return face.morphTargetInfluences![1];
    };
    expect(closed(0)).toBe(0);
    expect(closed(0.2)).toBeCloseTo(0.2);
    expect(closed(0.9)).toBeCloseTo(0.3);
  });

  it("rejects a file without the MHR skeleton", () => {
    expect(() => new MhrAvatar("x", new Object3D())).toThrow(/not an MHR model/);
  });
});
