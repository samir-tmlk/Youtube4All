import { describe, expect, it } from "vitest";
import { Vector3 } from "three";
import { ENGINE_BONES } from "@/core/engine/bones";
import { fingerspellFrame } from "@/core/engine/fingerspeller";
import { worldTransform } from "@/core/engine/kinematics";
import { MannequinAvatar } from "@/core/engine/mannequinAvatar";

describe("procedural mannequin skin", () => {
  it("exposes every bone the engine drives", () => {
    const m = new MannequinAvatar();
    for (const b of ENGINE_BONES) expect(m.getBone(b), b).not.toBeNull();
    m.dispose();
  });

  it("matches the canonical kinematics used by the engine (three.js cross-check)", () => {
    const m = new MannequinAvatar();
    const pose = fingerspellFrame("V", 0.5).pose;
    for (const [name, q] of Object.entries(pose.bones)) m.getBone(name)?.quaternion.set(q[0], q[1], q[2], q[3]);
    m.root.updateMatrixWorld(true);
    for (const bone of ["rightUpperArm", "rightLowerArm", "rightHand"]) {
      const three = m.getBone(bone)!.getWorldPosition(new Vector3());
      const ours = worldTransform(bone, pose.bones).position;
      expect(three.distanceTo(new Vector3(...ours)), bone).toBeLessThan(1e-6);
    }
    m.dispose();
  });

  it("renders brow and mouth expressions by moving face features", () => {
    const m = new MannequinAvatar();
    const head = m.getBone("head")!;
    const browY = () => head.children.map((c) => c.position.y).filter((y) => y > 0.14)[0]!;
    const before = browY();
    m.setExpression("browInnerUp", 1);
    m.update(0);
    expect(browY()).toBeGreaterThan(before);
    m.dispose();
  });
});
