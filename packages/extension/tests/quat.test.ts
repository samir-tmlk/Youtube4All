import { describe, expect, it } from "vitest";
import {
  type Quat,
  angleBetween,
  fromAxisAngle,
  fromEuler,
  hermiteQuat,
  mirrorX,
  multiply,
  normalize,
  rotateVec,
  slerp,
  smoothstep,
} from "@/core/math/quat";

const close = (a: readonly number[], b: readonly number[], eps = 1e-6) =>
  a.forEach((v, i) => expect(v).toBeCloseTo(b[i]!, -Math.log10(eps)));

describe("quaternion math", () => {
  it("slerp hits both endpoints and stays unit length", () => {
    const a = fromEuler(0.3, -0.2, 0.5);
    const b = fromEuler(-1.1, 0.7, 0.2);
    close(slerp(a, b, 0), a);
    close(slerp(a, b, 1), b);
    for (let t = 0; t <= 1; t += 0.1) expect(Math.hypot(...slerp(a, b, t))).toBeCloseTo(1, 9);
  });

  it("slerp takes the shortest arc across the hemisphere boundary", () => {
    const a = fromAxisAngle([0, 0, 1], 0.1);
    const bNeg = fromAxisAngle([0, 0, 1], 0.3).map((v) => -v) as Quat;
    const mid = slerp(a, bNeg, 0.5);
    expect(angleBetween(mid, fromAxisAngle([0, 0, 1], 0.2))).toBeLessThan(1e-6);
  });

  it("rotateVec matches the right-handed axis-angle convention", () => {
    close(rotateVec(fromAxisAngle([0, 0, 1], Math.PI / 2), [1, 0, 0]), [0, 1, 0]);
    close(rotateVec(fromAxisAngle([0, 1, 0], Math.PI / 2), [0, 0, 1]), [1, 0, 0]);
  });

  it("multiply composes rotations (b applied first)", () => {
    const a = fromAxisAngle([0, 1, 0], Math.PI / 2);
    const b = fromAxisAngle([1, 0, 0], Math.PI / 2);
    close(rotateVec(multiply(a, b), [0, 1, 0]), rotateVec(a, rotateVec(b, [0, 1, 0])));
  });

  it("fromEuler follows XYZ intrinsic order like three.js", () => {
    const q = fromEuler(0.4, 0.5, 0.6);
    const expected = multiply(multiply(fromAxisAngle([1, 0, 0], 0.4), fromAxisAngle([0, 1, 0], 0.5)), fromAxisAngle([0, 0, 1], 0.6));
    close(q, expected);
  });

  it("mirrorX reflects rotations across the sagittal plane", () => {
    const q = fromEuler(0.3, 0.4, 0.9);
    const v: [number, number, number] = [-0.3, 0.2, 0.5];
    const mirroredV: [number, number, number] = [0.3, 0.2, 0.5];
    const r = rotateVec(q, v);
    close(rotateVec(mirrorX(q), mirroredV), [-r[0], r[1], r[2]]);
  });

  it("hermite interpolation passes through its control points", () => {
    const p0 = normalize([0.1, 0.2, 0.3, 0.9]);
    const p1 = normalize([0.3, -0.1, 0.2, 0.9]);
    const zero: Quat = [0, 0, 0, 0];
    close(hermiteQuat(p0, zero, p1, zero, 0), p0);
    close(hermiteQuat(p0, zero, p1, zero, 1), p1);
  });

  it("smoothstep is a clamped cubic Hermite ease", () => {
    expect(smoothstep(-1)).toBe(0);
    expect(smoothstep(0.5)).toBe(0.5);
    expect(smoothstep(2)).toBe(1);
  });
});
