/**
 * Allocation-light quaternion and vector helpers operating on plain tuples.
 *
 * Quaternions use the same `[x, y, z, w]` layout as `.signclip.json` files so
 * clip data can be sampled without conversion. All rotations follow the
 * right-handed, Y-up glTF / VRM 1.0 convention (model faces +Z).
 */

export type Quat = [number, number, number, number];
export type Vec3 = [number, number, number];

export const IDENTITY: Readonly<Quat> = Object.freeze([0, 0, 0, 1]) as Readonly<Quat>;

export function quat(x = 0, y = 0, z = 0, w = 1): Quat {
  return [x, y, z, w];
}

export function cloneQuat(q: Readonly<Quat>): Quat {
  return [q[0], q[1], q[2], q[3]];
}

export function dot(a: Readonly<Quat>, b: Readonly<Quat>): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

export function normalize(q: Readonly<Quat>): Quat {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-12 || !Number.isFinite(len)) return [0, 0, 0, 1];
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

export function negate(q: Readonly<Quat>): Quat {
  return [-q[0], -q[1], -q[2], -q[3]];
}

export function conjugate(q: Readonly<Quat>): Quat {
  return [-q[0], -q[1], -q[2], q[3]];
}

/** Hamilton product `a * b` (apply `b` first, then `a`). */
export function multiply(a: Readonly<Quat>, b: Readonly<Quat>): Quat {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function fromAxisAngle(axis: Readonly<Vec3>, angle: number): Quat {
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (len < 1e-12) return [0, 0, 0, 1];
  const s = Math.sin(angle / 2) / len;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
}

/**
 * Quaternion from intrinsic Euler angles applied in X, then Y, then Z order
 * (matches three.js `Euler` order "XYZ").
 */
export function fromEuler(x: number, y: number, z: number): Quat {
  const c1 = Math.cos(x / 2);
  const c2 = Math.cos(y / 2);
  const c3 = Math.cos(z / 2);
  const s1 = Math.sin(x / 2);
  const s2 = Math.sin(y / 2);
  const s3 = Math.sin(z / 2);
  return [
    s1 * c2 * c3 + c1 * s2 * s3,
    c1 * s2 * c3 - s1 * c2 * s3,
    c1 * c2 * s3 + s1 * s2 * c3,
    c1 * c2 * c3 - s1 * s2 * s3,
  ];
}

/** Returns `b`, flipped if needed so it lies in the same hemisphere as `a`. */
export function alignHemisphere(a: Readonly<Quat>, b: Readonly<Quat>): Quat {
  return dot(a, b) < 0 ? negate(b) : cloneQuat(b);
}

/**
 * Spherical linear interpolation along the shortest arc, or, with `asSigned`,
 * along the arc the quaternion signs describe (which may exceed half a turn).
 */
export function slerp(a: Readonly<Quat>, b: Readonly<Quat>, t: number, asSigned = false): Quat {
  let bx = b[0];
  let by = b[1];
  let bz = b[2];
  let bw = b[3];
  let cos = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;
  // Nearly a full turn has no defined axis, so it always takes the short way.
  if (cos < (asSigned ? -0.9995 : 0)) {
    cos = -cos;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }
  let k0: number;
  let k1: number;
  if (cos > 0.9995) {
    // Nearly parallel: fall back to normalized lerp to avoid division by ~0.
    k0 = 1 - t;
    k1 = t;
  } else {
    const theta = Math.acos(Math.min(1, cos));
    const sin = Math.sin(theta);
    k0 = Math.sin((1 - t) * theta) / sin;
    k1 = Math.sin(t * theta) / sin;
  }
  return normalize([
    a[0] * k0 + bx * k1,
    a[1] * k0 + by * k1,
    a[2] * k0 + bz * k1,
    a[3] * k0 + bw * k1,
  ]);
}

/** Angle in radians of the rotation taking `a` to `b` (0..PI). */
export function angleBetween(a: Readonly<Quat>, b: Readonly<Quat>): number {
  const d = Math.min(1, Math.abs(dot(normalize(a), normalize(b))));
  return 2 * Math.acos(d);
}

/** Rotates vector `v` by unit quaternion `q`. */
export function rotateVec(q: Readonly<Quat>, v: Readonly<Vec3>): Vec3 {
  const [qx, qy, qz, qw] = q;
  const [vx, vy, vz] = v;
  // t = 2 * cross(q.xyz, v)
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

/**
 * Mirrors a rotation across the sagittal (YZ) plane, i.e. `x -> -x`.
 * Used to retarget right-hand clips to the left hand and vice versa.
 */
export function mirrorX(q: Readonly<Quat>): Quat {
  return [q[0], -q[1], -q[2], q[3]];
}

/**
 * Cubic Hermite interpolation on quaternion components with explicit tangents,
 * renormalized. Inputs must already be hemisphere-aligned.
 */
export function hermiteQuat(
  p0: Readonly<Quat>,
  m0: Readonly<Quat>,
  p1: Readonly<Quat>,
  m1: Readonly<Quat>,
  t: number,
): Quat {
  const t2 = t * t;
  const t3 = t2 * t;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;
  return normalize([
    h00 * p0[0] + h10 * m0[0] + h01 * p1[0] + h11 * m1[0],
    h00 * p0[1] + h10 * m0[1] + h01 * p1[1] + h11 * m1[1],
    h00 * p0[2] + h10 * m0[2] + h01 * p1[2] + h11 * m1[2],
    h00 * p0[3] + h10 * m0[3] + h01 * p1[3] + h11 * m1[3],
  ]);
}

/** Scalar cubic Hermite basis evaluation. */
export function hermiteScalar(p0: number, m0: number, p1: number, m1: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    (2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1
  );
}

/** Cubic Hermite ease (zero tangents at both ends): 3t² − 2t³. */
export function smoothstep(t: number): number {
  const x = clamp01(t);
  return x * x * (3 - 2 * x);
}

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// --- Vec3 helpers -----------------------------------------------------------

export function vAdd(a: Readonly<Vec3>, b: Readonly<Vec3>): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vSub(a: Readonly<Vec3>, b: Readonly<Vec3>): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vScale(a: Readonly<Vec3>, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vCross(a: Readonly<Vec3>, b: Readonly<Vec3>): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function vLength(a: Readonly<Vec3>): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vNormalize(a: Readonly<Vec3>): Vec3 {
  const len = vLength(a);
  return len < 1e-12 ? [0, 0, 0] : [a[0] / len, a[1] / len, a[2] / len];
}

export function vDot(a: Readonly<Vec3>, b: Readonly<Vec3>): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/**
 * Shortest-arc rotation taking direction `from` onto direction `to` (both
 * need not be unit length). Antiparallel inputs rotate by pi about any
 * axis orthogonal to `from`.
 */
export function fromUnitVectors(from: Readonly<Vec3>, to: Readonly<Vec3>): Quat {
  const a = vNormalize(from);
  const b = vNormalize(to);
  const d = vDot(a, b);
  if (d < -0.999999) {
    let axis = vCross([1, 0, 0], a);
    if (vLength(axis) < 1e-6) axis = vCross([0, 1, 0], a);
    return fromAxisAngle(vNormalize(axis), Math.PI);
  }
  const c = vCross(a, b);
  return normalize([c[0], c[1], c[2], 1 + d]);
}
