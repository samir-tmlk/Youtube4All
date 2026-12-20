"""Retarget 3D holistic pose landmarks (MediaPipe or SMPL-X+WiLoR) to VRM 1.0 SignClip.

Coordinate convention:
- Unified PoseFrame uses VRM 1.0 right-handed Y-up meters:
  +X = signer's left, +Y = up, +Z = forward toward viewer.
- MediaPipe world/image coordinates have +X toward image right (= signer's left for a
  camera-facing signer), +Y downward, and +Z away from camera.
  The proper rotation (det = +1, preserving chirality) to VRM 1.0 is therefore:
  `(x, y, z) -> (x, -y, -z)` (180-degree rotation around the X axis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sign_dsl import (
    DominantHand,
    QuaternionKeyframe,
    ScalarKeyframe,
    SignClip,
    SignLanguageCode,
    SignStroke,
)
from sign_dsl.models import ClipSource

from .biomechanical_qc import normalize_quat
from .smoothing import (
    Quat,
    Vec3,
    clamp_quaternion_track_velocity,
    smooth_quaternion_track,
    smooth_vec3_sequence,
)

# MediaPipe Pose Landmark indices (subset needed for upper-body signing)
MP_NOSE = 0
MP_LEFT_EAR = 7
MP_RIGHT_EAR = 8
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16

# MediaPipe Hand 21-landmark chains per finger: (base, proximal_end, intermediate_end, tip)
HAND_FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "Thumb": (1, 2, 3, 4),
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Little": (17, 18, 19, 20),
}

# Rest directions in VRM 1.0 T-pose (right-handed Y-up, facing +Z, character's left +X)
TPOSE_RIGHT_ARM = (-1.0, 0.0, 0.0)
TPOSE_LEFT_ARM = (1.0, 0.0, 0.0)
TPOSE_UP = (0.0, 1.0, 0.0)


@dataclass
class PoseFrame:
    """Unified per-frame 3D pose representation independent of capture backend."""

    t_ms: int
    pose_joints: dict[str, Vec3] = field(default_factory=dict)
    right_hand: list[Vec3] | None = None
    left_hand: list[Vec3] | None = None
    blendshapes: dict[str, float] = field(default_factory=dict)


@dataclass
class PoseSequence:
    """Sequence of PoseFrames extracted from a single sign video or capture."""

    sign_id: str
    language: SignLanguageCode
    fps: int
    source: ClipSource
    license: str
    frames: list[PoseFrame]
    anchor_hand: DominantHand = "right"


def convert_mediapipe_world_point(x: float, y: float, z: float) -> Vec3:
    """Convert MediaPipe coordinates (+X signer-left, +Y down, +Z away) to VRM 1.0 (+X left, +Y up, +Z forward).

    Proper 180-deg rotation about X (det = +1) so left/right chirality is preserved.
    """
    return (x, -y, -z)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _unit(v: Vec3) -> Vec3 | None:
    n = _norm(v)
    if n < 1e-6:
        return None
    return (v[0] / n, v[1] / n, v[2] / n)


def _mat3_to_quat(
    col_x: Vec3,
    col_y: Vec3,
    col_z: Vec3,
) -> Quat:
    """Convert a right-handed 3x3 orthonormal rotation matrix (columns = basis axes) to [x,y,z,w]."""
    m00, m10, m20 = col_x
    m01, m11, m21 = col_y
    m02, m12, m22 = col_z

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return normalize_quat((x, y, z, w))


def _quat_rotate_vec(q: Quat, v: Vec3) -> Vec3:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _remove_head_neutral_pitch(entries: list[tuple[int, Quat]]) -> list[tuple[int, Quat]]:
    """Remove static downward head pitch bias caused by MediaPipe nose-below-ears geometry (X-12).

    Computes the median pitch angle of the head's +Z forward axis across the recording and
    applies the inverse X-axis pitch offset so the neutral head faces straight ahead while
    preserving all dynamic nods, shakes, and tilts around neutral.
    """
    if not entries:
        return entries
    pitches: list[float] = []
    for _, q in entries:
        fwd = _quat_rotate_vec(q, (0.0, 0.0, 1.0))
        # In VRM 1.0 (+X left, +Y up, +Z forward), +X rotation pitches +Z downward (-Y)
        pitch = math.atan2(-fwd[1], math.hypot(fwd[0], fwd[2]))
        pitches.append(pitch)
    pitches.sort()
    median_pitch = pitches[len(pitches) // 2]
    half = -median_pitch * 0.5
    q_corr: Quat = (math.sin(half), 0.0, 0.0, math.cos(half))
    return [(t_ms, quat_mul(q_corr, q)) for t_ms, q in entries]


def quat_from_two_vectors(v_from: Vec3, v_to: Vec3) -> Quat:
    """Compute shortest-arc unit quaternion rotating v_from onto v_to."""
    u = _unit(v_from)
    v = _unit(v_to)
    if u is None or v is None:
        return (0.0, 0.0, 0.0, 1.0)

    d = max(-1.0, min(1.0, _dot(u, v)))
    if d > 0.99999:
        return (0.0, 0.0, 0.0, 1.0)
    if d < -0.99999:
        ortho = _cross((0.0, 0.0, 1.0), u)
        if _norm(ortho) < 1e-4:
            ortho = _cross((0.0, 1.0, 0.0), u)
        axis = _unit(ortho) or (0.0, 1.0, 0.0)
        return normalize_quat((axis[0], axis[1], axis[2], 0.0))

    c = _cross(u, v)
    w = 1.0 + d
    return normalize_quat((c[0], c[1], c[2], w))


def quat_conjugate(q: Quat) -> Quat:
    return (-q[0], -q[1], -q[2], q[3])


def quat_mul(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return normalize_quat(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )
    )


def _quat_from_axis_angle(axis: Vec3, angle_rad: float) -> Quat:
    half = angle_rad * 0.5
    s = math.sin(half)
    return normalize_quat((axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)))


# Canonical VRM 1.0 arm geometry (meters), matching packages/sign-dsl/conventions/vrm1_canonical.json,
# plus realistic avatar (woman-a.glb) arm lengths in canonical shoulder-width (0.32 m) units so
# head-clearance checks account for the shorter realistic upper arm without bloating the head volume.
_VRM_SHOULDER_WIDTH_M = 0.32
_VRM_UPPER_ARM_M = 0.27
_VRM_LOWER_ARM_M = 0.24
_REALISTIC_UPPER_ARM_M = 0.2336
_REALISTIC_LOWER_ARM_M = 0.2456

# Canonical VRM 1.0 right-hand finger layout relative to wrist (left mirrors X), matching handGeometry.ts.
_VRM_RIGHT_FINGER_LAYOUT: tuple[tuple[str, Vec3, Vec3, tuple[float, float, float]], ...] = (
    ("Thumb", (-0.020, -0.006, 0.026), (-0.6, -0.15, 0.78), (0.040, 0.032, 0.028)),
    ("Index", (-0.088, 0.0, 0.026), (-1.0, 0.0, 0.0), (0.044, 0.027, 0.022)),
    ("Middle", (-0.092, 0.0, 0.008), (-1.0, 0.0, 0.0), (0.048, 0.030, 0.023)),
    ("Ring", (-0.088, 0.0, -0.010), (-1.0, 0.0, 0.0), (0.045, 0.028, 0.022)),
    ("Little", (-0.080, 0.0, -0.027), (-1.0, 0.0, 0.0), (0.036, 0.022, 0.019)),
)
_VRM_PALM_LEN_M = 0.078
_VRM_FINGER_STAGE_SUFFIXES: dict[str, tuple[str, str, str]] = {
    "Thumb": ("ThumbMetacarpal", "ThumbProximal", "ThumbDistal"),
    "Index": ("IndexProximal", "IndexIntermediate", "IndexDistal"),
    "Middle": ("MiddleProximal", "MiddleIntermediate", "MiddleDistal"),
    "Ring": ("RingProximal", "RingIntermediate", "RingDistal"),
    "Little": ("LittleProximal", "LittleIntermediate", "LittleDistal"),
}


def _vrm_hand_world_offsets(
    side: str,
    q_hand_world: Quat,
    finger_quats: dict[str, Quat] | None = None,
) -> list[Vec3]:
    """Compute canonical VRM hand joint offsets (wrist, MCPs, PIPs, DIPs, fingertips) in world space
    relative to the wrist joint."""
    offsets: list[Vec3] = [(0.0, 0.0, 0.0)]
    sx = 1.0 if side == "right" else -1.0
    fq = finger_quats or {}
    identity: Quat = (0.0, 0.0, 0.0, 1.0)
    for finger, base_r, dir_r, lengths in _VRM_RIGHT_FINGER_LAYOUT:
        base: Vec3 = (base_r[0] * sx, base_r[1], base_r[2])
        along = _unit((dir_r[0] * sx, dir_r[1], dir_r[2])) or (-sx, 0.0, 0.0)
        pos = _quat_rotate_vec(q_hand_world, base)
        offsets.append(pos)
        rot = q_hand_world
        for suffix, seg_len in zip(_VRM_FINGER_STAGE_SUFFIXES[finger], lengths, strict=True):
            q_seg = fq.get(f"{side}{suffix}", identity)
            rot = quat_mul(rot, q_seg)
            step = _quat_rotate_vec(rot, (along[0] * seg_len, along[1] * seg_len, along[2] * seg_len))
            pos = (pos[0] + step[0], pos[1] + step[1], pos[2] + step[2])
            offsets.append(pos)
    return offsets


# Exact realistic avatar head geometry in canonical VRM 1.0 mid-shoulder coordinates
# (shoulder_width = 0.32 m, origin = mid-shoulder), measured from woman-a.glb:
#   center: (0.0, 0.160, 0.108)
#   extents: sideways 0.081, up 0.107, down 0.079, forward 0.061, back 0.114
# Inflated by typical finger capsule radius (~0.008 m) so face-contact signs stay within <1-2 cm.
_HEAD_CENTER_CANON: Vec3 = (0.0, 0.160, 0.108)
_HEAD_JOINT_CANON: Vec3 = (0.0, 0.107, 0.062)
_HEAD_CENTER_LOCAL: Vec3 = (
    _HEAD_CENTER_CANON[0] - _HEAD_JOINT_CANON[0],
    _HEAD_CENTER_CANON[1] - _HEAD_JOINT_CANON[1],
    _HEAD_CENTER_CANON[2] - _HEAD_JOINT_CANON[2],
)
_HEAD_FINGER_RADIUS_M = 0.008
_HEAD_RX_M = 0.081 + _HEAD_FINGER_RADIUS_M
_HEAD_RY_UP_M = 0.107 + _HEAD_FINGER_RADIUS_M
_HEAD_RY_DOWN_M = 0.079 + _HEAD_FINGER_RADIUS_M
_HEAD_RZ_FWD_M = 0.061 + _HEAD_FINGER_RADIUS_M
_HEAD_RZ_BACK_M = 0.114 + _HEAD_FINGER_RADIUS_M


def _closest_point_on_ellipsoid_interior(p: Vec3, axes: Vec3) -> Vec3:
    """Return the exact minimum-Euclidean-distance point on `(x/a)^2+(y/b)^2+(z/c)^2 = 1`
    for an interior point `p` (Eberly's safeguarded root-finding algorithm)."""
    signs = (1.0 if p[0] >= 0.0 else -1.0, 1.0 if p[1] >= 0.0 else -1.0, 1.0 if p[2] >= 0.0 else -1.0)
    abs_p = (abs(p[0]), abs(p[1]), abs(p[2]))

    # Sort coordinates so e0 >= e1 >= e2 > 0
    order = sorted((0, 1, 2), key=lambda idx: axes[idx], reverse=True)
    e0, e1, e2 = axes[order[0]], axes[order[1]], axes[order[2]]
    y0, y1, y2 = abs_p[order[0]], abs_p[order[1]], abs_p[order[2]]

    if y2 > 1e-12:
        t_lo = -e2 * e2 + e2 * y2
        t_hi = 0.0
        for _ in range(32):
            t_mid = 0.5 * (t_lo + t_hi)
            r0 = e0 * y0 / (t_mid + e0 * e0)
            r1 = e1 * y1 / (t_mid + e1 * e1)
            r2 = e2 * y2 / (t_mid + e2 * e2)
            if r0 * r0 + r1 * r1 + r2 * r2 - 1.0 > 0.0:
                t_lo = t_mid
            else:
                t_hi = t_mid
        t = 0.5 * (t_lo + t_hi)
        x0 = e0 * e0 * y0 / (t + e0 * e0)
        x1 = e1 * e1 * y1 / (t + e1 * e1)
        x2 = e2 * e2 * y2 / (t + e2 * e2)
    else:
        # Point lies on the y2 == 0 symmetry plane; check 3D interior evolute
        de0 = e0 * e0 - e2 * e2
        de1 = e1 * e1 - e2 * e2
        in_evolute = False
        if de0 > 1e-12 and de1 > 1e-12:
            r0 = e0 * y0 / de0
            r1 = e1 * y1 / de1
            if r0 * r0 + r1 * r1 < 1.0:
                x0 = e0 * r0
                x1 = e1 * r1
                x2 = e2 * math.sqrt(max(0.0, 1.0 - r0 * r0 - r1 * r1))
                in_evolute = True
        if not in_evolute:
            x2 = 0.0
            if y1 > 1e-12:
                t_lo = -e1 * e1 + e1 * y1
                t_hi = 0.0
                for _ in range(32):
                    t_mid = 0.5 * (t_lo + t_hi)
                    r0 = e0 * y0 / (t_mid + e0 * e0)
                    r1 = e1 * y1 / (t_mid + e1 * e1)
                    if r0 * r0 + r1 * r1 - 1.0 > 0.0:
                        t_lo = t_mid
                    else:
                        t_hi = t_mid
                t = 0.5 * (t_lo + t_hi)
                x0 = e0 * e0 * y0 / (t + e0 * e0)
                x1 = e1 * e1 * y1 / (t + e1 * e1)
            else:
                d01 = e0 * e0 - e1 * e1
                if d01 > 1e-12 and e0 * y0 < d01:
                    x0 = e0 * e0 * y0 / d01
                    x1 = e1 * math.sqrt(max(0.0, 1.0 - (x0 / e0) ** 2))
                else:
                    x0 = e0
                    x1 = 0.0

    out = [0.0, 0.0, 0.0]
    out[order[0]] = signs[order[0]] * x0
    out[order[1]] = signs[order[1]] * x1
    out[order[2]] = signs[order[2]] * x2
    return (out[0], out[1], out[2])


def _closest_point_on_ellipse_2d(dx: float, dy: float, rx: float, ry: float) -> tuple[float, float]:
    """Exact minimum-Euclidean-distance point on the 2D ellipse `(x/rx)^2 + (y/ry)^2 = 1`
    for an interior point `(dx, dy)`."""
    sx = 1.0 if dx >= 0.0 else -1.0
    sy = 1.0 if dy >= 0.0 else -1.0
    ax, ay = abs(dx), abs(dy)
    swapped = ry > rx
    if swapped:
        e0, e1 = ry, rx
        y0, y1 = ay, ax
    else:
        e0, e1 = rx, ry
        y0, y1 = ax, ay

    if y1 > 1e-12:
        t_lo = -e1 * e1 + e1 * y1
        t_hi = 0.0
        for _ in range(32):
            t_mid = 0.5 * (t_lo + t_hi)
            r0 = e0 * y0 / (t_mid + e0 * e0)
            r1 = e1 * y1 / (t_mid + e1 * e1)
            if r0 * r0 + r1 * r1 - 1.0 > 0.0:
                t_lo = t_mid
            else:
                t_hi = t_mid
        t = 0.5 * (t_lo + t_hi)
        x0 = e0 * e0 * y0 / (t + e0 * e0)
        x1 = e1 * e1 * y1 / (t + e1 * e1)
    else:
        d01 = e0 * e0 - e1 * e1
        if d01 > 1e-12 and e0 * y0 < d01:
            x0 = e0 * e0 * y0 / d01
            x1 = e1 * math.sqrt(max(0.0, 1.0 - (x0 / e0) ** 2))
        else:
            x0 = e0
            x1 = 0.0

    if swapped:
        return (sx * x1, sy * x0)
    return (sx * x0, sy * x1)


def _min_escape_from_head_ellipsoid(
    points_rel_mid_shoulder: list[Vec3],
    *,
    head_center: Vec3 = _HEAD_CENTER_CANON,
    head_rot: Quat | None = None,
    rx: float = _HEAD_RX_M,
    ry_up: float = _HEAD_RY_UP_M,
    ry_down: float = _HEAD_RY_DOWN_M,
    rz_fwd: float = _HEAD_RZ_FWD_M,
    rz_back: float = _HEAD_RZ_BACK_M,
    avoid_back_shadow: bool = False,
) -> Vec3 | None:
    """Return the minimum-Euclidean-distance translation that pushes the deepest penetrating point
    in `points_rel_mid_shoulder` onto the exterior of the asymmetric head ellipsoid, or `None` if
    every point is already outside.

    When `head_rot` is provided, points are transformed into the rotated head frame around
    `_HEAD_JOINT_CANON` so head turns/tilts in the clip are accounted for accurately.
    When `avoid_back_shadow` is True, points in the `-Z` shadow directly behind the skull
    (`dz < 0` with `(dx/rx)^2 + (dy/ay)^2 < 1`) are cleared radially sideways/up/forward rather
    than tucked behind the ear where downstream torso-contact `+Z` pushes would drive them into
    the head.
    """
    best_dist2 = 0.0
    best_delta: Vec3 | None = None
    inv_head = quat_conjugate(head_rot) if head_rot is not None else None

    for px, py, pz in points_rel_mid_shoulder:
        if inv_head is not None:
            rel_j = (
                px - _HEAD_JOINT_CANON[0],
                py - _HEAD_JOINT_CANON[1],
                pz - _HEAD_JOINT_CANON[2],
            )
            loc = _quat_rotate_vec(inv_head, rel_j)
            dx = loc[0] - _HEAD_CENTER_LOCAL[0]
            dy = loc[1] - _HEAD_CENTER_LOCAL[1]
            dz = loc[2] - _HEAD_CENTER_LOCAL[2]
        else:
            dx = px - head_center[0]
            dy = py - head_center[1]
            dz = pz - head_center[2]
        ay = ry_up if dy >= 0.0 else ry_down
        az = rz_fwd if dz >= 0.0 else rz_back
        xy_norm2 = (dx / rx) ** 2 + (dy / ay) ** 2
        in_ellipsoid = xy_norm2 + (dz / az) ** 2 < 1.0
        in_back_shadow = avoid_back_shadow and dz < 0.0 and dz > -rz_back and xy_norm2 < 1.0
        if not in_ellipsoid and not in_back_shadow:
            continue

        candidates: list[Vec3] = []
        if dz >= 0.0 or not avoid_back_shadow:
            candidates.append(_closest_point_on_ellipsoid_interior((dx, dy, dz), (rx, ay, az)))
        else:
            # Clear laterally/vertically out of the (rx, ay) head silhouette at current dz, OR
            # forward onto the front face (+Z), whichever is shortest.
            if xy_norm2 < 1.0:
                qx_2d, qy_2d = _closest_point_on_ellipse_2d(dx, dy, rx, ay)
                candidates.append((qx_2d, qy_2d, dz))
                candidates.append((dx, dy, rz_fwd * math.sqrt(1.0 - xy_norm2)))

        # Also check front face (+Z) when dz < 0 (since rz_fwd < rz_back)
        if dz < 0.0:
            if xy_norm2 < 1.0:
                candidates.append((dx, dy, rz_fwd * math.sqrt(1.0 - xy_norm2)))
            candidates.append((0.0, 0.0, rz_fwd))
            if xy_norm2 + (dz / rz_fwd) ** 2 < 1.0:
                q_fwd = _closest_point_on_ellipsoid_interior((dx, dy, 0.0), (rx, ay, rz_fwd))
                candidates.append((q_fwd[0], q_fwd[1], abs(q_fwd[2])))

        min_cand_d2 = float("inf")
        min_cand_delta: Vec3 = (0.0, 0.0, 0.0)
        for qx, qy, qz in candidates:
            ddx, ddy, ddz = qx - dx, qy - dy, qz - dz
            d2 = ddx * ddx + ddy * ddy + ddz * ddz
            if d2 < min_cand_d2:
                min_cand_d2 = d2
                min_cand_delta = (ddx, ddy, ddz)

        if min_cand_d2 > best_dist2:
            best_dist2 = min_cand_d2
            best_delta = (
                _quat_rotate_vec(head_rot, min_cand_delta)
                if head_rot is not None
                else min_cand_delta
            )

    if best_delta is None or best_dist2 <= 1e-10:
        return None
    dist = math.sqrt(best_dist2)
    eps_scale = (dist + 2e-4) / dist
    return (
        best_delta[0] * eps_scale,
        best_delta[1] * eps_scale,
        best_delta[2] * eps_scale,
    )


def _push_out_of_head_clearance(
    wrist_rel_mid_shoulder: Vec3,
    hand_points: list[Vec3] | None = None,
    *,
    hand_scale: float = 1.0,
    hand_offsets: list[Vec3] | None = None,
    head_center: Vec3 = _HEAD_CENTER_CANON,
    rx: float = _HEAD_RX_M,
    ry_up: float = _HEAD_RY_UP_M,
    ry_down: float = _HEAD_RY_DOWN_M,
    rz_fwd: float = _HEAD_RZ_FWD_M,
    rz_back: float = _HEAD_RZ_BACK_M,
) -> Vec3:
    """Keep the IK wrist and hand joints outside the realistic asymmetric head ellipsoid
    by translating the wrist by the minimum Euclidean distance needed to clear the surface.

    Leaves any hand outside the exact head shape + finger radius completely untouched so
    face-contact signs (LIPS, TOOTH, CHIN, LISTEN, MOUTH, APPLE) keep natural <1-2 cm contact.
    """
    if hand_offsets is not None:
        sample_offsets = list(hand_offsets)
    else:
        sample_offsets = [(0.0, 0.0, 0.0)]
        if hand_points is not None and len(hand_points) >= 21:
            w0 = hand_points[0]
            for idx in (4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20):
                p = hand_points[idx]
                sample_offsets.append(
                    (
                        (p[0] - w0[0]) * hand_scale,
                        (p[1] - w0[1]) * hand_scale,
                        (p[2] - w0[2]) * hand_scale,
                    )
                )

    wx, wy, wz = wrist_rel_mid_shoulder
    for _ in range(4):
        pts = [(wx + ox, wy + oy, wz + oz) for ox, oy, oz in sample_offsets]
        delta = _min_escape_from_head_ellipsoid(
            pts,
            head_center=head_center,
            rx=rx,
            ry_up=ry_up,
            ry_down=ry_down,
            rz_fwd=rz_fwd,
            rz_back=rz_back,
        )
        if delta is None:
            break
        wx += delta[0]
        wy += delta[1]
        wz += delta[2]

    return (wx, wy, wz)


def _solve_2bone_directions(
    w_vec: Vec3,
    e_vec: Vec3,
    *,
    h_arm_len: float,
    h_dist: float,
    l_upper: float,
    l_lower: float,
) -> tuple[Vec3, Vec3]:
    """Analytic 2-bone IK returning `(upper_dir, lower_dir)` for target wrist vector `w_vec`."""
    d = _norm(w_vec)
    if d < 1e-4:
        return (
            _unit(e_vec) or (0.0, -1.0, 0.0),
            _unit(_sub(w_vec, e_vec)) or (0.0, -1.0, 0.0),
        )

    max_reach = (l_upper + l_lower) * 0.995
    min_reach = abs(l_upper - l_lower) + 0.02
    if h_arm_len > 1e-4:
        ext = min(1.0, h_dist / h_arm_len)
        if ext > 0.92:
            t_ext = min(1.0, (ext - 0.92) / 0.07)
            t_ext = t_ext * t_ext * (3.0 - 2.0 * t_ext)
            d = d * (1.0 - t_ext) + (l_upper + l_lower) * t_ext
            if ext >= 0.99:
                w_dir_ext = _unit(w_vec) or (0.0, -1.0, 0.0)
                return w_dir_ext, w_dir_ext

    d_clamped = max(min_reach, min(max_reach, d))
    w_dir: Vec3 = (w_vec[0] / d, w_vec[1] / d, w_vec[2] / d)

    cos_a = (l_upper * l_upper + d_clamped * d_clamped - l_lower * l_lower) / (
        2.0 * l_upper * d_clamped
    )
    cos_a = max(-1.0, min(1.0, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    proj = _dot(e_vec, w_dir)
    pole: Vec3 = (
        e_vec[0] - proj * w_dir[0],
        e_vec[1] - proj * w_dir[1],
        e_vec[2] - proj * w_dir[2],
    )
    pole_u = _unit(pole)
    if pole_u is None:
        fallback: Vec3 = (0.0, -1.0, -0.3)
        pf = _dot(fallback, w_dir)
        pole_u = _unit(
            (
                fallback[0] - pf * w_dir[0],
                fallback[1] - pf * w_dir[1],
                fallback[2] - pf * w_dir[2],
            )
        ) or (0.0, -1.0, 0.0)

    e_solved: Vec3 = (
        l_upper * (cos_a * w_dir[0] + sin_a * pole_u[0]),
        l_upper * (cos_a * w_dir[1] + sin_a * pole_u[1]),
        l_upper * (cos_a * w_dir[2] + sin_a * pole_u[2]),
    )
    w_clamped: Vec3 = (d_clamped * w_dir[0], d_clamped * w_dir[1], d_clamped * w_dir[2])
    u_dir = _unit(e_solved) or w_dir
    l_dir = _unit(_sub(w_clamped, e_solved)) or w_dir
    return u_dir, l_dir


def _solve_arm_ik_2bone(
    *,
    side: str,
    shoulder: Vec3,
    elbow: Vec3,
    wrist: Vec3,
    human_shoulder_width: float,
    hand_points: list[Vec3] | None = None,
    hand_offsets: list[Vec3] | None = None,
    vrm_shoulder_width: float = _VRM_SHOULDER_WIDTH_M,
    l_upper: float = _VRM_UPPER_ARM_M,
    l_lower: float = _VRM_LOWER_ARM_M,
) -> tuple[Vec3, Vec3]:
    """Compute `(upper_dir, lower_dir)` via analytic 2-bone IK so the VRM wrist lands at the
    human's shoulder-width-normalized wrist position while preserving the human elbow bend plane.

    Compensates for selfie-camera perspective enlargement of the hand relative to shoulders
    so face-contact fingertips reach their target, then applies exact minimum-distance clearance
    against the realistic asymmetric head ellipsoid across both canonical and realistic arm lengths.
    """
    scale = vrm_shoulder_width / max(human_shoulder_width, 0.10)
    sh_x_vrm = -0.5 * vrm_shoulder_width if side == "right" else 0.5 * vrm_shoulder_width
    w_raw: Vec3 = (
        (wrist[0] - shoulder[0]) * scale,
        (wrist[1] - shoulder[1]) * scale,
        (wrist[2] - shoulder[2]) * scale,
    )
    e_vec: Vec3 = (
        (elbow[0] - shoulder[0]) * scale,
        (elbow[1] - shoulder[1]) * scale,
        (elbow[2] - shoulder[2]) * scale,
    )
    h_arm_len = _norm(_sub(elbow, shoulder)) + _norm(_sub(wrist, elbow))
    h_dist = _norm(_sub(wrist, shoulder))

    w_mid: Vec3 = (w_raw[0] + sh_x_vrm, w_raw[1], w_raw[2])

    # Perspective hand-length compensation: in close-up selfie videos, a hand held in front of
    # the face looks wider/longer than the shoulders in normalized space. We apply horizontal (X)
    # compensation freely, restrict upward (Y) compensation strictly to wrists below shoulder
    # height (`w_mid[1] < -0.02`) so mouth signs like FOOD and TOOTH are never lifted onto the eye,
    # and never shift backward (-Z) into the torso.
    if hand_points is not None and len(hand_points) >= 18:
        mp_palm = _sub(hand_points[9], hand_points[0])
        mp_palm_len = _norm(mp_palm) * scale
        if mp_palm_len > _VRM_PALM_LEN_M * 1.05:
            palm_dir = _unit(mp_palm)
            if palm_dir is not None:
                y_taper = max(0.0, min(1.0, (0.35 - w_mid[1]) / 0.10))
                excess = min(0.055, (mp_palm_len / _VRM_PALM_LEN_M - 1.0) * 0.145) * y_taper
                low_y_weight = max(0.0, min(1.0, (-0.01 - w_mid[1]) / 0.05))
                dy_comp = min(0.025, max(0.0, palm_dir[1] * excess * low_y_weight))
                dz_comp = max(0.0, palm_dir[2] * excess * 0.30)
                w_mid = (
                    w_mid[0] + palm_dir[0] * excess,
                    w_mid[1] + dy_comp,
                    w_mid[2] + dz_comp,
                )

    return _solve_2bone_directions(
        (w_mid[0] - sh_x_vrm, w_mid[1], w_mid[2]),
        e_vec,
        h_arm_len=h_arm_len,
        h_dist=h_dist,
        l_upper=l_upper,
        l_lower=l_lower,
    )


def _solve_arm_chain(
    *,
    side: str,
    shoulder: Vec3,
    elbow: Vec3,
    wrist: Vec3 | None,
    hand_points: list[Vec3] | None,
    prev_plane_normal: Vec3 | None,
    human_shoulder_width: float | None = None,
    finger_quats: dict[str, Quat] | None = None,
    prev_hand_offsets: list[Vec3] | None = None,
) -> tuple[Quat, Quat | None, Quat | None, Vec3 | None, Quat | None, list[Vec3] | None]:
    """Solve full orthonormal frames for upperArm, lowerArm, and hand (wrist) in VRM 1.0 space.

    Returns `(q_upper, q_lower_local, q_hand_local, plane_normal, q_hand_world, hand_offsets)`.
    In VRM 1.0 T-pose:
    - Right arm points along -X; +Y is dorsal/up, +Z is forward/thumb side.
    - Left arm points along +X; +Y is dorsal/up, +Z is forward/thumb side.
    """
    # Solve world-space hand orientation FIRST so 2-bone IK head clearance can evaluate the
    # exact canonical VRM finger positions (including holding the last orientation across dropouts).
    q_hand_world: Quat | None = None
    cur_hand_offsets: list[Vec3] | None = prev_hand_offsets
    if hand_points is not None and len(hand_points) >= 18:
        hand_dir = _unit(_sub(hand_points[9], hand_points[0]))
        v_index = _sub(hand_points[5], hand_points[0])
        v_pinky = _sub(hand_points[17], hand_points[0])
        raw_dorsal = _cross(v_pinky, v_index) if side == "right" else _cross(v_index, v_pinky)
        dorsal = _unit(raw_dorsal)
        if hand_dir is not None and dorsal is not None:
            x_axis_h = (-hand_dir[0], -hand_dir[1], -hand_dir[2]) if side == "right" else hand_dir
            z_axis_h = _unit(_cross(x_axis_h, dorsal))
            if z_axis_h is not None:
                y_axis_h = _cross(z_axis_h, x_axis_h)
                q_hand_world = _mat3_to_quat(x_axis_h, y_axis_h, z_axis_h)
                cur_hand_offsets = _vrm_hand_world_offsets(side, q_hand_world, finger_quats)

    rest_arm = TPOSE_RIGHT_ARM if side == "right" else TPOSE_LEFT_ARM
    if wrist is not None and human_shoulder_width is not None and human_shoulder_width > 0.10:
        upper_dir, lower_dir = _solve_arm_ik_2bone(
            side=side,
            shoulder=shoulder,
            elbow=elbow,
            wrist=wrist,
            human_shoulder_width=human_shoulder_width,
            hand_points=hand_points,
            hand_offsets=cur_hand_offsets,
        )
    else:
        u_raw = _unit(_sub(elbow, shoulder))
        if u_raw is None:
            return (0.0, 0.0, 0.0, 1.0), None, None, prev_plane_normal, None, cur_hand_offsets
        upper_dir = u_raw
        lower_dir = _unit(_sub(wrist, elbow)) if wrist is not None else None

    # Determine elbow hinge normal from (upper_dir x lower_dir) when arm is sufficiently bent
    plane_normal: Vec3 | None = prev_plane_normal
    if lower_dir is not None:
        raw_n = _cross(upper_dir, lower_dir)
        if _norm(raw_n) > 0.15:
            unit_n = _unit(raw_n)
            if unit_n is not None:
                plane_normal = unit_n if side == "right" else (-unit_n[0], -unit_n[1], -unit_n[2])

    # Build right-handed orthonormal frame for upperArm
    x_axis_upper = (-upper_dir[0], -upper_dir[1], -upper_dir[2]) if side == "right" else upper_dir
    if plane_normal is not None:
        z_raw = _cross(x_axis_upper, plane_normal)
        z_axis_upper = _unit(z_raw)
        if z_axis_upper is not None:
            y_axis_upper = _cross(z_axis_upper, x_axis_upper)
            q_upper = _mat3_to_quat(x_axis_upper, y_axis_upper, z_axis_upper)
        else:
            q_upper = quat_from_two_vectors(rest_arm, upper_dir)
    else:
        q_upper = quat_from_two_vectors(rest_arm, upper_dir)

    if lower_dir is None:
        return q_upper, None, None, plane_normal, None, cur_hand_offsets

    # Solve lowerArm world frame (hinge around plane_normal when available)
    x_axis_lower = (-lower_dir[0], -lower_dir[1], -lower_dir[2]) if side == "right" else lower_dir
    if plane_normal is not None:
        z_raw_l = _cross(x_axis_lower, plane_normal)
        z_axis_lower = _unit(z_raw_l)
        if z_axis_lower is not None:
            y_axis_lower = _cross(z_axis_lower, x_axis_lower)
            q_lower_world = _mat3_to_quat(x_axis_lower, y_axis_lower, z_axis_lower)
        else:
            q_lower_world = quat_from_two_vectors(rest_arm, lower_dir)
    else:
        q_lower_world = quat_from_two_vectors(rest_arm, lower_dir)

    q_lower_local = quat_mul(quat_conjugate(q_upper), q_lower_world)
    q_hand_local: Quat | None = (
        quat_mul(quat_conjugate(q_lower_world), q_hand_world) if q_hand_world is not None else None
    )

    return q_upper, q_lower_local, q_hand_local, plane_normal, q_hand_world, cur_hand_offsets


def _finger_bend_angle(p0: Vec3, p1: Vec3, p2: Vec3) -> float:
    """Compute unsigned flexion angle in radians at joint p1 between segments (p0->p1) and (p1->p2)."""
    v1 = _unit(_sub(p1, p0))
    v2 = _unit(_sub(p2, p1))
    if v1 is None or v2 is None:
        return 0.0
    cos_a = max(-1.0, min(1.0, _dot(v1, v2)))
    return min(math.radians(100.0), math.acos(cos_a))


_FINGER_REST_SPLAY_RAD: dict[str, float] = {
    "Index": 0.06,
    "Middle": 0.0,
    "Ring": -0.05,
    "Little": -0.10,
}

# Rest thumb bone direction in VRM 1.0 normalized hand space (right hand; X mirrored for left)
_RIGHT_THUMB_REST_DIR: Vec3 = _unit((-0.6, -0.15, 0.78)) or (-0.6, -0.15, 0.78)
_LEFT_THUMB_REST_DIR: Vec3 = _unit((0.6, -0.15, 0.78)) or (0.6, -0.15, 0.78)


def _solve_hand_fingers(
    hand_points: list[Vec3],
    side: str,
) -> dict[str, Quat]:
    """Compute VRM 1.0 finger phalanx quaternions (curl + MCP splay + 3D thumb chain).

    In VRM 1.0 normalized T-pose:
    - Right hand fingers point -X, palm faces -Y, thumb is +Z:
      finger flexion is +Z; splay toward thumb (+Z) is +Y; thumb opposition toward fingers is -Y.
    - Left hand fingers point +X, palm faces -Y, thumb is +Z:
      finger flexion is -Z; splay toward thumb (+Z) is -Y; thumb opposition toward fingers is +Y.
    """
    if len(hand_points) < 21:
        return {}

    wrist = hand_points[0]
    curl_axis: Vec3 = (0.0, 0.0, 1.0) if side == "right" else (0.0, 0.0, -1.0)
    thumb_axis: Vec3 = (0.0, -1.0, 0.0) if side == "right" else (0.0, 1.0, 0.0)
    splay_sign = 1.0 if side == "right" else -1.0

    # Local palm orthonormal basis matching _solve_arm_chain:
    # x_h (+X in hand T-pose), y_h (dorsal +Y), radial (thumb side +Z).
    hand_dir = _unit(_sub(hand_points[9], wrist))
    v_index = _sub(hand_points[5], wrist)
    v_pinky = _sub(hand_points[17], wrist)
    raw_dorsal = _cross(v_pinky, v_index) if side == "right" else _cross(v_index, v_pinky)
    dorsal = _unit(raw_dorsal)
    x_h: Vec3 | None = None
    y_h: Vec3 | None = None
    radial: Vec3 | None = None
    if hand_dir is not None and dorsal is not None:
        x_h = (-hand_dir[0], -hand_dir[1], -hand_dir[2]) if side == "right" else hand_dir
        radial = _unit(_cross(x_h, dorsal))
        if radial is not None:
            y_h = _cross(radial, x_h)

    out: dict[str, Quat] = {}
    for finger, (i0, i1, i2, i3) in HAND_FINGER_CHAINS.items():
        p0, p1, p2, p3 = hand_points[i0], hand_points[i1], hand_points[i2], hand_points[i3]
        if finger == "Thumb":
            if x_h is not None and y_h is not None and radial is not None:
                rest_thumb = _RIGHT_THUMB_REST_DIR if side == "right" else _LEFT_THUMB_REST_DIR

                def _to_hand_local(
                    vec: Vec3,
                    bx: Vec3 = x_h,
                    by: Vec3 = y_h,
                    bz: Vec3 = radial,
                ) -> Vec3 | None:
                    u = _unit(vec)
                    if u is None:
                        return None
                    return (_dot(u, bx), _dot(u, by), _dot(u, bz))

                # MediaPipe thumb landmarks: p0=CMC(1), p1=MCP(2), p2=IP(3), p3=TIP(4).
                # Solve each bone sequentially relative to the avatar rest thumb direction so
                # FK (q_meta -> q_meta*q_prox -> q_meta*q_prox*q_dist) reproduces every bone
                # direction without double-counting MCP flexion or capping sweep (X-17).
                d_meta = _to_hand_local(_sub(p1, p0))
                d_prox = _to_hand_local(_sub(p2, p1))
                d_dist = _to_hand_local(_sub(p3, p2))

                q_meta = (
                    quat_from_two_vectors(rest_thumb, d_meta)
                    if d_meta is not None
                    else (0.0, 0.0, 0.0, 1.0)
                )
                if d_prox is not None:
                    d_prox_rel = _quat_rotate_vec(quat_conjugate(q_meta), d_prox)
                    q_prox = quat_from_two_vectors(rest_thumb, d_prox_rel)
                else:
                    q_prox = (0.0, 0.0, 0.0, 1.0)

                q_meta_prox = quat_mul(q_meta, q_prox)
                if d_dist is not None:
                    d_dist_rel = _quat_rotate_vec(quat_conjugate(q_meta_prox), d_dist)
                    q_dist = quat_from_two_vectors(rest_thumb, d_dist_rel)
                else:
                    q_dist = (0.0, 0.0, 0.0, 1.0)

                out[f"{side}ThumbMetacarpal"] = q_meta
                out[f"{side}ThumbProximal"] = q_prox
                out[f"{side}ThumbDistal"] = q_dist
            else:
                prox_angle = _finger_bend_angle(p0, p1, p2)
                dist_angle = _finger_bend_angle(p1, p2, p3)
                out[f"{side}ThumbMetacarpal"] = (0.0, 0.0, 0.0, 1.0)
                out[f"{side}ThumbProximal"] = _quat_from_axis_angle(thumb_axis, prox_angle * 0.85)
                out[f"{side}ThumbDistal"] = _quat_from_axis_angle(thumb_axis, dist_angle * 0.85)
        else:
            v_prox = _unit(_sub(p1, p0))
            if v_prox is not None and hand_dir is not None and y_h is not None:
                # Measure signed MCP flexion strictly in the (hand_dir, palmar) sagittal plane
                # so lateral splay (V/W/5) and Index/Little MCP fan-out do not induce fake curl.
                palmar: Vec3 = (-y_h[0], -y_h[1], -y_h[2])
                c_fwd = _dot(v_prox, hand_dir)
                c_palm = _dot(v_prox, palmar)
                prox_angle = max(-0.15, min(math.radians(105.0), math.atan2(c_palm, c_fwd)))
            else:
                prox_angle = _finger_bend_angle(wrist, p0, p1)

            mid_angle = min(math.radians(110.0), _finger_bend_angle(p0, p1, p2))
            dist_angle = min(math.radians(95.0), _finger_bend_angle(p1, p2, p3))
            q_curl = _quat_from_axis_angle(curl_axis, prox_angle)

            # MCP lateral abduction / splay (e.g., distinguishes V vs U, open 5 vs flat B)
            if v_prox is not None and hand_dir is not None and radial is not None:
                comp_fwd = _dot(v_prox, hand_dir)
                comp_rad = _dot(v_prox, radial)
                raw_splay = math.atan2(comp_rad, max(0.18, comp_fwd))
                rel_splay = raw_splay - _FINGER_REST_SPLAY_RAD.get(finger, 0.0)
                # Anatomically, MCP splay narrows as the finger flexes toward a closed fist
                flex_atten = max(0.0, 1.0 - max(0.0, prox_angle - 0.55) / 0.90)
                clamped_splay = (
                    max(-math.radians(22.0), min(math.radians(22.0), rel_splay)) * flex_atten
                )
                q_splay = _quat_from_axis_angle((0.0, 1.0, 0.0), splay_sign * clamped_splay)
                out[f"{side}{finger}Proximal"] = quat_mul(q_splay, q_curl)
            else:
                out[f"{side}{finger}Proximal"] = q_curl

            out[f"{side}{finger}Intermediate"] = _quat_from_axis_angle(curl_axis, mid_angle)
            out[f"{side}{finger}Distal"] = _quat_from_axis_angle(curl_axis, dist_angle)
    return out


def _sample_held_quat(
    track: list[QuaternionKeyframe] | None,
    t_ms: int,
    default: Quat = (0.0, 0.0, 0.0, 1.0),
) -> Quat:
    """Return the keyframe quaternion at or immediately preceding `t_ms` (matches clipSampler hold)."""
    if not track:
        return default
    lo, hi = 0, len(track) - 1
    if t_ms <= track[0].t_ms:
        return track[0].q
    if t_ms >= track[hi].t_ms:
        return track[hi].q
    while lo <= hi:
        mid = (lo + hi) // 2
        if track[mid].t_ms == t_ms:
            return track[mid].q
        if track[mid].t_ms < t_ms:
            lo = mid + 1
        else:
            hi = mid - 1
    return track[max(0, hi)].q


_HEAD_ESCAPE_AXES: dict[str, Vec3] = {
    "front": (0.0, 0.0, 1.0),
    "left": (1.0, 0.0, 0.0),
    "right": (-1.0, 0.0, 0.0),
    "up": (0.0, 1.0, 0.0),
}


def _point_inside_head_volume(
    pt: Vec3,
    *,
    head_rot: Quat | None = None,
    avoid_back_shadow: bool = True,
) -> bool:
    """Return True if `pt` (mid-shoulder canonical meters) is inside the asymmetric head ellipsoid
    or (when `avoid_back_shadow=True`) its `-Z` back-shadow cylinder."""
    if head_rot is not None:
        rel_j = (
            pt[0] - _HEAD_JOINT_CANON[0],
            pt[1] - _HEAD_JOINT_CANON[1],
            pt[2] - _HEAD_JOINT_CANON[2],
        )
        loc = _quat_rotate_vec(quat_conjugate(head_rot), rel_j)
        dx = loc[0] - _HEAD_CENTER_LOCAL[0]
        dy = loc[1] - _HEAD_CENTER_LOCAL[1]
        dz = loc[2] - _HEAD_CENTER_LOCAL[2]
    else:
        dx = pt[0] - _HEAD_CENTER_CANON[0]
        dy = pt[1] - _HEAD_CENTER_CANON[1]
        dz = pt[2] - _HEAD_CENTER_CANON[2]
    ay = _HEAD_RY_UP_M if dy >= 0.0 else _HEAD_RY_DOWN_M
    az = _HEAD_RZ_FWD_M if dz >= 0.0 else _HEAD_RZ_BACK_M
    xy_norm2 = (dx / _HEAD_RX_M) ** 2 + (dy / ay) ** 2
    if xy_norm2 + (dz / az) ** 2 < 1.0:
        return True
    return bool(avoid_back_shadow and -_HEAD_RZ_BACK_M < dz < 0.0 and xy_norm2 < 1.0)


def _scalar_escape_along_axis(
    points: list[Vec3],
    axis: Vec3,
    *,
    head_rot: Quat | None = None,
    avoid_back_shadow: bool = True,
) -> float:
    """Return the smallest non-negative translation `s` along unit vector `axis` so that every
    point `p + s * axis` clears both the neutral and (optional) rotated head volumes."""
    max_s = 0.0
    ax, ay, az = axis

    def _inside_any(p: Vec3) -> bool:
        if _point_inside_head_volume(p, head_rot=None, avoid_back_shadow=avoid_back_shadow):
            return True
        return head_rot is not None and _point_inside_head_volume(
            p, head_rot=head_rot, avoid_back_shadow=avoid_back_shadow
        )

    for px, py, pz in points:
        p0 = (px + max_s * ax, py + max_s * ay, pz + max_s * az)
        if not _inside_any(p0):
            continue
        lo = max_s
        hi = max(max_s + 0.03, 0.04)
        while hi < 0.40 and _inside_any((px + hi * ax, py + hi * ay, pz + hi * az)):
            lo = hi
            hi *= 1.8
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            if _inside_any((px + mid * ax, py + mid * ay, pz + mid * az)):
                lo = mid
            else:
                hi = mid
        max_s = hi + 2e-4
    return max_s


def _required_scalar_post_ik(
    *,
    sh_x: float,
    wc0: Vec3,
    ud0: Vec3,
    ld0: Vec3,
    offs0: list[Vec3],
    qh0: Quat | None,
    axis: Vec3,
) -> float:
    """Find minimum scalar `s >= 0` along `axis` so 2-bone IK at `wc0 + s * axis`
    clears both canonical and realistic arm proportions."""
    e_vec0: Vec3 = (
        _VRM_UPPER_ARM_M * ud0[0],
        _VRM_UPPER_ARM_M * ud0[1],
        _VRM_UPPER_ARM_M * ud0[2],
    )
    ax, ay, az = axis
    s_tot = 0.0
    ud_cur, ld_cur = ud0, ld0
    for _ in range(4):
        wc_cur = (
            sh_x + _VRM_UPPER_ARM_M * ud_cur[0] + _VRM_LOWER_ARM_M * ld_cur[0],
            _VRM_UPPER_ARM_M * ud_cur[1] + _VRM_LOWER_ARM_M * ld_cur[1],
            _VRM_UPPER_ARM_M * ud_cur[2] + _VRM_LOWER_ARM_M * ld_cur[2],
        )
        wr_cur = (
            sh_x + _REALISTIC_UPPER_ARM_M * ud_cur[0] + _REALISTIC_LOWER_ARM_M * ld_cur[0],
            _REALISTIC_UPPER_ARM_M * ud_cur[1] + _REALISTIC_LOWER_ARM_M * ld_cur[1],
            _REALISTIC_UPPER_ARM_M * ud_cur[2] + _REALISTIC_LOWER_ARM_M * ld_cur[2],
        )
        pts = [
            pt
            for ox, oy, oz in offs0
            for pt in (
                (wc_cur[0] + ox, wc_cur[1] + oy, wc_cur[2] + oz),
                (wr_cur[0] + ox, wr_cur[1] + oy, wr_cur[2] + oz),
            )
        ]
        extra = _scalar_escape_along_axis(pts, axis, head_rot=qh0, avoid_back_shadow=True)
        if extra <= 1e-4:
            break
        s_tot += extra
        wt = (wc0[0] + s_tot * ax, wc0[1] + s_tot * ay, wc0[2] + s_tot * az)
        rel = (wt[0] - sh_x, wt[1], wt[2])
        ud_cur, ld_cur = _solve_2bone_directions(
            rel,
            e_vec0,
            h_arm_len=_VRM_UPPER_ARM_M + _VRM_LOWER_ARM_M,
            h_dist=_norm(rel),
            l_upper=_VRM_UPPER_ARM_M,
            l_lower=_VRM_LOWER_ARM_M,
        )
    return s_tot


def _enforce_post_smoothing_head_clearance(
    bone_tracks: dict[str, list[QuaternionKeyframe]],
) -> None:
    """Trajectory-level head-clearance pass on smoothed bone tracks.

    Detects contiguous contact runs (merging gaps <= 4 frames), selects ONE consistent escape
    direction (`front`, `left`, `right`, or `up`) for each contact run so hands near the midline
    never flip sides mid-sign, and eases the correction in and out with a Lipschitz upper-envelope
    (`<= 1.8 cm/frame`) while keeping `q_hand_world` invariant.
    """
    for side in ("right", "left"):
        u_name = f"{side}UpperArm"
        l_name = f"{side}LowerArm"
        h_name = f"{side}Hand"
        u_track = bone_tracks.get(u_name)
        l_track = bone_tracks.get(l_name)
        if not u_track or not l_track:
            continue

        rest_arm = TPOSE_RIGHT_ARM if side == "right" else TPOSE_LEFT_ARM
        sh_x = -0.5 * _VRM_SHOULDER_WIDTH_M if side == "right" else 0.5 * _VRM_SHOULDER_WIDTH_M
        h_track = bone_tracks.get(h_name)
        head_track = bone_tracks.get("head")
        h_map: dict[int, Quat] = {kf.t_ms: kf.q for kf in h_track} if h_track else {}
        l_index = {kf.t_ms: idx for idx, kf in enumerate(l_track)}

        n_frames = len(u_track)
        finger_keys = [
            f"{side}{suf}"
            for suffixes in _VRM_FINGER_STAGE_SUFFIXES.values()
            for suf in suffixes
            if f"{side}{suf}" in bone_tracks
        ]

        # Precompute smoothed frame states along the entire trajectory
        times: list[int] = [kf.t_ms for kf in u_track]
        valid: list[bool] = [False] * n_frames
        u_dirs: list[Vec3] = [rest_arm] * n_frames
        l_dirs: list[Vec3] = [rest_arm] * n_frames
        w_canons: list[Vec3] = [(sh_x, 0.0, 0.0)] * n_frames
        q_hws: list[Quat] = [(0.0, 0.0, 0.0, 1.0)] * n_frames
        q_heads: list[Quat | None] = [None] * n_frames
        planes: list[Vec3 | None] = [None] * n_frames
        hand_offs_list: list[list[Vec3]] = [[(0.0, 0.0, 0.0)]] * n_frames
        penetrating: list[bool] = [False] * n_frames

        prev_plane: Vec3 | None = None
        for i, u_kf in enumerate(u_track):
            t_ms = u_kf.t_ms
            if t_ms not in l_index:
                continue
            li = l_index[t_ms]
            q_u = u_kf.q
            q_lw = quat_mul(q_u, l_track[li].q)
            q_hw = quat_mul(q_lw, _sample_held_quat(h_track, t_ms))
            q_head_t = _sample_held_quat(head_track, t_ms) if head_track else None

            ud = _unit(_quat_rotate_vec(q_u, rest_arm)) or rest_arm
            ld = _unit(_quat_rotate_vec(q_lw, rest_arm)) or rest_arm
            raw_n = _cross(ud, ld)
            if _norm(raw_n) > 0.15:
                unit_n = _unit(raw_n)
                if unit_n is not None:
                    prev_plane = (
                        unit_n if side == "right" else (-unit_n[0], -unit_n[1], -unit_n[2])
                    )

            fq_t = {k: _sample_held_quat(bone_tracks.get(k), t_ms) for k in finger_keys}
            offs = _vrm_hand_world_offsets(side, q_hw, fq_t)
            wc: Vec3 = (
                sh_x + _VRM_UPPER_ARM_M * ud[0] + _VRM_LOWER_ARM_M * ld[0],
                _VRM_UPPER_ARM_M * ud[1] + _VRM_LOWER_ARM_M * ld[1],
                _VRM_UPPER_ARM_M * ud[2] + _VRM_LOWER_ARM_M * ld[2],
            )
            wr: Vec3 = (
                sh_x + _REALISTIC_UPPER_ARM_M * ud[0] + _REALISTIC_LOWER_ARM_M * ld[0],
                _REALISTIC_UPPER_ARM_M * ud[1] + _REALISTIC_LOWER_ARM_M * ld[1],
                _REALISTIC_UPPER_ARM_M * ud[2] + _REALISTIC_LOWER_ARM_M * ld[2],
            )

            valid[i] = True
            u_dirs[i] = ud
            l_dirs[i] = ld
            w_canons[i] = wc
            q_hws[i] = q_hw
            q_heads[i] = q_head_t
            planes[i] = prev_plane
            hand_offs_list[i] = offs

            for ox, oy, oz in offs:
                p_c = (wc[0] + ox, wc[1] + oy, wc[2] + oz)
                p_r = (wr[0] + ox, wr[1] + oy, wr[2] + oz)
                if (
                    _point_inside_head_volume(p_c, head_rot=None)
                    or _point_inside_head_volume(p_r, head_rot=None)
                    or (
                        q_head_t is not None
                        and (
                            _point_inside_head_volume(p_c, head_rot=q_head_t)
                            or _point_inside_head_volume(p_r, head_rot=q_head_t)
                        )
                    )
                ):
                    penetrating[i] = True
                    break

        if not any(penetrating):
            continue

        # Group penetrating frames into contiguous contact runs, merging gaps <= 4 frames
        raw_runs: list[list[int]] = []
        i = 0
        while i < n_frames:
            if not penetrating[i]:
                i += 1
                continue
            r0 = i
            while i < n_frames and penetrating[i]:
                i += 1
            r1 = i - 1
            if raw_runs and (r0 - raw_runs[-1][1] - 1) <= 4:
                raw_runs[-1][1] = r1
            else:
                raw_runs.append([r0, r1])

        # Accumulate smooth 3D wrist offsets across all contact runs
        delta_x = [0.0] * n_frames
        delta_y = [0.0] * n_frames
        delta_z = [0.0] * n_frames
        max_step_per_33ms = 0.018  # <= 1.8 cm/frame smooth ease-in/ease-out slope

        for r0, r1 in raw_runs:
            # Measure whether this contact run is centered in front of the face vs beside the ear
            pen_dxs: list[float] = []
            pen_dzs: list[float] = []
            for idx in range(r0, r1 + 1):
                if not penetrating[idx]:
                    continue
                wc = w_canons[idx]
                for ox, oy, oz in hand_offs_list[idx]:
                    pt = (wc[0] + ox, wc[1] + oy, wc[2] + oz)
                    if _point_inside_head_volume(pt, head_rot=q_heads[idx]) or _point_inside_head_volume(
                        pt, head_rot=None
                    ):
                        pen_dxs.append(pt[0] - _HEAD_CENTER_CANON[0])
                        pen_dzs.append(pt[2] - _HEAD_CENTER_CANON[2])
            front_midline_contact = False
            if pen_dxs and pen_dzs:
                pen_dxs.sort()
                pen_dzs.sort()
                med_dx = pen_dxs[len(pen_dxs) // 2]
                med_dz = pen_dzs[len(pen_dzs) // 2]
                front_midline_contact = abs(med_dx) < 0.062 and med_dz > -0.025

            # Evaluate each candidate single-side escape mode across the entire contact run
            best_mode = "front"
            best_cost = float("inf")
            best_s_raw: dict[int, float] = {}

            for mode, axis in _HEAD_ESCAPE_AXES.items():
                s_map: dict[int, float] = {}
                pen_vals: list[float] = []
                for idx in range(r0, r1 + 1):
                    if not valid[idx]:
                        continue
                    s_val = _required_scalar_post_ik(
                        sh_x=sh_x,
                        wc0=w_canons[idx],
                        ud0=u_dirs[idx],
                        ld0=l_dirs[idx],
                        offs0=hand_offs_list[idx],
                        qh0=q_heads[idx],
                        axis=axis,
                    )
                    s_map[idx] = s_val
                    if penetrating[idx]:
                        pen_vals.append(s_val)
                if not pen_vals:
                    continue
                mean_s = sum(pen_vals) / len(pen_vals)
                max_s = max(pen_vals)
                # Prefer clearing forward (+Z) for front-of-face contacts instead of sliding
                # sideways off the cheek, while letting ear/temple contacts clear sideways.
                tie_bias = 0.0
                if mode == "front":
                    tie_bias = -0.025 if front_midline_contact else -0.004
                elif (side == "left" and mode == "right") or (side == "right" and mode == "left"):
                    tie_bias = 0.015
                cost = 0.55 * mean_s + 0.45 * max_s + tie_bias
                if cost < best_cost:
                    best_cost = cost
                    best_mode = mode
                    best_s_raw = s_map

            # Build 1D scalar curve across clip and apply Lipschitz upper-envelope ease-in/ease-out
            s_raw = [0.0] * n_frames
            for idx, val in best_s_raw.items():
                s_raw[idx] = val

            s_env = list(s_raw)
            for idx in range(1, n_frames):
                dt_scale = max(0.5, min(2.5, (times[idx] - times[idx - 1]) / 33.333))
                s_env[idx] = max(s_env[idx], s_env[idx - 1] - max_step_per_33ms * dt_scale)
            for idx in range(n_frames - 2, -1, -1):
                dt_scale = max(0.5, min(2.5, (times[idx + 1] - times[idx]) / 33.333))
                s_env[idx] = max(s_env[idx], s_env[idx + 1] - max_step_per_33ms * dt_scale)

            # Soften ramp corners while preserving >= s_raw on every penetrating frame
            s_smooth = list(s_env)
            for idx in range(1, n_frames - 1):
                avg = 0.25 * s_env[idx - 1] + 0.5 * s_env[idx] + 0.25 * s_env[idx + 1]
                s_smooth[idx] = max(s_raw[idx], avg)

            ax, ay, az = _HEAD_ESCAPE_AXES[best_mode]
            for idx in range(n_frames):
                sv = s_smooth[idx]
                if sv > 1e-5:
                    delta_x[idx] += sv * ax
                    delta_y[idx] += sv * ay
                    delta_z[idx] += sv * az

        new_u_qs = [kf.q for kf in u_track]
        new_l_qs = [kf.q for kf in l_track]
        changed = False

        for i in range(n_frames):
            if not valid[i]:
                continue
            dx, dy, dz = delta_x[i], delta_y[i], delta_z[i]
            if dx * dx + dy * dy + dz * dz <= 1e-10:
                continue

            changed = True
            t_ms = times[i]
            li = l_index[t_ms]
            wc0 = w_canons[i]
            e_vec: Vec3 = (
                _VRM_UPPER_ARM_M * u_dirs[i][0],
                _VRM_UPPER_ARM_M * u_dirs[i][1],
                _VRM_UPPER_ARM_M * u_dirs[i][2],
            )
            w_target = (wc0[0] + dx, wc0[1] + dy, wc0[2] + dz)
            rel = (w_target[0] - sh_x, w_target[1], w_target[2])
            u_dir, l_dir = _solve_2bone_directions(
                rel,
                e_vec,
                h_arm_len=_VRM_UPPER_ARM_M + _VRM_LOWER_ARM_M,
                h_dist=_norm(rel),
                l_upper=_VRM_UPPER_ARM_M,
                l_lower=_VRM_LOWER_ARM_M,
            )

            plane = planes[i]
            raw_n2 = _cross(u_dir, l_dir)
            if _norm(raw_n2) > 0.15:
                unit_n2 = _unit(raw_n2)
                if unit_n2 is not None:
                    plane = unit_n2 if side == "right" else (-unit_n2[0], -unit_n2[1], -unit_n2[2])

            x_u = (-u_dir[0], -u_dir[1], -u_dir[2]) if side == "right" else u_dir
            z_u = _unit(_cross(x_u, plane)) if plane is not None else None
            q_u_new = (
                _mat3_to_quat(x_u, _cross(z_u, x_u), z_u)
                if z_u is not None
                else quat_from_two_vectors(rest_arm, u_dir)
            )
            x_l = (-l_dir[0], -l_dir[1], -l_dir[2]) if side == "right" else l_dir
            z_l = _unit(_cross(x_l, plane)) if plane is not None else None
            q_lw_new = (
                _mat3_to_quat(x_l, _cross(z_l, x_l), z_l)
                if z_l is not None
                else quat_from_two_vectors(rest_arm, l_dir)
            )
            new_u_qs[i] = q_u_new
            new_l_qs[li] = quat_mul(quat_conjugate(q_u_new), q_lw_new)
            if h_track is not None:
                h_map[t_ms] = quat_mul(quat_conjugate(q_lw_new), q_hws[i])

        if changed:
            from motion_pipeline.smoothing import enforce_quaternion_continuity

            new_u_qs = enforce_quaternion_continuity(new_u_qs)
            new_l_qs = enforce_quaternion_continuity(new_l_qs)
            bone_tracks[u_name] = [
                QuaternionKeyframe(t_ms=kf.t_ms, q=q)
                for kf, q in zip(u_track, new_u_qs, strict=True)
            ]
            bone_tracks[l_name] = [
                QuaternionKeyframe(t_ms=kf.t_ms, q=q)
                for kf, q in zip(l_track, new_l_qs, strict=True)
            ]
            if h_track is not None and h_map:
                sorted_hts = sorted(h_map.keys())
                sorted_hqs = enforce_quaternion_continuity([h_map[t] for t in sorted_hts])
                bone_tracks[h_name] = [
                    QuaternionKeyframe(t_ms=t, q=q)
                    for t, q in zip(sorted_hts, sorted_hqs, strict=True)
                ]


def retarget_pose_sequence_to_vrm(
    sequence: PoseSequence,
    *,
    smooth: bool = True,
    min_cutoff: float = 1.8,
    beta: float = 0.05,
    expression_threshold: float = 0.05,
) -> SignClip:
    """Retarget a PoseSequence into a smoothed, VRM 1.0 normalized SignClip."""
    if not sequence.frames:
        raise ValueError("PoseSequence must contain at least one frame")

    frames = sorted(sequence.frames, key=lambda f: f.t_ms)
    t0 = frames[0].t_ms
    rel_times = [f.t_ms - t0 for f in frames]
    duration_ms = max(
        100,
        rel_times[-1] if rel_times[-1] >= 100 else round(len(frames) * (1000 / sequence.fps)),
    )

    # Smooth joint trajectories before solving rotations to eliminate high-frequency jitter
    joint_names = {j for f in frames for j in f.pose_joints}
    smoothed_joints: dict[str, list[Vec3 | None]] = {name: [] for name in joint_names}
    for name in joint_names:
        present_idx = [i for i, f in enumerate(frames) if name in f.pose_joints]
        present_pts = [frames[i].pose_joints[name] for i in present_idx]
        present_ts = [rel_times[i] for i in present_idx]
        if smooth and len(present_pts) > 2:
            present_pts = smooth_vec3_sequence(
                present_pts,
                present_ts,
                min_cutoff=min_cutoff,
                beta=beta,
            )
        series: list[Vec3 | None] = [None] * len(frames)
        for idx, pt in zip(present_idx, present_pts, strict=True):
            series[idx] = pt
        smoothed_joints[name] = series

    # Compute median human inter-shoulder width for scale-accurate 2-bone arm IK
    shoulder_widths: list[float] = []
    for i in range(len(frames)):
        r_s = smoothed_joints.get("rightShoulder", [None] * len(frames))[i]
        l_s = smoothed_joints.get("leftShoulder", [None] * len(frames))[i]
        if r_s and l_s:
            sw = _norm(_sub(l_s, r_s))
            if sw > 0.10:
                shoulder_widths.append(sw)
    shoulder_widths.sort()
    human_sw: float | None = (
        shoulder_widths[len(shoulder_widths) // 2] if shoulder_widths else None
    )

    raw_tracks: dict[str, list[tuple[int, Quat]]] = {}
    world_hand_tracks: dict[str, list[tuple[int, Quat]]] = {}

    def _push(bone: str, t_ms: int, q: Quat) -> None:
        raw_tracks.setdefault(bone, []).append((t_ms, q))

    prev_r_normal: Vec3 | None = None
    prev_l_normal: Vec3 | None = None
    prev_r_hand_offsets: list[Vec3] | None = None
    prev_l_hand_offsets: list[Vec3] | None = None

    for i, frame in enumerate(frames):
        t_ms = min(duration_ms, rel_times[i])

        # --- Hand finger articulation (solved first so exact finger positions feed head clearance) ---
        r_finger_quats = _solve_hand_fingers(frame.right_hand, "right") if frame.right_hand else {}
        l_finger_quats = _solve_hand_fingers(frame.left_hand, "left") if frame.left_hand else {}
        for bone_name, q_finger in r_finger_quats.items():
            _push(bone_name, t_ms, q_finger)
        for bone_name, q_finger in l_finger_quats.items():
            _push(bone_name, t_ms, q_finger)

        # --- Right arm + hand chain ---
        r_sh = smoothed_joints.get("rightShoulder", [None] * len(frames))[i]
        r_el = smoothed_joints.get("rightElbow", [None] * len(frames))[i]
        r_wr = smoothed_joints.get("rightWrist", [None] * len(frames))[i]
        if r_sh and r_el:
            q_ru, q_rl, q_rh, prev_r_normal, q_rh_world, prev_r_hand_offsets = _solve_arm_chain(
                side="right",
                shoulder=r_sh,
                elbow=r_el,
                wrist=r_wr,
                hand_points=frame.right_hand,
                prev_plane_normal=prev_r_normal,
                human_shoulder_width=human_sw,
                finger_quats=r_finger_quats,
                prev_hand_offsets=prev_r_hand_offsets,
            )
            _push("rightUpperArm", t_ms, q_ru)
            if q_rl is not None:
                _push("rightLowerArm", t_ms, q_rl)
            if q_rh_world is not None:
                world_hand_tracks.setdefault("right", []).append((t_ms, q_rh_world))
            elif q_rh is not None:
                _push("rightHand", t_ms, q_rh)

        # --- Left arm + hand chain ---
        l_sh = smoothed_joints.get("leftShoulder", [None] * len(frames))[i]
        l_el = smoothed_joints.get("leftElbow", [None] * len(frames))[i]
        l_wr = smoothed_joints.get("leftWrist", [None] * len(frames))[i]
        if l_sh and l_el:
            q_lu, q_ll, q_lh, prev_l_normal, q_lh_world, prev_l_hand_offsets = _solve_arm_chain(
                side="left",
                shoulder=l_sh,
                elbow=l_el,
                wrist=l_wr,
                hand_points=frame.left_hand,
                prev_plane_normal=prev_l_normal,
                human_shoulder_width=human_sw,
                finger_quats=l_finger_quats,
                prev_hand_offsets=prev_l_hand_offsets,
            )
            _push("leftUpperArm", t_ms, q_lu)
            if q_ll is not None:
                _push("leftLowerArm", t_ms, q_ll)
            if q_lh_world is not None:
                world_hand_tracks.setdefault("left", []).append((t_ms, q_lh_world))
            elif q_lh is not None:
                _push("leftHand", t_ms, q_lh)

        # --- Head orientation (full frame from ears + nose when available, else fallback vector) ---
        nose = smoothed_joints.get("nose", [None] * len(frames))[i]
        l_ear = smoothed_joints.get("leftEar", [None] * len(frames))[i]
        r_ear = smoothed_joints.get("rightEar", [None] * len(frames))[i]
        if nose and l_ear and r_ear:
            ear_mid = (
                (l_ear[0] + r_ear[0]) * 0.5,
                (l_ear[1] + r_ear[1]) * 0.5,
                (l_ear[2] + r_ear[2]) * 0.5,
            )
            x_h = _unit(_sub(l_ear, r_ear))  # +X = character's left
            z_raw = _unit(_sub(nose, ear_mid))  # +Z = forward
            if x_h is not None and z_raw is not None:
                y_h = _unit(_cross(z_raw, x_h))
                if y_h is not None:
                    z_h = _cross(x_h, y_h)
                    _push("head", t_ms, _mat3_to_quat(x_h, y_h, z_h))
        elif r_sh and l_sh and nose:
            mid_sh = (
                (r_sh[0] + l_sh[0]) * 0.5,
                (r_sh[1] + l_sh[1]) * 0.5,
                (r_sh[2] + l_sh[2]) * 0.5,
            )
            head_vec = _sub(nose, mid_sh)
            q_head = quat_from_two_vectors((0.0, 0.85, 0.52), head_vec)
            _push("head", t_ms, q_head)

    if not raw_tracks:
        raise ValueError("No valid upper-body or hand landmarks found to retarget")

    # Remove static camera/nose-ear pitch bias on head track so neutral gaze faces forward (X-12)
    if "head" in raw_tracks:
        raw_tracks["head"] = _remove_head_neutral_pitch(raw_tracks["head"])

    # Apply quaternion hemisphere continuity + smoothing + geodesic angular-velocity clamping.
    # Arm tracks are smoothed first; world-space hand orientation is smoothed at a matched cutoff
    # before deriving `q_hand_local = q_lower_world^-1 * q_hand_world` to eliminate causal
    # wrist-vs-forearm phase-lag twist.
    bone_tracks: dict[str, list[QuaternionKeyframe]] = {}
    smoothed_arm_map: dict[str, dict[int, Quat]] = {}
    for bone_name, entries in raw_tracks.items():
        dedup: dict[int, Quat] = {}
        for t_ms, q in entries:
            dedup[t_ms] = q
        ts = sorted(dedup.keys())
        qs = [dedup[t] for t in ts]
        if smooth and len(qs) >= 2:
            if bone_name in ("rightHand", "leftHand"):
                if len(qs) > 2:
                    qs = smooth_quaternion_track(qs, ts, min_cutoff=min_cutoff + 0.4, beta=beta)
                qs = clamp_quaternion_track_velocity(qs, ts, max_rad_per_sec=16.5)
            elif bone_name in ("rightUpperArm", "leftUpperArm", "rightLowerArm", "leftLowerArm"):
                if len(qs) > 2:
                    qs = smooth_quaternion_track(qs, ts, min_cutoff=min_cutoff + 0.5, beta=beta)
                qs = clamp_quaternion_track_velocity(qs, ts, max_rad_per_sec=13.5)
            else:
                if len(qs) > 2:
                    qs = smooth_quaternion_track(qs, ts, min_cutoff=min_cutoff + 0.5, beta=beta)
                qs = clamp_quaternion_track_velocity(qs, ts, max_rad_per_sec=16.5)
        bone_tracks[bone_name] = [
            QuaternionKeyframe(t_ms=t, q=q) for t, q in zip(ts, qs, strict=True)
        ]
        if bone_name in ("rightUpperArm", "leftUpperArm", "rightLowerArm", "leftLowerArm"):
            smoothed_arm_map[bone_name] = dict(zip(ts, qs, strict=True))

    for side, entries in world_hand_tracks.items():
        dedup_h: dict[int, Quat] = {}
        for t_ms, q in entries:
            dedup_h[t_ms] = q
        ts_h = sorted(dedup_h.keys())
        qs_hw = [dedup_h[t] for t in ts_h]
        if smooth and len(qs_hw) >= 2:
            qs_hw = clamp_quaternion_track_velocity(qs_hw, ts_h, max_rad_per_sec=14.0)
            if len(qs_hw) > 2:
                # World-space hand orientation comes directly from raw 21-point hand landmarks
                # (unlike pose joints which are pre-smoothed), so use a slightly lower cutoff
                # to suppress high-frequency wrist shake while preserving palm-orientation turns.
                hand_cutoff = max(0.6, min_cutoff * 0.55)
                qs_hw = smooth_quaternion_track(
                    qs_hw,
                    ts_h,
                    min_cutoff=hand_cutoff,
                    beta=beta * 0.5,
                )
        u_map = smoothed_arm_map.get(f"{side}UpperArm", {})
        l_map = smoothed_arm_map.get(f"{side}LowerArm", {})
        local_qs: list[Quat] = []
        valid_ts: list[int] = []
        for t_ms, q_hw in zip(ts_h, qs_hw, strict=True):
            if t_ms in u_map and t_ms in l_map:
                q_lw = quat_mul(u_map[t_ms], l_map[t_ms])
                local_qs.append(quat_mul(quat_conjugate(q_lw), q_hw))
                valid_ts.append(t_ms)
        if local_qs:
            if smooth and len(local_qs) >= 2:
                local_qs = clamp_quaternion_track_velocity(
                    local_qs, valid_ts, max_rad_per_sec=16.5
                )
            bone_tracks[f"{side}Hand"] = [
                QuaternionKeyframe(t_ms=t, q=q) for t, q in zip(valid_ts, local_qs, strict=True)
            ]

    _enforce_post_smoothing_head_clearance(bone_tracks)

    all_exprs = {k for f in frames for k in f.blendshapes}
    raw_expression_tracks: dict[str, list[ScalarKeyframe]] = {}
    for expr_name in sorted(all_exprs):
        peak = max((f.blendshapes.get(expr_name, 0.0) for f in frames), default=0.0)
        if peak < expression_threshold:
            continue
        expr_dedup: dict[int, float] = {}
        for i, frame in enumerate(frames):
            t_ms = min(duration_ms, rel_times[i])
            val = max(0.0, min(1.0, float(frame.blendshapes.get(expr_name, 0.0))))
            expr_dedup[t_ms] = round(val, 4)
        raw_expression_tracks[expr_name] = [
            ScalarKeyframe(t_ms=t, v=expr_dedup[t]) for t in sorted(expr_dedup.keys())
        ]

    expression_tracks = normalize_mocap_expression_tracks(
        raw_expression_tracks,
        expression_threshold=expression_threshold,
    )

    stroke = _estimate_mocap_stroke(
        smoothed_joints,
        rel_times,
        duration_ms,
        anchor_hand=sequence.anchor_hand,
    )

    return SignClip(
        version="1.0",
        sign_id=sequence.sign_id,
        language=sequence.language,
        fps=min(60, max(15, sequence.fps)),
        duration_ms=min(10000, duration_ms),
        license=sequence.license,
        source=sequence.source,
        anchor_hand=sequence.anchor_hand,
        stroke=stroke,
        bone_tracks=bone_tracks,
        expression_tracks=expression_tracks,
    )


# MediaPipe FaceLandmarker gaze and static resting-face bias filters:
# Webcam signers often look slightly down at a prompt screen, which causes MediaPipe
# to emit high static eyeLookDown (~0.64) and eyeBlink (~0.47) baselines throughout the
# entire recording even while the signer's eyes are open.
_DROPPED_MOCAP_GAZE_TRACKS: frozenset[str] = frozenset(
    {
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
    }
)
_EYE_BLINK_TRACKS: frozenset[str] = frozenset({"eyeBlinkLeft", "eyeBlinkRight"})
_BASELINE_BIASED_EXPRESSION_TRACKS: frozenset[str] = frozenset(
    {
        "eyeSquintLeft",
        "eyeSquintRight",
        "browDownLeft",
        "browDownRight",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthPucker",
    }
)


def _despike_and_rate_limit_expression(
    kfs: list[ScalarKeyframe],
    *,
    apply_median: bool,
    max_rate_per_sec: float,
) -> list[ScalarKeyframe]:
    """Remove single-frame MediaPipe spikes (3-frame median) and limit step jumps (X-23)."""
    if len(kfs) < 3:
        return kfs

    vals = [k.v for k in kfs]
    if apply_median:
        med_vals = [vals[0]]
        for i in range(1, len(vals) - 1):
            # Only suppress true single-frame video spikes (neighbor span <= 160 ms),
            # never sparse multi-hundred-millisecond grammatical pulses.
            if kfs[i + 1].t_ms - kfs[i - 1].t_ms <= 160:
                window = sorted((vals[i - 1], vals[i], vals[i + 1]))
                med_vals.append(window[1])
            else:
                med_vals.append(vals[i])
        med_vals.append(vals[-1])
        vals = med_vals

    # Forward-backward slew-rate clamp removes abrupt step glitches (>0.5/frame) without phase lag
    fwd = [vals[0]]
    for i in range(1, len(vals)):
        dt_s = max((kfs[i].t_ms - kfs[i - 1].t_ms) / 1000.0, 1e-3)
        max_step = max_rate_per_sec * dt_s
        delta = vals[i] - fwd[-1]
        if abs(delta) > max_step:
            fwd.append(fwd[-1] + math.copysign(max_step, delta))
        else:
            fwd.append(vals[i])

    bwd = [0.0] * len(vals)
    bwd[-1] = fwd[-1]
    for i in range(len(vals) - 2, -1, -1):
        dt_s = max((kfs[i + 1].t_ms - kfs[i].t_ms) / 1000.0, 1e-3)
        max_step = max_rate_per_sec * dt_s
        delta = fwd[i] - bwd[i + 1]
        if abs(delta) > max_step:
            bwd[i] = bwd[i + 1] + math.copysign(max_step, delta)
        else:
            bwd[i] = fwd[i]

    return [
        ScalarKeyframe(t_ms=k.t_ms, v=round(max(0.0, min(1.0, 0.5 * (f + b))), 4))
        for k, f, b in zip(kfs, fwd, bwd, strict=True)
    ]


def _max_contiguous_above_ms(kfs: list[ScalarKeyframe], threshold: float) -> int:
    """Return longest contiguous time span (ms) where keyframes stay >= threshold."""
    best = 0
    start_ms: int | None = None
    for k in kfs:
        if k.v >= threshold:
            if start_ms is None:
                start_ms = k.t_ms
            best = max(best, k.t_ms - start_ms)
        else:
            start_ms = None
    return best


def _is_reliable_bilateral_blink(
    left_kfs: list[ScalarKeyframe] | None,
    right_kfs: list[ScalarKeyframe] | None,
    *,
    active_threshold: float = 0.25,
    max_closure_ms: int = 450,
    max_active_ratio: float = 0.35,
    max_lr_diff: float = 0.30,
) -> bool:
    """Keep mocap blinks only when both eyes execute a short, symmetric blink.

    Single-eye winks (hand occlusion), prolonged downward gaze (>450 ms closed), or
    strongly diverging L/R eyelid tracks are dropped so the 3D engine's procedural
    clause-end blink controller keeps natural eye contact.
    """
    if not left_kfs or not right_kfs:
        return False
    if (
        _max_contiguous_above_ms(left_kfs, active_threshold) > max_closure_ms
        or _max_contiguous_above_ms(right_kfs, active_threshold) > max_closure_ms
    ):
        return False
    left_ratio = sum(1 for k in left_kfs if k.v >= active_threshold) / len(left_kfs)
    right_ratio = sum(1 for k in right_kfs if k.v >= active_threshold) / len(right_kfs)
    if left_ratio > max_active_ratio or right_ratio > max_active_ratio:
        return False
    right_by_t = {k.t_ms: k.v for k in right_kfs}
    diffs = [abs(k.v - right_by_t[k.t_ms]) for k in left_kfs if k.t_ms in right_by_t]
    return not (diffs and max(diffs) > max_lr_diff)


def normalize_mocap_expression_tracks(
    tracks: dict[str, list[ScalarKeyframe]],
    *,
    expression_threshold: float = 0.05,
    min_blink_delta: float = 0.30,
) -> dict[str, list[ScalarKeyframe]]:
    """Strip static MediaPipe gaze/eyelid bias, doubtful blinks, and spikes/step glitches."""
    cleaned: dict[str, list[ScalarKeyframe]] = {}
    for name, kfs in tracks.items():
        if not kfs or name in _DROPPED_MOCAP_GAZE_TRACKS:
            continue

        # 1. Despike & rate-limit raw channel (preserve crisp blinks & brow grammar)
        if name in _EYE_BLINK_TRACKS:
            smooth_kfs = _despike_and_rate_limit_expression(
                kfs, apply_median=False, max_rate_per_sec=12.0
            )
        elif name.startswith("brow"):
            smooth_kfs = _despike_and_rate_limit_expression(
                kfs, apply_median=True, max_rate_per_sec=6.5
            )
        else:
            smooth_kfs = _despike_and_rate_limit_expression(
                kfs, apply_median=True, max_rate_per_sec=4.5
            )

        vals = sorted(k.v for k in smooth_kfs)
        p15 = vals[int(0.15 * (len(vals) - 1))]

        if name in _EYE_BLINK_TRACKS:
            peak_delta = vals[-1] - p15
            # Ignore static eyelid droop (e.g. 0.72 -> 0.84); keep only genuine dynamic blinks
            if peak_delta < min_blink_delta:
                continue
            denom = max(0.35, 1.0 - p15)
            cleaned[name] = [
                ScalarKeyframe(
                    t_ms=k.t_ms,
                    v=round(max(0.0, min(1.0, (k.v - p15) / denom)), 4),
                )
                for k in smooth_kfs
            ]
        elif name in _BASELINE_BIASED_EXPRESSION_TRACKS and p15 > 0.02:
            peak_delta = vals[-1] - p15
            if peak_delta < max(expression_threshold, 0.08):
                continue
            cleaned[name] = [
                ScalarKeyframe(
                    t_ms=k.t_ms,
                    v=round(max(0.0, min(1.0, k.v - p15)), 4),
                )
                for k in smooth_kfs
            ]
        else:
            if vals[-1] < expression_threshold:
                continue
            cleaned[name] = smooth_kfs

    # 2. Drop doubtful eyeBlink tracks (single-eye winks, sustained >450ms gaze droop, L/R mismatch)
    if (
        "eyeBlinkLeft" in cleaned or "eyeBlinkRight" in cleaned
    ) and not _is_reliable_bilateral_blink(
        cleaned.get("eyeBlinkLeft"),
        cleaned.get("eyeBlinkRight"),
    ):
        cleaned.pop("eyeBlinkLeft", None)
        cleaned.pop("eyeBlinkRight", None)

    return cleaned


def _estimate_mocap_stroke(
    smoothed_joints: dict[str, list[Vec3 | None]],
    rel_times: list[int],
    duration_ms: int,
    *,
    anchor_hand: DominantHand = "right",
) -> SignStroke | None:
    """Estimate core lexical stroke [start_ms, end_ms] using per-clip relative hand height & speed (X-22)."""
    if len(rel_times) < 4:
        return None
    r_wr = smoothed_joints.get("rightWrist", [])
    l_wr = smoothed_joints.get("leftWrist", [])
    if anchor_hand == "right" and any(p is not None for p in r_wr):
        active_series = (r_wr,)
    elif anchor_hand == "left" and any(p is not None for p in l_wr):
        active_series = (l_wr,)
    else:
        active_series = (r_wr, l_wr)

    # Per-frame relative wrist height (handles seated signers whose rest height varies per clip)
    heights: list[float] = []
    for i in range(len(rel_times)):
        ys = [series[i][1] for series in active_series if i < len(series) and series[i] is not None]  # type: ignore[index]
        heights.append(max(ys) if ys else 0.0)

    raw_speeds: list[tuple[int, float]] = [(min(duration_ms, rel_times[0]), 0.0)]
    for i in range(1, len(rel_times)):
        dt_s = max((rel_times[i] - rel_times[i - 1]) / 1000.0, 1e-3)
        v_max = 0.0
        for series in active_series:
            if i < len(series) and series[i] is not None and series[i - 1] is not None:
                v_max = max(v_max, _norm(_sub(series[i], series[i - 1])) / dt_s)  # type: ignore[arg-type]
        raw_speeds.append((min(duration_ms, rel_times[i]), v_max))

    # 3-frame moving average suppresses single-frame jitter spikes before thresholding
    speeds: list[tuple[int, float]] = []
    for idx, (t_ms, _) in enumerate(raw_speeds):
        lo = max(0, idx - 1)
        hi = min(len(raw_speeds), idx + 2)
        avg_v = sum(v for _, v in raw_speeds[lo:hi]) / (hi - lo)
        speeds.append((t_ms, avg_v))

    peak_idx, (peak_t, peak_speed) = max(enumerate(speeds), key=lambda item: item[1][1])
    if peak_speed < 0.05:
        return None

    h_sorted = sorted(heights)
    h_floor = h_sorted[int(0.10 * (len(h_sorted) - 1))]
    h_peak = h_sorted[int(0.92 * (len(h_sorted) - 1))]
    lift_range = h_peak - h_floor

    start_ms = 0
    end_ms = duration_ms
    found = False
    if lift_range >= 0.08:
        h_elev = h_floor + 0.35 * lift_range
        h_high = h_floor + 0.65 * lift_range
        active_indices = [
            i
            for i in range(len(speeds))
            if heights[i] >= h_elev and (speeds[i][1] >= 0.14 * peak_speed or heights[i] >= h_high)
        ]
        if len(active_indices) >= 2:
            start_ms = max(0, speeds[active_indices[0]][0])
            end_ms = min(duration_ms, speeds[active_indices[-1]][0])
            found = True

    if not found or end_ms - start_ms > 2400:
        for ratio in (0.22, 0.30, 0.38, 0.48):
            threshold = peak_speed * ratio
            active_indices = [i for i, (_, v) in enumerate(speeds) if v >= threshold]
            if len(active_indices) < 2:
                continue
            cand_start = max(0, speeds[active_indices[0]][0])
            cand_end = min(duration_ms, speeds[active_indices[-1]][0])
            start_ms, end_ms = cand_start, cand_end
            found = True
            if end_ms - start_ms <= 2400:
                break

    if not found:
        return None

    # If the clip is long enough (>= 300ms) but peak burst was brief, pad symmetrically around the
    # peak so valid signs (e.g. WILL) cover at least max(260ms, 30% of duration) (X-15, X-22).
    min_stroke_ms = min(2400, max(260, round(0.30 * duration_ms)))
    if duration_ms >= 300 and (end_ms - start_ms) < min_stroke_ms:
        needed = min_stroke_ms - (end_ms - start_ms)
        pad_left = needed // 2
        pad_right = needed - pad_left
        start_ms = max(0, start_ms - pad_left)
        end_ms = min(duration_ms, end_ms + pad_right)
        if end_ms - start_ms < min_stroke_ms:
            if start_ms == 0:
                end_ms = min(duration_ms, min_stroke_ms)
            elif end_ms == duration_ms:
                start_ms = max(0, duration_ms - min_stroke_ms)

    # Cap pathological untrimmed strokes at 2400ms centered on peak_t
    if end_ms - start_ms > 2400:
        half = 1200
        start_ms = max(0, min(peak_t - half, duration_ms - 2400))
        end_ms = min(duration_ms, start_ms + 2400)

    if end_ms - start_ms < 80:
        return None
    _ = peak_idx
    return SignStroke(start_ms=start_ms, end_ms=end_ms)
