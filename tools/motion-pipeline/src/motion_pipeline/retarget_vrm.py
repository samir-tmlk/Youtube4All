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


# Canonical VRM 1.0 arm geometry (meters), matching packages/sign-dsl/conventions/vrm1_canonical.json
_VRM_SHOULDER_WIDTH_M = 0.32
_VRM_UPPER_ARM_M = 0.27
_VRM_LOWER_ARM_M = 0.24


def _push_out_of_head_clearance(
    wrist_rel_mid_shoulder: Vec3,
    hand_points: list[Vec3] | None = None,
    *,
    hand_scale: float = 1.0,
    head_center: Vec3 = (0.0, 0.165, 0.025),
    radii: Vec3 = (0.215, 0.220, 0.260),
) -> Vec3:
    """Keep the IK wrist and its hand/fingertips outside the realistic head/face volume.

    Prevents face-contact signs (FOOD, LISTEN, CHEEK, BROTHER, GIRAFFE) from clipping
    fingers into the skull when monocular MediaPipe Z-depth underestimates forward offset,
    while leaving non-face signs completely untouched.
    """
    sample_offsets: list[Vec3] = [(0.0, 0.0, 0.0), (0.0, 0.08, 0.0)]
    if hand_points is not None and len(hand_points) >= 21:
        w0 = hand_points[0]
        s = hand_scale * 1.15
        for idx in (4, 5, 8, 9, 12, 13, 16, 17, 20):
            p = hand_points[idx]
            sample_offsets.append(((p[0] - w0[0]) * s, (p[1] - w0[1]) * s, (p[2] - w0[2]) * s))

    # Iterative projection (max 3 passes) so pushing one fingertip out cannot push another in
    wx, wy, wz = wrist_rel_mid_shoulder
    for _ in range(3):
        worst_r = 1.0
        worst_dx = worst_dy = worst_dz = 0.0
        for ox, oy, oz in sample_offsets:
            dx = (wx + ox) - head_center[0]
            dy = (wy + oy) - head_center[1]
            dz = (wz + oz) - head_center[2]
            nx = dx / radii[0]
            ny = dy / radii[1]
            nz = dz / radii[2]
            r2 = nx * nx + ny * ny + nz * nz
            if r2 < worst_r * worst_r:
                worst_r = math.sqrt(r2)
                worst_dx, worst_dy, worst_dz = dx, dy, dz
        if worst_r >= 1.0:
            break
        if worst_r < 1e-4:
            wz += radii[2]
            continue
        # Push radially outward onto the ellipsoid surface (preferring +Z forward when behind face center)
        inv_r = 1.0 / worst_r
        push_x = worst_dx * (inv_r - 1.0)
        push_y = worst_dy * (inv_r - 1.0) * 0.35
        push_z = worst_dz * (inv_r - 1.0)
        if worst_dz < 0.0:
            # Never push a face sign *behind* the head; push forward onto the front of the face
            ny_new = max(-0.95, min(0.95, (worst_dy + push_y) / radii[1]))
            nx_new = max(-0.95, min(0.95, (worst_dx + push_x) / radii[0]))
            rem = max(0.0, 1.0 - nx_new * nx_new - ny_new * ny_new)
            push_z = radii[2] * math.sqrt(rem) - worst_dz
        else:
            # Ensure full clearance after damping vertical push
            ny_new = max(-0.98, min(0.98, (worst_dy + push_y) / radii[1]))
            rem_h = max(0.0, 1.0 - ny_new * ny_new)
            cur_h = math.hypot((worst_dx + push_x) / radii[0], (worst_dz + push_z) / radii[2])
            if cur_h < math.sqrt(rem_h):
                target_h = math.sqrt(rem_h)
                if cur_h < 1e-4:
                    push_z = radii[2] * target_h - worst_dz
                else:
                    hm = target_h / cur_h
                    push_x = (worst_dx + push_x) * hm - worst_dx
                    push_z = (worst_dz + push_z) * hm - worst_dz
        wx += push_x
        wy += push_y
        wz += push_z
    return (wx, wy, wz)


def _solve_arm_ik_2bone(
    *,
    side: str,
    shoulder: Vec3,
    elbow: Vec3,
    wrist: Vec3,
    human_shoulder_width: float,
    hand_points: list[Vec3] | None = None,
    vrm_shoulder_width: float = _VRM_SHOULDER_WIDTH_M,
    l_upper: float = _VRM_UPPER_ARM_M,
    l_lower: float = _VRM_LOWER_ARM_M,
) -> tuple[Vec3, Vec3]:
    """Compute `(upper_dir, lower_dir)` via analytic 2-bone IK so the VRM wrist lands at the
    human's shoulder-width-normalized wrist position while preserving the human elbow bend plane.

    Eliminates downward wrist drop and wide inter-hand bias caused by VRM's longer
    `upperArm / shoulder_width` ratio (0.844) compared to human MediaPipe pose (~0.688).
    """
    scale = vrm_shoulder_width / max(human_shoulder_width, 0.10)
    sh_x_vrm = -0.5 * vrm_shoulder_width if side == "right" else 0.5 * vrm_shoulder_width
    w_raw: Vec3 = (
        (wrist[0] - shoulder[0]) * scale,
        (wrist[1] - shoulder[1]) * scale,
        (wrist[2] - shoulder[2]) * scale,
    )
    # Apply fingertip-aware head-clearance guard in mid-shoulder VRM coordinates
    w_mid: Vec3 = (w_raw[0] + sh_x_vrm, w_raw[1], w_raw[2])
    w_mid_safe = _push_out_of_head_clearance(w_mid, hand_points=hand_points, hand_scale=scale)
    w_vec: Vec3 = (w_mid_safe[0] - sh_x_vrm, w_mid_safe[1], w_mid_safe[2])
    e_vec: Vec3 = (
        (elbow[0] - shoulder[0]) * scale,
        (elbow[1] - shoulder[1]) * scale,
        (elbow[2] - shoulder[2]) * scale,
    )
    d = _norm(w_vec)
    if d < 1e-4:
        return (
            _unit(e_vec) or (0.0, -1.0, 0.0),
            _unit(_sub(w_vec, e_vec)) or (0.0, -1.0, 0.0),
        )

    # Preserve straight-arm extension (e.g. T-pose or full reach) while keeping exact
    # shoulder-normalized wrist placement for bent signing poses.
    h_upper_len = _norm(_sub(elbow, shoulder))
    h_lower_len = _norm(_sub(wrist, elbow))
    h_arm_len = h_upper_len + h_lower_len
    h_dist = _norm(_sub(wrist, shoulder))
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


def _solve_arm_chain(
    *,
    side: str,
    shoulder: Vec3,
    elbow: Vec3,
    wrist: Vec3 | None,
    hand_points: list[Vec3] | None,
    prev_plane_normal: Vec3 | None,
    human_shoulder_width: float | None = None,
) -> tuple[Quat, Quat | None, Quat | None, Vec3 | None, Quat | None]:
    """Solve full orthonormal frames for upperArm, lowerArm, and hand (wrist) in VRM 1.0 space.

    Returns `(q_upper, q_lower_local, q_hand_local, plane_normal, q_hand_world)`.
    In VRM 1.0 T-pose:
    - Right arm points along -X; +Y is dorsal/up, +Z is forward/thumb side.
    - Left arm points along +X; +Y is dorsal/up, +Z is forward/thumb side.
    """
    rest_arm = TPOSE_RIGHT_ARM if side == "right" else TPOSE_LEFT_ARM
    if wrist is not None and human_shoulder_width is not None and human_shoulder_width > 0.10:
        upper_dir, lower_dir = _solve_arm_ik_2bone(
            side=side,
            shoulder=shoulder,
            elbow=elbow,
            wrist=wrist,
            human_shoulder_width=human_shoulder_width,
            hand_points=hand_points,
        )
    else:
        u_raw = _unit(_sub(elbow, shoulder))
        if u_raw is None:
            return (0.0, 0.0, 0.0, 1.0), None, None, prev_plane_normal, None
        upper_dir = u_raw
        lower_dir = _unit(_sub(wrist, elbow)) if wrist is not None else None

    # Determine elbow hinge normal from (upper_dir x lower_dir) when arm is sufficiently bent
    plane_normal: Vec3 | None = prev_plane_normal
    if lower_dir is not None:
        raw_n = _cross(upper_dir, lower_dir)
        if _norm(raw_n) > 0.15:
            # For right arm bending forward (+Z) from -X, (-X) x (+Z) = +Y (aligned with +Y)
            # For left arm bending forward (+Z) from +X, (+X) x (+Z) = -Y -> negate to align with +Y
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
        return q_upper, None, None, plane_normal, None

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

    # Solve hand (wrist) orientation from 21 hand landmarks: 0 (wrist), 5 (index MCP), 9 (middle MCP), 17 (pinky MCP)
    q_hand_local: Quat | None = None
    q_hand_world: Quat | None = None
    if hand_points is not None and len(hand_points) >= 18:
        hand_dir = _unit(_sub(hand_points[9], hand_points[0]))
        v_index = _sub(hand_points[5], hand_points[0])
        v_pinky = _sub(hand_points[17], hand_points[0])
        # Dorsal normal (+Y in T-pose): for right hand (fingers -X, thumb +Z, pinky -Z),
        # v_pinky x v_index points +Y (dorsal); for left hand (fingers +X, thumb +Z), v_index x v_pinky points +Y.
        raw_dorsal = _cross(v_pinky, v_index) if side == "right" else _cross(v_index, v_pinky)
        dorsal = _unit(raw_dorsal)
        if hand_dir is not None and dorsal is not None:
            x_axis_h = (-hand_dir[0], -hand_dir[1], -hand_dir[2]) if side == "right" else hand_dir
            z_axis_h = _unit(_cross(x_axis_h, dorsal))
            if z_axis_h is not None:
                y_axis_h = _cross(z_axis_h, x_axis_h)
                q_hand_world = _mat3_to_quat(x_axis_h, y_axis_h, z_axis_h)
                q_hand_local = quat_mul(quat_conjugate(q_lower_world), q_hand_world)

    return q_upper, q_lower_local, q_hand_local, plane_normal, q_hand_world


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

    for i, frame in enumerate(frames):
        t_ms = min(duration_ms, rel_times[i])

        # --- Right arm + hand chain ---
        r_sh = smoothed_joints.get("rightShoulder", [None] * len(frames))[i]
        r_el = smoothed_joints.get("rightElbow", [None] * len(frames))[i]
        r_wr = smoothed_joints.get("rightWrist", [None] * len(frames))[i]
        if r_sh and r_el:
            q_ru, q_rl, q_rh, prev_r_normal, q_rh_world = _solve_arm_chain(
                side="right",
                shoulder=r_sh,
                elbow=r_el,
                wrist=r_wr,
                hand_points=frame.right_hand,
                prev_plane_normal=prev_r_normal,
                human_shoulder_width=human_sw,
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
            q_lu, q_ll, q_lh, prev_l_normal, q_lh_world = _solve_arm_chain(
                side="left",
                shoulder=l_sh,
                elbow=l_el,
                wrist=l_wr,
                hand_points=frame.left_hand,
                prev_plane_normal=prev_l_normal,
                human_shoulder_width=human_sw,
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

        # --- Hand finger articulation ---
        if frame.right_hand:
            for bone_name, q_finger in _solve_hand_fingers(frame.right_hand, "right").items():
                _push(bone_name, t_ms, q_finger)
        if frame.left_hand:
            for bone_name, q_finger in _solve_hand_fingers(frame.left_hand, "left").items():
                _push(bone_name, t_ms, q_finger)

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
        if smooth and len(qs_hw) > 2:
            qs_hw = smooth_quaternion_track(qs_hw, ts_h, min_cutoff=min_cutoff + 0.4, beta=beta)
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
