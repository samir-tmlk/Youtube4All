"""Retarget 3D holistic pose landmarks (MediaPipe or SMPL-X+WiLoR) to VRM 1.0 SignClip.

Coordinate convention:
- Unified PoseFrame uses right-handed Y-up meters (X: signer's left, Y: up, Z: forward toward viewer),
  matching VRM 1.0 normalized T-pose bone space.
- MediaPipe world landmarks (Y-down, Z-toward-camera negative) are converted via
  `convert_mediapipe_world_point` before retargeting.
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
)
from sign_dsl.models import ClipSource

from .biomechanical_qc import normalize_quat
from .smoothing import Quat, Vec3, smooth_quaternion_track, smooth_vec3_sequence

# MediaPipe Pose Landmark indices (subset needed for upper-body signing)
MP_NOSE = 0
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

# Rest directions in VRM 1.0 T-pose (right-handed Y-up, facing +Z)
TPOSE_RIGHT_ARM = (-1.0, 0.0, 0.0)
TPOSE_LEFT_ARM = (1.0, 0.0, 0.0)
TPOSE_UP = (0.0, 1.0, 0.0)


@dataclass
class PoseFrame:
    """Unified per-frame 3D pose representation independent of capture backend."""

    t_ms: int
    # Named upper-body 3D landmarks in Y-up right-handed space
    pose_joints: dict[str, Vec3] = field(default_factory=dict)
    # Optional 21-point hand landmarks in local wrist or world Y-up space
    right_hand: list[Vec3] | None = None
    left_hand: list[Vec3] | None = None
    # Optional ARKit 52 blendshape weights (0.0..1.0)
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
    """Convert MediaPipe world coordinates (Y-down, Z away from camera) to VRM Y-up +Z forward."""
    return (-x, -y, -z)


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
        # 180-degree rotation around an orthogonal axis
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


def _finger_bend_angle(p0: Vec3, p1: Vec3, p2: Vec3) -> float:
    """Compute unsigned flexion angle in radians at joint p1 between segments (p0->p1) and (p1->p2)."""
    v1 = _unit(_sub(p1, p0))
    v2 = _unit(_sub(p2, p1))
    if v1 is None or v2 is None:
        return 0.0
    cos_a = max(-1.0, min(1.0, _dot(v1, v2)))
    return min(math.radians(100.0), math.acos(cos_a))


def _solve_hand_fingers(
    hand_points: list[Vec3],
    side: str,
) -> dict[str, Quat]:
    """Compute VRM 1.0 finger phalanx quaternions from 21 hand landmarks."""
    if len(hand_points) < 21:
        return {}

    wrist = hand_points[0]
    # VRM 1.0 T-pose: right fingers point -X, palm faces -Y -> flexion is +Z (left is -Z)
    curl_axis: Vec3 = (0.0, 0.0, 1.0) if side == "right" else (0.0, 0.0, -1.0)
    thumb_axis: Vec3 = (0.0, 1.0, 0.0) if side == "right" else (0.0, -1.0, 0.0)

    out: dict[str, Quat] = {}
    for finger, (i0, i1, i2, i3) in HAND_FINGER_CHAINS.items():
        p0, p1, p2, p3 = hand_points[i0], hand_points[i1], hand_points[i2], hand_points[i3]
        if finger == "Thumb":
            prox_angle = _finger_bend_angle(wrist, p0, p1)
            dist_angle = _finger_bend_angle(p1, p2, p3)
            out[f"{side}ThumbProximal"] = _quat_from_axis_angle(thumb_axis, prox_angle * 0.85)
            out[f"{side}ThumbDistal"] = _quat_from_axis_angle(thumb_axis, dist_angle * 0.85)
        else:
            prox_angle = _finger_bend_angle(wrist, p0, p1)
            mid_angle = _finger_bend_angle(p0, p1, p2)
            dist_angle = _finger_bend_angle(p1, p2, p3)
            out[f"{side}IndexProximal" if finger == "Index" else f"{side}{finger}Proximal"] = (
                _quat_from_axis_angle(curl_axis, prox_angle)
            )
            out[f"{side}{finger}Intermediate"] = _quat_from_axis_angle(curl_axis, mid_angle)
            out[f"{side}{finger}Distal"] = _quat_from_axis_angle(curl_axis, dist_angle * 0.9)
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
    duration_ms = max(100, rel_times[-1] if rel_times[-1] >= 100 else int(len(frames) * (1000 / sequence.fps)))

    # Smooth joint trajectories before solving rotations to eliminate high-frequency landmark jitter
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

    raw_tracks: dict[str, list[tuple[int, Quat]]] = {}

    def _push(bone: str, t_ms: int, q: Quat) -> None:
        raw_tracks.setdefault(bone, []).append((t_ms, q))

    for i, frame in enumerate(frames):
        t_ms = min(duration_ms, rel_times[i])

        # --- Right arm chain ---
        r_sh = smoothed_joints.get("rightShoulder", [None] * len(frames))[i]
        r_el = smoothed_joints.get("rightElbow", [None] * len(frames))[i]
        r_wr = smoothed_joints.get("rightWrist", [None] * len(frames))[i]
        if r_sh and r_el:
            q_r_upper = quat_from_two_vectors(TPOSE_RIGHT_ARM, _sub(r_el, r_sh))
            _push("rightUpperArm", t_ms, q_r_upper)
            if r_wr:
                q_r_lower_world = quat_from_two_vectors(TPOSE_RIGHT_ARM, _sub(r_wr, r_el))
                q_r_lower_local = quat_mul(quat_conjugate(q_r_upper), q_r_lower_world)
                _push("rightLowerArm", t_ms, q_r_lower_local)

        # --- Left arm chain ---
        l_sh = smoothed_joints.get("leftShoulder", [None] * len(frames))[i]
        l_el = smoothed_joints.get("leftElbow", [None] * len(frames))[i]
        l_wr = smoothed_joints.get("leftWrist", [None] * len(frames))[i]
        if l_sh and l_el:
            q_l_upper = quat_from_two_vectors(TPOSE_LEFT_ARM, _sub(l_el, l_sh))
            _push("leftUpperArm", t_ms, q_l_upper)
            if l_wr:
                q_l_lower_world = quat_from_two_vectors(TPOSE_LEFT_ARM, _sub(l_wr, l_el))
                q_l_lower_local = quat_mul(quat_conjugate(q_l_upper), q_l_lower_world)
                _push("leftLowerArm", t_ms, q_l_lower_local)

        # --- Head orientation from shoulder midpoint -> nose ---
        nose = smoothed_joints.get("nose", [None] * len(frames))[i]
        if r_sh and l_sh and nose:
            mid_sh = (
                (r_sh[0] + l_sh[0]) * 0.5,
                (r_sh[1] + l_sh[1]) * 0.5,
                (r_sh[2] + l_sh[2]) * 0.5,
            )
            head_vec = _sub(nose, mid_sh)
            # Small damped head tilt relative to neutral up-forward vector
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

    # Apply quaternion hemisphere continuity + smoothing and emit SignClip tracks
    bone_tracks: dict[str, list[QuaternionKeyframe]] = {}
    for bone_name, entries in raw_tracks.items():
        # Deduplicate identical timestamps while keeping latest sample
        dedup: dict[int, Quat] = {}
        for t_ms, q in entries:
            dedup[t_ms] = q
        ts = sorted(dedup.keys())
        qs = [dedup[t] for t in ts]
        if smooth and len(qs) > 2:
            qs = smooth_quaternion_track(qs, ts, min_cutoff=min_cutoff + 0.5, beta=beta)
        bone_tracks[bone_name] = [
            QuaternionKeyframe(t_ms=t, q=q) for t, q in zip(ts, qs, strict=True)
        ]

    # Collect active ARKit 52 blendshape tracks
    all_exprs = {k for f in frames for k in f.blendshapes}
    expression_tracks: dict[str, list[ScalarKeyframe]] = {}
    for expr_name in sorted(all_exprs):
        peak = max((f.blendshapes.get(expr_name, 0.0) for f in frames), default=0.0)
        if peak < expression_threshold:
            continue
        expr_dedup: dict[int, float] = {}
        for i, frame in enumerate(frames):
            t_ms = min(duration_ms, rel_times[i])
            val = max(0.0, min(1.0, float(frame.blendshapes.get(expr_name, 0.0))))
            expr_dedup[t_ms] = round(val, 4)
        expression_tracks[expr_name] = [
            ScalarKeyframe(t_ms=t, v=expr_dedup[t]) for t in sorted(expr_dedup.keys())
        ]

    return SignClip(
        version="1.0",
        sign_id=sequence.sign_id,
        language=sequence.language,
        fps=min(60, max(15, sequence.fps)),
        duration_ms=min(10000, duration_ms),
        license=sequence.license,
        source=sequence.source,
        anchor_hand=sequence.anchor_hand,
        bone_tracks=bone_tracks,
        expression_tracks=expression_tracks,
    )
