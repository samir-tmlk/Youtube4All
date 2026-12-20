"""Zero-domain-gap VRM 1.0 Forward Kinematics (FK) feature extractor.

Converts any validated VRM 1.0 `SignClip` (PopSign mocap, ASL Citizen mocap, or
procedural) into a canonical `(T=64, J=49, C=6)` float32 skeleton tensor plus a
`(T=64, 2)` float32 hand-presence mask using pure NumPy.

The kinematic hierarchy and canonical hand geometry strictly mirror:
- `packages/sign-dsl/conventions/vrm1_canonical.json`
- `packages/extension/src/core/engine/kinematics.ts`
- `packages/extension/src/core/engine/handGeometry.ts`
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sign_dsl import QuaternionKeyframe, SignClip

from motion_pipeline.biomechanical_qc import load_canonical_conventions

NUM_FRAMES = 64
NUM_UPPER_BODY_JOINTS = 7
NUM_HAND_JOINTS = 21
NUM_JOINTS = NUM_UPPER_BODY_JOINTS + 2 * NUM_HAND_JOINTS  # 49
NUM_CHANNELS = 6  # [x, y, z, vx, vy, vz]

FINGER_NAMES: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Little")
FINGER_JOINT_SUFFIXES: dict[str, tuple[str, str, str]] = {
    "Thumb": ("Metacarpal", "Proximal", "Distal"),
    "Index": ("Proximal", "Intermediate", "Distal"),
    "Middle": ("Proximal", "Intermediate", "Distal"),
    "Ring": ("Proximal", "Intermediate", "Distal"),
    "Little": ("Proximal", "Intermediate", "Distal"),
}


@dataclass(frozen=True)
class FingerSpec:
    """Right-hand canonical finger geometry in meters (matches handGeometry.ts)."""

    base: tuple[float, float, float]
    direction: tuple[float, float, float]
    lengths: tuple[float, float, float]


# Exact mirror of RIGHT_FINGERS in packages/extension/src/core/engine/handGeometry.ts
RIGHT_FINGER_SPECS: dict[str, FingerSpec] = {
    "Thumb": FingerSpec(
        base=(-0.02, -0.006, 0.026),
        direction=(-0.6, -0.15, 0.78),
        lengths=(0.04, 0.032, 0.028),
    ),
    "Index": FingerSpec(
        base=(-0.088, 0.0, 0.026),
        direction=(-1.0, 0.0, 0.0),
        lengths=(0.044, 0.027, 0.022),
    ),
    "Middle": FingerSpec(
        base=(-0.092, 0.0, 0.008),
        direction=(-1.0, 0.0, 0.0),
        lengths=(0.048, 0.03, 0.023),
    ),
    "Ring": FingerSpec(
        base=(-0.088, 0.0, -0.01),
        direction=(-1.0, 0.0, 0.0),
        lengths=(0.045, 0.028, 0.022),
    ),
    "Little": FingerSpec(
        base=(-0.08, 0.0, -0.027),
        direction=(-1.0, 0.0, 0.0),
        lengths=(0.036, 0.022, 0.019),
    ),
}

# Topological order of canonical skeleton bones for single-pass FK evaluation
_SKELETON_ORDER: tuple[str, ...] = (
    "hips",
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
)

UPPER_BODY_JOINT_NAMES: tuple[str, ...] = (
    "head",
    "leftShoulder",
    "leftElbow",
    "leftWrist",
    "rightShoulder",
    "rightElbow",
    "rightWrist",
)

# Mapping from semantic upper-body joint name to its VRM 1.0 world-position bone
_UPPER_BODY_BONE_MAP: tuple[str, ...] = (
    "head",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
)


def _build_hand_joint_names(side: str) -> tuple[str, ...]:
    names = [f"{side}HandWrist"]
    for finger in FINGER_NAMES:
        names.append(f"{side}{finger}Base")
        for suffix in FINGER_JOINT_SUFFIXES[finger]:
            names.append(f"{side}{finger}{suffix}End")
    return tuple(names)


RIGHT_HAND_JOINT_NAMES: tuple[str, ...] = _build_hand_joint_names("right")
LEFT_HAND_JOINT_NAMES: tuple[str, ...] = _build_hand_joint_names("left")
JOINT_NAMES: tuple[str, ...] = (
    UPPER_BODY_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES + LEFT_HAND_JOINT_NAMES
)


def _hand_track_names(side: str) -> tuple[str, ...]:
    names = [f"{side}Hand"]
    for finger in FINGER_NAMES:
        for suffix in FINGER_JOINT_SUFFIXES[finger]:
            names.append(f"{side}{finger}{suffix}")
    return tuple(names)


RIGHT_HAND_TRACK_NAMES: tuple[str, ...] = _hand_track_names("right")
LEFT_HAND_TRACK_NAMES: tuple[str, ...] = _hand_track_names("left")


@dataclass(frozen=True)
class FkFeatureTensor:
    """Canonical VRM 1.0 FK skeleton tensor and hand-presence mask for one SignClip."""

    features: np.ndarray  # shape (T, 49, 6), float32: [x, y, z, vx, vy, vz]
    hand_mask: np.ndarray  # shape (T, 2), float32: [right_present, left_present]
    window_start_ms: float
    window_end_ms: float


def _normalize_quats(q: np.ndarray) -> np.ndarray:
    """Normalize an array of [x, y, z, w] quaternions with safe identity fallback."""
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = norms > 1e-8
    out = np.where(safe, q / np.where(safe, norms, 1.0), np.array([0.0, 0.0, 0.0, 1.0], dtype=q.dtype))
    return out


def _quat_mul_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of batched [x, y, z, w] quaternions of shape (..., 4)."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty_like(a)
    out[..., 0] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 1] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 2] = aw * bz + ax * by - ay * bx + az * bw
    out[..., 3] = aw * bw - ax * bx - ay * by - az * bz
    return out


def _rotate_vec_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) v by unit quaternion(s) q = [x, y, z, w]."""
    q_xyz = q[..., :3]
    q_w = q[..., 3:4]
    t = 2.0 * np.cross(q_xyz, v)
    return v + q_w * t + np.cross(q_xyz, t)


def _euler_xyz_to_quat(x: float, y: float, z: float) -> tuple[float, float, float, float]:
    """Intrinsic XYZ Euler angles (radians) -> `[x, y, z, w]` unit quaternion.

    Exact mirror of `fromEuler` in `packages/extension/src/core/math/quat.ts`.
    """
    c1, s1 = math.cos(x / 2.0), math.sin(x / 2.0)
    c2, s2 = math.cos(y / 2.0), math.sin(y / 2.0)
    c3, s3 = math.cos(z / 2.0), math.sin(z / 2.0)
    return (
        s1 * c2 * c3 + c1 * s2 * s3,
        c1 * s2 * c3 - s1 * c2 * s3,
        c1 * c2 * s3 + s1 * s2 * c3,
        c1 * c2 * c3 - s1 * s2 * s3,
    )


# Exact mirror of `REST_POSE` in `packages/extension/src/core/engine/pose.ts`:
# relaxed idle arms lowered along the torso with a slight elbow bend so omitted
# idle-arm tracks in one-handed clips do not stick out in a horizontal VRM T-pose.
REST_POSE_BONES: dict[str, tuple[float, float, float, float]] = {
    "rightUpperArm": _euler_xyz_to_quat(0.0, 0.12, 1.22),
    "rightLowerArm": _euler_xyz_to_quat(0.0, 0.35, 0.0),
    "rightHand": _euler_xyz_to_quat(0.0, 0.0, 0.05),
    "leftUpperArm": _euler_xyz_to_quat(0.0, -0.12, -1.22),
    "leftLowerArm": _euler_xyz_to_quat(0.0, -0.35, 0.0),
    "leftHand": _euler_xyz_to_quat(0.0, 0.0, -0.05),
}


def sample_bone_track_slerp(
    keyframes: list[QuaternionKeyframe] | None,
    t_grid: np.ndarray,
    *,
    default_q: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Sample a quaternion bone track at timestamps `t_grid` via shortest-path SLERP.

    Returns an array of shape `(len(t_grid), 4)` in `[x, y, z, w]` float64 order.
    """
    num_t = t_grid.shape[0]
    if not keyframes:
        if default_q is not None:
            q_def = _normalize_quats(np.asarray(default_q, dtype=np.float64))
            return np.broadcast_to(q_def, (num_t, 4)).copy()
        out = np.zeros((num_t, 4), dtype=np.float64)
        out[:, 3] = 1.0
        return out

    if len(keyframes) == 1:
        q0 = _normalize_quats(np.asarray(keyframes[0].q, dtype=np.float64))
        return np.broadcast_to(q0, (num_t, 4)).copy()

    ts = np.fromiter((kf.t_ms for kf in keyframes), dtype=np.float64, count=len(keyframes))
    qs = np.asarray([kf.q for kf in keyframes], dtype=np.float64)
    qs = _normalize_quats(qs)

    idx_hi = np.searchsorted(ts, t_grid, side="right")
    idx_hi = np.clip(idx_hi, 1, len(keyframes) - 1)
    idx_lo = idx_hi - 1

    t0 = ts[idx_lo]
    t1 = ts[idx_hi]
    denom = np.maximum(t1 - t0, 1e-9)
    alpha = np.clip((t_grid - t0) / denom, 0.0, 1.0)

    q0 = qs[idx_lo]
    q1 = qs[idx_hi].copy()

    dot = np.sum(q0 * q1, axis=-1)
    neg = dot < 0.0
    q1[neg] = -q1[neg]
    dot = np.where(neg, -dot, dot)
    dot = np.clip(dot, 0.0, 1.0)

    # Linear interpolation when quaternions are nearly identical, SLERP otherwise
    near = dot > 0.9995
    theta = np.arccos(np.where(near, 1.0, dot))
    sin_theta = np.sin(theta)
    safe_sin = np.where(near | (sin_theta < 1e-8), 1.0, sin_theta)

    w0_slerp = np.sin((1.0 - alpha) * theta) / safe_sin
    w1_slerp = np.sin(alpha * theta) / safe_sin

    w0 = np.where(near, 1.0 - alpha, w0_slerp)[:, None]
    w1 = np.where(near, alpha, w1_slerp)[:, None]

    return _normalize_quats(w0 * q0 + w1 * q1)


def compute_stroke_window(clip: SignClip, *, padding_ratio: float = 0.10) -> tuple[float, float]:
    """Compute the padded lexical stroke sampling window `[t_start, t_end]` in milliseconds."""
    duration = float(clip.duration_ms)
    if clip.stroke is None:
        return (0.0, duration)

    stroke_start = float(clip.stroke.start_ms)
    stroke_end = float(clip.stroke.end_ms)
    stroke_span = max(0.0, stroke_end - stroke_start)
    pad = padding_ratio * stroke_span
    t_start = max(0.0, stroke_start - pad)
    t_end = min(duration, stroke_end + pad)
    if t_end <= t_start:
        return (0.0, duration)
    return (t_start, t_end)


def _compute_hand_presence_mask(
    clip: SignClip,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Compute `(T, 2)` binary mask `[right_present, left_present]` over `t_grid`."""
    num_t = t_grid.shape[0]
    mask = np.zeros((num_t, 2), dtype=np.float32)

    # For mocap clips, flag dropouts if nearest hand keyframe is far away;
    # for procedural/authored clips, sparse keyframes span the entire active window.
    is_mocap = clip.source in ("mocap_mediapipe", "mocap_smplerx_wilor")
    frame_ms = 1000.0 / max(1, clip.fps)
    edge_pad_ms = max(frame_ms, 34.0)
    max_gap_ms = max(180.0, 5.0 * frame_ms)

    for col, track_names in enumerate((RIGHT_HAND_TRACK_NAMES, LEFT_HAND_TRACK_NAMES)):
        timestamps: list[float] = []
        for name in track_names:
            frames = clip.bone_tracks.get(name)
            if frames:
                timestamps.extend(float(kf.t_ms) for kf in frames)
        if not timestamps:
            continue

        ts = np.unique(np.asarray(timestamps, dtype=np.float64))
        in_span = (t_grid >= ts[0] - edge_pad_ms) & (t_grid <= ts[-1] + edge_pad_ms)
        if is_mocap and ts.size >= 2:
            idx = np.searchsorted(ts, t_grid)
            left_idx = np.clip(idx - 1, 0, ts.size - 1)
            right_idx = np.clip(idx, 0, ts.size - 1)
            nearest_dist = np.minimum(np.abs(t_grid - ts[left_idx]), np.abs(t_grid - ts[right_idx]))
            active = in_span & (nearest_dist <= max_gap_ms)
        else:
            active = in_span
        mask[:, col] = active.astype(np.float32)

    return mask


def _compute_hand_joints(
    side: str,
    hand_pos: np.ndarray,
    hand_rot: np.ndarray,
    clip: SignClip,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Compute `(T, 21, 3)` world-space hand joints matching `handGeometry.ts`."""
    num_t = t_grid.shape[0]
    x_sign = 1.0 if side == "right" else -1.0
    joints = np.empty((num_t, NUM_HAND_JOINTS, 3), dtype=np.float64)
    joints[:, 0, :] = hand_pos

    j_cursor = 1
    for finger in FINGER_NAMES:
        spec = RIGHT_FINGER_SPECS[finger]
        base_local = np.array(
            [x_sign * spec.base[0], spec.base[1], spec.base[2]],
            dtype=np.float64,
        )
        dir_local = np.array(
            [x_sign * spec.direction[0], spec.direction[1], spec.direction[2]],
            dtype=np.float64,
        )
        dir_local = dir_local / np.linalg.norm(dir_local)

        rot = hand_rot
        cur_pos = hand_pos + _rotate_vec_batch(rot, base_local)
        joints[:, j_cursor, :] = cur_pos
        j_cursor += 1

        suffixes = FINGER_JOINT_SUFFIXES[finger]
        for seg_idx, suffix in enumerate(suffixes):
            bone_name = f"{side}{finger}{suffix}"
            q_local = sample_bone_track_slerp(clip.bone_tracks.get(bone_name), t_grid)
            rot = _normalize_quats(_quat_mul_batch(rot, q_local))
            seg_vec = dir_local * spec.lengths[seg_idx]
            cur_pos = cur_pos + _rotate_vec_batch(rot, seg_vec)
            joints[:, j_cursor, :] = cur_pos
            j_cursor += 1

    return joints


def clip_to_fk_tensor(
    clip: SignClip,
    *,
    num_frames: int = NUM_FRAMES,
    conventions: dict[str, Any] | None = None,
    use_rest_pose: bool = True,
) -> FkFeatureTensor:
    """Convert a VRM 1.0 `SignClip` into a canonical `(T, 49, 6)` float32 FK tensor.

    Output joint layout (`J = 49`):
      - `[0..6]`:   head, leftShoulder, leftElbow, leftWrist, rightShoulder, rightElbow, rightWrist
      - `[7..27]`:  21 right-hand joints (wrist + 5 fingers x 4 landmarks)
      - `[28..48]`: 21 left-hand joints (wrist + 5 fingers x 4 landmarks)

    All 49 joint positions are centered at `upperChest` and divided by inter-shoulder width
    at each frame so features are invariant to body height and proportions.
    Velocity channels `[vx, vy, vz]` are frame-to-frame differences in the resampled grid
    (`vel[0] = 0`), ensuring invariance to uniform clip duration scaling.
    """
    conv = conventions if conventions is not None else load_canonical_conventions()
    skeleton: dict[str, dict[str, Any]] = conv["skeleton"]

    t_start, t_end = compute_stroke_window(clip)
    t_grid = np.linspace(t_start, t_end, num_frames, dtype=np.float64)

    world_pos: dict[str, np.ndarray] = {}
    world_rot: dict[str, np.ndarray] = {}

    zero_pos = np.zeros((num_frames, 3), dtype=np.float64)
    ident_rot = np.zeros((num_frames, 4), dtype=np.float64)
    ident_rot[:, 3] = 1.0

    for bone_name in _SKELETON_ORDER:
        bone_def = skeleton[bone_name]
        parent = bone_def["parent"]
        offset = np.asarray(bone_def["offset"], dtype=np.float64)
        parent_pos = world_pos[parent] if parent is not None else zero_pos
        parent_rot = world_rot[parent] if parent is not None else ident_rot

        pos = parent_pos + _rotate_vec_batch(parent_rot, offset)
        default_q = REST_POSE_BONES.get(bone_name) if use_rest_pose else None
        q_local = sample_bone_track_slerp(
            clip.bone_tracks.get(bone_name),
            t_grid,
            default_q=default_q,
        )
        rot = _normalize_quats(_quat_mul_batch(parent_rot, q_local))

        world_pos[bone_name] = pos
        world_rot[bone_name] = rot

    upper_body = np.stack([world_pos[b] for b in _UPPER_BODY_BONE_MAP], axis=1)  # (T, 7, 3)
    right_hand = _compute_hand_joints(
        "right", world_pos["rightHand"], world_rot["rightHand"], clip, t_grid
    )  # (T, 21, 3)
    left_hand = _compute_hand_joints(
        "left", world_pos["leftHand"], world_rot["leftHand"], clip, t_grid
    )  # (T, 21, 3)

    all_pos = np.concatenate([upper_body, right_hand, left_hand], axis=1)  # (T, 49, 3)

    # Normalize relative to upperChest and scale by inter-shoulder distance
    origin = world_pos["upperChest"][:, None, :]  # (T, 1, 3)
    shoulder_vec = world_pos["leftUpperArm"] - world_pos["rightUpperArm"]  # (T, 3)
    shoulder_width = np.linalg.norm(shoulder_vec, axis=-1, keepdims=True)  # (T, 1)
    shoulder_width = np.maximum(shoulder_width, 1e-4)[:, :, None]  # (T, 1, 1)

    norm_pos = (all_pos - origin) / shoulder_width  # (T, 49, 3)

    velocity = np.zeros_like(norm_pos)
    if num_frames > 1:
        velocity[1:] = norm_pos[1:] - norm_pos[:-1]

    features = np.concatenate([norm_pos, velocity], axis=-1).astype(np.float32)
    hand_mask = _compute_hand_presence_mask(clip, t_grid)

    return FkFeatureTensor(
        features=features,
        hand_mask=hand_mask,
        window_start_ms=t_start,
        window_end_ms=t_end,
    )


def load_clip_to_fk_tensor(
    clip_path: Path,
    *,
    num_frames: int = NUM_FRAMES,
) -> FkFeatureTensor:
    """Load a `.signclip.json` file from disk and extract its VRM 1.0 FK tensor."""
    raw = json.loads(clip_path.read_text(encoding="utf-8"))
    clip = SignClip.model_validate(raw)
    return clip_to_fk_tensor(clip, num_frames=num_frames)


def pose_sequence_to_canonical_tensor(
    seq: Any,
    *,
    num_frames: int = NUM_FRAMES,
) -> FkFeatureTensor:
    """Convert a raw human `PoseSequence` directly into a canonical `(T, 49, 6)` tensor.

    Bypasses `retarget_pose_sequence_to_vrm()` completely so a sign recognizer can be trained
    purely on real human 3D pose motion and evaluated zero-shot on rendered VRM 1.0 avatars
    without retargeter circularity.

    Joint layout strictly matches `clip_to_fk_tensor`:
      - `[0..6]`:   head (ear midpoint or nose), leftShoulder, leftElbow, leftWrist,
                    rightShoulder, rightElbow, rightWrist
      - `[7..27]`:  21 right-hand landmarks (MediaPipe order: wrist + Thumb..Little)
      - `[28..48]`: 21 left-hand landmarks (MediaPipe order: wrist + Thumb..Little)

    All positions are centered at the inter-shoulder midpoint and divided by inter-shoulder
    width at each frame.
    """
    frames = list(seq.frames)
    if not frames:
        raise ValueError("PoseSequence has no frames")

    n_src = len(frames)
    src_ts = np.asarray([float(f.t_ms) for f in frames], dtype=np.float64)

    # Active hand window: trim idle lead-in / trail-out frames with neither hand present (+-2 context)
    active_indices = [
        i
        for i, f in enumerate(frames)
        if (f.right_hand is not None and len(f.right_hand) >= NUM_HAND_JOINTS)
        or (f.left_hand is not None and len(f.left_hand) >= NUM_HAND_JOINTS)
    ]
    if len(active_indices) >= 4:
        lo_idx = max(0, active_indices[0] - 2)
        hi_idx = min(n_src - 1, active_indices[-1] + 2)
    else:
        lo_idx, hi_idx = 0, n_src - 1

    t_start = float(src_ts[lo_idx])
    t_end = float(src_ts[hi_idx])
    if t_end <= t_start:
        t_start = float(src_ts[0])
        t_end = float(src_ts[-1])

    # Build raw `(n_src, 49, 3)` joint positions + `(n_src, 2)` hand presence mask
    raw_pos = np.zeros((n_src, NUM_JOINTS, 3), dtype=np.float64)
    raw_mask = np.zeros((n_src, 2), dtype=np.float64)

    # Carry-forward last valid upper-body joints so brief pose dropouts stay continuous
    last_body = np.array(
        [
            [0.0, 0.25, 0.0],   # head
            [0.18, 0.0, 0.0],   # leftShoulder
            [0.24, -0.25, 0.0], # leftElbow
            [0.20, -0.45, 0.1], # leftWrist
            [-0.18, 0.0, 0.0],  # rightShoulder
            [-0.24, -0.25, 0.0],# rightElbow
            [-0.20, -0.45, 0.1],# rightWrist
        ],
        dtype=np.float64,
    )
    body_keys = (
        "head",
        "leftShoulder",
        "leftElbow",
        "leftWrist",
        "rightShoulder",
        "rightElbow",
        "rightWrist",
    )

    for i, fr in enumerate(frames):
        pj = fr.pose_joints
        # Prefer ear midpoint for anatomical head center (matches VRM head bone), fallback to nose
        if "leftEar" in pj and "rightEar" in pj:
            le = pj["leftEar"]
            re = pj["rightEar"]
            head_pt: tuple[float, float, float] | None = (
                0.5 * (le[0] + re[0]),
                0.5 * (le[1] + re[1]),
                0.5 * (le[2] + re[2]),
            )
        else:
            head_pt = pj.get("nose")

        for j, key in enumerate(body_keys):
            pt = head_pt if key == "head" else pj.get(key)
            if pt is not None:
                last_body[j] = (float(pt[0]), float(pt[1]), float(pt[2]))
        raw_pos[i, :7, :] = last_body

        if fr.right_hand is not None and len(fr.right_hand) >= NUM_HAND_JOINTS:
            rh = np.asarray(fr.right_hand[:NUM_HAND_JOINTS], dtype=np.float64)
            # Anchor hand wrist to upper-body rightWrist for consistent global hand trajectory
            rh = rh - rh[0:1, :] + last_body[6:7, :]
            raw_pos[i, 7:28, :] = rh
            raw_mask[i, 0] = 1.0
        else:
            raw_pos[i, 7:28, :] = last_body[6:7, :]

        if fr.left_hand is not None and len(fr.left_hand) >= NUM_HAND_JOINTS:
            lh = np.asarray(fr.left_hand[:NUM_HAND_JOINTS], dtype=np.float64)
            lh = lh - lh[0:1, :] + last_body[3:4, :]
            raw_pos[i, 28:49, :] = lh
            raw_mask[i, 1] = 1.0
        else:
            raw_pos[i, 28:49, :] = last_body[3:4, :]

    # Normalize every source frame relative to shoulder midpoint and inter-shoulder width
    l_sh = raw_pos[:, 1, :]
    r_sh = raw_pos[:, 4, :]
    origin = 0.5 * (l_sh + r_sh)  # (n_src, 3)
    sw = np.linalg.norm(l_sh - r_sh, axis=-1)  # (n_src,)
    valid_sw = sw[sw > 1e-4]
    med_sw = float(np.median(valid_sw)) if valid_sw.size > 0 else 0.36
    safe_sw = np.where(sw > 1e-4, sw, med_sw)[:, None, None]  # (n_src, 1, 1)
    norm_src = (raw_pos - origin[:, None, :]) / safe_sw

    # Resample linearly onto uniform `num_frames` temporal grid across `[t_start, t_end]`
    if n_src == 1 or t_end <= t_start:
        norm_pos = np.repeat(norm_src[0:1], num_frames, axis=0)
        hand_mask = np.repeat(raw_mask[0:1], num_frames, axis=0).astype(np.float32)
    else:
        t_grid = np.linspace(t_start, t_end, num_frames, dtype=np.float64)
        idx_hi = np.searchsorted(src_ts, t_grid, side="right")
        idx_hi = np.clip(idx_hi, 1, n_src - 1)
        idx_lo = idx_hi - 1
        t0 = src_ts[idx_lo]
        t1 = src_ts[idx_hi]
        alpha = np.clip((t_grid - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)

        norm_pos = (1.0 - alpha[:, None, None]) * norm_src[idx_lo] + alpha[:, None, None] * norm_src[idx_hi]
        hand_mask = (
            ((1.0 - alpha[:, None]) * raw_mask[idx_lo] + alpha[:, None] * raw_mask[idx_hi]) >= 0.5
        ).astype(np.float32)

    velocity = np.zeros_like(norm_pos)
    if num_frames > 1:
        velocity[1:] = norm_pos[1:] - norm_pos[:-1]

    features = np.concatenate([norm_pos, velocity], axis=-1).astype(np.float32)
    return FkFeatureTensor(
        features=features,
        hand_mask=hand_mask,
        window_start_ms=t_start,
        window_end_ms=t_end,
    )
