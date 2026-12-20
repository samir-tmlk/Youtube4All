"""Tests for CP2 offline motion pipeline: smoothing, VRM retargeting, pack builder, and dataset guards."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from sign_dsl import QuaternionKeyframe, SignClip

from motion_pipeline.biomechanical_qc import quaternion_angle_rad, validate_sign_clip
from motion_pipeline.build_pack import build_pack_manifest
from motion_pipeline.extract_pose import export_clip_from_sequence, load_smplerx_wilor_export
from motion_pipeline.importers import load_wlasl_index
from motion_pipeline.retarget_vrm import (
    PoseFrame,
    PoseSequence,
    convert_mediapipe_world_point,
    retarget_pose_sequence_to_vrm,
)
from motion_pipeline.smoothing import enforce_quaternion_continuity, smooth_vec3_sequence

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
SIGN_CLIP_SCHEMA = json.loads(
    (WORKTREE_ROOT / "packages" / "sign-dsl" / "schema" / "sign_clip.schema.json").read_text(
        encoding="utf-8"
    )
)


def _synthetic_hand_21(curl: float = 0.0, *, side: str = "right") -> list[tuple[float, float, float]]:
    """Build a synthetic anatomically-chiral 21-point hand skeleton with controllable finger bend.

    Fingers point along +Y and curl toward +Z (palmar). For a right hand with palm facing +Z,
    thumb is at +X and pinky is at -X; for a left hand, thumb is at -X and pinky is at +X.
    """
    x_sign = -1.0 if side == "right" else 1.0
    pts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]  # 0: wrist
    for finger_idx in range(5):
        x = x_sign * (finger_idx - 2) * 0.02
        pts.append((x, 0.05, 0.0))
        pts.append((x, 0.09, curl * 0.02))
        pts.append((x, 0.12 - curl * 0.02, curl * 0.05))
        pts.append((x, 0.14 - curl * 0.05, curl * 0.08))
    return pts


def test_one_euro_smoothing_and_quaternion_continuity() -> None:
    noisy = [(0.0, 0.0, 0.0), (0.01, 0.2, 0.0), (0.02, 0.01, 0.0), (0.03, 0.19, 0.0)]
    ts = [0, 33, 66, 99]
    smoothed = smooth_vec3_sequence(noisy, ts, min_cutoff=1.0, beta=0.01)
    assert len(smoothed) == len(noisy)
    # Peak-to-peak Y jitter should be reduced
    raw_swing = abs(noisy[1][1] - noisy[2][1])
    smooth_swing = abs(smoothed[1][1] - smoothed[2][1])
    assert smooth_swing < raw_swing

    flipped = [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, -0.1, -0.994987)]
    aligned = enforce_quaternion_continuity(flipped)
    dot = sum(a * b for a, b in zip(aligned[0], aligned[1], strict=True))
    assert dot > 0.9


def test_retarget_pose_sequence_passes_qc_and_schema() -> None:
    frames: list[PoseFrame] = []
    for i in range(10):
        t_ms = i * 60
        lift = 0.04 * i
        frames.append(
            PoseFrame(
                t_ms=t_ms,
                pose_joints={
                    "nose": (0.0, 0.30, 0.15),
                    "rightShoulder": (-0.18, 0.0, 0.0),
                    "rightElbow": (-0.32, -0.10 + lift * 0.5, 0.12),
                    "rightWrist": (-0.24, -0.04 + lift, 0.26),
                    "leftShoulder": (0.18, 0.0, 0.0),
                    "leftElbow": (0.30, -0.18, 0.05),
                    "leftWrist": (0.28, -0.30, 0.10),
                },
                right_hand=_synthetic_hand_21(curl=0.3 + 0.04 * i),
                blendshapes={"browInnerUp": 0.1 + 0.05 * i, "jawOpen": 0.01},
            )
        )

    seq = PoseSequence(
        sign_id="CUSTOM_WAVE",
        language="ASL",
        fps=30,
        source="mocap_mediapipe",
        license="CC0-1.0",
        frames=frames,
    )
    clip = retarget_pose_sequence_to_vrm(seq)
    qc = validate_sign_clip(clip)
    assert qc.passed, f"Retargeted clip failed QC: {qc.issues}"
    assert "rightUpperArm" in clip.bone_tracks
    assert "rightLowerArm" in clip.bone_tracks
    assert "rightIndexProximal" in clip.bone_tracks
    assert "browInnerUp" in clip.expression_tracks
    assert "jawOpen" not in clip.expression_tracks  # Below threshold

    jsonschema.validate(instance=clip.model_dump(mode="json"), schema=SIGN_CLIP_SCHEMA)


def test_smplerx_wilor_export_and_pack_builder(tmp_path: Path) -> None:
    raw_export = tmp_path / "wave.json"
    raw_export.write_text(
        json.dumps(
            {
                "fps": 30,
                "frames": [
                    {
                        "t_ms": 0,
                        "joints": {
                            "rightShoulder": [-0.18, 0.0, 0.0],
                            "rightElbow": [-0.30, -0.12, 0.10],
                            "rightWrist": [-0.22, 0.02, 0.25],
                        },
                        "blendshapes": {"mouthSmileLeft": 0.4},
                    },
                    {
                        "t_ms": 200,
                        "joints": {
                            "rightShoulder": [-0.18, 0.0, 0.0],
                            "rightElbow": [-0.28, -0.04, 0.14],
                            "rightWrist": [-0.18, 0.14, 0.28],
                        },
                        "blendshapes": {"mouthSmileLeft": 0.6},
                    },
                    {
                        "t_ms": 400,
                        "joints": {
                            "rightShoulder": [-0.18, 0.0, 0.0],
                            "rightElbow": [-0.30, -0.10, 0.10],
                            "rightWrist": [-0.24, 0.0, 0.24],
                        },
                        "blendshapes": {"mouthSmileLeft": 0.2},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    seq = load_smplerx_wilor_export(raw_export, sign_id="HELLO_HQ")
    pack_dir = tmp_path / "pack"
    export_clip_from_sequence(seq, pack_dir / "clips" / "HELLO_HQ.signclip.json")

    manifest, reports = build_pack_manifest(
        pack_dir,
        pack_id="test-hq",
        language="ASL",
        display_name="Test HQ Pack",
    )
    assert len(manifest.signs) == 1
    assert manifest.signs[0].sign_id == "HELLO_HQ"
    assert all(r.passed for r in reports)


def test_wlasl_importer_enforces_license_and_datasets_dir(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    (videos_dir / "00123.mp4").write_bytes(b"fake")
    wlasl_json = tmp_path / "WLASL_v0.3.json"
    wlasl_json.write_text(
        json.dumps([{"gloss": "book", "instances": [{"video_id": "00123"}]}]),
        encoding="utf-8",
    )

    # Must reject without explicit license acceptance
    with pytest.raises(PermissionError):
        load_wlasl_index(
            wlasl_json,
            videos_dir,
            output_dir=tmp_path / "datasets" / "wlasl",
            accept_non_commercial_license=False,
        )

    # Must reject output outside a gitignored datasets/ directory
    with pytest.raises(ValueError, match="datasets/"):
        load_wlasl_index(
            wlasl_json,
            videos_dir,
            output_dir=tmp_path / "packs" / "public",
            accept_non_commercial_license=True,
        )

    # Succeeds with explicit acceptance inside datasets/
    items = load_wlasl_index(
        wlasl_json,
        videos_dir,
        output_dir=tmp_path / "datasets" / "wlasl",
        accept_non_commercial_license=True,
    )
    assert len(items) == 1
    assert items[0].sign_id == "BOOK"


def test_qc_flags_hemisphere_flip_warning() -> None:
    clip = SignClip(
        version="1.0",
        sign_id="FLIP_TEST",
        language="ASL",
        fps=30,
        duration_ms=500,
        license="CC0-1.0",
        bone_tracks={
            "rightUpperArm": [
                QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=250, q=(0.0, 0.0, -0.05, -0.998749)),
            ]
        },
    )
    report = validate_sign_clip(clip)
    assert report.passed  # Warning only, not fatal error
    assert any(i.code == "QUATERNION_HEMISPHERE_FLIP" for i in report.issues)


def test_x2_mediapipe_tpose_chirality_and_closed_fist_curl_sign() -> None:
    """X-2 verification test from cross-track sync: camera-facing MediaPipe T-pose & fist."""
    # Camera-facing MediaPipe T-pose:
    # Signer's left is image-right (+X), signer's right is image-left (-X), y=z=0
    tpose_frame = PoseFrame(
        t_ms=0,
        pose_joints={
            "leftShoulder": convert_mediapipe_world_point(0.18, 0.0, 0.0),
            "leftElbow": convert_mediapipe_world_point(0.42, 0.0, 0.0),
            "leftWrist": convert_mediapipe_world_point(0.60, 0.0, 0.0),
            "rightShoulder": convert_mediapipe_world_point(-0.18, 0.0, 0.0),
            "rightElbow": convert_mediapipe_world_point(-0.42, 0.0, 0.0),
            "rightWrist": convert_mediapipe_world_point(-0.60, 0.0, 0.0),
        },
        right_hand=_synthetic_hand_21(curl=0.8, side="right"),
        left_hand=_synthetic_hand_21(curl=0.8, side="left"),
    )
    seq = PoseSequence(
        sign_id="TPOSE_CHECK",
        language="ASL",
        fps=30,
        source="mocap_mediapipe",
        license="CC0-1.0",
        frames=[tpose_frame, PoseFrame(
            t_ms=200,
            pose_joints=tpose_frame.pose_joints,
            right_hand=tpose_frame.right_hand,
            left_hand=tpose_frame.left_hand,
        )],
    )
    clip = retarget_pose_sequence_to_vrm(seq, smooth=False)
    identity = (0.0, 0.0, 0.0, 1.0)
    # Both upper arms in camera-facing T-pose must be within 5 degrees of identity (no X mirroring!)
    left_err = quaternion_angle_rad(clip.bone_tracks["leftUpperArm"][0].q, identity)
    right_err = quaternion_angle_rad(clip.bone_tracks["rightUpperArm"][0].q, identity)
    assert left_err < 0.087, f"leftUpperArm rotated {left_err:.3f} rad from T-pose identity"
    assert right_err < 0.087, f"rightUpperArm rotated {right_err:.3f} rad from T-pose identity"

    # Closed fist: right-hand *Proximal must have q.z > 0; left-hand *Proximal must have q.z < 0
    for finger in ("Index", "Middle", "Ring", "Little"):
        assert clip.bone_tracks[f"right{finger}Proximal"][0].q[2] > 0.0
        assert clip.bone_tracks[f"left{finger}Proximal"][0].q[2] < 0.0

    # Hand (wrist) orientation must also be solved when 21 hand landmarks are present
    assert "rightHand" in clip.bone_tracks
    assert "leftHand" in clip.bone_tracks


def test_synonym_enrichment_preserves_primary_gloss_ownership() -> None:
    from sign_dsl import PackManifest

    from motion_pipeline.synonym_enrichment import enrich_manifest_aliases

    manifest_path = Path(__file__).resolve().parents[3] / "packs" / "asl-starter" / "manifest.json"
    manifest = PackManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    enriched = enrich_manifest_aliases(manifest)

    by_id = {s.sign_id: s for s in enriched.signs}
    assert "awesome" in by_id["GOOD"].aliases
    assert "phone" in by_id["CALLONPHONE"].aliases
    assert "wait" in by_id["WAIT"].aliases
    # No other sign may shadow WAIT's primary gloss
    for sign in enriched.signs:
        if sign.sign_id != "WAIT":
            assert "wait" not in sign.aliases


def test_r10b_quaternion_velocity_clamp_eliminates_wrist_spikes() -> None:
    import math

    from motion_pipeline.biomechanical_qc import quaternion_angle_rad
    from motion_pipeline.smoothing import clamp_quaternion_track_velocity

    # Simulate a single-frame 120-degree MediaPipe palm-normal roll spike over 33ms (~63 rad/s)
    ts = [0, 33, 66, 99, 132]
    half = math.radians(120.0) * 0.5
    q_spike = (0.0, 0.0, math.sin(half), math.cos(half))
    raw = [(0.0, 0.0, 0.0, 1.0), q_spike, (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)]

    clamped = clamp_quaternion_track_velocity(raw, ts, max_rad_per_sec=14.0)
    for i in range(1, len(clamped)):
        dt_s = (ts[i] - ts[i - 1]) / 1000.0
        vel = quaternion_angle_rad(clamped[i - 1], clamped[i]) / dt_s
        assert vel <= 14.05, f"Velocity {vel:.2f} rad/s exceeded clamp at step {i}"


def test_asl_citizen_csv_parser_and_gloss_normalization() -> None:
    from motion_pipeline.importers.fetch_asl_citizen import (
        normalize_asl_citizen_gloss,
        parse_asl_citizen_csv,
    )

    sid, aliases = normalize_asl_citizen_gloss("SOCCER2")
    assert sid == "SOCCER2"
    assert "soccer" in aliases

    csv_sample = (
        "Participant ID,Video file,Gloss,ASL-LEX Code\n"
        "P1,123-APPLE.mp4,APPLE,A_01\n"
        "P2,456-SOCCER 2.mp4,SOCCER2,F_03\n"
        "P3,789-SOCCER.mp4,SOCCER,F_03\n"
    )
    grouped = parse_asl_citizen_csv(csv_sample)
    assert "APPLE" in grouped
    assert "SOCCER" in grouped
    assert len(grouped["SOCCER"]) == 2
    assert grouped["APPLE"][0] == "ASL_Citizen/videos/123-APPLE.mp4"


def test_x12_head_pitch_bias_neutralized_while_preserving_nods() -> None:
    import math

    from motion_pipeline.retarget_vrm import (
        PoseFrame,
        PoseSequence,
        _quat_rotate_vec,
        retarget_pose_sequence_to_vrm,
    )

    # MediaPipe nose sits below ear_mid (-0.08 in Y, +0.08 in Z -> 45 deg downward raw vector)
    frames = []
    for i in range(6):
        # Frame 3 adds a slight downward nod (-0.02 extra Y)
        nod_dy = -0.02 if i == 3 else 0.0
        frames.append(
            PoseFrame(
                t_ms=i * 100,
                pose_joints={
                    "leftEar": (0.08, 0.25, 0.0),
                    "rightEar": (-0.08, 0.25, 0.0),
                    "nose": (0.0, 0.17 + nod_dy, 0.08),
                    "leftShoulder": (0.18, 0.0, 0.0),
                    "rightShoulder": (-0.18, 0.0, 0.0),
                    "rightElbow": (-0.25, -0.22, 0.05),
                    "rightWrist": (-0.20, -0.10, 0.20),
                },
            )
        )
    seq = PoseSequence(
        sign_id="HEAD_TEST",
        language="ASL",
        fps=10,
        source="mocap_mediapipe",
        license="CC0-1.0",
        frames=frames,
    )
    clip = retarget_pose_sequence_to_vrm(seq, smooth=False)
    pitches_deg = []
    for kf in clip.bone_tracks["head"]:
        fwd = _quat_rotate_vec(kf.q, (0.0, 0.0, 1.0))
        pitches_deg.append(math.degrees(math.atan2(-fwd[1], math.hypot(fwd[0], fwd[2]))))
    pitches_sorted = sorted(abs(p) for p in pitches_deg)
    assert pitches_sorted[len(pitches_sorted) // 2] < 3.0
    # Dynamic nod at frame 3 is preserved relative to frame 0
    assert pitches_deg[3] > pitches_deg[0] + 3.0


def test_x14_popsign_drops_phone_holding_idle_arm_when_other_hand_never_tracked() -> None:
    from motion_pipeline.importers.popsign_parquet import PopSignRow, rows_to_pose_sequence

    rows: list[PopSignRow] = []
    for f in range(10):
        # Pose has BOTH arms, but only right_hand has 21 landmarks (left hand holds phone)
        pose_pts = {
            0: (0.5, 0.35, -0.5),
            7: (0.6, 0.30, -0.1),
            8: (0.4, 0.30, -0.1),
            11: (0.65, 0.55, 0.0),
            12: (0.35, 0.55, 0.0),
            13: (0.70, 0.70, -0.5),  # left elbow raised holding phone
            14: (0.30, 0.70, -0.5),
            15: (0.65, 0.55, -0.9),  # left wrist raised holding phone
            16: (0.35, 0.55, -0.9),
        }
        for idx, (x, y, z) in pose_pts.items():
            rows.append(PopSignRow(f, "pose", idx, x, y, z))
        for idx in range(21):
            rows.append(PopSignRow(f, "right_hand", idx, 0.35 + idx * 0.002, 0.50, -0.02))

    seq, _ = rows_to_pose_sequence(rows, sign_id="ONE_HAND_TEST")
    assert seq.anchor_hand == "right"
    assert all("leftElbow" not in fr.pose_joints and "leftWrist" not in fr.pose_joints for fr in seq.frames)
    assert all("rightElbow" in fr.pose_joints and "rightWrist" in fr.pose_joints for fr in seq.frames)


def test_x16_love_crossed_arms_have_no_arm_overlap_or_torso_penetration() -> None:
    from sign_dsl import SignClip

    from motion_pipeline.biomechanical_qc import measure_clip_geometry

    love_path = (
        Path(__file__).resolve().parents[3]
        / "packs"
        / "asl-starter"
        / "clips"
        / "LOVE.signclip.json"
    )
    clip = SignClip.model_validate_json(love_path.read_text(encoding="utf-8"))
    geom = measure_clip_geometry(clip)
    assert geom.min_arm_arm_dist_m is not None
    assert geom.min_arm_arm_dist_m >= 0.06, f"LOVE forearms too close: {geom.min_arm_arm_dist_m}m"
    assert geom.max_forearm_torso_pen_m == 0.0, f"LOVE grazes torso: {geom.max_forearm_torso_pen_m}m"


def test_zero_phase_smoothing_eliminates_phase_lag() -> None:
    from motion_pipeline.smoothing import smooth_vec3_sequence

    # Symmetric triangular pulse peaking at index 5 (t = 250ms)
    ts = [i * 50 for i in range(11)]
    vals = [1.0 - abs(i - 5) / 5.0 for i in range(11)]
    pts = [(v, 0.0, 0.0) for v in vals]

    smoothed = smooth_vec3_sequence(pts, ts, min_cutoff=1.2, beta=0.02, zero_phase=True)
    peak_idx = max(range(len(smoothed)), key=lambda i: smoothed[i][0])
    assert peak_idx == 5, f"Zero-phase smoothing shifted peak from 5 to {peak_idx}"


def test_finger_splay_and_3d_thumb_opposition() -> None:
    from motion_pipeline.retarget_vrm import _solve_hand_fingers

    # Synthetic right hand in VRM 1.0 T-pose (-X fingers, +Y dorsal, +Z thumb side)
    pts = [(0.0, 0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0, 0.0)  # wrist
    # Thumb opposed downward toward palm (-Y) and sweeping inward
    pts[1] = (-0.03, -0.01, 0.03)
    pts[2] = (-0.06, -0.05, 0.05)
    pts[3] = (-0.09, -0.07, 0.04)
    pts[4] = (-0.11, -0.08, 0.02)
    # Index splayed strongly toward thumb (+Z) -> V-shape
    pts[5] = (-0.08, 0.0, 0.03)
    pts[6] = (-0.12, 0.0, 0.055)
    pts[7] = (-0.15, 0.0, 0.075)
    pts[8] = (-0.18, 0.0, 0.09)
    # Middle straight (-X)
    pts[9] = (-0.08, 0.0, 0.0)
    pts[10] = (-0.12, 0.0, 0.0)
    pts[11] = (-0.16, 0.0, 0.0)
    pts[12] = (-0.19, 0.0, 0.0)
    # Ring & Little splayed slightly toward pinky (-Z)
    pts[13] = (-0.08, 0.0, -0.02)
    pts[14] = (-0.12, 0.0, -0.035)
    pts[15] = (-0.15, 0.0, -0.045)
    pts[16] = (-0.18, 0.0, -0.055)
    pts[17] = (-0.08, 0.0, -0.04)
    pts[18] = (-0.11, 0.0, -0.06)
    pts[19] = (-0.14, 0.0, -0.075)
    pts[20] = (-0.16, 0.0, -0.085)

    bones = _solve_hand_fingers(pts, "right")
    assert "rightThumbMetacarpal" in bones
    # Palmar opposition rotates thumb toward -Y -> positive X component
    assert bones["rightThumbMetacarpal"][0] > 0.05
    # Index splayed toward thumb (+Z) -> positive Y component on rightIndexProximal
    assert bones["rightIndexProximal"][1] > 0.05
    # Little splayed toward pinky (-Z) -> negative Y component on rightLittleProximal
    assert bones["rightLittleProximal"][1] < -0.02


def test_x17_thumb_roundtrip_all_poses_and_both_hands() -> None:
    """X-17 round-trip verification: open, closed, and across-palm thumbs on both hands."""
    import math

    from motion_pipeline.retarget_vrm import (
        _quat_from_axis_angle,
        _quat_rotate_vec,
        _solve_hand_fingers,
        quat_mul,
    )

    def _unit3(v: tuple[float, float, float]) -> tuple[float, float, float]:
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return (v[0] / n, v[1] / n, v[2] / n)

    def _angle_deg(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
        return math.degrees(math.acos(dot))

    # Ground-truth thumb bone directions in RIGHT hand-local VRM 1.0 frame
    # (-X fingers, +Y dorsal, +Z thumb side). Left hand mirrors X.
    right_poses: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
        "open": (
            _unit3((-0.15, -0.05, 0.99)),
            _unit3((-0.10, -0.02, 0.99)),
            _unit3((-0.05, 0.00, 1.00)),
        ),
        "closed": (
            _unit3((-0.82, -0.25, 0.51)),
            _unit3((-0.94, -0.28, 0.18)),
            _unit3((-0.85, -0.45, -0.27)),
        ),
        "across_palm": (
            _unit3((-0.55, -0.55, 0.63)),
            _unit3((-0.52, -0.78, -0.35)),
            _unit3((-0.25, -0.58, -0.77)),
        ),
    }

    # Test both canonical T-pose orientation and an arbitrary rotated world hand orientation
    world_rotations = [
        (0.0, 0.0, 0.0, 1.0),
        _quat_from_axis_angle(_unit3((0.4, -0.7, 0.5)), math.radians(73.0)),
    ]

    for side in ("right", "left"):
        x_sign = -1.0 if side == "right" else 1.0
        rest_thumb = _unit3((0.6 * x_sign, -0.15, 0.78))
        away = 1.0 if side == "right" else -1.0

        for pose_name, (r_meta, r_prox, r_dist) in right_poses.items():
            # Mirror X for left hand so both hands share identical anatomical geometry
            dirs = (
                (r_meta[0] * (-x_sign), r_meta[1], r_meta[2]),
                (r_prox[0] * (-x_sign), r_prox[1], r_prox[2]),
                (r_dist[0] * (-x_sign), r_dist[1], r_dist[2]),
            )

            for q_world in world_rotations:
                # Build 21 hand landmarks in local hand space, then rotate into world space
                local_pts = [(0.0, 0.0, 0.0)] * 21
                local_pts[0] = (0.0, 0.0, 0.0)
                # CMC base + 3 thumb segments with realistic bone lengths
                cmc = (0.02 * x_sign, -0.006, 0.026)
                mcp = tuple(cmc[k] + 0.040 * dirs[0][k] for k in range(3))
                ip = tuple(mcp[k] + 0.032 * dirs[1][k] for k in range(3))
                tip = tuple(ip[k] + 0.028 * dirs[2][k] for k in range(3))
                local_pts[1] = cmc
                local_pts[2] = mcp  # type: ignore[assignment]
                local_pts[3] = ip  # type: ignore[assignment]
                local_pts[4] = tip  # type: ignore[assignment]
                # Straight fingers establishing the exact palm plane (-X/+X fingers, +Z index, -Z pinky)
                for base_idx, z_off in ((5, 0.026), (9, 0.000), (13, -0.015), (17, -0.032)):
                    for step, dist in enumerate((0.085, 0.125, 0.155, 0.180)):
                        local_pts[base_idx + step] = (dist * x_sign, 0.0, z_off)

                world_pts = [_quat_rotate_vec(q_world, p) for p in local_pts]
                bones = _solve_hand_fingers(world_pts, side)

                q_meta = bones[f"{side}ThumbMetacarpal"]
                q_prox = bones[f"{side}ThumbProximal"]
                q_dist = bones[f"{side}ThumbDistal"]

                # Forward kinematics from avatar rest thumb direction
                fk_meta = _quat_rotate_vec(q_meta, rest_thumb)
                q_01 = quat_mul(q_meta, q_prox)
                fk_prox = _quat_rotate_vec(q_01, rest_thumb)
                q_012 = quat_mul(q_01, q_dist)
                fk_dist = _quat_rotate_vec(q_012, rest_thumb)

                for bone_label, expected, actual in (
                    ("Metacarpal", dirs[0], fk_meta),
                    ("Proximal", dirs[1], fk_prox),
                    ("Distal", dirs[2], fk_dist),
                ):
                    err_deg = _angle_deg(expected, actual)
                    assert err_deg < 10.0, (
                        f"{side} {pose_name} {bone_label} round-trip error {err_deg:.2f} deg >= 10 deg"
                    )

                # Closed and across-palm thumbs must flex inward (never trigger backwards-thumb repair)
                if pose_name in ("closed", "across_palm"):
                    prox_away = 2.0 * math.atan2(q_prox[1], q_prox[3]) * away
                    dist_away = 2.0 * math.atan2(q_dist[1], q_dist[3]) * away
                    assert prox_away < 0.0 and dist_away < 0.0, (
                        f"{side} {pose_name} bent backwards: prox={math.degrees(prox_away):.1f}deg, "
                        f"dist={math.degrees(dist_away):.1f}deg"
                    )


def test_x18_authored_two_handed_signs_have_hand_orientations_and_no_overlap() -> None:
    """X-18: every authored two-handed starter sign has wrist orientations and clear hand geometry."""
    from motion_pipeline.biomechanical_qc import measure_clip_geometry
    from motion_pipeline.starter_pack_generator import STARTER_SPECS, _build_clip

    two_handed = [s for s in STARTER_SPECS if s.anchor_hand == "both"]
    assert len(two_handed) >= 27
    for spec in two_handed:
        clip = _build_clip(spec)
        assert clip.bone_tracks.get("rightHand"), f"{spec.sign_id} missing rightHand track"
        assert clip.bone_tracks.get("leftHand"), f"{spec.sign_id} missing leftHand track"
        geom = measure_clip_geometry(clip)
        assert geom.min_arm_arm_dist_m is not None
        assert geom.min_arm_arm_dist_m >= 0.06, (
            f"{spec.sign_id} forearms too close: {geom.min_arm_arm_dist_m:.3f}m"
        )
        assert geom.max_forearm_torso_pen_m == 0.0, (
            f"{spec.sign_id} grazes torso: {geom.max_forearm_torso_pen_m:.3f}m"
        )


def test_audit_and_smart_merge_detects_pre_x17_and_upgrades_procedural(tmp_path: Path) -> None:
    import math

    from sign_dsl import LexiconEntry, PackManifest

    from motion_pipeline.audit_and_merge_pack import (
        audit_pack_dir,
        is_clip_pre_x17_inverted_thumb,
        smart_merge_packs,
    )
    from motion_pipeline.starter_pack_generator import STARTER_SPECS, _build_clip

    # 1. Pre-X-17 pure-Y positive right thumb is detected; post-X-17 3D thumb is clean
    a = math.radians(25.0) * 0.5
    pre_clip = SignClip(
        version="1.0",
        sign_id="OLD_MOCAP",
        language="ASL",
        fps=30,
        duration_ms=400,
        license="CC-BY-NC-4.0",
        source="mocap_mediapipe",
        bone_tracks={
            "rightUpperArm": [QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0))],
            "rightThumbProximal": [QuaternionKeyframe(t_ms=0, q=(0.0, math.sin(a), 0.0, math.cos(a)))],
            "rightThumbDistal": [QuaternionKeyframe(t_ms=0, q=(0.0, math.sin(a), 0.0, math.cos(a)))],
        },
    )
    assert is_clip_pre_x17_inverted_thumb(pre_clip) is True

    # Real regenerated asl-starter must have 0 pre-X-17 clips
    starter_report, _ = audit_pack_dir(WORKTREE_ROOT / "packs" / "asl-starter")
    assert starter_report.total_clips >= 290
    assert len(starter_report.pre_x17_clips) == 0

    # 2. Smart merge upgrades a procedural base clip to source mocap and enforces datasets/ guard
    base_dir = tmp_path / "base"
    src_dir = tmp_path / "src"
    (base_dir / "clips").mkdir(parents=True)
    (src_dir / "clips").mkdir(parents=True)

    work_proc = _build_clip(next(s for s in STARTER_SPECS if s.sign_id == "WORK"))
    (base_dir / "clips" / "WORK.signclip.json").write_text(
        work_proc.model_dump_json(), encoding="utf-8"
    )
    (base_dir / "manifest.json").write_text(
        PackManifest(
            version="1.0",
            pack_id="base-test",
            language="ASL",
            display_name="Base",
            license="CC0-1.0",
            signs=[
                LexiconEntry(
                    sign_id="WORK",
                    gloss="WORK",
                    aliases=["work"],
                    tags=["verb"],
                    duration_ms=work_proc.duration_ms,
                    clip_path="clips/WORK.signclip.json",
                )
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )

    work_mocap = work_proc.model_copy(update={"source": "mocap_mediapipe", "license": "CC-BY-NC-4.0"})
    (src_dir / "clips" / "WORK.signclip.json").write_text(
        work_mocap.model_dump_json(), encoding="utf-8"
    )
    (src_dir / "manifest.json").write_text(
        PackManifest(
            version="1.0",
            pack_id="src-test",
            language="ASL",
            display_name="Src",
            license="CC-BY-NC-4.0",
            signs=[
                LexiconEntry(
                    sign_id="WORK",
                    gloss="WORK",
                    aliases=["work", "job"],
                    tags=["asl-citizen"],
                    duration_ms=work_mocap.duration_ms,
                    clip_path="clips/WORK.signclip.json",
                )
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )

    # Guard rejects non-commercial output outside datasets/
    with pytest.raises(ValueError, match="datasets/"):
        smart_merge_packs(
            base_pack_dir=base_dir,
            source_pack_dir=src_dir,
            output_pack_dir=tmp_path / "packs" / "public-out",
            pack_id="bad-out",
        )

    out_dir = tmp_path / "datasets" / "packs" / "merged-test"
    merged, stats = smart_merge_packs(
        base_pack_dir=base_dir,
        source_pack_dir=src_dir,
        output_pack_dir=out_dir,
        pack_id="merged-test",
    )
    assert stats["upgraded_procedural_to_mocap"] == 1
    assert len(merged.signs) == 1
    merged_clip = SignClip.model_validate_json(
        (out_dir / "clips" / "WORK.signclip.json").read_text(encoding="utf-8")
    )
    assert merged_clip.source == "mocap_mediapipe"


def test_mocap_expression_normalization_removes_closed_eye_bias_keeps_real_blinks() -> None:
    from sign_dsl import ScalarKeyframe

    from motion_pipeline.retarget_vrm import normalize_mocap_expression_tracks

    # 1. Single-eye asymmetric blink + static eyelid droop + eyeLook* -> all eye tracks dropped
    raw_asym = {
        "eyeBlinkLeft": [
            ScalarKeyframe(t_ms=0, v=0.72),
            ScalarKeyframe(t_ms=200, v=0.78),
            ScalarKeyframe(t_ms=400, v=0.84),
            ScalarKeyframe(t_ms=600, v=0.76),
        ],
        "eyeBlinkRight": [
            ScalarKeyframe(t_ms=0, v=0.25),
            ScalarKeyframe(t_ms=200, v=0.92),
            ScalarKeyframe(t_ms=400, v=0.28),
            ScalarKeyframe(t_ms=600, v=0.25),
        ],
        "eyeLookDownLeft": [
            ScalarKeyframe(t_ms=0, v=0.85),
            ScalarKeyframe(t_ms=600, v=0.90),
        ],
        "browInnerUp": [
            ScalarKeyframe(t_ms=0, v=0.05),
            ScalarKeyframe(t_ms=300, v=0.65),
            ScalarKeyframe(t_ms=600, v=0.05),
        ],
    }
    cleaned_asym = normalize_mocap_expression_tracks(raw_asym)
    assert "eyeBlinkLeft" not in cleaned_asym
    assert "eyeBlinkRight" not in cleaned_asym
    assert "eyeLookDownLeft" not in cleaned_asym
    assert "browInnerUp" in cleaned_asym
    assert cleaned_asym["browInnerUp"][1].v == 0.65

    # 2. Sustained bilateral downward-gaze droop (>450 ms closed) -> dropped
    sustained = [
        ScalarKeyframe(t_ms=0, v=0.10),
        ScalarKeyframe(t_ms=200, v=0.80),
        ScalarKeyframe(t_ms=600, v=0.80),
        ScalarKeyframe(t_ms=1000, v=0.80),
        ScalarKeyframe(t_ms=1400, v=0.10),
    ]
    cleaned_sustained = normalize_mocap_expression_tracks(
        {"eyeBlinkLeft": sustained, "eyeBlinkRight": sustained}
    )
    assert "eyeBlinkLeft" not in cleaned_sustained
    assert "eyeBlinkRight" not in cleaned_sustained

    # 3. Genuine short symmetric bilateral blink (<=450 ms, <=35% of frames) -> preserved
    short_blink = [
        ScalarKeyframe(t_ms=0, v=0.20),
        ScalarKeyframe(t_ms=200, v=0.20),
        ScalarKeyframe(t_ms=400, v=0.92),
        ScalarKeyframe(t_ms=600, v=0.22),
        ScalarKeyframe(t_ms=800, v=0.20),
        ScalarKeyframe(t_ms=1000, v=0.20),
    ]
    cleaned_bilateral = normalize_mocap_expression_tracks(
        {"eyeBlinkLeft": short_blink, "eyeBlinkRight": short_blink}
    )
    assert "eyeBlinkLeft" in cleaned_bilateral
    assert "eyeBlinkRight" in cleaned_bilateral
    assert cleaned_bilateral["eyeBlinkLeft"][0].v == 0.0
    assert cleaned_bilateral["eyeBlinkLeft"][2].v > 0.8
    assert cleaned_bilateral["eyeBlinkRight"][2].v > 0.8


def test_x23_expression_despike_and_hand_gap_qc() -> None:
    from sign_dsl import ScalarKeyframe, SignStroke

    from motion_pipeline.biomechanical_qc import measure_max_hand_gap_ms, validate_sign_clip
    from motion_pipeline.retarget_vrm import normalize_mocap_expression_tracks

    # 1. Single-frame >0.5 spike & sudden 0.9 step on mouthPucker are smoothly clamped
    raw = {
        "mouthPucker": [
            ScalarKeyframe(t_ms=0, v=0.05),
            ScalarKeyframe(t_ms=33, v=0.05),
            ScalarKeyframe(t_ms=66, v=0.92),  # single-frame spike
            ScalarKeyframe(t_ms=99, v=0.06),
            ScalarKeyframe(t_ms=132, v=0.06),
            ScalarKeyframe(t_ms=165, v=0.88),  # step jump
            ScalarKeyframe(t_ms=198, v=0.88),
            ScalarKeyframe(t_ms=231, v=0.88),
        ]
    }
    cleaned = normalize_mocap_expression_tracks(raw)
    assert "mouthPucker" in cleaned
    track = cleaned["mouthPucker"]
    max_jump = max(abs(track[i].v - track[i - 1].v) for i in range(1, len(track)))
    assert max_jump < 0.25, f"Expression jump still too sharp: {max_jump:.3f}"
    # Single-frame spike at t=66ms was suppressed by the 3-frame median
    assert track[2].v < 0.25

    # 2. Lost right hand for 500ms inside stroke triggers HAND_TRACKING_GAP warning
    clip = SignClip(
        version="1.0",
        sign_id="GAP_TEST",
        language="ASL",
        fps=30,
        duration_ms=1000,
        license="CC0-1.0",
        source="mocap_mediapipe",
        anchor_hand="right",
        stroke=SignStroke(start_ms=100, end_ms=900),
        bone_tracks={
            "rightUpperArm": [QuaternionKeyframe(t_ms=t, q=(0.0, 0.0, 0.0, 1.0)) for t in range(0, 1001, 100)],
            "rightHand": [
                QuaternionKeyframe(t_ms=100, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=200, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=750, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=900, q=(0.0, 0.0, 0.0, 1.0)),
            ],
        },
    )
    assert measure_max_hand_gap_ms(clip) == 550
    qc = validate_sign_clip(clip)
    assert any(i.code == "HAND_TRACKING_GAP" for i in qc.issues)


def test_x24_starter_manifest_aliases_are_unique_and_semantically_clean() -> None:
    from sign_dsl import PackManifest

    from motion_pipeline.synonym_enrichment import enrich_manifest_aliases

    manifest_path = WORKTREE_ROOT / "packs" / "asl-starter" / "manifest.json"
    enriched = enrich_manifest_aliases(
        PackManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    )
    owner: dict[str, str] = {}
    for entry in enriched.signs:
        for alias in entry.aliases:
            norm = alias.strip().lower()
            assert norm not in owner, (
                f"Duplicate alias '{norm}' owned by both {owner[norm]} and {entry.sign_id}"
            )
            owner[norm] = entry.sign_id

    by_id = {s.sign_id: set(s.aliases) for s in enriched.signs}
    assert "family" not in by_id["PEOPLE"]
    assert "small" not in by_id["DOWN"]
    assert "soap" not in by_id["BATH"]
    assert "since" not in by_id["AFTER"]
    assert "place" not in by_id["HOME"]
    assert "building" not in by_id["HOME"]


def test_retarget_v2_2bone_ik_preserves_shoulder_normalized_wrist_position() -> None:
    """Verify 2-bone IK eliminates downward wrist drop when human upperArm/sw < VRM upperArm/sw."""
    from motion_pipeline.recognition.fk_features import clip_to_fk_tensor

    # Human with shoulder width = 0.40 m, shorter upperArm/sw = 0.65 (typical MediaPipe ratio),
    # signing right wrist at chest level (-0.08 m below shoulders, 0.28 m forward, outside head clearance)
    frames = [
        PoseFrame(
            t_ms=t_ms,
            pose_joints={
                "leftShoulder": (0.20, 0.0, 0.0),
                "rightShoulder": (-0.20, 0.0, 0.0),
                "rightElbow": (-0.24, -0.24, 0.08),
                "rightWrist": (-0.08, -0.08, 0.28),
                "leftElbow": (0.24, -0.24, 0.05),
                "leftWrist": (0.22, -0.35, 0.08),
            },
            right_hand=_synthetic_hand_21(curl=0.2, side="right"),
        )
        for t_ms in (0, 100, 200)
    ]
    seq = PoseSequence(
        sign_id="CHEST_SIGN",
        language="ASL",
        fps=30,
        source="mocap_mediapipe",
        license="CC0-1.0",
        frames=frames,
    )
    clip = retarget_pose_sequence_to_vrm(seq, smooth=False)
    fk = clip_to_fk_tensor(clip)
    pos = fk.features[0, :, :3]
    mid_sh = 0.5 * (pos[1] + pos[4])
    sw = float(((pos[1] - pos[4]) ** 2).sum() ** 0.5)
    vrm_rel_wri = (pos[6] - mid_sh) / sw
    # Target human wrist relative to mid-shoulder normalized by sw=0.40: (-0.20, -0.20, +0.70)
    assert abs(float(vrm_rel_wri[0]) - (-0.20)) < 0.04
    assert abs(float(vrm_rel_wri[1]) - (-0.20)) < 0.04
    assert abs(float(vrm_rel_wri[2]) - 0.70) < 0.04


def test_retarget_v2_sagittal_mcp_ignores_lateral_splay() -> None:
    """Verify splayed straight fingers (V/5 handshape) produce near-zero MCP flexion."""
    from motion_pipeline.retarget_vrm import _solve_hand_fingers

    # Right hand: palm facing +Z, fingers along +Y, thumb at +X, pinky at -X.
    # Splay Index (+X) and Little (-X) laterally by ~25 deg while keeping all joints flat (z=0).
    pts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    # Thumb (indices 1..4)
    pts.extend([(0.04, 0.03, 0.0), (0.06, 0.06, 0.0), (0.07, 0.09, 0.0), (0.08, 0.11, 0.0)])
    # Index splayed +X (flat z=0)
    pts.extend([(0.025, 0.08, 0.0), (0.045, 0.12, 0.0), (0.060, 0.15, 0.0), (0.070, 0.17, 0.0)])
    # Middle straight
    pts.extend([(0.0, 0.085, 0.0), (0.0, 0.13, 0.0), (0.0, 0.16, 0.0), (0.0, 0.185, 0.0)])
    # Ring straight
    pts.extend([(-0.02, 0.08, 0.0), (-0.025, 0.12, 0.0), (-0.03, 0.15, 0.0), (-0.035, 0.17, 0.0)])
    # Little splayed -X (flat z=0)
    pts.extend([(-0.04, 0.075, 0.0), (-0.06, 0.11, 0.0), (-0.075, 0.135, 0.0), (-0.085, 0.155, 0.0)])

    quats = _solve_hand_fingers(pts, "right")
    # For flat splayed fingers, flexion component q.z must be ~0 (not fake +20 deg curl!)
    for finger in ("Index", "Middle", "Ring", "Little"):
        assert abs(quats[f"right{finger}Proximal"][2]) < 0.05


def test_retarget_v2_asymmetric_head_clearance_minimum_distance() -> None:
    """Verify exact asymmetric head-clearance leaves exterior points untouched and clears interior
    points by the minimum Euclidean distance."""
    import math

    from motion_pipeline.retarget_vrm import (
        _HEAD_CENTER_CANON,
        _HEAD_RX_M,
        _HEAD_RY_UP_M,
        _HEAD_RZ_FWD_M,
        _push_out_of_head_clearance,
    )

    cx, cy, cz = _HEAD_CENTER_CANON
    # Point 1 cm in front of the exact face surface (rz_fwd = 0.061 + 0.008 = 0.069) must not move
    p_out = (cx, cy, cz + _HEAD_RZ_FWD_M + 0.010)
    assert _push_out_of_head_clearance(p_out) == p_out

    # Point 1 cm inside the front face must move forward by ~1 cm (minimum distance), NOT 10 cm
    p_in_front = (cx, cy, cz + _HEAD_RZ_FWD_M - 0.010)
    p_fixed_front = _push_out_of_head_clearance(p_in_front)
    move_front = math.dist(p_in_front, p_fixed_front)
    assert 0.0095 <= move_front <= 0.0115
    assert p_fixed_front[2] >= cz + _HEAD_RZ_FWD_M

    # Point 1 cm inside the right side of the head (near the ear) must move sideways by ~1 cm
    p_in_side = (cx - (_HEAD_RX_M - 0.010), cy, cz)
    p_fixed_side = _push_out_of_head_clearance(p_in_side)
    move_side = math.dist(p_in_side, p_fixed_side)
    assert 0.0095 <= move_side <= 0.0115
    assert p_fixed_side[0] <= cx - _HEAD_RX_M

    # Point 1 cm inside the crown (+Y) must move upward by ~1 cm
    p_in_top = (cx, cy + _HEAD_RY_UP_M - 0.010, cz)
    p_fixed_top = _push_out_of_head_clearance(p_in_top)
    move_top = math.dist(p_in_top, p_fixed_top)
    assert 0.0095 <= move_top <= 0.0115
    assert p_fixed_top[1] >= cy + _HEAD_RY_UP_M


def test_evaluate_pack_markdown_pins_x17_after_revision() -> None:
    """Verify render_pack_report_markdown displays the pinned after_rev instead of HEAD."""
    from motion_pipeline.recognition.evaluate_pack import render_pack_report_markdown

    pack_report = {
        "pack_id": "asl-starter",
        "total_clips": 291,
        "in_vocab_clips": 249,
        "out_of_vocab_clips": 42,
        "overall": {
            "count": 249,
            "top1_acc": 0.50,
            "top5_acc": 0.75,
            "top1_ci95": [0.44, 0.56],
            "top5_ci95": [0.69, 0.80],
            "mean_target_conf": 0.42,
        },
        "by_source": {},
        "lowest_confidence_clips": [],
        "top_confusion_pairs": [],
    }
    x17_ablation = {
        "baseline_rev": "961d21a",
        "after_rev": "6b30e84",
        "paired_clips": 249,
        "before": {"top1_acc": 0.40, "top5_acc": 0.65, "mean_target_conf": 0.35},
        "after": {"top1_acc": 0.46, "top5_acc": 0.73, "mean_target_conf": 0.41},
        "delta": {
            "top1_pp": 6.0,
            "top5_pp": 8.0,
            "mean_target_conf": 0.06,
            "flipped_wrong_to_right": 20,
            "flipped_right_to_wrong": 5,
        },
        "top_gains": [],
        "top_drops": [],
    }
    md = render_pack_report_markdown(pack_report, x17_ablation=x17_ablation)
    assert "(`961d21a` vs `6b30e84`)" in md
    assert "(`961d21a` vs `HEAD`)" not in md


def test_starter_pack_clips_have_no_one_frame_wrist_jumps() -> None:
    """Guard against head-clearance side-flipping jumps (e.g. GIRAFFE 15.4 cm, FOOD 9.9 cm)
    across all generated mocap clips in packs/asl-starter, and verify FOOD/TOOTH stay at mouth
    height rather than being lifted onto the eyes."""
    import math

    from motion_pipeline.retarget_vrm import (
        _REALISTIC_LOWER_ARM_M,
        _REALISTIC_UPPER_ARM_M,
        _VRM_LOWER_ARM_M,
        _VRM_UPPER_ARM_M,
        TPOSE_LEFT_ARM,
        TPOSE_RIGHT_ARM,
        _quat_rotate_vec,
        _sample_held_quat,
        _vrm_hand_world_offsets,
        quat_mul,
    )

    clips_dir = Path(__file__).resolve().parents[3] / "packs" / "asl-starter" / "clips"
    assert clips_dir.is_dir()

    max_allowed_jump_m = 0.080
    offenders: list[str] = []
    per_sign_max: dict[str, float] = {}
    checked = 0

    for clip_path in sorted(clips_dir.glob("*.signclip.json")):
        clip = SignClip.model_validate_json(clip_path.read_text(encoding="utf-8"))
        if clip.source != "mocap_mediapipe":
            continue
        checked += 1
        sign_worst = 0.0
        for side in ("right", "left"):
            u_tr = clip.bone_tracks.get(f"{side}UpperArm")
            l_tr = clip.bone_tracks.get(f"{side}LowerArm")
            if not u_tr or not l_tr:
                continue
            rest = TPOSE_RIGHT_ARM if side == "right" else TPOSE_LEFT_ARM
            sh_x = -0.16 if side == "right" else 0.16
            prev_t: int | None = None
            prev_w: tuple[float, float, float] | None = None
            for kf in u_tr:
                q_l = _sample_held_quat(l_tr, kf.t_ms)
                q_lw = quat_mul(kf.q, q_l)
                ud = _quat_rotate_vec(kf.q, rest)
                ld = _quat_rotate_vec(q_lw, rest)
                w = (
                    sh_x + _VRM_UPPER_ARM_M * ud[0] + _VRM_LOWER_ARM_M * ld[0],
                    _VRM_UPPER_ARM_M * ud[1] + _VRM_LOWER_ARM_M * ld[1],
                    _VRM_UPPER_ARM_M * ud[2] + _VRM_LOWER_ARM_M * ld[2],
                )
                if prev_t is not None and prev_w is not None and 0 < (kf.t_ms - prev_t) <= 50:
                    step = math.dist(prev_w, w)
                    sign_worst = max(sign_worst, step)
                    if step > max_allowed_jump_m:
                        offenders.append(
                            f"{clip.sign_id} ({side} {prev_t}->{kf.t_ms}ms): {step * 100:.2f} cm"
                        )
                prev_t, prev_w = kf.t_ms, w
        per_sign_max[clip.sign_id] = sign_worst

    assert checked >= 249
    assert not offenders, "One-frame canonical wrist jumps > 8.0 cm:\n" + "\n".join(offenders)
    # Specifically verify the two signs that previously flipped sides stay smooth
    assert per_sign_max["GIRAFFE"] < 0.045, f"GIRAFFE jumped {per_sign_max['GIRAFFE'] * 100:.2f} cm"
    assert per_sign_max["FOOD"] < 0.030, f"FOOD jumped {per_sign_max['FOOD'] * 100:.2f} cm"

    # Verify FOOD and TOOTH stay at mouth/teeth height (well below eye height 0.188 m)
    for sid, side in (("FOOD", "left"), ("TOOTH", "right")):
        clip = SignClip.model_validate_json((clips_dir / f"{sid}.signclip.json").read_text("utf-8"))
        rest = TPOSE_RIGHT_ARM if side == "right" else TPOSE_LEFT_ARM
        sh_x = -0.16 if side == "right" else 0.16
        u_tr = clip.bone_tracks[f"{side}UpperArm"]
        l_tr = clip.bone_tracks[f"{side}LowerArm"]
        h_tr = clip.bone_tracks.get(f"{side}Hand")
        tip_ys: list[float] = []
        for kf in u_tr:
            q_lw = quat_mul(kf.q, _sample_held_quat(l_tr, kf.t_ms))
            q_hw = quat_mul(q_lw, _sample_held_quat(h_tr, kf.t_ms))
            fq = {
                k: _sample_held_quat(v, kf.t_ms)
                for k, v in clip.bone_tracks.items()
                if k.startswith(side) and "Arm" not in k and "Hand" not in k
            }
            offs = _vrm_hand_world_offsets(side, q_hw, fq)
            ud = _quat_rotate_vec(kf.q, rest)
            ld = _quat_rotate_vec(q_lw, rest)
            wr_y = _REALISTIC_UPPER_ARM_M * ud[1] + _REALISTIC_LOWER_ARM_M * ld[1]
            tip_ys.append(wr_y + offs[8][1])
        tip_ys.sort()
        median_tip_y = tip_ys[len(tip_ys) // 2]
        assert median_tip_y < 0.165, (
            f"{sid} median index fingertip height {median_tip_y:.3f} m lifted near eye level (0.188 m)"
        )


