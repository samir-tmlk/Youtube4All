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


def _synthetic_hand_21(curl: float = 0.0) -> list[tuple[float, float, float]]:
    """Build a synthetic 21-point hand skeleton with controllable finger bend."""
    pts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]  # 0: wrist
    for finger_idx in range(5):
        x = (finger_idx - 2) * 0.02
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
        right_hand=_synthetic_hand_21(curl=0.8),
        left_hand=_synthetic_hand_21(curl=0.8),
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
