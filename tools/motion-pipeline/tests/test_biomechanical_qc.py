"""Tests for biomechanical QC and ASL starter pack generation."""

from __future__ import annotations

from pathlib import Path

from sign_dsl import QuaternionKeyframe, SignClip

from motion_pipeline.biomechanical_qc import _rotate_vec_by_quat, validate_sign_clip
from motion_pipeline.starter_pack_generator import generate_asl_starter_pack


def _quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _right_hand_world_pos_vrm1(
    q_upper: tuple[float, float, float, float],
    q_lower: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Canonical VRM 1.0 FK matching Track A kinematics.ts (model faces +Z, right arm along -X)."""
    shoulder = (-0.16, 1.41, 0.0)
    upper_vec = _rotate_vec_by_quat((-0.27, 0.0, 0.0), q_upper)
    elbow = (shoulder[0] + upper_vec[0], shoulder[1] + upper_vec[1], shoulder[2] + upper_vec[2])
    q_world_lower = _quat_mul(q_upper, q_lower)
    lower_vec = _rotate_vec_by_quat((-0.24, 0.0, 0.0), q_world_lower)
    return (elbow[0] + lower_vec[0], elbow[1] + lower_vec[1], elbow[2] + lower_vec[2])


def test_starter_pack_generation_passes_biomechanical_qc(tmp_path: Path) -> None:
    manifest = generate_asl_starter_pack(tmp_path)
    assert manifest.pack_id == "asl-starter"
    assert len(manifest.signs) >= 64
    assert (tmp_path / "manifest.json").is_file()

    for entry in manifest.signs:
        clip_path = tmp_path / entry.clip_path
        assert clip_path.is_file()
        clip = SignClip.model_validate_json(clip_path.read_text(encoding="utf-8"))
        report = validate_sign_clip(clip)
        assert report.passed, f"{entry.sign_id} failed QC: {report.issues}"

        # VRM 1.0 axis tripwire: rest pose (t=0) must hang down at the side, NEVER above the head
        if "rightUpperArm" in clip.bone_tracks and "rightLowerArm" in clip.bone_tracks:
            rest_pos = _right_hand_world_pos_vrm1(
                clip.bone_tracks["rightUpperArm"][0].q,
                clip.bone_tracks["rightLowerArm"][0].q,
            )
            assert rest_pos[1] < 1.15, f"{entry.sign_id} rest hand too high in VRM 1.0: y={rest_pos[1]:.2f}m"

    # Verify HELLO mid-pose raises right hand in front of the avatar (+Z) at signing height
    hello = SignClip.model_validate_json((tmp_path / "clips" / "HELLO.signclip.json").read_text(encoding="utf-8"))
    hello_mid = _right_hand_world_pos_vrm1(
        hello.bone_tracks["rightUpperArm"][1].q,
        hello.bone_tracks["rightLowerArm"][1].q,
    )
    assert 1.25 <= hello_mid[1] <= 1.85, f"HELLO mid hand y={hello_mid[1]:.2f}m out of range"
    assert hello_mid[2] > 0.05, f"HELLO mid hand should be in front (+Z), got z={hello_mid[2]:.2f}m"

    # Verify right finger flexion uses positive local Z in VRM 1.0
    yes_clip = SignClip.model_validate_json((tmp_path / "clips" / "YES.signclip.json").read_text(encoding="utf-8"))
    assert yes_clip.bone_tracks["rightIndexProximal"][1].q[2] > 0.2
    assert yes_clip.stroke is not None
    assert 0 < yes_clip.stroke.start_ms < yes_clip.stroke.end_ms <= yes_clip.duration_ms


def test_qc_rejects_unknown_bone_and_non_unit_quaternion() -> None:
    bad_clip = SignClip(
        version="1.0",
        sign_id="BAD_TEST",
        language="ASL",
        fps=30,
        duration_ms=500,
        license="CC0-1.0",
        bone_tracks={
            "notARealVrmBone": [
                QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=250, q=(0.5, 0.5, 0.5, 0.9)),  # non-unit
            ]
        },
    )
    report = validate_sign_clip(bad_clip)
    assert not report.passed
    codes = {issue.code for issue in report.issues}
    assert "UNKNOWN_VRM_BONE" in codes
    assert "NON_UNIT_QUATERNION" in codes
