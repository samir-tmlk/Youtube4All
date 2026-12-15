"""Tests for biomechanical QC and ASL starter pack generation."""

from __future__ import annotations

from pathlib import Path

from sign_dsl import QuaternionKeyframe, SignClip

from motion_pipeline.biomechanical_qc import validate_sign_clip
from motion_pipeline.starter_pack_generator import generate_asl_starter_pack


def test_starter_pack_generation_passes_biomechanical_qc(tmp_path: Path) -> None:
    manifest = generate_asl_starter_pack(tmp_path)
    assert manifest.pack_id == "asl-starter"
    assert len(manifest.signs) >= 30
    assert (tmp_path / "manifest.json").is_file()

    for entry in manifest.signs:
        clip_path = tmp_path / entry.clip_path
        assert clip_path.is_file()
        clip = SignClip.model_validate_json(clip_path.read_text(encoding="utf-8"))
        report = validate_sign_clip(clip)
        assert report.passed, f"{entry.sign_id} failed QC: {report.issues}"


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
