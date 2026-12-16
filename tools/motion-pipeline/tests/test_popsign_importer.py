"""Tests for the CC-BY-4.0 PopSign ASL / GISLR .parquet importer."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from motion_pipeline.biomechanical_qc import validate_sign_clip
from motion_pipeline.importers.fetch_popsign import select_stratified_paths
from motion_pipeline.importers.popsign_parquet import (
    PopSignRow,
    build_popsign_pack,
    rows_to_pose_sequence,
    select_best_sequence_for_sign,
)
from motion_pipeline.retarget_vrm import (
    MP_LEFT_ELBOW,
    MP_LEFT_SHOULDER,
    MP_LEFT_WRIST,
    MP_NOSE,
    MP_RIGHT_ELBOW,
    MP_RIGHT_SHOULDER,
    MP_RIGHT_WRIST,
    retarget_pose_sequence_to_vrm,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
SIGN_CLIP_SCHEMA = json.loads(
    (WORKTREE_ROOT / "packages" / "sign-dsl" / "schema" / "sign_clip.schema.json").read_text(
        encoding="utf-8"
    )
)
PACK_MANIFEST_SCHEMA = json.loads(
    (WORKTREE_ROOT / "packages" / "sign-dsl" / "schema" / "pack_manifest.schema.json").read_text(
        encoding="utf-8"
    )
)


def _make_synthetic_popsign_rows(
    *,
    num_frames: int = 20,
    drop_middle_pose_frame: bool = False,
    include_hands: bool = True,
    jitter: float = 0.0,
) -> list[PopSignRow]:
    rows: list[PopSignRow] = []
    for f in range(num_frames):
        lift = 0.008 * f
        j = jitter if (f % 2 == 1) else 0.0

        # Pose landmarks in MediaPipe image coords (Y-down, X left->right)
        if not (drop_middle_pose_frame and f == num_frames // 2):
            pose_pts = {
                MP_NOSE: (0.50, 0.25, -0.10),
                MP_LEFT_SHOULDER: (0.62, 0.42, 0.0),
                MP_RIGHT_SHOULDER: (0.38, 0.42, 0.0),
                MP_LEFT_ELBOW: (0.68, 0.56, -0.04),
                MP_RIGHT_ELBOW: (0.30, 0.54 - lift * 0.5, -0.08),
                MP_LEFT_WRIST: (0.65, 0.68, -0.06),
                MP_RIGHT_WRIST: (0.34 + j, 0.46 - lift, -0.18),
            }
            for idx, (x, y, z) in pose_pts.items():
                rows.append(PopSignRow(frame=f, landmark_type="pose", landmark_index=idx, x=x, y=y, z=z))

        if include_hands:
            # 21 right-hand landmarks in MediaPipe image coords
            rows.append(PopSignRow(frame=f, landmark_type="right_hand", landmark_index=0, x=0.34, y=0.46 - lift, z=-0.18))
            for finger in range(5):
                fx = 0.31 + finger * 0.015
                base_idx = 1 + finger * 4
                for step in range(4):
                    rows.append(
                        PopSignRow(
                            frame=f,
                            landmark_type="right_hand",
                            landmark_index=base_idx + step,
                            x=fx,
                            y=0.44 - lift - step * 0.02,
                            z=-0.19 - step * 0.005,
                        )
                    )
    return rows


def test_popsign_rows_retarget_passes_qc_and_schema() -> None:
    rows = _make_synthetic_popsign_rows(num_frames=20, drop_middle_pose_frame=True, include_hands=True)
    seq, qscore = rows_to_pose_sequence(rows, sign_id="WATER", fps=30)

    # Single-frame pose dropout must be smoothly interpolated back to 100% completeness
    assert qscore.pose_completeness == 1.0
    assert qscore.hand_completeness == 1.0
    assert seq.license == "CC-BY-4.0"
    assert seq.anchor_hand == "right"

    clip = retarget_pose_sequence_to_vrm(seq)
    qc = validate_sign_clip(clip)
    assert qc.passed, f"PopSign retargeted clip failed QC: {qc.issues}"
    assert "rightUpperArm" in clip.bone_tracks
    assert "rightIndexProximal" in clip.bone_tracks

    jsonschema.validate(instance=clip.model_dump(mode="json"), schema=SIGN_CLIP_SCHEMA)


def test_popsign_candidate_selection_prefers_clean_clip() -> None:
    clean_rows = _make_synthetic_popsign_rows(num_frames=24, include_hands=True, jitter=0.0)
    noisy_rows = _make_synthetic_popsign_rows(num_frames=24, include_hands=False, jitter=0.25)

    cand_clean = rows_to_pose_sequence(clean_rows, sign_id="HELLO")
    cand_noisy = rows_to_pose_sequence(noisy_rows, sign_id="HELLO")

    best_seq, best_score = select_best_sequence_for_sign([cand_noisy, cand_clean])
    assert best_score.hand_completeness == 1.0
    assert best_score.overall_score > cand_noisy[1].overall_score
    assert best_seq.frames[0].right_hand is not None


def test_build_popsign_pack_emits_manifest_and_attribution(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_root = tmp_path / "gislr"
    lm_dir = dataset_root / "train_landmark_files" / "101"
    lm_dir.mkdir(parents=True)
    p1 = lm_dir / "1.parquet"
    p2 = lm_dir / "2.parquet"
    p1.write_bytes(b"placeholder")
    p2.write_bytes(b"placeholder")

    train_csv = dataset_root / "train.csv"
    train_csv.write_text(
        "path,participant_id,sequence_id,sign\n"
        "train_landmark_files/101/1.parquet,101,1,water\n"
        "train_landmark_files/101/2.parquet,101,2,hello\n",
        encoding="utf-8",
    )

    # Stub parquet reader so test runs fast without requiring pyarrow in base dev env
    monkeypatch.setattr(
        "motion_pipeline.importers.popsign_parquet.read_popsign_parquet_rows",
        lambda _path: _make_synthetic_popsign_rows(num_frames=18, include_hands=True),
    )

    out_dir = tmp_path / "packs" / "asl-popsign-demo"
    manifest = build_popsign_pack(
        dataset_root=dataset_root,
        train_csv_path=train_csv,
        output_pack_dir=out_dir,
        pack_id="asl-popsign-demo",
    )

    assert len(manifest.signs) == 2
    assert {s.sign_id for s in manifest.signs} == {"HELLO", "WATER"}
    assert (out_dir / "ATTRIBUTION.md").is_file()
    assert "CC BY 4.0" in (out_dir / "ATTRIBUTION.md").read_text(encoding="utf-8")

    manifest_json = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest_json, schema=PACK_MANIFEST_SCHEMA)


def test_select_stratified_paths_prefers_distinct_participants(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    csv_path.write_text(
        "path,participant_id,sequence_id,sign\n"
        "p/1.parquet,10,1,hello\n"
        "p/2.parquet,10,2,hello\n"
        "p/3.parquet,20,3,hello\n"
        "p/4.parquet,30,4,hello\n"
        "p/5.parquet,10,5,water\n",
        encoding="utf-8",
    )
    plan = select_stratified_paths(csv_path, samples_per_sign=3)
    assert set(plan["hello"]) == {"p/1.parquet", "p/3.parquet", "p/4.parquet"}
    assert plan["water"] == ["p/5.parquet"]


def test_real_pyarrow_parquet_roundtrip_into_vrm_clip(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from motion_pipeline.importers.popsign_parquet import read_popsign_parquet_rows

    rows = _make_synthetic_popsign_rows(num_frames=18, include_hands=True)
    table = pa.table(
        {
            "frame": [r.frame for r in rows],
            "row_id": [f"{r.frame}-{r.landmark_type}-{r.landmark_index}" for r in rows],
            "type": [r.landmark_type for r in rows],
            "landmark_index": [r.landmark_index for r in rows],
            "x": [r.x for r in rows],
            "y": [r.y for r in rows],
            "z": [r.z for r in rows],
        }
    )
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(table, pq_path)

    loaded_rows = read_popsign_parquet_rows(pq_path)
    assert len(loaded_rows) == len(rows)
    seq, _ = rows_to_pose_sequence(loaded_rows, sign_id="DRINK")
    clip = retarget_pose_sequence_to_vrm(seq)
    assert validate_sign_clip(clip).passed
    jsonschema.validate(instance=clip.model_dump(mode="json", exclude_none=True), schema=SIGN_CLIP_SCHEMA)
