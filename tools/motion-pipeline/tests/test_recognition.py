"""Unit tests for VRM 1.0 FK feature extraction, signer-disjoint splits, augmentations,
compact skeleton recognizer training/ONNX round-trip, and pack QC evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sign_dsl import QuaternionKeyframe, SignClip, SignStroke

np = pytest.importorskip("numpy")

from motion_pipeline.biomechanical_qc import load_canonical_conventions
from motion_pipeline.recognition.dataset import (
    FkSampleRecord,
    SkeletonAugmentConfig,
    apply_temporal_cutmix_numpy,
    augment_fk_sample,
    split_by_participant,
)
from motion_pipeline.recognition.fk_features import (
    JOINT_NAMES,
    NUM_CHANNELS,
    NUM_FRAMES,
    NUM_JOINTS,
    clip_to_fk_tensor,
    load_clip_to_fk_tensor,
)
from motion_pipeline.recognition.prepare_gislr_fk import (
    normalize_gislr_sign_id,
    select_gislr_rows,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
STARTER_CLIPS_DIR = WORKTREE_ROOT / "packs" / "asl-starter" / "clips"


def _scale_clip_duration(clip: SignClip, factor: float) -> SignClip:
    """Uniformly scale all timestamps, duration_ms, and stroke bounds by `factor`."""
    scaled_tracks = {
        bone: [
            QuaternionKeyframe(t_ms=round(kf.t_ms * factor), q=kf.q)
            for kf in frames
        ]
        for bone, frames in clip.bone_tracks.items()
    }
    scaled_stroke = None
    if clip.stroke is not None:
        scaled_stroke = SignStroke(
            start_ms=round(clip.stroke.start_ms * factor),
            end_ms=round(clip.stroke.end_ms * factor),
        )
    return clip.model_copy(
        update={
            "duration_ms": round(clip.duration_ms * factor),
            "stroke": scaled_stroke,
            "bone_tracks": scaled_tracks,
        }
    )


def test_fk_features_shape_finite_and_displacement_on_starter_clips() -> None:
    assert len(JOINT_NAMES) == NUM_JOINTS == 49

    for sign_id in ("HELLO", "WATER"):
        clip_path = STARTER_CLIPS_DIR / f"{sign_id}.signclip.json"
        assert clip_path.is_file(), f"Missing starter clip: {clip_path}"

        fk = load_clip_to_fk_tensor(clip_path)
        assert fk.features.shape == (NUM_FRAMES, NUM_JOINTS, NUM_CHANNELS)
        assert fk.features.dtype == np.float32
        assert fk.hand_mask.shape == (NUM_FRAMES, 2)
        assert fk.hand_mask.dtype == np.float32
        assert np.isfinite(fk.features).all()
        assert np.isfinite(fk.hand_mask).all()

        # Right hand should be tracked and exhibit non-zero 3D motion across the stroke
        assert float(fk.hand_mask[:, 0].mean()) > 0.5
        rhand_pos = fk.features[:, 7:28, :3]
        displacement = float(np.linalg.norm(rhand_pos.max(axis=0) - rhand_pos.min(axis=0)))
        assert displacement > 0.15, f"Expected non-zero hand displacement for {sign_id}, got {displacement}"


def test_fk_features_temporal_duration_invariance() -> None:
    clip = SignClip.model_validate(
        json.loads((STARTER_CLIPS_DIR / "HELLO.signclip.json").read_text(encoding="utf-8"))
    )
    scaled_clip = _scale_clip_duration(clip, factor=2.0)

    fk_orig = clip_to_fk_tensor(clip)
    fk_scaled = clip_to_fk_tensor(scaled_clip)

    assert fk_orig.features.shape == fk_scaled.features.shape == (64, 49, 6)
    max_diff = float(np.max(np.abs(fk_orig.features - fk_scaled.features)))
    assert max_diff < 1e-3, f"Expected temporal-duration invariance, got max_diff={max_diff}"


def test_fk_matches_canonical_tpose_and_thumb_geometry() -> None:
    """Verify rest-pose shoulder width normalization and canonical right/left thumb directions."""
    conv = load_canonical_conventions()
    # Identity T-pose clip
    tpose_clip = SignClip(
        version="1.0",
        sign_id="TPOSE",
        language="ASL",
        fps=30,
        duration_ms=500,
        license="CC-BY-4.0",
        source="procedural",
        bone_tracks={
            "rightUpperArm": [
                QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=500, q=(0.0, 0.0, 0.0, 1.0)),
            ],
            "rightHand": [
                QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=500, q=(0.0, 0.0, 0.0, 1.0)),
            ],
            "leftHand": [
                QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=500, q=(0.0, 0.0, 0.0, 1.0)),
            ],
        },
    )
    fk = clip_to_fk_tensor(tpose_clip, conventions=conv, use_rest_pose=False)
    pos0 = fk.features[0, :, :3]

    # Shoulder width in normalized coordinates must equal 1.0
    left_sh = pos0[1]
    right_sh = pos0[4]
    assert np.isclose(np.linalg.norm(left_sh - right_sh), 1.0, atol=1e-5)

    # Right thumb direction from base (index 8) to metacarpal end (index 9) matches handGeometry.ts
    r_thumb_dir = pos0[9] - pos0[8]
    r_thumb_dir = r_thumb_dir / np.linalg.norm(r_thumb_dir)
    expected_r = np.array([-0.6, -0.15, 0.78], dtype=np.float32)
    expected_r = expected_r / np.linalg.norm(expected_r)
    assert np.allclose(r_thumb_dir, expected_r, atol=1e-5)

    # Left thumb direction is X-mirrored: (0.6, -0.15, 0.78)
    l_thumb_dir = pos0[30] - pos0[29]
    l_thumb_dir = l_thumb_dir / np.linalg.norm(l_thumb_dir)
    expected_l = np.array([0.6, -0.15, 0.78], dtype=np.float32)
    expected_l = expected_l / np.linalg.norm(expected_l)
    assert np.allclose(l_thumb_dir, expected_l, atol=1e-5)

    # Zero velocity on static clip
    assert float(np.max(np.abs(fk.features[:, :, 3:]))) < 1e-6


def test_fk_omitted_idle_arm_uses_relaxed_rest_pose() -> None:
    """Verify omitted arm tracks fall back to the extension REST_POSE (lowered arms, not T-pose)."""
    conv = load_canonical_conventions()
    one_handed_clip = SignClip(
        version="1.0",
        sign_id="ONE_HAND",
        language="ASL",
        fps=30,
        duration_ms=500,
        license="CC-BY-4.0",
        source="procedural",
        bone_tracks={
            "rightUpperArm": [
                QuaternionKeyframe(t_ms=0, q=(0.0, 0.0, 0.0, 1.0)),
                QuaternionKeyframe(t_ms=500, q=(0.0, 0.0, 0.0, 1.0)),
            ],
        },
    )
    fk = clip_to_fk_tensor(one_handed_clip, conventions=conv)
    pos0 = fk.features[0, :, :3]
    left_sh = pos0[1]
    left_wrist = pos0[3]
    # Omitted left arm must hang well below the left shoulder (relaxed at torso side)
    assert float(left_wrist[1] - left_sh[1]) < -1.0
    assert float(abs(left_wrist[0] - left_sh[0])) < 0.8


def test_signer_disjoint_split_and_stratified_selection(tmp_path: Path) -> None:
    samples: list[FkSampleRecord] = []
    for pid in range(1, 22):  # 21 distinct GISLR-like participants
        for seq_idx in range(3):
            samples.append(
                FkSampleRecord(
                    sign_id="HELLO" if seq_idx % 2 == 0 else "WATER",
                    label_idx=seq_idx % 2,
                    participant_id=str(pid),
                    sequence_id=f"{pid}_{seq_idx}",
                    tensor_path=f"tensors/{pid}/{pid}_{seq_idx}.npz",
                )
            )

    split = split_by_participant(samples, val_signers=2, test_signers=2, seed=42)
    assert len(split.train_participants) == 17
    assert len(split.val_participants) == 2
    assert len(split.test_participants) == 2

    train_p = {s.participant_id for s in split.train}
    val_p = {s.participant_id for s in split.val}
    test_p = {s.participant_id for s in split.test}
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
    assert len(split.train) + len(split.val) + len(split.test) == len(samples)

    # Verify stratified round-robin selection with max_per_sign
    for pid in ("10", "20", "30"):
        pdir = tmp_path / "train_landmark_files" / pid
        pdir.mkdir(parents=True)
        for k in range(3):
            (pdir / f"{k}.parquet").write_bytes(b"x")
    csv_path = tmp_path / "train.csv"
    lines = ["path,participant_id,sequence_id,sign"]
    for pid in ("10", "20", "30"):
        for k in range(3):
            lines.append(f"train_landmark_files/{pid}/{k}.parquet,{pid},{pid}_{k},thankyou")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    selected = select_gislr_rows(csv_path, dataset_root=tmp_path, max_per_sign=3)
    assert len(selected) == 3
    assert {r.participant_id for r in selected} == {"10", "20", "30"}
    assert all(r.sign_id == "THANK_YOU" for r in selected)
    assert normalize_gislr_sign_id("thankyou") == "THANK_YOU"


def test_skeleton_augmentations_and_temporal_cutmix() -> None:
    fk = load_clip_to_fk_tensor(STARTER_CLIPS_DIR / "HELLO.signclip.json")
    rng = np.random.default_rng(123)

    cfg = SkeletonAugmentConfig(span_mask_prob=0.0)
    aug_f, aug_m = augment_fk_sample(fk.features, fk.hand_mask, rng, cfg)
    assert aug_f.shape == (64, 49, 6)
    assert aug_m.shape == (64, 2)
    assert aug_f.dtype == np.float32
    assert np.isfinite(aug_f).all()
    assert not np.allclose(aug_f, fk.features)
    # Velocity must stay physically consistent with augmented positions
    assert np.allclose(aug_f[1:, :, 3:], aug_f[1:, :, :3] - aug_f[:-1, :, :3], atol=1e-5)

    # Verify right-hand stays on negative-X side (no chirality mirroring)
    assert float(aug_f[:, 4, 0].mean()) < 0.0  # rightShoulder X < 0

    # Temporal CutMix batch check
    batch_x = np.stack([fk.features, aug_f], axis=0)
    batch_m = np.stack([fk.hand_mask, aug_m], axis=0)
    batch_y = np.array([0, 3], dtype=np.int64)
    mx, mm, my = apply_temporal_cutmix_numpy(
        batch_x, batch_m, batch_y, num_classes=10, rng=rng, alpha=0.4
    )
    assert mx.shape == (2, 64, 49, 6)
    assert mm.shape == (2, 64, 2)
    assert my.shape == (2, 10)
    assert np.allclose(my.sum(axis=-1), 1.0, atol=1e-5)


def test_recognizer_forward_backward_and_onnx_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")

    from motion_pipeline.recognition.model import (
        RecognizerConfig,
        SignSkeletonTransformer,
        count_parameters,
        export_recognizer_to_onnx,
    )
    from motion_pipeline.recognition.onnx_infer import OnnxSignRecognizer

    cfg = RecognizerConfig(num_classes=250)
    model = SignSkeletonTransformer(cfg)
    n_params = count_parameters(model)
    assert 1_000_000 <= n_params <= 3_500_000, f"Unexpected parameter count: {n_params}"

    # 1-batch synthetic forward + backward pass
    x = torch.randn(4, NUM_FRAMES, NUM_JOINTS, NUM_CHANNELS, dtype=torch.float32)
    m = torch.ones(4, NUM_FRAMES, 2, dtype=torch.float32)
    y = torch.tensor([0, 12, 42, 249], dtype=torch.long)

    logits = model(x, m)
    assert logits.shape == (4, 250)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.parameters())

    # ONNX export + onnxruntime parity round-trip
    onnx_path = tmp_path / "sign_recognizer_test.onnx"
    labels_path = tmp_path / "sign_recognizer_labels.json"
    export_recognizer_to_onnx(model, onnx_path)
    assert onnx_path.is_file()
    assert onnx_path.stat().st_size < 15 * 1024 * 1024  # < 15 MB budget

    labels = [f"SIGN_{i}" for i in range(250)]
    labels[0] = "HELLO"
    labels_path.write_text(json.dumps({"labels": labels}), encoding="utf-8")

    model.eval()
    with torch.no_grad():
        pt_out = model(x[:1], m[:1]).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"features": x[:1].numpy(), "hand_mask": m[:1].numpy()})[0]
    assert np.allclose(pt_out, ort_out, atol=1e-4)

    # End-to-end clip inference through OnnxSignRecognizer
    rec = OnnxSignRecognizer(onnx_path, labels_path)
    pred = rec.predict_clip_file(STARTER_CLIPS_DIR / "HELLO.signclip.json", top_k=5)
    assert len(pred.topk) == 5
    assert 0.0 <= pred.top1_confidence <= 1.0
    assert np.isclose(float(pred.probabilities.sum()), 1.0, atol=1e-4)


def test_evaluate_pack_and_markdown_report_generation(tmp_path: Path) -> None:
    """Verify Phase 4 pack QC aggregation, source breakdown, and Markdown rendering."""
    from motion_pipeline.recognition.evaluate_pack import (
        evaluate_pack,
        render_pack_report_markdown,
    )
    from motion_pipeline.recognition.onnx_infer import SignPrediction

    class _StubRecognizer:
        def __init__(self) -> None:
            self.labels = ["HELLO", "WATER", "WORK"]
            self.label_to_idx = {lbl: idx for idx, lbl in enumerate(self.labels)}
            self.metadata = {
                "metrics": {
                    "test_top1": 0.81,
                    "test_top5": 0.95,
                    "onnx_size_mb": 8.2,
                    "onnx_cpu_latency_ms": 2.1,
                }
            }

        def predict_clip(self, clip: SignClip, *, top_k: int = 5) -> SignPrediction:
            # Predict HELLO and WATER accurately, misclassify WORK -> HELLO
            probs = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            if clip.sign_id == "HELLO":
                probs = np.array([0.90, 0.06, 0.04], dtype=np.float32)
            elif clip.sign_id == "WATER":
                probs = np.array([0.08, 0.85, 0.07], dtype=np.float32)
            else:
                probs = np.array([0.65, 0.25, 0.10], dtype=np.float32)
            order = np.argsort(-probs)[: min(top_k, len(self.labels))]
            topk = tuple((self.labels[int(i)], float(probs[int(i)])) for i in order)
            return SignPrediction(
                top1_label=topk[0][0],
                top1_confidence=topk[0][1],
                topk=topk,
                probabilities=probs,
            )

    mini_pack = tmp_path / "mini-pack"
    clips_dir = mini_pack / "clips"
    clips_dir.mkdir(parents=True)
    for sid in ("HELLO", "WATER", "WORK"):
        src = STARTER_CLIPS_DIR / f"{sid}.signclip.json"
        (clips_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    stub = _StubRecognizer()
    report = evaluate_pack(mini_pack, stub)  # type: ignore[arg-type]
    assert report["total_clips"] == 3
    assert report["in_vocab_clips"] == 3
    assert report["overall"]["top1_acc"] == pytest.approx(2 / 3, abs=1e-3)
    assert report["overall"]["top5_acc"] == 1.0
    assert "mocap_mediapipe" in report["by_source"]
    assert "procedural" in report["by_source"]
    assert report["top_confusion_pairs"][0]["true_sign"] == "WORK"
    assert report["top_confusion_pairs"][0]["predicted_sign"] == "HELLO"

    md = render_pack_report_markdown(report, recognizer_meta=stub.metadata)
    assert "Sign Recognition Evaluation Report" in md
    assert "mocap_mediapipe" in md
    assert "procedural" in md
    assert "WORK" in md

    # Zero unseen-signer test metrics and empty X-17 ablations must not be rendered
    md_no_test = render_pack_report_markdown(
        report,
        x17_ablation={"paired_clips": 0, "baseline_rev": "961d21a"},
        recognizer_meta={
            "metrics": {
                "test_top1": 0.0,
                "test_top5": 0.0,
                "best_val_top1": 0.7298,
                "best_val_top5": 0.9207,
            }
        },
    )
    assert "Unseen-Signer Test Top-1" not in md_no_test
    assert "72.98%" in md_no_test
    assert "X-17" not in md_no_test

    from motion_pipeline.recognition.evaluate_pack import _default_repo_root

    assert (_default_repo_root() / "packs" / "asl-starter" / "manifest.json").is_file()
