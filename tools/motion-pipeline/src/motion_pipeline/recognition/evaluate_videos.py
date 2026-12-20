"""Standalone post-training evaluator for rendered avatar/human videos & held-out human test caches.

Processes `.mp4`/`.webm`/`.mov` videos through the EXACT same extraction settings used during
human ASL Citizen training (`max_width=320`, `frame_stride=2`, `output_face_blendshapes=False`,
active-hand `+-2` frame trimming, and 64-frame resampling) so rendered Three.js avatar videos
are evaluated with zero preprocessing skew relative to human videos.

Also supports evaluating a completely separate held-out packed human test cache (e.g., official
`ASL_Citizen/splits/test.csv` signers that were never read by `train.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from motion_pipeline.extract_pose import ReusableHolisticExtractor
from motion_pipeline.recognition.evaluate_pack import wilson_ci95
from motion_pipeline.recognition.fk_features import pose_sequence_to_canonical_tensor
from motion_pipeline.recognition.onnx_infer import OnnxSignRecognizer
from motion_pipeline.recognition.prepare_asl_citizen_human import canonicalize_asl_citizen_sign_id


def evaluate_video_directory(
    *,
    video_dir: Path,
    recognizer: OnnxSignRecognizer,
    holistic_model_path: Path,
    max_width: int = 320,
    frame_stride: int = 2,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate a directory of rendered avatar or human sign videos named `<SIGN_ID>.mp4`."""
    video_paths = sorted(
        p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".webm", ".mov")
    )
    top1_hits = 0
    top5_hits = 0
    in_vocab = 0
    conf_sum = 0.0
    skipped = 0
    records: list[dict[str, Any]] = []

    with ReusableHolisticExtractor(
        holistic_model_path,
        max_width=max_width,
        hand_backend="mediapipe",
        output_face_blendshapes=False,
    ) as extractor:
        for vp in video_paths:
            canon = canonicalize_asl_citizen_sign_id(vp.stem)
            if canon not in recognizer.label_to_idx:
                continue
            try:
                seq = extractor.extract(
                    vp,
                    sign_id=canon,
                    language="ASL",
                    license_id="EVAL-LOCAL",
                    frame_stride=frame_stride,
                )
                fk = pose_sequence_to_canonical_tensor(seq)
                pred = recognizer.predict_fk(fk, top_k=top_k)
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                records.append({"video": vp.name, "sign_id": canon, "error": str(exc)})
                continue

            target_idx = recognizer.label_to_idx[canon]
            target_conf = float(pred.probabilities[target_idx])
            hit1 = pred.top1_label == canon
            hit5 = any(lbl == canon for lbl, _ in pred.topk)

            in_vocab += 1
            top1_hits += int(hit1)
            top5_hits += int(hit5)
            conf_sum += target_conf
            records.append(
                {
                    "video": vp.name,
                    "sign_id": canon,
                    "top1_pred": pred.top1_label,
                    "top1_conf": round(pred.top1_confidence, 4),
                    "target_conf": round(target_conf, 4),
                    "top1_hit": hit1,
                    "top5_hit": hit5,
                }
            )

    denom = max(1, in_vocab)
    return {
        "input_modality": f"rendered_video_mediapipe_{max_width}w_stride{frame_stride}",
        "preprocessing": {
            "max_width": max_width,
            "frame_stride": frame_stride,
            "trimming_policy": "active_hand_window_plus_minus_2_frames_then_resample_64",
            "gloss_merging_policy": "strip_trailing_variant_digits_2731_glosses_to_2301_classes",
        },
        "total_videos_found": len(video_paths),
        "in_vocab_evaluated": in_vocab,
        "skipped": skipped,
        "top1_acc": round(top1_hits / denom, 4),
        "top1_ci95": list(wilson_ci95(top1_hits, in_vocab)),
        "top5_acc": round(top5_hits / denom, 4),
        "top5_ci95": list(wilson_ci95(top5_hits, in_vocab)),
        "mean_target_conf": round(conf_sum / denom, 4),
        "records": records,
    }


def evaluate_heldout_human_cache(
    *,
    cache_dir: Path,
    recognizer: OnnxSignRecognizer,
    participants: set[str] | None = None,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate an ONNX recognizer on a separate held-out packed human cache (never read by train.py)."""
    index_data = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    feats_all = np.load(cache_dir / "packed_features.npy")
    masks_all = np.load(cache_dir / "packed_masks.npy")

    selected = [
        item
        for item in index_data["samples"]
        if (participants is None or str(item["participant_id"]) in participants)
        and str(item["sign_id"]) in recognizer.label_to_idx
        and item.get("packed_idx") is not None
    ]
    if not selected:
        raise ValueError(f"No overlapping held-out samples found in {cache_dir}")

    p_idxs = np.asarray([int(item["packed_idx"]) for item in selected], dtype=np.int64)
    y_true = np.asarray([recognizer.label_to_idx[str(item["sign_id"])] for item in selected], dtype=np.int64)

    top1_hits = 0
    top5_hits = 0
    conf_sum = 0.0
    n = len(selected)

    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        xb = feats_all[p_idxs[sl]].astype(np.float32)
        mb = masks_all[p_idxs[sl]].astype(np.float32)
        yb = y_true[sl]
        logits = recognizer.predict_batch_logits(xb, mb)

        # Softmax for target confidence
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        conf_sum += float(np.sum(probs[np.arange(len(yb)), yb]))

        top5 = np.argpartition(-logits, kth=min(5, logits.shape[-1] - 1), axis=-1)[:, :5]
        top1 = np.argmax(logits, axis=-1)
        top1_hits += int(np.sum(top1 == yb))
        top5_hits += int(np.sum(np.any(top5 == yb[:, None], axis=1)))

    return {
        "input_modality": "raw_human_mediapipe_320w_stride2_heldout_test_cache",
        "cache_dir": str(cache_dir),
        "participants": sorted({str(item["participant_id"]) for item in selected}),
        "evaluated_samples": n,
        "unique_classes_evaluated": len({str(item["sign_id"]) for item in selected}),
        "top1_acc": round(top1_hits / n, 4),
        "top1_ci95": list(wilson_ci95(top1_hits, n)),
        "top5_acc": round(top5_hits / n, 4),
        "top5_ci95": list(wilson_ci95(top5_hits, n)),
        "mean_target_conf": round(conf_sum / n, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Post-training evaluation for rendered avatar/human videos or held-out test caches."
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--labels-path", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, default=None, help="Directory of rendered avatar/human .mp4 videos.")
    parser.add_argument("--holistic-model", type=Path, default=None)
    parser.add_argument("--max-width", type=int, default=320)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--test-cache-dir", type=Path, default=None, help="Held-out packed human test cache directory.")
    parser.add_argument("--test-participants", default="", help="Optional comma-separated held-out participant IDs.")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    recognizer = OnnxSignRecognizer(args.model_path, args.labels_path)
    out: dict[str, Any] = {
        "model_path": str(args.model_path),
        "num_classes": len(recognizer.labels),
        "gloss_merging_note": "Numbered ASL Citizen variants share one canonical label (2,731 glosses -> 2,301 classes).",
    }

    if args.video_dir is not None:
        if args.holistic_model is None:
            parser.error("--holistic-model is required with --video-dir")
        out["video_eval"] = evaluate_video_directory(
            video_dir=args.video_dir,
            recognizer=recognizer,
            holistic_model_path=args.holistic_model,
            max_width=args.max_width,
            frame_stride=args.frame_stride,
        )
        ve = out["video_eval"]
        print(
            f"[evaluate_videos] Videos ({ve['in_vocab_evaluated']} clips): "
            f"Top-1={ve['top1_acc'] * 100:.2f}% (CI {ve['top1_ci95'][0] * 100:.1f}-{ve['top1_ci95'][1] * 100:.1f}%), "
            f"Top-5={ve['top5_acc'] * 100:.2f}%"
        )

    if args.test_cache_dir is not None:
        pids = {p.strip() for p in args.test_participants.split(",") if p.strip()} or None
        out["heldout_human_test"] = evaluate_heldout_human_cache(
            cache_dir=args.test_cache_dir,
            recognizer=recognizer,
            participants=pids,
        )
        ht = out["heldout_human_test"]
        print(
            f"[evaluate_videos] Held-out Human Test ({ht['evaluated_samples']} clips, "
            f"{len(ht['participants'])} signers): "
            f"Top-1={ht['top1_acc'] * 100:.2f}% (CI {ht['top1_ci95'][0] * 100:.1f}-{ht['top1_ci95'][1] * 100:.1f}%), "
            f"Top-5={ht['top5_acc'] * 100:.2f}%"
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
