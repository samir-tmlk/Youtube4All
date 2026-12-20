"""Leak-free raw human 3D pose extractor for Microsoft Research ASL Citizen (~2,731 adult signs).

Extracts raw human MediaPipe Holistic 3D poses directly from ASL Citizen human signer videos
into canonical `(T=64, J=49, C=6)` tensors via `pose_sequence_to_canonical_tensor()` WITHOUT
ever invoking `retarget_pose_sequence_to_vrm()`.

Optimized for fast Windows/Linux throughput:
  - Processes every `frame_stride`-th video frame (default 2 -> ~15 fps, then resampled to 64)
  - Resizes video decode width to `max_width` (default 320px; MediaPipe resizes internally to 256px)
  - Disables unused FaceMesh blendshapes (`output_face_blendshapes=False`)
  - Packs worker chunks in RAM and writes compact resumable chunk files instead of 20k+ tiny `.npz`
    files, avoiding per-file NTFS / Windows Defender overhead, then consolidates to single
    `packed_features.npy` + `packed_masks.npy` + `index.json`.

License safety:
  - ASL Citizen is Microsoft Research Non-Commercial Research & Educational Use Only.
  - All cached tensors and trained weights MUST remain inside gitignored `datasets/`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from motion_pipeline.extract_pose import ReusableHolisticExtractor
from motion_pipeline.importers.fetch_asl_citizen import (
    _TRAILING_VARIANT_RE,
    _ensure_holistic_model,
    normalize_asl_citizen_gloss,
)
from motion_pipeline.importers.popsign_parquet import _POPSIGN_CANONICAL_ID_MAP
from motion_pipeline.recognition.fk_features import (
    NUM_CHANNELS,
    NUM_FRAMES,
    NUM_JOINTS,
    pose_sequence_to_canonical_tensor,
)

_WORKER_EXTRACTOR: ReusableHolisticExtractor | None = None
_WORKER_ZIP: zipfile.ZipFile | None = None


def canonicalize_asl_citizen_sign_id(raw_gloss: str) -> str:
    """Normalize an ASL Citizen gloss to Youtube4All canonical UPPER_SNAKE_CASE sign_id."""
    sign_id, _ = normalize_asl_citizen_gloss(raw_gloss)
    if not sign_id:
        return ""
    m = _TRAILING_VARIANT_RE.match(sign_id)
    base = m.group(1).strip("_") if m else sign_id
    canon = base or sign_id
    return _POPSIGN_CANONICAL_ID_MAP.get(canon, canon)


@dataclass(frozen=True)
class AslCitizenVideoRow:
    """Single human signing video entry from ASL Citizen split CSVs."""

    zip_member: str
    participant_id: str
    sequence_id: str
    sign_id: str
    split_name: str


def _parse_split_csv(csv_path: Path, split_name: str) -> list[AslCitizenVideoRow]:
    rows: list[AslCitizenVideoRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_gloss = (row.get("Gloss") or row.get("gloss") or "").strip()
            video_file = (row.get("Video file") or row.get("video_file") or "").strip()
            pid = (row.get("Participant ID") or row.get("participant_id") or "").strip()
            if not (raw_gloss and video_file and pid):
                continue
            sign_id = canonicalize_asl_citizen_sign_id(raw_gloss)
            if not sign_id:
                continue
            zip_member = (
                video_file
                if video_file.startswith("ASL_Citizen/")
                else f"ASL_Citizen/videos/{video_file}"
            )
            seq_id = Path(video_file).stem
            rows.append(
                AslCitizenVideoRow(
                    zip_member=zip_member,
                    participant_id=f"ac_{pid}",
                    sequence_id=seq_id,
                    sign_id=sign_id,
                    split_name=split_name,
                )
            )
    return rows


def select_asl_citizen_rows(
    csv_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "val"),
    exclude_pack_candidates: bool = True,
    pack_candidate_limit: int = 3,
    exclude_signers: set[str] | None = None,
    min_samples_per_sign: int = 3,
    max_per_sign: int | None = None,
) -> tuple[list[AslCitizenVideoRow], int]:
    """Load ASL Citizen split rows with zero-leakage exclusion of pack candidates."""
    train_csv = csv_dir / "train.csv"
    val_csv = csv_dir / "val.csv"
    test_csv = csv_dir / "test.csv"

    train_rows = _parse_split_csv(train_csv, "train") if train_csv.is_file() else []
    val_rows = _parse_split_csv(val_csv, "val") if val_csv.is_file() else []
    test_rows = _parse_split_csv(test_csv, "test") if test_csv.is_file() else []

    # Exclude exact videos that fetch_asl_citizen.py could have selected for asl-citizen-local
    excluded_members: set[str] = set()
    if exclude_pack_candidates and pack_candidate_limit > 0:
        seen_per_sign: dict[str, int] = defaultdict(int)
        for r in train_rows:
            if seen_per_sign[r.sign_id] < pack_candidate_limit:
                excluded_members.add(r.zip_member)
                seen_per_sign[r.sign_id] += 1

    active_splits = set(splits)
    pool_rows: list[AslCitizenVideoRow] = []
    if "train" in active_splits:
        pool_rows.extend(train_rows)
    if "val" in active_splits:
        pool_rows.extend(val_rows)
    if "test" in active_splits:
        pool_rows.extend(test_rows)

    banned_pids = exclude_signers or set()
    by_sign_and_pid: dict[str, dict[str, list[AslCitizenVideoRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen_members: set[str] = set()
    excluded_count = 0

    for r in pool_rows:
        if r.zip_member in seen_members:
            continue
        seen_members.add(r.zip_member)
        if r.zip_member in excluded_members or r.participant_id in banned_pids:
            excluded_count += 1
            continue
        by_sign_and_pid[r.sign_id][r.participant_id].append(r)

    selected: list[AslCitizenVideoRow] = []
    for sign_id in sorted(by_sign_and_pid.keys()):
        pid_buckets = by_sign_and_pid[sign_id]
        total_for_sign = sum(len(v) for v in pid_buckets.values())
        if total_for_sign < min_samples_per_sign:
            continue
        sorted_pids = sorted(pid_buckets.keys())
        if max_per_sign is None:
            for pid in sorted_pids:
                selected.extend(pid_buckets[pid])
            continue

        chosen: list[AslCitizenVideoRow] = []
        round_idx = 0
        while len(chosen) < max_per_sign:
            added_any = False
            for pid in sorted_pids:
                bucket = pid_buckets[pid]
                if round_idx < len(bucket):
                    chosen.append(bucket[round_idx])
                    added_any = True
                    if len(chosen) >= max_per_sign:
                        break
            if not added_any:
                break
            round_idx += 1
        selected.extend(chosen)

    return selected, excluded_count


def _init_worker(model_path_str: str, max_width: int, zip_path_str: str | None) -> None:
    global _WORKER_EXTRACTOR, _WORKER_ZIP
    os.environ.setdefault("GLOG_minloglevel", "2")
    with contextlib.suppress(Exception):
        import cv2  # type: ignore[import-not-found]

        cv2.setNumThreads(1)
    _WORKER_EXTRACTOR = ReusableHolisticExtractor(
        Path(model_path_str),
        max_width=max_width,
        hand_backend="mediapipe",
        output_face_blendshapes=False,
    )
    if zip_path_str:
        _WORKER_ZIP = zipfile.ZipFile(zip_path_str, "r")


def _extract_blob_in_ram(
    blob: bytes,
    sign_id: str,
    num_frames: int,
    frame_stride: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    assert _WORKER_EXTRACTOR is not None
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(blob)
        tmp_path = Path(tf.name)
    try:
        seq = _WORKER_EXTRACTOR.extract(
            tmp_path,
            sign_id=sign_id,
            language="ASL",
            license_id="MS-RESEARCH-NONCOMMERCIAL",
            frame_stride=frame_stride,
        )
        fk = pose_sequence_to_canonical_tensor(seq, num_frames=num_frames)
        if not np.isfinite(fk.features).all():
            return None, None
        if float(fk.hand_mask.sum()) < 4.0:
            return None, None
        return fk.features.astype(np.float16), fk.hand_mask.astype(np.uint8)
    except Exception:  # noqa: BLE001
        return None, None
    finally:
        tmp_path.unlink(missing_ok=True)


def _worker_process_chunk(
    task: tuple[int, str, list[tuple[str, str, str, str, str]], int, int, bool],
) -> tuple[int, int, int, int]:
    """Process one chunk of videos straight from local zip and persist a single chunk `.npz`."""
    chunk_id, chunks_dir_str, items, num_frames, frame_stride, resume = task
    chunk_npz = Path(chunks_dir_str) / f"chunk_{chunk_id:04d}.npz"
    chunk_meta = Path(chunks_dir_str) / f"chunk_{chunk_id:04d}.json"

    if resume and chunk_npz.is_file() and chunk_meta.is_file() and chunk_npz.stat().st_size > 0:
        recs = json.loads(chunk_meta.read_text(encoding="utf-8"))
        return chunk_id, len(items), len(recs), len(items) - len(recs)

    assert _WORKER_ZIP is not None
    recs: list[dict[str, Any]] = []
    feats_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    errors = 0

    for zip_member, sign_id, pid, seq_id, split_name in items:
        try:
            blob = _WORKER_ZIP.read(zip_member)
        except Exception:  # noqa: BLE001
            errors += 1
            continue
        feats, mask = _extract_blob_in_ram(blob, sign_id, num_frames, frame_stride)
        if feats is None or mask is None:
            errors += 1
            continue
        feats_list.append(feats)
        masks_list.append(mask)
        recs.append(
            {
                "sign_id": sign_id,
                "participant_id": pid,
                "sequence_id": seq_id,
                "split": split_name,
                "tensor_path": f"chunks/chunk_{chunk_id:04d}.npz",
            }
        )

    chunk_npz.parent.mkdir(parents=True, exist_ok=True)
    if recs:
        np.savez(
            chunk_npz,
            features=np.stack(feats_list, axis=0),
            hand_mask=np.stack(masks_list, axis=0),
        )
    else:
        np.savez(
            chunk_npz,
            features=np.empty((0, num_frames, NUM_JOINTS, NUM_CHANNELS), dtype=np.float16),
            hand_mask=np.empty((0, num_frames, 2), dtype=np.uint8),
        )
    chunk_meta.write_text(json.dumps(recs), encoding="utf-8")
    return chunk_id, len(items), len(recs), errors


def prepare_asl_citizen_human_cache(
    *,
    csv_dir: Path,
    output_dir: Path,
    model_path: Path,
    zip_path: Path | None = None,
    max_per_sign: int | None = 8,
    min_samples_per_sign: int = 3,
    workers: int = 12,
    max_width: int = 320,
    frame_stride: int = 2,
    chunk_size: int = 64,
    num_frames: int = NUM_FRAMES,
    splits: tuple[str, ...] = ("train", "val"),
    exclude_pack_candidates: bool = True,
    pack_candidate_limit: int = 3,
    seed_cache_dir: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Extract raw human ASL Citizen 3D pose tensors with zero pack-candidate leakage."""
    _ensure_holistic_model(model_path)
    csv_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_zip = zip_path
    if resolved_zip is None:
        cand = csv_dir / "ASL_Citizen.zip"
        if cand.is_file():
            resolved_zip = cand
    if resolved_zip is None or not resolved_zip.is_file():
        raise FileNotFoundError(
            f"Local ASL_Citizen.zip not found under {csv_dir}. Pass --zip-path or download it first."
        )

    needed_csvs = ("train.csv", "val.csv", "test.csv")
    missing_csvs = [name for name in needed_csvs if not (csv_dir / name).is_file()]
    if missing_csvs:
        with zipfile.ZipFile(resolved_zip, "r") as zf:
            for name in missing_csvs:
                (csv_dir / name).write_bytes(zf.read(f"ASL_Citizen/splits/{name}"))

    rows, excluded_count = select_asl_citizen_rows(
        csv_dir,
        splits=splits,
        exclude_pack_candidates=exclude_pack_candidates,
        pack_candidate_limit=pack_candidate_limit,
        min_samples_per_sign=min_samples_per_sign,
        max_per_sign=max_per_sign,
    )
    if not rows:
        raise ValueError(f"No valid ASL Citizen rows selected from {csv_dir}")

    # Optionally reuse already-extracted tensors from an existing packed cache (saves ~30+ min)
    reused_records: list[dict[str, Any]] = []
    reused_seed_indices: list[int] = []
    seed_feat_path: Path | None = None
    seed_mask_path: Path | None = None
    if seed_cache_dir is not None and (seed_cache_dir / "index.json").is_file():
        s_idx = json.loads((seed_cache_dir / "index.json").read_text(encoding="utf-8"))
        sf_path = seed_cache_dir / "packed_features.npy"
        sm_path = seed_cache_dir / "packed_masks.npy"
        if sf_path.is_file() and sm_path.is_file():
            seed_feat_path = sf_path
            seed_mask_path = sm_path
            seed_map: dict[tuple[str, str], int] = {
                (str(item["participant_id"]), str(item["sequence_id"])): int(item["packed_idx"])
                for item in s_idx.get("samples", [])
                if item.get("packed_idx") is not None
            }
            remaining_rows: list[AslCitizenVideoRow] = []
            for r in rows:
                pidx = seed_map.get((r.participant_id, r.sequence_id))
                if pidx is not None:
                    reused_seed_indices.append(pidx)
                    reused_records.append(
                        {
                            "sign_id": r.sign_id,
                            "participant_id": r.participant_id,
                            "sequence_id": r.sequence_id,
                            "split": r.split_name,
                            "tensor_path": "packed_reused",
                        }
                    )
                else:
                    remaining_rows.append(r)
            rows = remaining_rows

    unique_signs = sorted({r.sign_id for r in rows} | {r["sign_id"] for r in reused_records})
    print(
        f"[prepare_asl_citizen_human] Selected {len(rows) + len(reused_records)} human videos across {len(unique_signs)} adult ASL signs "
        f"(reused={len(reused_records)} from seed cache, to_extract={len(rows)}, excluded={excluded_count} pack candidates) | "
        f"splits={','.join(splits)}, workers={workers}, max_width={max_width}, frame_stride={frame_stride}",
        flush=True,
    )

    # Sort by participant_id so workers process consecutive videos with identical aspect ratio
    rows.sort(key=lambda r: (r.participant_id, r.sign_id, r.sequence_id))
    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    raw_items = [(r.zip_member, r.sign_id, r.participant_id, r.sequence_id, r.split_name) for r in rows]
    chunk_tasks = [
        (cid, str(chunks_dir), raw_items[i : i + chunk_size], num_frames, frame_stride, resume)
        for cid, i in enumerate(range(0, len(raw_items), chunk_size))
    ]

    t0 = time.perf_counter()
    processed_total = 0
    ok_total = 0
    err_total = 0
    next_log = 500

    if chunk_tasks:
        with ProcessPoolExecutor(
            max_workers=max(1, workers),
            initializer=_init_worker,
            initargs=(str(model_path), max_width, str(resolved_zip)),
        ) as pool:
            futs = [pool.submit(_worker_process_chunk, t) for t in chunk_tasks]
            for fut in as_completed(futs):
                _cid, n_items, n_ok, n_err = fut.result()
                processed_total += n_items
                ok_total += n_ok
                err_total += n_err
                if processed_total >= next_log or processed_total == len(raw_items):
                    elapsed = time.perf_counter() - t0
                    rate = processed_total / max(elapsed, 1e-6)
                    eta_min = (len(raw_items) - processed_total) / max(rate, 1e-6) / 60.0
                    print(
                        f"[prepare_asl_citizen_human] {processed_total}/{len(raw_items)} processed "
                        f"({ok_total} ok, {err_total} skipped, {rate:.1f} vid/s, ETA {eta_min:.1f} min)",
                        flush=True,
                    )
                    while next_log <= processed_total:
                        next_log += 500

    # Consolidate reused seed tensors + newly extracted chunks into packed_features.npy + packed_masks.npy
    total_ok = len(reused_records) + ok_total
    print(
        f"[prepare_asl_citizen_human] Consolidating {len(reused_records)} reused + {ok_total} new "
        f"({len(chunk_tasks)} chunks) -> packed_features.npy ...",
        flush=True,
    )
    all_samples: list[dict[str, Any]] = []
    packed_features = np.empty((total_ok, num_frames, NUM_JOINTS, NUM_CHANNELS), dtype=np.float16)
    packed_masks = np.empty((total_ok, num_frames, 2), dtype=np.uint8)
    cursor = 0

    if reused_records and seed_feat_path is not None and seed_mask_path is not None:
        seed_f = np.load(seed_feat_path)
        seed_m = np.load(seed_mask_path)
        s_idxs = np.asarray(reused_seed_indices, dtype=np.int64)
        n_reused = len(reused_records)
        packed_features[cursor : cursor + n_reused] = seed_f[s_idxs]
        packed_masks[cursor : cursor + n_reused] = seed_m[s_idxs]
        for offset, rec in enumerate(reused_records):
            rec["packed_idx"] = cursor + offset
            all_samples.append(rec)
        cursor += n_reused
        del seed_f, seed_m

    for cid in range(len(chunk_tasks)):
        c_meta = chunks_dir / f"chunk_{cid:04d}.json"
        c_npz = chunks_dir / f"chunk_{cid:04d}.npz"
        if not (c_meta.is_file() and c_npz.is_file()):
            continue
        recs = json.loads(c_meta.read_text(encoding="utf-8"))
        if not recs:
            continue
        with np.load(c_npz) as data:
            f_arr = np.asarray(data["features"], dtype=np.float16)
            m_arr = np.asarray(data["hand_mask"], dtype=np.uint8)
        n = len(recs)
        packed_features[cursor : cursor + n] = f_arr[:n]
        packed_masks[cursor : cursor + n] = m_arr[:n]
        for offset, rec in enumerate(recs):
            rec["packed_idx"] = cursor + offset
            all_samples.append(rec)
        cursor += n

    np.save(output_dir / "packed_features.npy", packed_features[:cursor])
    np.save(output_dir / "packed_masks.npy", packed_masks[:cursor])

    all_samples.sort(key=lambda s: (s["sign_id"], s["participant_id"], s["sequence_id"]))
    final_labels = sorted({s["sign_id"] for s in all_samples})
    final_l2i = {lbl: i for i, lbl in enumerate(final_labels)}
    for s in all_samples:
        s["label_idx"] = final_l2i[s["sign_id"]]

    payload: dict[str, Any] = {
        "version": "1.0",
        "license": "MS-RESEARCH-NONCOMMERCIAL",
        "source": "ASL Citizen (raw human MediaPipe Holistic 3D pose)",
        "domain": "raw_human_pose",
        "splits_included": list(splits),
        "excluded_pack_candidates": excluded_count,
        "frame_stride": frame_stride,
        "max_width": max_width,
        "trimming_policy": "active_hand_window_plus_minus_2_frames_then_resample_64",
        "gloss_merging_policy": "strip_trailing_variant_digits_and_canonicalize_2731_to_2301",
        "num_frames": num_frames,
        "num_joints": NUM_JOINTS,
        "num_channels": NUM_CHANNELS,
        "num_classes": len(final_labels),
        "labels": final_labels,
        "skipped_count": err_total,
        "packed": True,
        "samples": all_samples,
    }
    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[prepare_asl_citizen_human] DONE: cached {len(all_samples)} raw human sequences across "
        f"{len(final_labels)} adult ASL signs -> {index_path}",
        flush=True,
    )
    return payload


def _default_datasets_root() -> Path:
    repo_root = Path(__file__).resolve().parents[5]
    candidate = repo_root / "datasets"
    if candidate.is_dir():
        return candidate
    parent_candidate = repo_root.parent.parent / "datasets"
    if parent_candidate.is_dir():
        return parent_candidate
    return candidate


def main(argv: list[str] | None = None) -> int:
    datasets_root = _default_datasets_root()
    parser = argparse.ArgumentParser(
        description="Build a leak-free raw human 3D pose cache from ASL Citizen videos."
    )
    parser.add_argument("--csv-dir", type=Path, default=datasets_root / "asl-citizen")
    parser.add_argument("--zip-path", type=Path, default=None, help="Optional local ASL_Citizen.zip.")
    parser.add_argument("--output-dir", type=Path, default=datasets_root / "asl_citizen_human_cache")
    parser.add_argument("--model-path", type=Path, default=datasets_root / "models" / "holistic_landmarker.task")
    parser.add_argument("--max-per-sign", type=int, default=8)
    parser.add_argument("--min-samples-per-sign", type=int, default=3)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--max-width", type=int, default=320)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--splits", default="train,val", help="Comma-separated official splits to extract (default: train,val to keep test.csv untouched).")
    parser.add_argument("--seed-cache-dir", type=Path, default=None, help="Optional existing packed cache to reuse already-extracted videos.")
    parser.add_argument("--pack-candidate-limit", type=int, default=3)
    parser.add_argument("--no-exclude-pack-candidates", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    prepare_asl_citizen_human_cache(
        csv_dir=args.csv_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        zip_path=args.zip_path,
        max_per_sign=args.max_per_sign if args.max_per_sign > 0 else None,
        min_samples_per_sign=args.min_samples_per_sign,
        workers=args.workers,
        max_width=args.max_width,
        frame_stride=args.frame_stride,
        chunk_size=args.chunk_size,
        splits=tuple(s.strip() for s in args.splits.split(",") if s.strip()),
        exclude_pack_candidates=not args.no_exclude_pack_candidates,
        pack_candidate_limit=args.pack_candidate_limit,
        seed_cache_dir=args.seed_cache_dir,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
