"""Offline parallel PopSign / GISLR -> VRM 1.0 FK tensor cache builder.

Converts raw Kaggle GISLR / PopSign ASL v1.0 `.parquet` landmark sequences
(CC-BY-4.0) through the exact production retargeting + FK pipeline:
    read_popsign_parquet_rows
      -> rows_to_pose_sequence
      -> retarget_pose_sequence_to_vrm
      -> clip_to_fk_tensor

Outputs compact `.npz` tensors (`float16` features + `uint8` hand_mask) and
`index.json` into a gitignored cache directory (default: `datasets/gislr_fk_cache/`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from motion_pipeline.importers.popsign_parquet import (
    _POPSIGN_CANONICAL_ID_MAP,
    read_popsign_parquet_rows,
    rows_to_pose_sequence,
)
from motion_pipeline.recognition.fk_features import (
    NUM_CHANNELS,
    NUM_FRAMES,
    NUM_JOINTS,
    clip_to_fk_tensor,
    pose_sequence_to_canonical_tensor,
)
from motion_pipeline.retarget_vrm import retarget_pose_sequence_to_vrm

_WORKER_ZIP: zipfile.ZipFile | None = None


def _init_zip_worker(zip_path_str: str | None) -> None:
    """Open a per-worker read-only ZipFile handle once to stream parquet bytes directly."""
    global _WORKER_ZIP
    if zip_path_str:
        _WORKER_ZIP = zipfile.ZipFile(zip_path_str, "r")


def normalize_gislr_sign_id(raw_sign: str) -> str:
    """Normalize a raw GISLR sign label to Youtube4All canonical UPPER_SNAKE_CASE sign_id."""
    cleaned = raw_sign.strip().upper().replace("-", "_").replace(" ", "_")
    return _POPSIGN_CANONICAL_ID_MAP.get(cleaned, cleaned)


@dataclass(frozen=True)
class RawGislrRow:
    """Single row parsed from GISLR `train.csv`."""

    rel_path: str
    participant_id: str
    sequence_id: str
    sign_id: str


def select_gislr_rows(
    train_csv_path: Path,
    *,
    dataset_root: Path,
    max_per_sign: int | None = None,
    zip_path: Path | None = None,
) -> list[RawGislrRow]:
    """Load `train.csv` rows, optionally capped per sign via participant-stratified round-robin."""
    zip_entries: set[str] | None = None
    if zip_path is not None and zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zip_entries = set(zf.namelist())

    by_sign_and_participant: dict[str, dict[str, list[RawGislrRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with train_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rel_path = (row.get("path") or "").strip()
            pid = (row.get("participant_id") or "").strip()
            seq_id = (row.get("sequence_id") or "").strip()
            raw_sign = (row.get("sign") or "").strip()
            if not (rel_path and pid and seq_id and raw_sign):
                continue
            in_zip = zip_entries is not None and rel_path in zip_entries
            if not in_zip and not (dataset_root / rel_path).is_file():
                continue
            sign_id = normalize_gislr_sign_id(raw_sign)
            by_sign_and_participant[sign_id][pid].append(
                RawGislrRow(
                    rel_path=rel_path,
                    participant_id=pid,
                    sequence_id=seq_id,
                    sign_id=sign_id,
                )
            )

    selected: list[RawGislrRow] = []
    for sign_id in sorted(by_sign_and_participant.keys()):
        pid_buckets = by_sign_and_participant[sign_id]
        sorted_pids = sorted(pid_buckets.keys(), key=lambda p: (int(p) if p.isdigit() else 0, p))
        if max_per_sign is None:
            for pid in sorted_pids:
                selected.extend(pid_buckets[pid])
            continue

        # Round-robin across participants so all 21 signers stay balanced in prototype subsets
        chosen: list[RawGislrRow] = []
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

    return selected


def _load_parquet_source(parquet_str: str, rel_parquet_path: str) -> Path | bytes:
    """Read parquet bytes from the worker's open ZipFile if present, otherwise return disk Path."""
    if _WORKER_ZIP is not None:
        return _WORKER_ZIP.read(rel_parquet_path)
    return Path(parquet_str)


def _process_single_sequence(
    task: tuple[str, str, str, str, str, str, str, int, int, bool],
) -> tuple[dict[str, Any] | None, str | None]:
    """Worker entry point: parquet -> PoseSequence -> VRM SignClip -> FK `.npz`."""
    (
        parquet_str,
        rel_parquet_path,
        output_dir_str,
        sign_id,
        participant_id,
        sequence_id,
        rel_tensor_path,
        fps,
        num_frames,
        resume,
    ) = task
    out_path = Path(output_dir_str) / rel_tensor_path
    try:
        if resume and out_path.is_file() and out_path.stat().st_size > 0:
            return (
                {
                    "sign_id": sign_id,
                    "participant_id": participant_id,
                    "sequence_id": sequence_id,
                    "tensor_path": rel_tensor_path,
                },
                None,
            )

        rows = read_popsign_parquet_rows(_load_parquet_source(parquet_str, rel_parquet_path))
        seq, _qscore = rows_to_pose_sequence(rows, sign_id=sign_id, fps=fps)
        clip = retarget_pose_sequence_to_vrm(seq)
        fk = clip_to_fk_tensor(clip, num_frames=num_frames)

        if not np.isfinite(fk.features).all():
            return None, f"{sequence_id}: non-finite FK features"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            features=fk.features.astype(np.float16),
            hand_mask=fk.hand_mask.astype(np.uint8),
        )
        return (
            {
                "sign_id": sign_id,
                "participant_id": participant_id,
                "sequence_id": sequence_id,
                "tensor_path": rel_tensor_path,
            },
            None,
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"{sequence_id}: {exc}"


def _process_packed_chunk(
    chunk: list[tuple[str, str, str, str, str, str, int, int, bool]],
) -> tuple[list[dict[str, Any]], np.ndarray | None, np.ndarray | None, int]:
    """Worker entry point for packed mode: converts a chunk of sequences in RAM."""
    records: list[dict[str, Any]] = []
    feats_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    errors = 0

    for (
        parquet_str,
        rel_parquet_path,
        sign_id,
        participant_id,
        sequence_id,
        rel_tensor_path,
        fps,
        num_frames,
        raw_human,
    ) in chunk:
        try:
            rows = read_popsign_parquet_rows(_load_parquet_source(parquet_str, rel_parquet_path))
            seq, _qscore = rows_to_pose_sequence(rows, sign_id=sign_id, fps=fps)
            if raw_human:
                fk = pose_sequence_to_canonical_tensor(seq, num_frames=num_frames)
            else:
                clip = retarget_pose_sequence_to_vrm(seq)
                fk = clip_to_fk_tensor(clip, num_frames=num_frames)
            if not np.isfinite(fk.features).all():
                errors += 1
                continue
            feats_list.append(fk.features.astype(np.float16))
            masks_list.append(fk.hand_mask.astype(np.uint8))
            records.append(
                {
                    "sign_id": sign_id,
                    "participant_id": participant_id,
                    "sequence_id": sequence_id,
                    "tensor_path": rel_tensor_path,
                }
            )
        except Exception:  # noqa: BLE001
            errors += 1

    if not records:
        return records, None, None, errors
    return records, np.stack(feats_list, axis=0), np.stack(masks_list, axis=0), errors


def prepare_gislr_fk_cache(
    *,
    dataset_root: Path,
    output_dir: Path,
    train_csv_path: Path | None = None,
    max_per_sign: int | None = None,
    workers: int | None = None,
    fps: int = 30,
    num_frames: int = NUM_FRAMES,
    resume: bool = True,
    zip_path: Path | None = None,
    packed: bool = False,
    raw_human: bool = False,
) -> dict[str, Any]:
    """Convert GISLR `.parquet` recordings into VRM 1.0 FK tensors and write `index.json`."""
    resolved_zip = zip_path
    if resolved_zip is None:
        candidate_zip = dataset_root / "asl-signs.zip"
        if candidate_zip.is_file():
            resolved_zip = candidate_zip

    csv_path = train_csv_path or (dataset_root / "train.csv")
    if not csv_path.is_file() and resolved_zip is not None and resolved_zip.is_file():
        with zipfile.ZipFile(resolved_zip, "r") as zf:
            if "train.csv" in zf.namelist():
                dataset_root.mkdir(parents=True, exist_ok=True)
                zf.extract("train.csv", dataset_root)
    if not csv_path.is_file():
        raise FileNotFoundError(f"GISLR train.csv not found: {csv_path}")

    raw_rows = select_gislr_rows(
        csv_path,
        dataset_root=dataset_root,
        max_per_sign=max_per_sign,
        zip_path=resolved_zip,
    )
    if not raw_rows:
        raise ValueError(f"No valid GISLR sequences found under {dataset_root}")

    labels = sorted({row.sign_id for row in raw_rows})
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    output_dir.mkdir(parents=True, exist_ok=True)
    num_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    zip_arg = str(resolved_zip) if (resolved_zip is not None and resolved_zip.is_file()) else None
    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []
    errors = 0

    if packed:
        packed_features = np.empty(
            (len(raw_rows), num_frames, NUM_JOINTS, NUM_CHANNELS),
            dtype=np.float16,
        )
        packed_masks = np.empty((len(raw_rows), num_frames, 2), dtype=np.uint8)
        write_cursor = 0

        packed_items = [
            (
                str(dataset_root / row.rel_path),
                row.rel_path,
                row.sign_id,
                row.participant_id,
                row.sequence_id,
                f"tensors/{row.participant_id}/{row.sequence_id}.npz",
                fps,
                num_frames,
                raw_human,
            )
            for row in raw_rows
        ]
        chunk_size = 128
        chunks = [
            packed_items[i : i + chunk_size] for i in range(0, len(packed_items), chunk_size)
        ]

        processed_total = 0
        next_log = 2000

        def _consume_chunk(
            recs: list[dict[str, Any]],
            feats: np.ndarray | None,
            masks: np.ndarray | None,
            err_cnt: int,
            chunk_len: int,
        ) -> None:
            nonlocal write_cursor, errors, processed_total, next_log
            errors += err_cnt
            processed_total += chunk_len
            if recs and feats is not None and masks is not None:
                n = len(recs)
                packed_features[write_cursor : write_cursor + n] = feats
                packed_masks[write_cursor : write_cursor + n] = masks
                for offset, rec in enumerate(recs):
                    rec["label_idx"] = label_to_idx[rec["sign_id"]]
                    rec["packed_idx"] = write_cursor + offset
                    samples.append(rec)
                write_cursor += n
            if processed_total >= next_log or processed_total == len(packed_items):
                elapsed = time.perf_counter() - t0
                rate = processed_total / max(elapsed, 1e-6)
                print(
                    f"[prepare_gislr_fk] {processed_total}/{len(packed_items)} processed "
                    f"({len(samples)} ok, {errors} skipped, {rate:.1f} seq/s)",
                    flush=True,
                )
                while next_log <= processed_total:
                    next_log += 2000

        if num_workers <= 1:
            _init_zip_worker(zip_arg)
            for ch in chunks:
                recs, feats, masks, err_cnt = _process_packed_chunk(ch)
                _consume_chunk(recs, feats, masks, err_cnt, len(ch))
        else:
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_zip_worker,
                initargs=(zip_arg,),
            ) as pool:
                future_to_len = {
                    pool.submit(_process_packed_chunk, ch): len(ch) for ch in chunks
                }
                for fut in as_completed(future_to_len):
                    recs, feats, masks, err_cnt = fut.result()
                    _consume_chunk(recs, feats, masks, err_cnt, future_to_len[fut])

        np.save(output_dir / "packed_features.npy", packed_features[:write_cursor])
        np.save(output_dir / "packed_masks.npy", packed_masks[:write_cursor])
    else:
        tasks: list[tuple[str, str, str, str, str, str, str, int, int, bool]] = []
        for row in raw_rows:
            rel_tensor_path = f"tensors/{row.participant_id}/{row.sequence_id}.npz"
            tasks.append(
                (
                    str(dataset_root / row.rel_path),
                    row.rel_path,
                    str(output_dir),
                    row.sign_id,
                    row.participant_id,
                    row.sequence_id,
                    rel_tensor_path,
                    fps,
                    num_frames,
                    resume,
                )
            )

        if num_workers <= 1:
            _init_zip_worker(zip_arg)
            for idx, task in enumerate(tasks, start=1):
                rec, _err = _process_single_sequence(task)
                if rec is not None:
                    rec["label_idx"] = label_to_idx[rec["sign_id"]]
                    samples.append(rec)
                else:
                    errors += 1
                if idx % 1000 == 0 or idx == len(tasks):
                    elapsed = time.perf_counter() - t0
                    rate = idx / max(elapsed, 1e-6)
                    print(
                        f"[prepare_gislr_fk] {idx}/{len(tasks)} processed "
                        f"({len(samples)} ok, {errors} skipped, {rate:.1f} seq/s)",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_zip_worker,
                initargs=(zip_arg,),
            ) as pool:
                futures = [pool.submit(_process_single_sequence, task) for task in tasks]
                for idx, fut in enumerate(as_completed(futures), start=1):
                    rec, _err = fut.result()
                    if rec is not None:
                        rec["label_idx"] = label_to_idx[rec["sign_id"]]
                        samples.append(rec)
                    else:
                        errors += 1
                    if idx % 1000 == 0 or idx == len(tasks):
                        elapsed = time.perf_counter() - t0
                        rate = idx / max(elapsed, 1e-6)
                        print(
                            f"[prepare_gislr_fk] {idx}/{len(tasks)} processed "
                            f"({len(samples)} ok, {errors} skipped, {rate:.1f} seq/s)",
                            flush=True,
                        )

    samples.sort(key=lambda s: (s["sign_id"], s["participant_id"], s["sequence_id"]))

    index_payload: dict[str, Any] = {
        "version": "1.0",
        "license": "CC-BY-4.0",
        "source": "PopSign ASL v1.0 / Kaggle GISLR (raw human 3D pose)" if raw_human else "PopSign ASL v1.0 / Kaggle GISLR",
        "domain": "raw_human_pose" if raw_human else "vrm_fk",
        "num_frames": num_frames,
        "num_joints": NUM_JOINTS,
        "num_channels": NUM_CHANNELS,
        "num_classes": len(labels),
        "labels": labels,
        "skipped_count": errors,
        "packed": packed,
        "samples": samples,
    }
    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")
    return index_payload


def _default_datasets_root() -> Path:
    """Resolve `datasets/` from either the current repo root or the main git worktree root."""
    repo_root = Path(__file__).resolve().parents[5]
    candidate = repo_root / "datasets"
    if candidate.is_dir():
        return candidate
    # Support running inside `.worktrees/<name>/`
    parent_candidate = repo_root.parent.parent / "datasets"
    if parent_candidate.is_dir():
        return parent_candidate
    return candidate


def main(argv: list[str] | None = None) -> int:
    datasets_root = _default_datasets_root()
    parser = argparse.ArgumentParser(
        description="Build a VRM 1.0 FK tensor cache from PopSign / GISLR .parquet recordings."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=datasets_root / "gislr",
        help="Directory containing GISLR train.csv and train_landmark_files/ (or asl-signs.zip).",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Optional path to asl-signs.zip to stream parquet files directly without extracting.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=datasets_root / "gislr_fk_cache",
        help="Gitignored cache output directory for .npz / packed .npy tensors and index.json.",
    )
    parser.add_argument(
        "--max-per-sign",
        type=int,
        default=None,
        help="Optional cap per sign (stratified across participants) for fast prototyping.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of ProcessPoolExecutor workers (defaults to cpu_count - 1).",
    )
    parser.add_argument(
        "--packed",
        action="store_true",
        help="Write single packed_features.npy + packed_masks.npy instead of 94k tiny .npz files.",
    )
    parser.add_argument(
        "--raw-human",
        action="store_true",
        help="Extract canonical 49-joint raw human poses directly (bypasses VRM retargeter).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute tensors even if output .npz files already exist.",
    )
    args = parser.parse_args(argv)

    payload = prepare_gislr_fk_cache(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        max_per_sign=args.max_per_sign,
        workers=args.workers,
        resume=not args.no_resume,
        zip_path=args.zip_path,
        packed=args.packed,
        raw_human=args.raw_human,
    )
    print(
        f"Cached {len(payload['samples'])} VRM FK sequences across {payload['num_classes']} classes "
        f"(skipped {payload['skipped_count']}) -> {args.output_dir / 'index.json'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
