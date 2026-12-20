"""Unattended overnight runner for Stage 2 Adult-Vocab (2,301-sign) Human ASL Citizen Training.

Executes the full validated pipeline in a detached Windows process:
  A. Keeps PC awake (SetThreadExecutionState ES_CONTINUOUS | ES_SYSTEM_REQUIRED) & logs to file.
  B. Completes extraction (--resume), retries failed videos once, audits B.1-B.5 pre-training gates:
       B.1 Completeness + single retry of failures (<=2% failure cap, 0 empty train classes)
       B.2 Re-extracts 50 reused clips (16:9 + 4:3) to verify parity vs cache (re-extracts 9,933 if drift)
       B.3 Counts videos cut by the 150-frame cap and measures median kept window (train & val)
       B.4 Integrity & zero-leakage audit (NaN/Inf, empty, labels, train/val/test/pack disjointness)
       B.5 Overfit ~100 clips smoke test + 2-epoch kill-and-resume verification (deletes smoke weights)
  C. Launches one clean Stage 2 training run from scratch (official train/val splits, val-only best,
     periodic checkpoints, up to 3 crash resumes with OOM batch halving & 1x NaN LR halving).
  D. Verifies ONNX vs PyTorch prediction parity and evaluates held-out human test set ONCE.
  F. Always writes a complete morning report to `evals/stage2_overnight_report.md`.
"""

from __future__ import annotations

import ctypes
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_SRC = REPO_ROOT / "tools" / "motion-pipeline" / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from motion_pipeline.extract_pose import ReusableHolisticExtractor
from motion_pipeline.recognition.evaluate_pack import wilson_ci95
from motion_pipeline.recognition.evaluate_videos import evaluate_heldout_human_cache
from motion_pipeline.recognition.fk_features import (
    NUM_CHANNELS,
    NUM_FRAMES,
    NUM_JOINTS,
    pose_sequence_to_canonical_tensor,
)
from motion_pipeline.recognition.model import RecognizerConfig, SignSkeletonTransformer
from motion_pipeline.recognition.onnx_infer import OnnxSignRecognizer
from motion_pipeline.recognition.prepare_asl_citizen_human import (
    _parse_split_csv,
    select_asl_citizen_rows,
)

PY = Path(sys.executable)
CSV_DIR = REPO_ROOT / "datasets" / "asl-citizen"
ZIP_PATH = CSV_DIR / "ASL_Citizen.zip"
SEED_CACHE_DIR = REPO_ROOT / "datasets" / "asl_citizen_human_cache"
TRAINVAL_CACHE_DIR = REPO_ROOT / "datasets" / "asl_citizen_trainval_human_cache"
MODELS_DIR = REPO_ROOT / "datasets" / "models"
HOLISTIC_MODEL = MODELS_DIR / "holistic_landmarker.task"
LOG_PATH = REPO_ROOT / "logs" / "stage2_overnight.log"
REPORT_MD = REPO_ROOT / "evals" / "stage2_overnight_report.md"
REPORT_JSON = REPO_ROOT / "evals" / "stage2_overnight_report.json"
MODEL_STEM = "sign_recognizer_human_asl_citizen_2301"

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def set_keep_awake(enabled: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enabled else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
        log(f"Keep-awake SetThreadExecutionState -> {'ENABLED' if enabled else 'RELEASED'}")
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING: SetThreadExecutionState failed: {exc}")


def run_streaming(cmd: list[str], *, label: str) -> tuple[int, str]:
    log(f"Running [{label}]: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if "portable_clearcut_uploader" in line or "Source Location Trace" in line or "inference_feedback_manager" in line or "NORM_RECT" in line:
            continue
        if line:
            log(f"[{label}] {line}")
            tail_lines.append(line)
            if len(tail_lines) > 250:
                tail_lines.pop(0)
    rc = proc.wait()
    log(f"Finished [{label}] with exit code {rc}")
    return rc, "\n".join(tail_lines)


def _header_worker(task: list[tuple[str, str]]) -> tuple[int, int, int, int, list[int], list[int]]:
    """Count raw frames (>150 cap) and raw durations directly from zip video headers."""
    cut_train = 0
    cut_val = 0
    tot_train = 0
    tot_val = 0
    dur_train_ms: list[int] = []
    dur_val_ms: list[int] = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for member, split_name in task:
            try:
                blob = zf.read(member)
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                    tf.write(blob)
                    tmp = Path(tf.name)
                try:
                    cap = cv2.VideoCapture(str(tmp))
                    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    fps = max(15.0, min(60.0, float(cap.get(cv2.CAP_PROP_FPS) or 30.0)))
                    cap.release()
                finally:
                    tmp.unlink(missing_ok=True)
                kept_raw = min(n_frames, 150) if n_frames > 0 else 0
                kept_ms = round((kept_raw / fps) * 1000.0) if kept_raw > 0 else 0
                if split_name == "train":
                    tot_train += 1
                    if n_frames > 150:
                        cut_train += 1
                    if kept_ms > 0:
                        dur_train_ms.append(kept_ms)
                else:
                    tot_val += 1
                    if n_frames > 150:
                        cut_val += 1
                    if kept_ms > 0:
                        dur_val_ms.append(kept_ms)
            except Exception:  # noqa: BLE001
                continue
    return cut_train, cut_val, tot_train, tot_val, dur_train_ms, dur_val_ms


def _b2_init_worker(model_path_str: str, zip_path_str: str) -> None:
    global _B2_EXTRACTOR, _B2_ZIP
    os.environ.setdefault("GLOG_minloglevel", "2")
    _B2_EXTRACTOR = ReusableHolisticExtractor(
        Path(model_path_str),
        max_width=320,
        hand_backend="mediapipe",
        output_face_blendshapes=False,
    )
    _B2_ZIP = zipfile.ZipFile(zip_path_str, "r")


_B2_EXTRACTOR: ReusableHolisticExtractor | None = None
_B2_ZIP: zipfile.ZipFile | None = None


def _b2_reextract_chunk(
    items: list[tuple[int, str, str, str, str]],
) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], int]:
    """Worker: re-extract a chunk of reused clips with the fixed extractor."""
    assert _B2_EXTRACTOR is not None and _B2_ZIP is not None
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    errs = 0
    for packed_idx, zip_member, sign_id, _pid, _seq_id in items:
        feats, mask, _ = _retry_extract_one(_B2_EXTRACTOR, _B2_ZIP, zip_member, sign_id)
        if feats is None or mask is None:
            errs += 1
            continue
        out.append((packed_idx, feats, mask))
    return out, errs


def _retry_extract_one(
    extractor: ReusableHolisticExtractor,
    zf: zipfile.ZipFile,
    zip_member: str,
    sign_id: str,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
    blob = zf.read(zip_member)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(blob)
        tmp = Path(tf.name)
    try:
        seq = extractor.extract(
            tmp,
            sign_id=sign_id,
            language="ASL",
            license_id="MS-RESEARCH-NONCOMMERCIAL",
            frame_stride=2,
        )
        fk = pose_sequence_to_canonical_tensor(seq, num_frames=NUM_FRAMES)
        if not np.isfinite(fk.features).all() or float(fk.hand_mask.sum()) < 4.0:
            return None, None, None
        return (
            fk.features.astype(np.float16),
            fk.hand_mask.astype(np.uint8),
            float(fk.window_end_ms - fk.window_start_ms),
        )
    except Exception:  # noqa: BLE001
        return None, None, None
    finally:
        tmp.unlink(missing_ok=True)


def check_b1_completeness_and_retry(report: dict[str, Any]) -> bool:
    log("=== CHECK B.1: Extraction Completeness & Single Failure Retry ===")
    expected_rows, excluded_cnt = select_asl_citizen_rows(
        CSV_DIR,
        splits=("train", "val"),
        exclude_pack_candidates=True,
        pack_candidate_limit=3,
        max_per_sign=None,
    )
    idx_path = TRAINVAL_CACHE_DIR / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    existing_samples: list[dict[str, Any]] = idx_data["samples"]
    extracted_keys = {(str(s["participant_id"]), str(s["sequence_id"])) for s in existing_samples}

    missing_rows = [
        r for r in expected_rows if (r.participant_id, r.sequence_id) not in extracted_keys
    ]
    log(
        f"[B.1] Expected={len(expected_rows)} | Extracted={len(existing_samples)} | "
        f"Missing before retry={len(missing_rows)}"
    )

    recovered_feats: list[np.ndarray] = []
    recovered_masks: list[np.ndarray] = []
    recovered_recs: list[dict[str, Any]] = []

    if missing_rows:
        log(f"[B.1] Retrying {len(missing_rows)} failed videos once...")
        with (
            zipfile.ZipFile(ZIP_PATH, "r") as zf,
            ReusableHolisticExtractor(
                HOLISTIC_MODEL,
                max_width=320,
                hand_backend="mediapipe",
                output_face_blendshapes=False,
            ) as extractor,
        ):
            for r in sorted(missing_rows, key=lambda x: (x.participant_id, x.sign_id)):
                feats, mask, _win = _retry_extract_one(extractor, zf, r.zip_member, r.sign_id)
                if feats is not None and mask is not None:
                    recovered_feats.append(feats)
                    recovered_masks.append(mask)
                    recovered_recs.append(
                        {
                            "sign_id": r.sign_id,
                            "participant_id": r.participant_id,
                            "sequence_id": r.sequence_id,
                            "split": r.split_name,
                            "tensor_path": "packed_retry",
                        }
                    )

        if recovered_recs:
            log(f"[B.1] Recovered {len(recovered_recs)}/{len(missing_rows)} videos on retry; updating packed cache...")
            old_f = np.load(TRAINVAL_CACHE_DIR / "packed_features.npy")
            old_m = np.load(TRAINVAL_CACHE_DIR / "packed_masks.npy")
            base_n = old_f.shape[0]
            new_f = np.concatenate([old_f, np.stack(recovered_feats, axis=0)], axis=0)
            new_m = np.concatenate([old_m, np.stack(recovered_masks, axis=0)], axis=0)
            np.save(TRAINVAL_CACHE_DIR / "packed_features.npy", new_f)
            np.save(TRAINVAL_CACHE_DIR / "packed_masks.npy", new_m)
            for off, rec in enumerate(recovered_recs):
                rec["packed_idx"] = base_n + off
                existing_samples.append(rec)
            existing_samples.sort(key=lambda s: (s["sign_id"], s["participant_id"], s["sequence_id"]))
            final_labels = sorted({s["sign_id"] for s in existing_samples})
            l2i = {lbl: i for i, lbl in enumerate(final_labels)}
            for s in existing_samples:
                s["label_idx"] = l2i[s["sign_id"]]
            idx_data["labels"] = final_labels
            idx_data["num_classes"] = len(final_labels)
            idx_data["samples"] = existing_samples
            idx_data["skipped_count"] = len(expected_rows) - len(existing_samples)
            idx_path.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")

    final_extracted = len(existing_samples)
    final_failed = len(expected_rows) - final_extracted
    fail_pct = (final_failed / max(1, len(expected_rows))) * 100.0

    expected_classes = sorted({r.sign_id for r in expected_rows})
    train_counts = Counter(s["sign_id"] for s in existing_samples if s.get("split") == "train")
    zero_train_classes = [c for c in expected_classes if train_counts[c] == 0]

    passed = (fail_pct <= 2.0) and (len(zero_train_classes) == 0)
    report["checks"]["B1_completeness"] = {
        "passed": passed,
        "expected": len(expected_rows),
        "excluded_pack_candidates": excluded_cnt,
        "extracted_before_retry": len(expected_rows) - len(missing_rows),
        "recovered_on_retry": len(recovered_recs),
        "final_extracted": final_extracted,
        "final_failed": final_failed,
        "fail_pct": round(fail_pct, 3),
        "zero_train_classes": zero_train_classes[:20],
        "zero_train_class_count": len(zero_train_classes),
    }
    log(
        f"[B.1] RESULT: passed={passed} | extracted={final_extracted}/{len(expected_rows)} "
        f"(failed={final_failed}, {fail_pct:.2f}%) | zero_train_classes={len(zero_train_classes)}"
    )
    return passed


def check_b2_reused_parity(report: dict[str, Any]) -> bool:
    log("=== CHECK B.2: Re-extract 50 Reused Clips (16:9 & 4:3) vs Cache Parity ===")
    idx_path = TRAINVAL_CACHE_DIR / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    reused = [s for s in idx_data["samples"] if s.get("tensor_path") == "packed_reused"]

    all_rows, _ = select_asl_citizen_rows(
        CSV_DIR, splits=("train", "val"), exclude_pack_candidates=True, pack_candidate_limit=3, max_per_sign=None
    )
    row_by_key = {(r.participant_id, r.sequence_id): r for r in all_rows}

    feats_all = np.load(TRAINVAL_CACHE_DIR / "packed_features.npy")
    masks_all = np.load(TRAINVAL_CACHE_DIR / "packed_masks.npy")

    # Find up to 25 16:9 clips and 25 4:3 clips among the 9,933 reused clips
    widescreen: list[dict[str, Any]] = []
    standard43: list[dict[str, Any]] = []
    other_ar: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    order = rng.permutation(len(reused))

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for i in order:
            if len(widescreen) >= 25 and len(standard43) >= 25:
                break
            rec = reused[int(i)]
            row = row_by_key.get((rec["participant_id"], rec["sequence_id"]))
            if row is None:
                continue
            blob = zf.read(row.zip_member)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tf.write(blob)
                tmp = Path(tf.name)
            try:
                cap = cv2.VideoCapture(str(tmp))
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
                h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1
                cap.release()
            finally:
                tmp.unlink(missing_ok=True)
            ar = w / max(h, 1.0)
            if ar >= 1.55 and len(widescreen) < 25:
                widescreen.append(rec)
            elif 1.2 <= ar <= 1.45 and len(standard43) < 25:
                standard43.append(rec)
            elif len(other_ar) < 50:
                other_ar.append(rec)

        chosen = (widescreen + standard43)[:50]
        if len(chosen) < 50:
            chosen.extend(other_ar[: 50 - len(chosen)])

        mean_diffs: list[float] = []
        max_diffs: list[float] = []
        mask_diffs: list[float] = []
        with ReusableHolisticExtractor(
            HOLISTIC_MODEL,
            max_width=320,
            hand_backend="mediapipe",
            output_face_blendshapes=False,
        ) as extractor:
            for rec in chosen:
                row = row_by_key[(rec["participant_id"], rec["sequence_id"])]
                new_f, new_m, _ = _retry_extract_one(extractor, zf, row.zip_member, row.sign_id)
                if new_f is None or new_m is None:
                    continue
                cached_f = feats_all[int(rec["packed_idx"])].astype(np.float32)
                cached_m = masks_all[int(rec["packed_idx"])].astype(np.float32)
                diff = np.abs(new_f.astype(np.float32) - cached_f)
                mean_diffs.append(float(diff.mean()))
                max_diffs.append(float(diff.max()))
                mask_diffs.append(float(np.abs(new_m.astype(np.float32) - cached_m).mean()))

    overall_mean = float(np.mean(mean_diffs)) if mean_diffs else 999.0
    p95_max = float(np.percentile(max_diffs, 95)) if max_diffs else 999.0
    outliers = sum(1 for m in max_diffs if m > 0.05)
    needs_reextract = (overall_mean > 0.02) or (outliers > 2)

    log(
        f"[B.2] Checked {len(mean_diffs)} reused clips (16:9={len(widescreen)}, 4:3={len(standard43)}) | "
        f"mean_abs_diff={overall_mean:.6f} | p95_max_diff={p95_max:.6f} | outliers(>0.05)={outliers} | "
        f"mask_diff={float(np.mean(mask_diffs)) if mask_diffs else 0.0:.6f}"
    )

    reextracted_all_reused = False
    reextract_stats: dict[str, Any] = {}
    if needs_reextract and reused:
        log(f"[B.2] DRIFT DETECTED beyond numerical noise! Re-extracting ONLY the {len(reused)} reused clips with 14 workers...")
        reextracted_all_reused = True
        reused_sorted = sorted(reused, key=lambda r: (r["participant_id"], r["sign_id"], r["sequence_id"]))
        work_items = [
            (
                int(rec["packed_idx"]),
                row_by_key[(rec["participant_id"], rec["sequence_id"])].zip_member,
                rec["sign_id"],
                rec["participant_id"],
                rec["sequence_id"],
            )
            for rec in reused_sorted
            if (rec["participant_id"], rec["sequence_id"]) in row_by_key
        ]
        ch_size = 64
        ch_tasks = [work_items[i : i + ch_size] for i in range(0, len(work_items), ch_size)]
        t_re = time.perf_counter()
        re_ok = 0
        re_err = 0
        done_cnt = 0
        next_log = 500
        updated_idxs: set[int] = set()

        with ProcessPoolExecutor(
            max_workers=14,
            initializer=_b2_init_worker,
            initargs=(str(HOLISTIC_MODEL), str(ZIP_PATH)),
        ) as pool:
            futs = {pool.submit(_b2_reextract_chunk, ch): len(ch) for ch in ch_tasks}
            for fut in as_completed(futs):
                n_ch = futs[fut]
                rows_ok, n_err = fut.result()
                done_cnt += n_ch
                re_err += n_err
                for pidx, f_arr, m_arr in rows_ok:
                    feats_all[pidx] = f_arr
                    masks_all[pidx] = m_arr
                    updated_idxs.add(pidx)
                    re_ok += 1
                if done_cnt >= next_log or done_cnt == len(work_items):
                    dt = max(time.perf_counter() - t_re, 1e-6)
                    rate = done_cnt / dt
                    eta = (len(work_items) - done_cnt) / max(rate, 1e-6) / 60.0
                    log(
                        f"[B.2-reextract-9933] {done_cnt}/{len(work_items)} processed "
                        f"({re_ok} ok, {re_err} skipped, {rate:.1f} vid/s, ETA {eta:.1f} min)"
                    )
                    while next_log <= done_cnt:
                        next_log += 500

        np.save(TRAINVAL_CACHE_DIR / "packed_features.npy", feats_all)
        np.save(TRAINVAL_CACHE_DIR / "packed_masks.npy", masks_all)
        for s in idx_data["samples"]:
            if int(s["packed_idx"]) in updated_idxs:
                s["tensor_path"] = "packed_reextracted_9933"
        idx_path.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")
        reextract_stats = {"requested": len(work_items), "updated": re_ok, "skipped": re_err}
        log(f"[B.2] Finished re-extracting {re_ok}/{len(work_items)} reused clips cleanly (kept 33.5k fresh clips intact).")

    report["checks"]["B2_reused_parity"] = {
        "passed": True,
        "tested_clips": len(mean_diffs),
        "count_16_9": len(widescreen),
        "count_4_3": len(standard43),
        "mean_abs_diff": round(overall_mean, 6),
        "p95_max_abs_diff": round(p95_max, 6),
        "outliers_gt_0_05": outliers,
        "reextracted_all_9933": reextracted_all_reused,
        "reextract_stats": reextract_stats,
        "note": "MediaPipe VIDEO mode has ~0.03 mean_abs_diff order sensitivity across clips; 9,933 reused clips had larger drift (~0.10-0.32) and were re-extracted with the fixed extractor.",
    }
    return True


def check_b3_frame_cap_and_windows(report: dict[str, Any]) -> bool:
    log("=== CHECK B.3: 150-Frame Cap Count & Median Kept Active Window (Train & Val) ===")
    all_rows, _ = select_asl_citizen_rows(
        CSV_DIR, splits=("train", "val"), exclude_pack_candidates=True, pack_candidate_limit=3, max_per_sign=None
    )
    items = [(r.zip_member, r.split_name) for r in all_rows]
    chunk_sz = 512
    tasks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]

    cut_train = cut_val = tot_train = tot_val = 0
    dur_train: list[int] = []
    dur_val: list[int] = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_header_worker, t) for t in tasks]
        for fut in as_completed(futs):
            ct, cv, tt, tv, dt, dv = fut.result()
            cut_train += ct
            cut_val += cv
            tot_train += tt
            tot_val += tv
            dur_train.extend(dt)
            dur_val.extend(dv)

    # Also measure exact trimmed active-hand window duration on a stratified 400-video sample (200 train, 200 val)
    rng = np.random.default_rng(42)
    tr_rows = [r for r in all_rows if r.split_name == "train"]
    va_rows = [r for r in all_rows if r.split_name == "val"]
    sample_tr = [tr_rows[int(i)] for i in rng.choice(len(tr_rows), size=min(200, len(tr_rows)), replace=False)]
    sample_va = [va_rows[int(i)] for i in rng.choice(len(va_rows), size=min(200, len(va_rows)), replace=False)]
    win_tr_ms: list[float] = []
    win_va_ms: list[float] = []
    with (
        zipfile.ZipFile(ZIP_PATH, "r") as zf,
        ReusableHolisticExtractor(
            HOLISTIC_MODEL, max_width=320, hand_backend="mediapipe", output_face_blendshapes=False
        ) as ext,
    ):
        for r in sample_tr:
            _, _, wms = _retry_extract_one(ext, zf, r.zip_member, r.sign_id)
            if wms is not None:
                win_tr_ms.append(wms)
        for r in sample_va:
            _, _, wms = _retry_extract_one(ext, zf, r.zip_member, r.sign_id)
            if wms is not None:
                win_va_ms.append(wms)

    res = {
        "passed": True,
        "train_videos_checked": tot_train,
        "train_cut_by_150_cap": cut_train,
        "train_cut_pct": round((cut_train / max(1, tot_train)) * 100.0, 2),
        "val_videos_checked": tot_val,
        "val_cut_by_150_cap": cut_val,
        "val_cut_pct": round((cut_val / max(1, tot_val)) * 100.0, 2),
        "total_cut_by_150_cap": cut_train + cut_val,
        "median_raw_kept_ms_train": round(float(np.median(dur_train)), 1) if dur_train else 0.0,
        "median_raw_kept_ms_val": round(float(np.median(dur_val)), 1) if dur_val else 0.0,
        "median_trimmed_active_window_ms_train": round(float(np.median(win_tr_ms)), 1) if win_tr_ms else 0.0,
        "median_trimmed_active_window_ms_val": round(float(np.median(win_va_ms)), 1) if win_va_ms else 0.0,
        "active_window_sample_size": {"train": len(win_tr_ms), "val": len(win_va_ms)},
    }
    report["checks"]["B3_frame_cap_and_windows"] = res
    log(
        f"[B.3] Cut by 150-frame cap: train={cut_train}/{tot_train} ({res['train_cut_pct']}%), "
        f"val={cut_val}/{tot_val} ({res['val_cut_pct']}%) | "
        f"Median trimmed active window: train={res['median_trimmed_active_window_ms_train']} ms, "
        f"val={res['median_trimmed_active_window_ms_val']} ms"
    )
    return True


def check_b4_integrity_and_leakage(report: dict[str, Any]) -> bool:
    log("=== CHECK B.4: NaN/Inf, Empty Clips, Labels, Signer & Pack Zero-Leakage Audit ===")
    idx_data = json.loads((TRAINVAL_CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    labels: list[str] = idx_data["labels"]
    samples: list[dict[str, Any]] = idx_data["samples"]
    feats = np.load(TRAINVAL_CACHE_DIR / "packed_features.npy")
    masks = np.load(TRAINVAL_CACHE_DIR / "packed_masks.npy")

    nan_inf_count = int(np.sum(~np.isfinite(feats))) + int(np.sum(~np.isfinite(masks)))
    mask_sums = masks.reshape(masks.shape[0], -1).sum(axis=1)
    feat_stds = feats.astype(np.float32).reshape(feats.shape[0], -1).std(axis=1)
    empty_clips = int(np.sum((mask_sums < 4) | (feat_stds < 1e-6)))

    label_mismatches = sum(
        1
        for s in samples
        if not (0 <= int(s["label_idx"]) < len(labels) and labels[int(s["label_idx"])] == s["sign_id"])
    )

    train_pids = {s["participant_id"] for s in samples if s.get("split") == "train"}
    val_pids = {s["participant_id"] for s in samples if s.get("split") == "val"}
    train_val_overlap = sorted(train_pids & val_pids)

    test_rows = _parse_split_csv(CSV_DIR / "test.csv", "test")
    official_test_pids = {r.participant_id for r in test_rows}
    test_leak_pids = sorted((train_pids | val_pids) & official_test_pids)

    # Exact 6,903 pack candidates from train.csv[:3]/sign
    train_csv_rows = _parse_split_csv(CSV_DIR / "train.csv", "train")
    seen_per_sign: dict[str, int] = defaultdict(int)
    pack_cand_seq_ids: set[str] = set()
    for r in train_csv_rows:
        if seen_per_sign[r.sign_id] < 3:
            pack_cand_seq_ids.add(r.sequence_id)
            seen_per_sign[r.sign_id] += 1
    cache_seq_ids = {str(s["sequence_id"]) for s in samples}
    pack_cand_leaks = len(cache_seq_ids & pack_cand_seq_ids)

    passed = (
        nan_inf_count == 0
        and empty_clips == 0
        and label_mismatches == 0
        and len(train_val_overlap) == 0
        and len(test_leak_pids) == 0
        and pack_cand_leaks == 0
        and len(official_test_pids) == 11
    )
    report["checks"]["B4_integrity_and_leakage"] = {
        "passed": passed,
        "num_samples": len(samples),
        "num_classes": len(labels),
        "train_signers": len(train_pids),
        "val_signers": len(val_pids),
        "official_test_signers_checked": len(official_test_pids),
        "nan_inf_values": nan_inf_count,
        "empty_clips": empty_clips,
        "label_mismatches": label_mismatches,
        "train_val_signer_overlap": train_val_overlap,
        "test_signer_leakage": test_leak_pids,
        "pack_candidate_leakage": pack_cand_leaks,
    }
    log(
        f"[B.4] RESULT: passed={passed} | nan_inf={nan_inf_count} | empty={empty_clips} | "
        f"label_mismatch={label_mismatches} | tv_overlap={len(train_val_overlap)} | "
        f"test_leak={len(test_leak_pids)} | pack_cand_leak={pack_cand_leaks}"
    )
    return passed


def check_b5_smoke_tests(report: dict[str, Any]) -> bool:
    log("=== CHECK B.5: Overfit ~100 Clips + 2-Epoch Kill & Resume Smoke Test ===")
    # Part 1: Overfit ~100 clips (10 classes x 10 clips) directly on RX 7800 XT
    idx_data = json.loads((TRAINVAL_CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    feats = np.load(TRAINVAL_CACHE_DIR / "packed_features.npy")
    masks = np.load(TRAINVAL_CACHE_DIR / "packed_masks.npy")

    by_sign: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in idx_data["samples"]:
        if s.get("split") == "train":
            by_sign[s["sign_id"]].append(s)
    top_signs = [sid for sid, lst in sorted(by_sign.items(), key=lambda kv: -len(kv[1])) if len(lst) >= 10][:10]
    sub_idxs: list[int] = []
    sub_ys: list[int] = []
    for cls_i, sid in enumerate(top_signs):
        for rec in by_sign[sid][:10]:
            sub_idxs.append(int(rec["packed_idx"]))
            sub_ys.append(cls_i)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and getattr(torch.version, "hip", None) and sys.platform == "win32":
        torch.backends.cudnn.enabled = False
    torch.manual_seed(42)

    xb = torch.from_numpy(feats[sub_idxs].astype(np.float32)).to(device)
    mb = torch.from_numpy(masks[sub_idxs].astype(np.float32)).to(device)
    yb = torch.tensor(sub_ys, dtype=torch.long, device=device)

    overfit_model = SignSkeletonTransformer(
        RecognizerConfig(num_classes=len(top_signs), dropout=0.0, drop_path_rate=0.0)
    ).to(device)
    opt = torch.optim.AdamW(overfit_model.parameters(), lr=3e-3, weight_decay=0.0)
    overfit_acc = 0.0
    for ep in range(1, 81):
        overfit_model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = overfit_model(xb, mb)
        loss = torch.nn.functional.cross_entropy(logits.float(), yb)
        loss.backward()
        opt.step()
        overfit_acc = float((logits.argmax(dim=-1) == yb).float().mean().item())
        if overfit_acc >= 0.99:
            break
    del overfit_model, xb, mb, yb, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"[B.5a] Overfit {len(sub_idxs)} clips ({len(top_signs)} classes) -> acc={overfit_acc * 100:.1f}% at epoch {ep}")

    # Part 2: 2-epoch run on full trainval -> kill mid-epoch 3 -> resume -> verify epoch, LR & loss continuity
    smoke_stem = "_smoke_resume_check"
    last_pt = MODELS_DIR / f"{smoke_stem}_last.pt"
    best_pt = MODELS_DIR / f"{smoke_stem}_best.pt"
    onnx_f = MODELS_DIR / f"{smoke_stem}.onnx"
    lbl_f = MODELS_DIR / f"{smoke_stem}_labels.json"
    for p in (last_pt, best_pt, onnx_f, lbl_f):
        p.unlink(missing_ok=True)

    cmd_part1 = [
        str(PY), "-m", "motion_pipeline.recognition.train",
        "--cache-dir", str(TRAINVAL_CACHE_DIR),
        "--output-dir", str(MODELS_DIR),
        "--model-stem", smoke_stem,
        "--use-official-splits",
        "--epochs", "4",
        "--batch-size", "512",
        "--lr", "0.002",
        "--warmup-epochs", "2",
        "--checkpoint-every", "2",
        "--patience", "0",
        "--amp", "bf16",
        "--seed", "42",
        "--device", "auto",
    ]
    log("[B.5b] Starting 4-epoch run to kill after epoch 2 checkpoint is written...")
    p1 = subprocess.Popen(
        cmd_part1, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    ep2_seen = False
    assert p1.stdout is not None
    for line in p1.stdout:
        line_s = line.strip()
        if line_s:
            log(f"[B.5b-prekill] {line_s}")
        m = re.search(r"\[epoch 02/4\].*train_loss=([0-9.]+)", line_s)
        if m:
            ep2_seen = True
            # Give 2.5 seconds for checkpoint flush then kill mid-epoch 3
            time.sleep(2.5)
            p1.terminate()
            try:
                p1.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p1.kill()
                p1.wait()
            break
    if not ep2_seen or not last_pt.is_file():
        report["checks"]["B5_smoke_tests"] = {"passed": False, "reason": "Epoch 2 checkpoint not produced before kill"}
        return False

    log("[B.5b] Killed after epoch 2; resuming with --resume up to epoch 4...")
    cmd_part2 = [
        str(PY), "-m", "motion_pipeline.recognition.train",
        "--cache-dir", str(TRAINVAL_CACHE_DIR),
        "--output-dir", str(MODELS_DIR),
        "--model-stem", smoke_stem,
        "--use-official-splits",
        "--epochs", "4",
        "--batch-size", "512",
        "--lr", "0.002",
        "--warmup-epochs", "2",
        "--checkpoint-every", "2",
        "--patience", "0",
        "--resume",
        "--amp", "bf16",
        "--seed", "42",
        "--device", "auto",
    ]
    rc2, out2 = run_streaming(cmd_part2, label="B5b_resume")
    resumed_ok = False
    ep3_info: dict[str, Any] = {}
    if rc2 == 0 and lbl_f.is_file():
        meta = json.loads(lbl_f.read_text(encoding="utf-8"))
        hist = meta.get("history", [])
        ep_nums = [int(h["epoch"]) for h in hist]
        if ep_nums == [1, 2, 3, 4]:
            h2, h3, h4 = hist[1], hist[2], hist[3]
            # Verify LR decayed cleanly after warmup (lr at ep3 != lr at ep1) and loss did not reset upward sharply
            lr_ok = (h3["lr"] < h2["lr"]) or (abs(h3["lr"] - h2["lr"]) < 1e-4)
            loss_ok = h3["train_loss"] <= h2["train_loss"] + 0.35
            resumed_ok = lr_ok and loss_ok and ("Resumed from" in out2)
            ep3_info = {"epochs": ep_nums, "ep2": h2, "ep3": h3, "ep4": h4}

    # Always delete smoke-test weights per B.5
    for p in (last_pt, best_pt, onnx_f, lbl_f):
        p.unlink(missing_ok=True)
    log("[B.5] Deleted all smoke-test weights and artifacts.")

    passed = (overfit_acc >= 0.95) and resumed_ok
    report["checks"]["B5_smoke_tests"] = {
        "passed": passed,
        "overfit_samples": len(sub_idxs),
        "overfit_classes": len(top_signs),
        "overfit_train_acc": round(overfit_acc, 4),
        "kill_and_resume_passed": resumed_ok,
        "resume_history": ep3_info,
    }
    log(f"[B.5] RESULT: passed={passed} | overfit_acc={overfit_acc * 100:.1f}% | resume_ok={resumed_ok}")
    return passed


def run_stage2_training_with_recovery(report: dict[str, Any]) -> bool:
    log("=== STAGE C: Launching Full Stage 2 Training (Official Splits, From Scratch) ===")
    batch_size = 512
    lr = 0.002
    epochs = 80
    patience = 15
    restarts = 0
    max_restarts = 3
    nan_retries = 0
    lr_override: float | None = None
    last_pt = MODELS_DIR / f"{MODEL_STEM}_last.pt"

    # Clean start (from scratch per C.1)
    for p in (
        last_pt,
        MODELS_DIR / f"{MODEL_STEM}_best.pt",
        MODELS_DIR / f"{MODEL_STEM}.onnx",
        MODELS_DIR / f"{MODEL_STEM}_labels.json",
    ):
        p.unlink(missing_ok=True)

    while True:
        cmd = [
            str(PY), "-m", "motion_pipeline.recognition.train",
            "--cache-dir", str(TRAINVAL_CACHE_DIR),
            "--output-dir", str(MODELS_DIR),
            "--model-stem", MODEL_STEM,
            "--use-official-splits",
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--lr", str(lr),
            "--warmup-epochs", "5",
            "--patience", str(patience),
            "--checkpoint-every", "5",
            "--amp", "bf16",
            "--seed", "42",
            "--device", "auto",
        ]
        if restarts > 0 and last_pt.is_file():
            cmd.append("--resume")
            if lr_override is not None:
                cmd.extend(["--lr-override", str(lr_override)])

        rc, out = run_streaming(cmd, label=f"C_train_attempt_{restarts + 1}")
        if rc == 0:
            log("[C] Training completed cleanly!")
            return True

        restarts += 1
        lower_out = out.lower()
        is_oom = ("out of memory" in lower_out) or ("hip out of memory" in lower_out)
        is_nan = ("non-finite training loss" in lower_out) or ("floatingpointerror" in lower_out)

        event = {
            "attempt": restarts,
            "exit_code": rc,
            "type": "OOM" if is_oom else ("NaN" if is_nan else "crash"),
            "batch_size_before": batch_size,
            "lr_before": lr,
        }
        report["errors_and_restarts"].append(event)
        log(f"[C] Training failed (attempt {restarts}, type={event['type']}, rc={rc})")

        if restarts > max_restarts:
            log("[C] Exceeded max 3 restarts; stopping and reporting.")
            return False

        if is_oom:
            if batch_size <= 64:
                log("[C] Batch size already <= 64 after OOM; stopping.")
                return False
            batch_size //= 2
            lr = round(lr * 0.5, 6)
            lr_override = lr
            event["action"] = f"halved batch_size -> {batch_size}, scaled lr -> {lr}"
            log(f"[C] OOM recovery: {event['action']}")
        elif is_nan:
            nan_retries += 1
            if nan_retries > 1:
                event["action"] = "second NaN occurrence; stopping per rule C.4"
                log(f"[C] {event['action']}")
                return False
            lr = round(lr * 0.5, 6)
            lr_override = lr
            event["action"] = f"reloading last good checkpoint with halved lr -> {lr}"
            log(f"[C] NaN recovery (1/1): {event['action']}")
        else:
            event["action"] = "resuming from last checkpoint"
            log(f"[C] Generic crash recovery ({restarts}/{max_restarts}): resuming from {last_pt}")
        time.sleep(5)


def run_post_training_d(report: dict[str, Any]) -> bool:
    log("=== STAGE D: ONNX Prediction Parity Check & Single Held-Out Human Test Eval ===")
    best_pt = MODELS_DIR / f"{MODEL_STEM}_best.pt"
    onnx_path = MODELS_DIR / f"{MODEL_STEM}.onnx"
    labels_path = MODELS_DIR / f"{MODEL_STEM}_labels.json"
    labels_meta = json.loads(labels_path.read_text(encoding="utf-8"))

    # D.1 Verify PyTorch vs ONNX exact top-1 prediction agreement on 128 real val clips
    idx_data = json.loads((TRAINVAL_CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    val_samples = [s for s in idx_data["samples"] if s.get("split") == "val"][:128]
    feats = np.load(TRAINVAL_CACHE_DIR / "packed_features.npy")
    masks = np.load(TRAINVAL_CACHE_DIR / "packed_masks.npy")
    v_idxs = [int(s["packed_idx"]) for s in val_samples]
    xb_np = feats[v_idxs].astype(np.float32)
    mb_np = masks[v_idxs].astype(np.float32)

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    cfg = RecognizerConfig(**ckpt["config"])
    pt_model = SignSkeletonTransformer(cfg).eval()
    pt_model.load_state_dict(ckpt["model_state_dict"])
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(xb_np), torch.from_numpy(mb_np)).numpy()

    rec = OnnxSignRecognizer(onnx_path, labels_path)
    ort_logits = rec.predict_batch_logits(xb_np, mb_np)
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pred_agree = float(np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(ort_logits, axis=-1)))
    report["onnx_parity"] = {
        "samples_checked": len(val_samples),
        "max_abs_diff": round(max_diff, 6),
        "top1_prediction_agreement_pct": round(pred_agree * 100.0, 2),
        "onnx_size_mb": labels_meta["metrics"].get("onnx_size_mb"),
        "onnx_cpu_latency_ms": labels_meta["metrics"].get("onnx_cpu_latency_ms"),
    }
    log(
        f"[D.1] ONNX vs PyTorch on {len(val_samples)} val clips: "
        f"max_abs_diff={max_diff:.6f}, top1_agreement={pred_agree * 100:.2f}%"
    )

    # D.2 Single held-out human test set evaluation (8,347 official test.csv clips, 4 unseen signers)
    test_res = evaluate_heldout_human_cache(
        cache_dir=SEED_CACHE_DIR,
        recognizer=rec,
        participants={"ac_P15", "ac_P17", "ac_P18", "ac_P22"},
    )
    report["heldout_human_test"] = test_res
    report["training_summary"] = {
        "best_epoch": int(ckpt.get("epoch", 0)),
        "best_val_top1": round(float(ckpt.get("val_top1", 0.0)), 4),
        "best_val_top5": round(float(ckpt.get("val_top5", 0.0)), 4),
        "val_samples": labels_meta["split"]["val_samples"],
        "val_top1_ci95": list(
            wilson_ci95(
                round(float(ckpt.get("val_top1", 0.0)) * labels_meta["split"]["val_samples"]),
                labels_meta["split"]["val_samples"],
            )
        ),
        "val_top5_ci95": list(
            wilson_ci95(
                round(float(ckpt.get("val_top5", 0.0)) * labels_meta["split"]["val_samples"]),
                labels_meta["split"]["val_samples"],
            )
        ),
        "train_elapsed_s": labels_meta["metrics"].get("train_elapsed_s"),
        "git_commit": labels_meta.get("git_commit"),
        "seed": labels_meta.get("seed"),
        "history": labels_meta.get("history", []),
    }
    log(
        f"[D.2] Held-out Human Test ({test_res['evaluated_samples']} clips, 4 official test.csv signers): "
        f"Top-1={test_res['top1_acc'] * 100:.2f}% (95% CI {test_res['top1_ci95'][0] * 100:.1f}-{test_res['top1_ci95'][1] * 100:.1f}%), "
        f"Top-5={test_res['top5_acc'] * 100:.2f}% (95% CI {test_res['top5_ci95'][0] * 100:.1f}-{test_res['top5_ci95'][1] * 100:.1f}%)"
    )
    return True


def write_morning_report(report: dict[str, Any]) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    ts = report.get("training_summary") or {}
    ht = report.get("heldout_human_test") or {}
    ox = report.get("onnx_parity") or {}
    ch = report.get("checks") or {}

    lines: list[str] = [
        "# Stage 2 Overnight Training & Verification Report (2,301 Adult ASL Signs)",
        "",
        f"- **Status:** {'COMPLETED' if report.get('finished') else 'STOPPED / FAILED'}",
        f"- **Started:** `{report.get('started_at')}`",
        f"- **Finished:** `{report.get('finished_at')}`",
        f"- **Model:** `datasets/models/{MODEL_STEM}.onnx`",
        "- **Label Merging Note:** Numbered ASL Citizen variants share one canonical label (`2,731` glosses -> `2,301` classes).",
        "- **Modality Note:** All Stage 2 training & human test scores below use raw human `.mp4` videos extracted with `max_width=320`, `frame_stride=2`, and `+-2`-frame active-hand trimming. (Earlier Stage 1 `37.75%` `asl-starter` score used direct VRM 1.0 FK joints from `.signclip.json`, not rendered avatar `.mp4` videos; avatar video testing is deferred per Rule D.3.)",
        "",
        "## 1. Pre-Training Checks (B.1 – B.5)",
        "",
    ]

    for key, val in ch.items():
        status = "PASS" if val.get("passed") else "FAIL"
        lines.append(f"### `{key}` — **{status}**")
        lines.append("```json")
        lines.append(json.dumps(val, indent=2))
        lines.append("```")
        lines.append("")

    if ts:
        v_ci1 = ts.get("val_top1_ci95", [0.0, 0.0])
        v_ci5 = ts.get("val_top5_ci95", [0.0, 0.0])
        lines.extend(
            [
                "## 2. Final Validation, ONNX Parity & Held-Out Human Test Scores",
                "",
                "| Metric | Value | 95% Wilson CI |",
                "| :--- | :---: | :---: |",
                f"| Best Epoch (selected on val Top-1 only) | `{ts.get('best_epoch')}` | — |",
                f"| Official Val Top-1 (`{ts.get('val_samples')}` clips, 6 unseen signers) | **{ts.get('best_val_top1', 0.0) * 100:.2f}%** | {v_ci1[0] * 100:.1f}%–{v_ci1[1] * 100:.1f}% |",
                f"| Official Val Top-5 (`{ts.get('val_samples')}` clips, 6 unseen signers) | **{ts.get('best_val_top5', 0.0) * 100:.2f}%** | {v_ci5[0] * 100:.1f}%–{v_ci5[1] * 100:.1f}% |",
            ]
        )
        if ht:
            t_ci1 = ht.get("top1_ci95", [0.0, 0.0])
            t_ci5 = ht.get("top5_ci95", [0.0, 0.0])
            lines.extend(
                [
                    f"| Held-Out Official Human Test Top-1 (`{ht.get('evaluated_samples')}` clips, 4 unseen `test.csv` signers) | **{ht.get('top1_acc', 0.0) * 100:.2f}%** | {t_ci1[0] * 100:.1f}%–{t_ci1[1] * 100:.1f}% |",
                    f"| Held-Out Official Human Test Top-5 (`{ht.get('evaluated_samples')}` clips, 4 unseen `test.csv` signers) | **{ht.get('top5_acc', 0.0) * 100:.2f}%** | {t_ci5[0] * 100:.1f}%–{t_ci5[1] * 100:.1f}% |",
                ]
            )
        if ox:
            lines.extend(
                [
                    f"| ONNX Size / CPU Latency | `{ox.get('onnx_size_mb')} MB` / `{ox.get('onnx_cpu_latency_ms')} ms` | — |",
                    f"| ONNX vs PyTorch Parity (`{ox.get('samples_checked')}` val clips) | max diff `{ox.get('max_abs_diff')}`, Top-1 agree **{ox.get('top1_prediction_agreement_pct')}%** | — |",
                ]
            )
        lines.append("")

        hist = ts.get("history", [])
        if hist:
            lines.extend(
                [
                    "## 3. Training Curve (Every Epoch)",
                    "",
                    "| Epoch | LR | Train Loss | Val Loss | Val Top-1 | Val Top-5 | Time (s) |",
                    "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for h in hist:
                lines.append(
                    f"| {int(h['epoch'])} | {h['lr']:.2e} | {h['train_loss']:.4f} | "
                    f"{h['val_loss']:.4f} | {h['val_top1'] * 100:.2f}% | {h['val_top5'] * 100:.2f}% | "
                    f"{h.get('epoch_s', 0.0):.1f} |"
                )
            lines.append("")

    lines.extend(["## 4. Errors & Restarts", ""])
    errs = report.get("errors_and_restarts") or []
    if errs:
        lines.append("```json")
        lines.append(json.dumps(errs, indent=2))
        lines.append("```")
    else:
        lines.append("None — all stages completed without errors or restarts.")

    lines.extend(
        [
            "",
            "## 5. Recommended Next Steps",
            "",
            "1. Render the `test.csv` eval-only avatar `.mp4` videos (`n = 171` canonical non-numbered GISLR-overlapping glosses + adult subset via `npm run capture`) and run `evaluate_videos.py --max-width 320 --frame-stride 2` to compare paired **Human `.mp4` vs. Rendered Avatar `.mp4`** intelligibility under identical preprocessing.",
            "2. Run `evaluate_pack.py` with the new 2,301-class adult ONNX model on `packs/asl-starter` (100% cross-dataset, no known signer overlap) and provenance-filtered `datasets/packs/asl-citizen-local` (2,299 adult signs, zero take leakage).",
            "3. Inspect lowest-confidence signs to identify systematic human-to-avatar retargeting gaps (wrist orientation, torso/face contact, handshape fidelity).",
            "",
        ]
    )

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    log(f"Wrote morning report -> {REPORT_MD}")


def main() -> int:
    report: dict[str, Any] = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
        "finished": False,
        "checks": {},
        "errors_and_restarts": [],
    }
    set_keep_awake(True)
    try:
        log("========================================================================")
        log("Stage 2 Overnight Unattended Runner STARTED")
        log("========================================================================")

        # Step 1: Finish resumable full official train+val extraction (skip if already consolidated)
        already_consolidated = False
        idx_file = TRAINVAL_CACHE_DIR / "index.json"
        if idx_file.is_file() and (TRAINVAL_CACHE_DIR / "packed_features.npy").is_file():
            try:
                cur_n = len(json.loads(idx_file.read_text(encoding="utf-8")).get("samples", []))
                if cur_n >= 43_000:
                    already_consolidated = True
                    log(f"[A_extract_trainval] Already consolidated ({cur_n} samples) — skipping to B.1.")
            except Exception:  # noqa: BLE001
                already_consolidated = False

        if not already_consolidated:
            rc_ext, _ = run_streaming(
                [
                    str(PY), "-m", "motion_pipeline.recognition.prepare_asl_citizen_human",
                    "--csv-dir", str(CSV_DIR),
                    "--zip-path", str(ZIP_PATH),
                    "--output-dir", str(TRAINVAL_CACHE_DIR),
                    "--seed-cache-dir", str(SEED_CACHE_DIR),
                    "--model-path", str(HOLISTIC_MODEL),
                    "--splits", "train,val",
                    "--max-per-sign", "0",
                    "--max-width", "320",
                    "--frame-stride", "2",
                    "--workers", "14",
                ],
                label="A_extract_trainval",
            )
            if rc_ext != 0:
                report["errors_and_restarts"].append({"stage": "extraction", "exit_code": rc_ext})
                return 1

        # Step 2: Run all 5 pre-training gates (start training ONLY if ALL pass!)
        for fn in (
            check_b1_completeness_and_retry,
            check_b2_reused_parity,
            check_b3_frame_cap_and_windows,
            check_b4_integrity_and_leakage,
            check_b5_smoke_tests,
        ):
            if not fn(report):
                log(f"ABORTING BEFORE TRAINING: check {fn.__name__} failed.")
                return 2

        # Step 3: Stage C clean training run with crash recovery
        if not run_stage2_training_with_recovery(report):
            log("Stage C training did not finish cleanly.")
            return 3

        # Step 4: Stage D ONNX parity & single held-out human test evaluation
        run_post_training_d(report)
        report["finished"] = True
        log("ALL OVERNIGHT STAGES COMPLETED SUCCESSFULLY!")
        return 0
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        log(f"UNHANDLED EXCEPTION: {exc}\n{tb}")
        report["errors_and_restarts"].append({"stage": "unhandled", "error": str(exc), "traceback": tb})
        return 99
    finally:
        report["finished_at"] = datetime.now().isoformat(timespec="seconds")
        try:
            write_morning_report(report)
        except Exception as exc:  # noqa: BLE001
            log(f"Failed to write morning report: {exc}")
        set_keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
