"""Selective HTTP-Range importer for Microsoft Research ASL Citizen (2,731 ASL signs).

License safety:
- ASL Citizen is released by Microsoft Research for NON-COMMERCIAL research/educational use only.
- Output packs MUST live inside the gitignored `datasets/` directory and MUST NEVER be committed
  to the public MIT GitHub repository.
- Uses HTTP `Range` requests (`remotezip`) to stream only 1-2 short `.mp4` videos per sign
  (~1.5 GB total instead of the full 45.9 GB archive), extracts 3D holistic landmarks + 52 ARKit
  blendshapes via MediaPipe Tasks, retargets to VRM 1.0, validates canonical FK QC, and deletes
  the temporary `.mp4` immediately.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sign_dsl import LexiconEntry, PackManifest, SignClip

from ..biomechanical_qc import measure_clip_geometry, validate_sign_clip
from ..build_pack import merge_pack_into_target
from ..extract_pose import ReusableHolisticExtractor
from ..retarget_vrm import retarget_pose_sequence_to_vrm
from ..synonym_enrichment import enrich_manifest_aliases

ASL_CITIZEN_ZIP_URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
_SIGN_ID_CLEAN_RE = re.compile(r"[^A-Z0-9]+")
_TRAILING_VARIANT_RE = re.compile(r"^([A-Z_]+?)(\d+)$")

_WORKER_EXTRACTOR: ReusableHolisticExtractor | None = None


def normalize_asl_citizen_gloss(raw_gloss: str) -> tuple[str, list[str]]:
    """Normalize an ASL Citizen gloss into a canonical sign_id + clean English aliases."""
    cleaned = raw_gloss.strip()
    upper = _SIGN_ID_CLEAN_RE.sub("_", cleaned.upper()).strip("_")
    if not upper:
        return "", []

    aliases: set[str] = set()
    # Strip variant suffix digits (e.g., SOCCER2 -> soccer, RUN1 -> run) for natural English lookup
    m = _TRAILING_VARIANT_RE.match(upper)
    base_word = (m.group(1) if m else upper).replace("_", " ").strip().lower()
    if base_word:
        aliases.add(base_word)
    raw_lower = upper.replace("_", " ").strip().lower()
    if raw_lower:
        aliases.add(raw_lower)
    return upper, sorted(aliases)


def parse_asl_citizen_csv(csv_text: str) -> dict[str, list[str]]:
    """Group ASL Citizen video archive paths by canonical sign_id."""
    grouped: dict[str, list[str]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_gloss = (row.get("Gloss") or row.get("gloss") or "").strip()
        video_file = (row.get("Video file") or row.get("video_file") or "").strip()
        if not raw_gloss or not video_file:
            continue
        sign_id, _ = normalize_asl_citizen_gloss(raw_gloss)
        if not sign_id:
            continue
        # Prefer primary variant (without trailing digit) when a numbered duplicate exists
        m = _TRAILING_VARIANT_RE.match(sign_id)
        canonical_id = m.group(1).strip("_") if m else sign_id
        if not canonical_id:
            canonical_id = sign_id
        zip_member = (
            video_file
            if video_file.startswith("ASL_Citizen/")
            else f"ASL_Citizen/videos/{video_file}"
        )
        bucket = grouped.setdefault(canonical_id, [])
        if zip_member not in bucket:
            bucket.append(zip_member)
    return grouped


def _init_worker(model_asset_path: str, max_width: int, hand_backend: str) -> None:
    global _WORKER_EXTRACTOR
    # Suppress verbose MediaPipe C++ logs in worker processes
    os.environ.setdefault("GLOG_minloglevel", "2")
    _WORKER_EXTRACTOR = ReusableHolisticExtractor(
        Path(model_asset_path),
        max_width=max_width,
        hand_backend=hand_backend,
    )


def _extract_sign_worker(
    task: tuple[str, list[tuple[str, bytes]], str, int],
) -> tuple[str, str | None, int, str | None, str | None]:
    """Worker function: try candidate videos in order until one passes VRM 1.0 QC.

    Returns `(sign_id, clip_path, duration_ms, error, member)`, where `member` is the archive path
    of the take that was kept, so repairs and evaluations can tell which take a clip came from.
    """
    sign_id, candidates, out_clip_path, min_duration_ms = task
    assert _WORKER_EXTRACTOR is not None

    last_err = "no candidates"
    best_fallback: tuple[tuple[bool, bool, float, float], SignClip, str] | None = None
    for member, blob in candidates:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tf.write(blob)
            tmp_path = Path(tf.name)
        try:
            seq = _WORKER_EXTRACTOR.extract(
                tmp_path,
                sign_id=sign_id,
                language="ASL",
                license_id="MS-RESEARCH-NONCOMMERCIAL",
            )
            clip = retarget_pose_sequence_to_vrm(seq)
            if clip.duration_ms < min_duration_ms or clip.stroke is None:
                last_err = f"short/no-stroke ({clip.duration_ms}ms)"
                continue
            qc = validate_sign_clip(clip)
            if not qc.passed:
                last_err = "; ".join(i.code for i in qc.issues if i.severity == "error")
                continue

            stroke_dur = clip.stroke.end_ms - clip.stroke.start_ms
            geom = measure_clip_geometry(clip)
            # Accept immediately if clip meets strict quality targets (no torso graze, >=65% hand coverage)
            is_clean = (
                250 <= stroke_dur <= 2900
                and geom.max_palm_speed_m_s <= 4.0
                and geom.max_forearm_torso_pen_m <= 0.015
                and geom.active_hand_stroke_coverage >= 0.65
            )
            if is_clean:
                payload = clip.model_dump(mode="json", exclude_none=True)
                Path(out_clip_path).write_text(
                    json.dumps(payload, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                )
                return sign_id, out_clip_path, clip.duration_ms, None, member

            rank = (
                250 <= stroke_dur <= 2900,
                geom.active_hand_stroke_coverage >= 0.50,
                -geom.max_forearm_torso_pen_m,
                geom.active_hand_stroke_coverage,
            )
            if best_fallback is None or rank > best_fallback[0]:
                best_fallback = (rank, clip, member)
        except (RuntimeError, ValueError, OSError) as exc:
            last_err = str(exc)
        finally:
            tmp_path.unlink(missing_ok=True)

    if best_fallback is not None:
        _, chosen, member = best_fallback
        payload = chosen.model_dump(mode="json", exclude_none=True)
        Path(out_clip_path).write_text(
            json.dumps(payload, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return sign_id, out_clip_path, chosen.duration_ms, None, member

    return sign_id, None, 0, last_err, None


PROVENANCE_FILE = "provenance.json"


def read_provenance(pack_dir: Path) -> dict[str, dict]:
    """Which ASL Citizen take each extracted clip came from (`provenance.json` next to the manifest)."""
    path = pack_dir / PROVENANCE_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_provenance(pack_dir: Path, provenance: dict[str, dict]) -> None:
    """Write the take record sorted by sign, so reruns give the same file."""
    path = pack_dir / PROVENANCE_FILE
    path.write_text(json.dumps(dict(sorted(provenance.items())), indent=1) + "\n", encoding="utf-8")


def _ensure_holistic_model(model_path: Path) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ASL Citizen] Downloading MediaPipe Holistic model -> {model_path} ...", flush=True)
    urllib.request.urlretrieve(HOLISTIC_MODEL_URL, model_path)
    return model_path


def _write_attribution(pack_dir: Path) -> None:
    (pack_dir / "ATTRIBUTION.md").write_text(
        "# Attribution & License Notice — ASL Citizen Local Research Pack\n\n"
        "This local language pack contains VRM 1.0 skeletal motion clips extracted from\n"
        "**ASL Citizen** (Desai et al., Microsoft Research, NeurIPS 2023 Datasets & Benchmarks).\n\n"
        "- **License:** Microsoft Research Data License Agreement — **Non-Commercial Research &\n"
        "  Educational Use Only**.\n"
        "- **Distribution:** Keep inside `datasets/packs/` (gitignored). Do NOT commit these\n"
        "  generated clips to public open-source repositories.\n",
        encoding="utf-8",
    )


def fetch_and_build_asl_citizen_pack(
    *,
    output_pack_dir: Path,
    cache_dir: Path,
    model_path: Path,
    merge_starter_dir: Path | None = None,
    pack_id: str = "asl-citizen-local",
    limit: int | None = None,
    candidates_per_sign: int = 2,
    workers: int = 4,
    batch_size: int = 24,
    skip_existing_in_starter: bool = True,
    min_duration_ms: int = 300,
    max_width: int = 640,
    hand_backend: str = "mediapipe",
) -> PackManifest:
    """Stream selected ASL Citizen videos over HTTP Range and build a VRM 1.0 local pack."""
    try:
        from remotezip import RemoteZip  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("remotezip is required: install with `uv pip install remotezip`") from exc

    _ensure_holistic_model(model_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = output_pack_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Load or fetch train.csv + val.csv metadata from Microsoft's ZIP over HTTP Range
    train_csv_cache = cache_dir / "train.csv"
    val_csv_cache = cache_dir / "val.csv"
    if not train_csv_cache.is_file():
        print("[ASL Citizen] Reading ZIP index & splits/train.csv via HTTP Range...", flush=True)
        with RemoteZip(ASL_CITIZEN_ZIP_URL) as zf:
            train_csv_cache.write_bytes(zf.read("ASL_Citizen/splits/train.csv"))
            val_csv_cache.write_bytes(zf.read("ASL_Citizen/splits/val.csv"))

    grouped = parse_asl_citizen_csv(train_csv_cache.read_text(encoding="utf-8"))
    if val_csv_cache.is_file():
        for sid, members in parse_asl_citizen_csv(val_csv_cache.read_text(encoding="utf-8")).items():
            bucket = grouped.setdefault(sid, [])
            for m in members:
                if m not in bucket:
                    bucket.append(m)

    starter_ids: set[str] = set()
    starter_compact_ids: set[str] = set()
    if skip_existing_in_starter and merge_starter_dir and (merge_starter_dir / "manifest.json").is_file():
        starter_manifest = PackManifest.model_validate_json(
            (merge_starter_dir / "manifest.json").read_text(encoding="utf-8")
        )
        starter_ids = {s.sign_id for s in starter_manifest.signs}
        starter_compact_ids = {s.sign_id.replace("_", "") for s in starter_manifest.signs}

    # Prioritize common clean single-word signs and avoid near-duplicates like THANKYOU vs THANK_YOU
    all_target_ids = sorted(
        (
            sid
            for sid in grouped
            if sid not in starter_ids and sid.replace("_", "") not in starter_compact_ids
        ),
        key=lambda sid: ("_" in sid, len(sid) > 9, sid),
    )
    if limit is not None:
        all_target_ids = all_target_ids[:limit]

    pending_ids = [sid for sid in all_target_ids if not (clips_dir / f"{sid}.signclip.json").is_file()]
    already_done = len(all_target_ids) - len(pending_ids)
    print(
        f"[ASL Citizen] Target: {len(all_target_ids)} signs "
        f"({already_done} cached, {len(pending_ids)} to extract with {workers} workers).",
        flush=True,
    )

    extracted_ok = 0
    extracted_fail = 0
    provenance = read_provenance(output_pack_dir)

    if pending_ids:
        with (
            RemoteZip(ASL_CITIZEN_ZIP_URL) as zf,
            ProcessPoolExecutor(
                max_workers=max(1, workers),
                initializer=_init_worker,
                initargs=(str(model_path), max_width, hand_backend),
            ) as pool,
        ):
            for start in range(0, len(pending_ids), batch_size):
                chunk = pending_ids[start : start + batch_size]
                tasks: list[tuple[str, list[tuple[str, bytes]], str, int]] = []
                for sid in chunk:
                    blobs: list[tuple[str, bytes]] = []
                    for member in grouped[sid][:candidates_per_sign]:
                        try:
                            blobs.append((member, zf.read(member)))
                        except (OSError, KeyError, RuntimeError) as exc:
                            print(f"[ASL Citizen] Download retry skipped {member}: {exc}", flush=True)
                    if blobs:
                        out_path = str(clips_dir / f"{sid}.signclip.json")
                        tasks.append((sid, blobs, out_path, min_duration_ms))

                futures = [pool.submit(_extract_sign_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    sid, out_path, _dur_ms, err, member = fut.result()
                    if out_path is not None:
                        extracted_ok += 1
                        provenance[sid] = {
                            "take": member,
                            "take_index": grouped[sid].index(member) if member in grouped[sid] else None,
                            "max_width": max_width,
                            "hand_backend": hand_backend,
                        }
                    else:
                        extracted_fail += 1
                        print(f"[ASL Citizen] Skipped {sid}: {err}", flush=True)

                write_provenance(output_pack_dir, provenance)
                done_so_far = min(start + batch_size, len(pending_ids))
                print(
                    f"[ASL Citizen] Progress {done_so_far}/{len(pending_ids)} "
                    f"(ok={extracted_ok}, skipped={extracted_fail})",
                    flush=True,
                )

    # Assemble standalone ASL Citizen manifest from all valid clips on disk
    entries: list[LexiconEntry] = []
    for clip_file in sorted(clips_dir.glob("*.signclip.json")):
        clip = SignClip.model_validate_json(clip_file.read_text(encoding="utf-8"))
        _, aliases = normalize_asl_citizen_gloss(clip.sign_id)
        entries.append(
            LexiconEntry(
                sign_id=clip.sign_id,
                gloss=clip.sign_id.replace("_", " "),
                aliases=aliases or [clip.sign_id.lower()],
                tags=["asl-citizen", "asl", "deaf-native"],
                duration_ms=clip.duration_ms,
                clip_path=f"clips/{clip_file.name}",
            )
        )

    base_manifest = enrich_manifest_aliases(
        PackManifest(
            version="1.0",
            pack_id=pack_id,
            language="ASL",
            display_name=f"ASL Citizen Local Pack ({len(entries)} signs, Research Non-Commercial)",
            license="MS-RESEARCH-NONCOMMERCIAL",
            has_fingerspelling=True,
            signs=entries,
        )
    )
    (output_pack_dir / "manifest.json").write_text(
        json.dumps(base_manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    _write_attribution(output_pack_dir)

    # Optionally merge our CC-BY-4.0 starter/PopSign pack into this local super-pack (preserving PopSign clips)
    if merge_starter_dir and (merge_starter_dir / "manifest.json").is_file():
        merged = merge_pack_into_target(
            source_pack_dir=merge_starter_dir,
            target_pack_dir=output_pack_dir,
            prefer_source=False,
            compact_json=True,
        )
        # Restore accurate non-commercial research license metadata on the combined local pack
        final_manifest = merged.model_copy(
            update={
                "pack_id": pack_id,
                "display_name": f"ASL Full Local Pack ({len(merged.signs)} signs: PopSign + ASL Citizen)",
                "license": "MS-RESEARCH-NONCOMMERCIAL",
            }
        )
        (output_pack_dir / "manifest.json").write_text(
            json.dumps(final_manifest.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        _write_attribution(output_pack_dir)
        return final_manifest

    return base_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="youtube4all-fetch-asl-citizen",
        description=(
            "Stream selected ASL Citizen videos via HTTP Range and build a local gitignored VRM 1.0 pack."
        ),
    )
    parser.add_argument(
        "--accept-noncommercial-license",
        action="store_true",
        help="Confirm non-commercial research/educational use per Microsoft Research ASL Citizen terms.",
    )
    parser.add_argument(
        "--output-pack",
        type=Path,
        default=Path("../../datasets/packs/asl-citizen-local"),
        help="Output pack directory (MUST stay inside gitignored datasets/).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("../../datasets/asl-citizen"),
        help="Local cache for CSV splits.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("../../datasets/models/holistic_landmarker.task"),
        help="Path to MediaPipe holistic_landmarker.task bundle (auto-downloaded if missing).",
    )
    parser.add_argument(
        "--merge-starter",
        type=Path,
        default=Path("../../packs/asl-starter"),
        help="Merge with starter/PopSign pack into a single local super-pack.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of new signs (e.g. 50 or 500).")
    parser.add_argument("--candidates-per-sign", type=int, default=2, help="Max video retries per sign.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument(
        "--max-width",
        type=int,
        default=640,
        help="Downscale video width before inference (0 = native full resolution).",
    )
    parser.add_argument(
        "--hand-backend",
        choices=("mediapipe", "wilor"),
        default="mediapipe",
        help="Hand 3D landmark backend: 'mediapipe' (CPU) or 'wilor' (GPU MANO 3D hands via ROCm/CUDA).",
    )
    args = parser.parse_args(argv)

    if not args.accept_noncommercial_license:
        print(
            "ERROR: ASL Citizen is licensed by Microsoft Research for NON-COMMERCIAL research/educational use only.\n"
            "Re-run with --accept-noncommercial-license to acknowledge these terms and build inside datasets/.",
            file=sys.stderr,
        )
        return 2

    manifest = fetch_and_build_asl_citizen_pack(
        output_pack_dir=args.output_pack,
        cache_dir=args.cache_dir,
        model_path=args.model,
        merge_starter_dir=args.merge_starter,
        limit=args.limit,
        candidates_per_sign=args.candidates_per_sign,
        workers=args.workers,
        max_width=args.max_width,
        hand_backend=args.hand_backend,
    )
    print(
        f"[ASL Citizen] Built local pack '{manifest.pack_id}' with {len(manifest.signs)} signs -> {args.output_pack}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
