"""Selective PopSign ASL v1.0 / Kaggle GISLR downloader (fetches ~150 MB instead of 38 GB).

Downloads `train.csv` plus only `samples_per_sign` (default: 5) `.parquet` landmark files
for each of the 250 ASL signs from Kaggle competition `asl-signs` (PopSign ASL v1.0, CC BY 4.0),
then immediately invokes `build_popsign_pack` to generate a validated CC-BY-4.0 VRM 1.0 pack.

Prerequisites:
1. Accept the CC-BY-4.0 rules at https://www.kaggle.com/competitions/asl-signs/rules
2. Configure Kaggle credentials at `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`
   or `KAGGLE_API_TOKEN` env vars).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .popsign_parquet import build_popsign_pack


def _resolve_kaggle_bin() -> str:
    venv_kaggle = Path(sys.executable).parent / "kaggle"
    if venv_kaggle.is_file():
        return str(venv_kaggle)
    found = shutil.which("kaggle")
    if found:
        return found
    raise RuntimeError(
        "kaggle CLI not found. Install with: uv sync --extra popsign"
    )


def _run_kaggle_download(
    *,
    competition: str,
    remote_file: str,
    dest_dir: Path,
) -> Path:
    """Download a single file from a Kaggle competition via the `kaggle` CLI."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        _resolve_kaggle_bin(),
        "competitions",
        "download",
        "-c",
        competition,
        "-f",
        remote_file,
        "-p",
        str(dest_dir),
        "--quiet",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"kaggle download failed for '{remote_file}': {err}")

    expected = dest_dir / remote_file
    zipped = Path(f"{expected}.zip")
    if zipped.is_file():
        with zipfile.ZipFile(zipped, "r") as zf:
            zf.extractall(expected.parent)
        zipped.unlink(missing_ok=True)
    if not expected.is_file():
        # Fallback if kaggle placed the file directly in dest_dir without subdirs
        flat = dest_dir / Path(remote_file).name
        flat_zip = dest_dir / f"{Path(remote_file).name}.zip"
        if flat_zip.is_file():
            with zipfile.ZipFile(flat_zip, "r") as zf:
                zf.extractall(expected.parent)
            flat_zip.unlink(missing_ok=True)
        elif flat.is_file() and flat != expected:
            expected.parent.mkdir(parents=True, exist_ok=True)
            flat.rename(expected)
    if not expected.is_file():
        raise FileNotFoundError(f"Expected downloaded file not found: {expected}")
    return expected


def select_stratified_paths(
    train_csv_path: Path,
    *,
    samples_per_sign: int = 5,
    sign_limit: int | None = None,
) -> dict[str, list[str]]:
    """Pick up to `samples_per_sign` distinct-participant parquet paths per sign."""
    by_sign: dict[str, list[tuple[str, str]]] = {}
    with train_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sign = (row.get("sign") or "").strip()
            rel_path = (row.get("path") or "").strip()
            participant = (row.get("participant_id") or "").strip()
            if not sign or not rel_path:
                continue
            by_sign.setdefault(sign, []).append((participant, rel_path))

    selected: dict[str, list[str]] = {}
    for sign in sorted(by_sign.keys()):
        if sign_limit is not None and len(selected) >= sign_limit:
            break
        seen_participants: set[str] = set()
        picked: list[str] = []
        # Prefer diverse Deaf signers first
        for participant, rel_path in by_sign[sign]:
            if participant not in seen_participants:
                seen_participants.add(participant)
                picked.append(rel_path)
                if len(picked) >= samples_per_sign:
                    break
        # Fill remaining quota if fewer distinct participants exist
        if len(picked) < samples_per_sign:
            for _, rel_path in by_sign[sign]:
                if rel_path not in picked:
                    picked.append(rel_path)
                    if len(picked) >= samples_per_sign:
                        break
        selected[sign] = picked
    return selected


def fetch_and_build_popsign_pack(
    *,
    dataset_root: Path,
    output_pack_dir: Path,
    pack_id: str = "asl-popsign-250",
    samples_per_sign: int = 5,
    sign_limit: int | None = None,
    workers: int = 6,
) -> None:
    """Selectively download PopSign parquet samples from Kaggle and build a VRM 1.0 pack."""
    dataset_root.mkdir(parents=True, exist_ok=True)
    train_csv = dataset_root / "train.csv"
    if not train_csv.is_file():
        print("[PopSign] Downloading train.csv from Kaggle competition 'asl-signs'...")
        _run_kaggle_download(
            competition="asl-signs",
            remote_file="train.csv",
            dest_dir=dataset_root,
        )

    plan = select_stratified_paths(
        train_csv,
        samples_per_sign=samples_per_sign,
        sign_limit=sign_limit,
    )
    all_rel_paths = [p for paths in plan.values() for p in paths]
    missing = [p for p in all_rel_paths if not (dataset_root / p).is_file()]
    print(
        f"[PopSign] Plan: {len(plan)} signs, {len(all_rel_paths)} candidate recordings "
        f"({len(missing)} to download, {len(all_rel_paths) - len(missing)} already cached)."
    )

    def _download_one(rel_path: str) -> str | None:
        try:
            _run_kaggle_download(
                competition="asl-signs",
                remote_file=rel_path,
                dest_dir=dataset_root,
            )
            return None
        except Exception as exc:  # noqa: BLE001
            return f"{rel_path}: {exc}"

    if missing:
        failures = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_download_one, rel) for rel in missing]
            for idx, fut in enumerate(as_completed(futs), start=1):
                err = fut.result()
                if err:
                    failures += 1
                if idx % 50 == 0 or idx == len(missing):
                    print(f"[PopSign] Downloaded {idx}/{len(missing)} parquet files (errors={failures})")

    manifest = build_popsign_pack(
        dataset_root=dataset_root,
        train_csv_path=train_csv,
        output_pack_dir=output_pack_dir,
        pack_id=pack_id,
        max_candidates_per_sign=samples_per_sign,
        sign_limit=sign_limit,
    )
    print(
        f"[PopSign] Built validated CC-BY-4.0 VRM 1.0 pack '{manifest.pack_id}' "
        f"with {len(manifest.signs)} authentic Deaf-signed ASL clips -> {output_pack_dir}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Selectively download PopSign ASL v1.0 (CC BY 4.0) from Kaggle and build a VRM 1.0 pack."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("../../datasets/gislr"))
    parser.add_argument("--output-pack-dir", type=Path, default=Path("../../packs/asl-popsign-250"))
    parser.add_argument("--pack-id", default="asl-popsign-250")
    parser.add_argument("--samples-per-sign", type=int, default=5)
    parser.add_argument("--sign-limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    fetch_and_build_popsign_pack(
        dataset_root=args.dataset_root,
        output_pack_dir=args.output_pack_dir,
        pack_id=args.pack_id,
        samples_per_sign=args.samples_per_sign,
        sign_limit=args.sign_limit,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
