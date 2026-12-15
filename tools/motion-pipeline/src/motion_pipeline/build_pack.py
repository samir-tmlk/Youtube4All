"""Language pack builder and biomechanical validator CLI (`youtube4all-build-pack`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sign_dsl import LexiconEntry, PackManifest, SignClip, SignLanguageCode

from .biomechanical_qc import QcReport, validate_sign_clip


def build_pack_manifest(
    pack_dir: Path,
    *,
    pack_id: str,
    language: SignLanguageCode,
    display_name: str,
    license_id: str = "CC-BY-4.0",
    aliases_map: dict[str, list[str]] | None = None,
    tags_map: dict[str, list[str]] | None = None,
) -> tuple[PackManifest, list[QcReport]]:
    """Scan pack_dir/clips/*.signclip.json, run QC on every clip, and build manifest.json."""
    clips_dir = pack_dir / "clips"
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"Clips directory not found: {clips_dir}")

    clip_files = sorted(clips_dir.glob("*.signclip.json"))
    if not clip_files:
        raise ValueError(f"No .signclip.json files found in {clips_dir}")

    entries: list[LexiconEntry] = []
    reports: list[QcReport] = []
    failed: list[str] = []

    for clip_file in clip_files:
        clip = SignClip.model_validate_json(clip_file.read_text(encoding="utf-8"))
        report = validate_sign_clip(clip)
        reports.append(report)
        if not report.passed:
            err_msg = "; ".join(f"{i.code}: {i.message}" for i in report.issues if i.severity == "error")
            failed.append(f"{clip.sign_id}: {err_msg}")
            continue

        default_gloss = clip.sign_id.replace("_", " ")
        aliases = (aliases_map or {}).get(clip.sign_id, [default_gloss.lower()])
        tags = (tags_map or {}).get(clip.sign_id, ["core"])
        entries.append(
            LexiconEntry(
                sign_id=clip.sign_id,
                gloss=default_gloss,
                aliases=aliases,
                tags=tags,
                duration_ms=clip.duration_ms,
                clip_path=f"clips/{clip_file.name}",
            )
        )

    if failed:
        raise ValueError("Pack build aborted due to QC errors:\n" + "\n".join(failed))

    manifest = PackManifest(
        version="1.0",
        pack_id=pack_id,
        language=language,
        display_name=display_name,
        license=license_id,
        has_fingerspelling=True,
        signs=entries,
    )
    (pack_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest, reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate all .signclip.json clips in a pack directory and rebuild manifest.json."
    )
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--pack-id", required=True)
    parser.add_argument("--language", default="ASL", choices=["ASL", "LSF", "BSL", "DGS", "ISL"])
    parser.add_argument("--display-name", required=True)
    parser.add_argument("--license", default="CC-BY-4.0")
    args = parser.parse_args(argv)

    manifest, reports = build_pack_manifest(
        args.pack_dir,
        pack_id=args.pack_id,
        language=args.language,
        display_name=args.display_name,
        license_id=args.license,
    )
    warn_count = sum(1 for r in reports for i in r.issues if i.severity == "warning")
    print(
        f"Built validated manifest for '{manifest.pack_id}' "
        f"({len(manifest.signs)} signs, {warn_count} warnings)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
