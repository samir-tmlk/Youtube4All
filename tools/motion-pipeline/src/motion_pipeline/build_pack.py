"""Language pack builder and biomechanical validator CLI (`youtube4all-build-pack`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sign_dsl import LexiconEntry, PackManifest, SignClip, SignLanguageCode

from .biomechanical_qc import QcReport, validate_sign_clip
from .synonym_enrichment import enrich_manifest_aliases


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


def merge_pack_into_target(
    *,
    source_pack_dir: Path,
    target_pack_dir: Path,
    prefer_source: bool = True,
    compact_json: bool = True,
) -> PackManifest:
    """Merge validated clips from source_pack_dir into target_pack_dir (preserving Attribution).

    When prefer_source=True, authentic mocap signs from source_pack_dir upgrade matching
    procedural signs in target_pack_dir while preserving union of aliases and tags.
    """
    src_manifest = PackManifest.model_validate_json(
        (source_pack_dir / "manifest.json").read_text(encoding="utf-8")
    )
    tgt_manifest = PackManifest.model_validate_json(
        (target_pack_dir / "manifest.json").read_text(encoding="utf-8")
    )

    merged_entries: dict[str, LexiconEntry] = {e.sign_id: e for e in tgt_manifest.signs}
    tgt_clips_dir = target_pack_dir / "clips"
    tgt_clips_dir.mkdir(parents=True, exist_ok=True)

    for src_entry in src_manifest.signs:
        src_clip_path = source_pack_dir / src_entry.clip_path
        if not src_clip_path.is_file():
            continue
        clip = SignClip.model_validate_json(src_clip_path.read_text(encoding="utf-8"))
        qc = validate_sign_clip(clip)
        if not qc.passed:
            continue

        existing = merged_entries.get(src_entry.sign_id)
        if existing is None or prefer_source:
            rel_path = f"clips/{clip.sign_id}.signclip.json"
            payload = clip.model_dump(mode="json", exclude_none=True)
            serialized = (
                json.dumps(payload, separators=(",", ":"))
                if compact_json
                else json.dumps(payload, indent=2)
            )
            (target_pack_dir / rel_path).write_text(serialized + "\n", encoding="utf-8")

            combined_aliases = sorted(
                {*(existing.aliases if existing else []), *src_entry.aliases}
            )
            combined_tags = sorted({*(existing.tags if existing else []), *src_entry.tags})
            merged_entries[src_entry.sign_id] = LexiconEntry(
                sign_id=src_entry.sign_id,
                gloss=src_entry.gloss,
                aliases=combined_aliases,
                tags=combined_tags,
                duration_ms=clip.duration_ms,
                clip_path=rel_path,
            )

    src_attr = source_pack_dir / "ATTRIBUTION.md"
    if src_attr.is_file():
        (target_pack_dir / "ATTRIBUTION.md").write_text(
            src_attr.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    final_signs = [merged_entries[k] for k in sorted(merged_entries.keys())]
    merged_manifest = enrich_manifest_aliases(
        PackManifest(
            version="1.0",
            pack_id=tgt_manifest.pack_id,
            language=tgt_manifest.language,
            display_name=f"ASL Core + PopSign Pack ({len(final_signs)} signs, CC-BY-4.0)",
            license="CC-BY-4.0",
            has_fingerspelling=True,
            signs=final_signs,
        )
    )
    (target_pack_dir / "manifest.json").write_text(
        json.dumps(merged_manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return merged_manifest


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
