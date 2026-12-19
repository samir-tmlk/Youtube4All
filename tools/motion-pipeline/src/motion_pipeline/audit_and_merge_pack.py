"""Post-extraction pack audit, pre-X-17 thumb detector, and smart pack merger.

Designed for integrating large local mocap packs (e.g. ASL Citizen ~2,000+ signs extracted
on a GPU workstation) with the open-licensed starter pack (`packs/asl-starter/`) into a
gitignored local pack under `datasets/packs/`.

Usage examples:
  # 1. Audit an extracted pack and list any clips built with the pre-X-17 inverted thumb solver:
  python -m motion_pipeline.audit_and_merge_pack \
      --source-pack datasets/packs/asl-citizen-local \
      --export-pre-x17-list datasets/pre_x17_signs.txt

  # 2. Smart-merge into a unified ~2,300-sign local pack (upgrades procedural clips to mocap):
  python -m motion_pipeline.audit_and_merge_pack \
      --source-pack datasets/packs/asl-citizen-local \
      --base-pack packs/asl-starter \
      --output-pack datasets/packs/asl-full-local \
      --pack-id asl-full-local
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from sign_dsl import LexiconEntry, PackManifest, SignClip

from .biomechanical_qc import (
    estimate_relative_stroke_from_clip,
    measure_clip_geometry,
    validate_sign_clip,
)
from .retarget_vrm import normalize_mocap_expression_tracks
from .synonym_enrichment import enrich_manifest_aliases


@dataclass
class ClipAuditSummary:
    sign_id: str
    clip_path: Path
    source: str
    duration_ms: int
    qc_passed: bool
    qc_errors: list[str]
    is_pre_x17_thumb: bool
    active_hand_coverage: float
    max_torso_pen_m: float
    max_hand_gap_ms: int = 0


@dataclass
class PackAuditReport:
    total_clips: int = 0
    qc_passed: int = 0
    qc_failed: list[ClipAuditSummary] = field(default_factory=list)
    pre_x17_clips: list[ClipAuditSummary] = field(default_factory=list)
    mocap_count: int = 0
    procedural_count: int = 0
    low_coverage_clips: list[ClipAuditSummary] = field(default_factory=list)
    lost_hand_gap_clips: list[ClipAuditSummary] = field(default_factory=list)


def is_clip_pre_x17_inverted_thumb(clip: SignClip) -> bool:
    """Detect mocap clips generated with the pre-X-17 pure-Y inverted thumb solver.

    Pre-X-17 `_solve_hand_fingers` emitted pure Y-axis quaternions `(0, sin(a/2), 0, cos(a/2))`
    on `ThumbProximal` and `ThumbDistal` with `q.x == 0`, `q.z == 0`, and positive `q.y * away`
    (`+Y` on right, `-Y` on left). Post-X-17 clips solve 3D quaternions relative to the avatar
    rest thumb direction `(-0.6, -0.15, 0.78)`, so `q.x`/`q.z` are non-zero on real motion and
    flexion bends inward (`q.y * away < 0`).
    """
    if clip.source == "procedural":
        return False

    for side in ("right", "left"):
        prox = clip.bone_tracks.get(f"{side}ThumbProximal")
        dist = clip.bone_tracks.get(f"{side}ThumbDistal")
        if not prox or not dist:
            continue

        away = 1.0 if side == "right" else -1.0
        # Pure Y-axis signature: max(|qx|, |qz|) stays ~0 across every frame of both tracks
        max_xz = max(
            max(abs(k.q[0]), abs(k.q[2]))
            for track in (prox, dist)
            for k in track
        )
        if max_xz > 1e-3:
            continue

        mean_prox = sum(2.0 * math.atan2(k.q[1], k.q[3]) * away for k in prox) / len(prox)
        mean_dist = sum(2.0 * math.atan2(k.q[1], k.q[3]) * away for k in dist) / len(dist)
        if mean_prox > math.radians(1.0) or mean_dist > math.radians(1.0):
            return True

    return False


def audit_pack_dir(pack_dir: Path) -> tuple[PackAuditReport, dict[str, ClipAuditSummary]]:
    """Audit every `.signclip.json` under `pack_dir/clips` for QC, coverage, and pre-X-17 thumbs."""
    clips_dir = pack_dir / "clips"
    report = PackAuditReport()
    summaries: dict[str, ClipAuditSummary] = {}
    if not clips_dir.is_dir():
        return report, summaries

    for clip_file in sorted(clips_dir.glob("*.signclip.json")):
        clip = SignClip.model_validate_json(clip_file.read_text(encoding="utf-8"))
        qc = validate_sign_clip(clip)
        geom = measure_clip_geometry(clip)
        pre_x17 = is_clip_pre_x17_inverted_thumb(clip)
        qc_errs = [i.code for i in qc.issues if i.severity == "error"]

        summary = ClipAuditSummary(
            sign_id=clip.sign_id,
            clip_path=clip_file,
            source=clip.source,
            duration_ms=clip.duration_ms,
            qc_passed=qc.passed,
            qc_errors=qc_errs,
            is_pre_x17_thumb=pre_x17,
            active_hand_coverage=geom.active_hand_stroke_coverage,
            max_torso_pen_m=geom.max_forearm_torso_pen_m,
            max_hand_gap_ms=geom.max_hand_gap_ms,
        )
        summaries[clip.sign_id] = summary
        report.total_clips += 1
        if clip.source == "procedural":
            report.procedural_count += 1
        else:
            report.mocap_count += 1
        if qc.passed:
            report.qc_passed += 1
        else:
            report.qc_failed.append(summary)
        if pre_x17:
            report.pre_x17_clips.append(summary)
        if clip.source != "procedural" and geom.active_hand_stroke_coverage < 0.50:
            report.low_coverage_clips.append(summary)
        if clip.source != "procedural" and geom.max_hand_gap_ms >= 200:
            report.lost_hand_gap_clips.append(summary)

    return report, summaries


def smart_merge_packs(
    *,
    base_pack_dir: Path,
    source_pack_dir: Path,
    output_pack_dir: Path,
    pack_id: str,
    display_name: str | None = None,
    prefer_source_mocap: bool = False,
    skip_qc_failures: bool = True,
    compact_json: bool = True,
) -> tuple[PackManifest, dict[str, int]]:
    """Merge a base pack (e.g. `asl-starter`) with a local mocap pack (e.g. ASL Citizen).

    Precedence rules:
    - Procedural clips in `base_pack_dir` are ALWAYS upgraded when a QC-passing mocap clip
      exists in `source_pack_dir`.
    - When both packs contain mocap for the same `sign_id`, keeps `base_pack_dir` by default
      (preserving curated PopSign takes) unless `prefer_source_mocap=True` or the base clip
      has lower hand coverage and the source clip is post-X-17.
    - Refuses to write non-commercial merged packs outside `datasets/` if source license is
      non-commercial (`Non-Commercial` / `Academic` / `CC-BY-NC`).
    """
    base_manifest = PackManifest.model_validate_json(
        (base_pack_dir / "manifest.json").read_text(encoding="utf-8")
    )
    source_manifest_path = source_pack_dir / "manifest.json"
    source_entries_by_id: dict[str, LexiconEntry] = {}
    source_license = "CC-BY-NC-4.0"
    if source_manifest_path.is_file():
        src_manifest = PackManifest.model_validate_json(
            source_manifest_path.read_text(encoding="utf-8")
        )
        source_license = src_manifest.license
        source_entries_by_id = {e.sign_id: e for e in src_manifest.signs}

    if (
        any(tok in source_license.lower() for tok in ("nc", "non-commercial", "academic"))
        and "datasets" not in output_pack_dir.resolve().parts
    ):
        raise ValueError(
            f"Non-commercial merged pack ({source_license}) must be written under a "
            f"gitignored datasets/ directory, got: {output_pack_dir}"
        )

    _, base_audit = audit_pack_dir(base_pack_dir)
    _, src_audit = audit_pack_dir(source_pack_dir)

    out_clips_dir = output_pack_dir / "clips"
    out_clips_dir.mkdir(parents=True, exist_ok=True)

    base_entries_by_id = {e.sign_id: e for e in base_manifest.signs}
    all_ids = sorted(set(base_audit.keys()) | set(src_audit.keys()))

    merged_entries: list[LexiconEntry] = []
    stats = {
        "total": 0,
        "from_base_mocap": 0,
        "from_base_procedural": 0,
        "from_source_new": 0,
        "upgraded_procedural_to_mocap": 0,
        "replaced_base_mocap": 0,
        "skipped_qc_failed": 0,
    }

    for sign_id in all_ids:
        b_sum = base_audit.get(sign_id)
        s_sum = src_audit.get(sign_id)

        if s_sum is not None and skip_qc_failures and not s_sum.qc_passed:
            stats["skipped_qc_failed"] += 1
            s_sum = None

        chosen_side: str | None = None
        if b_sum is not None and s_sum is None:
            chosen_side = "base"
            if b_sum.source == "procedural":
                stats["from_base_procedural"] += 1
            else:
                stats["from_base_mocap"] += 1
        elif b_sum is None and s_sum is not None:
            chosen_side = "source"
            stats["from_source_new"] += 1
        elif b_sum is not None and s_sum is not None:
            if b_sum.source == "procedural" and s_sum.source != "procedural":
                chosen_side = "source"
                stats["upgraded_procedural_to_mocap"] += 1
            elif prefer_source_mocap and not s_sum.is_pre_x17_thumb:
                chosen_side = "source"
                stats["replaced_base_mocap"] += 1
            else:
                chosen_side = "base"
                if b_sum.source == "procedural":
                    stats["from_base_procedural"] += 1
                else:
                    stats["from_base_mocap"] += 1

        if chosen_side is None:
            continue

        chosen_sum = b_sum if chosen_side == "base" else s_sum
        assert chosen_sum is not None

        clip_obj = SignClip.model_validate_json(chosen_sum.clip_path.read_text(encoding="utf-8"))
        if clip_obj.source != "procedural":
            updates: dict[str, object] = {}
            if clip_obj.expression_tracks:
                updates["expression_tracks"] = normalize_mocap_expression_tracks(
                    clip_obj.expression_tracks
                )
            trimmed_stroke = estimate_relative_stroke_from_clip(clip_obj)
            if trimmed_stroke is not None:
                updates["stroke"] = trimmed_stroke
            if updates:
                clip_obj = clip_obj.model_copy(update=updates)
        rel_path = f"clips/{sign_id}.signclip.json"
        out_file = output_pack_dir / rel_path
        if compact_json:
            payload = json.dumps(
                clip_obj.model_dump(mode="json", exclude_none=True),
                separators=(",", ":"),
            )
        else:
            payload = json.dumps(
                clip_obj.model_dump(mode="json", exclude_none=True),
                indent=2,
            ) + "\n"
        out_file.write_text(payload, encoding="utf-8")

        b_entry = base_entries_by_id.get(sign_id)
        s_entry = source_entries_by_id.get(sign_id)
        aliases: set[str] = {sign_id.lower().replace("_", " ")}
        tags: set[str] = {"asl"}
        gloss = sign_id.replace("_", " ")
        if b_entry is not None:
            aliases.update(b_entry.aliases)
            tags.update(b_entry.tags)
            gloss = b_entry.gloss
        if s_entry is not None:
            aliases.update(s_entry.aliases)
            tags.update(s_entry.tags)
            if b_entry is None:
                gloss = s_entry.gloss

        merged_entries.append(
            LexiconEntry(
                sign_id=sign_id,
                gloss=gloss,
                aliases=sorted(aliases),
                tags=sorted(tags),
                duration_ms=clip_obj.duration_ms,
                clip_path=rel_path,
            )
        )
        stats["total"] += 1

    raw_manifest = PackManifest(
        version="1.0",
        pack_id=pack_id,
        language=base_manifest.language,
        display_name=display_name or f"ASL Full Local Pack ({len(merged_entries)} signs)",
        license=source_license,
        has_fingerspelling=True,
        signs=merged_entries,
    )
    enriched = enrich_manifest_aliases(raw_manifest)
    (output_pack_dir / "manifest.json").write_text(
        json.dumps(enriched.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return enriched, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit extracted local mocap packs (including pre-X-17 thumb detection) and smart-merge."
    )
    parser.add_argument("--source-pack", type=Path, required=True, help="Extracted local pack directory")
    parser.add_argument("--base-pack", type=Path, default=None, help="Optional base pack to merge with (e.g. packs/asl-starter)")
    parser.add_argument("--output-pack", type=Path, default=None, help="Target merged pack directory (must be under datasets/)")
    parser.add_argument("--pack-id", default="asl-full-local", help="Pack ID for merged manifest")
    parser.add_argument("--prefer-source-mocap", action="store_true", help="Prefer post-X-17 source mocap over base mocap")
    parser.add_argument(
        "--export-pre-x17-list",
        type=Path,
        default=None,
        help="Write sign_ids built with the pre-X-17 inverted thumb solver (one per line)",
    )
    parser.add_argument(
        "--export-reextract-list",
        type=Path,
        default=None,
        help="Write combined re-extraction queue (pre-X-17 thumbs OR >=200ms hand gap inside stroke)",
    )
    parser.add_argument(
        "--delete-pre-x17",
        action="store_true",
        help="Delete pre-X-17 .signclip.json files inside --source-pack so the extractor re-generates only them",
    )
    args = parser.parse_args(argv)

    report, _ = audit_pack_dir(args.source_pack)
    print(f"=== Pack Audit: {args.source_pack} ===")
    print(
        f"Total clips: {report.total_clips} "
        f"(mocap={report.mocap_count}, procedural={report.procedural_count})"
    )
    print(f"QC passed:   {report.qc_passed}/{report.total_clips} (failed={len(report.qc_failed)})")
    print(f"Pre-X-17 inverted thumbs detected: {len(report.pre_x17_clips)}")
    print(f"Lost-hand gap (>=200ms in stroke): {len(report.lost_hand_gap_clips)}")
    print(f"Low active-hand coverage (<50%):   {len(report.low_coverage_clips)}")

    if args.export_pre_x17_list is not None:
        args.export_pre_x17_list.parent.mkdir(parents=True, exist_ok=True)
        args.export_pre_x17_list.write_text(
            "".join(f"{c.sign_id}\n" for c in report.pre_x17_clips),
            encoding="utf-8",
        )
        print(f"Exported {len(report.pre_x17_clips)} pre-X-17 sign IDs to {args.export_pre_x17_list}")

    if args.export_reextract_list is not None:
        combined_ids = sorted(
            {c.sign_id for c in report.pre_x17_clips}
            | {c.sign_id for c in report.lost_hand_gap_clips}
        )
        args.export_reextract_list.parent.mkdir(parents=True, exist_ok=True)
        args.export_reextract_list.write_text(
            "".join(f"{sid}\n" for sid in combined_ids),
            encoding="utf-8",
        )
        print(
            f"Exported {len(combined_ids)} re-extract sign IDs "
            f"(pre-X-17 + lost-hand gap) to {args.export_reextract_list}"
        )

    if args.delete_pre_x17 and report.pre_x17_clips:
        for item in report.pre_x17_clips:
            item.clip_path.unlink(missing_ok=True)
        print(
            f"Deleted {len(report.pre_x17_clips)} pre-X-17 clips from {args.source_pack}/clips "
            "(re-run fetch_asl_citizen to re-extract only those signs)."
        )

    if args.base_pack is not None and args.output_pack is not None:
        manifest, stats = smart_merge_packs(
            base_pack_dir=args.base_pack,
            source_pack_dir=args.source_pack,
            output_pack_dir=args.output_pack,
            pack_id=args.pack_id,
            prefer_source_mocap=args.prefer_source_mocap,
        )
        print(f"\n=== Smart Merge -> {args.output_pack} ({manifest.pack_id}) ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
