"""Opt-in research dataset importers (WLASL, ASL Citizen).

LICENSE SAFETY NOTICE:
Academic sign language datasets (WLASL, ASL Citizen, How2Sign, Mediapi-Skel) are
distributed under NON-COMMERCIAL / RESEARCH-ONLY licenses.
This module enforces:
1. Explicit `--accept-non-commercial-license` opt-in by the user.
2. Output paths strictly restricted to gitignored `datasets/` directories.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResearchVideoItem:
    sign_id: str
    gloss: str
    video_id: str
    video_path: Path
    dataset_name: str
    license_notice: str


def _ensure_gitignored_output(output_dir: Path) -> None:
    parts = {p.lower() for p in output_dir.resolve().parts}
    if "datasets" not in parts:
        raise ValueError(
            "Refusing to write non-commercial research artifacts outside a gitignored "
            "'datasets/' directory. Never commit third-party research datasets to Git."
        )


def load_wlasl_index(
    wlasl_json_path: Path,
    videos_dir: Path,
    *,
    output_dir: Path,
    accept_non_commercial_license: bool = False,
    limit: int | None = None,
) -> list[ResearchVideoItem]:
    """Parse a locally downloaded WLASL_v0.3.json index for local non-commercial processing."""
    if not accept_non_commercial_license:
        raise PermissionError(
            "WLASL is licensed under the Computational Use of Data Agreement (C-UDA, non-commercial). "
            "Pass accept_non_commercial_license=True only if you have accepted C-UDA terms."
        )
    _ensure_gitignored_output(output_dir)

    raw = json.loads(wlasl_json_path.read_text(encoding="utf-8"))
    items: list[ResearchVideoItem] = []

    for entry in raw:
        gloss = str(entry.get("gloss", "")).strip()
        if not gloss:
            continue
        sign_id = gloss.upper().replace("-", "_").replace(" ", "_")
        for inst in entry.get("instances", []):
            vid_id = str(inst.get("video_id", "")).strip()
            candidate = videos_dir / f"{vid_id}.mp4"
            if candidate.is_file():
                items.append(
                    ResearchVideoItem(
                        sign_id=sign_id,
                        gloss=gloss,
                        video_id=vid_id,
                        video_path=candidate,
                        dataset_name="WLASL",
                        license_notice="C-UDA (Non-Commercial Research Only)",
                    )
                )
                break  # Pick first available local reference video per gloss
        if limit is not None and len(items) >= limit:
            break

    return items


def load_asl_citizen_index(
    split_csv_path: Path,
    videos_dir: Path,
    *,
    output_dir: Path,
    accept_non_commercial_license: bool = False,
    limit: int | None = None,
) -> list[ResearchVideoItem]:
    """Parse a locally downloaded ASL Citizen CSV split for non-commercial research use.

    ASL Citizen CSV columns typically include `Video file` and `Gloss`.
    """
    if not accept_non_commercial_license:
        raise PermissionError(
            "ASL Citizen is licensed under the Microsoft Research License Terms (non-commercial). "
            "Pass accept_non_commercial_license=True only if you have accepted those terms."
        )
    _ensure_gitignored_output(output_dir)

    items: list[ResearchVideoItem] = []
    seen_signs: set[str] = set()

    with split_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gloss = (row.get("Gloss") or row.get("gloss") or "").strip()
            video_file = (row.get("Video file") or row.get("video_file") or "").strip()
            if not gloss or not video_file:
                continue
            sign_id = gloss.upper().replace("-", "_").replace(" ", "_")
            if sign_id in seen_signs:
                continue
            candidate = videos_dir / video_file
            if candidate.is_file():
                seen_signs.add(sign_id)
                items.append(
                    ResearchVideoItem(
                        sign_id=sign_id,
                        gloss=gloss,
                        video_id=Path(video_file).stem,
                        video_path=candidate,
                        dataset_name="ASL_CITIZEN",
                        license_notice="Microsoft Research License (Non-Commercial Only)",
                    )
                )
            if limit is not None and len(items) >= limit:
                break

    return items
