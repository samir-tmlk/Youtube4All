"""Loads modular Sign Language packs from disk and serves ETag-indexed SignClips."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from sign_dsl import LexiconEntry, PackManifest, PackSummary, SignClip

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedClip:
    clip: SignClip
    raw_json: bytes
    etag: str


@dataclass
class LoadedPack:
    manifest: PackManifest
    pack_dir: Path
    entries_by_id: dict[str, LexiconEntry]
    clips_by_id: dict[str, LoadedClip]
    content_revision: str = ""

    def summary(self) -> PackSummary:
        return PackSummary(
            pack_id=self.manifest.pack_id,
            language=self.manifest.language,
            display_name=self.manifest.display_name,
            version=self.manifest.version,
            sign_count=len(self.manifest.signs),
            has_fingerspelling=self.manifest.has_fingerspelling,
        )


def normalize_sign_id(sign_id: str) -> str:
    """Normalize a requested sign_id to canonical UPPER_SNAKE_CASE."""
    return sign_id.strip().upper().replace("-", "_").replace(" ", "_")


class PackRegistry:
    """In-memory registry of validated language packs loaded from PACKS_ROOT (+ optional EXTRA_PACKS_ROOT)."""

    def __init__(self, packs_root: Path, extra_packs_root: Path | None = None) -> None:
        self._packs_root = packs_root
        self._extra_packs_root = extra_packs_root
        self._packs: dict[str, LoadedPack] = {}

    def _scan_root(self, root: Path, *, required: bool) -> None:
        if not root.exists():
            if required:
                logger.warning("Packs root does not exist: %s", root)
            return

        for child in sorted(root.iterdir()):
            manifest_path = child / "manifest.json"
            if not child.is_dir() or not manifest_path.is_file():
                continue
            try:
                loaded = self._load_pack(child, manifest_path)
                self._packs[loaded.manifest.pack_id] = loaded
                logger.info(
                    "Loaded pack '%s' (%s) with %d signs from %s",
                    loaded.manifest.pack_id,
                    loaded.manifest.language,
                    len(loaded.manifest.signs),
                    root,
                )
            except Exception:
                logger.exception("Failed to load language pack from %s", child)

    def load_all(self) -> None:
        """Scan packs_root (and optional extra_packs_root) for directories containing manifest.json."""
        self._packs.clear()
        self._scan_root(self._packs_root, required=True)
        if self._extra_packs_root is not None and self._extra_packs_root != self._packs_root:
            self._scan_root(self._extra_packs_root, required=False)

    def _load_pack(self, pack_dir: Path, manifest_path: Path) -> LoadedPack:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = PackManifest.model_validate(manifest_data)

        entries_by_id: dict[str, LexiconEntry] = {}
        clips_by_id: dict[str, LoadedClip] = {}

        for entry in manifest.signs:
            norm_id = normalize_sign_id(entry.sign_id)
            entries_by_id[norm_id] = entry
            clip_file = (pack_dir / entry.clip_path).resolve()
            if not clip_file.is_file():
                raise FileNotFoundError(
                    f"Manifest '{manifest.pack_id}' references missing clip: {clip_file}"
                )
            raw_text = clip_file.read_text(encoding="utf-8")
            clip = SignClip.model_validate(json.loads(raw_text))
            canonical_bytes = json.dumps(
                clip.model_dump(mode="json", exclude_none=True),
                separators=(",", ":"),
            ).encode("utf-8")
            etag = f'"{hashlib.sha256(canonical_bytes).hexdigest()[:16]}"'
            clips_by_id[norm_id] = LoadedClip(
                clip=clip,
                raw_json=canonical_bytes,
                etag=etag,
            )

        rev_hasher = hashlib.sha256()
        rev_hasher.update(
            json.dumps(manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        for sid in sorted(clips_by_id.keys()):
            rev_hasher.update(f"{sid}:{clips_by_id[sid].etag}".encode())
        content_revision = rev_hasher.hexdigest()[:12]

        return LoadedPack(
            manifest=manifest,
            pack_dir=pack_dir,
            entries_by_id=entries_by_id,
            clips_by_id=clips_by_id,
            content_revision=content_revision,
        )

    def list_pack_ids(self) -> list[str]:
        return sorted(self._packs.keys())

    def list_summaries(self) -> list[PackSummary]:
        return [self._packs[pid].summary() for pid in self.list_pack_ids()]

    def get_pack(self, pack_id: str) -> LoadedPack | None:
        return self._packs.get(pack_id)

    def get_clip(self, pack_id: str, sign_id: str) -> LoadedClip | None:
        pack = self._packs.get(pack_id)
        if pack is None:
            return None
        return pack.clips_by_id.get(normalize_sign_id(sign_id))
