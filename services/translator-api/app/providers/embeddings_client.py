"""Optional OpenAI-compatible dense embeddings client with content-addressed .npz caching.

Supports both LLM_MODE=local (e.g. Ollama `bge-m3` or SSPCloud vLLM) and LLM_MODE=online
(e.g. OpenAI `text-embedding-3-small`) with graceful fallback when unavailable.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import httpx
import numpy as np
from openai import APIError, AsyncOpenAI
from sign_dsl import PackManifest

from app.config import ResolvedEmbeddingConfig

logger = logging.getLogger(__name__)


def manifest_fingerprint(manifest: PackManifest) -> str:
    """Stable hash of sign IDs, glosses, aliases, and tags for cache invalidation."""
    h = hashlib.sha256()
    h.update(manifest.pack_id.encode("utf-8"))
    for entry in manifest.signs:
        h.update(entry.sign_id.encode("utf-8"))
        h.update(entry.gloss.encode("utf-8"))
        for alias in entry.aliases:
            h.update(alias.encode("utf-8"))
        for tag in entry.tags:
            h.update(tag.encode("utf-8"))
    return h.hexdigest()[:16]


def format_entry_document(gloss: str, aliases: list[str], tags: list[str]) -> str:
    parts = [gloss, *aliases, *tags]
    return " | ".join(p.strip() for p in parts if p.strip())


class OpenAICompatEmbeddingClient:
    """Async embeddings client with optional local disk cache (.npz)."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self._timeout_seconds = timeout_seconds

    async def embed_texts(
        self,
        *,
        config: ResolvedEmbeddingConfig,
        texts: list[str],
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key or "local-not-required",
            timeout=httpx.Timeout(self._timeout_seconds),
            max_retries=0,
        )
        try:
            response = await client.embeddings.create(
                model=config.model,
                input=texts,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            matrix = np.asarray([item.embedding for item in ordered], dtype=np.float32)
            return matrix
        finally:
            await client.close()

    async def embed_query(
        self,
        *,
        config: ResolvedEmbeddingConfig,
        text: str,
    ) -> np.ndarray | None:
        try:
            mat = await self.embed_texts(config=config, texts=[text])
            if mat.shape[0] == 1:
                return mat[0]
            return None
        except (OSError, ValueError, RuntimeError, httpx.HTTPError, APIError) as exc:
            logger.warning(
                "Dense query embedding failed (%s); falling back to BM25+ngram RRF",
                exc,
            )
            return None

    async def load_or_build_pack_embeddings(
        self,
        *,
        manifest: PackManifest,
        config: ResolvedEmbeddingConfig,
        cache_dir: Path,
    ) -> np.ndarray | None:
        """Load cached .npz embeddings matching the manifest hash, or compute and persist them."""
        if not manifest.signs:
            return None

        fp = manifest_fingerprint(manifest)
        safe_model = config.model.replace("/", "_").replace(":", "_")
        cache_path = cache_dir / f"emb_{manifest.pack_id}_{safe_model}_{fp}.npz"

        if cache_path.is_file():
            try:
                loaded = np.load(cache_path)
                matrix = loaded["embeddings"]
                if matrix.shape[0] == len(manifest.signs):
                    logger.info("Loaded cached dense embeddings for '%s' from %s", manifest.pack_id, cache_path)
                    return matrix.astype(np.float32)
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("Failed to read embedding cache %s (%s); rebuilding", cache_path, exc)

        docs = [
            format_entry_document(e.gloss, e.aliases, e.tags)
            for e in manifest.signs
        ]
        try:
            matrix = await self.embed_texts(config=config, texts=docs)
            if matrix.shape[0] != len(manifest.signs):
                return None
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, embeddings=matrix)
            logger.info(
                "Computed and cached dense embeddings for '%s' (%s) -> %s",
                manifest.pack_id,
                matrix.shape,
                cache_path,
            )
            return matrix
        except (OSError, ValueError, RuntimeError, httpx.HTTPError, APIError) as exc:
            logger.warning(
                "Failed to build dense embeddings for pack '%s' (%s); using BM25+ngram RRF",
                manifest.pack_id,
                exc,
            )
            return None
