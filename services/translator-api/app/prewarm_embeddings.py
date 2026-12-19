"""CLI utility to pre-warm disk embeddings cache for all configured language packs.

Run after merging a large local pack (e.g. ~2,300 ASL Citizen + PopSign signs) so the
Translator API boots instantly with warm dense semantic vectors.

Usage:
  python -m app.prewarm_embeddings
"""

from __future__ import annotations

import asyncio
import time

from app.config import Settings
from app.packs.registry import PackRegistry
from app.providers.embeddings_client import OpenAICompatEmbeddingClient


async def _run() -> int:
    cfg = Settings()
    registry = PackRegistry(cfg.resolve_packs_root(), cfg.resolve_extra_packs_root())
    t0 = time.perf_counter()
    registry.load_all()
    print(
        f"Loaded {len(registry.list_pack_ids())} pack(s) in {(time.perf_counter() - t0) * 1000:.1f} ms: "
        f"{', '.join(registry.list_pack_ids())}"
    )

    emb_cfg = cfg.resolve_embedding_config()
    if not emb_cfg.enabled:
        print("Embeddings disabled (EMBEDDING_ENABLED=false); skipping embedding cache pre-warm.")
        return 0

    cache_dir = cfg.resolve_embeddings_cache_dir()
    client = OpenAICompatEmbeddingClient()
    for pack_id in registry.list_pack_ids():
        pack = registry.get_pack(pack_id)
        if pack is None:
            continue
        t_pack = time.perf_counter()
        matrix = await client.load_or_build_pack_embeddings(
            manifest=pack.manifest,
            config=emb_cfg,
            cache_dir=cache_dir,
        )
        elapsed_ms = (time.perf_counter() - t_pack) * 1000
        if matrix is None:
            print(f"  [{pack_id}] Failed to reach embedding endpoint {emb_cfg.base_url} ({elapsed_ms:.1f} ms)")
        else:
            print(f"  [{pack_id}] Cached {matrix.shape[0]} x {matrix.shape[1]} embeddings in {elapsed_ms:.1f} ms")
    return 0


def main() -> int:
    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
