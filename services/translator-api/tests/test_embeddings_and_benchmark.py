"""Tests for CP3 dense embeddings disk caching, graceful fallback, and translator benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sign_dsl import PackManifest

from app.config import ResolvedEmbeddingConfig, Settings
from app.main import create_app
from app.providers.embeddings_client import OpenAICompatEmbeddingClient, manifest_fingerprint
from scripts.benchmark_translator import run_benchmark

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


class _FakeEmbeddingClient(OpenAICompatEmbeddingClient):
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.calls: int = 0

    async def embed_texts(
        self,
        *,
        config: ResolvedEmbeddingConfig,
        texts: list[str],
    ) -> np.ndarray:
        self.calls += 1
        if self.fail:
            raise ConnectionError("Embedding server offline")
        rng = np.random.default_rng(123)
        return rng.normal(size=(len(texts), 8)).astype(np.float32)


@pytest.mark.asyncio
async def test_embedding_disk_cache_hit_and_invalidation(tmp_path: Path) -> None:
    manifest = PackManifest.model_validate(
        json.loads((WORKTREE_ROOT / "packs" / "asl-starter" / "manifest.json").read_text(encoding="utf-8"))
    )
    cfg = ResolvedEmbeddingConfig(
        enabled=True,
        mode="local",
        base_url="http://localhost:11434/v1",
        model="bge-m3",
        api_key="local",
    )
    client = _FakeEmbeddingClient()

    # First call computes & persists .npz
    mat1 = await client.load_or_build_pack_embeddings(
        manifest=manifest,
        config=cfg,
        cache_dir=tmp_path,
    )
    assert mat1 is not None
    assert mat1.shape == (len(manifest.signs), 8)
    assert client.calls == 1

    # Second call hits disk cache (0 additional API calls)
    mat2 = await client.load_or_build_pack_embeddings(
        manifest=manifest,
        config=cfg,
        cache_dir=tmp_path,
    )
    assert mat2 is not None
    assert np.allclose(mat1, mat2)
    assert client.calls == 1

    # Fingerprint changes if manifest changes
    fp1 = manifest_fingerprint(manifest)
    manifest.signs[0].aliases.append("salutations")
    fp2 = manifest_fingerprint(manifest)
    assert fp1 != fp2


def test_lifespan_gracefully_handles_offline_embedding_server(tmp_path: Path) -> None:
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ENABLE_DENSE_EMBEDDINGS=True,
        EMBEDDINGS_CACHE_DIR=str(tmp_path),
    )
    failing_emb = _FakeEmbeddingClient(fail=True)
    app = create_app(settings=settings, embedding_client=failing_emb)

    # Lifespan startup must NOT crash when embedding endpoint is unreachable
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_heuristic_benchmark_passes_100_percent_schema_compliance() -> None:
    report = await run_benchmark(
        mode="heuristic",
        packs_root=WORKTREE_ROOT / "packs",
        schema_path=WORKTREE_ROOT / "packages" / "sign-dsl" / "schema" / "sign_score.schema.json",
    )
    assert report.schema_valid_cues == report.total_cues
    assert report.sign_tokens > 0
    assert report.lexical_coverage >= 0.45
    assert report.p95_ms < 250.0
