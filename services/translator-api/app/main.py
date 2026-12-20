"""FastAPI entrypoint for the Youtube4All Translator API (docs/API_CONTRACT.md v1.0)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sign_dsl import (
    HealthResponse,
    PackManifest,
    PacksListResponse,
    SseDonePayload,
    SseErrorPayload,
    TranslateStreamRequest,
)

from app import __version__
from app.config import Settings
from app.packs.registry import PackRegistry
from app.pipeline.retriever import LexicalRetriever
from app.pipeline.translator import TranslationPipeline
from app.providers.embeddings_client import OpenAICompatEmbeddingClient
from app.providers.llm_client import LlmProviderError, OpenAICompatLlmClient

logger = logging.getLogger(__name__)


def _format_sse(event: str, payload_json: str) -> str:
    return f"event: {event}\ndata: {payload_json}\n\n"


def create_app(
    *,
    settings: Settings | None = None,
    llm_client: OpenAICompatLlmClient | None = None,
    embedding_client: OpenAICompatEmbeddingClient | None = None,
) -> FastAPI:
    """Create and wire a configured FastAPI application instance."""
    cfg = settings or Settings()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))

    registry = PackRegistry(cfg.resolve_packs_root(), cfg.resolve_extra_packs_root())
    retriever = LexicalRetriever()
    client = llm_client or OpenAICompatLlmClient(timeout_seconds=cfg.llm_timeout_seconds)
    emb_client = embedding_client or OpenAICompatEmbeddingClient()
    pipeline = TranslationPipeline(
        settings=cfg,
        retriever=retriever,
        llm_client=client,
        embedding_client=emb_client,
    )

    def _reload_packs() -> None:
        registry.load_all()
        for pack_id in registry.list_pack_ids():
            pack = registry.get_pack(pack_id)
            if pack is not None:
                retriever.index_manifest(pack.manifest)

    _reload_packs()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not registry.list_pack_ids():
            _reload_packs()
        emb_cfg = cfg.resolve_embedding_config()
        if emb_cfg.enabled:
            cache_dir = cfg.resolve_embeddings_cache_dir()
            for pack_id in registry.list_pack_ids():
                pack = registry.get_pack(pack_id)
                if pack is None:
                    continue
                matrix = await emb_client.load_or_build_pack_embeddings(
                    manifest=pack.manifest,
                    config=emb_cfg,
                    cache_dir=cache_dir,
                )
                if matrix is not None:
                    retriever.index_manifest(pack.manifest, external_embeddings=matrix)
        yield

    app = FastAPI(
        title="Youtube4All Translator API",
        version=__version__,
        description="Neuro-symbolic Sign Language translation API streaming SignScore DSL over SSE.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=cfg.build_cors_origin_regex(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Accept",
            "If-None-Match",
            "X-LLM-Mode",
            "X-LLM-Base-Url",
            "X-LLM-Model",
            "X-LLM-Api-Key",
        ],
        expose_headers=["ETag", "X-Pack-Revision"],
    )

    # Expose internals on app.state for testing and diagnostics
    app.state.settings = cfg
    app.state.registry = registry
    app.state.retriever = retriever
    app.state.pipeline = pipeline

    @app.get("/health", response_model=HealthResponse)
    async def health(
        x_llm_mode: str | None = Header(default=None, alias="X-LLM-Mode"),
        x_llm_base_url: str | None = Header(default=None, alias="X-LLM-Base-Url"),
        x_llm_model: str | None = Header(default=None, alias="X-LLM-Model"),
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
    ) -> HealthResponse:
        resolved = cfg.resolve_llm_config(
            header_mode=x_llm_mode,
            header_base_url=x_llm_base_url,
            header_model=x_llm_model,
            header_api_key=x_llm_api_key,
        )
        llm_reachable = await pipeline.check_llm_reachable(resolved)
        return HealthResponse(
            status="ok",
            version=__version__,
            llm_mode=resolved.mode,
            active_model=resolved.model,
            llm_reachable=llm_reachable,
            default_pack_id=cfg.default_pack_id,
            available_packs=registry.list_pack_ids(),
        )

    @app.get("/v1/packs", response_model=PacksListResponse)
    async def list_packs() -> PacksListResponse:
        return PacksListResponse(packs=registry.list_summaries())

    @app.get("/v1/packs/{pack_id}/manifest", response_model=PackManifest)
    async def get_pack_manifest(pack_id: str) -> Response:
        pack = registry.get_pack(pack_id)
        if pack is None:
            raise HTTPException(status_code=404, detail=f"Pack '{pack_id}' not found")
        payload = pack.manifest.model_dump_json()
        return Response(
            content=payload,
            media_type="application/json",
            headers={
                "ETag": f'"{pack.content_revision}"',
                "X-Pack-Revision": pack.content_revision,
                "Cache-Control": "public, max-age=60, must-revalidate",
            },
        )

    @app.get("/v1/packs/{pack_id}/clips/{sign_id}")
    async def get_sign_clip(
        pack_id: str,
        sign_id: str,
        v: str | None = None,
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    ) -> Response:
        loaded_clip = registry.get_clip(pack_id, sign_id)
        if loaded_clip is None:
            raise HTTPException(
                status_code=404,
                detail=f"Clip '{sign_id}' not found in pack '{pack_id}'",
            )

        cache_control = "public, max-age=86400, immutable" if v else "public, max-age=86400"
        headers = {
            "ETag": loaded_clip.etag,
            "Cache-Control": cache_control,
        }
        if if_none_match and if_none_match.strip() == loaded_clip.etag:
            return Response(status_code=304, headers=headers)

        return Response(
            content=loaded_clip.raw_json,
            media_type="application/json",
            headers=headers,
        )

    @app.post("/v1/translate/stream")
    async def translate_stream(
        request: TranslateStreamRequest,
        x_llm_mode: str | None = Header(default=None, alias="X-LLM-Mode"),
        x_llm_base_url: str | None = Header(default=None, alias="X-LLM-Base-Url"),
        x_llm_model: str | None = Header(default=None, alias="X-LLM-Model"),
        x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
    ) -> StreamingResponse:
        pack = registry.get_pack(request.pack_id)
        if pack is None:
            raise HTTPException(
                status_code=404,
                detail=f"Language pack '{request.pack_id}' not found",
            )

        llm_config = cfg.resolve_llm_config(
            header_mode=x_llm_mode,
            header_base_url=x_llm_base_url,
            header_model=x_llm_model,
            header_api_key=x_llm_api_key,
        )

        # Sort cues chronologically so lookahead next_cue_start_ms bounds are accurate
        ordered_cues = sorted(request.cues, key=lambda c: (c.start_ms, c.end_ms))
        endpoint_key = pipeline.build_endpoint_key(llm_config)
        max_concurrency = max(1, cfg.max_concurrent_llm_requests)

        async def _translate_one(
            sem: asyncio.Semaphore,
            cue_idx: int,
        ) -> list[tuple[str, str]]:
            cue = ordered_cues[cue_idx]
            next_start = ordered_cues[cue_idx + 1].start_ms if cue_idx + 1 < len(ordered_cues) else None
            async with sem:
                try:
                    score, warning = await pipeline.translate_cue_with_warning(
                        cue=cue,
                        pack=pack,
                        source_language=request.source_language,
                        target_language=request.target_language,
                        llm_config=llm_config,
                        next_cue_start_ms=next_start,
                    )
                    events: list[tuple[str, str]] = [
                        ("score", score.model_dump_json(exclude_none=True))
                    ]
                    if warning is not None:
                        warn_code, warn_msg = warning
                        err_payload = SseErrorPayload(
                            cue_id=cue.cue_id,
                            code=warn_code,
                            message=warn_msg,
                        )
                        events.append(("error", err_payload.model_dump_json()))
                    return events
                except LlmProviderError as exc:
                    err_payload = SseErrorPayload(
                        cue_id=cue.cue_id,
                        code=exc.code,
                        message=exc.message,
                    )
                    return [("error", err_payload.model_dump_json())]

        async def event_generator() -> AsyncIterator[str]:
            started = time.perf_counter()
            translated_count = error_count = 0
            sem = asyncio.Semaphore(max_concurrency)
            tasks: dict[int, asyncio.Future[list[tuple[str, str]]]] = {}
            disconnected = False

            try:
                for idx, cue in enumerate(ordered_cues):
                    try:
                        # Probe sequentially until healthy, then schedule the remaining
                        # cues once and await them in caption order.
                        if not tasks and pipeline.is_llm_proven_healthy(endpoint_key):
                            for pending in range(idx, len(ordered_cues)):
                                work = _translate_one(sem, pending)
                                try:
                                    tasks[pending] = asyncio.create_task(work)
                                except Exception as exc:  # noqa: BLE001 - re-raised on await
                                    work.close()
                                    # Report scheduling failures in order with task failures.
                                    failed = asyncio.get_running_loop().create_future()
                                    failed.set_exception(exc)
                                    tasks[pending] = failed
                        if idx in tasks:
                            events = await tasks[idx]
                        else:
                            events = await _translate_one(sem, idx)
                    except Exception:
                        logger.exception("Translation failed for cue '%s'", cue.cue_id)
                        error = SseErrorPayload(
                            cue_id=cue.cue_id,
                            code="INTERNAL_ERROR",
                            message="Unable to translate this cue.",
                        )
                        events = [("error", error.model_dump_json())]

                    for kind, payload in events:
                        if kind == "score":
                            translated_count += 1
                        else:
                            error_count += 1
                        yield _format_sse(kind, payload)
            except (asyncio.CancelledError, GeneratorExit):
                disconnected = True
                raise
            finally:
                for task in tasks.values():
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks.values(), return_exceptions=True)
                if not disconnected:
                    done = SseDonePayload(
                        translated_count=translated_count,
                        error_count=error_count,
                        elapsed_ms=int((time.perf_counter() - started) * 1000),
                    )
                    yield _format_sse("done", done.model_dump_json())

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
