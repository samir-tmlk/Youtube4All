"""Unit and API integration tests for Translator API, LLM_MODE switch, BYOK, and timing."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from fastapi.testclient import TestClient
from sign_dsl import NonManualMarkers

from app.config import ResolvedLlmConfig, Settings
from app.main import create_app
from app.pipeline.segmenter import clean_caption_text, segment_into_clauses
from app.providers.llm_client import (
    LlmClauseDraft,
    LlmProviderError,
    LlmScoreDraft,
    LlmTokenDraft,
    OpenAICompatLlmClient,
    extract_json_payload,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


class _RecordingLlmClient(OpenAICompatLlmClient):
    def __init__(self, draft: LlmScoreDraft | None = None, error: LlmProviderError | None = None):
        super().__init__()
        self.draft = draft
        self.error = error
        self.seen_configs: list[ResolvedLlmConfig] = []

    async def generate_score_draft(self, *, config: ResolvedLlmConfig, **_kwargs) -> LlmScoreDraft:
        self.seen_configs.append(config)
        if self.error is not None:
            raise self.error
        assert self.draft is not None
        return self.draft


def test_llm_mode_switch_and_byok_override() -> None:
    settings = Settings(
        LLM_MODE="local",
        LOCAL_LLM_BASE_URL="http://localhost:11434/v1",
        LOCAL_LLM_MODEL="qwen3:8b",
        ONLINE_LLM_BASE_URL="https://api.openai.com/v1",
        ONLINE_LLM_MODEL="gpt-4.1-mini",
        ONLINE_LLM_API_KEY="server-key",
        ALLOW_CLIENT_BYOK_OVERRIDE=True,
    )

    local_cfg = settings.resolve_llm_config()
    assert local_cfg.mode == "local"
    assert local_cfg.base_url == "http://localhost:11434/v1"
    assert local_cfg.model == "qwen3:8b"

    online_byok = settings.resolve_llm_config(
        header_mode="online",
        header_base_url="https://api.groq.com/openai/v1",
        header_model="llama-3.3-70b-versatile",
        header_api_key="user-byok-key",
    )
    assert online_byok.mode == "online"
    assert online_byok.base_url == "https://api.groq.com/openai/v1"
    assert online_byok.model == "llama-3.3-70b-versatile"
    assert online_byok.api_key == "user-byok-key"

    locked = Settings(LLM_MODE="local", ALLOW_CLIENT_BYOK_OVERRIDE=False)
    ignored = locked.resolve_llm_config(header_mode="online", header_api_key="should-be-ignored")
    assert ignored.mode == "local"
    assert ignored.api_key != "should-be-ignored"


def test_health_packs_manifest_and_clip_etag() -> None:
    settings = Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs"))
    app = create_app(settings=settings)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["status"] == "ok"
    assert hdata["llm_mode"] == "local"
    assert "asl-starter" in hdata["available_packs"]

    packs = client.get("/v1/packs")
    assert packs.status_code == 200
    assert any(p["pack_id"] == "asl-starter" for p in packs.json()["packs"])

    manifest = client.get("/v1/packs/asl-starter/manifest")
    assert manifest.status_code == 200
    assert manifest.json()["pack_id"] == "asl-starter"
    assert client.get("/v1/packs/does-not-exist/manifest").status_code == 404

    # Case-insensitive sign lookup + ETag + 304 Not Modified
    clip_resp = client.get("/v1/packs/asl-starter/clips/hello")
    assert clip_resp.status_code == 200
    assert clip_resp.json()["sign_id"] == "HELLO"
    etag = clip_resp.headers["etag"]
    assert etag
    assert "max-age=86400" in clip_resp.headers["cache-control"]

    not_modified = client.get(
        "/v1/packs/asl-starter/clips/HELLO",
        headers={"If-None-Match": etag},
    )
    assert not_modified.status_code == 304

    assert client.get("/v1/packs/asl-starter/clips/NON_EXISTENT").status_code == 404


def test_hallucinated_sign_id_demoted_to_fingerspell_and_timing_monotonic() -> None:
    draft = LlmScoreDraft(
        clauses=[
            LlmClauseDraft(
                non_manual=NonManualMarkers(),
                tokens=[
                    LlmTokenDraft(kind="sign", sign_id="HELLO", locus="addressee"),
                    LlmTokenDraft(kind="sign", sign_id="QUANTUM_FLUX", locus="center"),
                    LlmTokenDraft(kind="sign", sign_id="GOOD", locus="center"),
                ],
            )
        ]
    )
    stub = _RecordingLlmClient(draft=draft)
    settings = Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs"))
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    resp = client.post(
        "/v1/translate/stream",
        headers={"X-LLM-Mode": "online", "X-LLM-Api-Key": "sk-test", "X-LLM-Model": "gpt-4.1-mini"},
        json={
            "video_id": "vid-1",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {"cue_id": "c1", "start_ms": 1000, "end_ms": 3000, "text": "Hello quantum flux good"},
                {"cue_id": "c2", "start_ms": 3100, "end_ms": 5000, "text": "Hello again"},
            ],
        },
    )
    assert resp.status_code == 200
    assert stub.seen_configs[0].mode == "online"
    assert stub.seen_configs[0].api_key == "sk-test"

    events = _parse_sse(resp.text)
    scores = [data for evt, data in events if evt == "score"]
    assert len(scores) == 2

    first_tokens = scores[0]["clauses"][0]["tokens"]
    assert first_tokens[0]["kind"] == "sign"
    assert first_tokens[0]["sign_id"] == "HELLO"
    assert first_tokens[1]["kind"] == "fingerspell"
    assert first_tokens[1]["text"] == "QUANTUMFLUX"
    assert first_tokens[2]["kind"] == "sign"
    assert first_tokens[2]["sign_id"] == "GOOD"

    # Strict monotonic non-overlapping timestamps bounded before next cue
    prev_end = 1000
    for tok in first_tokens:
        assert tok["start_ms"] >= prev_end
        assert tok["end_ms"] > tok["start_ms"]
        assert tok["end_ms"] <= 3100
        prev_end = tok["end_ms"]


def test_sse_error_event_when_fallback_disabled() -> None:
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_TIMEOUT", "Upstream model timed out"))
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ENABLE_HEURISTIC_FALLBACK=False,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-err",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [{"cue_id": "c1", "start_ms": 0, "end_ms": 2000, "text": "Hello world"}],
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[0][0] == "error"
    assert events[0][1]["code"] == "LLM_TIMEOUT"
    assert events[1][0] == "done"
    assert events[1][1]["error_count"] == 1


def test_heuristic_fallback_produces_valid_score_when_llm_offline() -> None:
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Connection refused"))
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ENABLE_HEURISTIC_FALLBACK=True,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-fallback",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {
                    "cue_id": "c1",
                    "start_ms": 500,
                    "end_ms": 3500,
                    "text": "Hello! Thank you for watching Youtube4All?",
                }
            ],
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[0][0] == "score"
    score = events[0][1]
    assert len(score["clauses"]) == 2
    assert score["clauses"][0]["tokens"][0]["sign_id"] == "HELLO"
    assert score["clauses"][1]["non_manual"]["sentence_type"] == "polar_question"
    assert score["clauses"][1]["tokens"][0]["sign_id"] == "THANK_YOU"


def test_segmenter_and_json_extractor() -> None:
    assert clean_caption_text("[Music] Hello   world! (Applause)") == "Hello world!"
    clauses = segment_into_clauses("Hello everyone! Do you want to learn ASL?")
    assert clauses == ["Hello everyone!", "Do you want to learn ASL?"]

    wrapped = "<think>planning...</think>\n```json\n{\"clauses\": []}\n```"
    assert extract_json_payload(wrapped) == {"clauses": []}


def test_x5_cors_hardening_circuit_breaker_and_immutable_clips() -> None:
    # 1. CORS must reject https://www.youtube.com page origin and allow pinned extension ID
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ALLOWED_EXTENSION_IDS="abcdefghijklmnop",
        LLM_BREAKER_THRESHOLD=2,
        LLM_BREAKER_COOLDOWN_SECONDS=30.0,
        ENABLE_HEURISTIC_FALLBACK=True,
    )
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Connection refused"))
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    yt_preflight = client.options(
        "/v1/translate/stream",
        headers={
            "Origin": "https://www.youtube.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert yt_preflight.headers.get("access-control-allow-origin") is None

    ext_preflight = client.options(
        "/v1/translate/stream",
        headers={
            "Origin": "chrome-extension://abcdefghijklmnop",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ext_preflight.headers.get("access-control-allow-origin") == "chrome-extension://abcdefghijklmnop"

    # 2. Versioned clip URL (?v=1.0) returns immutable Cache-Control
    vclip = client.get("/v1/packs/asl-starter/clips/HELLO?v=1.0")
    assert vclip.status_code == 200
    assert "immutable" in vclip.headers["cache-control"]

    # 3. Circuit breaker opens after 2 failures: 4 cues should only hit upstream LLM twice!
    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-breaker",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {"cue_id": "c1", "start_ms": 0, "end_ms": 1000, "text": "Hello"},
                {"cue_id": "c2", "start_ms": 1100, "end_ms": 2000, "text": "Thank you"},
                {"cue_id": "c3", "start_ms": 2100, "end_ms": 3000, "text": "Good"},
                {"cue_id": "c4", "start_ms": 3100, "end_ms": 4000, "text": "Video"},
            ],
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    scores = [data for evt, data in events if evt == "score"]
    assert len(scores) == 4
    assert len(stub.seen_configs) == 2  # Breaker short-circuited cues c3 and c4!
    # /health now reflects llm_reachable=False while breaker is open
    assert client.get("/health").json()["llm_reachable"] is False


def test_overcrowded_cue_keeps_identifier_within_timing_bounds() -> None:
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Offline"))
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ENABLE_HEURISTIC_FALLBACK=True,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    # Keep the identifier even when the dense caption cannot fit all eleven tokens.
    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-pacing",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {
                    "cue_id": "c-dense",
                    "start_ms": 0,
                    "end_ms": 2500,
                    "text": "Hello everyone today we want to learn python code build video Youtube4All",
                }
            ],
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    score = events[0][1]
    tokens = [tok for clause in score["clauses"] for tok in clause["tokens"]]
    assert 2 <= len(tokens) <= 6
    assert tokens[-1].get("text", tokens[-1].get("sign_id")) == "YOUTUBE4ALL"
    assert tokens[-1]["end_ms"] <= 2900
    assert all(t["start_ms"] < t["end_ms"] for t in tokens)
    assert all(a["end_ms"] <= b["start_ms"] for a, b in itertools.pairwise(tokens))


def test_fallback_keeps_unknown_content_in_order_with_tight_budgets() -> None:
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Offline"))
    client = TestClient(
        create_app(settings=Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs")), llm_client=stub)
    )
    texts = ["I need insulin", "Alice wants water", "Zelda 7 Alexandra 12345", "Z" * 51]
    response = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "meaning",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {"cue_id": str(i), "start_ms": 500 * i, "end_ms": 500 * (i + 1), "text": text}
                for i, text in enumerate(texts)
            ],
        },
    )
    content = [
        [t.get("sign_id") or t.get("text") for c in score["clauses"] for t in c["tokens"]]
        for kind, score in _parse_sse(response.text)
        if kind == "score"
    ]
    assert content == [
        ["I", "NEED", "INSULIN"],
        ["ALICE", "WANT", "WATER"],
        ["ZELDA", "7", "ALEXANDRA", "12345"],
        ["Z" * 48, "ZZZ"],
    ]


def test_spelling_budget_preserves_priority_and_order() -> None:
    from app.pipeline.timing import _prune_overcrowded_clauses

    tokens = [
        (LlmTokenDraft(kind="fingerspell", text="ZELDA"), 1500),
        (LlmTokenDraft(kind="sign", sign_id="WANT"), 420),
        (LlmTokenDraft(kind="sign", sign_id="WANT"), 420),
        (LlmTokenDraft(kind="fingerspell", text="7"), 300),
        (LlmTokenDraft(kind="fingerspell", text="RECIPE"), 1800),
        (LlmTokenDraft(kind="fingerspell", text="LET"), 900),
        (LlmTokenDraft(kind="sign", sign_id="WATER"), 420),
    ]

    def kept(ms: int):
        clauses = _prune_overcrowded_clauses(
            [(NonManualMarkers(), tokens)],
            budget_ms=ms,
            available_ms=ms,
            source_text="Zelda wants 7 recipe let water",
        )
        return [t.sign_id or t.text for _, items in clauses for t, _ in items]

    assert kept(7000) == ["ZELDA", "WANT", "WANT", "7", "RECIPE", "LET", "WATER"]
    assert kept(4800) == ["ZELDA", "WANT", "7", "RECIPE", "WATER"]
    assert kept(3000) == ["ZELDA", "WANT", "7", "WATER"]

    # An all-caps caption gives no name hint, so its spelling can still be trimmed.
    shouted = _prune_overcrowded_clauses(
        [(NonManualMarkers(), tokens)],
        budget_ms=3000,
        available_ms=3000,
        source_text="ZELDA WANTS 7 RECIPE LET WATER",
    )
    assert "7" in [t.text for _, items in shouted for t, _ in items]
    assert "ZELDA" not in [t.text for _, items in shouted for t, _ in items]


def test_api_error_404_trips_breaker_per_model_and_exposes_pack_revision() -> None:
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        LLM_BREAKER_THRESHOLD=2,
        LLM_BREAKER_COOLDOWN_SECONDS=30.0,
        ENABLE_HEURISTIC_FALLBACK=True,
    )
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_API_ERROR", "404 model not found"))
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    # X-9: manifest exposes deterministic content-hash revision header + ETag
    mresp = client.get("/v1/packs/asl-starter/manifest")
    assert mresp.status_code == 200
    assert len(mresp.headers.get("x-pack-revision", "")) == 12
    assert mresp.headers.get("etag") == f'"{mresp.headers["x-pack-revision"]}"'

    # 404 on deprecated Gemini model trips circuit breaker scoped to that model
    bad_headers = {
        "X-LLM-Mode": "online",
        "X-LLM-Base-Url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "X-LLM-Model": "gemini-2.5-flash-lite",
        "X-LLM-Api-Key": "test-key",
    }
    resp = client.post(
        "/v1/translate/stream",
        headers=bad_headers,
        json={
            "video_id": "vid-404",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {"cue_id": "c1", "start_ms": 0, "end_ms": 1500, "text": "Hello friends"},
                {"cue_id": "c2", "start_ms": 1600, "end_ms": 3000, "text": "Awesome video"},
                {"cue_id": "c3", "start_ms": 3100, "end_ms": 4500, "text": "Thank you"},
            ],
        },
    )
    assert resp.status_code == 200
    assert len(stub.seen_configs) == 2

    # /health scoped to the broken model reports llm_reachable=False
    bad_health = client.get(
        "/health",
        headers={
            "X-LLM-Mode": "online",
            "X-LLM-Base-Url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "X-LLM-Model": "gemini-2.5-flash-lite",
        },
    ).json()
    assert bad_health["llm_reachable"] is False

    # Switching to a valid model is immediately reachable (no cross-model cooldown lock)
    good_health = client.get(
        "/health",
        headers={
            "X-LLM-Mode": "online",
            "X-LLM-Base-Url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "X-LLM-Model": "gemini-2.5-flash",
        },
    ).json()
    assert good_health["llm_reachable"] is True


def test_fallback_stems_synonyms_and_reduces_fingerspelling() -> None:
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Offline"))
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ENABLE_HEURISTIC_FALLBACK=True,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-syn",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {
                    "cue_id": "c-yt",
                    "start_ms": 0,
                    "end_ms": 3200,
                    "text": "Actually my friends are really enjoying building awesome software today",
                }
            ],
        },
    )
    assert resp.status_code == 200
    score = _parse_sse(resp.text)[0][1]
    tokens = [tok for clause in score["clauses"] for tok in clause["tokens"]]
    sign_ids = [tok["sign_id"] for tok in tokens if tok["kind"] == "sign"]
    fingerspells = [tok for tok in tokens if tok["kind"] == "fingerspell"]

    assert len(sign_ids) >= 3
    assert len(fingerspells) == 0
    assert any(sid in sign_ids for sid in ("FRIEND", "BUILD", "GOOD", "CODE", "TODAY"))


def test_sse_parallel_lookahead_and_strict_chronological_order() -> None:
    import asyncio

    class _SlowParallelStub(OpenAICompatLlmClient):
        def __init__(self) -> None:
            super().__init__(timeout_seconds=5.0)
            self.in_flight = 0
            self.max_in_flight = 0
            self.calls = 0

        async def generate_score_draft(self, **kwargs):  # type: ignore[override]
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.06)
                return LlmScoreDraft(
                    clauses=[
                        LlmClauseDraft(
                            non_manual=NonManualMarkers(),
                            tokens=[LlmTokenDraft(kind="sign", sign_id="HELLO", locus="center")],
                        )
                    ]
                )
            finally:
                self.in_flight -= 1

    stub = _SlowParallelStub()
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        MAX_CONCURRENT_LLM_REQUESTS=4,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    # Deliberately pass cues out of order with distinct text (so cache doesn't deduplicate)
    cues = [
        {"cue_id": f"c{i}", "start_ms": i * 2000, "end_ms": i * 2000 + 1800, "text": f"Unique caption {i}"}
        for i in (3, 1, 5, 0, 4, 2)
    ]
    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-parallel",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": cues,
        },
    )
    assert resp.status_code == 200
    scores = [data for evt, data in _parse_sse(resp.text) if evt == "score"]
    assert [s["cue_id"] for s in scores] == ["c0", "c1", "c2", "c3", "c4", "c5"]
    assert stub.calls == 6
    assert 2 <= stub.max_in_flight <= 4


def test_sse_task_failures_preserve_order_and_terminal_counts(monkeypatch) -> None:
    import asyncio
    from unittest.mock import Mock

    import app.main as api

    draft = LlmScoreDraft(
        clauses=[
            LlmClauseDraft(
                non_manual=NonManualMarkers(), tokens=[LlmTokenDraft(kind="sign", sign_id="HELLO")]
            )
        ]
    )
    stub = _RecordingLlmClient(draft=draft)
    client = TestClient(
        create_app(settings=Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs")), llm_client=stub)
    )
    # Keep the first cue as the successful sequential probe. Fail one task
    # after scheduling and the next during creation, outside the provider.
    calls = 0

    async def fail():
        raise RuntimeError("private failure details")

    def schedule(work):
        nonlocal calls
        calls += 1
        if calls == 1:
            work.close()
            return asyncio.create_task(fail())
        if calls == 2:
            raise RuntimeError("scheduling failed")
        return asyncio.create_task(work)

    runtime = Mock(wraps=asyncio)
    runtime.create_task = schedule
    runtime.CancelledError = asyncio.CancelledError
    monkeypatch.setattr(api, "asyncio", runtime)
    response = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "failures",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [
                {
                    "cue_id": str(i),
                    "start_ms": 1000 * i,
                    "end_ms": 1000 * (i + 1),
                    "text": f"Hello {i}",
                }
                for i in range(4)
            ],
        },
    )
    events = _parse_sse(response.text)
    assert [kind for kind, _ in events] == ["score", "error", "error", "score", "done"]
    assert [data["cue_id"] for _, data in events[:-1]] == ["0", "1", "2", "3"]
    assert all(data["code"] == "INTERNAL_ERROR" for _, data in events[1:3])
    assert "private failure details" not in response.text
    assert events[-1][1]["translated_count"] == 2
    assert events[-1][1]["error_count"] == 2


def test_cancelled_stream_stops_without_terminal_event() -> None:
    import asyncio

    import pytest
    from sign_dsl import TranslateStreamRequest

    class CancelledProvider(OpenAICompatLlmClient):
        async def generate_score_draft(self, **kwargs):
            raise asyncio.CancelledError

    async def consume():
        app = create_app(
            settings=Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs")),
            llm_client=CancelledProvider(),
        )
        endpoint = next(r.endpoint for r in app.routes if r.path == "/v1/translate/stream")
        request = TranslateStreamRequest(
            video_id="disconnect",
            pack_id="asl-starter",
            source_language="en",
            target_language="ASL",
            cues=[{"cue_id": "c", "start_ms": 0, "end_ms": 1000, "text": "Hello"}],
        )
        response = await endpoint(request, None, None, None, None)
        with pytest.raises(asyncio.CancelledError):
            await anext(response.body_iterator)

    asyncio.run(consume())


def test_lru_translation_cache_reuses_draft_across_timestamps() -> None:
    draft = LlmScoreDraft(
        clauses=[
            LlmClauseDraft(
                non_manual=NonManualMarkers(),
                tokens=[
                    LlmTokenDraft(kind="sign", sign_id="HELLO", locus="addressee"),
                    LlmTokenDraft(kind="sign", sign_id="FRIEND", locus="center"),
                ],
            )
        ]
    )
    stub = _RecordingLlmClient(draft=draft)
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        TRANSLATION_CACHE_SIZE=64,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    resp1 = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-cache",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [{"cue_id": "c-first", "start_ms": 1000, "end_ms": 3000, "text": "Hello friends!"}],
        },
    )
    resp2 = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-cache",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [{"cue_id": "c-repeat", "start_ms": 50000, "end_ms": 52000, "text": "Hello friends!"}],
        },
    )
    assert resp1.status_code == 200
    assert resp2.status_code == 200
    # Second request hit LRU cache — LLM invoked only once!
    assert len(stub.seen_configs) == 1
    assert app.state.pipeline.cache_size == 1

    repeat_score = _parse_sse(resp2.text)[0][1]
    assert repeat_score["cue_id"] == "c-repeat"
    assert repeat_score["cue_start_ms"] == 50000
    assert repeat_score["cue_end_ms"] == 52000
    toks = repeat_score["clauses"][0]["tokens"]
    assert toks[0]["start_ms"] >= 50000 and toks[-1]["end_ms"] <= 52000


def test_r10c_fallback_emits_sanitized_nonfatal_sse_error_alongside_score() -> None:
    stub = _RecordingLlmClient(
        error=LlmProviderError(
            "LLM_API_ERROR",
            "404 model gemini-2.5-flash-lite retired (key sk-secret1234567890)",
        )
    )
    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        ENABLE_HEURISTIC_FALLBACK=True,
    )
    app = create_app(settings=settings, llm_client=stub)
    client = TestClient(app)

    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-r10c",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [{"cue_id": "c-err", "start_ms": 0, "end_ms": 2000, "text": "Hello friend"}],
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    scores = [data for evt, data in events if evt == "score"]
    errors = [data for evt, data in events if evt == "error"]
    done = next(data for evt, data in events if evt == "done")

    assert len(scores) == 1
    assert scores[0]["cue_id"] == "c-err"
    assert len(errors) == 1
    assert errors[0]["cue_id"] == "c-err"
    assert errors[0]["code"] == "LLM_API_ERROR"
    assert "gemini-2.5-flash-lite" in errors[0]["message"]
    assert "sk-secret1234567890" not in errors[0]["message"]
    assert "[REDACTED]" in errors[0]["message"]
    assert done["translated_count"] == 1
    assert done["error_count"] == 1


def test_x19_health_reports_actual_llm_reachability_and_caches_probe() -> None:
    # 1. Real unreachable local endpoint -> /health immediately reports llm_reachable=False
    offline_settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        LLM_MODE="local",
        LOCAL_LLM_BASE_URL="http://127.0.0.1:1/v1",
    )
    offline_client = TestClient(create_app(settings=offline_settings))
    resp = offline_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["llm_reachable"] is False

    # 2. Online mode (extension never sends X-LLM-Api-Key on /health) stays optimistically reachable until failure
    resp_online = offline_client.get(
        "/health",
        headers={"X-LLM-Mode": "online", "X-LLM-Model": "gpt-4.1-mini"},
    )
    assert resp_online.status_code == 200
    assert resp_online.json()["llm_reachable"] is True

    # 3. Cached probe + immediate flip to unreachable after first connection failure
    class _ProbingLlmClient(_RecordingLlmClient):
        def __init__(self, *, probe_result: bool, error: LlmProviderError | None = None):
            super().__init__(error=error)
            self.probe_result = probe_result
            self.probe_calls = 0

        async def probe_endpoint(self, config: ResolvedLlmConfig, *, timeout_seconds: float = 0.35) -> bool:
            _ = (config, timeout_seconds)
            self.probe_calls += 1
            return self.probe_result

    prober = _ProbingLlmClient(
        probe_result=True,
        error=LlmProviderError("LLM_CONNECTION_ERROR", "Connection refused"),
    )
    app = create_app(
        settings=Settings(
            PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
            LLM_BREAKER_THRESHOLD=3,
            ENABLE_HEURISTIC_FALLBACK=True,
        ),
        llm_client=prober,
    )
    client = TestClient(app)

    assert client.get("/health").json()["llm_reachable"] is True
    assert client.get("/health").json()["llm_reachable"] is True
    assert prober.probe_calls == 1  # Second /health hit the TTL cache

    # Single failed cue immediately marks endpoint unreachable before threshold=3 is reached
    stream_resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "vid-x19",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [{"cue_id": "c1", "start_ms": 0, "end_ms": 1500, "text": "Hello"}],
        },
    )
    assert stream_resp.status_code == 200
    assert client.get("/health").json()["llm_reachable"] is False


def test_retriever_scales_sub_15ms_at_2500_signs() -> None:
    import time

    from sign_dsl import LexiconEntry, PackManifest

    from app.pipeline.retriever import LexicalRetriever

    entries = [
        LexiconEntry(
            sign_id=f"SIGN_{i:04d}",
            gloss=f"WORD{i}",
            aliases=[f"word{i}", f"concept_{i}"],
            tags=["asl"],
            duration_ms=600,
            clip_path=f"clips/SIGN_{i:04d}.signclip.json",
        )
        for i in range(2498)
    ]
    entries.extend(
        [
            LexiconEntry(
                sign_id="PROGRAMMING",
                gloss="PROGRAMMING",
                aliases=["programming", "coding", "developer"],
                tags=["tech"],
                duration_ms=700,
                clip_path="clips/PROGRAMMING.signclip.json",
            ),
            LexiconEntry(
                sign_id="YOUTUBE",
                gloss="YOUTUBE",
                aliases=["youtube", "video", "channel"],
                tags=["media"],
                duration_ms=650,
                clip_path="clips/YOUTUBE.signclip.json",
            ),
        ]
    )
    manifest = PackManifest(
        version="1.0",
        pack_id="asl-scale-2500",
        language="ASL",
        display_name="Scale Test 2500",
        license="CC0-1.0",
        signs=entries,
    )

    retriever = LexicalRetriever()
    retriever.index_manifest(manifest)

    queries = [
        "Welcome to my YouTube channel about programming",
        "Let us learn coding and build software together",
        "concept_1234 is important for word500",
    ]
    t0 = time.perf_counter()
    for _ in range(20):
        for q in queries:
            res = retriever.retrieve("asl-scale-2500", q, top_k=40)
            assert len(res) == 40
    avg_ms = ((time.perf_counter() - t0) / (20 * len(queries))) * 1000.0
    assert avg_ms < 15.0, f"Retriever too slow at 2,500 signs: {avg_ms:.2f} ms/query"

    top = retriever.retrieve("asl-scale-2500", "YouTube programming tutorial", top_k=10)
    top_ids = {e.sign_id for e in top}
    assert "PROGRAMMING" in top_ids
    assert "YOUTUBE" in top_ids


def test_x22_timing_budgets_on_stroke_and_prunes_function_words_first() -> None:
    from sign_dsl import CaptionCue, LexiconEntry

    from app.pipeline.timing import align_draft_to_cue

    entries = {
        sid: LexiconEntry(
            sign_id=sid,
            gloss=sid,
            aliases=[sid.lower()],
            tags=["asl"],
            duration_ms=2200,  # Whole recorded clip is long...
            clip_path=f"clips/{sid}.signclip.json",
        )
        for sid in ("MY", "FRIEND", "AND", "FOR", "GO", "OUTSIDE")
    }
    # ...but trimmed stroke is ~800ms, so all 4 content signs fit in a 3.5s cue while AND/FOR are dropped first
    strokes = {sid: 800 for sid in entries}
    draft = LlmScoreDraft(
        clauses=[
            LlmClauseDraft(
                non_manual=NonManualMarkers(),
                tokens=[
                    LlmTokenDraft(kind="sign", sign_id="MY"),
                    LlmTokenDraft(kind="sign", sign_id="FRIEND"),
                    LlmTokenDraft(kind="sign", sign_id="AND"),
                    LlmTokenDraft(kind="sign", sign_id="FOR"),
                    LlmTokenDraft(kind="sign", sign_id="GO"),
                    LlmTokenDraft(kind="sign", sign_id="OUTSIDE"),
                ],
            )
        ]
    )
    score = align_draft_to_cue(
        draft=draft,
        cue=CaptionCue(cue_id="x22", start_ms=0, end_ms=3000, text="My friend and for go outside"),
        target_language="ASL",
        entries_by_id=entries,
        stroke_durations_by_id=strokes,
    )
    emitted = [t.sign_id for c in score.clauses for t in c.tokens]
    # Function words AND/FOR must be pruned BEFORE trailing content words GO/OUTSIDE
    assert "GO" in emitted and "OUTSIDE" in emitted
    assert "AND" not in emitted or "FOR" not in emitted


def test_x26_long_cue_caps_stretch_at_1_15x_and_drops_vocal_fillers() -> None:
    from sign_dsl import CaptionCue, LexiconEntry

    from app.pipeline.timing import align_draft_to_cue

    # 1. Vocal fillers ("um", "uh", "hmm") stripped inside sentences without hurting real words
    assert clean_caption_text("Um, hello uh friend, hmm good!") == "hello friend, good!"
    assert clean_caption_text("I, uhh, need an umbrella in summer.") == "I, need an umbrella in summer."
    assert clean_caption_text("Um... uh, hmm.") == ""

    entries = {
        sid: LexiconEntry(
            sign_id=sid,
            gloss=sid,
            aliases=[sid.lower()],
            tags=["asl"],
            duration_ms=1400,
            clip_path=f"clips/{sid}.signclip.json",
        )
        for sid in ("WORD", "SEASON", "SPRING")
    }
    strokes = {"WORD": 800, "SEASON": 800, "SPRING": 800}

    draft = LlmScoreDraft(
        clauses=[
            LlmClauseDraft(
                non_manual=NonManualMarkers(),
                tokens=[
                    LlmTokenDraft(kind="fingerspell", text="UM"),  # must be dropped
                    LlmTokenDraft(kind="sign", sign_id="WORD"),
                    LlmTokenDraft(kind="fingerspell", text="UH"),  # must be dropped
                    LlmTokenDraft(kind="sign", sign_id="SEASON"),
                    LlmTokenDraft(kind="fingerspell", text="HMM"),  # must be dropped
                    LlmTokenDraft(kind="sign", sign_id="SPRING"),
                ],
            )
        ]
    )

    # 2. Long 7,000 ms cue: last token ends early near 1.15x natural length, no speed_scale < 0.87
    long_score = align_draft_to_cue(
        draft=draft,
        cue=CaptionCue(
            cue_id="long-1",
            start_ms=1000,
            end_ms=8000,
            text="Um words and phrases about the season of spring.",
        ),
        target_language="ASL",
        entries_by_id=entries,
        stroke_durations_by_id=strokes,
    )
    long_tokens = [t for c in long_score.clauses for t in c.tokens]
    assert [t.sign_id for t in long_tokens] == ["WORD", "SEASON", "SPRING"]
    assert long_tokens[0].start_ms == 1000
    assert long_tokens[-1].end_ms <= 1000 + round(2400 * 1.15) + 2 * 65 + 5
    assert long_tokens[-1].end_ms < 5000  # Leaves the rest of the 7s cue empty for waiting pose
    assert long_score.cue_end_ms == 8000
    assert all(t.speed_scale >= 0.87 for t in long_tokens)

    # 3. Tight 2,200 ms cue: left untouched (no premature compression)
    tight_score = align_draft_to_cue(
        draft=draft,
        cue=CaptionCue(cue_id="tight-1", start_ms=1000, end_ms=3200, text="Words season spring."),
        target_language="ASL",
        entries_by_id=entries,
        stroke_durations_by_id=strokes,
        next_cue_start_ms=3200,
    )
    tight_tokens = [t for c in tight_score.clauses for t in c.tokens]
    assert tight_tokens[0].start_ms == 1000
    assert tight_tokens[-1].end_ms == 3200
    assert all(t.speed_scale >= 1.0 for t in tight_tokens)


def test_local_override_never_embeds_captions_online() -> None:
    from unittest.mock import AsyncMock

    settings = Settings(
        PACKS_ROOT=str(WORKTREE_ROOT / "packs"),
        LLM_MODE="online",
        ONLINE_LLM_API_KEY="server-key",
        ENABLE_DENSE_EMBEDDINGS=True,
        ALLOW_CLIENT_BYOK_OVERRIDE=True,
    )
    embeddings = AsyncMock()
    embeddings.embed_query.return_value = None
    stub = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Offline"))
    client = TestClient(create_app(settings=settings, llm_client=stub, embedding_client=embeddings))
    request = {
        "video_id": "privacy",
        "pack_id": "asl-starter",
        "source_language": "en",
        "target_language": "ASL",
        "cues": [{"cue_id": "a", "start_ms": 0, "end_ms": 2000, "text": "Hello"}],
    }
    url = "/v1/translate/stream"
    response = client.post(url, json=request, headers={"X-LLM-Mode": "local"})
    assert _parse_sse(response.text)[0][0] == "score"
    assert stub.seen_configs[0].mode == "local"
    embeddings.embed_query.assert_not_called()
    client.post(url, json=request)
    embeddings.embed_query.assert_awaited_once()
    assert embeddings.embed_query.await_args.kwargs["config"].mode == "online"


def test_dense_fallback_preserves_direction_and_does_not_sign_copula_as_morning() -> None:
    offline = _RecordingLlmClient(error=LlmProviderError("LLM_CONNECTION_ERROR", "Offline"))
    client = TestClient(create_app(
        settings=Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs"), ENABLE_HEURISTIC_FALLBACK=True),
        llm_client=offline,
    ))
    captions = ["i am hungry", "I help you", "you help me", "I am not hungry", "I love you Eman"]
    response = client.post("/v1/translate/stream", json={
        "video_id": "fast-speech",
        "pack_id": "asl-starter",
        "source_language": "en",
        "target_language": "ASL",
        "cues": [
            {"cue_id": str(i), "start_ms": i * 800, "end_ms": (i + 1) * 800, "text": text}
            for i, text in enumerate(captions)
        ],
    })
    scores = [score for event, score in _parse_sse(response.text) if event == "score"]
    words = [
        [t.get("sign_id") or t.get("text") for c in s["clauses"] for t in c["tokens"]]
        for s in scores
    ]
    assert words[0] == ["HUNGRY"]
    assert words[1] == ["I", "HELP", "YOU"]
    assert words[2] == ["YOU", "HELP", "I"]
    assert words[3] == ["NOT", "HUNGRY"]
    assert scores[3]["clauses"][0]["non_manual"]["negation"]
    assert words[4] == ["I", "LOVE", "YOU", "EMAN"]


def test_fallback_limits_continuous_fast_speech_but_keeps_short_phrases() -> None:
    from app.pipeline.timing import _prune_overcrowded_clauses

    signs = ["MOM", "HELP", "DAD", "HOME", "TODAY"]
    tokens = [(LlmTokenDraft(kind="sign", sign_id=s), 665) for s in signs]

    def kept(ms: int, gap: int = 0, fallback: bool = True) -> list[str | None]:
        result = _prune_overcrowded_clauses(
            [(NonManualMarkers(), tokens)],
            budget_ms=ms,
            available_ms=ms + gap,
            source_text="my mom is going to help my dad come back home today",
            fallback=fallback,
        )
        return [t.sign_id or t.text for _, items in result for t, _ in items]

    assert kept(2000) == signs[:3]
    assert kept(3000) == signs[:3]
    assert kept(4000) == signs[:4]
    assert kept(4000, gap=300) == signs
    assert kept(4000, fallback=False) == signs
    tokens.extend([
        (LlmTokenDraft(kind="sign", sign_id="PARIS", is_name=True), 665),
        (LlmTokenDraft(kind="sign", sign_id="NOT"), 665),
        (LlmTokenDraft(kind="fingerspell", text="42"), 600),
    ])
    assert kept(1000) == ["MOM", "PARIS", "NOT", "42"]
