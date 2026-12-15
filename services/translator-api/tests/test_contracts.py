"""Contract tests validating Track B outputs strictly against frozen Sign DSL v1.0 JSON Schemas."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient
from sign_dsl import NonManualMarkers

from app.config import Settings
from app.main import create_app
from app.providers.llm_client import (
    LlmClauseDraft,
    LlmScoreDraft,
    LlmTokenDraft,
    OpenAICompatLlmClient,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DIR = WORKTREE_ROOT / "packages" / "sign-dsl" / "schema"
STARTER_PACK_DIR = WORKTREE_ROOT / "packs" / "asl-starter"


def _load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


class _StubLlmClient(OpenAICompatLlmClient):
    async def generate_score_draft(self, **_kwargs) -> LlmScoreDraft:
        return LlmScoreDraft(
            clauses=[
                LlmClauseDraft(
                    non_manual=NonManualMarkers(
                        sentence_type="polar_question",
                        eyebrows="raised",
                        head_motion="tilt_forward",
                        negation=False,
                        intensity=0.8,
                    ),
                    tokens=[
                        LlmTokenDraft(kind="sign", sign_id="HELLO", locus="addressee"),
                        LlmTokenDraft(kind="sign", sign_id="YOU", locus="addressee"),
                        LlmTokenDraft(kind="sign", sign_id="WANT", locus="center"),
                        LlmTokenDraft(kind="fingerspell", text="YOUTUBE", locus="right_near"),
                    ],
                )
            ]
        )


def test_starter_pack_manifest_matches_frozen_schema() -> None:
    schema = _load_schema("pack_manifest.schema.json")
    manifest = json.loads((STARTER_PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)
    assert len(manifest["signs"]) >= 30


def test_all_starter_sign_clips_match_frozen_schema() -> None:
    schema = _load_schema("sign_clip.schema.json")
    manifest = json.loads((STARTER_PACK_DIR / "manifest.json").read_text(encoding="utf-8"))

    for entry in manifest["signs"]:
        clip_path = STARTER_PACK_DIR / entry["clip_path"]
        assert clip_path.is_file(), f"Missing clip file: {clip_path}"
        clip_data = json.loads(clip_path.read_text(encoding="utf-8"))
        jsonschema.validate(instance=clip_data, schema=schema)


def test_sse_sign_score_output_matches_frozen_schema() -> None:
    schema = _load_schema("sign_score.schema.json")
    settings = Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs"))
    app = create_app(settings=settings, llm_client=_StubLlmClient())
    client = TestClient(app)

    req_fixture = json.loads(
        (WORKTREE_ROOT / "packages" / "sign-dsl" / "fixtures" / "sample_translate_request.json").read_text(
            encoding="utf-8"
        )
    )
    resp = client.post("/v1/translate/stream", json=req_fixture)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    score_events = [data for evt, data in events if evt == "score"]
    done_events = [data for evt, data in events if evt == "done"]
    assert len(score_events) == 1
    assert len(done_events) == 1
    assert done_events[0]["translated_count"] == 1
    assert done_events[0]["error_count"] == 0

    jsonschema.validate(instance=score_events[0], schema=schema)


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


@pytest.mark.parametrize("fixture_name,schema_name", [
    ("sample_sign_score.json", "sign_score.schema.json"),
    ("sample_sign_clip_hello.json", "sign_clip.schema.json"),
    ("sample_pack_manifest.json", "pack_manifest.schema.json"),
])
def test_golden_fixtures_validate_against_schemas(fixture_name: str, schema_name: str) -> None:
    schema = _load_schema(schema_name)
    fixture = json.loads(
        (WORKTREE_ROOT / "packages" / "sign-dsl" / "fixtures" / fixture_name).read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(instance=fixture, schema=schema)
