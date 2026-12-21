"""Names (proper nouns, places, brands, acronyms, numbers) are never lost (API contract invariant 6)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from sign_dsl import NonManualMarkers

from app.config import Settings
from app.main import create_app
from app.pipeline.timing import _prune_overcrowded_clauses, ensure_names
from app.providers.llm_client import (
    LlmClauseDraft,
    LlmProviderError,
    LlmScoreDraft,
    LlmTokenDraft,
    OpenAICompatLlmClient,
    build_dynamic_response_schema,
    build_translation_messages,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


class _StubLlm(OpenAICompatLlmClient):
    def __init__(self, draft: LlmScoreDraft | None = None, error: LlmProviderError | None = None):
        super().__init__()
        self.draft = draft
        self.error = error

    async def generate_score_draft(self, **_kwargs) -> LlmScoreDraft:
        if self.error is not None:
            raise self.error
        assert self.draft is not None
        return self.draft


def _sign(sign_id: str) -> LlmTokenDraft:
    return LlmTokenDraft(kind="sign", sign_id=sign_id)


def _spell(text: str, is_name: bool = False) -> LlmTokenDraft:
    return LlmTokenDraft(kind="fingerspell", text=text, is_name=is_name)


def _draft(tokens: list[LlmTokenDraft], names: list[str]) -> LlmScoreDraft:
    return LlmScoreDraft(clauses=[LlmClauseDraft(non_manual=NonManualMarkers(), tokens=tokens)], names=names)


def _translate(llm: _StubLlm, text: str, start: int = 1000, end: int = 3080) -> list[dict]:
    client = TestClient(create_app(settings=Settings(PACKS_ROOT=str(WORKTREE_ROOT / "packs")), llm_client=llm))
    resp = client.post(
        "/v1/translate/stream",
        json={
            "video_id": "names",
            "pack_id": "asl-starter",
            "source_language": "en",
            "target_language": "ASL",
            "cues": [{"cue_id": "c", "start_ms": start, "end_ms": end, "text": text}],
        },
    )
    for block in resp.text.split("\n\n"):
        if block.startswith("event: score"):
            score = json.loads(block.split("data: ", 1)[1])
            return [tok for clause in score["clauses"] for tok in clause["tokens"]]
    raise AssertionError(resp.text)


def _ids(tokens: list[dict]) -> list[str]:
    return [tok.get("sign_id") or tok.get("text") for tok in tokens]


def test_name_the_llm_forgot_is_spelled_back_after_the_word_before_it() -> None:
    # A name restored after translation must not displace YOU, even without slack.
    tokens = _translate(_StubLlm(_draft([_sign("I"), _sign("LOVE"), _sign("YOU")], ["Eman"])), "I love you Eman")
    assert _ids(tokens) == ["I", "LOVE", "YOU", "EMAN"]
    assert tokens[-1]["is_name"] is True
    assert all("is_name" not in tok for tok in tokens[:-1])
    short = _translate(
        _StubLlm(_draft([_sign("I"), _sign("LOVE"), _sign("YOU")], ["Eman"])),
        "I love you Eman",
        end=1650,
    )
    assert _ids(short) == ["I", "LOVE", "YOU", "EMAN"]


def test_lowercase_caption_names_are_flagged_kept_and_ordered() -> None:
    draft = _draft([_spell("ALEXANDRA"), _sign("WANT"), _sign("WATER")], ["alexandra", "paris"])
    tokens = _translate(_StubLlm(draft), "alexandra wants water from paris", end=5080)
    assert _ids(tokens) == ["ALEXANDRA", "WANT", "WATER", "PARIS"]
    assert [tok.get("is_name", False) for tok in tokens] == [True, False, False, True]
    # In a caption too short for everything, the names are what stays.
    short = _ids(_translate(_StubLlm(draft), "alexandra wants water from paris", end=2080))
    assert short[0] == "ALEXANDRA" and short[-1] == "PARIS"


def test_a_listed_name_already_present_is_flagged_not_duplicated() -> None:
    draft = _draft([_sign("I"), _sign("LOVE"), _spell("EMAN")], ["Eman", "eman", "uh"])
    fixed = ensure_names(draft, "I love Eman")
    tokens = fixed.clauses[0].tokens
    assert [t.sign_id or t.text for t in tokens] == ["I", "LOVE", "EMAN"]
    assert tokens[-1].is_name is True


def test_name_at_the_start_goes_first() -> None:
    fixed = ensure_names(_draft([_sign("WANT"), _sign("WATER")], ["Zelda"]), "zelda wants water")
    assert [t.sign_id or t.text for t in fixed.clauses[0].tokens] == ["ZELDA", "WANT", "WATER"]


def test_pruning_never_drops_a_flagged_name_even_without_capitals() -> None:
    tokens = [
        (_spell("ALEXANDRA", is_name=True), 2700),
        (_sign("WANT"), 420),
        (_spell("LET"), 900),
        (_spell("RECIPE"), 1800),
        (_sign("WATER"), 420),
    ]
    kept = _prune_overcrowded_clauses(
        [(NonManualMarkers(), tokens)],
        budget_ms=2500,
        available_ms=2500,
        source_text="alexandra wants let recipe water",
    )
    texts = [t.sign_id or t.text for _, items in kept for t, _ in items]
    assert "ALEXANDRA" in texts
    assert "LET" not in texts


def test_fallback_flags_capitalised_words_and_numbers() -> None:
    llm = _StubLlm(error=LlmProviderError("LLM_CONNECTION_ERROR", "Offline"))
    tokens = _translate(llm, "I love you Eman, see you at 7", end=6000)
    flagged = [tok.get("text") for tok in tokens if tok.get("is_name")]
    assert "EMAN" in flagged
    assert "7" in flagged


def test_prompt_and_schema_ask_for_names() -> None:
    messages = build_translation_messages(
        source_text="i love you eman",
        clauses_hint=["i love you eman"],
        source_language="en",
        target_language="ASL",
        candidates=[],
        cue_duration_ms=2080,
    )
    system = messages[0]["content"]
    assert "NOT counting names" in system
    assert "AT MOST 2 tokens" in system
    assert "keep who acts on whom" in system
    assert "Never paraphrase, shorten or omit a name" in system
    assert "at most 1 per caption" not in system
    schema = build_dynamic_response_schema(["I", "LOVE", "YOU"])["schema"]
    assert "names" in schema["required"]
    token_schema = schema["properties"]["clauses"]["items"]["properties"]["tokens"]["items"]
    assert "is_name" in token_schema["required"]
