"""Deterministic timing aligner and schema-safety sanitizer for SignScore outputs.

Enforces docs/API_CONTRACT.md invariants:
1. Every token with kind == 'sign' MUST reference a sign_id present in the active PackManifest.
   Unknown sign_ids are automatically converted into 'fingerspell' tokens.
2. Every token satisfies cue_start_ms <= start_ms < end_ms <= effective_end_ms
   (where effective_end_ms <= cue_end_ms + 400ms and never overlaps next_cue_start_ms).
3. Tokens across all clauses in a cue are strictly ordered and non-overlapping.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from sign_dsl import (
    CaptionCue,
    LexiconEntry,
    NonManualMarkers,
    SignClause,
    SignLanguageCode,
    SignScore,
    SignToken,
)

from app.providers.llm_client import LlmClauseDraft, LlmScoreDraft, LlmTokenDraft

_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_FILLER_FINGERSPELL_RE = re.compile(r"^(?:UM+|UH+|HMM+)$")
_MIN_TOKEN_MS = 120
_MIN_SIGN_BUDGET_MS = 420
_DEFAULT_GAP_MS = 65
_DEFAULT_PAUSE_MS = 220
_MS_PER_FINGERSPELL_CHAR = 300
_MAX_OVERRUN_MS = 400
# Comfortable signing compression ceiling before pruning redundant/overcrowded tokens
_MAX_COMFORTABLE_SPEED = 1.25
# Slowest stretch allowed on long cues (matches extension pacing.ts MAX_STRETCH = 1.15, X-26)
_MAX_STRETCH_FACTOR = 1.15

# Low-information function/filler signs dropped BEFORE content words when a cue is overcrowded (X-22)
_FUNCTION_SIGN_IDS: frozenset[str] = frozenset(
    {
        "AND", "FOR", "THE", "A", "AN", "TO", "OF", "IN", "ON", "AT", "WITH",
        "THAT", "THIS", "THESE", "THOSE", "IS", "ARE", "WAS", "WERE", "BE",
        "BEEN", "OR", "BUT", "SO", "THEN", "IF", "AS", "BY", "FROM", "ABOUT",
        "ALSO", "VERY", "JUST", "REALLY", "WELL", "OKAY", "MAYBE", "STILL",
        "EVEN", "ONLY", "TOO", "INTO", "OVER",
    }
)


def name_hints(source_text: str) -> set[str]:
    """Spelled forms of the caption's likely names: capitalised words and numbers.

    A caption typed in all caps (3+ words) carries no capital hint, so only its
    numbers count. Short all-caps captions are usually names or acronyms.
    """
    letters = [ch for ch in source_text if ch.isalpha()]
    shouted = len(source_text.split()) >= 3 and sum(ch.isupper() for ch in letters) > 0.6 * len(letters)
    hints: set[str] = set()
    for word in re.findall(r"[a-zA-Z0-9']+", source_text):
        if (not shouted and word[0].isupper()) or any(ch.isdigit() for ch in word):
            text = word.replace("'", "").upper()
            hints.update(text[i : i + 48] for i in range(0, len(text), 48))
    return hints


def ensure_names(draft: LlmScoreDraft, source_text: str) -> LlmScoreDraft:
    """Flag the names the draft lists and insert any it forgot, near their place in the caption.

    The LLM lists the caption's names (it recognises them even in lowercase auto
    captions); a listed name with no token is spelled in, so it is never lost.
    """
    wanted: list[tuple[str, str]] = []
    for name in draft.names:
        spelled = sanitize_fingerspell_text(name)
        if spelled and not _FILLER_FINGERSPELL_RE.match(spelled) and spelled not in (w for _, w in wanted):
            wanted.append((name, spelled))
    if not wanted:
        return draft

    def key(tok: LlmTokenDraft) -> str:
        return sanitize_fingerspell_text(tok.text or "") if tok.kind == "fingerspell" else (tok.sign_id or "").upper()

    clauses = [clause.model_copy(update={"tokens": list(clause.tokens)}) for clause in draft.clauses]
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9']+", source_text)]
    for name, spelled in wanted:
        found = False
        for clause in clauses:
            for i, tok in enumerate(clause.tokens):
                if tok.kind != "pause" and key(tok) == spelled:
                    clause.tokens[i] = tok.model_copy(update={"is_name": True})
                    found = True
        if found:
            continue
        ci, ti = _insertion_point(clauses, words, name, key)
        clauses[ci].tokens.insert(
            ti, LlmTokenDraft(kind="fingerspell", text=spelled, locus="right_near", is_name=True)
        )
    return draft.model_copy(update={"clauses": clauses})


def _insertion_point(
    clauses: list[LlmClauseDraft], words: list[str], name: str, key: Callable[[LlmTokenDraft], str]
) -> tuple[int, int]:
    """Where a forgotten name goes: right after the token of the closest caption word before it."""
    first = name.split()[0].lower() if name.split() else ""
    at = words.index(first) if first in words else len(words)
    if at == 0:
        return 0, 0
    for word in reversed(words[:at]):
        spelled = sanitize_fingerspell_text(word)
        for ci in range(len(clauses) - 1, -1, -1):
            for ti in range(len(clauses[ci].tokens) - 1, -1, -1):
                if key(clauses[ci].tokens[ti]) == spelled:
                    return ci, ti + 1
    # No anchor: same relative place as in the caption, rounded towards the end.
    flat = [(ci, ti) for ci, clause in enumerate(clauses) for ti in range(len(clause.tokens))]
    idx = -(-at * len(flat) // max(1, len(words)))
    if idx >= len(flat):
        return len(clauses) - 1, len(clauses[-1].tokens)
    return flat[idx]


def _prune_overcrowded_clauses(
    clauses: list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]],
    *,
    budget_ms: int,
    source_text: str,
    available_ms: int,
    fallback: bool = False,
) -> list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]]:
    """Rank removable tokens by meaning, then emit the survivors in source order."""
    count = sum(len(tokens) for _, tokens in clauses)
    # Budget continuous signing at the player floor. Mixed cues already
    # pay per letter and need room for the phrase around a spelled name.
    continuous = all(tok.kind == "sign" and not tok.is_name for _, tokens in clauses for tok, _ in tokens)

    def cost(ms: int) -> int:
        return max(665, ms) if continuous else ms

    duration = sum(cost(ms) for _, tokens in clauses for _, ms in tokens)
    duration += _DEFAULT_GAP_MS * max(0, count - 1)
    # Match the model's one concept per second for word-by-word fallback.
    # Give a short phrase three slots and reserve extra slots for names.
    name_count = sum(tok.is_name for _, tokens in clauses for tok, _ in tokens)
    # Keep the stroke budget alone below 150 words/minute or with a pause.
    fast = len(source_text.split()) * 1000 > 2.5 * budget_ms
    continuous_speech = available_ms - budget_ms < 100
    limit = count
    if fallback and fast and continuous_speech:
        limit = max(3, round(budget_ms / 1000)) + name_count
    if duration <= budget_ms and count <= limit:
        return clauses

    # Sanitized tokens are uppercase. Recover name hints from the original caption.
    protected = name_hints(source_text)

    # Ties are removed from the end. Reserve the overrun and compression
    # allowance for lexical signs, rather than spending it on optional spelling.
    pause, function, repeat, spelling, context, content = range(6)
    # Only the word-for-word fallback needs compression here. A model has
    # already chosen its concepts. Keep mixed cues and clause boundaries intact.
    compact = fallback and continuous and len(clauses) == 1
    candidates = []
    for ci, (_, tokens) in enumerate(clauses):
        seen = set()
        ids = [tok.sign_id for tok, _ in tokens]
        # Never erase the direction of a verb ("I help you" vs "you help me").
        roles = sum(sid in {"I", "YOU", "WE", "ME", "HE", "SHE", "THEY", "HESHEIT"} for sid in ids)
        for ti, (tok, _) in enumerate(tokens):
            text = tok.text or ""
            if tok.is_name or any(ch.isdigit() for ch in tok.sign_id or ""):
                continue
            if tok.kind == "pause":
                rank = pause
            elif tok.kind == "fingerspell":
                if text in protected or text in {"NOT", "NO", "NEVER"} or any(ch.isdigit() for ch in text):
                    continue
                rank = spelling
            elif tok.sign_id in {"NOT", "NO", "NEVER"}:
                continue
            elif tok.sign_id in _FUNCTION_SIGN_IDS:
                rank = function
            elif tok.sign_id in seen:
                rank = repeat
            elif compact and (
                tok.sign_id in {"MY", "YOUR", "OUR", "MUCH"}
                or (roles == 1 and tok.sign_id in {"I", "WE", "YOU"} and ti < len(ids) - 1)
                or (len(ids) > 2 and tok.sign_id in {"NOW", "PLEASE", "TOGETHER"})
            ):
                rank = context
            else:
                seen.add(tok.sign_id)
                rank = content
            candidates.append((rank, len(text), -ci, -ti))

    removed: set[tuple[int, int]] = set()
    for rank, length, neg_ci, neg_ti in sorted(candidates):
        if (duration <= budget_ms and count <= limit) or count <= 1:
            break
        if rank == content and (
            count - name_count <= 3
            or (count <= limit and duration <= available_ms * _MAX_COMFORTABLE_SPEED)
        ):
            break
        # A long unknown can carry the point of a short phrase ("I need insulin").
        if (
            rank == spelling
            and count <= 3
            and (
                length >= 7
                or (
                    count == 2 and length >= 4 and duration <= available_ms * _MAX_COMFORTABLE_SPEED
                )
            )
        ):
            continue
        ci, ti = -neg_ci, -neg_ti
        removed.add((ci, ti))
        duration -= cost(clauses[ci][1][ti][1]) + _DEFAULT_GAP_MS
        count -= 1

    kept = []
    for ci, (markers, tokens) in enumerate(clauses):
        remaining = [item for ti, item in enumerate(tokens) if (ci, ti) not in removed]
        if remaining:
            kept.append((markers, remaining))
    return kept


def sanitize_fingerspell_text(raw: str) -> str:
    """Normalize fingerspell text to uppercase alphanumeric characters (1..48 chars)."""
    cleaned = _ALNUM_RE.sub("", raw.upper())
    return cleaned[:48]


def _normalize_draft_token(
    tok: LlmTokenDraft,
    entries_by_id: dict[str, LexiconEntry],
    stroke_durations_by_id: dict[str, int] | None = None,
) -> tuple[LlmTokenDraft, int] | None:
    """Sanitize a single draft token and estimate its natural played duration in ms (stroke length, X-22)."""
    if tok.kind == "sign":
        norm_id = (tok.sign_id or "").strip().upper().replace("-", "_").replace(" ", "_")
        if norm_id in entries_by_id:
            entry = entries_by_id[norm_id]
            clean_tok = LlmTokenDraft(
                kind="sign",
                sign_id=entry.sign_id,
                text=None,
                locus=tok.locus,
                dominant_hand=tok.dominant_hand,
                is_name=tok.is_name,
            )
            natural_dur = (
                stroke_durations_by_id.get(norm_id, entry.duration_ms)
                if stroke_durations_by_id is not None
                else entry.duration_ms
            )
            return clean_tok, max(_MIN_SIGN_BUDGET_MS, natural_dur)
        # Demote unknown/hallucinated sign_id to fingerspelling (never fingerspell vocal fillers)
        fallback_text = sanitize_fingerspell_text(tok.text or norm_id.replace("_", ""))
        if not fallback_text or _FILLER_FINGERSPELL_RE.match(fallback_text):
            return None
        clean_tok = LlmTokenDraft(
            kind="fingerspell",
            sign_id=None,
            text=fallback_text,
            locus=tok.locus,
            dominant_hand=tok.dominant_hand,
            is_name=tok.is_name,
        )
        return clean_tok, max(300, len(fallback_text) * _MS_PER_FINGERSPELL_CHAR)

    if tok.kind == "fingerspell":
        cleaned = sanitize_fingerspell_text(tok.text or tok.sign_id or "")
        if not cleaned or _FILLER_FINGERSPELL_RE.match(cleaned):
            return None
        clean_tok = LlmTokenDraft(
            kind="fingerspell",
            sign_id=None,
            text=cleaned,
            locus=tok.locus,
            dominant_hand=tok.dominant_hand,
            is_name=tok.is_name,
        )
        return clean_tok, max(300, len(cleaned) * _MS_PER_FINGERSPELL_CHAR)

    # kind == "pause"
    return (
        LlmTokenDraft(
            kind="pause",
            sign_id=None,
            text=None,
            locus=tok.locus,
            dominant_hand=tok.dominant_hand,
        ),
        _DEFAULT_PAUSE_MS,
    )


def align_draft_to_cue(
    *,
    draft: LlmScoreDraft,
    cue: CaptionCue,
    target_language: SignLanguageCode,
    entries_by_id: dict[str, LexiconEntry],
    stroke_durations_by_id: dict[str, int] | None = None,
    next_cue_start_ms: int | None = None,
    fallback: bool = False,
) -> SignScore:
    """Convert an untimed LlmScoreDraft into a contract-valid, time-aligned SignScore."""
    cue_start = cue.start_ms
    cue_end = max(cue.end_ms, cue_start + _MIN_TOKEN_MS)

    # Allow slight natural overflow up to +400ms only if it doesn't overlap the next cue
    max_end = cue_end + _MAX_OVERRUN_MS
    if next_cue_start_ms is not None:
        max_end = min(max_end, max(cue_end, next_cue_start_ms))

    # 1. Sanitize tokens across clauses
    sanitized_clauses: list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]] = []
    for clause in draft.clauses:
        clean_tokens: list[tuple[LlmTokenDraft, int]] = []
        for raw_tok in clause.tokens:
            norm = _normalize_draft_token(raw_tok, entries_by_id, stroke_durations_by_id)
            if norm is not None:
                clean_tokens.append(norm)
        if clean_tokens:
            sanitized_clauses.append((clause.non_manual, clean_tokens))

    # Ensure at least one valid clause/token even for punctuation-only cues
    if not sanitized_clauses:
        fallback_word = sanitize_fingerspell_text(cue.text)
        if fallback_word:
            fallback_tok = (
                LlmTokenDraft(kind="fingerspell", text=fallback_word[:16], locus="center"),
                max(300, len(fallback_word[:16]) * _MS_PER_FINGERSPELL_CHAR),
            )
        else:
            fallback_tok = (
                LlmTokenDraft(kind="pause", locus="center"),
                cue_end - cue_start,
            )
        sanitized_clauses.append((NonManualMarkers(), [fallback_tok]))

    # 2. Compute comfortable pacing budget & prune overcrowded cues so signing stays readable
    cue_window_ms = cue_end - cue_start
    max_available_ms = max(cue_window_ms, max_end - cue_start)
    sanitized_clauses = _prune_overcrowded_clauses(
        sanitized_clauses,
        budget_ms=cue_window_ms,
        source_text=cue.text,
        available_ms=max_available_ms,
        fallback=fallback,
    )

    flat_durations = [dur for _, toks in sanitized_clauses for _, dur in toks]
    token_count = len(flat_durations)
    if token_count > max_available_ms:
        raise ValueError("Too many tokens to assign distinct millisecond intervals")
    total_natural_ms = sum(flat_durations)
    has_non_pause = any(
        tok.kind != "pause" for _, toks in sanitized_clauses for tok, _ in toks
    )
    est_gaps_ms = _DEFAULT_GAP_MS * max(0, token_count - 1)
    max_stretched_ms = round(total_natural_ms * _MAX_STRETCH_FACTOR) + est_gaps_ms

    # Extend up to max_end when speech is tight; on long cues, cap stretch at 1.15x natural length
    # and keep tokens at the start of the cue so the avatar returns calmly to rest (X-26).
    if total_natural_ms > cue_window_ms and max_end > cue_end:
        available_end = min(max_end, cue_start + total_natural_ms)
    elif has_non_pause and cue_window_ms > max_stretched_ms:
        available_end = max(cue_start + token_count, cue_start + max_stretched_ms)
    else:
        available_end = cue_end

    available_ms = max(1, available_end - cue_start)
    gap_ms = _DEFAULT_GAP_MS if available_ms >= token_count * (_MIN_TOKEN_MS + _DEFAULT_GAP_MS) else 0
    total_gaps_ms = gap_ms * max(0, token_count - 1)
    usable_ms = max(token_count, available_ms - total_gaps_ms)

    # 3. Assign non-overlapping proportional intervals + realistic speed_scale
    scale = usable_ms / max(1, total_natural_ms)
    cursor_ms = cue_start
    built_clauses: list[SignClause] = []
    remaining_tokens = token_count

    for non_manual, clause_toks in sanitized_clauses:
        timed_tokens: list[SignToken] = []
        for draft_tok, natural_dur in clause_toks:
            remaining_tokens -= 1
            if remaining_tokens == 0:
                end_ms = max(cursor_ms + 1, available_end)
            else:
                alloc = max(1, round(natural_dur * scale))
                # Guarantee at least 1ms for every remaining token + gaps
                latest_allowed_end = available_end - remaining_tokens * (1 + gap_ms)
                end_ms = min(latest_allowed_end, cursor_ms + alloc)
                end_ms = max(cursor_ms + 1, end_ms)

            actual_dur = end_ms - cursor_ms
            speed_scale = round(min(2.0, max(0.5, natural_dur / max(1, actual_dur))), 2)

            timed_tokens.append(
                SignToken(
                    kind=draft_tok.kind,
                    sign_id=draft_tok.sign_id if draft_tok.kind == "sign" else None,
                    text=draft_tok.text if draft_tok.kind == "fingerspell" else None,
                    start_ms=cursor_ms,
                    end_ms=end_ms,
                    locus=draft_tok.locus,
                    dominant_hand=draft_tok.dominant_hand,
                    speed_scale=speed_scale,
                    is_name=True if draft_tok.is_name and draft_tok.kind != "pause" else None,
                )
            )
            cursor_ms = min(available_end, end_ms + gap_ms)

        built_clauses.append(SignClause(non_manual=non_manual, tokens=timed_tokens))

    effective_cue_end = max(cue_end, built_clauses[-1].tokens[-1].end_ms)
    return SignScore(
        version="1.0",
        language=target_language,
        cue_id=cue.cue_id,
        cue_start_ms=cue_start,
        cue_end_ms=effective_cue_end,
        source_text=cue.text,
        clauses=built_clauses,
    )
