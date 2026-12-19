"""End-to-End Cycle-Consistency Benchmark (Back-Translation) for Youtube4All.

Evaluates the full closed-loop translation + avatar animation + sign recognition stack
on 36 curated realistic YouTube caption cues:

  English YouTube Caption
    -> TranslationPipeline (LLM: e.g. gemini-3.5-flash-lite | heuristic fallback)
    -> SignScore JSON (validated 100% against sign_score.schema.json + timing invariants)
    -> Load each .signclip.json -> VRM 1.0 FK -> ONNX Sign Recognizer
    -> Predicted gloss sequence (with per-sign Top-1 / Top-5 accuracy & confidence)
    -> Back-translate (predicted glosses + non-manual markers -> English)
    -> Semantic similarity vs original English caption (cosine similarity + token F1)

Exports reports to `evals/cycle_consistency_report.md` and `evals/cycle_consistency_report.json`.

Usage:
  uv run python scripts/eval_cycle_consistency.py --mode heuristic
  uv run python scripts/eval_cycle_consistency.py --mode live --llm-mode online --model gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import numpy as np
from openai import AsyncOpenAI
from sign_dsl import CaptionCue, NonManualMarkers, SignScore

from app.config import ResolvedLlmConfig, Settings
from app.packs.registry import LoadedPack, PackRegistry
from app.pipeline.retriever import LexicalRetriever
from app.pipeline.translator import TranslationPipeline
from app.providers.embeddings_client import OpenAICompatEmbeddingClient
from app.providers.llm_client import LlmProviderError, OpenAICompatLlmClient

# Make sibling `motion_pipeline` importable when running from `services/translator-api`
_REPO_ROOT = Path(__file__).resolve().parents[3]
_MOTION_SRC = _REPO_ROOT / "tools" / "motion-pipeline" / "src"
if _MOTION_SRC.is_dir() and str(_MOTION_SRC) not in sys.path:
    sys.path.insert(0, str(_MOTION_SRC))

# 36 curated realistic YouTube caption cues covering statements, questions, negations,
# imperatives, exclamations, proper nouns, and everyday conversational ASL vocabulary.
CYCLE_CONSISTENCY_CUES: list[CaptionCue] = [
    CaptionCue(cue_id="cc-01", start_ms=0, end_ms=2600, text="Hello everyone! Welcome back to my channel today."),
    CaptionCue(cue_id="cc-02", start_ms=2700, end_ms=5200, text="Thank you so much for watching this video."),
    CaptionCue(cue_id="cc-03", start_ms=5300, end_ms=7900, text="Please listen carefully and look at the screen."),
    CaptionCue(cue_id="cc-04", start_ms=8000, end_ms=10600, text="Where is the best place to drink cold water?"),
    CaptionCue(cue_id="cc-05", start_ms=10700, end_ms=13200, text="Do you want to eat fresh pizza tonight?"),
    CaptionCue(cue_id="cc-06", start_ms=13300, end_ms=15900, text="No, I do not like rainy weather in the morning."),
    CaptionCue(cue_id="cc-07", start_ms=16000, end_ms=18600, text="Why is our small dog sleeping on the bed?"),
    CaptionCue(cue_id="cc-08", start_ms=18700, end_ms=21300, text="My friend and family love going outside to the park."),
    CaptionCue(cue_id="cc-09", start_ms=21400, end_ms=24000, text="Look at that fast red car driving down the street!"),
    CaptionCue(cue_id="cc-10", start_ms=24100, end_ms=26700, text="Stop and wait before you open the green door."),
    CaptionCue(cue_id="cc-11", start_ms=26800, end_ms=29500, text="How do you make hot chocolate milk at home?"),
    CaptionCue(cue_id="cc-12", start_ms=29600, end_ms=32200, text="First wash your hands with warm water and soap."),
    CaptionCue(cue_id="cc-13", start_ms=32300, end_ms=34900, text="Then cut the yellow banana and red apple into pieces."),
    CaptionCue(cue_id="cc-14", start_ms=35000, end_ms=37600, text="Tomorrow morning we will fly on a big airplane."),
    CaptionCue(cue_id="cc-15", start_ms=37700, end_ms=40300, text="Who saw the blue bird sitting in the tall tree?"),
    CaptionCue(cue_id="cc-16", start_ms=40400, end_ms=43000, text="Can you help me find my black book and glasses?"),
    CaptionCue(cue_id="cc-17", start_ms=43100, end_ms=45700, text="I am very happy because our team finished the work."),
    CaptionCue(cue_id="cc-18", start_ms=45800, end_ms=48400, text="Do not forget to call your mother and father tonight."),
    CaptionCue(cue_id="cc-19", start_ms=48500, end_ms=51100, text="What time does the new school bus arrive here?"),
    CaptionCue(cue_id="cc-20", start_ms=51200, end_ms=53800, text="The cute white cat jumped up onto the kitchen chair."),
    CaptionCue(cue_id="cc-21", start_ms=53900, end_ms=56500, text="Sorry, I cannot hear you when the room is noisy."),
    CaptionCue(cue_id="cc-22", start_ms=56600, end_ms=59200, text="Yes, that brown horse runs faster than the cow."),
    CaptionCue(cue_id="cc-23", start_ms=59300, end_ms=61900, text="Are you hungry for hot soup and soft bread?"),
    CaptionCue(cue_id="cc-24", start_ms=62000, end_ms=64600, text="Let us read a funny story together before sleep."),
    CaptionCue(cue_id="cc-25", start_ms=64700, end_ms=67300, text="I think this orange flower smells really good."),
    CaptionCue(cue_id="cc-26", start_ms=67400, end_ms=70000, text="Never throw garbage into the clean blue lake."),
    CaptionCue(cue_id="cc-27", start_ms=70100, end_ms=72700, text="Did your brother ride his bicycle to the store?"),
    CaptionCue(cue_id="cc-28", start_ms=72800, end_ms=75400, text="Please give more ice cream to the little girl."),
    CaptionCue(cue_id="cc-29", start_ms=75500, end_ms=78100, text="When the sun goes down we can see the bright moon."),
    CaptionCue(cue_id="cc-30", start_ms=78200, end_ms=80800, text="Close the window because the cold snow is falling."),
    CaptionCue(cue_id="cc-31", start_ms=80900, end_ms=83500, text="Why did the baby cry after dropping the toy duck?"),
    CaptionCue(cue_id="cc-32", start_ms=83600, end_ms=86200, text="My sister wears a warm blue jacket and brown boots."),
    CaptionCue(cue_id="cc-33", start_ms=86300, end_ms=88900, text="We built Youtube4All to help people learn ASL online."),
    CaptionCue(cue_id="cc-34", start_ms=89000, end_ms=91600, text="Watch the funny monkey dance and jump in the zoo!"),
    CaptionCue(cue_id="cc-35", start_ms=91700, end_ms=94300, text="I feel tired now so I want to rest on the couch."),
    CaptionCue(cue_id="cc-36", start_ms=94400, end_ms=97000, text="Goodbye friends, see you again tomorrow on YouTube!"),
]

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "am",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "as",
        "by",
        "it",
        "this",
        "that",
        "and",
        "or",
        "so",
        "very",
        "really",
        "just",
        "do",
        "does",
        "did",
        "will",
        "can",
        "into",
        "onto",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+")


class _AlwaysOfflineLlmClient(OpenAICompatLlmClient):
    async def generate_score_draft(self, **_kwargs: Any) -> Any:
        raise LlmProviderError("LLM_CONNECTION_ERROR", "Heuristic evaluation mode")


def _normalize_words(text: str, *, drop_stopwords: bool = True) -> list[str]:
    words = _WORD_RE.findall(text.lower())
    if drop_stopwords:
        filtered = [w for w in words if w not in _STOPWORDS]
        return filtered if filtered else words
    return words


def compute_token_f1(reference: str, hypothesis: str) -> float:
    """Compute bag-of-content-words F1 between reference English and back-translated English."""
    ref_counts = Counter(_normalize_words(reference, drop_stopwords=True))
    hyp_counts = Counter(_normalize_words(hypothesis, drop_stopwords=True))
    if not ref_counts or not hyp_counts:
        return 0.0
    overlap = sum(min(ref_counts[w], hyp_counts[w]) for w in ref_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / sum(hyp_counts.values())
    recall = overlap / sum(ref_counts.values())
    return (2.0 * precision * recall) / (precision + recall)


def _tfidf_cosine_similarities(pairs: list[tuple[str, str]]) -> list[float]:
    """Deterministic TF-IDF word + char-3gram cosine similarity fallback when no embedding API is active."""
    if not pairs:
        return []

    def _featurize(text: str) -> Counter[str]:
        words = _normalize_words(text, drop_stopwords=False)
        feats: Counter[str] = Counter()
        for w in words:
            feats[f"w:{w}"] += 2
            padded = f"^{w}$"
            for i in range(max(0, len(padded) - 2)):
                feats[f"c:{padded[i : i + 3]}"] += 1
        return feats

    docs = [t for pair in pairs for t in pair]
    doc_feats = [_featurize(d) for d in docs]
    df: Counter[str] = Counter()
    for fc in doc_feats:
        for k in fc:
            df[k] += 1

    n_docs = len(docs)
    idf = {k: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for k, cnt in df.items()}

    def _cos(a: Counter[str], b: Counter[str]) -> float:
        dot = 0.0
        na = 0.0
        nb = 0.0
        for k, v in a.items():
            w = v * idf[k]
            na += w * w
            if k in b:
                dot += w * (b[k] * idf[k])
        for k, v in b.items():
            w = v * idf[k]
            nb += w * w
        denom = math.sqrt(na) * math.sqrt(nb)
        return float(dot / denom) if denom > 1e-9 else 0.0

    sims: list[float] = []
    for i in range(len(pairs)):
        sims.append(_cos(doc_feats[2 * i], doc_feats[2 * i + 1]))
    return sims


async def compute_semantic_similarities(
    pairs: list[tuple[str, str]],
    *,
    settings: Settings,
    use_dense_embeddings: bool,
) -> tuple[list[float], str]:
    """Compute cosine similarity via dense embeddings when available, else TF-IDF fallback."""
    if use_dense_embeddings and pairs:
        emb_cfg = settings.resolve_embedding_config()
        if emb_cfg.enabled:
            client = OpenAICompatEmbeddingClient()
            flat_texts = [t for pair in pairs for t in pair]
            try:
                mat = await client.embed_texts(config=emb_cfg, texts=flat_texts)
                if mat.shape[0] == len(flat_texts):
                    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
                    normed = mat / np.maximum(norms, 1e-8)
                    sims = [
                        float(np.clip(np.dot(normed[2 * i], normed[2 * i + 1]), -1.0, 1.0))
                        for i in range(len(pairs))
                    ]
                    return sims, f"dense:{emb_cfg.model}"
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).warning(
                    "Dense embedding similarity failed (%s); falling back to TF-IDF cosine.",
                    exc,
                )

    return _tfidf_cosine_similarities(pairs), "tfidf_fallback"


def _heuristic_back_translate(
    clause_glosses: list[tuple[list[str], NonManualMarkers]],
) -> str:
    """Deterministic ASL gloss + non-manual markers -> English verbalizer for offline baseline."""
    sentences: list[str] = []
    for glosses, nm in clause_glosses:
        words = [g.replace("_", " ").lower() for g in glosses if g.strip()]
        if not words:
            continue
        if nm.negation and "not" not in words and "no" not in words and "never" not in words:
            words.insert(0, "not")
        body = " ".join(words)
        if nm.sentence_type == "polar_question":
            sentences.append(f"Do {body}?")
        elif nm.sentence_type == "wh_question":
            sentences.append(f"{body.capitalize()}?")
        elif nm.sentence_type == "exclamation":
            sentences.append(f"{body.capitalize()}!")
        else:
            sentences.append(f"{body.capitalize()}.")
    return " ".join(sentences)


async def _llm_back_translate(
    clause_glosses: list[tuple[list[str], NonManualMarkers]],
    *,
    llm_config: ResolvedLlmConfig,
    timeout_seconds: float = 20.0,
) -> str:
    """Use the configured OpenAI-compatible LLM to back-translate predicted ASL glosses to English."""
    clause_lines: list[str] = []
    for idx, (glosses, nm) in enumerate(clause_glosses, start=1):
        clause_lines.append(
            f"Clause {idx}: glosses=[{', '.join(glosses)}] | "
            f"sentence_type={nm.sentence_type}, negation={nm.negation}, "
            f"eyebrows={nm.eyebrows}, head_motion={nm.head_motion}"
        )
    prompt = (
        "Convert this ASL gloss sequence and non-manual grammatical markers back into a single "
        "natural, concise English sentence. Output ONLY the English sentence without explanation.\n"
        + "\n".join(clause_lines)
    )

    client = AsyncOpenAI(
        base_url=llm_config.base_url,
        api_key=llm_config.api_key or "local-not-required",
        timeout=httpx.Timeout(timeout_seconds),
        max_retries=0,
    )
    try:
        resp = await client.chat.completions.create(
            model=llm_config.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert ASL-to-English interpreter. Translate ASL glosses and non-manual cues faithfully into natural English.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        return content or _heuristic_back_translate(clause_glosses)
    except Exception:  # noqa: BLE001
        return _heuristic_back_translate(clause_glosses)
    finally:
        await client.close()


def _check_timing_invariants(
    score: SignScore,
    *,
    valid_sign_ids: set[str],
    next_cue_start_ms: int | None,
) -> list[str]:
    """Verify API_CONTRACT.md timing and vocabulary invariants."""
    errors: list[str] = []
    max_end = score.cue_end_ms + 400
    if next_cue_start_ms is not None:
        max_end = min(max_end, next_cue_start_ms)

    for clause in score.clauses:
        for tok in clause.tokens:
            if tok.start_ms < score.cue_start_ms:
                errors.append(f"token starts before cue ({tok.start_ms} < {score.cue_start_ms})")
            if tok.end_ms <= tok.start_ms:
                errors.append(f"non-positive token span ({tok.start_ms}..{tok.end_ms})")
            if tok.end_ms > max_end:
                errors.append(f"token exceeds allowed window ({tok.end_ms} > {max_end})")
            if tok.kind == "sign" and tok.sign_id not in valid_sign_ids:
                errors.append(f"unknown sign_id '{tok.sign_id}'")
    return errors


@dataclass(frozen=True)
class TokenRecognitionTrace:
    emitted_sign_id: str
    in_recognizer_vocab: bool
    predicted_gloss: str | None
    top1_confidence: float | None
    target_confidence: float | None
    top1_hit: bool | None
    top5_hit: bool | None


@dataclass(frozen=True)
class CueCycleResult:
    cue_id: str
    source_text: str
    latency_ms: float
    schema_valid: bool
    timing_valid: bool
    emitted_sign_ids: list[str]
    emitted_fingerspells: list[str]
    predicted_gloss_sequence: list[str]
    back_translated_english: str
    token_f1: float
    cosine_similarity: float
    token_traces: list[dict[str, Any]]


def _load_optional_recognizer(
    model_path: Path | None,
    labels_path: Path | None,
) -> Any | None:
    if model_path is None or labels_path is None:
        return None
    if not (model_path.is_file() and labels_path.is_file()):
        return None
    from motion_pipeline.recognition.onnx_infer import OnnxSignRecognizer

    return OnnxSignRecognizer(model_path, labels_path)


async def run_cycle_consistency_eval(
    *,
    mode: str = "heuristic",
    llm_mode: str = "local",
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    pack_id: str = "asl-starter",
    packs_root: Path | None = None,
    extra_packs_root: Path | None = None,
    model_path: Path | None = None,
    labels_path: Path | None = None,
    cues: list[CaptionCue] | None = None,
    enable_dense_embeddings: bool = False,
) -> dict[str, Any]:
    """Run the full closed-loop back-translation evaluation for one pack and mode."""
    active_cues = cues or CYCLE_CONSISTENCY_CUES
    service_dir = Path(__file__).resolve().parents[1]
    repo_root = service_dir.parents[1]
    resolved_packs = packs_root or (repo_root / "packs")
    resolved_extra = extra_packs_root
    if resolved_extra is None:
        for cand in (repo_root / "datasets" / "packs", repo_root.parent.parent / "datasets" / "packs"):
            if cand.is_dir():
                resolved_extra = cand
                break

    schema_path = repo_root / "packages" / "sign-dsl" / "schema" / "sign_score.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    settings = Settings(
        LLM_MODE=llm_mode,  # type: ignore[arg-type]
        PACKS_ROOT=str(resolved_packs),
        EXTRA_PACKS_ROOT=str(resolved_extra) if resolved_extra else "",
        ENABLE_HEURISTIC_FALLBACK=(mode == "heuristic"),
        ENABLE_DENSE_EMBEDDINGS=enable_dense_embeddings,
    )
    registry = PackRegistry(
        settings.resolve_packs_root(),
        extra_packs_root=settings.resolve_extra_packs_root(),
    )
    registry.load_all()
    pack: LoadedPack | None = registry.get_pack(pack_id)
    if pack is None:
        available = registry.list_pack_ids()
        raise RuntimeError(f"Pack '{pack_id}' not found. Available: {available}")

    retriever = LexicalRetriever()
    retriever.index_manifest(pack.manifest)
    llm_client = _AlwaysOfflineLlmClient() if mode == "heuristic" else OpenAICompatLlmClient()
    pipeline = TranslationPipeline(settings=settings, retriever=retriever, llm_client=llm_client)
    llm_config = settings.resolve_llm_config(
        header_mode=llm_mode,
        header_base_url=llm_base_url,
        header_model=llm_model,
        header_api_key=llm_api_key,
    )

    recognizer = _load_optional_recognizer(model_path, labels_path)
    normalize_fn = None
    if recognizer is not None:
        from motion_pipeline.recognition.prepare_gislr_fk import normalize_gislr_sign_id

        normalize_fn = normalize_gislr_sign_id

    valid_sign_ids = {entry.sign_id for entry in pack.manifest.signs}

    latencies_ms: list[float] = []
    schema_valid_count = 0
    timing_valid_count = 0
    total_sign_tokens = 0
    total_fingerspell_tokens = 0
    total_pause_tokens = 0

    recog_in_vocab = 0
    recog_top1_hits = 0
    recog_top5_hits = 0
    recog_target_confs: list[float] = []

    raw_cue_records: list[dict[str, Any]] = []
    sim_pairs: list[tuple[str, str]] = []

    for idx, cue in enumerate(active_cues):
        next_start = active_cues[idx + 1].start_ms if idx + 1 < len(active_cues) else None
        t0 = time.perf_counter()
        score = await pipeline.translate_cue(
            cue=cue,
            pack=pack,
            source_language="en",
            target_language="ASL",
            llm_config=llm_config,
            next_cue_start_ms=next_start,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        payload = json.loads(score.model_dump_json(exclude_none=True))
        try:
            jsonschema.validate(instance=payload, schema=schema)
            schema_ok = True
            schema_valid_count += 1
        except jsonschema.ValidationError:
            schema_ok = False

        timing_errors = _check_timing_invariants(
            score,
            valid_sign_ids=valid_sign_ids,
            next_cue_start_ms=next_start,
        )
        timing_ok = len(timing_errors) == 0
        if timing_ok:
            timing_valid_count += 1

        emitted_signs: list[str] = []
        emitted_fs: list[str] = []
        token_traces: list[TokenRecognitionTrace] = []
        clause_glosses_for_bt: list[tuple[list[str], NonManualMarkers]] = []
        predicted_gloss_seq: list[str] = []

        for clause in score.clauses:
            clause_items: list[str] = []
            for tok in clause.tokens:
                if tok.kind == "sign" and tok.sign_id:
                    total_sign_tokens += 1
                    emitted_signs.append(tok.sign_id)

                    loaded_clip = registry.get_clip(pack.manifest.pack_id, tok.sign_id)
                    clip = loaded_clip.clip if loaded_clip is not None else None
                    if recognizer is not None and clip is not None and normalize_fn is not None:
                        canonical = normalize_fn(tok.sign_id)
                        pred = recognizer.predict_clip(clip, top_k=5)
                        in_vocab = canonical in recognizer.label_to_idx
                        if in_vocab:
                            t_idx = recognizer.label_to_idx[canonical]
                            t_conf = float(pred.probabilities[t_idx])
                            hit1 = pred.top1_label == canonical
                            hit5 = any(lbl == canonical for lbl, _ in pred.topk)
                            recog_in_vocab += 1
                            recog_top1_hits += int(hit1)
                            recog_top5_hits += int(hit5)
                            recog_target_confs.append(t_conf)
                            gloss_out = pred.top1_label
                        else:
                            t_conf = None
                            hit1 = None
                            hit5 = None
                            # Keep emitted sign_id for OOV signs outside the 250-sign GISLR recognizer
                            gloss_out = tok.sign_id

                        token_traces.append(
                            TokenRecognitionTrace(
                                emitted_sign_id=tok.sign_id,
                                in_recognizer_vocab=in_vocab,
                                predicted_gloss=pred.top1_label,
                                top1_confidence=round(pred.top1_confidence, 4),
                                target_confidence=round(t_conf, 4) if t_conf is not None else None,
                                top1_hit=hit1,
                                top5_hit=hit5,
                            )
                        )
                        clause_items.append(gloss_out)
                        predicted_gloss_seq.append(gloss_out)
                    else:
                        token_traces.append(
                            TokenRecognitionTrace(
                                emitted_sign_id=tok.sign_id,
                                in_recognizer_vocab=False,
                                predicted_gloss=None,
                                top1_confidence=None,
                                target_confidence=None,
                                top1_hit=None,
                                top5_hit=None,
                            )
                        )
                        clause_items.append(tok.sign_id)
                        predicted_gloss_seq.append(tok.sign_id)

                elif tok.kind == "fingerspell" and tok.text:
                    total_fingerspell_tokens += 1
                    emitted_fs.append(tok.text)
                    clause_items.append(tok.text)
                    predicted_gloss_seq.append(f"FS:{tok.text}")
                elif tok.kind == "pause":
                    total_pause_tokens += 1

            clause_glosses_for_bt.append((clause_items, clause.non_manual))

        if mode == "live":
            back_en = await _llm_back_translate(clause_glosses_for_bt, llm_config=llm_config)
        else:
            back_en = _heuristic_back_translate(clause_glosses_for_bt)

        f1 = compute_token_f1(cue.text, back_en)
        sim_pairs.append((cue.text, back_en))
        raw_cue_records.append(
            {
                "cue_id": cue.cue_id,
                "source_text": cue.text,
                "latency_ms": round(lat_ms, 2),
                "schema_valid": schema_ok,
                "timing_valid": timing_ok,
                "emitted_sign_ids": emitted_signs,
                "emitted_fingerspells": emitted_fs,
                "predicted_gloss_sequence": predicted_gloss_seq,
                "back_translated_english": back_en,
                "token_f1": round(f1, 4),
                "token_traces": [asdict(t) for t in token_traces],
            }
        )

    cos_sims, similarity_backend = await compute_semantic_similarities(
        sim_pairs,
        settings=settings,
        use_dense_embeddings=enable_dense_embeddings,
    )

    cue_results: list[CueCycleResult] = []
    for rec, cos_s in zip(raw_cue_records, cos_sims, strict=True):
        cue_results.append(
            CueCycleResult(
                cue_id=rec["cue_id"],
                source_text=rec["source_text"],
                latency_ms=rec["latency_ms"],
                schema_valid=rec["schema_valid"],
                timing_valid=rec["timing_valid"],
                emitted_sign_ids=rec["emitted_sign_ids"],
                emitted_fingerspells=rec["emitted_fingerspells"],
                predicted_gloss_sequence=rec["predicted_gloss_sequence"],
                back_translated_english=rec["back_translated_english"],
                token_f1=rec["token_f1"],
                cosine_similarity=round(cos_s, 4),
                token_traces=rec["token_traces"],
            )
        )

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, round(0.95 * (len(sorted_lat) - 1))))
    lexical_denom = max(1, total_sign_tokens + total_fingerspell_tokens)

    summary: dict[str, Any] = {
        "mode": mode,
        "llm_mode": llm_config.mode,
        "llm_model": "heuristic-fallback" if mode == "heuristic" else llm_config.model,
        "pack_id": pack.manifest.pack_id,
        "pack_sign_count": len(pack.manifest.signs),
        "recognizer_loaded": recognizer is not None,
        "total_cues": len(active_cues),
        "schema_valid_cues": schema_valid_count,
        "timing_valid_cues": timing_valid_count,
        "contract_compliance_pct": round(
            (min(schema_valid_count, timing_valid_count) / max(1, len(active_cues))) * 100.0, 2
        ),
        "tokens": {
            "sign_tokens": total_sign_tokens,
            "fingerspell_tokens": total_fingerspell_tokens,
            "pause_tokens": total_pause_tokens,
            "lexical_coverage_pct": round((total_sign_tokens / lexical_denom) * 100.0, 2),
            "fingerspell_ratio_pct": round((total_fingerspell_tokens / lexical_denom) * 100.0, 2),
        },
        "sign_to_avatar_fidelity": {
            "evaluated_in_vocab_tokens": recog_in_vocab,
            "top1_acc": round(recog_top1_hits / recog_in_vocab, 4) if recog_in_vocab else None,
            "top5_acc": round(recog_top5_hits / recog_in_vocab, 4) if recog_in_vocab else None,
            "mean_target_conf": round(statistics.mean(recog_target_confs), 4)
            if recog_target_confs
            else None,
        },
        "back_translation": {
            "similarity_backend": similarity_backend,
            "mean_cosine_similarity": round(statistics.mean(cos_sims), 4) if cos_sims else 0.0,
            "mean_token_f1": round(statistics.mean(r.token_f1 for r in cue_results), 4)
            if cue_results
            else 0.0,
        },
        "latency_ms": {
            "p50": round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0,
            "p95": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
            "mean": round(statistics.mean(sorted_lat), 2) if sorted_lat else 0.0,
        },
        "cues": [asdict(r) for r in cue_results],
    }
    return summary


def render_cycle_consistency_markdown(runs: list[dict[str, Any]]) -> str:
    """Render comparison Markdown report across one or more evaluation runs/packs."""
    lines: list[str] = [
        "# End-to-End Cycle-Consistency Benchmark Report (Back-Translation)",
        "",
        "Closed-loop evaluation: `English Caption -> Translator API -> SignScore -> VRM FK -> ONNX Sign Recognizer -> Back-Translated English`.",
        "",
        "## 1. Run Summary Comparison",
        "",
        "| Mode / Model | Pack (`signs`) | Contract Valid | Lexical Coverage | Fingerspell % | Avatar Top-1 / Top-5 | Cosine Sim | Token F1 | Latency p50 / p95 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        tok = r["tokens"]
        fid = r["sign_to_avatar_fidelity"]
        bt = r["back_translation"]
        lat = r["latency_ms"]
        if fid["top1_acc"] is not None:
            fid_str = f"{fid['top1_acc'] * 100:.1f}% / {fid['top5_acc'] * 100:.1f}%"
        else:
            fid_str = "N/A (no ONNX model)"
        lines.append(
            f"| `{r['mode']}` (`{r['llm_model']}`) | `{r['pack_id']}` ({r['pack_sign_count']}) | "
            f"{r['contract_compliance_pct']:.1f}% | {tok['lexical_coverage_pct']:.1f}% | "
            f"{tok['fingerspell_ratio_pct']:.1f}% | {fid_str} | "
            f"{bt['mean_cosine_similarity']:.3f} ({bt['similarity_backend']}) | "
            f"{bt['mean_token_f1']:.3f} | {lat['p50']:.1f} / {lat['p95']:.1f} ms |"
        )

    for run_idx, r in enumerate(runs, start=1):
        lines.extend(
            [
                "",
                f"## {run_idx + 1}. Sample Traces — `{r['mode']}` / `{r['llm_model']}` on `{r['pack_id']}`",
                "",
                "| Cue | Original English | Predicted Glosses | Back-Translated English | Cos | F1 |",
                "| :--- | :--- | :--- | :--- | :---: | :---: |",
            ]
        )
        for c in r["cues"][:15]:
            glosses = " ".join(c["predicted_gloss_sequence"]) or "*(empty)*"
            src = c["source_text"].replace("|", "\\|")
            bt_en = c["back_translated_english"].replace("|", "\\|")
            lines.append(
                f"| `{c['cue_id']}` | {src} | `{glosses}` | {bt_en} | "
                f"{c['cosine_similarity']:.2f} | {c['token_f1']:.2f} |"
            )

    lines.append("")
    return "\n".join(lines)


def _default_datasets_root(repo_root: Path) -> Path:
    cand = repo_root / "datasets"
    if cand.is_dir():
        return cand
    parent_cand = repo_root.parent.parent / "datasets"
    if parent_cand.is_dir():
        return parent_cand
    return cand


def main(argv: list[str] | None = None) -> int:
    repo_root = _REPO_ROOT
    datasets_root = _default_datasets_root(repo_root)

    parser = argparse.ArgumentParser(
        description="Run closed-loop Sign Recognition + Back-Translation cycle-consistency benchmark."
    )
    parser.add_argument("--mode", choices=["heuristic", "live"], default="heuristic")
    parser.add_argument("--llm-mode", choices=["local", "online"], default="local")
    parser.add_argument("--model", default=None, help="Optional LLM model override (e.g. gemini-3.5-flash-lite).")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible LLM base URL.")
    parser.add_argument("--api-key", default=None, help="Optional BYOK API key.")
    parser.add_argument(
        "--pack-ids",
        default="asl-starter",
        help="Comma-separated pack IDs to evaluate (e.g. asl-starter,asl-citizen-local).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=datasets_root / "models" / "sign_recognizer_vrm.onnx",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=datasets_root / "models" / "sign_recognizer_labels.json",
    )
    parser.add_argument("--enable-dense-embeddings", action="store_true")
    parser.add_argument(
        "--output-md",
        type=Path,
        default=repo_root / "evals" / "cycle_consistency_report.md",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=repo_root / "evals" / "cycle_consistency_report.json",
    )
    args = parser.parse_args(argv)

    pack_ids = [p.strip() for p in args.pack_ids.split(",") if p.strip()]
    runs: list[dict[str, Any]] = []
    for pid in pack_ids:
        run_res = asyncio.run(
            run_cycle_consistency_eval(
                mode=args.mode,
                llm_mode=args.llm_mode,
                llm_model=args.model,
                llm_base_url=args.base_url,
                llm_api_key=args.api_key,
                pack_id=pid,
                model_path=args.model_path,
                labels_path=args.labels_path,
                enable_dense_embeddings=args.enable_dense_embeddings,
            )
        )
        runs.append(run_res)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")

    md = render_cycle_consistency_markdown(runs)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    for r in runs:
        fid = r["sign_to_avatar_fidelity"]
        bt = r["back_translation"]
        tok = r["tokens"]
        print(
            f"[cycle_consistency] pack={r['pack_id']} mode={r['mode']} | "
            f"contract={r['contract_compliance_pct']:.1f}% | "
            f"coverage={tok['lexical_coverage_pct']:.1f}% | "
            f"avatar_top1={fid['top1_acc']} | cos={bt['mean_cosine_similarity']:.3f} | "
            f"f1={bt['mean_token_f1']:.3f} | p50={r['latency_ms']['p50']:.1f}ms"
        )
    print(f"[cycle_consistency] Wrote {args.output_md} and {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
