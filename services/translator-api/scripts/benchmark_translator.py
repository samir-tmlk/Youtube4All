"""Latency and contract-quality benchmark harness for the Youtube4All Translator API.

Usage:
  uv run python scripts/benchmark_translator.py --mode heuristic
  uv run python scripts/benchmark_translator.py --mode live --llm-mode local
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import jsonschema
from sign_dsl import CaptionCue

from app.config import Settings
from app.packs.registry import PackRegistry
from app.pipeline.retriever import LexicalRetriever
from app.pipeline.translator import TranslationPipeline
from app.providers.llm_client import LlmProviderError, OpenAICompatLlmClient

BENCHMARK_CUES: list[CaptionCue] = [
    CaptionCue(cue_id="b1", start_ms=0, end_ms=2600, text="Hello everyone! Welcome to this new video."),
    CaptionCue(cue_id="b2", start_ms=2700, end_ms=5400, text="Today we want to build an open source project together."),
    CaptionCue(cue_id="b3", start_ms=5500, end_ms=8000, text="Do you understand how this python code works?"),
    CaptionCue(cue_id="b4", start_ms=8100, end_ms=10500, text="Why is sign language important for people around the world?"),
    CaptionCue(cue_id="b5", start_ms=10600, end_ms=13200, text="No, it is not hard to learn when friends help you!"),
    CaptionCue(cue_id="b6", start_ms=13300, end_ms=16000, text="Thank you for watching Youtube4All and listening today."),
]


@dataclass(frozen=True)
class BenchmarkReport:
    mode: str
    total_cues: int
    schema_valid_cues: int
    total_tokens: int
    sign_tokens: int
    fingerspell_tokens: int
    p50_ms: float
    p95_ms: float
    mean_ms: float

    @property
    def lexical_coverage(self) -> float:
        denom = self.sign_tokens + self.fingerspell_tokens
        return (self.sign_tokens / denom) if denom else 0.0


class _AlwaysOfflineLlmClient(OpenAICompatLlmClient):
    async def generate_score_draft(self, **_kwargs):
        raise LlmProviderError("LLM_CONNECTION_ERROR", "Heuristic benchmark mode")


async def run_benchmark(
    *,
    mode: str = "heuristic",
    llm_mode: str = "local",
    packs_root: Path | None = None,
    schema_path: Path | None = None,
) -> BenchmarkReport:
    service_dir = Path(__file__).resolve().parents[1]
    repo_root = service_dir.parents[1]
    resolved_packs = packs_root or (repo_root / "packs")
    resolved_schema = schema_path or (
        repo_root / "packages" / "sign-dsl" / "schema" / "sign_score.schema.json"
    )

    schema = json.loads(resolved_schema.read_text(encoding="utf-8"))
    settings = Settings(
        LLM_MODE=llm_mode,  # type: ignore[arg-type]
        PACKS_ROOT=str(resolved_packs),
        ENABLE_HEURISTIC_FALLBACK=(mode == "heuristic"),
    )
    registry = PackRegistry(settings.resolve_packs_root())
    registry.load_all()
    pack = registry.get_pack(settings.default_pack_id)
    if pack is None:
        raise RuntimeError(f"Default pack '{settings.default_pack_id}' not found in {resolved_packs}")

    retriever = LexicalRetriever()
    retriever.index_manifest(pack.manifest)
    llm_client = _AlwaysOfflineLlmClient() if mode == "heuristic" else OpenAICompatLlmClient()
    pipeline = TranslationPipeline(settings=settings, retriever=retriever, llm_client=llm_client)
    llm_config = settings.resolve_llm_config()

    latencies_ms: list[float] = []
    schema_valid = 0
    total_tokens = 0
    sign_tokens = 0
    fingerspell_tokens = 0

    for idx, cue in enumerate(BENCHMARK_CUES):
        next_start = BENCHMARK_CUES[idx + 1].start_ms if idx + 1 < len(BENCHMARK_CUES) else None
        t0 = time.perf_counter()
        score = await pipeline.translate_cue(
            cue=cue,
            pack=pack,
            source_language="en",
            target_language="ASL",
            llm_config=llm_config,
            next_cue_start_ms=next_start,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        payload = json.loads(score.model_dump_json(exclude_none=True))
        jsonschema.validate(instance=payload, schema=schema)
        schema_valid += 1

        for clause in score.clauses:
            for tok in clause.tokens:
                total_tokens += 1
                if tok.kind == "sign":
                    sign_tokens += 1
                elif tok.kind == "fingerspell":
                    fingerspell_tokens += 1

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, round(0.95 * (len(sorted_lat) - 1))))
    return BenchmarkReport(
        mode=mode,
        total_cues=len(BENCHMARK_CUES),
        schema_valid_cues=schema_valid,
        total_tokens=total_tokens,
        sign_tokens=sign_tokens,
        fingerspell_tokens=fingerspell_tokens,
        p50_ms=round(statistics.median(sorted_lat), 2),
        p95_ms=round(sorted_lat[p95_idx], 2),
        mean_ms=round(statistics.mean(sorted_lat), 2),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Youtube4All Translator API latency and schema quality.")
    parser.add_argument("--mode", choices=["heuristic", "live"], default="heuristic")
    parser.add_argument("--llm-mode", choices=["local", "online"], default="local")
    args = parser.parse_args(argv)

    report = asyncio.run(run_benchmark(mode=args.mode, llm_mode=args.llm_mode))
    print(
        json.dumps(
            {
                "mode": report.mode,
                "schema_valid": f"{report.schema_valid_cues}/{report.total_cues}",
                "lexical_coverage_pct": round(report.lexical_coverage * 100, 1),
                "sign_tokens": report.sign_tokens,
                "fingerspell_tokens": report.fingerspell_tokens,
                "p50_ms": report.p50_ms,
                "p95_ms": report.p95_ms,
                "mean_ms": report.mean_ms,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
