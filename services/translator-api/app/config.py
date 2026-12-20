"""Configuration for Youtube4All Translator API with single LLM_MODE=local|online switch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sign_dsl import LlmMode


def _same_http_origin(configured: str, requested: str) -> bool:
    """Compare origins using the upstream HTTP client's URL normalization."""
    try:
        server = httpx.URL(configured)
        client = httpx.URL(requested)
    except httpx.InvalidURL:
        return False
    return (
        server.scheme in ("http", "https")
        and bool(server.raw_host)
        and (server.scheme, server.raw_host, server.port)
        == (client.scheme, client.raw_host, client.port)
    )


@dataclass(frozen=True)
class ResolvedLlmConfig:
    """Effective runtime LLM endpoint after resolving LLM_MODE and optional BYOK headers."""

    mode: LlmMode
    base_url: str
    model: str
    api_key: str


@dataclass(frozen=True)
class ResolvedEmbeddingConfig:
    """Effective runtime embedding endpoint aligned with LLM_MODE."""

    enabled: bool
    mode: LlmMode
    base_url: str
    model: str
    api_key: str


class Settings(BaseSettings):
    """Service configuration loaded from environment variables or root .env."""

    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Single toggle between local and online LLM inference
    llm_mode: LlmMode = Field(default="local", alias="LLM_MODE")

    # Local mode (Ollama / MLX on macOS, or SSH-tunneled vLLM on SSPCloud T4)
    local_llm_base_url: str = Field(
        default="http://localhost:11434/v1",
        alias="LOCAL_LLM_BASE_URL",
    )
    local_llm_model: str = Field(default="qwen3:8b", alias="LOCAL_LLM_MODEL")
    local_llm_api_key: str = Field(default="local-not-required", alias="LOCAL_LLM_API_KEY")

    # Online mode (OpenAI, Gemini OpenAI-compat, Groq, OpenRouter, etc.)
    online_llm_base_url: str = Field(
        default="https://api.openai.com/v1",
        alias="ONLINE_LLM_BASE_URL",
    )
    online_llm_model: str = Field(default="gpt-4.1-mini", alias="ONLINE_LLM_MODEL")
    online_llm_api_key: str = Field(default="", alias="ONLINE_LLM_API_KEY")

    # Allow per-request BYOK header overrides from the Chrome extension
    allow_client_byok_override: bool = Field(
        default=True,
        alias="ALLOW_CLIENT_BYOK_OVERRIDE",
    )

    # Fallback to deterministic rule-based translation if upstream LLM is unreachable
    enable_heuristic_fallback: bool = Field(
        default=True,
        alias="ENABLE_HEURISTIC_FALLBACK",
    )

    # Optional dense embeddings (e.g. Ollama bge-m3 or OpenAI text-embedding-3-small)
    enable_dense_embeddings: bool = Field(
        default=False,
        alias="ENABLE_DENSE_EMBEDDINGS",
    )
    local_embedding_model: str = Field(
        default="bge-m3",
        alias="LOCAL_EMBEDDING_MODEL",
    )
    online_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="ONLINE_EMBEDDING_MODEL",
    )
    embeddings_cache_dir: str = Field(
        default=".cache/embeddings",
        alias="EMBEDDINGS_CACHE_DIR",
    )

    llm_timeout_seconds: float = Field(default=25.0, alias="LLM_TIMEOUT_SECONDS")
    llm_breaker_threshold: int = Field(default=2, alias="LLM_BREAKER_THRESHOLD")
    llm_breaker_cooldown_seconds: float = Field(default=30.0, alias="LLM_BREAKER_COOLDOWN_SECONDS")
    max_concurrent_llm_requests: int = Field(default=4, alias="MAX_CONCURRENT_LLM_REQUESTS")
    translation_cache_size: int = Field(default=512, alias="TRANSLATION_CACHE_SIZE")

    # Language packs & API server
    default_pack_id: str = Field(default="asl-starter", alias="DEFAULT_PACK_ID")
    packs_root: str = Field(default="../../packs", alias="PACKS_ROOT")
    extra_packs_root: str = Field(default="../../datasets/packs", alias="EXTRA_PACKS_ROOT")
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8787, alias="API_PORT")
    allowed_extension_ids: str = Field(default="", alias="ALLOWED_EXTENSION_IDS")
    cors_origins: str = Field(
        default="http://localhost:*,chrome-extension://*",
        alias="CORS_ORIGINS",
    )
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    def build_cors_origin_regex(self) -> str:
        """Restrict CORS to localhost and Chrome extension origins (never youtube.com page scripts)."""
        ext_ids = [eid.strip() for eid in self.allowed_extension_ids.split(",") if eid.strip()]
        if ext_ids:
            escaped = "|".join(ext_ids)
            ext_pattern = f"chrome-extension://({escaped})"
        else:
            ext_pattern = r"chrome-extension://.*"
        return rf"^({ext_pattern}|http://(localhost|127\.0\.0\.1)(:\d+)?)$"

    def resolve_packs_root(self) -> Path:
        raw = Path(self.packs_root)
        if raw.is_absolute():
            return raw
        service_dir = Path(__file__).resolve().parents[1]
        return (service_dir / raw).resolve()

    def resolve_extra_packs_root(self) -> Path | None:
        if not self.extra_packs_root.strip():
            return None
        raw = Path(self.extra_packs_root)
        if raw.is_absolute():
            return raw
        service_dir = Path(__file__).resolve().parents[1]
        return (service_dir / raw).resolve()

    def resolve_llm_config(
        self,
        *,
        header_mode: str | None = None,
        header_base_url: str | None = None,
        header_model: str | None = None,
        header_api_key: str | None = None,
    ) -> ResolvedLlmConfig:
        """Resolve effective LLM settings, applying BYOK headers only if allowed."""
        mode: LlmMode = self.llm_mode
        if self.allow_client_byok_override and header_mode in ("local", "online"):
            mode = header_mode  # type: ignore[assignment]

        if mode == "local":
            base_url = self.local_llm_base_url
            model = self.local_llm_model
            api_key = self.local_llm_api_key or "local-not-required"
        else:
            base_url = self.online_llm_base_url
            model = self.online_llm_model
            api_key = self.online_llm_api_key

        if self.allow_client_byok_override:
            if header_base_url:
                requested_url = header_base_url.strip()
                if not _same_http_origin(base_url, requested_url):
                    api_key = ""
                base_url = requested_url
            if header_model:
                model = header_model.strip()
            if header_api_key:
                api_key = header_api_key.strip()

        return ResolvedLlmConfig(
            mode=mode,
            base_url=base_url,
            model=model,
            api_key=api_key,
        )

    def resolve_embeddings_cache_dir(self) -> Path:
        raw = Path(self.embeddings_cache_dir)
        if raw.is_absolute():
            return raw
        service_dir = Path(__file__).resolve().parents[1]
        return (service_dir / raw).resolve()

    def resolve_embedding_config(self, mode: LlmMode | None = None) -> ResolvedEmbeddingConfig:
        """Use the request mode, or the server default when building the pack index."""
        if (mode or self.llm_mode) == "local":
            return ResolvedEmbeddingConfig(
                enabled=self.enable_dense_embeddings,
                mode="local",
                base_url=self.local_llm_base_url,
                model=self.local_embedding_model,
                api_key=self.local_llm_api_key or "local-not-required",
            )
        return ResolvedEmbeddingConfig(
            enabled=self.enable_dense_embeddings and bool(self.online_llm_api_key),
            mode="online",
            base_url=self.online_llm_base_url,
            model=self.online_embedding_model,
            api_key=self.online_llm_api_key,
        )
