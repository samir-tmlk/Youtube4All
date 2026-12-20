"""Server credentials are scoped to the configured provider origin."""

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        LLM_MODE="local",
        LOCAL_LLM_BASE_URL="http://localhost:11434/v1",
        LOCAL_LLM_API_KEY="local-secret",
        ONLINE_LLM_BASE_URL="https://provider.example/v1",
        ONLINE_LLM_API_KEY="online-secret",
        ALLOW_CLIENT_BYOK_OVERRIDE=True,
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://provider.example/v1", "online-secret"),
        ("https://PROVIDER.example:443/other", "online-secret"),
        ("https://other.example/v1", ""),
        ("http://provider.example/v1", ""),
        ("https://provider.example:8443/v1", ""),
        ("https://provider.example@other.example/v1", ""),
        ("/relative", ""),
        ("https://provider.example:invalid", ""),
    ],
)
def test_server_key_follows_selected_mode_and_origin(settings, url, expected):
    cfg = settings.resolve_llm_config(header_mode="online", header_base_url=url)
    assert cfg.api_key == expected


def test_local_health_probe_cannot_forward_local_secret(settings):
    cfg = settings.resolve_llm_config(header_base_url="http://localhost:9000/v1")
    assert cfg.api_key == ""


@pytest.mark.parametrize(
    "url", ["https://provider.example/v1", "https://generativelanguage.googleapis.com/v1beta/openai"]
)
def test_client_key_wins(settings, url):
    cfg = settings.resolve_llm_config(
        header_mode="online", header_base_url=url, header_api_key=" client-key "
    )
    assert cfg.api_key == "client-key"


def test_disabled_overrides_keep_server_origin_and_key(settings):
    settings.allow_client_byok_override = False
    cfg = settings.resolve_llm_config(
        header_mode="online", header_base_url="https://other.example", header_api_key="client-key"
    )
    assert (cfg.base_url, cfg.api_key) == ("http://localhost:11434/v1", "local-secret")
