"""Settings load from env vars with typed defaults; secrets stay masked."""

import pytest

from ai.config import Settings
from etl.config import EtlSettings


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for key in ("OPENROUTER_API_KEY", "LLM_MODEL", "ROUTER_EASY_MODEL", "ROUTER_HARD_MODEL", "LOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert s.router_easy_model == "openai/gpt-5.4-nano"
    assert s.router_hard_model == "openai/gpt-5.4-mini"
    assert s.chroma_collection == "memories"
    assert s.log_level == "INFO"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, ROUTER_HARD_MODEL="x/y", LOG_LEVEL="DEBUG")
    assert s.router_hard_model == "x/y"
    assert s.log_level == "DEBUG"


def test_require_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        _settings(monkeypatch).require_api_key()
    s = _settings(monkeypatch, OPENROUTER_API_KEY="sk-test")
    assert s.require_api_key().get_secret_value() == "sk-test"
    assert "sk-test" not in repr(s)


def test_etl_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_EDGAR_CONTACT_EMAIL", "me@example.com")
    assert EtlSettings(_env_file=None).sec_edgar_contact_email == "me@example.com"
