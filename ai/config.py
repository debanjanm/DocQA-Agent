"""Typed, env-driven settings for the AI layer (pydantic-settings).

Values come from real environment variables first, then the repo-root ``.env``
file, then the defaults below. Use :func:`get_settings` instead of reading
``os.environ`` anywhere in ``ai/`` or ``backend/``.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"

# ── Settings ─────────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    """Application settings; field names map to upper-case env vars (``llm_model`` -> ``LLM_MODEL``)."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    # OpenRouter
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Smart router: heuristic picks the easy model (Instant) or the hard model (Deep).
    router_easy_model: str = "openai/gpt-5.4-nano"
    router_hard_model: str = "openai/gpt-5.4-mini"

    # Memory layer
    llm_model: str = "openai/gpt-5.4-nano"
    chroma_persist_path: str = "./data/chroma"
    chroma_collection: str = "memories"

    # Retrieval: optional cross-encoder rerank of the hybrid candidate pool
    rerank_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 30

    # Observability: one JSONL trace per chat turn (latency, tokens, cost, searches)
    tracing_enabled: bool = True
    trace_path: Path = ROOT / "data" / "traces" / "traces.jsonl"
    pricing_lookup: bool = True  # fetch per-token prices from OpenRouter's public /models list

    # Answer-quality evals: the LLM judge
    eval_judge_model: str = "openai/gpt-5.4-mini"

    # Process
    log_level: str = "INFO"

    def require_api_key(self) -> SecretStr:
        """Return the OpenRouter API key (masked in logs), or raise if it is not configured.

        Raises:
            RuntimeError: When ``OPENROUTER_API_KEY`` is unset or empty.
        """
        if self.openrouter_api_key is None or not self.openrouter_api_key.get_secret_value():
            raise RuntimeError("OPENROUTER_API_KEY is not set (export it or put it in the repo-root .env).")
        return self.openrouter_api_key


# ── Accessor ─────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
