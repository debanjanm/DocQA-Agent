"""Typed, env-driven settings for the ETL scripts (pydantic-settings).

ETL sits below ``ai/`` in the layering, so it keeps its own small settings class.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Paths ────────────────────────────────────────────────────────────────────

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# ── Settings ─────────────────────────────────────────────────────────────────


class EtlSettings(BaseSettings):
    """ETL settings read from the environment or the repo-root ``.env``."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    log_level: str = "INFO"
    # SEC blocks requests that carry no contact email in the User-Agent.
    sec_edgar_contact_email: str | None = None


# ── Accessor ─────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_etl_settings() -> EtlSettings:
    """Return the process-wide ETL settings, loaded once."""
    return EtlSettings()
