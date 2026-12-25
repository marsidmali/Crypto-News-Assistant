"""Settings and process start-up shared by every entry point (CLI, API, UI)."""

import logging
import os
from functools import lru_cache
from pathlib import Path

import truststore
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables. `example.env` documents each one."""

    model_config = SettingsConfigDict(env_ignore_empty=True, extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/postgres"
    api_url: str = "http://localhost:8000"
    api_key: str | None = None

    news_url: str = (
        "https://github.com/marsidmali/Crypto-News-Assistant/releases/download/news/news.json"
    )
    auto_refresh: bool = True

    llm_model: str | None = None
    max_analyses_per_run: int = Field(default=40, ge=0)
    max_analysis_minutes: float = Field(default=15, gt=0)
    questions_per_conversation: int = Field(default=10, ge=1)
    questions_per_day: int = Field(default=200, ge=1)

    embeddings_enabled: bool = True
    retention_days: int = Field(default=14, ge=1)
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _default_ollama_address() -> str:
    """Ollama's cloud needs a key and a local server does not, so the key tells them apart."""
    if os.environ.get("OLLAMA_API_KEY"):
        return "https://ollama.com/v1"
    return "http://localhost:11434/v1"


def bootstrap() -> Settings:
    """Prepare the process: load .env, trust the OS certificate store, set up logging."""
    # The LLM SDKs read their API keys from the environment.
    load_dotenv(Path(".env"))
    if not os.environ.get("OLLAMA_BASE_URL"):
        os.environ["OLLAMA_BASE_URL"] = _default_ollama_address()
    # Use the operating system's certificates, which include those of corporate proxies.
    truststore.inject_into_ssl()
    # Hugging Face's Xet downloader ignores them.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return settings
