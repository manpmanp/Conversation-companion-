"""Application configuration, loaded from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

SUPPORTED_PROVIDERS = {"anthropic", "mock"}


class ConfigurationError(Exception):
    """Raised when the application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_api_key: str | None
    database_path: str


def load_settings(env_file: str | None = ".env") -> Settings:
    """Load and validate settings from the environment (and .env, if present).

    Raises ConfigurationError with a clear, non-sensitive message if the
    configuration is missing or invalid.
    """
    if env_file:
        load_dotenv(env_file, override=False)

    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}'. "
            f"Supported providers: {', '.join(sorted(SUPPORTED_PROVIDERS))}."
        )

    model = os.getenv("LLM_MODEL", "").strip()
    if provider != "mock" and not model:
        raise ConfigurationError(
            "LLM_MODEL is required when LLM_PROVIDER is not 'mock'. "
            "Set it in your .env file."
        )

    api_key = os.getenv("LLM_API_KEY", "").strip() or None
    if provider == "anthropic" and not api_key:
        raise ConfigurationError(
            "LLM_API_KEY is required when LLM_PROVIDER=anthropic. "
            "Set it in your .env file."
        )

    database_path = os.getenv("DATABASE_PATH", "./data/companion.db").strip()
    if not database_path:
        raise ConfigurationError("DATABASE_PATH must not be empty.")

    return Settings(
        llm_provider=provider,
        llm_model=model or "mock-echo",
        llm_api_key=api_key,
        database_path=database_path,
    )
