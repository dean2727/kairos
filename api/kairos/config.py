"""Typed, fail-fast configuration loaded from environment variables.

Settings are grouped by concern so each service validates only the groups it
actually uses at boot (the agent needs voice keys; the night shift does not).
Every group reads from the process environment and, if present, a `.env` file
at the repo root or `api/`.
"""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Search both api/.env and the repo-root .env so services can run from either cwd.
_ENV_FILES = (".env", "../.env")


class ConfigError(Exception):
    """Raised when a required configuration group fails validation at boot."""


class DatabaseSettings(BaseSettings):
    """Connection settings for the Postgres + pgvector store."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    database_url: str = Field(validation_alias="DATABASE_URL")


class OpenRouterSettings(BaseSettings):
    """OpenRouter access plus model slugs, temperatures, and token limits.

    Model names, temperatures, and token limits live here, never in code.
    Judge temperature defaults to 0 for deterministic evals.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    api_key: SecretStr = Field(validation_alias="OPENROUTER_API_KEY")
    base_url: str = Field("https://openrouter.ai/api/v1", validation_alias="OPENROUTER_BASE_URL")
    model_reader: str = Field(validation_alias="KAIROS_MODEL_READER")
    model_main: str = Field(validation_alias="KAIROS_MODEL_MAIN")
    model_judge: str = Field(validation_alias="KAIROS_MODEL_JUDGE")
    reader_temperature: float = Field(0.7, validation_alias="KAIROS_READER_TEMPERATURE")
    main_temperature: float = Field(0.6, validation_alias="KAIROS_MAIN_TEMPERATURE")
    judge_temperature: float = Field(0.0, validation_alias="KAIROS_JUDGE_TEMPERATURE")
    reader_max_tokens: int = Field(256, validation_alias="KAIROS_READER_MAX_TOKENS")
    main_max_tokens: int = Field(1024, validation_alias="KAIROS_MAIN_MAX_TOKENS")
    judge_max_tokens: int = Field(1024, validation_alias="KAIROS_JUDGE_MAX_TOKENS")


class VoiceSettings(BaseSettings):
    """Keys for the realtime voice pipeline (Daily, Deepgram, ElevenLabs)."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    daily_api_key: SecretStr = Field(validation_alias="DAILY_API_KEY")
    deepgram_api_key: SecretStr = Field(validation_alias="DEEPGRAM_API_KEY")
    elevenlabs_api_key: SecretStr = Field(validation_alias="ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = Field(validation_alias="ELEVENLABS_VOICE_ID")


class BanditSettings(BaseSettings):
    """Operationally tunable knobs for the decision layer."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    reader_timeout_ms: int = Field(2000, validation_alias="KAIROS_READER_TIMEOUT_MS")
    gamma_default: float = Field(0.3, validation_alias="KAIROS_GAMMA_DEFAULT")
    exploration_floor: float = Field(0.02, validation_alias="KAIROS_EXPLORATION_FLOOR")


class ObservabilitySettings(BaseSettings):
    """Optional observability integrations (Braintrust)."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    braintrust_api_key: SecretStr | None = Field(None, validation_alias="BRAINTRUST_API_KEY")


class LoggingSettings(BaseSettings):
    """Root log level and the optional file every process also logs to."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    log_level: str | None = Field(None, validation_alias="KAIROS_LOG_LEVEL")
    log_file: Path | None = Field(None, validation_alias="KAIROS_LOG_FILE")

    @field_validator("log_level", "log_file", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Treat a blank value in ``.env`` as absent rather than as a setting.

        Args:
            value: The raw environment value.

        Returns:
            ``None`` for a blank string so the field falls back to its default,
            otherwise the value unchanged.

        Raises:
            TypeError: Never; non-strings pass through untouched.
        """
        return None if isinstance(value, str) and not value.strip() else value


@lru_cache
def database_settings() -> DatabaseSettings:
    """Load and cache database settings.

    Returns:
        Validated database settings.

    Raises:
        ConfigError: If ``DATABASE_URL`` is missing or malformed
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return DatabaseSettings()
    except Exception as exc:
        logger.exception("database settings failed validation")
        raise ConfigError(f"database settings invalid: {exc}") from exc


@lru_cache
def openrouter_settings() -> OpenRouterSettings:
    """Load and cache OpenRouter/model settings.

    Returns:
        Validated OpenRouter settings.

    Raises:
        ConfigError: If required variables (``OPENROUTER_API_KEY``,
            ``KAIROS_MODEL_*``) are missing or malformed.
    """
    try:
        return OpenRouterSettings()
    except Exception as exc:
        logger.exception("openrouter settings failed validation")
        raise ConfigError(f"openrouter settings invalid: {exc}") from exc


@lru_cache
def voice_settings() -> VoiceSettings:
    """Load and cache voice-pipeline settings.

    Returns:
        Validated voice settings.

    Raises:
        ConfigError: If any of the Daily/Deepgram/ElevenLabs variables are
            missing or malformed.
    """
    try:
        return VoiceSettings()
    except Exception as exc:
        logger.exception("voice settings failed validation")
        raise ConfigError(f"voice settings invalid: {exc}") from exc


@lru_cache
def bandit_settings() -> BanditSettings:
    """Load and cache decision-layer settings.

    Returns:
        Validated bandit settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation.
    """
    try:
        return BanditSettings()
    except Exception as exc:
        logger.exception("bandit settings failed validation")
        raise ConfigError(f"bandit settings invalid: {exc}") from exc


@lru_cache
def logging_settings() -> LoggingSettings:
    """Load and cache logging settings.

    Returns:
        Validated logging settings (all fields have defaults).

    Raises:
        ConfigError: If ``KAIROS_LOG_FILE`` is not a usable path.
    """
    try:
        return LoggingSettings()
    except Exception as exc:
        logger.exception("logging settings failed validation")
        raise ConfigError(f"logging settings invalid: {exc}") from exc


@lru_cache
def observability_settings() -> ObservabilitySettings:
    """Load and cache observability settings.

    Returns:
        Validated observability settings (all fields optional).

    Raises:
        ConfigError: If a provided value fails type validation.
    """
    try:
        return ObservabilitySettings()
    except Exception as exc:
        logger.exception("observability settings failed validation")
        raise ConfigError(f"observability settings invalid: {exc}") from exc
