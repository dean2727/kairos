"""Configuration for the session service (N11)."""

import logging
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


class ServiceSettings(BaseSettings):
    """Room, token, and CORS configuration for the session endpoint.

    Attributes:
        daily_api_url: Daily REST base URL.
        room_expiry_minutes: How long a created room stays joinable. A room is
            per-conversation, so this doubles as the maximum session length.
        token_expiry_minutes: How long a meeting token stays valid.
        allowed_origins: Origins the browser client may call from.
        refresh_stale_minutes: How long a ``running`` Mirror refresh record is
            trusted before it is treated as dead (crash recovery).
        history_max_conversations: Most past conversations listed.
        history_max_turns: Most rows returned when one conversation is opened.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    daily_api_url: str = Field("https://api.daily.co/v1", validation_alias="DAILY_API_URL")
    room_expiry_minutes: int = Field(120, validation_alias="ROOM_EXPIRY_MINUTES")
    token_expiry_minutes: int = Field(120, validation_alias="TOKEN_EXPIRY_MINUTES")
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"],
        validation_alias="ALLOWED_ORIGINS",
    )
    refresh_stale_minutes: int = Field(30, validation_alias="REFRESH_STALE_MINUTES")
    history_max_conversations: int = Field(100, validation_alias="HISTORY_MAX_CONVERSATIONS")
    history_max_turns: int = Field(500, validation_alias="HISTORY_MAX_TURNS")


@lru_cache
def service_settings() -> ServiceSettings:
    """Load and cache the session-service settings.

    Returns:
        Validated service settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation.
    """
    try:
        return ServiceSettings()
    except Exception as exc:
        logger.exception("service settings failed validation")
        raise ConfigError(f"service settings invalid: {exc}") from exc
