"""Shared input types and tunables for the N4 readers.

Kept separate from ``readers.py`` so the ``readers_*`` helper modules can
import them without circular imports.
"""

import logging
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError
from kairos.models import FeatureValue

logger = logging.getLogger(__name__)

# A feature vector is always name -> (value, reliability), never bare scalars.
FeatureVector = dict[str, FeatureValue]

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


class ReaderSettings(BaseSettings):
    """Operationally tunable reader knobs (sample count, embedding model)."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    interpretation_samples: int = Field(3, validation_alias="READER_SAMPLES")
    embedding_model: str = Field(
        "BAAI/bge-small-en-v1.5", validation_alias="EMBEDDING_MODEL"
    )


@lru_cache
def reader_settings() -> ReaderSettings:
    """Load and cache reader settings.

    Returns:
        Validated reader settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation.
    """
    try:
        return ReaderSettings()
    except Exception as exc:
        logger.exception("reader settings failed validation")
        raise ConfigError(f"reader settings invalid: {exc}") from exc


class BaselineStat(BaseModel):
    """Running mean/std of one signal for one user (idiographic baseline)."""

    model_config = ConfigDict(frozen=True)

    mean: float
    std: float


class ProsodyTimings(BaseModel):
    """Timing-derived prosody measurements for one turn (Deepgram word timings).

    Every field is optional: ``None`` means "not measured" and must surface
    downstream as an absent feature — never a zero pretending to be data.
    """

    model_config = ConfigDict(frozen=True)

    pause_before_ms: float | None = None
    speech_rate_wpm: float | None = None
    filler_rate: float | None = None
    response_latency_ms: float | None = None
    session_latency_median_ms: float | None = None
    session_latency_jitter_ms: float | None = None
    turn_completion_confidence: float | None = None
    completion_confidence_trend: float | None = None
    incomplete_pause_count: int | None = None
    longest_mid_turn_pause_ms: float | None = None
    loudness_mean_dbfs: float | None = None
    loudness_variance: float | None = None
    terminal_loudness_slope: float | None = None
    voiced_ratio: float | None = None


class ReaderInput(BaseModel):
    """Everything the readers may inspect for one turn.

    ``facts`` and ``traits`` are the retrieved memory texts for the tiered
    interpretation runs; empty lists mean the corresponding tier is skipped.
    ``baselines`` maps feature names (e.g. ``"pause"``, ``"turn_count"``) to
    this user's own running statistics — never population norms.
    """

    transcript: str
    facts: list[str] = Field(default_factory=list)
    traits: list[str] = Field(default_factory=list)
    prosody: ProsodyTimings | None = None
    turn_count: int = 0
    rephrase_rate: float = 0.0
    baselines: dict[str, BaselineStat] = Field(default_factory=dict)
