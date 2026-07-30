"""Operationally tunable knobs for the memory layer (N12).

Model slug, temperature, clustering thresholds, change-point sensitivity, and
retrieval sizes all live here — nothing about the derivation is hardcoded.
"""

import logging
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


class MemorySettings(BaseSettings):
    """Memory-layer configuration.

    Attributes:
        model: Model slug for the digest calls; empty falls back to the
            night-judge slug (both are offline, deliberate calls).
        temperature: Sampling temperature; 0 so re-derivation from the same
            tape is as repeatable as the provider allows.
        seed: Fixed sampling seed, forwarded where the provider supports it.
        max_tokens: Completion budget per digest call.
        max_traces: Upper bound on tape rows read per user per derivation.
        chunk_turns: Max turns per fact-extraction call; sessions are never
            split mid-chunk unless they exceed this on their own.
        max_concurrency: Parallel fact-extraction calls per user.
        fact_merge_threshold: Cosine similarity at/above which two extracted
            facts are the same claim and merge (attestations accumulate).
        context_cluster_threshold: Cosine similarity at/above which two fact
            contexts fall in the same context cluster.
        exception_min_cluster: Contradictions clustered at/above this size
            become a visible if-then exception; smaller is diffuse.
        haircut_per_diffuse: Multiplicative precision haircut applied per
            diffuse (unclustered) contradiction.
        changepoint_recent_days: Evidence newer than this (relative to the
            newest evidence) counts as "recent" for change-point detection.
        changepoint_min_recent: Minimum recent evidence before a change-point
            can be declared (no re-basing on one bad day).
        changepoint_divergence: Fraction of recent evidence that must
            contradict the base tendency to declare a change-point.
        changepoint_demotion: Weight pre-shift evidence keeps after a
            change-point — demoted to a widened prior, never deleted.
        top_k_facts: Facts retrieved per turn for the readers/prompt.
        top_k_traits: Traits retrieved per turn for the readers/prompt.
        commitment_relevance_threshold: Cosine similarity between the turn and
            a broken-commitment fact at/above which the gate sees
            ``broken_commitment`` (the constitution scopes it to the turn's
            topic).
        mirror_confirm_step: How much one Mirror confirm raises the
            user-confirmed channel (capped by behavioral on checkable claims).
        mirror_contest_widen: Multiplicative factor a contest applies to every
            precision channel — re-widening, not deletion.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    model: str | None = Field(None, validation_alias="KAIROS_MODEL_DIGEST")
    temperature: float = Field(0.0, validation_alias="KAIROS_DIGEST_TEMPERATURE")
    seed: int = Field(7, validation_alias="KAIROS_DIGEST_SEED")
    max_tokens: int = Field(4096, validation_alias="KAIROS_DIGEST_MAX_TOKENS")
    max_traces: int = Field(10000, validation_alias="KAIROS_DIGEST_MAX_TRACES")
    chunk_turns: int = Field(40, validation_alias="KAIROS_DIGEST_CHUNK_TURNS")
    max_concurrency: int = Field(4, validation_alias="KAIROS_DIGEST_MAX_CONCURRENCY")
    fact_merge_threshold: float = Field(0.9, validation_alias="KAIROS_FACT_MERGE_THRESHOLD")
    context_cluster_threshold: float = Field(
        0.55, validation_alias="KAIROS_CONTEXT_CLUSTER_THRESHOLD"
    )
    exception_min_cluster: int = Field(2, validation_alias="KAIROS_EXCEPTION_MIN_CLUSTER")
    haircut_per_diffuse: float = Field(0.8, validation_alias="KAIROS_TRAIT_HAIRCUT_PER_DIFFUSE")
    changepoint_recent_days: int = Field(14, validation_alias="KAIROS_CHANGEPOINT_RECENT_DAYS")
    changepoint_min_recent: int = Field(3, validation_alias="KAIROS_CHANGEPOINT_MIN_RECENT")
    changepoint_divergence: float = Field(0.6, validation_alias="KAIROS_CHANGEPOINT_DIVERGENCE")
    changepoint_demotion: float = Field(0.5, validation_alias="KAIROS_CHANGEPOINT_DEMOTION")
    top_k_facts: int = Field(6, validation_alias="KAIROS_MEMORY_TOP_K_FACTS")
    top_k_traits: int = Field(4, validation_alias="KAIROS_MEMORY_TOP_K_TRAITS")
    commitment_relevance_threshold: float = Field(
        0.35, validation_alias="KAIROS_COMMITMENT_RELEVANCE_THRESHOLD"
    )
    mirror_confirm_step: float = Field(0.25, validation_alias="KAIROS_MIRROR_CONFIRM_STEP")
    mirror_contest_widen: float = Field(0.5, validation_alias="KAIROS_MIRROR_CONTEST_WIDEN")

    @field_validator("model", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Treat a blank ``KAIROS_MODEL_DIGEST`` as absent.

        Args:
            value: The raw environment value.

        Returns:
            ``None`` for a blank string so the judge-slug fallback applies,
            otherwise the value unchanged.

        Raises:
            TypeError: Never; non-strings pass through untouched.
        """
        return None if isinstance(value, str) and not value.strip() else value


@lru_cache
def memory_settings() -> MemorySettings:
    """Load and cache memory settings.

    Returns:
        Validated memory settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return MemorySettings()
    except Exception as exc:
        logger.exception("memory settings failed validation")
        raise ConfigError(f"memory settings invalid: {exc}") from exc
