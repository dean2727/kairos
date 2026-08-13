"""Operationally tunable knobs for the voice agent (N8/N9).

Model slugs, sample rates, turn-taking timeouts, and every latency budget live
here so nothing about the realtime path is hardcoded.
"""

import logging
from enum import StrEnum
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


class TurnMode(StrEnum):
    """How user turn boundaries are detected."""

    PUSH_TO_TALK = "push_to_talk"
    SMART_TURN = "smart_turn"


class AgentSettings(BaseSettings):
    """Voice-pipeline configuration.

    Attributes:
        bot_name: Display name the agent joins the Daily room under.
        deepgram_model: Deepgram model slug. Filler words are only available on
            the Nova general models, so this default is not arbitrary.
        deepgram_language: BCP-47 language passed to Deepgram.
        deepgram_filler_words: Preserve "um"/"uh" in the transcript. Off means
            the filler-rate feature silently reads zero forever.
        deepgram_smart_format: Deepgram's readability reformatting. Off, because
            the transcript is measurement data before it is prose.
        deepgram_profanity_filter: Censor words in the transcript. Off, for the
            same reason.
        elevenlabs_model: ElevenLabs model slug.
        audio_in_sample_rate: Inbound audio rate (Deepgram-facing).
        audio_out_sample_rate: Outbound audio rate (ElevenLabs-facing).
        turn_stop_aggregation_ms: How long the turn-stop strategy waits after a
            final transcript for another one. Push-to-talk already gives an
            explicit boundary, so this can be far shorter than the default.
        speculative_min_words: Words an interim transcript needs before the
            readers fire speculatively.
        material_change_threshold: Similarity below which a final transcript
            counts as materially different from the interim we bet on, forcing
            the readers to re-fire.
        rephrase_similarity_threshold: Similarity at or above which a turn is
            logged as a rephrase of the previous one.
        first_audio_budget_ms: Speech-end to first-audio target; exceeding it
            logs a warning with the measured value.
        first_audio_cold_start_extra_ms: Extra allowance granted to the
            session's first turn only, whose latency carries one-time costs
            (provider connections, reader warmup) that say nothing about the
            steady state.
        silent_turn_timeout_ms: How long after speech end the client is shown
            "deciding" before an unsettled turn is given up and the client is
            returned to idle. A settled turn replaces this deadline: empty
            turns go idle immediately, answered turns show "responding" until
            first audio.
        idle_timeout_s: Seconds of silence after which the session ends itself.
        greeting: Line spoken on join. Empty by default: an opening line is a
            performance, and the agent has nothing to say before it is spoken
            to.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    bot_name: str = Field("Kairos", validation_alias="BOT_NAME")
    deepgram_model: str = Field("nova-3-general", validation_alias="DEEPGRAM_MODEL")
    deepgram_language: str = Field("en-US", validation_alias="DEEPGRAM_LANGUAGE")
    deepgram_filler_words: bool = Field(True, validation_alias="DEEPGRAM_FILLER_WORDS")
    deepgram_smart_format: bool = Field(False, validation_alias="DEEPGRAM_SMART_FORMAT")
    deepgram_profanity_filter: bool = Field(
        False, validation_alias="DEEPGRAM_PROFANITY_FILTER"
    )
    elevenlabs_model: str = Field("eleven_flash_v2_5", validation_alias="ELEVENLABS_MODEL")
    audio_in_sample_rate: int = Field(16000, validation_alias="AUDIO_IN_SAMPLE_RATE")
    audio_out_sample_rate: int = Field(24000, validation_alias="AUDIO_OUT_SAMPLE_RATE")
    turn_stop_aggregation_ms: int = Field(250, validation_alias="TURN_STOP_AGGREGATION_MS")
    speculative_min_words: int = Field(4, validation_alias="SPECULATIVE_MIN_WORDS")
    material_change_threshold: float = Field(
        0.8, validation_alias="MATERIAL_CHANGE_THRESHOLD"
    )
    rephrase_similarity_threshold: float = Field(
        0.8, validation_alias="REPHRASE_SIMILARITY_THRESHOLD"
    )
    first_audio_budget_ms: int = Field(1200, validation_alias="FIRST_AUDIO_BUDGET_MS")
    first_audio_cold_start_extra_ms: int = Field(
        6000, validation_alias="FIRST_AUDIO_COLD_START_EXTRA_MS"
    )
    silent_turn_timeout_ms: int = Field(4000, validation_alias="SILENT_TURN_TIMEOUT_MS")
    idle_timeout_s: int = Field(300, validation_alias="SESSION_IDLE_TIMEOUT_S")
    greeting: str = Field("", validation_alias="GREETING")
    turn_mode: TurnMode = Field(TurnMode.SMART_TURN, validation_alias="TURN_MODE")
    vad_stop_secs: float = Field(0.2, validation_alias="VAD_STOP_SECS", gt=0.0)
    vad_confidence: float = Field(0.7, validation_alias="VAD_CONFIDENCE", ge=0.0, le=1.0)
    smart_turn_stop_secs: float = Field(60.0, validation_alias="SMART_TURN_STOP_SECS")
    smart_turn_pre_speech_ms: float = Field(
        500.0, validation_alias="SMART_TURN_PRE_SPEECH_MS", ge=0.0
    )
    smart_turn_max_duration_secs: float = Field(
        8.0, validation_alias="SMART_TURN_MAX_DURATION_SECS", gt=0.0
    )
    smart_turn_cpu_count: int = Field(1, validation_alias="SMART_TURN_CPU_COUNT", ge=1)
    silence_first_checkpoint_ms: int = Field(
        1500, validation_alias="SILENCE_FIRST_CHECKPOINT_MS", gt=0
    )
    silence_checkpoint_backoff: float = Field(
        1.8, validation_alias="SILENCE_CHECKPOINT_BACKOFF", gt=1.0
    )
    silence_max_ms: int = Field(45000, validation_alias="SILENCE_MAX_MS", gt=0)
    silence_max_checkpoints: int = Field(
        6, validation_alias="SILENCE_MAX_CHECKPOINTS", ge=1
    )
    user_turn_stop_timeout_s: float = Field(
        90.0, validation_alias="USER_TURN_STOP_TIMEOUT_S", gt=0.0
    )
    interrupt_min_words: int = Field(3, validation_alias="INTERRUPT_MIN_WORDS", ge=1)
    speculative_max_reads: int = Field(4, validation_alias="SPECULATIVE_MAX_READS", ge=1)
    speculative_min_word_delta: int = Field(
        5, validation_alias="SPECULATIVE_MIN_WORD_DELTA", ge=1
    )
    resume_after_close_ms: int = Field(
        1500, validation_alias="RESUME_AFTER_CLOSE_MS", gt=0
    )

    @model_validator(mode="after")
    def validate_turn_timers(self) -> "AgentSettings":
        """Require the silence policy to beat both library fallbacks.

        Returns:
            The validated settings.

        Raises:
            ValueError: If a library timer could pre-empt Kairos's silence
                checkpoints or ceiling.
        """
        vad_ms = self.vad_stop_secs * 1000.0
        smart_ms = self.smart_turn_stop_secs * 1000.0
        timeout_ms = self.user_turn_stop_timeout_s * 1000.0
        if not (
            vad_ms
            < self.silence_first_checkpoint_ms
            < self.silence_max_ms
            < smart_ms
            < timeout_ms
        ):
            raise ValueError(
                "turn timers must satisfy VAD_STOP_SECS < SILENCE_FIRST_CHECKPOINT_MS "
                "< SILENCE_MAX_MS < SMART_TURN_STOP_SECS < USER_TURN_STOP_TIMEOUT_S"
            )
        return self


@lru_cache
def agent_settings() -> AgentSettings:
    """Load and cache the voice-agent settings.

    Returns:
        Validated agent settings (all fields have defaults).

    Raises:
        ConfigError: If a provided override fails type validation
            (wraps the underlying ``pydantic.ValidationError``).
    """
    try:
        return AgentSettings()
    except Exception as exc:
        logger.exception("agent settings failed validation")
        raise ConfigError(f"agent settings invalid: {exc}") from exc
