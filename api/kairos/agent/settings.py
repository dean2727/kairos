"""Operationally tunable knobs for the voice agent (N8/N9).

Model slugs, sample rates, turn-taking timeouts, and every latency budget live
here so nothing about the realtime path is hardcoded.
"""

import logging
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos.config import ConfigError

logger = logging.getLogger(__name__)

# Same search order as kairos.config so services run from api/ or the repo root.
_ENV_FILES = (".env", "../.env")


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
            Zero, the default, means never: a conversation ends when the
            person ends it or leaves the room.
        resume_max_turns: How many earlier turns are put back in front of the
            model when a past conversation is continued.
        greeting: Line spoken on join. Empty by default: an opening line is a
            performance, and the agent has nothing to say before it is spoken
            to.
        tools_dev: Offer the model two fake lookup tools (plan 003, G1) so the
            lookup path can be exercised by voice. Off by default; with no
            tools the pipeline is untouched.
        tools_dev_slow_delay_s: How long the fake slow tool takes.
        tool_ack_quick: Spoken when a quick lookup starts. Empty says nothing.
        tool_ack_slow: Spoken when a slow lookup starts. Empty says nothing.
        tool_quick_timeout_s: Longest a quick lookup may take before the reply
            is told it failed.
        tool_slow_timeout_s: Longest a slow lookup may run.
        tool_prefetch_timeout_ms: Budget for a lookup that starts alongside
            the readers; one that overruns is left out of the turn.
        auto_turn_vad_stop_s: In ``auto`` sessions, how much quiet marks a
            pause worth asking Smart Turn about.
        smart_turn_stop_s: In ``auto`` sessions, the longest silence a turn
            is held open when Smart Turn says the person sounds unfinished.
        smart_turn_max_duration_s: How much of the end of the turn's audio
            Smart Turn listens to (its model's window).
        hold_silence_max_s: When Kairos chooses to hold silence, how long it
            waits for the person to go on before it answers anyway.
        open_mic_preroll_ms: In ``open_mic`` sessions, how much audio from
            just before speech was detected is sent on with the turn, so its
            first word is transcribed whole.
        open_mic_auto_mute_s: In ``open_mic`` sessions, seconds with nothing
            said after which the client mutes its own microphone. Zero means
            never.
        hold_prompt_phrases: What someone says when a hold went on too long
            ("hello?"). Heard as the whole of what follows a hold, it counts
            against holding.
    """

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    bot_name: str = Field("Kairos", validation_alias="BOT_NAME")
    deepgram_model: str = Field("nova-3-general", validation_alias="DEEPGRAM_MODEL")
    deepgram_language: str = Field("en-US", validation_alias="DEEPGRAM_LANGUAGE")
    deepgram_filler_words: bool = Field(True, validation_alias="DEEPGRAM_FILLER_WORDS")
    deepgram_smart_format: bool = Field(False, validation_alias="DEEPGRAM_SMART_FORMAT")
    deepgram_profanity_filter: bool = Field(False, validation_alias="DEEPGRAM_PROFANITY_FILTER")
    elevenlabs_model: str = Field("eleven_flash_v2_5", validation_alias="ELEVENLABS_MODEL")
    audio_in_sample_rate: int = Field(16000, validation_alias="AUDIO_IN_SAMPLE_RATE")
    audio_out_sample_rate: int = Field(24000, validation_alias="AUDIO_OUT_SAMPLE_RATE")
    turn_stop_aggregation_ms: int = Field(250, validation_alias="TURN_STOP_AGGREGATION_MS")
    speculative_min_words: int = Field(4, validation_alias="SPECULATIVE_MIN_WORDS")
    material_change_threshold: float = Field(0.8, validation_alias="MATERIAL_CHANGE_THRESHOLD")
    rephrase_similarity_threshold: float = Field(
        0.8, validation_alias="REPHRASE_SIMILARITY_THRESHOLD"
    )
    first_audio_budget_ms: int = Field(1200, validation_alias="FIRST_AUDIO_BUDGET_MS")
    first_audio_cold_start_extra_ms: int = Field(
        6000, validation_alias="FIRST_AUDIO_COLD_START_EXTRA_MS"
    )
    silent_turn_timeout_ms: int = Field(4000, validation_alias="SILENT_TURN_TIMEOUT_MS")
    idle_timeout_s: int = Field(0, validation_alias="SESSION_IDLE_TIMEOUT_S")
    resume_max_turns: int = Field(30, validation_alias="RESUME_MAX_TURNS")
    greeting: str = Field("", validation_alias="GREETING")
    tools_dev: bool = Field(False, validation_alias="TOOLS_DEV")
    tools_dev_slow_delay_s: float = Field(20.0, validation_alias="TOOLS_DEV_SLOW_DELAY_S")
    tool_ack_quick: str = Field("One sec.", validation_alias="TOOL_ACK_QUICK")
    tool_ack_slow: str = Field(
        "Looking into it. I'll tell you when it's back.", validation_alias="TOOL_ACK_SLOW"
    )
    # Quick sources measured 0.1 to 1.0 s (plan 003 S2, S3); 5 s is a failure, not a wait.
    tool_quick_timeout_s: float = Field(5.0, validation_alias="TOOL_QUICK_TIMEOUT_S")
    # Five minutes: longer than any lookup planned so far, short enough to report a hang.
    tool_slow_timeout_s: float = Field(300.0, validation_alias="TOOL_SLOW_TIMEOUT_S")
    # The readers take about 1 s at the median (S8); a lookup must not become the wait.
    tool_prefetch_timeout_ms: int = Field(1000, validation_alias="TOOL_PREFETCH_TIMEOUT_MS")
    auto_turn_vad_stop_s: float = Field(0.2, gt=0, validation_alias="AUTO_TURN_VAD_STOP_S")
    smart_turn_stop_s: float = Field(3.0, gt=0, validation_alias="SMART_TURN_STOP_S")
    smart_turn_max_duration_s: float = Field(
        8.0, gt=0, validation_alias="SMART_TURN_MAX_DURATION_S"
    )
    hold_silence_max_s: float = Field(6.0, gt=0, validation_alias="HOLD_SILENCE_MAX_S")
    # The detector confirms speech after about 0.2 s; the desk robot sends the same 0.5 s.
    open_mic_preroll_ms: int = Field(500, ge=0, validation_alias="OPEN_MIC_PREROLL_MS")
    open_mic_auto_mute_s: int = Field(180, ge=0, validation_alias="OPEN_MIC_AUTO_MUTE_S")
    hold_prompt_phrases: list[str] = Field(
        default_factory=lambda: [
            "hello",
            "hello hello",
            "you there",
            "are you there",
            "jarvis",
            "kairos",
            "did you hear me",
        ],
        validation_alias="HOLD_PROMPT_PHRASES",
    )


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
