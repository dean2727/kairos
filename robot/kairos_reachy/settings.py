"""The robot's settings, read from one file on the robot.

The daemon starts apps with no working directory to speak of, so the settings
file is found by explicit path rather than by searching for ``.env``.
"""

import logging
import uuid
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from kairos_reachy.errors import RobotConfigError

logger = logging.getLogger(__name__)

CONFIG_DIR = Path.home() / ".config" / "kairos-reachy"
ENV_FILE = CONFIG_DIR / ".env"


class RobotSettings(BaseSettings):
    """Everything tunable about the Reachy client.

    Attributes:
        kairos_api_url: The Mac's Kairos API, by LAN address.
        kairos_device_token: Device token from ``scripts/mint_device_token.py``.
        kairos_thread_id: Pin the conversation to continue (for example one
            started on the web page). Unset, the saved one is used.
        thread_file: Where the one conversation id is remembered.
        model_dir: Where downloaded models are cached.
        wake_word: What you say to wake Reachy, lower case with underscores.
            ``hey_jarvis`` uses openWakeWord's model trained on that phrase;
            any other word or phrase (default ``jarvis``) is spotted by
            sherpa-onnx's keyword model.
        wake_score: sherpa's boost for the word; higher hears it more easily.
        wake_threshold: sherpa's trigger threshold; lower hears it more easily.
        wake_model_url: Where sherpa's keyword model is downloaded from.
        oww_threshold: openWakeWord's trigger score, for ``hey_jarvis``.
        wake_preroll_ms: Audio sent from just before the wake word fired, so
            the first word after it is not clipped.
        vad_start_threshold: Speech probability that starts speech.
        vad_end_threshold: Speech probability below which speech may end.
        vad_start_ms: How long speech must last to count as started.
        vad_end_ms: How long quiet must last to count as ended.
        speech_preroll_ms: Audio sent from before speech was detected.
        gaze_fps: Camera frames checked per second for a face turned to Reachy.
        gaze_hold_ms: How long a face must stay turned to Reachy before
            speaking opens a turn.
        gaze_yaw_max: How far the nose may sit off the eyes' midpoint, as a
            share of the eye distance, for the face to count as turned to it.
        gaze_min_face_frac: Smallest face width, as a share of the frame
            width, that counts (someone across the room does not).
        presence_timeout_min: Stay in the room while a face has been seen
            within this many minutes.
        followup_window_s: After a reply, how long speech alone opens a turn.
        interrupt_by_voice: Talking over a reply sends it to Kairos, which
            cuts the reply off at the first real word. Off, only the wake word
            interrupts.
        duck_gain: Reply volume while talking over it, before Kairos decides.
        listen_ack_timeout_s: How long to wait for Kairos to open the turn.
        no_speech_timeout_s: Close a turn nobody spoke in after this long.
        max_turn_s: Close any turn after this long, whatever Kairos thinks.
        agent_join_timeout_s: How long to wait for Kairos to join the room.
        mic_warmup_s: After joining, the mic is switched on this long (writing
            nothing) and off again: Daily drops audio written in the first
            moments of a fresh mic track, which lost the first turn's words.
        rejoin_before_expiry_s: Rejoin this long before the room expires.
        busy_retry_s: How long to retry while the previous room is shutting.
        reconnect_backoff_s: After a failed join, how long before joining
            again on presence alone (the wake word always tries at once).
        playback_drain_s: Quiet from the speaker that means the reply ended.
        speaker_silence_dbfs: Room audio quieter than this counts as silence.
            Daily's faint noise between replies sits near -76 dBFS.
        http_timeout_s: Timeout for calls to the Kairos API.
        log_level: Logging level for the app.
    """

    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    kairos_api_url: str = Field(min_length=1, validation_alias="KAIROS_API_URL")
    kairos_device_token: SecretStr = Field(min_length=1, validation_alias="KAIROS_DEVICE_TOKEN")
    kairos_thread_id: uuid.UUID | None = Field(None, validation_alias="KAIROS_THREAD_ID")
    thread_file: Path = Field(CONFIG_DIR / "thread.json", validation_alias="THREAD_FILE")
    model_dir: Path = Field(Path.home() / ".cache" / "kairos-reachy", validation_alias="MODEL_DIR")

    wake_word: str = Field("jarvis", min_length=1, validation_alias="WAKE_WORD")
    wake_score: float = Field(1.5, gt=0, validation_alias="WAKE_SCORE")
    wake_threshold: float = Field(0.2, gt=0, lt=1, validation_alias="WAKE_THRESHOLD")
    wake_model_url: str = Field(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
        "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        validation_alias="WAKE_MODEL_URL",
    )
    oww_threshold: float = Field(0.5, gt=0, lt=1, validation_alias="OWW_THRESHOLD")
    wake_preroll_ms: int = Field(200, ge=0, validation_alias="WAKE_PREROLL_MS")

    vad_start_threshold: float = Field(0.6, gt=0, lt=1, validation_alias="VAD_START_THRESHOLD")
    vad_end_threshold: float = Field(0.35, gt=0, lt=1, validation_alias="VAD_END_THRESHOLD")
    vad_start_ms: int = Field(150, ge=0, validation_alias="VAD_START_MS")
    vad_end_ms: int = Field(400, ge=0, validation_alias="VAD_END_MS")
    speech_preroll_ms: int = Field(500, ge=0, validation_alias="SPEECH_PREROLL_MS")

    gaze_fps: float = Field(4.0, gt=0, validation_alias="GAZE_FPS")
    gaze_hold_ms: int = Field(600, ge=0, validation_alias="GAZE_HOLD_MS")
    gaze_yaw_max: float = Field(0.25, gt=0, validation_alias="GAZE_YAW_MAX")
    gaze_min_face_frac: float = Field(0.08, gt=0, lt=1, validation_alias="GAZE_MIN_FACE_FRAC")
    presence_timeout_min: float = Field(30.0, gt=0, validation_alias="PRESENCE_TIMEOUT_MIN")

    followup_window_s: float = Field(10.0, ge=0, validation_alias="FOLLOWUP_WINDOW_S")
    interrupt_by_voice: bool = Field(True, validation_alias="INTERRUPT_BY_VOICE")
    duck_gain: float = Field(0.3, ge=0, le=1, validation_alias="DUCK_GAIN")
    listen_ack_timeout_s: float = Field(3.0, gt=0, validation_alias="LISTEN_ACK_TIMEOUT_S")
    no_speech_timeout_s: float = Field(6.0, gt=0, validation_alias="NO_SPEECH_TIMEOUT_S")
    max_turn_s: float = Field(60.0, gt=0, validation_alias="MAX_TURN_S")
    agent_join_timeout_s: float = Field(20.0, gt=0, validation_alias="AGENT_JOIN_TIMEOUT_S")
    mic_warmup_s: float = Field(1.5, ge=0, validation_alias="MIC_WARMUP_S")
    rejoin_before_expiry_s: float = Field(300.0, gt=0, validation_alias="REJOIN_BEFORE_EXPIRY_S")
    busy_retry_s: float = Field(10.0, gt=0, validation_alias="BUSY_RETRY_S")
    reconnect_backoff_s: float = Field(30.0, gt=0, validation_alias="RECONNECT_BACKOFF_S")
    playback_drain_s: float = Field(0.4, gt=0, validation_alias="PLAYBACK_DRAIN_S")
    speaker_silence_dbfs: float = Field(-60.0, le=0, validation_alias="SPEAKER_SILENCE_DBFS")
    http_timeout_s: float = Field(15.0, gt=0, validation_alias="HTTP_TIMEOUT_S")
    log_level: str = Field("INFO", validation_alias="LOG_LEVEL")

    @field_validator("wake_word")
    @classmethod
    def _normalize_wake_word(cls, value: str) -> str:
        """Accept "Hey Jarvis" as well as ``hey_jarvis``.

        Args:
            value: The configured wake word.

        Returns:
            The word in lower case, with underscores between words.

        Raises:
            ValueError: If nothing is left once blanks are removed.
        """
        word = "_".join(value.lower().replace("_", " ").split())
        if not word:
            raise ValueError("WAKE_WORD is blank")
        return word


@lru_cache
def robot_settings() -> RobotSettings:
    """Load and cache the robot's settings.

    Returns:
        Validated settings.

    Raises:
        RobotConfigError: If the settings file is missing a required value or
            a value is malformed.
    """
    try:
        return RobotSettings()
    except Exception as exc:
        logger.exception("robot settings failed validation (file: %s)", ENV_FILE)
        raise RobotConfigError(f"settings in {ENV_FILE} are invalid: {exc}") from exc
