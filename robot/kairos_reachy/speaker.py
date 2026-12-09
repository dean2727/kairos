"""Kairos's voice through Reachy's speaker: volume, ducking, flushing, and knowing when it ended."""

import logging
import threading
import time

import numpy as np

from kairos_reachy.ears import LEVEL_LOG_S, SAMPLE_RATE

logger = logging.getLogger(__name__)


class Speaker:
    """Plays what Kairos says; safe to call from the room's audio thread and the loop."""

    def __init__(self, media: object, duck_gain: float) -> None:
        """Prepare playback; call :meth:`start` before playing.

        Args:
            media: The SDK's media manager (``mini.media``).
            duck_gain: Volume while someone talks over a reply.

        Raises:
            Exception: Never.
        """
        self._media = media
        self._duck_gain = duck_gain
        self._lock = threading.Lock()
        self._gain = 1.0
        self._discarding = False
        self._ends_at = 0.0
        self._rate = SAMPLE_RATE
        self._peak = 0.0
        self._report_at = 0.0

    def start(self) -> None:
        """Start the output stream.

        Raises:
            Exception: Never; a failure is logged and playback stays silent.
        """
        try:
            self._media.start_playing()
            rate = self._media.get_output_audio_samplerate()
            self._rate = rate if rate > 0 else SAMPLE_RATE
            logger.info("speaker: %s Hz", rate)
        except Exception:
            logger.exception("starting the speaker failed")

    def stop(self) -> None:
        """Stop the output stream.

        Raises:
            Exception: Never.
        """
        try:
            self._media.stop_playing()
        except Exception:
            logger.exception("stopping the speaker failed")

    def play(self, audio: np.ndarray) -> None:
        """Queue a chunk of Kairos's voice. Called on the room's audio thread.

        Args:
            audio: 16 kHz mono float32 samples.

        Raises:
            Exception: Never; a failed push is logged and dropped.
        """
        with self._lock:
            if self._discarding:
                return
            gain = self._gain
            now = time.monotonic()
            self._ends_at = max(self._ends_at, now) + len(audio) / SAMPLE_RATE
        if self._rate != SAMPLE_RATE:
            count = round(len(audio) * self._rate / SAMPLE_RATE)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, count), np.arange(len(audio)), audio
            ).astype(np.float32)
        self._peak = max(self._peak, float(np.abs(audio).max(initial=0.0)) * gain)
        if now >= self._report_at:
            logger.debug("speaker: peak %.1f dBFS", 20 * np.log10(max(self._peak, 1e-6)))
            self._peak, self._report_at = 0.0, now + LEVEL_LOG_S
        try:
            self._media.push_audio_sample(audio * gain)
        except Exception:
            logger.exception("playing a chunk failed")

    def duck(self, on: bool) -> None:
        """Lower or restore the volume of what plays next.

        Args:
            on: Whether to lower it.

        Raises:
            Exception: Never.
        """
        with self._lock:
            self._gain = self._duck_gain if on else 1.0

    def flush(self) -> None:
        """Drop everything queued and anything still arriving, until :meth:`accept`.

        Blocking: call it from a thread.

        Raises:
            Exception: Never; a failed clear is logged.
        """
        with self._lock:
            self._discarding = True
            self._gain = 1.0
            self._ends_at = 0.0
        try:
            self._media.audio.clear_player()
        except Exception:
            logger.exception("clearing the speaker failed")

    def accept(self) -> None:
        """Play incoming audio again, at full volume.

        Raises:
            Exception: Never.
        """
        with self._lock:
            self._discarding = False
            self._gain = 1.0

    def idle_for(self) -> float:
        """How long the speaker has had nothing left to play.

        Returns:
            Seconds since the last queued audio ended; ``0`` while playing.

        Raises:
            Exception: Never.
        """
        with self._lock:
            return max(0.0, time.monotonic() - self._ends_at)
