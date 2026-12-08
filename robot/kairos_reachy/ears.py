"""Reachy's microphone: wake word and speech detection always, the room only in a turn.

One thread reads the mic array, turns it into 16 kHz mono, and keeps the last
few seconds in a local ring. Every chunk goes to the wake-word and speech
detectors; chunks reach the Daily room only while forwarding is on, starting
from a chosen moment in the ring so the first words are not lost.
"""

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from kairos_reachy.errors import WakeModelError
from kairos_reachy.settings import RobotSettings
from kairos_reachy.vad import SpeechDetector, SpeechEvent
from kairos_reachy.wake import WakeDetector

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
LEVEL_LOG_S = 5.0


@dataclass(frozen=True)
class Heard:
    """Something the ears noticed, stamped with where in the audio it happened.

    Attributes:
        kind: ``wake``, ``speech_started`` or ``speech_ended``.
        sample: Count of samples captured when it was noticed.
    """

    kind: str
    sample: int


def to_mono_16k(audio: np.ndarray, rate: int) -> np.ndarray:
    """Downmix and resample a chunk from the mic.

    Args:
        audio: float32 samples, ``(n,)`` or ``(n, channels)``.
        rate: Its sample rate.

    Returns:
        16 kHz mono float32 samples.

    Raises:
        ValueError: If ``rate`` is not positive.
    """
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if rate == SAMPLE_RATE:
        return mono.astype(np.float32, copy=False)
    if rate <= 0:
        raise ValueError(f"bad sample rate {rate}")
    count = round(len(mono) * SAMPLE_RATE / rate)
    positions = np.linspace(0, len(mono) - 1, count) if count else np.zeros(0)
    return np.interp(positions, np.arange(len(mono)), mono).astype(np.float32)


class Ears:
    """Reads the mic on its own thread and reports wake words and speech to the loop."""

    def __init__(
        self,
        media: object,
        wake: WakeDetector,
        speech: SpeechDetector,
        settings: RobotSettings,
        loop: asyncio.AbstractEventLoop,
        on_heard: Callable[[Heard], None],
    ) -> None:
        """Prepare the ears; nothing runs until :meth:`start`.

        Args:
            media: The SDK's media manager (``mini.media``).
            wake: The wake-word detector.
            speech: The speech detector.
            settings: Robot settings.
            loop: The event loop ``on_heard`` is called on.
            on_heard: Called on the loop for each wake word and speech change.

        Raises:
            Exception: Never.
        """
        self._media = media
        self._wake = wake
        self._speech = speech
        self._loop = loop
        self._on_heard = on_heard
        # Enough to cover joining the room and Kairos opening the turn.
        ring_s = settings.agent_join_timeout_s + settings.listen_ack_timeout_s + 1.0
        self._ring = np.zeros(int(ring_s * SAMPLE_RATE), dtype=np.int16)
        self._captured = 0
        self._lock = threading.Lock()
        self._sink: Callable[[bytes], None] | None = None
        self._forward_from: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def captured(self) -> int:
        """Samples captured so far; a position in the audio."""
        return self._captured

    def start(self) -> None:
        """Start the microphone and the reading thread.

        Raises:
            Exception: Never; capture failures are logged on the thread.
        """
        self._media.start_recording()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="kairos-ears", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop reading and close the microphone.

        Raises:
            Exception: Never.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self._media.stop_recording()
        except Exception:
            logger.exception("stopping the microphone failed")

    def forward(self, sink: Callable[[bytes], None], from_sample: int) -> None:
        """Send audio to ``sink`` from a point in the ring onward, until :meth:`hold`.

        Args:
            sink: Takes 16-bit mono PCM (the room's mic).
            from_sample: Where to start, as a :attr:`captured` position; older
                audio than the ring holds starts at the ring's oldest.

        Raises:
            Exception: Never.
        """
        with self._lock:
            self._sink = sink
            self._forward_from = from_sample

    def hold(self) -> None:
        """Stop sending audio anywhere.

        Raises:
            Exception: Never.
        """
        with self._lock:
            self._sink = None
            self._forward_from = None

    def _ring_since(self, start: int) -> np.ndarray:
        """Read the ring from a position to now.

        Args:
            start: A :attr:`captured` position.

        Returns:
            The audio, oldest first.

        Raises:
            Exception: Never.
        """
        size = len(self._ring)
        start = max(start, self._captured - size)
        count = self._captured - start
        if count <= 0:
            return np.zeros(0, dtype=np.int16)
        begin = start % size
        if begin + count <= size:
            return self._ring[begin : begin + count].copy()
        return np.concatenate((self._ring[begin:], self._ring[: count - (size - begin)]))

    def _keep(self, pcm: np.ndarray) -> None:
        """Write a chunk into the ring.

        Args:
            pcm: 16-bit samples.

        Raises:
            Exception: Never.
        """
        size = len(self._ring)
        pcm = pcm[-size:]
        begin = self._captured % size
        first = min(len(pcm), size - begin)
        self._ring[begin : begin + first] = pcm[:first]
        self._ring[: len(pcm) - first] = pcm[first:]
        self._captured += len(pcm)

    def _send(self, pcm: np.ndarray) -> None:
        """Pass a chunk to the room if forwarding, flushing the ring first when it just began.

        Args:
            pcm: The chunk just kept.

        Raises:
            Exception: Never; the sink logs its own failures.
        """
        with self._lock:
            sink, start = self._sink, self._forward_from
            self._forward_from = None
        if sink is None:
            return
        sink((self._ring_since(start) if start is not None else pcm).tobytes())

    def _report(self, kind: str) -> None:
        """Tell the loop what was heard.

        Args:
            kind: What it was.

        Raises:
            RuntimeError: If the loop has closed.
        """
        self._loop.call_soon_threadsafe(self._on_heard, Heard(kind, self._captured))

    def _run(self) -> None:
        """Read until stopped.

        Raises:
            Exception: Never; failures are logged.
        """
        rate = self._media.get_input_audio_samplerate()
        logger.info("microphone: %s Hz, %s channels", rate, self._media.get_input_channels())
        wake_ok = True
        # Loudest sample and speech score since the last debug line, for tuning.
        peak, best, report_at = 0.0, 0.0, time.monotonic() + LEVEL_LOG_S
        while not self._stop.is_set():
            try:
                raw = self._media.get_audio_sample()
            except Exception:
                logger.exception("reading the microphone failed")
                time.sleep(0.1)
                continue
            if raw is None or len(raw) == 0:
                continue
            audio = to_mono_16k(raw, rate)
            pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
            self._keep(pcm)
            self._send(pcm)
            if wake_ok:
                try:
                    if self._wake.feed(audio):
                        self._report("wake")
                except WakeModelError:
                    logger.exception("the wake word is off until the app restarts")
                    wake_ok = False
            try:
                update = self._speech.feed(audio)
            except Exception:
                logger.exception("speech detection failed on a chunk")
                continue
            peak = max(peak, float(np.abs(audio).max(initial=0.0)))
            best = max(best, update.probability)
            if time.monotonic() >= report_at:
                logger.debug(
                    "mic: peak %.1f dBFS, best speech score %.2f",
                    20 * np.log10(max(peak, 1e-6)),
                    best,
                )
                peak, best, report_at = 0.0, 0.0, time.monotonic() + LEVEL_LOG_S
            if update.event is SpeechEvent.STARTED:
                self._report("speech_started")
            elif update.event is SpeechEvent.ENDED:
                self._report("speech_ended")
