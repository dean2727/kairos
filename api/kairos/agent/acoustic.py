"""Low-cost, idiographic acoustic measurements from inbound PCM audio."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from pipecat.frames.frames import Frame, InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_PCM_SCALE = 32768.0
_DB_FLOOR = -96.0
_PREBUFFER_MS = 500
_TERMINAL_WINDOW_MS = 1000


@dataclass(frozen=True)
class AcousticSnapshot:
    """Acoustic measurements accumulated for one user turn."""

    completion_confidence: float | None = None
    completion_confidence_trend: float | None = None
    incomplete_pause_count: int = 0
    longest_mid_turn_pause_ms: float | None = None
    loudness_mean_dbfs: float | None = None
    loudness_variance: float | None = None
    terminal_loudness_slope: float | None = None
    voiced_ratio: float | None = None


class AcousticTracker(FrameProcessor):
    """Measure loudness and smart-turn outcomes without blocking audio."""

    def __init__(self, **kwargs) -> None:
        """Create an empty tracker.

        Args:
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If frame processor arguments are invalid.
        """
        super().__init__(**kwargs)
        self._prebuffer: deque[tuple[float, float]] = deque()
        self._samples: list[tuple[float, float]] = []
        self._completion_probabilities: list[float] = []
        self._incomplete_pause_count = 0
        self._longest_pause_ms: float | None = None
        self._open = False
        self._elapsed_ms = 0.0

    def open_turn(self) -> None:
        """Begin a turn, retaining the pre-speech audio VAD needed to detect it.

        Raises:
            MemoryError: If the buffered samples cannot be copied.
        """
        self._samples = list(self._prebuffer)
        self._completion_probabilities = []
        self._incomplete_pause_count = 0
        self._longest_pause_ms = None
        self._open = True

    def close_turn(self) -> None:
        """Stop adding audio to the current turn.

        Raises:
            RuntimeError: Never.
        """
        self._open = False

    def pause_turn(self) -> None:
        """Pause waveform accumulation during detected silence.

        Raises:
            RuntimeError: Never.
        """
        self._open = False

    def resume_turn(self) -> None:
        """Resume the same turn without resetting accumulated measurements.

        Raises:
            RuntimeError: Never.
        """
        self._open = True

    def observe_turn_prediction(
        self, *, probability: float, is_complete: bool, silence_ms: float | None = None
    ) -> None:
        """Record one Smart Turn prediction.

        Args:
            probability: Probability that the utterance is complete.
            is_complete: Whether the analyzer classified it complete.
            silence_ms: Trailing silence at this prediction, if known.

        Raises:
            ValueError: If probability is outside ``[0, 1]``.
        """
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"completion probability outside [0, 1]: {probability}")
        self._completion_probabilities.append(probability)
        if not is_complete:
            self._incomplete_pause_count += 1
            if silence_ms is not None:
                self._longest_pause_ms = max(self._longest_pause_ms or 0.0, silence_ms)

    def snapshot(self) -> AcousticSnapshot:
        """Return the current turn's measurements without mutating them.

        Returns:
            An immutable acoustic snapshot.

        Raises:
            ValueError: If numpy cannot summarize the accumulated samples.
        """
        if not self._samples:
            return AcousticSnapshot(
                completion_confidence=self._last_probability(),
                completion_confidence_trend=self._probability_trend(),
                incomplete_pause_count=self._incomplete_pause_count,
                longest_mid_turn_pause_ms=self._longest_pause_ms,
            )

        times = np.asarray([item[0] for item in self._samples], dtype=np.float64)
        levels = np.asarray([item[1] for item in self._samples], dtype=np.float64)
        terminal_mask = times >= max(0.0, times[-1] - _TERMINAL_WINDOW_MS)
        terminal_times = times[terminal_mask]
        terminal_levels = levels[terminal_mask]
        slope = None
        if terminal_times.size >= 2 and float(np.ptp(terminal_times)) > 0.0:
            slope = float(np.polyfit(terminal_times / 1000.0, terminal_levels, 1)[0])

        return AcousticSnapshot(
            completion_confidence=self._last_probability(),
            completion_confidence_trend=self._probability_trend(),
            incomplete_pause_count=self._incomplete_pause_count,
            longest_mid_turn_pause_ms=self._longest_pause_ms,
            loudness_mean_dbfs=float(np.mean(levels)),
            loudness_variance=float(np.var(levels)),
            terminal_loudness_slope=slope,
            voiced_ratio=float(np.mean(levels > -50.0)),
        )

    def _last_probability(self) -> float | None:
        """Return the latest completion probability.

        Returns:
            Latest probability, or ``None`` before a prediction.

        Raises:
            IndexError: Never; the empty case is guarded.
        """
        return self._completion_probabilities[-1] if self._completion_probabilities else None

    def _probability_trend(self) -> float | None:
        """Compute change from the first to latest completion prediction.

        Returns:
            Signed probability change, or ``None`` with fewer than two samples.

        Raises:
            TypeError: If stored probabilities are not numeric.
        """
        if len(self._completion_probabilities) < 2:
            return None
        return self._completion_probabilities[-1] - self._completion_probabilities[0]

    def _observe_audio(self, frame: InputAudioRawFrame) -> None:
        """Summarize one PCM frame into a timestamp and dBFS value.

        Args:
            frame: Inbound PCM audio.

        Raises:
            ValueError: If the audio bytes are malformed.
        """
        audio = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32)
        if frame.num_channels > 1:
            audio = audio.reshape(-1, frame.num_channels).mean(axis=1)
        duration_ms = len(audio) / frame.sample_rate * 1000.0
        self._elapsed_ms += duration_ms
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        dbfs = _DB_FLOOR if rms <= 0.0 else max(_DB_FLOOR, 20.0 * math.log10(rms / _PCM_SCALE))
        sample = (self._elapsed_ms, dbfs)
        self._prebuffer.append(sample)
        while self._prebuffer and self._prebuffer[0][0] < self._elapsed_ms - _PREBUFFER_MS:
            self._prebuffer.popleft()
        if self._open:
            self._samples.append(sample)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Measure inbound audio and forward every frame unchanged.

        Args:
            frame: Pipeline frame.
            direction: Frame direction.

        Raises:
            ValueError: If inbound PCM is malformed.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self._observe_audio(frame)
        await self.push_frame(frame, direction)
