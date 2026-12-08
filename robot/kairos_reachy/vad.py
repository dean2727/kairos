"""Speech detection on the robot with the Silero VAD model.

It runs on every chunk from the microphone, so the robot knows when someone
starts and stops talking without sending any audio anywhere.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from importlib import resources

import numpy as np
import onnxruntime as ort

from kairos_reachy.errors import MediaError
from kairos_reachy.settings import RobotSettings

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
# Silero's fixed window at 16 kHz, and the tail of the last window it expects in front.
_WINDOW = 512
_CONTEXT = 64
_WINDOW_MS = _WINDOW * 1000 / SAMPLE_RATE


class SpeechEvent(Enum):
    """A change in whether someone is speaking."""

    STARTED = "started"
    ENDED = "ended"


@dataclass(frozen=True)
class SpeechUpdate:
    """What one chunk of audio did to the speech state.

    Attributes:
        event: Speech started or ended in this chunk, if either.
        probability: The highest speech probability in the chunk.
    """

    event: SpeechEvent | None
    probability: float


class SpeechDetector:
    """Silero VAD with start and end hysteresis, fed 16 kHz mono float audio."""

    def __init__(self, settings: RobotSettings) -> None:
        """Load the bundled model.

        Args:
            settings: Robot settings with the ``VAD_*`` thresholds.

        Raises:
            MediaError: If the model cannot be loaded.
        """
        self._start_threshold = settings.vad_start_threshold
        self._end_threshold = settings.vad_end_threshold
        self._start_windows = max(1, round(settings.vad_start_ms / _WINDOW_MS))
        self._end_windows = max(1, round(settings.vad_end_ms / _WINDOW_MS))
        options = ort.SessionOptions()
        # One thread each: wake word, speech and faces share four small cores.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        model = resources.files("kairos_reachy").joinpath("models/silero_vad.onnx")
        try:
            with resources.as_file(model) as path:
                self._session = ort.InferenceSession(
                    str(path), options, providers=["CPUExecutionProvider"]
                )
        except Exception as exc:
            logger.exception("could not load the speech model")
            raise MediaError(f"could not load the speech model: {exc}") from exc
        self._pending = np.zeros(0, dtype=np.float32)
        self.reset()

    @property
    def speaking(self) -> bool:
        """Whether speech is under way."""
        return self._speaking

    def reset(self) -> None:
        """Forget all state, as if nobody had spoken.

        Raises:
            Exception: Never.
        """
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)
        self._speaking = False
        self._run = 0

    def _probability(self, window: np.ndarray) -> float:
        """Score one 512-sample window.

        Args:
            window: The window.

        Returns:
            Speech probability in [0, 1].

        Raises:
            onnxruntime.capi.onnxruntime_pybind11_state.Fail: If inference fails.
        """
        x = np.concatenate((self._context, window[np.newaxis, :]), axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)}
        )
        self._context = x[:, -_CONTEXT:]
        return float(out[0][0])

    def feed(self, audio: np.ndarray) -> SpeechUpdate:
        """Score a chunk and update whether someone is speaking.

        Args:
            audio: 16 kHz mono float32 samples, any length.

        Returns:
            The change it caused, if any, and its peak probability.

        Raises:
            onnxruntime.capi.onnxruntime_pybind11_state.Fail: If inference fails.
        """
        self._pending = np.concatenate((self._pending, audio))
        event: SpeechEvent | None = None
        peak = 0.0
        while len(self._pending) >= _WINDOW:
            window, self._pending = self._pending[:_WINDOW], self._pending[_WINDOW:]
            probability = self._probability(window)
            peak = max(peak, probability)
            if not self._speaking:
                self._run = self._run + 1 if probability >= self._start_threshold else 0
                if self._run >= self._start_windows:
                    self._speaking, self._run, event = True, 0, SpeechEvent.STARTED
            else:
                self._run = self._run + 1 if probability < self._end_threshold else 0
                if self._run >= self._end_windows:
                    self._speaking, self._run, event = False, 0, SpeechEvent.ENDED
        return SpeechUpdate(event, peak)
