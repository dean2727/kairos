"""The wake word, spotted on the robot.

``WAKE_WORD`` picks the engine. ``hey_jarvis`` uses openWakeWord's model trained
on that phrase; any other word (default ``jarvis``) is spotted by sherpa-onnx's
small open-vocabulary keyword model. Both take 16 kHz mono float audio.
"""

import logging
import tarfile
import tempfile
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from kairos_reachy.errors import WakeModelError
from kairos_reachy.settings import RobotSettings

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_SHERPA_FILES = ("encoder", "decoder", "joiner")
_SHERPA_SUFFIX = "-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
# Wake words with a model trained on exactly that phrase; anything else goes to sherpa.
OPENWAKEWORD_MODELS = frozenset({"hey_jarvis"})


class WakeDetector(Protocol):
    """Hears the wake word in a stream of audio."""

    def feed(self, audio: np.ndarray) -> bool:
        """Listen to the next chunk.

        Args:
            audio: 16 kHz mono float32 samples.

        Returns:
            Whether the wake word was heard in it.

        Raises:
            WakeModelError: If the model fails while listening.
        """
        ...

    def reset(self) -> None:
        """Forget what was heard so far.

        Raises:
            WakeModelError: Never in practice.
        """
        ...


def _model_name(url: str) -> str:
    """Name the model directory after its archive.

    Args:
        url: Where the ``.tar.bz2`` archive is.

    Returns:
        The directory name inside the archive.

    Raises:
        Exception: Never.
    """
    return url.rsplit("/", 1)[-1].removesuffix(".tar.bz2")


def fetch_sherpa_model(settings: RobotSettings) -> Path:
    """Download and unpack the keyword model once; later calls reuse it.

    Blocking: call it from a thread.

    Args:
        settings: Robot settings with ``WAKE_MODEL_URL`` and ``MODEL_DIR``.

    Returns:
        The unpacked model's directory.

    Raises:
        WakeModelError: If it cannot be downloaded or unpacked.
    """
    target = settings.model_dir / _model_name(settings.wake_model_url)
    if (target / "tokens.txt").exists():
        return target
    logger.info("downloading the wake-word model from %s", settings.wake_model_url)
    try:
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=settings.model_dir, suffix=".tar.bz2") as archive:
            with httpx.stream(
                "GET", settings.wake_model_url, follow_redirects=True, timeout=60.0
            ) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    archive.write(chunk)
            archive.flush()
            with tarfile.open(archive.name, "r:bz2") as tar:
                tar.extractall(settings.model_dir, filter="data")
    except (httpx.HTTPError, OSError, tarfile.TarError) as exc:
        logger.exception("could not fetch the wake-word model")
        raise WakeModelError(f"could not fetch the wake-word model: {exc}") from exc
    if not (target / "tokens.txt").exists():
        raise WakeModelError(f"the wake-word archive did not unpack to {target}")
    return target


class SherpaWake:
    """Spots any word or phrase with sherpa-onnx's keyword spotter."""

    def __init__(self, settings: RobotSettings) -> None:
        """Load the keyword model and the phrase. Blocking: call from a thread.

        Args:
            settings: Robot settings with the ``WAKE_*`` values.

        Raises:
            WakeModelError: If the model cannot be fetched or loaded.
        """
        try:
            import sentencepiece
            import sherpa_onnx
        except ImportError as exc:
            raise WakeModelError(f"sherpa-onnx is not installed: {exc}") from exc
        model = fetch_sherpa_model(settings)
        phrase = settings.wake_word.replace("_", " ").upper()
        try:
            pieces = sentencepiece.SentencePieceProcessor(model_file=str(model / "bpe.model"))
            tokens = " ".join(pieces.encode(phrase, out_type=str))
            keywords = model / "kairos_keywords.txt"
            keywords.write_text(f"{tokens} @{phrase.replace(' ', '_')}\n", encoding="utf-8")
            files = {name: str(model / f"{name}{_SHERPA_SUFFIX}") for name in _SHERPA_FILES}
            self._spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(model / "tokens.txt"),
                keywords_file=str(keywords),
                num_threads=1,
                keywords_score=settings.wake_score,
                keywords_threshold=settings.wake_threshold,
                **files,
            )
        except Exception as exc:
            logger.exception("could not load the wake-word model")
            raise WakeModelError(f"could not load the wake-word model: {exc}") from exc
        self._stream = self._spotter.create_stream()
        logger.info("listening for %r (sherpa tokens: %s)", phrase, tokens)

    def feed(self, audio: np.ndarray) -> bool:
        """Listen to the next chunk.

        Args:
            audio: 16 kHz mono float32 samples.

        Returns:
            Whether the phrase was heard.

        Raises:
            WakeModelError: If decoding fails.
        """
        heard = False
        try:
            self._stream.accept_waveform(SAMPLE_RATE, audio)
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
                if self._spotter.get_result(self._stream):
                    heard = True
                    self._spotter.reset_stream(self._stream)
        except Exception as exc:
            logger.exception("wake-word decoding failed")
            raise WakeModelError(f"wake-word decoding failed: {exc}") from exc
        return heard

    def reset(self) -> None:
        """Start a fresh stream.

        Raises:
            WakeModelError: Never in practice.
        """
        self._stream = self._spotter.create_stream()


class OpenWakeWord:
    """openWakeWord's model trained on the wake word ("hey jarvis")."""

    def __init__(self, settings: RobotSettings) -> None:
        """Download (once) and load the model. Blocking: call from a thread.

        Args:
            settings: Robot settings with ``WAKE_WORD`` and ``OWW_THRESHOLD``.

        Raises:
            WakeModelError: If openWakeWord is not installed or the model fails.
        """
        try:
            from openwakeword.model import Model
            from openwakeword.utils import download_models
        except ImportError as exc:
            raise WakeModelError(
                "openWakeWord is not installed; install kairos-reachy[openwakeword]"
            ) from exc
        self._name = settings.wake_word
        self._threshold = settings.oww_threshold
        try:
            download_models([self._name])
            self._model = Model(wakeword_models=[self._name], inference_framework="onnx")
        except Exception as exc:
            logger.exception("could not load openWakeWord's %s model", self._name)
            raise WakeModelError(f"could not load openWakeWord: {exc}") from exc
        logger.info("listening for %r (openWakeWord)", self._name)

    def feed(self, audio: np.ndarray) -> bool:
        """Listen to the next chunk.

        Args:
            audio: 16 kHz mono float32 samples.

        Returns:
            Whether the model scored the chunk over its threshold.

        Raises:
            WakeModelError: If prediction fails.
        """
        pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
        try:
            scores = self._model.predict(pcm)
        except Exception as exc:
            logger.exception("openWakeWord failed")
            raise WakeModelError(f"openWakeWord failed: {exc}") from exc
        if any(score >= self._threshold for score in scores.values()):
            self._model.reset()
            return True
        return False

    def reset(self) -> None:
        """Clear the model's buffers.

        Raises:
            WakeModelError: Never in practice.
        """
        self._model.reset()


def load_wake_detector(settings: RobotSettings) -> WakeDetector:
    """Build the engine for ``WAKE_WORD``. Blocking: call from a thread.

    Args:
        settings: Robot settings.

    Returns:
        A ready detector.

    Raises:
        WakeModelError: If the engine cannot be loaded.
    """
    if settings.wake_word in OPENWAKEWORD_MODELS:
        return OpenWakeWord(settings)
    return SherpaWake(settings)
