"""Score the wake-word detector on recorded clips: hits on positives, false hits on the rest.

Usage:
    uv run python scripts/verify_wake.py --positives DIR [--negatives DIR]

Clips are WAV files, 16-bit, any rate and channel count. Each positive clip
should contain the wake word once; every hit in a negative clip is false.
The engine and thresholds come from the same settings the app reads
(``WAKE_ENGINE``, ``WAKE_SCORE``, ``WAKE_THRESHOLD``, ``OWW_THRESHOLD``...).
"""

import argparse
import logging
import sys
import wave
from pathlib import Path

import numpy as np

from kairos_reachy.ears import to_mono_16k
from kairos_reachy.errors import RobotError
from kairos_reachy.settings import RobotSettings
from kairos_reachy.wake import load_wake_detector

logger = logging.getLogger(__name__)

# 100 ms, about what the mic hands over at a time.
_CHUNK = 1600
_TAIL_S = 0.5


class VerifyWakeError(RobotError):
    """Raised when a clip cannot be read."""


def _read(path: Path) -> np.ndarray:
    """Read a WAV file as 16 kHz mono float audio, with a little silence after it.

    Args:
        path: The file.

    Returns:
        The samples.

    Raises:
        VerifyWakeError: If the file is not a 16-bit WAV.
    """
    try:
        with wave.open(str(path)) as clip:
            if clip.getsampwidth() != 2:
                raise VerifyWakeError(f"{path} is not 16-bit")
            raw = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)
            audio = raw.reshape(-1, clip.getnchannels()).astype(np.float32) / 32768.0
            rate = clip.getframerate()
    except (OSError, wave.Error) as exc:
        logger.exception("could not read %s", path)
        raise VerifyWakeError(f"could not read {path}: {exc}") from exc
    mono = to_mono_16k(audio, rate)
    return np.concatenate((mono, np.zeros(int(16000 * _TAIL_S), dtype=np.float32)))


def _count_hits(detector: object, audio: np.ndarray) -> int:
    """Stream a clip through the detector in mic-sized chunks.

    Args:
        detector: A fresh-reset wake detector.
        audio: 16 kHz mono samples.

    Returns:
        How many times it fired.

    Raises:
        kairos_reachy.errors.WakeModelError: If the model fails.
    """
    detector.reset()
    return sum(detector.feed(audio[i : i + _CHUNK]) for i in range(0, len(audio), _CHUNK))


def main() -> int:
    """Score the clips and print the summary.

    Returns:
        0 when every positive clip fired once and no negative fired; 1 otherwise.

    Raises:
        RobotError: If the model or a clip cannot be loaded.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--positives", type=Path, required=True)
    parser.add_argument("--negatives", type=Path)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(filename)s:%(lineno)d %(message)s"
    )
    # The API settings are required by the app but unused here.
    settings = RobotSettings(KAIROS_API_URL="unused", KAIROS_DEVICE_TOKEN="unused")
    detector = load_wake_detector(settings)

    positives = sorted(args.positives.glob("*.wav"))
    hit = 0
    for path in positives:
        count = _count_hits(detector, _read(path))
        hit += count >= 1
        print(f"  {'hit ' if count else 'MISS'} {path.name} ({count})")
    print(f"positives: {hit}/{len(positives)} heard")

    false_hits, seconds = 0, 0.0
    for path in sorted(args.negatives.glob("*.wav")) if args.negatives else []:
        audio = _read(path)
        seconds += len(audio) / 16000
        count = _count_hits(detector, audio)
        false_hits += count
        if count:
            print(f"  FALSE {path.name} ({count})")
    if args.negatives:
        print(f"negatives: {false_hits} false hits in {seconds / 60:.1f} min")
    return 0 if hit == len(positives) and false_hits == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
