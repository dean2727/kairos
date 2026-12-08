"""Check that Kairos ends a robot turn when the speech sounds finished.

Speaks a question with macOS ``say``, plays it through the end-of-turn
processor at real-time pace, then silence, and reports how long after the
speech ended the turn was closed. Needs macOS (for ``say``) and no network.

    cd api && uv run python scripts/verify_auto_turn.py
    cd api && uv run python scripts/verify_auto_turn.py --text "So I was thinking that"
"""

import argparse
import asyncio
import logging
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from kairos.agent.auto_turn import AutoTurnEnder, load_turn_models
from kairos.agent.settings import agent_settings
from kairos.logging_conf import setup_logging

logger = logging.getLogger(__name__)

_RATE = 16000
_CHUNK_MS = 20
_BYTES_PER_SAMPLE = 2
# Peak level below which a sample counts as silence.
_VOICE_FLOOR = 200


class AutoTurnCheckError(Exception):
    """Raised when the spoken sample cannot be made or the turn never ends."""


class _StubGate:
    """Stands in for the turn gate: an open turn that records when it is closed."""

    def __init__(self) -> None:
        """Open the turn.

        Raises:
            Exception: Never.
        """
        self.mic_open = True
        self.closed_at: float | None = None

    async def release(self) -> None:
        """Close the turn and note when.

        Raises:
            Exception: Never.
        """
        self.mic_open = False
        self.closed_at = time.monotonic()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments to parse; ``sys.argv`` when omitted.

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On a malformed command line.
    """
    parser = argparse.ArgumentParser(description="Time the end of a spoken turn.")
    parser.add_argument("--text", default="What time is my meeting with Sam tomorrow?")
    parser.add_argument("--silence-s", type=float, default=5.0, help="silence after the speech")
    return parser.parse_args(argv)


def _speak(text: str) -> bytes:
    """Render text to 16 kHz mono 16-bit PCM with macOS ``say``.

    Args:
        text: What to say.

    Returns:
        The raw PCM.

    Raises:
        AutoTurnCheckError: If ``say`` is missing or fails.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "turn.wav"
        try:
            subprocess.run(
                ["say", "-o", str(path), f"--data-format=LEI16@{_RATE}", text],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise AutoTurnCheckError(f"could not speak the sample with say: {exc}") from exc
        with wave.open(str(path), "rb") as sample:
            pcm = np.frombuffer(sample.readframes(sample.getnframes()), dtype=np.int16)
    # say pads the end with silence; the clock starts where the voice stops.
    voiced = np.flatnonzero(np.abs(pcm) > _VOICE_FLOOR)
    return pcm[: voiced[-1] + 1].tobytes() if voiced.size else pcm.tobytes()


async def main(argv: Sequence[str] | None = None) -> int:
    """Play speech then silence through the processor and time the turn's end.

    Args:
        argv: Command-line arguments; ``sys.argv`` when omitted.

    Returns:
        Process exit code: 0 when the turn ended, 1 otherwise.

    Raises:
        SystemExit: On a malformed command line.
    """
    setup_logging()
    args = _parse_args(argv)
    settings = agent_settings()
    try:
        speech = await asyncio.to_thread(_speak, args.text)
        vad, turn = await load_turn_models(settings)
    except Exception:
        logger.exception("could not set up the check")
        return 1

    gate = _StubGate()
    ender = AutoTurnEnder(gate=gate, vad=vad, turn_analyzer=turn)
    chunk = _RATE * _CHUNK_MS // 1000 * _BYTES_PER_SAMPLE
    audio = speech + bytes(int(args.silence_s * _RATE) * _BYTES_PER_SAMPLE)
    # Only the frame-handling step is exercised, so the processor is never linked.
    vad.set_sample_rate(_RATE)
    turn.set_sample_rate(_RATE)
    speech_end: float | None = None
    started = time.monotonic()
    for offset in range(0, len(audio), chunk):
        if offset >= len(speech) and speech_end is None:
            speech_end = time.monotonic()
        await ender._listen(audio[offset : offset + chunk])
        if gate.closed_at is not None:
            break
        # Real-time pace, so the models see audio as fast as a person makes it.
        target = started + (offset + chunk) / (_RATE * _BYTES_PER_SAMPLE)
        await asyncio.sleep(max(0.0, target - time.monotonic()))

    if gate.closed_at is None or speech_end is None:
        logger.error(
            "the turn never ended within %.1fs of silence (SMART_TURN_STOP_S=%.1f)",
            args.silence_s,
            settings.smart_turn_stop_s,
        )
        return 1
    logger.info(
        "%r: turn ended %.0fms after the speech (SMART_TURN_STOP_S=%.1f)",
        args.text,
        (gate.closed_at - speech_end) * 1000,
        settings.smart_turn_stop_s,
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
