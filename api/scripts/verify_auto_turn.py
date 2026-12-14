"""Check that Kairos ends a turn when the speech sounds finished, and can open one.

Speaks a question with macOS ``say``, plays it through the end-of-turn
processor at real-time pace, then silence, and reports how long after the
speech ended the turn was closed. With ``--open-mic`` the turn starts closed
and silence comes first, as on a hands-free web page: the check is then that
speech opens the turn, that nothing reached the transcriber before it, and
that the audio sent on starts before the first word. Needs macOS (for ``say``)
and no network.

    cd api && uv run python scripts/verify_auto_turn.py
    cd api && uv run python scripts/verify_auto_turn.py --text "So I was thinking that"
    cd api && uv run python scripts/verify_auto_turn.py --open-mic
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
from pipecat.frames.frames import InputAudioRawFrame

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
    """Stands in for the turn gate: records when the turn is opened and closed."""

    def __init__(self, *, mic_open: bool) -> None:
        """Start with the turn open or closed.

        Args:
            mic_open: Whether a turn is already open (the robot opened it).

        Raises:
            Exception: Never.
        """
        self.mic_open = mic_open
        self.opened_at: float | None = None
        self.closed_at: float | None = None

    async def press(self, *, wait_for_words: bool = False) -> None:
        """Open the turn and note when.

        Args:
            wait_for_words: Unused; present to match the gate.

        Raises:
            Exception: Never.
        """
        self.mic_open = True
        self.opened_at = time.monotonic()

    async def note_speech(self) -> None:
        """Accept the notice that speech started.

        Raises:
            Exception: Never.
        """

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
    parser.add_argument(
        "--open-mic",
        action="store_true",
        help="start with no turn open and silence first, so speech has to open the turn",
    )
    parser.add_argument("--lead-s", type=float, default=1.5, help="silence before the speech")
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

    gate = _StubGate(mic_open=not args.open_mic)
    ender = AutoTurnEnder(
        gate=gate,
        vad=vad,
        turn_analyzer=turn,
        opens_turns=args.open_mic,
        preroll_ms=settings.open_mic_preroll_ms,
    )
    chunk = _RATE * _CHUNK_MS // 1000 * _BYTES_PER_SAMPLE
    lead = bytes(int(args.lead_s * _RATE) * _BYTES_PER_SAMPLE) if args.open_mic else b""
    audio = lead + speech + bytes(int(args.silence_s * _RATE) * _BYTES_PER_SAMPLE)
    # Only the frame-handling step is exercised, so the processor is never linked.
    vad.set_sample_rate(_RATE)
    turn.set_sample_rate(_RATE)
    # Pre-roll is pushed by the processor itself; unlinked, it is counted here instead.
    sent_early: list[InputAudioRawFrame] = []

    async def keep(frame: InputAudioRawFrame, *_: object) -> None:
        sent_early.append(frame)

    ender.push_frame = keep
    before_turn = 0
    first_sent_s: float | None = None
    speech_start: float | None = None
    speech_end: float | None = None
    started = time.monotonic()
    for offset in range(0, len(audio), chunk):
        if offset >= len(lead) and speech_start is None:
            speech_start = time.monotonic()
        if offset >= len(lead) + len(speech) and speech_end is None:
            speech_end = time.monotonic()
        frame = InputAudioRawFrame(
            audio=audio[offset : offset + chunk], sample_rate=_RATE, num_channels=1
        )
        was_open = gate.mic_open
        if await ender._hear(frame):
            before_turn += int(not was_open and gate.opened_at is None)
            if first_sent_s is None:
                held_s = sum(len(early.audio) for early in sent_early) / (_RATE * _BYTES_PER_SAMPLE)
                first_sent_s = offset / (_RATE * _BYTES_PER_SAMPLE) - held_s
        if gate.closed_at is not None:
            break
        # Real-time pace, so the models see audio as fast as a person makes it.
        target = started + (offset + chunk) / (_RATE * _BYTES_PER_SAMPLE)
        await asyncio.sleep(max(0.0, target - time.monotonic()))

    if args.open_mic and not _opened_well(gate, args.lead_s, speech_start, first_sent_s):
        return 1
    if before_turn:
        logger.error("%d chunks reached the transcriber before any turn was open", before_turn)
        return 1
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


def _opened_well(
    gate: _StubGate, lead_s: float, speech_start: float | None, first_sent_s: float | None
) -> bool:
    """Judge whether speech on an open mic opened the turn without losing its start.

    Args:
        gate: The stub gate, holding when the turn was opened.
        lead_s: How much silence came before the speech.
        speech_start: When the speech began playing.
        first_sent_s: Position in the audio of the first chunk sent on.

    Returns:
        ``True`` when the turn opened and the audio sent on starts at or
        before the first word.

    Raises:
        Exception: Never.
    """
    if gate.opened_at is None or speech_start is None or first_sent_s is None:
        logger.error("speech never opened the turn")
        return False
    logger.info(
        "turn opened %.0fms after the speech began; audio sent on from %.0fms before it",
        (gate.opened_at - speech_start) * 1000,
        (lead_s - first_sent_s) * 1000,
    )
    if first_sent_s > lead_s:
        logger.error("the first %.0fms of speech was not sent on", (first_sent_s - lead_s) * 1000)
        return False
    return True


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
