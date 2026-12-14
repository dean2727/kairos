"""End the person's turn when they sound finished, and open it in open-mic sessions.

In ``auto`` sessions the client only opens turns; this processor closes them.
Silero marks where speech pauses, and at each pause Smart Turn v3 judges from
the sound of the speech whether the thought is complete. A pause that sounds
unfinished keeps the turn open, up to ``SMART_TURN_STOP_S`` of silence.

In ``open_mic`` sessions the client leaves its microphone on and sends no turn
edges, so this processor opens the turn as well, when Silero hears speech.
Between turns the audio is held back from the transcriber; a short pre-roll is
kept so the turn still starts on its first word.
"""

import asyncio
import logging
import time
from collections import deque

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams, VADState
from pipecat.frames.frames import Frame, InputAudioRawFrame, StartFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from kairos.agent.errors import SessionSetupError
from kairos.agent.settings import AgentSettings
from kairos.agent.turn_gate import TurnGate

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0
_BYTES_PER_SAMPLE = 2
# A gap this long between chunks means the mic was off, so what was kept is stale.
_MIC_GAP_S = 1.0


async def load_turn_models(settings: AgentSettings) -> tuple[VADAnalyzer, BaseTurnAnalyzer]:
    """Load the speech detector and the end-of-turn model off the event loop.

    Args:
        settings: Agent settings supplying the pause and silence limits.

    Returns:
        The Silero speech detector and the Smart Turn analyzer.

    Raises:
        SessionSetupError: If either model cannot be loaded (wraps
            ``onnxruntime`` and file errors).
    """

    def load() -> tuple[VADAnalyzer, BaseTurnAnalyzer]:
        vad = SileroVADAnalyzer(params=VADParams(stop_secs=settings.auto_turn_vad_stop_s))
        turn = LocalSmartTurnAnalyzerV3(
            params=SmartTurnParams(
                stop_secs=settings.smart_turn_stop_s,
                max_duration_secs=settings.smart_turn_max_duration_s,
            )
        )
        return vad, turn

    try:
        return await asyncio.to_thread(load)
    except Exception as exc:
        logger.exception("could not load the end-of-turn models")
        raise SessionSetupError(f"end-of-turn models failed to load: {exc}") from exc


class AutoTurnEnder(FrameProcessor):
    """Closes the open turn through the gate once the person sounds finished.

    Placed right after the gate, so it hears the same audio the transcriber
    does. Audio outside an open turn is passed on untouched, unless this
    processor also opens turns: then it is held back until speech starts.
    """

    def __init__(
        self,
        *,
        gate: TurnGate,
        vad: VADAnalyzer,
        turn_analyzer: BaseTurnAnalyzer,
        opens_turns: bool = False,
        preroll_ms: int = 0,
        **kwargs,
    ) -> None:
        """Create the processor.

        Args:
            gate: The session's turn gate; its ``release`` ends the turn and
                its ``press`` opens one.
            vad: Speech detector marking where speech starts and pauses.
            turn_analyzer: End-of-turn model judging each pause.
            opens_turns: Open a turn when speech is heard outside one, for a
                client that leaves its microphone on.
            preroll_ms: How much audio from before speech was detected is sent
                on with a turn this processor opens.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If an analyzer does not implement its interface.
        """
        super().__init__(**kwargs)
        self._gate = gate
        self._vad = vad
        self._turn = turn_analyzer
        self._opens_turns = opens_turns
        self._preroll_s = preroll_ms / _MS_PER_S
        self._preroll: deque[InputAudioRawFrame] = deque()
        self._preroll_held_s = 0.0
        self._last_audio_at = 0.0
        self._in_turn = False
        self._speaking = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Feed turn audio to the models and end the turn when they agree it is over.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._vad.set_sample_rate(frame.audio_in_sample_rate)
            self._turn.set_sample_rate(frame.audio_in_sample_rate)
        elif isinstance(frame, InputAudioRawFrame) and not await self._hear(frame):
            return
        await self.push_frame(frame, direction)

    async def _hear(self, frame: InputAudioRawFrame) -> bool:
        """Take one chunk of microphone audio, inside a turn or outside one.

        Args:
            frame: The chunk.

        Returns:
            Whether the chunk goes on to the transcriber. ``False`` only
            between turns this processor opens, where it is kept as pre-roll.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if self._opens_turns and not self._gate.mic_open:
            return await self._await_speech(frame)
        await self._listen(frame.audio)
        return True

    async def _await_speech(self, frame: InputAudioRawFrame) -> bool:
        """Watch audio outside a turn, and open one when speech starts.

        Args:
            frame: One chunk of microphone audio.

        Returns:
            ``True`` when this chunk opened a turn and belongs to it. ``False``
            when it was kept back as pre-roll.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
            kairos.repository.RepositoryError: If opening the turn cut a reply
                off and the barge-in signal cannot be written.
        """
        self._in_turn = False
        now = time.monotonic()
        if now - self._last_audio_at > _MIC_GAP_S:
            # The mic was muted in between: start clean instead of waiting on a stale "speaking".
            self._drop_preroll()
            self._speaking = False
        self._last_audio_at = now

        state = await self._vad.analyze_audio(frame.audio)
        if state == VADState.QUIET:
            self._speaking = False
        if state != VADState.SPEAKING or self._speaking:
            self._keep_preroll(frame)
            return False

        # Over a reply the turn stays tentative until words are heard, so a cough cuts nothing.
        await self._gate.press(wait_for_words=True)
        logger.info("speech heard on the open mic; opening the turn")
        self._in_turn = True
        self._speaking = True
        self._turn.clear()
        held = list(self._preroll)
        self._drop_preroll()
        for earlier in held:
            self._turn.append_audio(earlier.audio, True)
            await self.push_frame(earlier)
        self._turn.append_audio(frame.audio, True)
        return True

    def _keep_preroll(self, frame: InputAudioRawFrame) -> None:
        """Hold one chunk back, keeping no more than the pre-roll's length.

        Args:
            frame: The chunk to keep.

        Raises:
            ZeroDivisionError: If the frame reports a zero sample rate.
        """
        self._preroll.append(frame)
        self._preroll_held_s += self._seconds(frame)
        while self._preroll and self._preroll_held_s - self._seconds(self._preroll[0]) >= (
            self._preroll_s
        ):
            self._preroll_held_s -= self._seconds(self._preroll.popleft())

    def _drop_preroll(self) -> None:
        """Forget the audio held back so far.

        Raises:
            Exception: Never.
        """
        self._preroll.clear()
        self._preroll_held_s = 0.0

    @staticmethod
    def _seconds(frame: InputAudioRawFrame) -> float:
        """Measure how long one chunk of audio lasts.

        Args:
            frame: The chunk.

        Returns:
            Its duration in seconds.

        Raises:
            ZeroDivisionError: If the frame reports a zero sample rate.
        """
        return len(frame.audio) / (frame.sample_rate * frame.num_channels * _BYTES_PER_SAMPLE)

    async def _listen(self, audio: bytes) -> None:
        """Track one chunk of the open turn's audio.

        Args:
            audio: 16-bit mono PCM at the pipeline's input rate.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if not self._gate.mic_open:
            self._in_turn = False
            return
        if not self._in_turn:
            self._in_turn = True
            self._speaking = False
            self._turn.clear()

        state = await self._vad.analyze_audio(audio)
        paused = False
        if state == VADState.SPEAKING and not self._speaking:
            self._speaking = True
            await self._gate.note_speech()
        elif state == VADState.QUIET and self._speaking:
            self._speaking = False
            paused = True

        if self._turn.append_audio(audio, self._speaking) == EndOfTurnState.COMPLETE:
            await self._end_turn("the silence ran past SMART_TURN_STOP_S")
            return
        if paused:
            verdict, _ = await self._turn.analyze_end_of_turn()
            if verdict == EndOfTurnState.COMPLETE:
                await self._end_turn("they sounded finished")
            else:
                logger.debug("pause sounded unfinished; still listening")

    async def _end_turn(self, reason: str) -> None:
        """Close the turn through the gate, as an ``up`` would.

        Args:
            reason: Why the turn ended, for the log line.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        logger.info("ending the turn: %s", reason)
        self._in_turn = False
        await self._gate.release()

    async def cleanup(self) -> None:
        """Release the models' worker threads.

        Raises:
            asyncio.CancelledError: If teardown is itself cancelled.
        """
        await self._turn.cleanup()
        await self._vad.cleanup()
        await super().cleanup()
