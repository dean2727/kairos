"""End the person's turn when they sound finished (robot sessions).

In ``auto`` sessions the client only opens turns; this processor closes them.
Silero marks where speech pauses, and at each pause Smart Turn v3 judges from
the sound of the speech whether the thought is complete. A pause that sounds
unfinished keeps the turn open, up to ``SMART_TURN_STOP_S`` of silence.
"""

import asyncio
import logging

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
    does. Audio outside an open turn is passed on untouched.
    """

    def __init__(
        self, *, gate: TurnGate, vad: VADAnalyzer, turn_analyzer: BaseTurnAnalyzer, **kwargs
    ) -> None:
        """Create the processor.

        Args:
            gate: The session's turn gate; its ``release`` ends the turn.
            vad: Speech detector marking where speech pauses.
            turn_analyzer: End-of-turn model judging each pause.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If an analyzer does not implement its interface.
        """
        super().__init__(**kwargs)
        self._gate = gate
        self._vad = vad
        self._turn = turn_analyzer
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
        elif isinstance(frame, InputAudioRawFrame):
            await self._listen(frame.audio)
        await self.push_frame(frame, direction)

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
