"""Push-to-talk turn boundaries and barge-in detection (N8).

The client holds a button; the agent takes that as the turn boundary instead of
inferring one from VAD. Explicit boundaries make endpointing deterministic,
which is what lets the decision layer be the thing under test in Phase 2.

Pressing the button while the bot is still speaking is a barge-in: it cancels
the bot's speech and is reported as a friction signal, because an interruption
is a real-time measurement of what the current move cost the user.
"""

import logging
import time
from typing import Protocol

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from kairos.agent.messages import TurnState
from kairos.agent.notify import NullNotifier, TurnStateNotifier
from kairos.agent.prosody import SessionTimingTracker

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0


class TurnEvents(Protocol):
    """What the gate reports about a turn, for whoever logs the tape."""

    async def on_barge_in(self, ms_into_response: float | None) -> None:
        """Report that the user cut the bot off.

        Args:
            ms_into_response: How far into the bot's speech the barge-in came,
                or ``None`` if the start was never marked.

        Raises:
            kairos.repository.RepositoryError: If the signal cannot be written.
        """
        ...

    async def on_first_audio(self, latency_ms: float | None) -> None:
        """Report the speech-end to first-audio latency for a turn.

        Args:
            latency_ms: Measured latency in milliseconds, or ``None``.

        Raises:
            kairos.repository.RepositoryError: If the signal cannot be written.
        """
        ...

    async def on_response_completed(self) -> None:
        """Report that the bot finished a response without being interrupted.

        Raises:
            kairos.repository.RepositoryError: If the signal cannot be written.
        """
        ...


class TurnGate(FrameProcessor):
    """Turns push-to-talk presses into pipecat turn frames.

    Sits directly after the transport input so the frames it synthesizes reach
    the STT service (which finalizes on speech end) and the user aggregator
    (configured with external turn strategies, so these frames are the only
    turn signal it gets).
    """

    def __init__(
        self,
        *,
        timing: SessionTimingTracker,
        events: TurnEvents,
        notifier: TurnStateNotifier | None = None,
        **kwargs,
    ) -> None:
        """Create the gate.

        Args:
            timing: Session timing tracker to mark turn boundaries on.
            events: Sink for barge-in, first-audio, and completion reports.
            notifier: Where turn states are published for the client's UI;
                notifications are dropped when omitted.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If ``events`` does not satisfy :class:`TurnEvents`.
        """
        super().__init__(**kwargs)
        self._timing = timing
        self._events = events
        self._notifier = notifier or NullNotifier()
        self._mic_open = False
        self._bot_speaking = False
        self._bot_started_at: float | None = None
        self._interrupted = False

    @property
    def mic_open(self) -> bool:
        """Whether the user is currently holding the button."""
        return self._mic_open

    @property
    def bot_speaking(self) -> bool:
        """Whether the bot is currently producing audio."""
        return self._bot_speaking

    async def press(self) -> None:
        """Open the user's turn, cancelling the bot's speech if it is talking.

        Raises:
            kairos.repository.RepositoryError: If the barge-in signal cannot be
                written.
        """
        if self._mic_open:
            logger.debug("push-to-talk press ignored: mic already open")
            return
        if self._bot_speaking:
            elapsed_ms = (
                None
                if self._bot_started_at is None
                else (time.monotonic() - self._bot_started_at) * _MS_PER_S
            )
            self._interrupted = True
            # Cancel in-flight TTS and flush the output buffer before the new
            # turn's audio arrives; the frame reaches every processor.
            await self.broadcast_interruption()
            await self._events.on_barge_in(elapsed_ms)
            logger.info("barge-in %.0fms into the bot's response", elapsed_ms or 0.0)
        self._mic_open = True
        self._timing.open_turn()
        await self.push_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self._notifier.notify_state(TurnState.LISTENING)

    async def release(self) -> None:
        """Close the user's turn, which is also the speech-end latency mark.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if not self._mic_open:
            logger.debug("push-to-talk release ignored: mic not open")
            return
        self._mic_open = False
        self._timing.close_turn()
        await self.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self._notifier.notify_state(TurnState.DECIDING)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Track the bot's speaking state and time its first audio.

        Bot speaking frames are pushed upstream as well as downstream by the
        output transport, which is what lets a processor this early in the
        pipeline see them.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.

        Raises:
            kairos.repository.RepositoryError: If a signal write fails.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame) and not self._bot_speaking:
            self._bot_speaking = True
            self._bot_started_at = time.monotonic()
            await self._events.on_first_audio(self._timing.record_first_audio_latency())
            await self._notifier.notify_state(TurnState.SPEAKING)
        elif isinstance(frame, BotStoppedSpeakingFrame) and self._bot_speaking:
            self._bot_speaking = False
            self._timing.note_bot_stopped_speaking()
            if not self._interrupted:
                await self._events.on_response_completed()
            self._interrupted = False
            await self._notifier.notify_state(TurnState.IDLE)

        await self.push_frame(frame, direction)
