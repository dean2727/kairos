"""Push-to-talk turn boundaries and barge-in detection (N8).

The client toggles a talk button (press to open the mic, press again to close
it); the agent takes those edges as the turn boundary instead of inferring one
from VAD. Explicit boundaries make endpointing deterministic, which is what lets
the decision layer be the thing under test in Phase 2.

Pressing the button while the bot is still speaking is a barge-in: it cancels
the bot's speech and is reported as a friction signal, because an interruption
is a real-time measurement of what the current move cost the user.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Protocol

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    SystemFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from kairos.agent.acoustic import AcousticTracker
from kairos.agent.messages import TurnState
from kairos.agent.notify import NullNotifier, TurnStateNotifier
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.settings import AgentSettings, TurnMode, agent_settings

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0


@dataclass
class TurnSettledFrame(SystemFrame):
    """Pushed upstream by the decision layer when a closed turn settles.

    ``has_content`` says whether the turn produced something to answer: true
    means a response is on its way (the client should see "responding"), false
    means nothing was transcribed (the client can return to idle right away).
    """

    has_content: bool


@dataclass
class HoldingSilenceFrame(SystemFrame):
    """Signal that Kairos deliberately chose not to speak."""

    checkpoint: int
    spoken: bool = False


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
        settings: AgentSettings | None = None,
        acoustic: AcousticTracker | None = None,
        **kwargs,
    ) -> None:
        """Create the gate.

        Args:
            timing: Session timing tracker to mark turn boundaries on.
            events: Sink for barge-in, first-audio, and completion reports.
            notifier: Where turn states are published for the client's UI;
                notifications are dropped when omitted.
            settings: Agent settings; loaded from the environment when omitted.
            **kwargs: Forwarded to :class:`FrameProcessor`.

        Raises:
            TypeError: If ``events`` does not satisfy :class:`TurnEvents`.
            kairos.config.ConfigError: If agent settings fail validation.
        """
        super().__init__(**kwargs)
        self._timing = timing
        self._events = events
        self._notifier = notifier or NullNotifier()
        self._settings = settings or agent_settings()
        self._acoustic = acoustic
        self._mic_open = False
        self._bot_speaking = False
        self._bot_started_at: float | None = None
        self._interrupted = False
        self._idle_watch: asyncio.Task | None = None
        self._pending_settled_content: bool | None = None
        self._vad_speaking = False
        self._return_to_holding_after_speech = False

    @property
    def mic_open(self) -> bool:
        """Whether the user's talk toggle currently has the mic open."""
        return self._mic_open

    @property
    def bot_speaking(self) -> bool:
        """Whether the bot is currently producing audio."""
        return self._bot_speaking

    async def _return_to_idle_after(self, timeout_ms: float, reason: str) -> None:
        """Return the client to idle if nothing resolves the turn in time.

        A late answer still overrides this, because bot speech re-notifies on
        arrival.

        Args:
            timeout_ms: How long to wait before giving the turn up.
            reason: What went unanswered, for the log line.

        Raises:
            asyncio.CancelledError: When something does resolve the turn.
        """
        await asyncio.sleep(timeout_ms / _MS_PER_S)
        logger.info("%s; returning the client to idle", reason)
        await self._notifier.notify_state(TurnState.IDLE)

    async def _arm_idle_watchdog(self, timeout_ms: float, reason: str) -> None:
        """Replace the idle watchdog with a fresh deadline.

        Args:
            timeout_ms: How long the new watchdog waits.
            reason: What went unanswered, for the log line.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await self._stop_idle_watchdog()
        self._idle_watch = self.create_task(
            self._return_to_idle_after(timeout_ms, reason), "idle_watchdog"
        )

    async def _stop_idle_watchdog(self) -> None:
        """Cancel the pending idle watchdog, if there is one.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        watch = self._idle_watch
        self._idle_watch = None
        if watch is not None:
            await self.cancel_task(watch)

    async def press(self) -> None:
        """Open the user's turn, cancelling the bot's speech if it is talking.

        Raises:
            kairos.repository.RepositoryError: If the barge-in signal cannot be
                written.
        """
        if self._mic_open:
            logger.debug("push-to-talk press ignored: mic already open")
            return
        await self._stop_idle_watchdog()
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
        if self._acoustic is not None:
            self._acoustic.open_turn()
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
        if self._acoustic is not None:
            self._acoustic.close_turn()
        await self.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self._notifier.notify_state(TurnState.DECIDING)
        # Safety net in case the turn never settles; a settled turn replaces it.
        await self._arm_idle_watchdog(
            self._settings.silent_turn_timeout_ms, "turn closed but never settled"
        )

    async def _on_turn_settled(self, frame: TurnSettledFrame) -> None:
        """Move the client past "deciding" once the decision layer settles.

        A settled turn with content means an answer is being generated, so the
        client is shown "responding" instead of timing out back to idle; a
        settled turn with nothing transcribed goes straight to idle rather than
        waiting out the watchdog. Ignored while the mic is open (the settle
        belongs to a previous turn) or the bot is already speaking.

        Args:
            frame: The settle notification from the decision layer.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await self._stop_idle_watchdog()
        if self._mic_open:
            self._pending_settled_content = frame.has_content
            return
        if self._bot_speaking:
            return
        if frame.has_content:
            await self._notifier.notify_state(TurnState.RESPONDING)
            # The budget plus the cold-start allowance is the longest a first
            # audio may legitimately take; past that the answer is presumed lost.
            await self._arm_idle_watchdog(
                self._settings.first_audio_budget_ms
                + self._settings.first_audio_cold_start_extra_ms,
                "an answer was settled but never became audio",
            )
        else:
            logger.info("turn closed with nothing to answer; returning the client to idle")
            await self._notifier.notify_state(TurnState.IDLE)

    async def cleanup(self) -> None:
        """Release the watchdog before the processor goes away.

        Raises:
            asyncio.CancelledError: If teardown is itself cancelled.
        """
        await self._stop_idle_watchdog()
        await super().cleanup()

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

        if isinstance(frame, TurnSettledFrame):
            await self._on_turn_settled(frame)
            return
        if isinstance(frame, HoldingSilenceFrame):
            await self._stop_idle_watchdog()
            self._return_to_holding_after_speech = frame.spoken
            await self._notifier.notify_state(TurnState.HOLDING)
            return

        if self._settings.turn_mode is TurnMode.SMART_TURN:
            if isinstance(frame, VADUserStartedSpeakingFrame) and not self._vad_speaking:
                self._vad_speaking = True
                if not self._mic_open:
                    self._timing.open_turn()
                    if self._acoustic is not None:
                        self._acoustic.open_turn()
                elif self._acoustic is not None:
                    self._acoustic.resume_turn()
                await self._notifier.notify_state(TurnState.LISTENING)
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self._vad_speaking = False
                if self._acoustic is not None:
                    self._acoustic.pause_turn()
            elif isinstance(frame, UserStartedSpeakingFrame) and not self._mic_open:
                await self._stop_idle_watchdog()
                if self._bot_speaking:
                    elapsed_ms = (
                        None
                        if self._bot_started_at is None
                        else (time.monotonic() - self._bot_started_at) * _MS_PER_S
                    )
                    self._interrupted = True
                    await self._events.on_barge_in(elapsed_ms)
                self._mic_open = True
                await self._notifier.notify_state(TurnState.LISTENING)
            elif isinstance(frame, UserStoppedSpeakingFrame) and self._mic_open:
                self._mic_open = False
                self._timing.close_turn()
                if self._acoustic is not None:
                    self._acoustic.close_turn()
                pending = self._pending_settled_content
                self._pending_settled_content = None
                if pending:
                    await self._notifier.notify_state(TurnState.RESPONDING)
                elif pending is False:
                    await self._notifier.notify_state(TurnState.IDLE)
                else:
                    await self._notifier.notify_state(TurnState.DECIDING)
                    await self._arm_idle_watchdog(
                        self._settings.silent_turn_timeout_ms,
                        "smart turn closed but never settled",
                    )

        if isinstance(frame, BotStartedSpeakingFrame) and not self._bot_speaking:
            await self._stop_idle_watchdog()
            self._bot_speaking = True
            self._bot_started_at = time.monotonic()
            await self._events.on_first_audio(self._timing.record_first_audio_latency())
            await self._notifier.notify_state(TurnState.SPEAKING)
        elif isinstance(frame, BotStoppedSpeakingFrame) and self._bot_speaking:
            self._bot_speaking = False
            self._timing.note_bot_stopped_speaking()
            if self._return_to_holding_after_speech:
                self._return_to_holding_after_speech = False
                await self._notifier.notify_state(TurnState.HOLDING)
                await self.push_frame(frame, direction)
                return
            if not self._interrupted:
                await self._events.on_response_completed()
            self._interrupted = False
            await self._notifier.notify_state(TurnState.IDLE)

        await self.push_frame(frame, direction)
