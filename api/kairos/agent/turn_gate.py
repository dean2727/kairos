"""Push-to-talk turn boundaries and barge-in detection (N8).

The client toggles a talk button (press to open the mic, press again to close
it); the agent takes those edges as the turn boundary instead of inferring one
from VAD. Explicit boundaries make endpointing deterministic, which is what lets
the decision layer be the thing under test in Phase 2.

Pressing the button while the bot is still speaking is a barge-in: it cancels
the bot's speech and is reported as a friction signal, because an interruption
is a real-time measurement of what the current move cost the user. A press
while the reply is still being prepared cancels that reply too.

A client that opens turns on any speech-like sound (the desk robot) can ask
for a tentative turn instead: the reply carries on until words are heard, and
a turn that closes with none (a cough) leaves it untouched. Such a client is
told "listening" only once its turn is real; any other state means the turn
was dropped and the reply carries on.
"""

import asyncio
import logging
import time
from collections.abc import Callable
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

from kairos.agent.messages import TurnState
from kairos.agent.notify import NullNotifier, TurnStateNotifier
from kairos.agent.prosody import SessionTimingTracker
from kairos.agent.settings import AgentSettings, agent_settings
from kairos.agent.text_similarity import normalize_words
from kairos.models import HOLD_SILENCE

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0


@dataclass
class TurnSettledFrame(SystemFrame):
    """Pushed upstream by the decision layer when a closed turn settles.

    ``has_content`` says whether the turn produced something to answer: true
    means a response is on its way (the client should see "responding"), false
    means nothing was transcribed (the client can return to idle right away).
    ``move`` names the arm chosen for the reply, when one was.
    """

    has_content: bool
    move: str | None = None


@dataclass
class HoldSilenceFrame(SystemFrame):
    """Pushed upstream by the decision layer when it chose to hold silence.

    The gate reopens the turn, so whatever the person says next joins what
    they already said, and answers anyway if they stay quiet too long.
    """


@dataclass
class TentativeTurnFrame(SystemFrame):
    """Pushed by the gate around a turn opened over a reply it has not cut off.

    ``opened`` true comes just before the turn's start frames; false comes
    just before its stop frames when it closed with no words heard, so the
    decision layer drops what it held for it.
    """

    opened: bool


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
        reply_pending: Callable[[], bool] | None = None,
        reply_text: Callable[[], str] | None = None,
        **kwargs,
    ) -> None:
        """Create the gate.

        Args:
            timing: Session timing tracker to mark turn boundaries on.
            events: Sink for barge-in, first-audio, and completion reports.
            notifier: Where turn states are published for the client's UI;
                notifications are dropped when omitted.
            settings: Agent settings; loaded from the environment when omitted.
            reply_pending: Says whether more of the reply is still coming when
                speech stops (a lookup was acknowledged and not yet answered).
                Omitted, speech stopping always ends the reply.
            reply_text: What the current reply says so far. Words heard over
                a reply that all appear in it are taken as its own echo.
                Omitted, every word counts as the person's.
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
        self._reply_pending = reply_pending
        self._reply_text = reply_text
        self._mic_open = False
        self._bot_speaking = False
        self._bot_started_at: float | None = None
        self._interrupted = False
        self._idle_watch: asyncio.Task | None = None
        # From a closed turn until its reply ends or is given up.
        self._reply_in_flight = False
        self._tentative = False
        self._settling_tentative = False
        self._move: str | None = None
        self._hold_timer: asyncio.Task | None = None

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
        self._reply_in_flight = False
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

    async def _stop_hold_timer(self) -> None:
        """Cancel the wait on a held silence, if one is running.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        timer = self._hold_timer
        self._hold_timer = None
        if timer is not None:
            await self.cancel_task(timer)

    async def _answer_after_hold(self) -> None:
        """Close a held turn once the person has stayed quiet for the whole hold.

        Raises:
            asyncio.CancelledError: When they speak, or the turn closes, first.
        """
        await asyncio.sleep(self._settings.hold_silence_max_s)
        self._hold_timer = None
        logger.info(
            "held silence for %.1fs with nothing more said; answering",
            self._settings.hold_silence_max_s,
        )
        await self.release()

    async def _on_hold(self) -> None:
        """Reopen the turn Kairos just chose to stay quiet on.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        await self._stop_idle_watchdog()
        self._reply_in_flight = False
        if self._mic_open:
            return
        self._mic_open = True
        self._timing.open_turn()
        await self.push_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self._notifier.notify_state(TurnState.LISTENING, HOLD_SILENCE)
        self._hold_timer = self.create_task(self._answer_after_hold(), "hold_silence")

    async def note_speech(self) -> None:
        """Hear that the person started speaking again during a held silence.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if self._hold_timer is not None:
            logger.info("the person went on during the held silence")
            await self._stop_hold_timer()

    async def press(self, *, wait_for_words: bool = False) -> None:
        """Open the user's turn, cancelling the reply if one is on its way.

        Args:
            wait_for_words: Over a reply, open the turn tentatively: the reply
                carries on until :meth:`hear_words` confirms the person spoke.

        Raises:
            kairos.repository.RepositoryError: If the barge-in signal cannot be
                written.
        """
        if self._mic_open:
            logger.debug("push-to-talk press ignored: mic already open")
            return
        replying = self._bot_speaking or self._reply_in_flight
        self._tentative = replying and wait_for_words
        if self._tentative:
            await self.push_frame(TentativeTurnFrame(opened=True), FrameDirection.DOWNSTREAM)
            logger.info("turn opened over the reply; it carries on until words are heard")
        elif replying:
            await self._cut_reply()
        else:
            await self._stop_idle_watchdog()
        self._mic_open = True
        self._timing.open_turn()
        await self.push_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        if not self._tentative:
            await self._notifier.notify_state(TurnState.LISTENING)

    async def _cut_reply(self) -> None:
        """Cancel the reply in progress, whether it is speaking or still coming.

        Raises:
            kairos.repository.RepositoryError: If the barge-in signal cannot be
                written.
        """
        await self._stop_idle_watchdog()
        self._reply_in_flight = False
        # Cancel in-flight generation and TTS and flush the output buffer
        # before the new turn's audio arrives; the frame reaches every processor.
        await self.broadcast_interruption()
        if not self._bot_speaking:
            logger.info("cancelled a reply that had not started speaking")
            return
        elapsed_ms = (
            None
            if self._bot_started_at is None
            else (time.monotonic() - self._bot_started_at) * _MS_PER_S
        )
        self._interrupted = True
        await self._events.on_barge_in(elapsed_ms)
        logger.info("barge-in %.0fms into the bot's response", elapsed_ms or 0.0)

    def _is_echo(self, words: list[str]) -> bool:
        """Say whether heard words are only the reply coming back through the mic.

        Args:
            words: Normalized words heard.

        Returns:
            ``True`` when every word appears in the reply so far.

        Raises:
            TypeError: If the reply text callback returns a non-string.
        """
        if self._reply_text is None:
            return False
        spoken = set(normalize_words(self._reply_text()))
        return all(word in spoken for word in words)

    async def hear_words(self, text: str) -> bool:
        """Confirm a tentative turn once the person is heard saying something.

        Args:
            text: A transcript of the open turn so far (interim or final).

        Returns:
            ``True`` when the turn is a real one: never tentative, or now
            confirmed (the reply has been cut off). ``False`` while only
            silence or the reply's own echo has been heard.

        Raises:
            kairos.repository.RepositoryError: If the barge-in signal cannot be
                written.
        """
        if not self._tentative:
            return True
        words = normalize_words(text)
        if not words:
            return False
        if self._is_echo(words):
            logger.debug("heard only the reply's own words over it; not cutting it off")
            return False
        self._tentative = False
        logger.info("words heard over the reply; cutting it off")
        await self._cut_reply()
        await self._notifier.notify_state(TurnState.LISTENING)
        return True

    async def release(self) -> None:
        """Close the user's turn, which is also the speech-end latency mark.

        Raises:
            asyncio.CancelledError: If the pipeline is shutting down.
        """
        if not self._mic_open:
            logger.debug("push-to-talk release ignored: mic not open")
            return
        if self._hold_timer is not None and self._hold_timer is not asyncio.current_task():
            await self._stop_hold_timer()
        self._mic_open = False
        self._timing.close_turn()
        if self._tentative:
            # Nothing was said over the reply (a cough, a laugh): it carries on.
            self._tentative = False
            self._settling_tentative = True
            await self.push_frame(TentativeTurnFrame(opened=False), FrameDirection.DOWNSTREAM)
            await self.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            await self.push_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            logger.info("turn over the reply closed with no words; the reply carries on")
            await self._notifier.notify_state(self._reply_state(), self._reply_move())
            return
        self._reply_in_flight = True
        await self.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self._notifier.notify_state(TurnState.DECIDING)
        # Safety net in case the turn never settles; a settled turn replaces it.
        await self._arm_idle_watchdog(
            self._settings.silent_turn_timeout_ms, "turn closed but never settled"
        )

    def _reply_state(self) -> TurnState:
        """Name what the reply is doing, for a client whose turn just closed.

        Returns:
            Speaking, responding, or idle.

        Raises:
            Exception: Never.
        """
        if self._bot_speaking:
            return TurnState.SPEAKING
        return TurnState.RESPONDING if self._reply_in_flight else TurnState.IDLE

    def _reply_move(self) -> str | None:
        """Name the move of the reply still under way, if there is one.

        Returns:
            The arm name, or ``None`` when no reply is under way.

        Raises:
            Exception: Never.
        """
        return self._move if self._bot_speaking or self._reply_in_flight else None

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
        quiet_tentative = self._settling_tentative and not frame.has_content
        self._settling_tentative = False
        if quiet_tentative:
            # The reply this turn opened over is still the one on its way.
            return
        await self._stop_idle_watchdog()
        if self._mic_open:
            return
        self._reply_in_flight = frame.has_content
        self._move = frame.move
        if self._bot_speaking:
            return
        if frame.has_content:
            await self._notifier.notify_state(TurnState.RESPONDING, self._move)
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
        """Release the watchdog and hold timer before the processor goes away.

        Raises:
            asyncio.CancelledError: If teardown is itself cancelled.
        """
        await self._stop_idle_watchdog()
        await self._stop_hold_timer()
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
        if isinstance(frame, HoldSilenceFrame):
            await self._on_hold()
            return

        if isinstance(frame, BotStartedSpeakingFrame) and not self._bot_speaking:
            await self._stop_idle_watchdog()
            self._bot_speaking = True
            self._bot_started_at = time.monotonic()
            await self._events.on_first_audio(self._timing.record_first_audio_latency())
            if not self._tentative:
                await self._notifier.notify_state(TurnState.SPEAKING, self._move)
        elif isinstance(frame, BotStoppedSpeakingFrame) and self._bot_speaking:
            self._bot_speaking = False
            self._timing.note_bot_stopped_speaking()
            more_coming = self._reply_pending is not None and self._reply_pending()
            if not self._interrupted and not more_coming:
                await self._events.on_response_completed()
            self._interrupted = False
            self._reply_in_flight = more_coming
            if self._tentative:
                # A reply that ended while they spoke makes what they say the next turn.
                self._tentative = more_coming
                if not more_coming:
                    await self._notifier.notify_state(TurnState.LISTENING)
            elif more_coming and not self._mic_open:
                # Only the acknowledgment ended; the looked-up answer is still on its way.
                await self._notifier.notify_state(TurnState.RESPONDING)
                await self._arm_idle_watchdog(
                    self._settings.tool_quick_timeout_s * _MS_PER_S
                    + self._settings.first_audio_budget_ms,
                    "a lookup was acknowledged but never answered",
                )
            else:
                self._move = None
                await self._notifier.notify_state(TurnState.IDLE)

        await self.push_frame(frame, direction)
