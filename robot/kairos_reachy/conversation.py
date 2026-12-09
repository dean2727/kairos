"""The turn controller: when Reachy opens a turn, what it shows, when it lets go.

Everything that happens (a wake word, speech starting, Kairos's state, a timer)
arrives as an event on one queue and is handled in order, so no two
transitions ever interleave. The robot only decides when a turn starts; for
these sessions Kairos decides when it ends.

Phases:
    idle: nothing going on; the wake word, or facing Reachy and speaking, opens a turn.
    opening: ``down`` sent (or the room is being joined); waiting for Kairos to listen.
    listening: Kairos's turn is open and the mic is going to the room.
    waiting: Kairos is deciding, generating or speaking.
    tentative: someone is talking over the reply; Kairos cuts it at the first real word.
    followup: just after a reply; speech alone opens a turn.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import Enum

from kairos_reachy.attention import GazeDetector
from kairos_reachy.ears import SAMPLE_RATE, Ears, Heard
from kairos_reachy.errors import KairosApiError, RoomError
from kairos_reachy.kairos_api import ThreadKeeper
from kairos_reachy.posture import Body
from kairos_reachy.room import AgentState, KairosRoom
from kairos_reachy.settings import RobotSettings
from kairos_reachy.speaker import Speaker

logger = logging.getLogger(__name__)

_TICK_S = 1.0
_DRAIN_POLL_S = 0.05
_HOLD_SILENCE = "hold_silence"


class Phase(Enum):
    """Where the conversation is, as the robot sees it."""

    IDLE = "idle"
    OPENING = "opening"
    LISTENING = "listening"
    WAITING = "waiting"
    TENTATIVE = "tentative"
    FOLLOWUP = "followup"


@dataclass(frozen=True)
class AgentLeft:
    """Kairos left the room."""


@dataclass(frozen=True)
class _Connected:
    """A join attempt finished."""

    ok: bool


@dataclass(frozen=True)
class _Timer:
    """A timer went off."""

    name: str
    token: int


@dataclass(frozen=True)
class _Tick:
    """Time to check presence and the room's expiry."""


Event = Heard | AgentState | AgentLeft | _Connected | _Timer | _Tick


class TurnController:
    """Runs the conversation from events on one queue."""

    def __init__(
        self,
        settings: RobotSettings,
        events: asyncio.Queue,
        keeper: ThreadKeeper,
        room: KairosRoom,
        ears: Ears,
        speaker: Speaker,
        body: Body,
        gaze: GazeDetector,
    ) -> None:
        """Wire the controller to the robot's parts.

        Args:
            settings: Robot settings.
            events: The queue every part posts its events to.
            keeper: Opens the one conversation.
            room: The Daily room client.
            ears: The microphone.
            speaker: The speaker.
            body: Head and antennas.
            gaze: Face presence and orientation.

        Raises:
            Exception: Never.
        """
        self._settings = settings
        self._events = events
        self._keeper = keeper
        self._room = room
        self._ears = ears
        self._speaker = speaker
        self._body = body
        self._gaze = gaze
        self._phase = Phase.IDLE
        self._turn_from = 0
        self._closed_at = 0
        self._reply_played = False
        self._speaking = False
        self._speech_at = -1
        self._shown_move: str | None = None
        self._expires_at: float | None = None
        self._connecting: asyncio.Task | None = None
        self._retry_at = 0.0
        self._last_activity: float | None = None
        self._timers: dict[str, tuple[int, asyncio.Task]] = {}
        self._token = 0
        self._background: set[asyncio.Task] = set()

    @property
    def phase(self) -> Phase:
        """The current phase."""
        return self._phase

    async def run(self, stop: asyncio.Event) -> None:
        """Handle events until ``stop`` is set.

        Args:
            stop: Set to end the conversation loop.

        Raises:
            asyncio.CancelledError: If the task is cancelled.
        """
        ticker = asyncio.create_task(self._tick(stop))
        stopping = asyncio.create_task(stop.wait())
        try:
            while not stop.is_set():
                getting = asyncio.create_task(self._events.get())
                done, _ = await asyncio.wait(
                    {getting, stopping}, return_when=asyncio.FIRST_COMPLETED
                )
                if getting not in done:
                    getting.cancel()
                    break
                try:
                    await self._handle(getting.result())
                except (KairosApiError, RoomError):
                    logger.exception("handling an event failed; back to idle")
                    await self._to_idle()
        finally:
            ticker.cancel()
            stopping.cancel()
            for _, task in self._timers.values():
                task.cancel()
            if self._connecting is not None:
                self._connecting.cancel()

    async def _tick(self, stop: asyncio.Event) -> None:
        """Post a tick every second.

        Args:
            stop: Ends the ticks.

        Raises:
            asyncio.CancelledError: When cancelled.
        """
        while not stop.is_set():
            await asyncio.sleep(_TICK_S)
            self._events.put_nowait(_Tick())

    async def _handle(self, event: Event) -> None:
        """Dispatch one event.

        Args:
            event: What happened.

        Raises:
            KairosApiError: If Kairos cannot be reached.
            RoomError: If the room cannot be used.
        """
        if isinstance(event, Heard):
            await self._on_heard(event)
        elif isinstance(event, AgentState):
            await self._on_state(event)
        elif isinstance(event, _Timer):
            current = self._timers.get(event.name)
            if current is not None and current[0] == event.token:
                del self._timers[event.name]
                await self._on_timer(event.name)
        elif isinstance(event, _Connected):
            await self._on_connected(event.ok)
        elif isinstance(event, AgentLeft):
            await self._on_agent_left()
        elif isinstance(event, _Tick):
            await self._on_tick()

    # Timers ----------------------------------------------------------------

    def _arm(self, name: str, seconds: float) -> None:
        """Start (or restart) a named timer.

        Args:
            name: The timer.
            seconds: When it goes off.

        Raises:
            Exception: Never.
        """
        self._disarm(name)
        self._token += 1
        token = self._token

        async def fire() -> None:
            await asyncio.sleep(seconds)
            self._events.put_nowait(_Timer(name, token))

        self._timers[name] = (token, asyncio.create_task(fire()))

    def _arm_drain(self) -> None:
        """Go off once the speaker has been quiet for ``PLAYBACK_DRAIN_S``.

        Raises:
            Exception: Never.
        """
        self._disarm("drain")
        self._token += 1
        token = self._token

        async def wait() -> None:
            # Playback ends on a clock, not an event: poll it.
            while self._speaker.idle_for() < self._settings.playback_drain_s:  # noqa: ASYNC110
                await asyncio.sleep(_DRAIN_POLL_S)
            self._events.put_nowait(_Timer("drain", token))

        self._timers["drain"] = (token, asyncio.create_task(wait()))

    def _disarm(self, *names: str) -> None:
        """Cancel named timers.

        Args:
            names: The timers.

        Raises:
            Exception: Never.
        """
        for name in names:
            current = self._timers.pop(name, None)
            if current is not None:
                current[1].cancel()

    def _background_task(self, coroutine: object, what: str) -> None:
        """Run a coroutine without waiting for it, logging its failure.

        Args:
            coroutine: The coroutine.
            what: What it does, for the log.

        Raises:
            Exception: Never.
        """

        async def guarded() -> None:
            try:
                await coroutine
            except Exception:
                logger.exception("%s failed", what)

        task = asyncio.create_task(guarded())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # Connection ------------------------------------------------------------

    def _present(self) -> bool:
        """Whether someone has been at the desk recently (seen, or talking to Reachy).

        Returns:
            Whether to stay in the room.

        Raises:
            Exception: Never.
        """
        window = self._settings.presence_timeout_min * 60
        now = time.monotonic()
        moments = (self._gaze.last_seen(), self._last_activity)
        return any(moment is not None and now - moment < window for moment in moments)

    def _connect(self) -> None:
        """Join the room in the background, unless already joining.

        Raises:
            Exception: Never; the result arrives as an event.
        """
        if self._connecting is not None and not self._connecting.done():
            return
        self._connecting = asyncio.create_task(self._join())

    async def _join(self) -> None:
        """Open the conversation, join its room, and report back.

        Raises:
            asyncio.CancelledError: If shutting down.
        """
        ok = False
        try:
            info = await self._keeper.open()
            await self._room.join(
                info.room_url,
                info.token,
                self._settings.agent_join_timeout_s,
                self._settings.mic_warmup_s,
            )
            self._expires_at = float(info.expires_at)
            ok = True
        except (KairosApiError, RoomError):
            logger.exception("could not join Kairos; will try again")
            self._retry_at = time.monotonic() + self._settings.reconnect_backoff_s
            await self._room.leave()
        self._events.put_nowait(_Connected(ok))

    async def _on_connected(self, ok: bool) -> None:
        """Carry on with a turn that was waiting for the room.

        Args:
            ok: Whether the room was joined.

        Raises:
            RoomError: If ``down`` cannot be sent.
        """
        self._connecting = None
        if self._phase is not Phase.OPENING:
            return
        if ok:
            await self._send_down()
        else:
            await self._to_idle()

    async def _on_agent_left(self) -> None:
        """Kairos left: leave too, and rejoin later on presence.

        Raises:
            RoomError: Never; leaving logs its own failure.
        """
        if not self._room.joined:
            return
        logger.warning("Kairos left the room; leaving it too")
        await self._room.leave()
        self._expires_at = None
        await asyncio.to_thread(self._speaker.flush)
        await self._to_idle()

    async def _on_tick(self) -> None:
        """Join when someone arrives, leave when they have gone, rejoin before expiry.

        Raises:
            RoomError: Never; leaving logs its own failure.
        """
        joining = self._connecting is not None and not self._connecting.done()
        if self._phase is not Phase.IDLE or joining:
            return
        present = self._present()
        if not self._room.joined:
            if present and time.monotonic() >= self._retry_at:
                logger.info("someone is at the desk; joining Kairos ahead of time")
                self._connect()
            return
        if not present:
            logger.info(
                "nobody at the desk for %.0f min; leaving the room",
                self._settings.presence_timeout_min,
            )
            await self._room.leave()
            self._expires_at = None
            return
        if (
            self._expires_at is not None
            and self._expires_at - time.time() < self._settings.rejoin_before_expiry_s
        ):
            logger.info("the room expires soon; rejoining the same conversation")
            await self._room.leave()
            self._expires_at = None
            self._connect()

    # Turns -----------------------------------------------------------------

    def _samples(self, ms: int) -> int:
        """Convert milliseconds of audio to samples.

        Args:
            ms: Milliseconds.

        Returns:
            Samples at 16 kHz.

        Raises:
            Exception: Never.
        """
        return ms * SAMPLE_RATE // 1000

    async def _begin(self, from_sample: int, why: str) -> None:
        """Open a turn whose audio starts at ``from_sample``.

        Args:
            from_sample: Where in the captured audio the turn begins.
            why: What opened it, for the log.

        Raises:
            RoomError: If ``down`` cannot be sent.
        """
        logger.info("opening a turn (%s)", why)
        self._disarm("followup", "drain")
        self._phase = Phase.OPENING
        self._turn_from = from_sample
        self._last_activity = time.monotonic()
        self._body.listening()
        if self._room.joined:
            await self._send_down()
        else:
            self._connect()

    async def _send_down(self) -> None:
        """Ask Kairos to open the turn, and wait (by timer) for it to listen.

        Raises:
            RoomError: If the message cannot be sent.
        """
        await self._room.send_turn("down")
        self._arm("ack", self._settings.listen_ack_timeout_s)

    async def _listen(self, from_sample: int, *, expect_speech: bool) -> None:
        """Kairos is listening: send the mic from ``from_sample`` on.

        Args:
            from_sample: Where in the captured audio to start.
            expect_speech: Close the turn if nobody speaks soon.

        Raises:
            RoomError: If the mic cannot be switched on.
        """
        self._disarm("ack", "followup", "drain")
        self._phase = Phase.LISTENING
        await self._room.set_mic(True)
        self._ears.forward(self._room.send_audio, from_sample)
        # Speech already in the buffered audio counts: it can end before the room is ready.
        if expect_speech and not self._speaking and self._speech_at < from_sample:
            self._arm("no_speech", self._settings.no_speech_timeout_s)
        self._arm("max_turn", self._settings.max_turn_s)

    async def _stop_sending(self) -> None:
        """Stop sending the mic to the room.

        Raises:
            RoomError: If the mic cannot be switched off.
        """
        self._ears.hold()
        self._disarm("ack", "no_speech", "max_turn")
        await self._room.set_mic(False)

    async def _to_idle(self) -> None:
        """Drop whatever was going on and rest.

        Raises:
            Exception: Never; a failed mic switch is logged.
        """
        try:
            await self._stop_sending()
        except RoomError:
            logger.exception("switching the mic off failed")
        self._disarm("followup", "drain")
        self._speaker.duck(False)
        self._phase = Phase.IDLE
        self._shown_move = None
        self._body.idle()

    async def _cut_in(self, heard: Heard) -> None:
        """The wake word over a reply: stop it now and open a turn.

        Args:
            heard: The wake word.

        Raises:
            RoomError: If the turn messages cannot be sent.
        """
        await asyncio.to_thread(self._speaker.flush)
        if self._phase is Phase.TENTATIVE:
            # Kairos already has a turn open over the reply; close it so ``down`` cuts.
            await self._stop_sending()
            await self._room.send_turn("up")
        await self._begin(
            heard.sample - self._samples(self._settings.wake_preroll_ms), "wake word over the reply"
        )

    async def _talk_over(self, heard: Heard) -> None:
        """Speech over a reply: duck it and let Kairos decide whether it was words.

        Args:
            heard: The start of speech.

        Raises:
            RoomError: If the turn cannot be opened.
        """
        logger.info("speech over the reply; ducking it until Kairos hears words")
        self._disarm("drain")
        self._speaker.duck(True)
        self._phase = Phase.TENTATIVE
        await self._room.send_turn("down", wait_for_words=True)
        await self._room.set_mic(True)
        self._ears.forward(
            self._room.send_audio, heard.sample - self._samples(self._settings.speech_preroll_ms)
        )
        self._arm("max_turn", self._settings.max_turn_s)

    async def _drop_tentative(self) -> None:
        """Kairos heard no words over the reply: it carries on at full volume.

        Raises:
            RoomError: If the mic cannot be switched off.
        """
        logger.info("no words over the reply; it carries on")
        await self._stop_sending()
        self._speaker.duck(False)
        self._phase = Phase.WAITING

    async def _on_heard(self, heard: Heard) -> None:
        """React to the wake word or to speech.

        Args:
            heard: What the ears noticed.

        Raises:
            RoomError: If a turn cannot be opened.
        """
        phase = self._phase
        if heard.kind in ("speech_started", "speech_ended"):
            self._speaking = heard.kind == "speech_started"
            self._speech_at = heard.sample
        if heard.kind == "wake":
            self._last_activity = time.monotonic()
            if phase in (Phase.IDLE, Phase.FOLLOWUP):
                await self._begin(
                    heard.sample - self._samples(self._settings.wake_preroll_ms), "wake word"
                )
            elif phase in (Phase.WAITING, Phase.TENTATIVE) and self._room.joined:
                await self._cut_in(heard)
            return
        if heard.kind != "speech_started":
            return
        start = heard.sample - self._samples(self._settings.speech_preroll_ms)
        if phase is Phase.IDLE:
            facing_ms = self._gaze.facing_for() * 1000
            if facing_ms >= self._settings.gaze_hold_ms:
                await self._begin(start, f"facing Reachy for {facing_ms:.0f} ms and speaking")
        elif phase is Phase.FOLLOWUP:
            await self._begin(start, "speech in the follow-up window")
        elif phase is Phase.LISTENING:
            self._disarm("no_speech")
        elif phase is Phase.WAITING and self._settings.interrupt_by_voice and self._room.joined:
            await self._talk_over(heard)

    async def _on_state(self, message: AgentState) -> None:
        """Follow Kairos's turn state.

        Args:
            message: The state, and the move when Kairos sent one.

        Raises:
            RoomError: If the mic cannot be switched.
        """
        state, phase = message.state, self._phase
        logger.debug("kairos: %s (move %s) in phase %s", state, message.move, phase.value)
        if state == "listening":
            if phase is Phase.OPENING:
                await self._listen(self._turn_from, expect_speech=True)
            elif phase is Phase.TENTATIVE:
                # Words over the reply: Kairos cut it, so drop what is still queued here.
                logger.info("Kairos heard words over the reply; it stopped")
                await asyncio.to_thread(self._speaker.flush)
                self._phase = Phase.LISTENING
            elif phase is not Phase.LISTENING:
                # A held silence reopens the turn it closed: send what was said since.
                held = message.move == _HOLD_SILENCE
                await self._listen(
                    self._closed_at if held else self._ears.captured, expect_speech=False
                )
                if held:
                    self._body.move(_HOLD_SILENCE)
            return
        if state == "deciding":
            if phase in (Phase.LISTENING, Phase.TENTATIVE, Phase.OPENING):
                await self._stop_sending()
                self._closed_at = self._ears.captured
                self._phase = Phase.WAITING
                self._reply_played = False
                self._shown_move = None
                self._speaker.duck(False)
                self._body.move(None)
            return
        if phase is Phase.TENTATIVE:
            await self._drop_tentative()
            phase = self._phase
        if phase is not Phase.WAITING:
            return
        if state in ("responding", "speaking"):
            self._speaker.accept()
            if message.move is not None and message.move != self._shown_move:
                self._shown_move = message.move
                self._body.move(message.move)
            if state == "speaking" and not self._reply_played:
                self._reply_played = True
                self._background_task(self._keeper.mark_established(), "saving the conversation")
        elif state == "idle":
            self._arm_drain()

    async def _on_timer(self, name: str) -> None:
        """React to a timer.

        Args:
            name: Which timer.

        Raises:
            RoomError: If ``up`` cannot be sent.
        """
        phase = self._phase
        if name == "ack" and phase is Phase.OPENING:
            logger.warning(
                "Kairos did not open the turn within %.0fs", self._settings.listen_ack_timeout_s
            )
            await self._to_idle()
        elif name == "no_speech" and phase is Phase.LISTENING:
            logger.info("nobody spoke; closing the turn")
            await self._room.send_turn("up")
        elif name == "max_turn" and phase in (Phase.LISTENING, Phase.TENTATIVE):
            logger.warning("turn ran past %.0fs; closing it", self._settings.max_turn_s)
            await self._room.send_turn("up")
        elif name == "drain" and phase is Phase.WAITING:
            if self._reply_played:
                self._phase = Phase.FOLLOWUP
                self._body.listening()
                self._arm("followup", self._settings.followup_window_s)
            else:
                await self._to_idle()
        elif name == "followup" and phase is Phase.FOLLOWUP:
            await self._to_idle()
