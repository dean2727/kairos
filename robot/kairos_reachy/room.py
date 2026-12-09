"""The Daily room the robot and Kairos talk in.

The robot joins as an ordinary participant with a virtual microphone (fed from
Reachy's mic array, only during a turn) and a virtual speaker (read on its own
thread and played through Reachy's speaker). Turn messages ride Daily app
messages, exactly as the web page's do.
"""

import asyncio
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from daily import CallClient, Daily, EventHandler

from kairos_reachy.errors import RoomError

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_MIC_DEVICE = "kairos-reachy-mic"
_SPEAKER_DEVICE = "kairos-reachy-speaker"
# One read of the speaker: 20 ms at 16 kHz mono.
_SPEAKER_FRAMES = SAMPLE_RATE // 50

_daily_ready = threading.Lock()
_daily_initialized = False


def _init_daily() -> None:
    """Initialize the Daily library once per process.

    Raises:
        RoomError: If the native library fails to initialize.
    """
    global _daily_initialized
    with _daily_ready:
        if _daily_initialized:
            return
        try:
            Daily.init()
        except Exception as exc:
            logger.exception("Daily failed to initialize")
            raise RoomError(f"Daily failed to initialize: {exc}") from exc
        _daily_initialized = True


@dataclass(frozen=True)
class AgentState:
    """One ``kairos.state`` message.

    Attributes:
        state: ``idle``, ``listening``, ``deciding``, ``responding`` or ``speaking``.
        move: The move chosen for the reply, when Kairos sent one.
    """

    state: str
    move: str | None


class _Events(EventHandler):
    """Hands Daily's callbacks (on its own threads) to the event loop."""

    def __init__(self, room: "KairosRoom", call: int) -> None:
        """Bind the handler to its room and to one call in it.

        Args:
            room: The room to report to.
            call: Which join this handler belongs to; a later join ignores it.

        Raises:
            Exception: Never.
        """
        super().__init__()
        self._room = room
        self._call = call

    def on_app_message(self, message: Any, sender: str) -> None:
        """Pass on a Kairos state message.

        Args:
            message: The decoded message.
            sender: Daily participant id of the sender.

        Raises:
            Exception: Never; unrecognized messages are ignored.
        """
        if not isinstance(message, Mapping) or message.get("type") != "kairos.state":
            return
        state = message.get("state")
        move = message.get("move")
        if isinstance(state, str):
            self._room._deliver_state(
                self._call, AgentState(state, move if isinstance(move, str) else None)
            )

    def on_participant_joined(self, participant: Mapping[str, Any]) -> None:
        """Note that Kairos joined.

        Args:
            participant: Daily participant record.

        Raises:
            Exception: Never.
        """
        self._room._deliver_presence(self._call, joined=True)

    def on_participant_left(self, participant: Mapping[str, Any], reason: str) -> None:
        """Note that Kairos left.

        Args:
            participant: Daily participant record.
            reason: Why it left.

        Raises:
            Exception: Never.
        """
        logger.info("Kairos left the room (%s)", reason)
        self._room._deliver_presence(self._call, joined=False)

    def on_error(self, message: str) -> None:
        """Log a Daily error.

        Args:
            message: Daily's description.

        Raises:
            Exception: Never.
        """
        logger.error("Daily error: %s", message)


class KairosRoom:
    """One joined Daily room: mic in, speaker out, turn messages both ways."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        on_state: Callable[[AgentState], None],
        on_agent_left: Callable[[], None],
        play: Callable[[np.ndarray], None],
        silence_dbfs: float,
    ) -> None:
        """Prepare the devices; nothing is joined yet.

        Args:
            loop: The event loop callbacks are delivered on.
            on_state: Called on the loop with each Kairos state.
            on_agent_left: Called on the loop when Kairos leaves the room.
            play: Called on the speaker thread with each chunk of Kairos's
                voice (float32 mono, 16 kHz). Silence is not passed on.
            silence_dbfs: Chunks whose peak is below this are silence.

        Raises:
            RoomError: If Daily cannot be initialized.
        """
        _init_daily()
        self._loop = loop
        self._on_state = on_state
        self._on_agent_left = on_agent_left
        self._play = play
        self._silence_peak = 32768 * 10 ** (silence_dbfs / 20)
        self._mic = Daily.create_microphone_device(
            _MIC_DEVICE, sample_rate=SAMPLE_RATE, channels=1, non_blocking=True
        )
        self._speaker = Daily.create_speaker_device(
            _SPEAKER_DEVICE, sample_rate=SAMPLE_RATE, channels=1
        )
        Daily.select_speaker_device(_SPEAKER_DEVICE)
        # A fresh client per join, so a late event from an old call is never taken for this one.
        self._client: CallClient | None = None
        self._call_id = 0
        self._agent_present = asyncio.Event()
        self._joined = False
        self._mic_on = False
        self._speaker_thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def joined(self) -> bool:
        """Whether the room is joined."""
        return self._joined

    def _deliver_state(self, call: int, state: AgentState) -> None:
        """Hand a state message from the current call to the loop.

        Args:
            call: Which join it came from.
            state: The message.

        Raises:
            RuntimeError: If the loop has closed.
        """
        if call == self._call_id:
            self._loop.call_soon_threadsafe(self._on_state, state)

    def _deliver_presence(self, call: int, *, joined: bool) -> None:
        """Hand Kairos's arrival or departure in the current call to the loop.

        Args:
            call: Which join it came from.
            joined: Whether it arrived.

        Raises:
            RuntimeError: If the loop has closed.
        """
        if call != self._call_id:
            return
        if joined:
            self._loop.call_soon_threadsafe(self._agent_present.set)
        else:
            self._loop.call_soon_threadsafe(self._agent_present.clear)
            self._loop.call_soon_threadsafe(self._on_agent_left)

    async def _call(self, start: Callable[[Callable[..., None]], None], what: str) -> Any:
        """Run a Daily call that reports through a completion callback.

        Args:
            start: Starts the call, given the completion callback.
            what: What is being done, for errors.

        Returns:
            The call's result, if it has one.

        Raises:
            RoomError: If Daily reports an error.
        """
        done: asyncio.Future = self._loop.create_future()

        def complete(*args: Any) -> None:
            error = args[-1] if args else None
            result = args[0] if len(args) > 1 else None

            def settle() -> None:
                if done.done():
                    return
                if error:
                    done.set_exception(RoomError(f"{what} failed: {error}"))
                else:
                    done.set_result(result)

            self._loop.call_soon_threadsafe(settle)

        start(complete)
        return await done

    async def join(
        self, room_url: str, token: str, agent_timeout_s: float, mic_warmup_s: float
    ) -> None:
        """Join with the mic off, warm it up, and wait for Kairos to be in the room.

        Args:
            room_url: The Daily room.
            token: The meeting token Kairos issued.
            agent_timeout_s: How long to wait for Kairos to arrive.
            mic_warmup_s: How long the mic is on (sending nothing) right after joining.

        Raises:
            RoomError: If joining fails or Kairos never arrives.
        """
        settings = {
            "inputs": {
                "camera": False,
                "microphone": {"isEnabled": False, "settings": {"deviceId": _MIC_DEVICE}},
            },
            "publishing": {"camera": False},
        }
        self._call_id += 1
        client = CallClient(event_handler=_Events(self, self._call_id))
        self._client = client
        client.set_user_name("reachy")
        await self._call(
            lambda complete: client.join(
                room_url, token, client_settings=settings, completion=complete
            ),
            "joining the room",
        )
        self._joined = True
        if any(pid != "local" for pid in client.participants()):
            self._agent_present.set()
        self._stop.clear()
        self._speaker_thread = threading.Thread(
            target=self._read_speaker, name="kairos-speaker", daemon=True
        )
        self._speaker_thread.start()
        warmup = asyncio.create_task(self._warm_mic(mic_warmup_s))
        try:
            await asyncio.wait_for(self._agent_present.wait(), timeout=agent_timeout_s)
        except asyncio.TimeoutError as exc:  # not TimeoutError: the robot may run Python 3.10
            raise RoomError(f"Kairos did not join within {agent_timeout_s:.0f}s") from exc
        finally:
            await warmup
        logger.info("in the room with Kairos")

    async def _warm_mic(self, seconds: float) -> None:
        """Switch the mic on briefly and off again, writing nothing meanwhile.

        Daily drops audio written in the first moments of a fresh mic track, so
        without this the first turn after joining loses its opening words.

        Args:
            seconds: How long to leave it on.

        Raises:
            Exception: Never; a failure is logged and the first turn may lose words.
        """
        if seconds <= 0:
            return
        try:
            await self.set_mic(True)
            await asyncio.sleep(seconds)
            await self.set_mic(False)
        except RoomError:
            logger.exception("warming up the mic failed")

    def _read_speaker(self) -> None:
        """Read Kairos's voice from the virtual speaker and pass on what is not silence.

        Raises:
            Exception: Never; read failures are logged and the thread ends.
        """
        while not self._stop.is_set():
            try:
                frames = self._speaker.read_frames(_SPEAKER_FRAMES)
            except Exception:
                logger.exception("reading the room's audio failed")
                return
            if not frames:
                continue
            pcm = np.frombuffer(frames, dtype=np.int16)
            # Once Kairos stops, Daily sends faint noise, never zeros.
            # Playing it would keep the reply going forever.
            if max(int(pcm.max()), -int(pcm.min())) < self._silence_peak:
                continue
            self._play(pcm.astype(np.float32) / 32768.0)

    def _live(self) -> CallClient:
        """The client of the joined call.

        Returns:
            It.

        Raises:
            RoomError: If the room is not joined.
        """
        if self._client is None or not self._joined:
            raise RoomError("not in the room")
        return self._client

    async def set_mic(self, on: bool) -> None:
        """Turn the room's microphone on or off.

        Off means Daily sends nothing at all, not silence.

        Args:
            on: Whether it should be on.

        Raises:
            RoomError: If Daily refuses the change.
        """
        if on == self._mic_on or not self._joined:
            return
        client = self._live()
        await self._call(
            lambda complete: client.update_inputs(
                {"microphone": {"isEnabled": on, "settings": {"deviceId": _MIC_DEVICE}}},
                completion=complete,
            ),
            "switching the mic",
        )
        self._mic_on = on

    def send_audio(self, pcm: bytes) -> None:
        """Write 16-bit mono PCM to the room's microphone.

        Args:
            pcm: The audio.

        Raises:
            Exception: Never; a failed write is logged and dropped.
        """
        if not self._mic_on:
            return
        try:
            self._mic.write_frames(pcm)
        except Exception:
            logger.exception("writing to the room's mic failed")

    async def send_turn(self, state: str, *, wait_for_words: bool = False) -> None:
        """Open (``down``) or close (``up``) a turn.

        Args:
            state: ``down`` or ``up``.
            wait_for_words: On ``down`` over a reply: let it carry on until
                Kairos hears words.

        Raises:
            RoomError: If the room is not joined or the message cannot be sent.
        """
        message = {"type": "kairos.ptt", "state": state, "wait_for_words": wait_for_words}
        client = self._live()
        await self._call(
            lambda complete: client.send_app_message(message, completion=complete),
            f"sending {state}",
        )

    async def leave(self) -> None:
        """Leave the room, stop reading its audio, and free the call's client.

        Raises:
            RoomError: Never; a failed leave is logged.
        """
        self._stop.set()
        self._agent_present.clear()
        # Events still arriving from this call are ignored from here on.
        self._call_id += 1
        client, self._client = self._client, None
        if client is not None and self._joined:
            try:
                await self._call(lambda complete: client.leave(completion=complete), "leaving")
            except RoomError:
                logger.exception("leaving the room failed")
        self._joined = False
        self._mic_on = False
        if self._speaker_thread is not None:
            await asyncio.to_thread(self._speaker_thread.join, 1.0)
            self._speaker_thread = None
        if client is not None:
            client.release()
