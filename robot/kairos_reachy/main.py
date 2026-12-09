"""The Reachy Mini app: Kairos as Reachy's voice, standalone on the robot."""

import asyncio
import logging
import sys
import threading

from reachy_mini import ReachyMini, ReachyMiniApp

from kairos_reachy.attention import GazeDetector
from kairos_reachy.conversation import AgentLeft, TurnController
from kairos_reachy.ears import Ears
from kairos_reachy.errors import RobotError
from kairos_reachy.kairos_api import FileThreadStore, KairosApi, ThreadKeeper
from kairos_reachy.posture import Body
from kairos_reachy.room import KairosRoom
from kairos_reachy.settings import RobotSettings, robot_settings
from kairos_reachy.speaker import Speaker
from kairos_reachy.vad import SpeechDetector
from kairos_reachy.wake import load_wake_detector

logger = logging.getLogger(__name__)

_LOG_FORMAT = "%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s"


def _configure_logging(level: str) -> None:
    """Send this package's logs to stderr, with the file each came from.

    Args:
        level: Logging level name.

    Raises:
        ValueError: If ``level`` is not a logging level.
    """
    package = logging.getLogger("kairos_reachy")
    if package.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    package.addHandler(handler)
    package.setLevel(level.upper())
    package.propagate = False
    # The SDK's own warnings (a dropped audio buffer, a busy move) belong in the same log.
    sdk = logging.getLogger("reachy_mini")
    if not sdk.handlers:
        sdk.addHandler(handler)


async def _converse(mini: ReachyMini, stop_event: threading.Event, settings: RobotSettings) -> None:
    """Run every part of the app until the daemon stops it.

    Args:
        mini: The robot.
        stop_event: Set by the daemon to stop the app.
        settings: Robot settings.

    Raises:
        RobotError: If a model or the room client cannot be set up.
    """
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    threading.Thread(
        target=lambda: (stop_event.wait(), loop.call_soon_threadsafe(stop.set)),
        name="kairos-stop",
        daemon=True,
    ).start()

    wake = await asyncio.to_thread(load_wake_detector, settings)
    speech = await asyncio.to_thread(SpeechDetector, settings)
    events: asyncio.Queue = asyncio.Queue()
    speaker = Speaker(mini.media, settings.duck_gain)
    room = KairosRoom(
        loop,
        on_state=events.put_nowait,
        on_agent_left=lambda: events.put_nowait(AgentLeft()),
        play=speaker.play,
        silence_dbfs=settings.speaker_silence_dbfs,
    )
    ears = Ears(mini.media, wake, speech, settings, loop, events.put_nowait)
    gaze = GazeDetector(mini.media, settings)
    body = Body(mini)
    api = KairosApi(settings)
    keeper = ThreadKeeper(api, FileThreadStore(settings.thread_file), settings)
    controller = TurnController(settings, events, keeper, room, ears, speaker, body, gaze)

    speaker.start()
    # Run by hand, the robot may still be asleep with its motors limp.
    mini.enable_motors()
    mini.enable_wobbling()
    body.idle()
    ears.start()
    gaze.start()
    logger.info("Kairos is listening for %r", settings.wake_word)
    try:
        await controller.run(stop)
    finally:
        logger.info("stopping")
        await asyncio.to_thread(ears.stop)
        await asyncio.to_thread(gaze.stop)
        await room.leave()
        speaker.stop()
        try:
            mini.disable_wobbling()
        except Exception:
            logger.exception("turning head motion off failed")
        await api.aclose()


class KairosReachyApp(ReachyMiniApp):
    """Kairos as Reachy's voice: say "Jarvis", or face Reachy and speak."""

    custom_app_url: str | None = None

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Run the app until the daemon stops it.

        Args:
            reachy_mini: The robot.
            stop_event: Set by the daemon to stop the app.

        Raises:
            RobotError: If the settings are invalid or setup fails.
        """
        settings = robot_settings()
        _configure_logging(settings.log_level)
        try:
            asyncio.run(_converse(reachy_mini, stop_event, settings))
        except RobotError:
            logger.exception("the Kairos app could not run")
            raise


if __name__ == "__main__":
    app = KairosReachyApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
