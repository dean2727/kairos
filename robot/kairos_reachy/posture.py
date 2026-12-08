"""Reachy's body language: a posture per turn state, a short gesture per move.

Gestures show the kind of reply coming, never a feeling. They live in one
table so they can be retuned without touching the logic. Angles are starting
points to tune on the robot: positive pitch looks down, antennas near 0 stand
up and larger angles lower them.
"""

import asyncio
import logging
from dataclasses import dataclass

from kairos_reachy.errors import RobotError

logger = logging.getLogger(__name__)

_BUSY_RETRIES = 5
_BUSY_PAUSE_S = 0.3


@dataclass(frozen=True)
class Pose:
    """One keyframe.

    Attributes:
        pitch: Head pitch in degrees (positive looks down).
        roll: Head roll in degrees (a tilt).
        yaw: Head yaw in degrees (a look to the side).
        z_mm: Head height offset in millimetres.
        x_mm: Head forward offset in millimetres (negative leans back).
        antennas: Right and left antenna angles in radians.
        duration: Seconds to reach it.
    """

    pitch: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0
    z_mm: float = 0.0
    x_mm: float = 0.0
    antennas: tuple[float, float] = (-0.5, 0.5)
    duration: float = 0.6


RAISED = (-0.17, 0.17)
RELAXED = (-0.5, 0.5)
LOWERED = (-0.9, 0.9)
LEVEL = (-1.3, 1.3)

IDLE = Pose(antennas=RELAXED, duration=1.0)
LISTENING = Pose(antennas=RAISED, duration=0.4)
THINKING = Pose(pitch=6.0, antennas=RELAXED, duration=1.2)

# The move Kairos chose, shown while it decides and speaks. hold_silence is
# the listening posture: no motion, so silence reads as attention.
GESTURES: dict[str, tuple[Pose, ...]] = {
    "comply": (Pose(pitch=8.0, antennas=RAISED, duration=0.3), Pose(antennas=RAISED, duration=0.3)),
    "clarify": (Pose(roll=10.0, antennas=RELAXED, duration=0.5),),
    "socratic": (
        Pose(roll=10.0, antennas=RAISED, duration=0.5),
        Pose(antennas=RAISED, duration=0.8),
    ),
    "show_reasoning": (Pose(yaw=15.0, pitch=-3.0, duration=0.9), Pose(duration=0.8)),
    "push_back": (Pose(x_mm=-8.0, antennas=LEVEL, duration=0.6),),
    "admit_ignorance": (Pose(pitch=4.0, antennas=LOWERED, duration=0.7),),
    "hold_silence": (LISTENING,),
}


class Body:
    """Moves the head and antennas, one motion at a time, newest wins."""

    def __init__(self, mini: object) -> None:
        """Bind to the robot.

        Args:
            mini: The SDK's ``ReachyMini``.

        Raises:
            Exception: Never.
        """
        self._mini = mini
        self._task: asyncio.Task | None = None

    def _go(self, pose: Pose) -> None:
        """Move to one keyframe, blocking until there.

        Args:
            pose: Where to go.

        Raises:
            RobotError: If the robot refuses the move.
        """
        from reachy_mini.utils import create_head_pose

        head = create_head_pose(
            x=pose.x_mm, z=pose.z_mm, roll=pose.roll, pitch=pose.pitch, yaw=pose.yaw, mm=True
        )
        try:
            self._mini.goto_target(head=head, antennas=list(pose.antennas), duration=pose.duration)
        except Exception as exc:
            raise RobotError(f"move refused: {exc}") from exc

    async def _play(self, poses: tuple[Pose, ...], name: str) -> None:
        """Play keyframes in order off the loop.

        Args:
            poses: The keyframes.
            name: What is playing, for logs.

        Raises:
            asyncio.CancelledError: When a newer motion replaces it.
        """
        for pose in poses:
            for _ in range(_BUSY_RETRIES):
                try:
                    await asyncio.to_thread(self._go, pose)
                    break
                except RobotError:
                    # A replaced motion keeps running on its thread until done; wait it out.
                    await asyncio.sleep(_BUSY_PAUSE_S)
            else:
                logger.debug("skipped %s: the robot stayed busy", name)
                return

    def show(self, poses: tuple[Pose, ...], name: str) -> None:
        """Start a motion, replacing any still running.

        Args:
            poses: The keyframes.
            name: What is playing, for logs.

        Raises:
            Exception: Never.
        """
        if self._task is not None and not self._task.done():
            self._task.cancel()
        logger.debug("posture: %s", name)
        self._task = asyncio.create_task(self._play(poses, name))

    def idle(self) -> None:
        """Rest with the head up, so the camera can see the desk.

        Raises:
            Exception: Never.
        """
        self.show((IDLE,), "idle")

    def listening(self) -> None:
        """Raise the antennas and keep the head still.

        Raises:
            Exception: Never.
        """
        self.show((LISTENING,), "listening")

    def move(self, move: str | None) -> None:
        """Show the move Kairos chose, or a small look down if it is not known.

        Args:
            move: The move's name, as Kairos sent it.

        Raises:
            Exception: Never.
        """
        if move is None or move not in GESTURES:
            self.show((THINKING,), "thinking")
            return
        self.show(GESTURES[move], move)
