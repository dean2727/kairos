"""Whether someone is at the desk, and whether they are facing Reachy.

A few camera frames a second go through the SDK's YuNet face detector, on the
robot. "Facing" is judged from the landmarks: the nose sits near the middle of
the eyes when a face is turned to the camera. Frames never leave the robot.
"""

import logging
import threading
import time

import numpy as np

from kairos_reachy.settings import RobotSettings

logger = logging.getLogger(__name__)

# Log the measured values this often, to tune the GAZE_* thresholds from.
_LOG_EVERY_S = 5.0


class GazeDetector:
    """Watches the camera on its own thread; read its state from anywhere."""

    def __init__(self, media: object, settings: RobotSettings) -> None:
        """Prepare the detector; nothing runs until :meth:`start`.

        Args:
            media: The SDK's media manager (``mini.media``).
            settings: Robot settings with the ``GAZE_*`` values.

        Raises:
            Exception: Never.
        """
        self._media = media
        self._settings = settings
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_seen: float | None = None
        self._facing_since: float | None = None
        self._available = False

    @property
    def available(self) -> bool:
        """Whether face detection is running (it may fail to load)."""
        return self._available

    def last_seen(self) -> float | None:
        """When a face was last seen, on the ``time.monotonic`` clock.

        Returns:
            The time, or ``None`` if never.

        Raises:
            Exception: Never.
        """
        with self._lock:
            return self._last_seen

    def facing_for(self) -> float:
        """How long a face has been turned to Reachy without a break.

        Returns:
            Seconds, ``0`` if nobody is facing it now.

        Raises:
            Exception: Never.
        """
        with self._lock:
            since = self._facing_since
        return 0.0 if since is None else time.monotonic() - since

    def start(self) -> None:
        """Load the detector and start watching, on a thread of its own.

        Raises:
            Exception: Never; if the detector cannot load, the wake word still works.
        """
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="kairos-gaze", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop watching.

        Raises:
            Exception: Never.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _facing(self, face: object, frame_width: int) -> tuple[bool, float, float]:
        """Judge one face.

        Args:
            face: A YuNet ``Face``.
            frame_width: The frame's width in pixels.

        Returns:
            Whether it counts as facing Reachy, its width as a share of the
            frame, and the nose's offset as a share of the eye distance.

        Raises:
            Exception: Never.
        """
        size = face.bbox[2] / frame_width
        eyes = np.array(face.right_eye), np.array(face.left_eye)
        distance = float(np.linalg.norm(eyes[0] - eyes[1]))
        if distance <= 0:
            return False, size, float("inf")
        offset = abs(face.nose[0] - (eyes[0][0] + eyes[1][0]) / 2) / distance
        facing = size >= self._settings.gaze_min_face_frac and offset <= self._settings.gaze_yaw_max
        return facing, size, offset

    def _run(self) -> None:
        """Sample frames until stopped.

        Raises:
            Exception: Never; failures are logged.
        """
        try:
            from reachy_mini.vision.face_detector import FaceDetector

            detector = FaceDetector()
        except Exception:
            logger.exception("face detection is unavailable; only the wake word will open a turn")
            return
        self._available = True
        period = 1.0 / self._settings.gaze_fps
        last_log = 0.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                frame = self._media.get_frame()
                faces = detector.detect(frame) if frame is not None else []
            except Exception:
                logger.exception("reading a camera frame failed")
                faces, frame = [], None
            now = time.monotonic()
            judged = (
                [self._facing(face, frame.shape[1]) for face in faces] if frame is not None else []
            )
            near = [j for j in judged if j[1] >= self._settings.gaze_min_face_frac]
            facing = any(j[0] for j in judged)
            with self._lock:
                if near:
                    self._last_seen = now
                if not facing:
                    self._facing_since = None
                elif self._facing_since is None:
                    self._facing_since = now
            if near and now - last_log >= _LOG_EVERY_S:
                best = max(near, key=lambda j: j[1])
                logger.debug(
                    "face: width %.2f of frame, nose offset %.2f, facing %s",
                    best[1],
                    best[2],
                    best[0],
                )
                last_log = now
            self._stop.wait(max(0.0, period - (time.monotonic() - started)))
