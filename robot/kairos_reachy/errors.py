"""Error hierarchy for the Reachy client."""


class RobotError(Exception):
    """Base error for the Reachy client."""


class RobotConfigError(RobotError):
    """Raised when the robot's settings are missing or invalid."""


class KairosApiError(RobotError):
    """Raised when Kairos cannot open or continue the conversation."""


class ConversationGoneError(KairosApiError):
    """Raised when the saved conversation no longer exists for this account."""


class ConversationBusyError(KairosApiError):
    """Raised when the saved conversation is still running somewhere else."""


class RoomError(RobotError):
    """Raised when the Daily room cannot be joined or used."""


class WakeModelError(RobotError):
    """Raised when the wake-word model cannot be fetched or loaded."""


class MediaError(RobotError):
    """Raised when the robot's microphone, speaker, or camera is unusable."""
