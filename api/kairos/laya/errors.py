"""Exception hierarchy for the Laya candidate package."""


class LayaError(Exception):
    """Base error for everything in ``kairos.laya``."""


class LayaUnavailableError(LayaError):
    """Raised when the optional ``laya`` dependency group is not installed or a load fails."""


class LayaPredictError(LayaError):
    """Raised when a Laya forward pass or its output cannot be used."""


class MoveQuestionError(LayaError):
    """Raised when the versioned move question is missing, malformed, or misses an arm."""


class StatePackError(LayaError):
    """Raised when an evidence packet cannot be packed into the token budget."""


class HeadCheckpointError(LayaError):
    """Raised when a head checkpoint is missing, malformed, or trained for other inputs."""


class MoveDatasetError(LayaError):
    """Raised when a label file (examples or pairwise judgments) is missing or malformed."""


class TrainingError(LayaError):
    """Raised when a head training run cannot proceed (e.g. too few labels)."""
