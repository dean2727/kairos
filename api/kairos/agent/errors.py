"""Error hierarchy for the voice agent (N8/N9)."""


class AgentError(Exception):
    """Base error for the voice agent package."""


class SessionSetupError(AgentError):
    """Raised when a session cannot be prepared (bad room, missing keys)."""


class TranscriptTimingError(AgentError):
    """Raised when a transcription frame's payload cannot yield word timings."""


class DecisionDispatchError(AgentError):
    """Raised when the per-turn decision cannot be resolved for a turn."""


class ToolError(AgentError):
    """Base error for tools on the speech path."""


class ToolFailedError(ToolError):
    """Raised by a tool when its source cannot answer; the message is safe to speak."""


class ToolRegistrationError(ToolError):
    """Raised when a session's tool set is invalid (for example, a repeated name)."""
