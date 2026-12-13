"""Error hierarchy for the context plane (plan 003, G2 and G3)."""


class ContextError(Exception):
    """Base error for the context plane."""


class CommandRefusedError(ContextError):
    """Raised when a command is outside the read-only allowlist. Never run."""


class SourceUnavailableError(ContextError):
    """Raised when a source cannot be read (missing binary, file, or a timeout)."""


class RegistryError(ContextError):
    """Raised when the project registry file is present but cannot be used."""


class ChatSendError(ContextError):
    """Raised when Orca refuses a message sent to a chat, or cannot confirm it was taken."""
