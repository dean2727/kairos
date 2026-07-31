"""Exception hierarchy for the memory layer."""


class MemoryLayerError(Exception):
    """Base error for the memory layer (named to avoid the builtin)."""


class DigestPromptNotFoundError(MemoryLayerError):
    """Raised when a versioned memory prompt file is missing."""


class DigestPromptRenderError(MemoryLayerError):
    """Raised when a prompt template cannot be filled with the given keys."""


class DigestCallError(MemoryLayerError):
    """Raised when a digest LLM call fails at the transport level."""


class DigestParseError(MemoryLayerError):
    """Raised when a digest LLM reply does not match its schema."""


class DerivationError(MemoryLayerError):
    """Raised when a derivation stage cannot produce its output."""
