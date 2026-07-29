"""Exception hierarchy for the N4 readers (feature extraction) modules."""


class ReaderError(Exception):
    """Base error for every reader failure mode."""


class PromptNotFoundError(ReaderError):
    """A versioned prompt file is missing from the prompts directory."""


class ReaderCallError(ReaderError):
    """The OpenRouter HTTP call failed (transport, status, or protocol)."""


class ReaderParseError(ReaderError):
    """The LLM response could not be parsed into the expected Pydantic schema."""
