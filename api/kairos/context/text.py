"""Word-level text helpers for the context plane.

Kept here, not borrowed from the voice agent, so this package depends on
nothing above it.
"""

import re

_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    """Split text into lowercase words.

    Args:
        text: Any text.

    Returns:
        Its words, lowercased, punctuation dropped.

    Raises:
        AttributeError: If ``text`` is not a string.
    """
    return _WORD.findall(text.lower())
