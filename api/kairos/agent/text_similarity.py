"""Word-level transcript similarity, used for two different judgements (N9).

Whether a final transcript materially changed what the readers already read,
and whether a turn is a rephrase of the one before it, are both questions about
how much the words moved. A deterministic ratio answers both without a model
call on the speech path.
"""

import re
from difflib import SequenceMatcher

_WORD = re.compile(r"[a-z0-9']+")


def normalize_words(text: str) -> list[str]:
    """Split text into lowercase word tokens.

    Args:
        text: Raw transcript text.

    Returns:
        The word tokens, punctuation and casing discarded.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    return _WORD.findall(text.lower())


def word_similarity(left: str, right: str) -> float:
    """Score how much two transcripts overlap, on ``0.0``-``1.0``.

    Args:
        left: First transcript.
        right: Second transcript.

    Returns:
        ``1.0`` for identical word sequences, ``0.0`` for no shared words. Two
        empty texts count as identical.

    Raises:
        TypeError: If either argument is not a string.
    """
    left_words = normalize_words(left)
    right_words = normalize_words(right)
    if not left_words and not right_words:
        return 1.0
    if not left_words or not right_words:
        return 0.0
    return SequenceMatcher(a=left_words, b=right_words).ratio()
