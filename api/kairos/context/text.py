"""Word-level text helpers for the context plane.

Kept here, not borrowed from the voice agent, so this package depends on
nothing above it.
"""

import re

_WORD = re.compile(r"[a-z0-9']+")
_MIN_TERM_CHARS = 3
_MAX_TERMS = 12
# Words too common in spoken questions to help a full-text match.
_STOPWORDS = frozenset(
    (
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "did",
        "does",
        "was",
        "were",
        "are",
        "about",
        "again",
        "have",
        "has",
        "had",
        "you",
        "your",
        "our",
        "remind",
        "tell",
        "know",
        "think",
        "decide",
        "decided",
        "thing",
        "land",
        "going",
        "from",
        "into",
        "get",
        "got",
        "just",
        "like",
        "can",
        "could",
        "would",
        "should",
        "will",
        "its",
        "doing",
        "current",
        "currently",
        "now",
        "status",
        "progress",
    )
)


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


def search_terms(text: str, drop: frozenset[str] = frozenset()) -> list[str]:
    """Pick the words of a spoken question worth searching for.

    Args:
        text: What was asked, in the person's words.
        drop: Further words to leave out, such as the project's own name
            once the project is already chosen.

    Returns:
        Distinct terms in the order spoken, at most a dozen.

    Raises:
        AttributeError: If ``text`` is not a string.
    """
    return list(
        dict.fromkeys(
            word
            for word in words(text)
            if len(word) >= _MIN_TERM_CHARS
            and word not in _STOPWORDS
            and word not in drop
            and "'" not in word
        )
    )[:_MAX_TERMS]
