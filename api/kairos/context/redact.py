"""Strip anything that looks like a secret before it leaves the Mac (plan 003, G2).

Terminal screens and transcripts show keys. What a source returns goes to the
model provider, so every result passes through here first. The patterns err
toward removing too much: a redacted hash costs nothing, a leaked key does.
"""

import logging
import re

logger = logging.getLogger(__name__)

REDACTED = "[redacted]"

# Vendor key shapes, private-key blocks, JWTs, bearer headers, URL credentials.
_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?<=://)[^/\s:@]+:[^/\s:@]+(?=@)"),
)

# NAME=value where the name says the value is a secret.
_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|PRIVATE_?KEY|CREDENTIALS?)"
    r"[A-Z0-9_]*)(\s*[=:]\s*)(\"[^\"\n]*\"|'[^'\n]*'|[^\s\"']+)"
)

# Long unbroken runs that mix letters and digits: likely a key of unknown make.
_RUN = r"[A-Za-z0-9_\-]"
_OPAQUE = re.compile(rf"\b(?={_RUN}*[A-Za-z])(?={_RUN}*\d){_RUN}{{40,}}\b")


def redact(text: str) -> tuple[str, int]:
    """Replace secret-shaped spans in a source's output.

    Args:
        text: Raw text from a source.

    Returns:
        The text with secrets replaced, and how many spans were replaced.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    count = 0
    for pattern in _SHAPES:
        text, hits = pattern.subn(REDACTED, text)
        count += hits
    text, hits = _ASSIGNMENT.subn(lambda match: f"{match[1]}{match[2]}{REDACTED}", text)
    count += hits
    text, hits = _OPAQUE.subn(REDACTED, text)
    count += hits
    if count:
        logger.info("redacted %d secret-shaped span(s) from a source result", count)
    return text, count
