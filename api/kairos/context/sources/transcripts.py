"""Agent transcripts on disk: what was asked and what the agent last said (plan 003, G2, tier 1).

The verbatim record behind Claude Mem's summaries. A terminal screen cannot
say how a finished run turned out (spike S2); the transcript's last reply can.
Only the end of each file is read: a session can be many megabytes.
"""

import asyncio
import glob
import json
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kairos.context.settings import ContextSettings

logger = logging.getLogger(__name__)

# Enough to hold the last exchange of a session without reading the whole file.
_TAIL_BYTES = 256 * 1024
# A Codex session's first line carries its full instructions before the cwd.
_HEAD_BYTES = 1024 * 1024
_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9]")
# Sessions an app starts on its own (naming a chat), which Dean never typed.
_HELPER_PROMPTS = ("Name this chat from the user's first request",)
# User records Claude Code writes itself: the summary that opens a compacted session.
_INJECTED_PROMPTS = ("This session is being continued from a previous conversation",)
_ROLES = frozenset(("user", "assistant"))
# A line longer than this is tool output, not a message someone wrote: skipped unread.
_MESSAGE_LINE_BYTES = 256 * 1024


@dataclass(frozen=True)
class SessionDigest:
    """The end of one agent session."""

    agent: str
    cwd: Path
    last_activity: datetime
    last_user: str
    last_assistant: str


@dataclass(frozen=True)
class ChatPassage:
    """One message from an agent chat that matched a search."""

    agent: str
    cwd: Path
    when: datetime
    role: str
    text: str
    session: str
    score: float


def _tail_lines(path: Path, max_bytes: int) -> list[str]:
    """Read the lines at the end of a transcript, oldest first.

    Args:
        path: A JSONL transcript.
        max_bytes: Most bytes to read from the end.

    Returns:
        The lines; the first may be cut off.

    Raises:
        OSError: If the file cannot be read.
    """
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        handle.seek(max(0, size - max_bytes))
        return handle.read().decode("utf-8", "replace").splitlines()


def _tail_records(path: Path) -> Iterator[dict]:
    """Yield the JSON records at the end of a transcript, newest first.

    Args:
        path: A JSONL transcript.

    Yields:
        Decoded records, skipping any line that is cut off or not JSON.

    Raises:
        OSError: If the file cannot be read.
    """
    for line in reversed(_tail_lines(path, _TAIL_BYTES)):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            yield record


def _text_of(content: object) -> str:
    """Pull the spoken-style text out of a message's content.

    Args:
        content: A string, or a list of content blocks.

    Returns:
        The text blocks joined; empty when the message is only tool traffic.

    Raises:
        TypeError: Never; unknown shapes yield an empty string.
    """
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(
        block["text"].strip()
        for block in content
        if isinstance(block, dict)
        and block.get("type") in {"text", "output_text", "input_text"}
        and isinstance(block.get("text"), str)
    ).strip()


def _when(record: dict, fallback: float) -> datetime:
    """Read a record's timestamp, falling back to the file's modification time.

    Args:
        record: A transcript record.
        fallback: Seconds since the epoch to use when the record has no usable time.

    Returns:
        A timezone-aware timestamp.

    Raises:
        OverflowError: If ``fallback`` is out of range.
    """
    stamp = record.get("timestamp")
    if isinstance(stamp, str):
        try:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.fromtimestamp(fallback, tz=UTC)


def _spoken(role: str, text: str) -> bool:
    """Tell whether a message is conversation rather than injected material.

    Args:
        role: ``user`` or ``assistant``.
        text: The message's text.

    Returns:
        ``False`` for empty text and for user records an app wrote itself.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    # A user record that starts with "<" is injected context, not something Dean typed.
    return bool(text) and not (
        role == "user" and (text.startswith("<") or text.startswith(_INJECTED_PROMPTS))
    )


def _claude_message(record: dict) -> tuple[str, str] | None:
    """Pull the role and text out of one Claude Code record.

    Args:
        record: A transcript record.

    Returns:
        ``(role, text)`` for a conversational message, else ``None``.

    Raises:
        TypeError: Never; unknown shapes yield ``None``.
    """
    role = record.get("type")
    if role not in _ROLES or record.get("isSidechain") or record.get("isMeta"):
        return None
    if record.get("isCompactSummary"):
        return None
    text = _text_of((record.get("message") or {}).get("content"))
    return (role, text) if _spoken(role, text) else None


def _codex_message(record: dict) -> tuple[str, str] | None:
    """Pull the role and text out of one Codex record.

    Args:
        record: A transcript record.

    Returns:
        ``(role, text)`` for a conversational message, else ``None``.

    Raises:
        TypeError: Never; unknown shapes yield ``None``.
    """
    payload = record.get("payload")
    if record.get("type") != "response_item" or not isinstance(payload, dict):
        return None
    role = payload.get("role")
    if payload.get("type") != "message" or role not in _ROLES:
        return None
    text = _text_of(payload.get("content"))
    return (role, text) if _spoken(role, text) else None


def _claude_digest(path: Path) -> SessionDigest | None:
    """Read the end of one Claude Code session.

    Args:
        path: The session's transcript.

    Returns:
        Its digest, or ``None`` if the tail holds no conversation.

    Raises:
        OSError: If the file cannot be read.
    """
    mtime = path.stat().st_mtime
    cwd, user, assistant, latest = None, "", "", None
    for record in _tail_records(path):
        if record.get("type") in _ROLES and not record.get("isSidechain"):
            cwd = cwd or record.get("cwd")
        message = _claude_message(record)
        if message is None:
            continue
        kind, text = message
        latest = latest or _when(record, mtime)
        if kind == "assistant" and not assistant:
            assistant = text
        elif kind == "user" and not user:
            user = text
        if user and assistant:
            break
    if not cwd or not (user or assistant):
        return None
    return SessionDigest(
        agent="Claude Code",
        cwd=Path(cwd),
        last_activity=latest or datetime.fromtimestamp(mtime, tz=UTC),
        last_user=user,
        last_assistant=assistant,
    )


def _codex_cwd(path: Path) -> str | None:
    """Read the working folder from a Codex session's first line.

    Args:
        path: The session's transcript.

    Returns:
        The folder, or ``None`` if the first line does not carry one.

    Raises:
        OSError: If the file cannot be read.
    """
    with path.open("rb") as handle:
        head = handle.readline(_HEAD_BYTES).decode("utf-8", "replace")
    try:
        payload = json.loads(head).get("payload") or {}
    except (json.JSONDecodeError, AttributeError):
        return None
    cwd = payload.get("cwd")
    return cwd if isinstance(cwd, str) else None


def _codex_digest(path: Path) -> SessionDigest | None:
    """Read the end of one Codex session.

    Args:
        path: The session's transcript.

    Returns:
        Its digest, or ``None`` if it has no folder or no conversation.

    Raises:
        OSError: If the file cannot be read.
    """
    cwd = _codex_cwd(path)
    if cwd is None:
        return None
    mtime = path.stat().st_mtime
    user, assistant, latest = "", "", None
    for record in _tail_records(path):
        message = _codex_message(record)
        if message is None:
            continue
        role, text = message
        latest = latest or _when(record, mtime)
        if role == "assistant" and not assistant:
            assistant = text
        elif role == "user" and not user:
            user = text
        if user and assistant:
            break
    if not (user or assistant):
        return None
    return SessionDigest(
        agent="Codex",
        cwd=Path(cwd),
        last_activity=latest or datetime.fromtimestamp(mtime, tz=UTC),
        last_user=user,
        last_assistant=assistant,
    )


def _modified_between(files: Iterable[Path], since: datetime, until: datetime) -> list[Path]:
    """Keep the files last written inside a window, newest first.

    Args:
        files: Candidate transcript files.
        since: Start of the window.
        until: End of the window.

    Returns:
        The files whose modification time falls in the window.

    Raises:
        OSError: If a file disappears between listing and inspection.
    """
    stamped = ((path, path.stat().st_mtime) for path in files)
    kept = [(p, m) for p, m in stamped if since.timestamp() <= m <= until.timestamp()]
    return [path for path, _ in sorted(kept, key=lambda item: item[1], reverse=True)]


def _file_matches(
    path: Path, codex: bool, terms: list[str], pattern: re.Pattern[str], max_bytes: int
) -> Iterator[tuple[ChatPassage, set[str]]]:
    """Find the messages at the end of one transcript that use a search term.

    Args:
        path: The transcript.
        codex: Whether it is a Codex transcript rather than a Claude Code one.
        terms: Lowercase search terms.
        pattern: Matches a term at the start of a word.
        max_bytes: Most bytes to read from the end of the file.

    Yields:
        Each matching message, unscored, with the terms it used.

    Raises:
        OSError: If the file cannot be read.
    """
    fixed_cwd = _codex_cwd(path) if codex else None
    if codex and fixed_cwd is None:
        return
    mtime = path.stat().st_mtime
    wanted = [term.encode() for term in terms]
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        handle.seek(max(0, size - max_bytes))
        lines = handle.read().splitlines()
    for raw in lines:
        # Screen as bytes: tool output fills most of a file, and a typed message is never huge.
        if len(raw) > _MESSAGE_LINE_BYTES:
            continue
        lowered = raw.lower()
        if not any(term in lowered for term in wanted):
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        message = _codex_message(record) if codex else _claude_message(record)
        cwd = fixed_cwd or record.get("cwd")
        if message is None or not isinstance(cwd, str):
            continue
        used = {match.lower() for match in pattern.findall(message[1])}
        if not used:
            continue
        passage = ChatPassage(
            agent="Codex" if codex else "Claude Code",
            cwd=Path(cwd),
            when=_when(record, mtime),
            role=message[0],
            text=message[1],
            session=path.stem,
            score=0.0,
        )
        yield passage, used


def _ranked(
    found: list[tuple[ChatPassage, set[str]]], now: datetime, half_life_days: float
) -> list[ChatPassage]:
    """Score passages: rarer terms count for more, newer passages win ties.

    Args:
        found: Matching messages with the terms each used.
        now: The present.
        half_life_days: Age at which the recency bonus has halved.

    Returns:
        The passages with scores, best first.

    Raises:
        ZeroDivisionError: If ``half_life_days`` is zero.
    """
    total = len(found)
    spread = Counter(term for _, used in found for term in used)
    weight = {term: math.log(1.0 + total / count) for term, count in spread.items()}
    scored = []
    for passage, used in found:
        age_days = max((now - passage.when).total_seconds(), 0.0) / 86400.0
        recency = 0.5 ** (age_days / half_life_days)
        # Relevance decides; recency moves a passage by at most a quarter.
        score = sum(weight[term] for term in used) * (0.75 + 0.25 * recency)
        scored.append(replace(passage, score=score))
    return sorted(scored, key=lambda passage: passage.score, reverse=True)


class TranscriptSource:
    """Finds recent agent sessions and reads how each one ended."""

    def __init__(self, settings: ContextSettings) -> None:
        """Create the source.

        Args:
            settings: Supplies the transcript folders and the scan limit.

        Raises:
            TypeError: If ``settings`` is not a :class:`ContextSettings`.
        """
        self._settings = settings

    def _claude_bases(self) -> list[Path]:
        """List the transcript folders of every Claude profile on this machine.

        Returns:
            Existing folders, each once even when reached by two routes.

        Raises:
            OSError: If a pattern's parent folder cannot be listed.
        """
        found: dict[Path, Path] = {}
        for pattern in self._settings.claude_transcripts_dirs:
            for match in sorted(glob.glob(os.path.expanduser(pattern))):
                folder = Path(match)
                # An Orca profile links its folder to ~/.claude/projects; read it once.
                if folder.is_dir():
                    found.setdefault(folder.resolve(), folder)
        return list(found.values())

    def _claude_files(self, roots: list[Path] | None) -> list[Path]:
        """List Claude Code transcripts that could belong to the given folders.

        Args:
            roots: Project folders, or ``None`` for every project.

        Returns:
            Candidate transcript files.

        Raises:
            OSError: If the transcripts folder cannot be listed.
        """
        # Claude names each folder after the working directory, separators flattened.
        slugs = None if roots is None else [_SLUG_UNSAFE.sub("-", str(root)) for root in roots]
        return [
            file
            for base in self._claude_bases()
            for folder in base.iterdir()
            if folder.is_dir()
            and (slugs is None or any(folder.name.startswith(slug) for slug in slugs))
            for file in folder.glob("*.jsonl")
        ]

    def _codex_files(self, since: datetime, until: datetime) -> list[Path]:
        """List Codex transcripts from the day folders a window touches.

        Args:
            since: Start of the window.
            until: End of the window.

        Returns:
            Candidate transcript files.

        Raises:
            OSError: If a day folder cannot be listed.
        """
        base = self._settings.codex_sessions_dir.expanduser()
        if not base.is_dir():
            return []
        # A session is filed under the day it started, so look one day earlier too.
        first = since.astimezone().date() - timedelta(days=1)
        days = (until.astimezone().date() - first).days + 1
        folders = (
            base / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
            for day in (first + timedelta(days=offset) for offset in range(max(days, 1)))
        )
        return [file for folder in folders if folder.is_dir() for file in folder.glob("*.jsonl")]

    def _recent(
        self, roots: list[Path] | None, since: datetime, until: datetime
    ) -> list[SessionDigest]:
        """Blocking body of :meth:`recent`.

        Args:
            roots: Project folders, or ``None`` for every project.
            since: Start of the window.
            until: End of the window.

        Returns:
            Session digests, most recently active first.

        Raises:
            OSError: If the transcript folders cannot be listed.
        """
        limit = self._settings.transcript_scan_limit
        readers = (
            (_claude_digest, _modified_between(self._claude_files(roots), since, until)),
            (_codex_digest, _modified_between(self._codex_files(since, until), since, until)),
        )
        digests: list[SessionDigest] = []
        for read, files in readers:
            for path in files[:limit]:
                try:
                    digest = read(path)
                except OSError:
                    logger.exception("could not read transcript %s; skipped", path)
                    continue
                # A file can be touched long after its last exchange; the exchange decides.
                if digest is None or not since <= digest.last_activity <= until:
                    continue
                if digest.last_user.startswith(_HELPER_PROMPTS):
                    continue
                owned = roots is None or any(
                    digest.cwd == root or root in digest.cwd.parents for root in roots
                )
                if owned:
                    digests.append(digest)
        return sorted(digests, key=lambda digest: digest.last_activity, reverse=True)

    async def recent(
        self, roots: list[Path] | None, *, since: datetime, until: datetime
    ) -> list[SessionDigest]:
        """Find the agent sessions active in a window and read how each ended.

        Args:
            roots: Project folders to keep sessions for, or ``None`` for all.
            since: Start of the window.
            until: End of the window.

        Returns:
            Session digests, most recently active first.

        Raises:
            OSError: If the transcript folders cannot be listed.
        """
        return await asyncio.to_thread(self._recent, roots, since, until)

    def _search(
        self, roots: list[Path] | None, terms: list[str], since: datetime, until: datetime
    ) -> list[ChatPassage]:
        """Blocking body of :meth:`search`.

        Args:
            roots: Project folders, or ``None`` for every project.
            terms: Lowercase search terms.
            since: Start of the window.
            until: End of the window.

        Returns:
            Matching passages, best first.

        Raises:
            OSError: If the transcript folders cannot be listed.
        """
        settings = self._settings
        files = [(path, False) for path in self._claude_files(roots)]
        files += [(path, True) for path in self._codex_files(since, until)]
        newest = _modified_between((path for path, _ in files), since, until)
        codex = {path for path, is_codex in files if is_codex}
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")", re.IGNORECASE)
        found: list[tuple[ChatPassage, set[str]]] = []
        for path in newest[: settings.transcript_search_files]:
            try:
                matches = list(
                    _file_matches(
                        path, path in codex, terms, pattern, settings.transcript_search_bytes
                    )
                )
            except OSError:
                logger.exception("could not search transcript %s; skipped", path)
                continue
            found.extend(
                (passage, used)
                for passage, used in matches
                if since <= passage.when <= until
                and (
                    roots is None
                    or any(passage.cwd == root or root in passage.cwd.parents for root in roots)
                )
            )
        return _ranked(found, datetime.now(UTC), settings.transcript_recency_half_life_days)

    async def search(
        self, roots: list[Path] | None, terms: list[str], *, since: datetime, until: datetime
    ) -> list[ChatPassage]:
        """Search the agents' own chats for messages that use the terms.

        Only the newest files are read, and only their ends, so a search
        stays fast however long the sessions grow.

        Args:
            roots: Project folders to keep messages for, or ``None`` for all.
            terms: Lowercase search terms; empty finds nothing.
            since: Start of the window.
            until: End of the window.

        Returns:
            Matching passages, best first.

        Raises:
            OSError: If the transcript folders cannot be listed.
        """
        if not terms:
            return []
        return await asyncio.to_thread(self._search, roots, terms, since, until)
