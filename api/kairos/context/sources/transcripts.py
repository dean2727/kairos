"""Agent transcripts on disk: what was asked and what the agent last said (plan 003, G2, tier 1).

The verbatim record behind Claude Mem's summaries. A terminal screen cannot
say how a finished run turned out (spike S2); the transcript's last reply can.
Only the end of each file is read: a session can be many megabytes.
"""

import asyncio
import json
import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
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


@dataclass(frozen=True)
class SessionDigest:
    """The end of one agent session."""

    agent: str
    cwd: Path
    last_activity: datetime
    last_user: str
    last_assistant: str


def _tail_records(path: Path) -> Iterator[dict]:
    """Yield the JSON records at the end of a transcript, newest first.

    Args:
        path: A JSONL transcript.

    Yields:
        Decoded records, skipping any line that is cut off or not JSON.

    Raises:
        OSError: If the file cannot be read.
    """
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        handle.seek(max(0, size - _TAIL_BYTES))
        lines = handle.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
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
        if record.get("isSidechain") or record.get("isMeta"):
            continue
        kind = record.get("type")
        if kind not in {"user", "assistant"}:
            continue
        cwd = cwd or record.get("cwd")
        text = _text_of((record.get("message") or {}).get("content"))
        # A user record that starts with "<" is injected context, not something Dean typed.
        if not text or (kind == "user" and text.startswith("<")):
            continue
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
        payload = record.get("payload")
        if record.get("type") != "response_item" or not isinstance(payload, dict):
            continue
        role = payload.get("role")
        if payload.get("type") != "message" or role not in {"user", "assistant"}:
            continue
        text = _text_of(payload.get("content"))
        if not text or (role == "user" and text.startswith("<")):
            continue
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

    def _claude_files(self, roots: list[Path] | None) -> list[Path]:
        """List Claude Code transcripts that could belong to the given folders.

        Args:
            roots: Project folders, or ``None`` for every project.

        Returns:
            Candidate transcript files.

        Raises:
            OSError: If the transcripts folder cannot be listed.
        """
        base = self._settings.claude_transcripts_dir.expanduser()
        if not base.is_dir():
            return []
        # Claude names each folder after the working directory, separators flattened.
        slugs = None if roots is None else [_SLUG_UNSAFE.sub("-", str(root)) for root in roots]
        return [
            file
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
