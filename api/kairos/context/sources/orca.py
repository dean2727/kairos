"""Orca terminals: what each agent is doing right now (plan 003, G2, tier 1).

Spike S2 settled what a screen can and cannot say. It shows whether an agent
is working. It does not show how a finished run turned out, so that comes
from transcripts and git instead.
"""

import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from kairos.context.errors import ChatSendError, SourceUnavailableError
from kairos.context.runner import run_orca, send_chat_message
from kairos.context.settings import ContextSettings

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0

# The one marker Claude Code and Codex share while working (S2). Matched loosely.
_WORKING = re.compile(r"esc to interrupt", re.I)
_CLAUDE_FINISHED = re.compile(r"\bfor (?:\d+h )?(?:\d+m )?\d+s · done\b")
_CLAUDE = re.compile(r"claude code|· thinking\)|\d[\d.]*k? tokens|⏵⏵", re.I)
_CODEX = re.compile(r"\bcodex\b|Working \(\d+|\bgpt-\d", re.I)


class AgentState(StrEnum):
    """What a terminal's screen says about the agent in it."""

    WORKING = "working"
    FINISHED = "finished"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class Terminal:
    """One live Orca terminal, as listed."""

    handle: str
    worktree: Path
    branch: str
    title: str
    last_output_at: datetime | None


@dataclass(frozen=True)
class Screen:
    """One terminal's rendered screen and what was read off it."""

    terminal: Terminal
    agent: str
    state: AgentState
    lines: tuple[str, ...]


@dataclass(frozen=True)
class OrcaChat:
    """One agent conversation Orca knows: an Orca chat, or an agent in a terminal."""

    session_id: str
    kind: str
    agent: str
    state: str
    worktree: Path
    workspace: str
    title: str
    last_message: str
    updated_at: datetime | None

    @property
    def ref(self) -> str:
        """The id Orca's agent commands take."""
        return f"orca_session_id:{self.session_id}"

    @property
    def sendable(self) -> bool:
        """Whether a message can be sent to it: Orca refuses terminal agents."""
        return self.kind == "chat"


def classify(lines: list[str]) -> tuple[str, AgentState]:
    """Read the agent and its state off a rendered screen.

    A visible input prompt does not mean idle: both agents keep theirs on
    screen while they work. So the working marker is checked first, and a
    screen with no recognisable marker is reported as unclear.

    Args:
        lines: The screen's rows.

    Returns:
        The agent's name ("Claude Code", "Codex", or "a shell") and its state.

    Raises:
        TypeError: If a row is not a string.
    """
    text = "\n".join(lines)
    agent = "Codex" if _CODEX.search(text) else "Claude Code" if _CLAUDE.search(text) else "a shell"
    if _WORKING.search(text):
        return agent, AgentState.WORKING
    if _CLAUDE_FINISHED.search(text):
        return "Claude Code", AgentState.FINISHED
    return agent, AgentState.UNCLEAR


class OrcaSource:
    """Reads Orca's terminals and worktrees through its CLI."""

    def __init__(self, settings: ContextSettings) -> None:
        """Create the source.

        Args:
            settings: Supplies the executable, the timeout, and the tail length.

        Raises:
            TypeError: If ``settings`` is not a :class:`ContextSettings`.
        """
        self._settings = settings

    async def _json(self, command: tuple[str, ...], flags: list[str]) -> dict:
        """Run one Orca command and return its ``result`` object.

        Args:
            command: The command words.
            flags: Flags to pass; ``--json`` is added.

        Returns:
            The decoded ``result``.

        Raises:
            SourceUnavailableError: If Orca fails or answers with something
                that is not the expected JSON.
            kairos.context.errors.CommandRefusedError: If the command is not
                read-only.
        """
        raw = await run_orca(
            self._settings.orca_bin,
            command,
            [*flags, "--json"],
            timeout_s=self._settings.command_timeout_s,
        )
        try:
            return json.loads(raw)["result"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.exception("orca %s returned unexpected output", " ".join(command))
            raise SourceUnavailableError("Orca answered in a form Kairos cannot read") from exc

    async def terminals(self) -> list[Terminal]:
        """List the live terminals, most recently active first.

        Returns:
            The terminals Orca manages on this machine.

        Raises:
            SourceUnavailableError: If Orca cannot be reached.
        """
        result = await self._json(("terminal", "list"), [])
        listed = [
            Terminal(
                handle=item["handle"],
                worktree=Path(item.get("worktreePath") or "/"),
                branch=(item.get("branch") or "").removeprefix("refs/heads/"),
                title=item.get("title") or "",
                last_output_at=(
                    datetime.fromtimestamp(int(item["lastOutputAt"]) / _MS_PER_S, tz=UTC)
                    if item.get("lastOutputAt")
                    else None
                ),
            )
            for item in result.get("terminals", [])
            if item.get("handle")
        ]
        epoch = datetime.fromtimestamp(0, tz=UTC)
        return sorted(listed, key=lambda t: t.last_output_at or epoch, reverse=True)

    async def worktrees(self) -> list[Path]:
        """List the folders of every worktree Orca knows.

        Returns:
            Worktree folders.

        Raises:
            SourceUnavailableError: If Orca cannot be reached.
        """
        result = await self._json(("worktree", "list"), [])
        return [Path(item["path"]) for item in result.get("worktrees", []) if item.get("path")]

    async def screen(self, terminal: Terminal) -> Screen:
        """Read one terminal's rendered screen.

        Args:
            terminal: The terminal to read.

        Returns:
            The screen's trailing rows, with the agent and state read off the
            whole screen.

        Raises:
            SourceUnavailableError: If Orca cannot be reached.
        """
        result = await self._json(("terminal", "read"), ["--terminal", terminal.handle, "--screen"])
        rows = [row.rstrip() for row in result.get("terminal", {}).get("tail", [])]
        agent, state = classify(rows)
        # Rules and prompts drawn with box characters say nothing when read aloud.
        worded = [row for row in rows if any(char.isalnum() for char in row)]
        kept = worded[-self._settings.terminal_tail_lines :]
        return Screen(terminal=terminal, agent=agent, state=state, lines=tuple(kept))

    async def chats(self) -> list[OrcaChat]:
        """List the agent conversations Orca knows, most recently active first.

        Returns:
            Chats and terminal agents alike, each with its Orca session id.

        Raises:
            SourceUnavailableError: If Orca cannot be reached.
        """
        result = await self._json(("agent", "list"), [])
        listed = [
            OrcaChat(
                session_id=item["orcaSessionId"],
                kind=item.get("kind") or "",
                agent=item.get("agent") or "",
                state=item.get("state") or "",
                worktree=Path((item.get("worktreeId") or "").rpartition("::")[2] or "/"),
                workspace=item.get("workspace") or "",
                title=item.get("title") or "",
                last_message=item.get("lastAssistantMessage") or "",
                updated_at=(
                    datetime.fromtimestamp(int(item["updatedAt"]) / _MS_PER_S, tz=UTC)
                    if item.get("updatedAt")
                    else None
                ),
            )
            for item in result.get("agents", [])
            if item.get("orcaSessionId")
        ]
        epoch = datetime.fromtimestamp(0, tz=UTC)
        return sorted(listed, key=lambda chat: chat.updated_at or epoch, reverse=True)

    async def last_reply(self, chat: OrcaChat) -> str:
        """Read the agent's newest message in a conversation, whole.

        Args:
            chat: The conversation to read.

        Returns:
            The newest assistant message, or empty when the entries read hold none.

        Raises:
            SourceUnavailableError: If Orca cannot be reached.
        """
        limit = str(self._settings.chat_read_entries)
        result = await self._json(("agent", "read"), [chat.ref, "--limit", limit])
        # Entries come oldest first; tool calls sit between messages.
        replies = (
            entry.get("text") or ""
            for entry in reversed(result.get("entries", []))
            if entry.get("kind") == "message" and entry.get("role") == "assistant"
        )
        return next((text.strip() for text in replies if text.strip()), "")

    async def send(self, chat: OrcaChat, text: str) -> str:
        """Send one message into a chat, as if Dean typed it.

        Args:
            chat: The chat to continue.
            text: The message.

        Returns:
            Orca's request id for the send.

        Raises:
            ChatSendError: If Orca refuses the message or cannot confirm it.
            kairos.context.errors.CommandRefusedError: If the chat id or the
                message is not sendable.
        """
        try:
            raw = await send_chat_message(
                self._settings.orca_bin,
                chat.ref,
                text,
                timeout_s=self._settings.command_timeout_s,
            )
        except SourceUnavailableError as exc:
            logger.exception("orca agent send to %s gave no answer", chat.ref)
            raise ChatSendError(f"Orca did not confirm the message ({exc})") from exc
        try:
            answer = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.exception("orca agent send to %s answered in an unreadable form", chat.ref)
            raise ChatSendError("Orca answered the send in a form Kairos cannot read") from exc
        if not answer.get("ok"):
            message = (answer.get("error") or {}).get("message") or "no reason given"
            logger.error("orca refused a message to %s: %s", chat.ref, message)
            raise ChatSendError(f"Orca refused the message: {message}")
        return str(answer.get("id") or "")
