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

from kairos.context.errors import SourceUnavailableError
from kairos.context.runner import run_orca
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
