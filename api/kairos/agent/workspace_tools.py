"""The three lookups the voice model can ask of Dean's workspace (plan 003, G2).

The context plane knows nothing about voice; this module is where its sources
become tools the model can call.

Each reads, says where its answer came from and how old it is, and is redacted
before it is returned. No argument is required: a question rarely names what a
schema would demand, and a required argument makes the model ask for it.
"""

import asyncio
import logging
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kairos.agent.tools import ToolSpeed, VoiceTool
from kairos.context.errors import ContextError
from kairos.context.redact import redact
from kairos.context.registry import Project
from kairos.context.session import ContextSession
from kairos.context.sources.git import RepoState
from kairos.context.sources.orca import AgentState, Screen
from kairos.context.sources.transcripts import SessionDigest
from kairos.context.timewindow import TimeWindow, parse_window

logger = logging.getLogger(__name__)

_SNIPPET_CHARS = 280
# A window ending this recently is "up to now" for reporting uncommitted changes.
_CURRENT_WITHIN = timedelta(minutes=5)
_LINE_CHARS = 160
_PROJECT_ARG = {
    "type": "string",
    "description": "The project, if the person named one. Leave it out otherwise.",
}
_WHEN_ARG = {
    "type": "string",
    "description": "The time the person named, in their words, such as 'yesterday'.",
}
_STATE_WORDS = {
    AgentState.WORKING: "is working right now",
    AgentState.FINISHED: "has finished its last run",
    AgentState.UNCLEAR: "state is unclear from the screen",
}


def ago(when: datetime | None, now: datetime) -> str:
    """Say how long ago something was, in words short enough to speak.

    Args:
        when: The moment, or ``None`` when it is not known.
        now: The present.

    Returns:
        A phrase such as "5 minutes ago" or "yesterday".

    Raises:
        TypeError: If the two datetimes cannot be compared.
    """
    if when is None:
        return "at an unknown time"
    seconds = max((now - when).total_seconds(), 0.0)
    if seconds < 90:
        return "just now"
    if seconds < 5400:
        return f"{round(seconds / 60)} minutes ago"
    if seconds < 86400:
        return f"{round(seconds / 3600)} hours ago"
    days = round(seconds / 86400)
    return "yesterday" if days == 1 else f"{days} days ago"


def _clip(text: str, limit: int) -> str:
    """Flatten text to one line and cut it to a length.

    Args:
        text: The text to shorten.
        limit: Most characters to keep.

    Returns:
        The single-line text, with an ellipsis if it was cut.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[: limit - 1]}…"


class ContextTool(VoiceTool):
    """Shared plumbing for tools that read the context plane."""

    def __init__(self, context: ContextSession) -> None:
        """Create the tool.

        Args:
            context: The session's sources and registry.

        Raises:
            TypeError: If ``context`` is not a :class:`ContextSession`.
        """
        self._context = context

    def _finish(self, lines: list[str]) -> str:
        """Redact and cap a result before it leaves this process.

        Args:
            lines: The result, one item per line.

        Returns:
            The text handed to the voice model.

        Raises:
            TypeError: If a line is not a string.
        """
        text, _ = redact("\n".join(line for line in lines if line))
        limit = self._context.settings.result_max_chars
        return text if len(text) <= limit else f"{text[:limit]}\n(cut short: more was found)"

    def _window(self, said: str | None, default_hours: int | None) -> TimeWindow | None:
        """Work out the time span a lookup covers.

        Args:
            said: The time the model passed, if any.
            default_hours: Hours back to cover when no time was named anywhere,
                or ``None`` for no limit.

        Returns:
            The window, or ``None`` for all time.

        Raises:
            ValueError: Never; the present is always timezone-aware here.
        """
        now = datetime.now().astimezone()
        named = (said and parse_window(said, now)) or parse_window(self._context.transcript, now)
        if named or default_hours is None:
            return named or None
        return TimeWindow(now - timedelta(hours=default_hours), now, f"last {default_hours} hours")


class AgentStatusTool(ContextTool):
    """What the agents in Orca's terminals are doing right now."""

    name = "agent_status"
    description = (
        "Read the live terminals to see what the coding agents (Claude Code, Codex) are doing "
        "right now: working, finished, or unclear. Call this for any question about what an "
        "agent is doing, whether it is done, or whether it is stuck. It shows the present "
        "moment only; for what an agent already did, use recent_work."
    )
    properties = {"project": _PROJECT_ARG}
    speed = ToolSpeed.QUICK

    def _describe(self, screen: Screen, now: datetime) -> str:
        """Render one terminal's screen as a line or two.

        Args:
            screen: The screen that was read.
            now: The present.

        Returns:
            Where it is, what is in it, its state, and its last rows.

        Raises:
            TypeError: If the screen holds non-string rows.
        """
        terminal = screen.terminal
        project = self._context.label(terminal.worktree)
        details = [
            *([f"worktree {terminal.worktree.name}"] if terminal.worktree.name != project else []),
            *([f"branch {terminal.branch}"] if terminal.branch else []),
        ]
        place = f"{project} ({', '.join(details)})" if details else project
        seen = ago(terminal.last_output_at, now)
        if screen.agent == "a shell":
            last = _clip(screen.lines[-1], _LINE_CHARS) if screen.lines else "nothing on screen"
            return f"- {place}: a plain shell, last output {seen}. Last line: {last}"
        tail = " / ".join(_clip(line, _LINE_CHARS) for line in screen.lines[-3:])
        return (
            f"- {place}: {screen.agent} {_STATE_WORDS[screen.state]}, last output {seen}. "
            f"Bottom of its screen: {tail}"
        )

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Read the terminals and say what each agent is doing.

        Args:
            arguments: May carry ``project``.

        Returns:
            One line per terminal read, newest activity first.

        Raises:
            kairos.agent.errors.ToolFailedError: Never; a source failure is
                reported in the result.
        """
        projects = self._context.projects_for(arguments.get("project"))
        try:
            terminals = await self._context.orca.terminals()
            if projects is not None:
                terminals = [t for t in terminals if any(p.owns(t.worktree) for p in projects)]
            chosen = terminals[: self._context.settings.terminal_max_read]
            screens = await asyncio.gather(*(self._context.orca.screen(t) for t in chosen))
        except ContextError as exc:
            logger.exception("agent_status could not read Orca")
            return f"Orca's terminals could not be read: {exc}."
        scope = "every project" if projects is None else projects[0].name
        if not screens:
            return f"From Orca, read just now: no live terminals for {scope}."
        now = datetime.now(UTC)
        left = len(terminals) - len(chosen)
        return self._finish(
            [
                f"From Orca's terminals, read just now, covering {scope}. A screen shows "
                "whether an agent is working, not how a finished run turned out.",
                *(self._describe(screen, now) for screen in screens),
                f"({left} older terminal(s) not read.)" if left else "",
            ]
        )


class RecentWorkTool(ContextTool):
    """What was committed and what the agents did, in a span of time."""

    name = "recent_work"
    description = (
        "Read git and the agents' own session transcripts to see what was done in a span of "
        "time: commits, whether they were pushed, uncommitted changes, and what each agent was "
        "last asked and last said. Call this to catch the person up, for 'what did I do "
        "yesterday', 'what did the agent do', or 'did that get pushed'."
    )
    properties = {"project": _PROJECT_ARG, "when": _WHEN_ARG}
    speed = ToolSpeed.QUICK

    def _git_lines(
        self, project: Project, states: list[RepoState | None], current: bool
    ) -> list[str]:
        """Render the git state of a project's repositories.

        Args:
            project: The project.
            states: One state per repository; ``None`` where git could not read it.
            current: Whether the window reaches the present. Uncommitted
                changes describe now, so they are only reported then.

        Returns:
            Lines describing branches, sync state, and commits in the window.

        Raises:
            TypeError: If a state is not a :class:`RepoState`.
        """
        lines: list[str] = []
        for state in (state for state in states if state is not None):
            uncommitted = state.uncommitted if current else 0
            if not state.commits and not uncommitted:
                continue
            dirty = f", {uncommitted} uncommitted change(s) now" if uncommitted else ""
            lines.append(f"- {project.name} git ({state.repo.name}): {state.branch_line}{dirty}.")
            lines.extend(
                f"  - {commit.when.astimezone():%a %H:%M} {commit.short_hash} "
                f"{_clip(commit.subject, _LINE_CHARS)}"
                for commit in state.commits
            )
        return lines

    def _session_lines(self, sessions: list[SessionDigest], now: datetime) -> list[str]:
        """Render how recent agent sessions ended.

        Args:
            sessions: Session digests, newest first.
            now: The present.

        Returns:
            One line per session: who, where, when, last ask, last reply.

        Raises:
            TypeError: If a digest holds non-string text.
        """
        return [
            f"- {self._context.label(s.cwd)} {s.agent} session, {ago(s.last_activity, now)}. "
            f"Last asked: {_clip(s.last_user, _SNIPPET_CHARS) or '(nothing typed)'} "
            f"Agent's last reply: {_clip(s.last_assistant, _SNIPPET_CHARS) or '(none yet)'}"
            for s in sessions
        ]

    async def _repo_state(self, repo: Path, window: TimeWindow) -> RepoState | None:
        """Read one repository, tolerating folders that are not repositories.

        Args:
            repo: The folder to read.
            window: The time span.

        Returns:
            The state, or ``None`` if git could not read the folder.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        try:
            return await self._context.git.state(
                repo,
                since=window.since,
                until=window.until,
                limit=self._context.settings.recent_commits_per_project,
            )
        except ContextError:
            logger.debug("git could not read %s; left out", repo)
            return None

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Gather commits and agent sessions for a span of time.

        Args:
            arguments: May carry ``project`` and ``when``.

        Returns:
            Git state per project, then how each recent agent session ended.

        Raises:
            kairos.agent.errors.ToolFailedError: Never; a source failure is
                reported in the result.
        """
        settings = self._context.settings
        window = self._window(arguments.get("when"), settings.recent_window_hours)
        named = self._context.projects_for(arguments.get("project"))
        projects = named if named is not None else self._context.registry.projects
        repos = [(project, path) for project in projects for path in project.paths]
        roots = None if named is None else [path for _, path in repos]
        states, sessions = await asyncio.gather(
            asyncio.gather(*(self._repo_state(path, window) for _, path in repos)),
            self._sessions(roots, window),
        )
        by_project: dict[str, list[RepoState | None]] = {}
        for (project, _), state in zip(repos, states, strict=True):
            by_project.setdefault(project.name, []).append(state)
        current = datetime.now(UTC) - window.until < _CURRENT_WITHIN
        git_lines = [
            line
            for project in projects
            for line in self._git_lines(project, by_project.get(project.name, []), current)
        ]
        kept = sessions[: settings.recent_sessions_per_project * max(len(projects), 1)]
        scope = "every project" if named is None else named[0].name
        span = f"{window.label} ({window.since:%a %H:%M} to {window.until:%a %H:%M})"
        if not git_lines and not kept:
            return f"From git and agent transcripts, {span}, {scope}: nothing was found."
        return self._finish(
            [
                f"From git and the agents' transcripts, read just now, covering {scope}, {span}.",
                *git_lines,
                *self._session_lines(kept, datetime.now(UTC)),
            ]
        )

    async def _sessions(self, roots: list[Path] | None, window: TimeWindow) -> list[SessionDigest]:
        """Read recent agent sessions, tolerating an unreadable transcript folder.

        Args:
            roots: Project folders, or ``None`` for every project.
            window: The time span.

        Returns:
            Session digests, newest first; empty if the folders cannot be read.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        try:
            return await self._context.transcripts.recent(
                roots, since=window.since, until=window.until
            )
        except OSError:
            logger.exception("agent transcripts could not be listed")
            return []


class MemorySearchTool(ContextTool):
    """What was decided or learned earlier, from Claude Mem's summaries."""

    name = "search_memory"
    description = (
        "Search the long-term record of past work sessions for what was decided, learned, or "
        "done about a topic. Call this for 'what did we decide about', 'where did we land on', "
        "'why did we', 'remind me', or a half-remembered name. The records are summaries "
        "written by a model, not the original text."
    )
    properties = {
        "query": {
            "type": "string",
            "description": "The topic, in a few words. Leave it out to use what was just said.",
        },
        "project": _PROJECT_ARG,
        "when": _WHEN_ARG,
    }
    speed = ToolSpeed.QUICK

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Search memory for the topic and return the nearest records.

        Args:
            arguments: May carry ``query``, ``project`` and ``when``.

        Returns:
            The best few records, each with its kind, project, and age.

        Raises:
            kairos.agent.errors.ToolFailedError: Never; a source failure is
                reported in the result.
        """
        question = (arguments.get("query") or "").strip() or self._context.transcript
        window = self._window(arguments.get("when"), None)
        projects = self._context.projects_for(arguments.get("project"))
        try:
            hits = await self._context.memory.search(
                question,
                since=window.since if window else None,
                until=window.until if window else None,
            )
        except ContextError as exc:
            logger.exception("search_memory could not read Claude Mem")
            return f"The memory store could not be searched: {exc}."
        if projects is not None:
            hits = [hit for hit in hits if any(p.has_memory_label(hit.label) for p in projects)]
        scope = "every project" if projects is None else projects[0].name
        chosen = hits[: self._context.settings.memory_max_results]
        if not chosen:
            return f"From Claude Mem, covering {scope}: nothing matched {question!r}."
        now = datetime.now(UTC)
        return self._finish(
            [
                f"From Claude Mem, covering {scope}. These are summaries a model wrote about "
                "past sessions, not the original text.",
                *(
                    f"- {hit.kind} in {hit.label or 'an unlabeled project'}, "
                    f"{ago(hit.when, now)}: {_clip(hit.title, _LINE_CHARS)}. "
                    f"{_clip(hit.body, _SNIPPET_CHARS)}"
                    for hit in chosen
                ),
            ]
        )


def context_tools(context: ContextSession) -> list[VoiceTool]:
    """Build the tools that read the context plane.

    Args:
        context: The session's sources and registry.

    Returns:
        The status, recent-work, and memory tools.

    Raises:
        TypeError: If ``context`` is not a :class:`ContextSession`.
    """
    return [AgentStatusTool(context), RecentWorkTool(context), MemorySearchTool(context)]
