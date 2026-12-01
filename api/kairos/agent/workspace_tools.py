"""The three lookups the voice model can ask of Dean's workspace (plan 003, G2).

The context plane knows nothing about voice; this module is where its sources
become tools the model can call.

Each reads, says where its answer came from and how old it is, and is redacted
before it is returned. No argument is required: a question rarely names what a
schema would demand, and a required argument makes the model ask for it.
"""

import asyncio
import logging
import re
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from kairos.agent.tools import ToolSpeed, VoiceTool
from kairos.context.errors import ContextError
from kairos.context.redact import redact
from kairos.context.registry import Project
from kairos.context.session import ContextSession, Scope
from kairos.context.sources.claude_mem import MemoryHit
from kairos.context.sources.git import RepoState
from kairos.context.sources.orca import AgentState, Screen
from kairos.context.sources.transcripts import ChatPassage, SessionDigest
from kairos.context.text import search_terms, words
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
# Questions each tool can answer from the words alone, so its read can start
# alongside the readers (plan 003, decision 2). Kept narrow: declining is free.
_STATUS_QUESTION = re.compile(
    r"\b(?:agents?|claude|codex|terminals?|sessions?)\b.*\b(?:doing|up to|working|done|"
    r"finished|stuck|waiting|status|going)\b"
    r"|\bis (?:it|that|he|she|claude|codex) (?:done|finished|still|stuck)\b"
    r"|\bwhat(?:'s| is) (?:running|going on)\b"
)
_WORK_QUESTION = re.compile(
    r"\bwhat (?:did|have|was) (?:i|we|it|he|claude|codex|the agent)\b.*\b(?:do|doing|done|"
    r"work|working|worked|ship|shipped|change|changed|get done)\b"
    r"|\bcatch me up\b|\bwhat happened\b"
    r"|\b(?:get|got|been) (?:pushed|committed|merged)\b"
)
_MEMORY_QUESTION = re.compile(
    r"\bwhat did (?:we|i) decide\b|\bwhere did (?:we|i) land\b|\bwhy did (?:we|i)\b"
    r"|\bremind me\b|\bwhat was (?:the|that)\b|\bwhat did \w+ (?:want|say|ask)\b"
    r"|\bhow (?:are|is) (?:we|it|that|things) (?:doing|going|coming)\b"
    r"|\bwhere (?:are|is) (?:we|it|that) (?:on|with|at)\b|\b(?:status|progress) (?:of|on)\b"
)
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

    def _window(self, when: str | None, said: str, default_hours: int | None) -> TimeWindow | None:
        """Work out the time span a lookup covers.

        Args:
            when: The time the model passed, if any.
            said: The words the lookup is answering.
            default_hours: Hours back to cover when no time was named anywhere,
                or ``None`` for no limit.

        Returns:
            The window, or ``None`` for all time.

        Raises:
            ValueError: Never; the present is always timezone-aware here.
        """
        now = datetime.now().astimezone()
        named = (when and parse_window(when, now)) or parse_window(said, now)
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
        said = self._context.transcript
        return await self._lookup(self._context.scope(arguments.get("project"), said))

    async def prefetch(self, transcript: str) -> str | None:
        """Read the terminals up front when the question is plainly about agents.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            The status read, or ``None`` when the words do not ask for one.

        Raises:
            asyncio.CancelledError: If the turn is abandoned.
        """
        if not _STATUS_QUESTION.search(transcript.lower()):
            return None
        return await self._lookup(self._context.scope(None, transcript))

    async def _lookup(self, scope: Scope) -> str:
        """Read the terminals in scope and describe each.

        Args:
            scope: The projects to cover and how they were chosen.

        Returns:
            One line per terminal read, newest activity first.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        projects = scope.projects
        try:
            terminals = await self._context.orca.terminals()
            if projects is not None:
                terminals = [t for t in terminals if any(p.owns(t.worktree) for p in projects)]
            chosen = terminals[: self._context.settings.terminal_max_read]
            screens = await asyncio.gather(*(self._context.orca.screen(t) for t in chosen))
        except ContextError as exc:
            logger.exception("agent_status could not read Orca")
            return f"Orca's terminals could not be read: {exc}."
        if not screens:
            return f"From Orca, read just now: no live terminals for {scope.names}. {scope.said}"
        now = datetime.now(UTC)
        left = len(terminals) - len(chosen)
        return self._finish(
            [
                f"From Orca's terminals, read just now, covering {scope.names}. {scope.said} "
                "A screen shows whether an agent is working, not how a finished run turned out.",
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
        # The last reply is where an agent reports how far it got, so more of it is kept.
        reply_chars = self._context.settings.transcript_reply_chars
        return [
            f"- {self._context.label(s.cwd)} {s.agent} session, {ago(s.last_activity, now)}. "
            f"Last asked: {_clip(s.last_user, _SNIPPET_CHARS) or '(nothing typed)'} "
            f"Agent's last reply: {_clip(s.last_assistant, reply_chars) or '(none yet)'}"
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
        said = self._context.transcript
        scope = self._context.scope(arguments.get("project"), said)
        return await self._lookup(scope, arguments.get("when"), said)

    async def prefetch(self, transcript: str) -> str | None:
        """Read recent work up front when the question plainly asks what was done.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            The recent-work read, or ``None`` when the words do not ask for one.

        Raises:
            asyncio.CancelledError: If the turn is abandoned.
        """
        if not _WORK_QUESTION.search(transcript.lower()):
            return None
        return await self._lookup(self._context.scope(None, transcript), None, transcript)

    async def _lookup(self, scope: Scope, when: str | None, said: str) -> str:
        """Gather commits and agent sessions for the scope and the time span.

        Args:
            scope: The projects to cover and how they were chosen.
            when: The time the model passed, if any.
            said: The words the lookup is answering.

        Returns:
            Git state per project, then how each recent agent session ended.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        settings = self._context.settings
        window = self._window(when, said, settings.recent_window_hours)
        named = scope.projects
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
        span = f"{window.label} ({window.since:%a %H:%M} to {window.until:%a %H:%M})"
        if not git_lines and not kept:
            return (
                f"From git and agent transcripts, {span}, {scope.names}: nothing was found. "
                f"{scope.said}"
            )
        return self._finish(
            [
                f"From git and the agents' transcripts, read just now, covering {scope.names}, "
                f"{span}. {scope.said}",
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
    """What was decided, learned or done about a topic: the agents' chats, then Claude Mem."""

    name = "search_memory"
    description = (
        "Search past work for what was decided, learned, or done about a topic, and how far "
        "it has got. Reads the coding agents' own chats (the original text) and the long-term "
        "summaries of past sessions. Call this for 'how are we doing with', 'where are we on', "
        "'what did we decide about', 'why did we', 'remind me', or a half-remembered name."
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
        said = self._context.transcript
        question = (arguments.get("query") or "").strip() or said
        scope = self._context.scope(arguments.get("project"), said)
        return await self._lookup(scope, question, arguments.get("when"), said)

    async def prefetch(self, transcript: str) -> str | None:
        """Search memory up front when the question plainly asks what was decided.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            The memory read, or ``None`` when the words do not ask for one.

        Raises:
            asyncio.CancelledError: If the turn is abandoned.
        """
        if not _MEMORY_QUESTION.search(transcript.lower()):
            return None
        scope = self._context.scope(None, transcript)
        return await self._lookup(scope, transcript, None, transcript)

    async def _lookup(self, scope: Scope, question: str, when: str | None, said: str) -> str:
        """Search the agents' chats and Claude Mem within the scope and the time span.

        Args:
            scope: The projects to cover and how they were chosen.
            question: The topic to search for.
            when: The time the model passed, if any.
            said: The words the lookup is answering.

        Returns:
            The best few chat passages, then the best few memory records,
            each with its project and age.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        window = self._window(when, said, None)
        (terms, passages), memory = await asyncio.gather(
            self._chats(scope, question, window), self._memory(scope, question, window)
        )
        now = datetime.now(UTC)
        passage_chars = self._context.settings.transcript_passage_chars
        lines = [f"Covering {scope.names}. {scope.said}"]
        if passages:
            lines.append("From the coding agents' own chats, the original text:")
            lines.extend(
                f"- {self._context.label(passage.cwd)} {passage.agent} chat, "
                f"{ago(passage.when, now)}, "
                f"{'Dean wrote' if passage.role == 'user' else 'the agent wrote'}: "
                f"{_excerpt(passage.text, terms, passage_chars)}"
                for passage in passages
            )
        if isinstance(memory, str):
            lines.append(memory)
        elif memory:
            lines.append("From Claude Mem, summaries a model wrote about past sessions:")
            lines.extend(
                f"- {hit.kind} in {hit.label or 'an unlabeled project'}, "
                f"{ago(hit.when, now)}: {_clip(hit.title, _LINE_CHARS)}. "
                f"{_clip(hit.body, _SNIPPET_CHARS)}"
                for hit in memory
            )
        if not passages and not memory:
            lines.append(f"Neither the agents' chats nor Claude Mem matched {question!r}.")
        return self._finish(lines)

    async def _chats(
        self, scope: Scope, question: str, window: TimeWindow | None
    ) -> tuple[list[str], list[ChatPassage]]:
        """Search the agents' own chats for the topic.

        Args:
            scope: The projects to cover.
            question: The topic to search for.
            window: The time span, or ``None`` for the default look-back.

        Returns:
            The terms searched for, and the best passages, no more than half
            of them from any one chat.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        settings = self._context.settings
        projects = scope.projects
        # Once the project is chosen, its own name matches everything in its chats.
        drop = frozenset(
            word
            for project in projects or []
            for name in (project.name, *project.aliases)
            for word in words(name)
        )
        terms = search_terms(question, drop)
        roots = None if projects is None else [path for p in projects for path in p.paths]
        until = window.until if window else datetime.now(UTC)
        since = window.since if window else until - timedelta(days=settings.transcript_search_days)
        try:
            found = await self._context.transcripts.search(roots, terms, since=since, until=until)
        except OSError:
            logger.exception("agent chats could not be searched")
            return terms, []
        wanted = settings.transcript_search_results
        per_chat = max(1, wanted // 2)
        taken: Counter[str] = Counter()
        chosen: list[ChatPassage] = []
        for passage in found:
            if len(chosen) == wanted:
                break
            if taken[passage.session] < per_chat:
                taken[passage.session] += 1
                chosen.append(passage)
        return terms, chosen

    async def _memory(
        self, scope: Scope, question: str, window: TimeWindow | None
    ) -> list[MemoryHit] | str:
        """Search Claude Mem's summaries for the topic.

        Args:
            scope: The projects to cover.
            question: The topic to search for.
            window: The time span, or ``None`` for all time.

        Returns:
            The best few records, or a sentence saying the store could not be read.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        try:
            hits = await self._context.memory.search(
                question,
                since=window.since if window else None,
                until=window.until if window else None,
            )
        except ContextError as exc:
            logger.exception("search_memory could not read Claude Mem")
            return f"Claude Mem could not be searched: {exc}."
        projects = scope.projects
        if projects is not None:
            hits = [hit for hit in hits if any(p.has_memory_label(hit.label) for p in projects)]
        return hits[: self._context.settings.memory_max_results]


def _excerpt(text: str, terms: list[str], limit: int) -> str:
    """Cut a passage down around the first place it uses a search term.

    Args:
        text: The message.
        terms: Lowercase search terms.
        limit: Most characters to keep.

    Returns:
        One line of at most ``limit`` characters, marked where it was cut.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    lowered = flat.lower()
    hits = [index for index in (lowered.find(term) for term in terms) if index >= 0]
    first = min(hits, default=0)
    # Open from the top when the match is near it; else a little before it, on a word.
    start = 0 if first < limit // 2 else flat.find(" ", first - limit // 4) + 1
    piece = flat[start : start + limit]
    return f"{'…' if start else ''}{piece}{'…' if start + limit < len(flat) else ''}"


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
