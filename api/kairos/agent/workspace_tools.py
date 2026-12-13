"""The three lookups the voice model can ask of Dean's workspace (plan 003, G2).

The context plane knows nothing about voice; this module is where its sources
become tools the model can call.

Each reads, says where its answer came from and how old it is, and is redacted
before it is returned. No argument is required: a question rarely names what a
schema would demand, and a required argument makes the model ask for it.

One tool here writes, when switched on: continue_chat sends a message into an
Orca chat, and only one the person has heard about and answered since.
"""

import asyncio
import logging
import re
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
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
from kairos.context.sources.orca import AgentState, OrcaChat, Screen
from kairos.context.sources.transcripts import ChatPassage, SessionDigest
from kairos.context.text import search_terms, words
from kairos.context.timewindow import TimeWindow, parse_window

logger = logging.getLogger(__name__)

_SNIPPET_CHARS = 280
# Refs older than this many shown messages are forgotten; a conversation rarely goes back.
_SHELF_CAPACITY = 200
# Room for read_chat's opening line on top of the message itself.
_READ_HEADER_ALLOWANCE = 400
# Opening characters compared to tell which Orca chat a shown message came from.
_CHAT_MATCH_CHARS = 60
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


@dataclass(frozen=True)
class HeldMessage:
    """An agent message the conversation has been shown part of."""

    cwd: Path
    agent: str
    when: datetime
    text: str


class MessageShelf:
    """The agent messages shown in this conversation, each under a short reference.

    A result shows part of a message; read_chat takes the reference back and
    returns that exact message whole, with no second search to get it wrong.
    """

    def __init__(self) -> None:
        """Create an empty shelf.

        Raises:
            TypeError: Never.
        """
        self._held: OrderedDict[str, HeldMessage] = OrderedDict()
        self._count = 0

    def put(self, message: HeldMessage) -> str:
        """Keep a message and give it a reference.

        Args:
            message: The message shown.

        Returns:
            Its reference, such as ``m3``.

        Raises:
            TypeError: Never.
        """
        self._count += 1
        ref = f"m{self._count}"
        self._held[ref] = message
        while len(self._held) > _SHELF_CAPACITY:
            self._held.popitem(last=False)
        return ref

    def get(self, ref: str) -> HeldMessage | None:
        """Find a message by its reference.

        Args:
            ref: A reference a result showed.

        Returns:
            The message, or ``None`` if the reference is unknown or too old.

        Raises:
            TypeError: Never.
        """
        return self._held.get(ref.strip().lower())


class ContextTool(VoiceTool):
    """Shared plumbing for tools that read the context plane."""

    def __init__(self, context: ContextSession, shelf: MessageShelf | None = None) -> None:
        """Create the tool.

        Args:
            context: The session's sources and registry.
            shelf: Where shown agent messages are kept for read_chat; shared
                by the tools of one conversation.

        Raises:
            TypeError: If ``context`` is not a :class:`ContextSession`.
        """
        self._context = context
        self._shelf = shelf or MessageShelf()

    def _hold(self, cwd: Path, agent: str, when: datetime, text: str) -> str:
        """Keep a message that is about to be shown in part.

        Args:
            cwd: The chat's working folder.
            agent: Which coding agent's chat it is.
            when: When it was written.
            text: The whole message.

        Returns:
            Its reference.

        Raises:
            TypeError: Never.
        """
        return self._shelf.put(HeldMessage(cwd=cwd, agent=agent, when=when, text=text))

    def _finish(self, lines: list[str], limit: int | None = None) -> str:
        """Redact and cap a result before it leaves this process.

        Args:
            lines: The result, one item per line.
            limit: Cap for this result; the configured result cap when ``None``.

        Returns:
            The text handed to the voice model.

        Raises:
            TypeError: If a line is not a string.
        """
        text, _ = redact("\n".join(line for line in lines if line))
        limit = limit or self._context.settings.result_max_chars
        return text if len(text) <= limit else f"{text[:limit]}\n(cut short: more was found)"

    async def _search_chats(
        self, scope: Scope, question: str, window: TimeWindow | None
    ) -> tuple[list[str], list[ChatPassage]]:
        """Search the agents' own chats in the scope, best passages first.

        Args:
            scope: The projects to cover.
            question: The topic to search for.
            window: The time span, or ``None`` for the default look-back.

        Returns:
            The terms searched for, and every matching passage, ranked.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        settings = self._context.settings
        terms = search_terms(question, self._project_words(scope))
        until = window.until if window else datetime.now(UTC)
        since = window.since if window else until - timedelta(days=settings.transcript_search_days)
        try:
            found = await self._context.transcripts.search(
                self._roots(scope), terms, since=since, until=until
            )
        except OSError:
            logger.exception("agent chats could not be searched")
            return terms, []
        return terms, found

    @staticmethod
    def _project_words(scope: Scope) -> frozenset[str]:
        """List the words of the scope's project names, to leave out of a search.

        Once the project is chosen, its own name matches everything in its chats.

        Args:
            scope: The projects covered.

        Returns:
            The lowercase words of every covered project's name and aliases.

        Raises:
            TypeError: If a project's name is not a string.
        """
        return frozenset(
            word
            for project in scope.projects or []
            for name in (project.name, *project.aliases)
            for word in words(name)
        )

    @staticmethod
    def _roots(scope: Scope) -> list[Path] | None:
        """List the folders of the projects in scope.

        Args:
            scope: The projects to cover.

        Returns:
            Their folders, or ``None`` when every project is in scope.

        Raises:
            TypeError: If a project's paths are not paths.
        """
        if scope.projects is None:
            return None
        return [path for project in scope.projects for path in project.paths]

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
            f"Agent's last reply{self._ref(s)}: "
            f"{_clip(s.last_assistant, reply_chars) or '(none yet)'}"
            for s in sessions
        ]

    def _ref(self, session: SessionDigest) -> str:
        """Shelve a session's last reply and say its reference.

        Args:
            session: The session about to be shown.

        Returns:
            `` [ref mN]``, or empty when there is no reply to read.

        Raises:
            TypeError: Never.
        """
        if not session.last_assistant:
            return ""
        ref = self._hold(session.cwd, session.agent, session.last_activity, session.last_assistant)
        return f" [ref {ref}]"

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
                f"{span}. {scope.said} Replies are cut to their opening; read_chat with a ref "
                "reads one whole. Never say a ref aloud.",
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
            lines.append(
                "From the coding agents' own chats: excerpts of the original text. "
                "read_chat with a ref gives that message whole. Never say a ref aloud."
            )
            lines.extend(
                f"- {self._context.label(passage.cwd)} {passage.agent} chat, "
                f"{ago(passage.when, now)}, "
                f"{'Dean wrote' if passage.role == 'user' else 'the agent wrote'}"
                f" [ref {self._hold(passage.cwd, passage.agent, passage.when, passage.text)}]: "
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
        terms, found = await self._search_chats(scope, question, window)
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


class ChatReadTool(ContextTool):
    """One agent message read whole, for when an excerpt leaves out what was asked."""

    name = "read_chat"
    description = (
        "Read one message from a coding agent's chat in full, not an excerpt: usually the "
        "agent's report on a piece of work, with its lists of what was done and what is left. "
        "Call this when another result is cut short, or mentions a list, step, or detail you "
        "cannot see. Pass the ref shown next to that message. Without a ref, it picks the "
        "newest agent message that closely matches the topic."
    )
    properties = {
        "ref": {
            "type": "string",
            "description": "The ref shown next to the message in an earlier result, such as m3.",
        },
        "topic": {
            "type": "string",
            "description": "What the message is about, in a few words. Leave it out to use "
            "what was just said.",
        },
        "project": _PROJECT_ARG,
    }
    speed = ToolSpeed.QUICK

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Return a shown agent message whole, or find one by topic.

        Args:
            arguments: May carry ``ref``, ``topic`` and ``project``.

        Returns:
            The message, with its project, agent, and age.

        Raises:
            kairos.agent.errors.ToolFailedError: Never; a source failure is
                reported in the result.
        """
        said = self._context.transcript
        scope = self._context.scope(arguments.get("project"), said)
        held = self._shelf.get(str(arguments.get("ref") or ""))
        if held is not None:
            return self._render(scope, held.cwd, held.agent, held.when, held.text, "shown")
        topic = (arguments.get("topic") or "").strip() or said
        _, found = await self._search_chats(scope, topic, None)
        agent_messages = [passage for passage in found if passage.role == "assistant"]
        floor = self._context.settings.transcript_relevance_floor
        # Near enough to the best match counts; among those, the newest report is the live one.
        near = [p for p in agent_messages if p.score >= floor * agent_messages[0].score]
        best = max(near, key=lambda passage: passage.when) if near else None
        if best is not None:
            return self._render(scope, best.cwd, best.agent, best.when, best.text, "matched")
        newest = await self._newest(scope)
        if newest is None:
            return f"No agent chat in {scope.names} matched {topic!r}, and none is recent."
        return self._render(
            scope, newest.cwd, newest.agent, newest.last_activity, newest.last_assistant, "newest"
        )

    async def _newest(self, scope: Scope) -> SessionDigest | None:
        """Find the most recently active agent chat in the scope.

        Args:
            scope: The projects to cover.

        Returns:
            Its digest, or ``None`` when no chat is recent enough or none has a reply.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        until = datetime.now(UTC)
        since = until - timedelta(days=self._context.settings.transcript_search_days)
        try:
            digests = await self._context.transcripts.recent(
                self._roots(scope), since=since, until=until
            )
        except OSError:
            logger.exception("agent transcripts could not be listed")
            return None
        return next((digest for digest in digests if digest.last_assistant), None)

    def _render(
        self, scope: Scope, cwd: Path, agent: str, when: datetime, text: str, how: str
    ) -> str:
        """Present one message whole, trimmed in the middle if it is very long.

        Args:
            scope: The projects covered, for the opening line.
            cwd: The chat's working folder.
            agent: Which coding agent wrote it.
            when: When it was written.
            text: The message.
            how: ``shown`` when its ref picked it, ``matched`` when the topic
                did, ``newest`` when nothing matched.

        Returns:
            The result handed to the voice model.

        Raises:
            TypeError: If ``text`` is not a string.
        """
        limit = self._context.settings.transcript_read_chars
        picked = {
            "shown": "you were shown part of",
            "matched": "is the newest close match for the topic",
            "newest": "is the newest (nothing matched the topic)",
        }[how]
        age = ago(when, datetime.now(UTC))
        return self._finish(
            [
                f"From the {self._context.label(cwd)} {agent} chat, {age}: "
                f"the agent's message that {picked}, in full. {scope.said}",
                _head_and_tail(text, limit),
            ],
            limit=limit + _READ_HEADER_ALLOWANCE,
        )


@dataclass(frozen=True)
class ChatDraft:
    """A message Kairos has proposed for an Orca chat, and the turn it was proposed in."""

    chat: OrcaChat
    turn: int
    message: str


class ContinueChatTool(ContextTool):
    """Continue one of the person's Orca chats with a message they have heard and agreed to."""

    name = "continue_chat"
    description = (
        "Send a message into one of the person's coding-agent chats in Orca, continuing that "
        "conversation as if they typed it. Use it when they answer something an agent asked, or "
        "say what an agent should do next. Two steps. First call with send false: it finds the "
        "chat and returns the agent's latest message in full, so you can ask about everything it "
        "left open; nothing is sent. In a later turn, once they have answered or said to send it "
        "as is, call with send true and the final message."
    )
    properties = {
        "ref": {
            "type": "string",
            "description": "The ref shown next to that agent's message in an earlier result, "
            "such as m3. The surest way to pick the chat.",
        },
        "topic": {
            "type": "string",
            "description": "What the chat is about, in a few words, when there is no ref.",
        },
        "project": _PROJECT_ARG,
        "message": {
            "type": "string",
            "description": "The message, written as the person would type it to the agent: "
            "plain, complete, first person, with every answer they gave.",
        },
        "send": {
            "type": "boolean",
            "description": "false to find the chat and draft; true to send the drafted chat "
            "the final message.",
        },
    }
    speed = ToolSpeed.QUICK

    def __init__(self, context: ContextSession, shelf: MessageShelf | None = None) -> None:
        """Create the tool with nothing drafted.

        Args:
            context: The session's sources and registry.
            shelf: Shown agent messages, so a ref picks the chat it came from.

        Raises:
            TypeError: If ``context`` is not a :class:`ContextSession`.
        """
        super().__init__(context, shelf)
        self._draft: ChatDraft | None = None

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Draft a message for a chat, or send the one drafted in an earlier turn.

        Args:
            arguments: May carry ``ref``, ``topic``, ``project``, ``message``
                and ``send``.

        Returns:
            The chat and its agent's latest message when drafting; whether it
            was sent when sending.

        Raises:
            kairos.agent.errors.ToolFailedError: Never; a source failure is
                reported in the result.
        """
        message = str(arguments.get("message") or "").strip()
        if str(arguments.get("send")).lower() == "true":
            return await self._send(message)
        return await self._propose(arguments, message)

    def _place(self, chat: OrcaChat) -> str:
        """Name a chat the way it can be said aloud.

        Args:
            chat: The chat.

        Returns:
            Its project, agent, title, workspace, and how recently it was active.

        Raises:
            TypeError: Never.
        """
        return (
            f"the {self._context.label(chat.worktree)} {chat.agent.capitalize()} chat "
            f"titled {_clip(chat.title, _LINE_CHARS)!r} (workspace {chat.workspace}, "
            f"active {ago(chat.updated_at, datetime.now(UTC))})"
        )

    def _pick(
        self, chats: list[OrcaChat], arguments: Mapping[str, Any]
    ) -> tuple[OrcaChat | None, str]:
        """Choose the chat a message is for: by the shown message, else by topic.

        Args:
            chats: Every conversation Orca knows, newest first.
            arguments: May carry ``ref``, ``topic`` and ``project``.

        Returns:
            The chat, or ``None`` when none is in scope, and how it was chosen.

        Raises:
            AttributeError: If an argument is not a string.
        """
        held = self._shelf.get(str(arguments.get("ref") or ""))
        if held is not None:
            chat = _chat_for_message(chats, held)
            if chat is not None:
                return chat, "as the chat the message you were shown came from"
        scope = self._context.scope(arguments.get("project"), self._context.transcript)
        projects = scope.projects
        in_scope = [
            chat
            for chat in chats
            if chat.sendable and (projects is None or any(p.owns(chat.worktree) for p in projects))
        ]
        if not in_scope:
            return None, f"no Orca chat in {scope.names}"
        topic = str(arguments.get("topic") or "").strip() or self._context.transcript
        terms = search_terms(topic, self._project_words(scope))
        scores = [
            sum(term in f"{c.title} {c.workspace} {c.last_message}".lower() for term in terms)
            for c in in_scope
        ]
        best = max(scores)
        if best == 0:
            return in_scope[0], (
                f"as the newest chat in {scope.names}; none matched {topic!r}, so make sure it "
                "is the one they mean"
            )
        return in_scope[
            scores.index(best)
        ], f"as the chat in {scope.names} that best matches {topic!r}"

    async def _propose(self, arguments: Mapping[str, Any], message: str) -> str:
        """Find the chat, read its agent's latest message, and hold the draft.

        Args:
            arguments: May carry ``ref``, ``topic`` and ``project``.
            message: The message as drafted so far; may be empty.

        Returns:
            Where the message would go, what to ask before sending, and the
            agent's latest message whole.

        Raises:
            asyncio.CancelledError: If the lookup is interrupted.
        """
        try:
            chats = await self._context.orca.chats()
        except ContextError as exc:
            logger.exception("continue_chat could not list Orca's chats")
            return f"Orca's chats could not be listed: {exc}. Nothing was sent."
        chat, how = self._pick(chats, arguments)
        if chat is None:
            return f"There is {how}. Nothing was sent; ask which chat they mean."
        place = self._place(chat)
        if not chat.sendable:
            return (
                f"That message came from {place}, an agent in a terminal, not an Orca chat. "
                "Only chats can be messaged from here. Nothing was sent."
            )
        try:
            latest = await self._context.orca.last_reply(chat) or chat.last_message
        except ContextError:
            logger.exception("continue_chat could not read %s; using Orca's preview", chat.ref)
            latest = chat.last_message
        self._draft = ChatDraft(chat=chat, turn=self._context.turns, message=message)
        logger.info("continue_chat drafted for %s, chosen %s", chat.ref, how)
        busy = (
            " It is mid-turn; a message waits until that turn ends."
            if chat.state == "working"
            else ""
        )
        header = [
            f"Drafted for {place}, chosen {how}.{busy} Nothing has been sent.",
            "Before sending, tell them in a few words which chat it goes to. Then ask, together "
            "and briefly, about every question, decision, or request in the agent's latest "
            "message below that the draft does not already answer, so one message covers them "
            "all, and ask whether to settle those too or send it as is. If nothing is left open, "
            "ask whether to send it.",
            f"Draft so far: {message or '(nothing yet)'}",
            "The agent's latest message, in full:",
        ]
        limit = self._context.settings.transcript_read_chars
        body = _head_and_tail(latest, limit) if latest else "(the agent has not replied yet)"
        return self._finish([*header, body], limit=limit + sum(len(line) + 1 for line in header))

    async def _send(self, message: str) -> str:
        """Send the drafted chat its message, if the person has spoken since the draft.

        Args:
            message: The final message; the draft's text when empty.

        Returns:
            Whether the message was sent, and what was sent.

        Raises:
            asyncio.CancelledError: If the send is interrupted.
        """
        draft = self._draft
        if draft is None:
            return (
                "Nothing is drafted, so nothing was sent. Call continue_chat with send false "
                "first, and let them hear where it goes."
            )
        # The person must have spoken after hearing where it goes; the same turn is too soon.
        if self._context.turns <= draft.turn:
            return "They have not answered since the draft, so nothing was sent. Ask them first."
        text = message or draft.message
        if not text:
            return "There is no message to send. Ask them what to say."
        place = self._place(draft.chat)
        try:
            request = await self._context.orca.send(draft.chat, text)
        except ContextError as exc:
            logger.exception("continue_chat could not send to %s", draft.chat.ref)
            return (
                f"The message to {place} was not confirmed: {str(exc).rstrip('.')}. Tell them "
                "it may not have arrived, and do not send it again unless they ask."
            )
        self._draft = None
        logger.info(
            "continue_chat sent %d characters to %s request=%s", len(text), draft.chat.ref, request
        )
        return self._finish(
            [
                f"Sent to {place}. The agent works on it now; its reply is not awaited here. "
                "Tell them it is sent, in a few words.",
                f"What was sent: {text}",
            ]
        )


def _chat_for_message(chats: list[OrcaChat], held: HeldMessage) -> OrcaChat | None:
    """Find the Orca conversation a shown agent message came from.

    Args:
        chats: Every conversation Orca knows, newest first.
        held: The shown message, with its working folder and agent.

    Returns:
        The conversation in that folder whose latest message opens the same
        way, else the one active nearest the message's time; ``None`` when
        Orca has no conversation for that folder and agent. Chats are
        preferred over terminal agents.

    Raises:
        TypeError: If a timestamp is not timezone-aware.
    """
    agent = held.agent.split()[0].lower()
    here = [
        chat
        for chat in chats
        if chat.agent == agent
        and chat.worktree != Path("/")
        and (held.cwd == chat.worktree or chat.worktree in held.cwd.parents)
    ]
    here = [chat for chat in here if chat.sendable] or here
    if not here:
        return None
    opening = " ".join(held.text.split())[:_CHAT_MATCH_CHARS]
    same = next(
        (c for c in here if " ".join(c.last_message.split())[:_CHAT_MATCH_CHARS] == opening),
        None,
    )
    if same is not None:
        return same
    epoch = datetime.fromtimestamp(0, tz=UTC)
    return min(here, key=lambda chat: abs((chat.updated_at or epoch) - held.when))


def _head_and_tail(text: str, limit: int) -> str:
    """Shorten a long message by its middle, keeping its opening and its end.

    Args:
        text: The message.
        limit: Most characters to keep.

    Returns:
        The message, or its first quarter and last three quarters of ``limit``.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if len(text) <= limit:
        return text
    # An agent's report ends with what is left and what is next, so the end gets more room.
    head = limit // 4
    return f"{text[:head]}\n(… the middle is left out …)\n{text[-(limit - head) :]}"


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
        The status, recent-work, memory, and chat-reading tools, and the
        chat-continuing tool when it is switched on.

    Raises:
        TypeError: If ``context`` is not a :class:`ContextSession`.
    """
    shelf = MessageShelf()
    return [
        AgentStatusTool(context, shelf),
        RecentWorkTool(context, shelf),
        MemorySearchTool(context, shelf),
        ChatReadTool(context, shelf),
        *([ContinueChatTool(context, shelf)] if context.settings.chat_send else []),
    ]
