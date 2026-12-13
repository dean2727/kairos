"""One conversation's view of the context plane (plan 003, G2 and G3).

Holds the sources, the project registry, and the session's running state: what
the workspace looked like a moment ago, which project the conversation has
been about, and what was just said.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kairos.context.errors import ContextError
from kairos.context.focus import FocusSnapshot, build_focus
from kairos.context.registry import Project, ProjectRegistry
from kairos.context.resolver import ProjectResolver, Resolution
from kairos.context.settings import ContextSettings, context_settings
from kairos.context.sources.claude_mem import ClaudeMemSource
from kairos.context.sources.git import GitSource
from kairos.context.sources.orca import OrcaSource
from kairos.context.sources.transcripts import TranscriptSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnContext:
    """What the context plane knows as one turn is decided."""

    resolution: Resolution
    focus: FocusSnapshot

    @property
    def lines(self) -> list[str]:
        """The project read, then what is active, as lines for a prompt."""
        return [self.resolution.describe(), *self.focus.lines]


@dataclass(frozen=True)
class Scope:
    """Which projects a lookup covers, and what to say about how they were chosen."""

    projects: list[Project] | None
    said: str

    @property
    def names(self) -> str:
        """The covered projects, for saying aloud."""
        if self.projects is None:
            return "every project"
        return " and ".join(project.name for project in self.projects)


class ContextSession:
    """The sources, the registry, and the running state, for one conversation."""

    def __init__(self, settings: ContextSettings, registry: ProjectRegistry) -> None:
        """Create the session's context.

        Args:
            settings: Context-plane settings.
            registry: The projects known at session start.

        Raises:
            TypeError: If an argument is not of the declared type.
        """
        self.settings = settings
        self.registry = registry
        self.orca = OrcaSource(settings)
        self.git = GitSource(settings)
        self.transcripts = TranscriptSource(settings)
        self.memory = ClaudeMemSource(settings)
        self.transcript = ""
        # Settled turns so far; a chat message drafted in one turn is sent in a later one.
        self.turns = 0
        self._resolver = ProjectResolver(registry, settings)
        self._focus = FocusSnapshot()
        self._refresh: asyncio.Task | None = None
        self._carry: str | None = None

    @classmethod
    async def create(cls, settings: ContextSettings | None = None) -> "ContextSession":
        """Load the registry and add whatever Orca knows that it does not.

        Args:
            settings: Context-plane settings; loaded from the environment when
                omitted.

        Returns:
            A session context ready for the tools.

        Raises:
            kairos.context.errors.RegistryError: If the registry file exists
                but is not valid.
            kairos.config.ConfigError: If settings fail validation.
        """
        resolved = settings or context_settings()
        registry = await asyncio.to_thread(ProjectRegistry.load, resolved.registry_path)
        try:
            registry = registry.with_worktrees(await OrcaSource(resolved).worktrees())
        except ContextError:
            # Orca being closed must not stop the session: listed projects still work.
            logger.exception("could not discover Orca worktrees; using listed projects only")
        session = cls(resolved, registry)
        logger.info(
            "context sources on: %d project(s): %s",
            len(registry.projects),
            ", ".join(project.name for project in registry.projects),
        )
        session.warm()
        return session

    def label(self, path: Path) -> str:
        """Name the project a folder belongs to, for saying aloud.

        Args:
            path: A folder path.

        Returns:
            The project's name, or the folder's own name when no project owns it.

        Raises:
            TypeError: If ``path`` is not a path.
        """
        project = self.registry.for_path(path)
        return project.name if project is not None else path.name

    async def _refresh_focus(self) -> None:
        """Take a new focus snapshot, keeping the old one if Orca cannot be read.

        Raises:
            asyncio.CancelledError: If the session is ending.
        """
        try:
            terminals = await self.orca.terminals()
        except ContextError:
            logger.exception("focus snapshot could not read Orca; keeping the previous one")
            return
        self._focus = build_focus(
            terminals,
            self.label,
            now=datetime.now(UTC),
            active=timedelta(minutes=self.settings.focus_active_minutes),
        )

    def warm(self) -> None:
        """Start a focus refresh in the background if the snapshot has gone stale.

        Called when a turn opens, so the snapshot is fresh by the time the
        person stops speaking and nothing on the speech path waits for Orca.

        Raises:
            RuntimeError: If called with no running event loop.
        """
        taken = self._focus.taken_at
        fresh = taken is not None and (
            datetime.now(UTC) - taken < timedelta(seconds=self.settings.focus_ttl_s)
        )
        if fresh or (self._refresh is not None and not self._refresh.done()):
            return
        self._refresh = asyncio.create_task(self._refresh_focus(), name="focus_refresh")

    def resolve(self, transcript: str) -> Resolution:
        """Read which project a sentence is about, from the session's state.

        Args:
            transcript: What was said.

        Returns:
            The ranked candidates and the time window.

        Raises:
            ValueError: Never; the present is always timezone-aware here.
        """
        return self._resolver.resolve(
            transcript,
            now=datetime.now().astimezone(),
            carry=self._carry,
            activity=self._focus.activity,
        )

    def prepare(self, transcript: str) -> TurnContext:
        """Read the turn against the workspace, before the turn is decided.

        Uses the snapshot already in hand and never waits for Orca: a stale
        snapshot costs a little accuracy, a wait costs the speech path time.

        Args:
            transcript: What the person has said so far this turn.

        Returns:
            The project read and the focus snapshot it used.

        Raises:
            RuntimeError: If called with no running event loop.
        """
        self.warm()
        self.transcript = transcript
        turn = TurnContext(resolution=self.resolve(transcript), focus=self._focus)
        logger.info(
            "project read: %s (margin %.2f)", turn.resolution.describe(), turn.resolution.margin
        )
        return turn

    def commit_turn(self, transcript: str) -> None:
        """Carry a settled turn's project forward to the turns that follow.

        Only a confident read grounded in the words moves the carry-over.
        Carry-over alone must not re-elect itself, or one early guess would
        hold the whole conversation.

        Args:
            transcript: The settled turn's final words.

        Raises:
            ValueError: Never; the present is always timezone-aware here.
        """
        self.transcript = transcript
        self.turns += 1
        resolution = self._resolver.resolve(
            transcript, now=datetime.now().astimezone(), carry=None, activity={}
        )
        if resolution.sure:
            self._carry = resolution.candidates[0].project.name

    def scope(self, name: str | None, said: str) -> Scope:
        """Pick the projects a lookup covers.

        Args:
            name: The project the model passed, if it passed one.
            said: The words the lookup is answering.

        Returns:
            The projects (``None`` for all), with a sentence on how sure the
            choice is, so a wrong read is easy to hear and correct.

        Raises:
            AttributeError: If ``name`` is neither a string nor ``None``.
        """
        if name and name.strip():
            project = self.registry.named(name) or next(iter(self.resolve(name).projects), None)
            if project is not None:
                self._carry = project.name
                return Scope([project], f"Covering {project.name}, as asked.")
            logger.info("no project goes by %r; falling back to the read of the turn", name)
        resolution = self.resolve(said)
        projects = resolution.projects
        if not projects:
            return Scope(None, f"{resolution.describe()} Covering every project.")
        return Scope(projects, resolution.describe())
