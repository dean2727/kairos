"""One conversation's view of the context plane (plan 003, G2).

Holds the sources and the project registry for a session, so the tools share
one registry and one idea of what the current turn said.
"""

import asyncio
import logging
from pathlib import Path

from kairos.context.errors import ContextError
from kairos.context.registry import Project, ProjectRegistry
from kairos.context.settings import ContextSettings, context_settings
from kairos.context.sources.claude_mem import ClaudeMemSource
from kairos.context.sources.git import GitSource
from kairos.context.sources.orca import OrcaSource
from kairos.context.sources.transcripts import TranscriptSource

logger = logging.getLogger(__name__)


class ContextSession:
    """The sources, the registry, and the current turn, for one conversation."""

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
        session = cls(resolved, registry)
        try:
            session.registry = registry.with_worktrees(await session.orca.worktrees())
        except ContextError:
            # Orca being closed must not stop the session: listed projects still work.
            logger.exception("could not discover Orca worktrees; using listed projects only")
        logger.info(
            "context sources on: %d project(s): %s",
            len(session.registry.projects),
            ", ".join(project.name for project in session.registry.projects),
        )
        return session

    def note_turn(self, transcript: str) -> None:
        """Remember what the person just said, for a tool called without a query.

        Args:
            transcript: The current turn's words.

        Raises:
            TypeError: If ``transcript`` is not a string.
        """
        self.transcript = transcript

    def projects_for(self, name: str | None) -> list[Project] | None:
        """Pick the projects a lookup should cover.

        Args:
            name: The project the model named, if it named one.

        Returns:
            The named project, or ``None`` to cover every project. A name that
            matches nothing also covers every project: reading too widely
            beats refusing to answer.

        Raises:
            AttributeError: If ``name`` is neither a string nor ``None``.
        """
        if not name or not name.strip():
            return None
        project = self.registry.named(name)
        if project is None:
            logger.info("no project goes by %r; covering every project", name)
            return None
        return [project]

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
