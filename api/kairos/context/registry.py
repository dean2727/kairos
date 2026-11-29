"""Which projects exist, where they live, and what Dean calls them (plan 003, G2 and G3).

No single source says which project something belongs to: Orca knows
worktrees, Claude Mem has inconsistent labels, and Dean says a person's name.
The registry ties them together. Its file names real people, so it lives
outside the repository; anything it does not list is discovered from Orca.
"""

import logging
import tomllib
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from kairos.context.errors import RegistryError

logger = logging.getLogger(__name__)

# Orca keeps extra worktrees at <root>/workspaces/<repo>/<worktree>.
_ORCA_WORKSPACES_DIR = "workspaces"


class Project(BaseModel):
    """One project and every name it goes by.

    Attributes:
        name: Canonical name, used when Kairos says which project it read.
        aliases: Other ways Dean says it, including likely mishearings.
        paths: Folders that belong to it; anything beneath one is its own.
        memory_labels: Extra Claude Mem project labels that mean this project.
        people: People whose names mean this project.
        keywords: Words that only make sense in this project.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    aliases: tuple[str, ...] = ()
    paths: tuple[Path, ...] = ()
    memory_labels: tuple[str, ...] = ()
    people: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()

    def owns(self, path: Path) -> bool:
        """Say whether a folder belongs to this project.

        Args:
            path: An absolute folder path.

        Returns:
            ``True`` if it is one of the project's paths or lies beneath one.

        Raises:
            TypeError: If ``path`` is not a path.
        """
        return any(path == root or root in path.parents for root in self.paths)

    def has_memory_label(self, label: str) -> bool:
        """Say whether a Claude Mem project label means this project.

        Labels vary in case and may carry a sub-project ("carekind/mobile-app").

        Args:
            label: The label stored on a memory record.

        Returns:
            ``True`` if the label names this project.

        Raises:
            AttributeError: If ``label`` is not a string.
        """
        lowered = label.lower()
        names = {self.name.lower(), *(extra.lower() for extra in self.memory_labels)}
        return any(lowered == name or lowered.startswith(f"{name}/") for name in names)


class _RegistryFile(BaseModel):
    """The registry file's shape: a list of ``[[project]]`` tables."""

    model_config = ConfigDict(extra="forbid")

    project: list[Project] = []


def _discovered_name(path: Path) -> tuple[str, Path]:
    """Name a project found only through one of its worktrees.

    Args:
        path: The worktree's folder.

    Returns:
        The project name and the folder that should count as its root.

    Raises:
        IndexError: Never; a worktree path always has a final component.
    """
    if path.parent.parent.name == _ORCA_WORKSPACES_DIR:
        return path.parent.name, path.parent
    return path.name, path


class ProjectRegistry:
    """The set of known projects, queried by folder or by name."""

    def __init__(self, projects: Iterable[Project] = ()) -> None:
        """Create a registry.

        Args:
            projects: The projects it starts with.

        Raises:
            TypeError: If an item is not a :class:`Project`.
        """
        self._projects: dict[str, Project] = {project.name: project for project in projects}

    @property
    def projects(self) -> list[Project]:
        """Every known project, in the order they were added."""
        return list(self._projects.values())

    @classmethod
    def load(cls, path: Path) -> "ProjectRegistry":
        """Read the registry file. Blocking: call it off the event loop.

        Args:
            path: The TOML file; ``~`` is expanded. A missing file is an empty
                registry, since every project can still be discovered.

        Returns:
            The registry the file describes.

        Raises:
            RegistryError: If the file exists but is not valid.
        """
        resolved = path.expanduser()
        if not resolved.exists():
            logger.info("no project registry at %s; projects will be discovered only", resolved)
            return cls()
        try:
            parsed = _RegistryFile.model_validate(tomllib.loads(resolved.read_text("utf-8")))
        except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
            logger.exception("project registry %s is not usable", resolved)
            raise RegistryError(f"cannot use project registry {resolved}: {exc}") from exc
        return cls(
            project.model_copy(update={"paths": tuple(p.expanduser() for p in project.paths)})
            for project in parsed.project
        )

    def with_worktrees(self, worktrees: Iterable[Path]) -> "ProjectRegistry":
        """Add projects for worktrees no listed project owns.

        Args:
            worktrees: Worktree folders reported by Orca.

        Returns:
            A registry that also covers them. This one is left unchanged.

        Raises:
            TypeError: If an item is not a path.
        """
        merged = dict(self._projects)
        for worktree in worktrees:
            if any(project.owns(worktree) for project in merged.values()):
                continue
            name, root = _discovered_name(worktree)
            known = merged.get(name)
            paths = (root,) if known is None else (*known.paths, root)
            merged[name] = (
                Project(name=name, paths=paths)
                if known is None
                else known.model_copy(update={"paths": paths})
            )
        return ProjectRegistry(merged.values())

    def named(self, name: str) -> Project | None:
        """Find a project by its name or one of its aliases, exactly.

        Args:
            name: What the project was called.

        Returns:
            The project, or ``None`` if nothing goes by that name.

        Raises:
            AttributeError: If ``name`` is not a string.
        """
        wanted = " ".join(name.lower().split())
        return next(
            (
                project
                for project in self._projects.values()
                if wanted in {project.name.lower(), *(alias.lower() for alias in project.aliases)}
            ),
            None,
        )

    def for_path(self, path: Path) -> Project | None:
        """Find the project a folder belongs to.

        Args:
            path: An absolute folder path.

        Returns:
            The owning project, or ``None``.

        Raises:
            TypeError: If ``path`` is not a path.
        """
        return next((project for project in self._projects.values() if project.owns(path)), None)

    def for_memory_label(self, label: str) -> Project | None:
        """Find the project a Claude Mem label means.

        Args:
            label: The label stored on a memory record.

        Returns:
            The project, or ``None`` if the label matches none.

        Raises:
            AttributeError: If ``label`` is not a string.
        """
        return next(
            (project for project in self._projects.values() if project.has_memory_label(label)),
            None,
        )
