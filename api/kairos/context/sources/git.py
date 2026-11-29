"""Git: what was committed, and whether it left the machine (plan 003, G2, tier 1)."""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from kairos.context.runner import run_git
from kairos.context.settings import ContextSettings

logger = logging.getLogger(__name__)

# Abbreviated hash, committer date (ISO), subject: tab-separated.
_LOG_FORMAT = "--pretty=format:%h%x09%cI%x09%s"
_BRANCH_PREFIX = "## "


@dataclass(frozen=True)
class Commit:
    """One commit."""

    short_hash: str
    when: datetime
    subject: str


@dataclass(frozen=True)
class RepoState:
    """One repository's branch, sync state, uncommitted changes, and recent commits."""

    repo: Path
    branch_line: str
    uncommitted: int
    commits: tuple[Commit, ...]


class GitSource:
    """Reads repositories with ``git log`` and ``git status`` only."""

    def __init__(self, settings: ContextSettings) -> None:
        """Create the source.

        Args:
            settings: Supplies the executable and the timeout.

        Raises:
            TypeError: If ``settings`` is not a :class:`ContextSettings`.
        """
        self._settings = settings

    async def state(
        self, repo: Path, *, since: datetime | None, until: datetime | None, limit: int
    ) -> RepoState:
        """Read a repository's current state and its commits in a window.

        Args:
            repo: The repository folder.
            since: Start of the window, or ``None`` for no lower bound.
            until: End of the window, or ``None`` for now.
            limit: Most commits to return.

        Returns:
            The repository's state.

        Raises:
            kairos.context.errors.SourceUnavailableError: If git fails here
                (not a repository, missing folder, timeout).
        """
        window = [
            *([f"--since={since.isoformat(timespec='seconds')}"] if since else []),
            *([f"--until={until.isoformat(timespec='seconds')}"] if until else []),
        ]
        timeout_s = self._settings.command_timeout_s
        git = self._settings.git_bin
        status = await run_git(git, repo, "status", ["-sb", "--porcelain=v1"], timeout_s=timeout_s)
        log = await run_git(
            git, repo, "log", ["-n", str(limit), *window, _LOG_FORMAT], timeout_s=timeout_s
        )
        status_lines = status.splitlines()
        branch_line = next(
            (line.removeprefix(_BRANCH_PREFIX) for line in status_lines if line.startswith("##")),
            "",
        )
        commits = tuple(
            Commit(short_hash=parts[0], when=datetime.fromisoformat(parts[1]), subject=parts[2])
            for parts in (line.split("\t", 2) for line in log.splitlines())
            if len(parts) == 3
        )
        return RepoState(
            repo=repo,
            branch_line=branch_line,
            uncommitted=sum(1 for line in status_lines if not line.startswith("##")),
            commits=commits,
        )
