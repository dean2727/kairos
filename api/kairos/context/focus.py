"""A cheap snapshot of what is going on in the workspace right now (plan 003, G3).

Built from one Orca call: which projects have terminals with recent output.
The frontmost app and window title are not here: reading them needs a macOS
permission, and Phase A takes none.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kairos.context.sources.orca import Terminal

logger = logging.getLogger(__name__)

_MAX_LINES = 5


@dataclass(frozen=True)
class FocusSnapshot:
    """What was active when the snapshot was taken.

    Attributes:
        taken_at: When Orca was read; ``None`` for the empty snapshot.
        lines: One line per active project, for the prompt.
        activity: Project name -> how recent its terminal output is, 0 to 1.
    """

    taken_at: datetime | None = None
    lines: tuple[str, ...] = ()
    activity: dict[str, float] = field(default_factory=dict)


def build_focus(
    terminals: list[Terminal], label: Callable[[Path], str], *, now: datetime, active: timedelta
) -> FocusSnapshot:
    """Summarise which projects have recently active terminals.

    Args:
        terminals: Orca's live terminals.
        label: Maps a worktree folder to its project's name.
        now: The present.
        active: Output newer than this counts as activity.

    Returns:
        The snapshot: most recently active project first.

    Raises:
        ZeroDivisionError: If ``active`` is zero.
    """
    newest: dict[str, tuple[timedelta, Terminal]] = {}
    for terminal in terminals:
        if terminal.last_output_at is None:
            continue
        age = max(now - terminal.last_output_at, timedelta(0))
        project = label(terminal.worktree)
        if age <= active and (project not in newest or age < newest[project][0]):
            newest[project] = (age, terminal)
    ranked = sorted(newest.items(), key=lambda item: item[1][0])
    lines = tuple(
        f"{project}: terminal output {max(round(age.total_seconds() / 60), 0)} minute(s) ago"
        + (f" on branch {terminal.branch}" if terminal.branch else "")
        for project, (age, terminal) in ranked[:_MAX_LINES]
    )
    return FocusSnapshot(
        taken_at=now.astimezone(UTC),
        lines=lines,
        activity={project: 1.0 - age / active for project, (age, _) in ranked},
    )
