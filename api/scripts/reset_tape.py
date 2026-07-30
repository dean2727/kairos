"""Wipe the tape between test conversations.

Deletes signals, traces, and (by default) the bandit posteriors, in
foreign-key order, while keeping user rows so the browser's stored
``kairos.user_token`` stays valid across resets.

    cd api && uv run python scripts/reset_tape.py            # asks first
    cd api && uv run python scripts/reset_tape.py --yes      # no prompt
    cd api && uv run python scripts/reset_tape.py --keep-posteriors
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from sqlalchemy import delete, func, select

from kairos.db.engine import build_engine, build_session_factory
from kairos.db.orm import SignalRow, ThetaRow, TraceRow
from kairos.logging_conf import setup_logging
from kairos.repository import RepositoryError

logger = logging.getLogger(__name__)


class ResetError(Exception):
    """Base error for resetting the tape."""


class ResetAbortedError(ResetError):
    """Raised when the operator declines the confirmation prompt."""


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments to parse; ``sys.argv`` when omitted.

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On a malformed command line.
    """
    parser = argparse.ArgumentParser(description="Delete recorded turns between experiments.")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument(
        "--keep-posteriors",
        action="store_true",
        help="leave the bandit's theta rows in place",
    )
    return parser.parse_args(argv)


async def _counts(sessions, *, include_theta: bool) -> dict[str, int]:
    """Count the rows a reset would remove.

    Args:
        sessions: Async session factory for the database.
        include_theta: Whether posteriors are part of this reset.

    Returns:
        Row counts keyed by table name.

    Raises:
        RepositoryError: On connection failure (wraps the driver error).
    """
    tables = {"signals": SignalRow, "traces": TraceRow}
    if include_theta:
        tables["theta"] = ThetaRow
    async with sessions() as session:
        return {
            name: (await session.execute(select(func.count()).select_from(row))).scalar_one()
            for name, row in tables.items()
        }


async def _reset(sessions, *, include_theta: bool) -> None:
    """Delete the tape in one transaction, children before parents.

    Args:
        sessions: Async session factory for the database.
        include_theta: Whether to also delete the bandit posteriors.

    Raises:
        RepositoryError: On connection failure (wraps the driver error).
    """
    async with sessions() as session:
        await session.execute(delete(SignalRow))
        await session.execute(delete(TraceRow))
        if include_theta:
            await session.execute(delete(ThetaRow))
        await session.commit()


def _confirm(counts: dict[str, int]) -> None:
    """Ask the operator before deleting anything.

    Args:
        counts: Row counts about to be deleted.

    Raises:
        ResetAbortedError: If the operator answers anything but ``y``.
    """
    summary = ", ".join(f"{count} {name}" for name, count in counts.items())
    answer = input(f"Delete {summary}? Users are kept. [y/N] ").strip().lower()
    if answer != "y":
        raise ResetAbortedError("reset declined")


async def main(argv: Sequence[str] | None = None) -> int:
    """Reset the tape.

    Args:
        argv: Command-line arguments; ``sys.argv`` when omitted.

    Returns:
        Process exit code: 0 on a completed or declined reset with nothing
        deleted unexpectedly, 1 when the database could not be reached.

    Raises:
        SystemExit: On a malformed command line.
    """
    setup_logging()
    args = _parse_args(argv)
    include_theta = not args.keep_posteriors
    engine = build_engine()
    sessions = build_session_factory(engine)
    try:
        counts = await _counts(sessions, include_theta=include_theta)
        if not any(counts.values()):
            logger.info("tape is already empty; nothing to do")
            return 0
        if not args.yes:
            _confirm(counts)
        await _reset(sessions, include_theta=include_theta)
        deleted = ", ".join(f"{count} {name}" for name, count in counts.items())
        logger.info("tape reset: deleted %s; users kept", deleted)
    except ResetAbortedError:
        logger.info("nothing deleted")
        return 0
    except (ResetError, RepositoryError, OSError):
        logger.exception("could not reset the tape")
        return 1
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
