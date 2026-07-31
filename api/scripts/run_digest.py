"""Run the N12 memory derivation on demand (the nightly job, by hand).

Re-derives facts, conditioned traits, and the narrative from the verbatim
tape, replacing the stored digests wholesale. Needs ``OPENROUTER_API_KEY``
and a model slug (``KAIROS_MODEL_DIGEST`` or the ``KAIROS_MODEL_JUDGE``
fallback).

    cd api && uv run python scripts/run_digest.py               # every user
    cd api && uv run python scripts/run_digest.py --user <uuid> # one user
"""

import argparse
import asyncio
import logging
import sys
import uuid
from collections.abc import Sequence

from kairos.db.engine import build_engine, build_session_factory
from kairos.logging_conf import setup_logging
from kairos.memory import run_tracked_digest
from kairos.memory.errors import MemoryLayerError
from kairos.repository import PostgresRepository, RepositoryError

logger = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments to parse; ``sys.argv`` when omitted.

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On a malformed command line.
    """
    parser = argparse.ArgumentParser(
        description="Re-derive facts, traits, and narrative from the tape."
    )
    parser.add_argument(
        "--user",
        type=uuid.UUID,
        default=None,
        help="derive for one user id only (default: every user)",
    )
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> int:
    """Run the derivation.

    Args:
        argv: Command-line arguments; ``sys.argv`` when omitted.

    Returns:
        Process exit code: 0 when every user derived, 1 when any user
        failed or the database was unreachable.

    Raises:
        SystemExit: On a malformed command line.
    """
    setup_logging()
    args = _parse_args(argv)
    engine = build_engine()
    repo = PostgresRepository(build_session_factory(engine))
    failures = 0
    try:
        user_ids = (
            [args.user] if args.user is not None else [user.id for user in await repo.list_users()]
        )
        if not user_ids:
            logger.info("no users; nothing to derive")
            return 0
        for user_id in user_ids:
            try:
                result = await run_tracked_digest(user_id, repo)
            except (MemoryLayerError, RepositoryError):
                # One user's failure must not skip the rest of the night.
                logger.exception("digest failed for user %s", user_id)
                failures += 1
                continue
            logger.info(
                "user %s: %d traces -> %d facts, %d traits, narrative v%s",
                user_id,
                result.trace_count,
                result.fact_count,
                result.trait_count,
                result.narrative_version,
            )
    except RepositoryError:
        logger.exception("could not read the user list")
        return 1
    finally:
        await engine.dispose()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
