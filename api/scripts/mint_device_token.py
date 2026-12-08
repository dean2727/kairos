"""Print a device token for the desk robot.

The token can open and continue conversations (``POST /sessions``) for one
account and reach nothing else. Run it on the Mac, which holds ``JWT_SECRET``,
and paste the output into the robot's ``~/.config/kairos-reachy/.env``.

    cd api && uv run python scripts/mint_device_token.py --email you@example.com
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from kairos.db.engine import build_engine, build_session_factory
from kairos.logging_conf import setup_logging
from kairos.repository import PostgresRepository, RepositoryError
from kairos.service.auth import account_allowed, mint_device_token

logger = logging.getLogger(__name__)


class MintDeviceTokenError(Exception):
    """Raised when no token can be minted for the requested account."""


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments to parse; ``sys.argv`` when omitted.

    Returns:
        The parsed namespace.

    Raises:
        SystemExit: On a malformed command line.
    """
    parser = argparse.ArgumentParser(description="Print a sessions-only device token.")
    parser.add_argument("--email", required=True, help="the signed-in account the robot speaks for")
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> int:
    """Find the account and print its device token on stdout.

    Args:
        argv: Command-line arguments; ``sys.argv`` when omitted.

    Returns:
        Process exit code: 0 when a token was printed, 1 otherwise.

    Raises:
        SystemExit: On a malformed command line.
    """
    setup_logging()
    args = _parse_args(argv)
    email = args.email.strip().lower()
    engine = build_engine()
    repo = PostgresRepository(build_session_factory(engine))
    try:
        users = await repo.list_users()
        user = next((u for u in users if (u.email or "").strip().lower() == email), None)
        if user is None:
            raise MintDeviceTokenError(
                f"no account for {email}; sign in on the web page once first"
            )
        if not account_allowed(user.email):
            raise MintDeviceTokenError(f"{email} is not on ALLOWED_EMAILS")
        token, expires_at = mint_device_token(user.id)
    except (RepositoryError, MintDeviceTokenError):
        logger.exception("could not mint a device token")
        return 1
    finally:
        await engine.dispose()
    logger.info(
        "device token for %s expires %s",
        email,
        datetime.fromtimestamp(expires_at, UTC).date().isoformat(),
    )
    # The token is the script's output, so it goes to stdout, not the log.
    sys.stdout.write(f"{token}\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
