"""Async engine and session factory construction."""

import logging
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from kairos.config import database_settings

logger = logging.getLogger(__name__)


class DatabaseError(Exception):
    """Raised when the database engine cannot be constructed."""


def asyncpg_url_and_connect_args(raw: str) -> tuple[str, dict[str, object]]:
    """Rewrite a Postgres URL for SQLAlchemy asyncpg, including Railway SSL.

    Args:
        raw: A ``postgresql://``, ``postgres://``, or ``postgresql+asyncpg://`` URL.

    Returns:
        The asyncpg URL and any ``connect_args`` asyncpg needs (e.g. SSL).

    Raises:
        DatabaseError: If the URL scheme is not a Postgres variant.
    """
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://"):
        raw = "postgresql+asyncpg://" + raw[len("postgresql://") :]
    if not raw.startswith("postgresql+asyncpg://"):
        raise DatabaseError(f"unsupported database URL scheme: {raw.split(':', 1)[0]}")

    parsed = urlparse(raw)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    # asyncpg rejects libpq's sslmode=; Railway public URLs often include it.
    sslmode = query.pop("sslmode", None)
    connect_args: dict[str, object] = {}
    if sslmode and sslmode.lower() not in {"disable", "allow", "prefer"}:
        connect_args["ssl"] = True
    cleaned = urlunparse(parsed._replace(query=urlencode(query)))
    return cleaned, connect_args


def build_engine(url: str | None = None) -> AsyncEngine:
    """Create the async SQLAlchemy engine.

    Args:
        url: Optional explicit database URL; defaults to ``DATABASE_URL`` from
            settings. Plain ``postgresql://`` URLs are upgraded to asyncpg.

    Returns:
        A configured ``AsyncEngine``.

    Raises:
        DatabaseError: If the URL is missing or the driver is unsupported
            (wraps ``ConfigError`` / ``sqlalchemy.exc.ArgumentError``).
    """
    try:
        raw = url or database_settings().database_url
        async_url, connect_args = asyncpg_url_and_connect_args(raw)
        return create_async_engine(
            async_url, pool_pre_ping=True, connect_args=connect_args
        )
    except Exception as exc:
        logger.exception("failed to build database engine")
        raise DatabaseError(f"could not build engine: {exc}") from exc


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the given engine.

    Args:
        engine: The engine sessions will bind to.

    Returns:
        An ``async_sessionmaker`` producing ``AsyncSession`` objects.

    Raises:
        DatabaseError: If the factory cannot be constructed.
    """
    try:
        return async_sessionmaker(engine, expire_on_commit=False)
    except Exception as exc:
        logger.exception("failed to build session factory")
        raise DatabaseError(f"could not build session factory: {exc}") from exc
