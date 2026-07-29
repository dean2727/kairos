"""Async engine and session factory construction."""

import logging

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
        if raw.startswith("postgresql://"):
            raw = raw.replace("postgresql://", "postgresql+asyncpg://", 1)
        return create_async_engine(raw, pool_pre_ping=True)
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
