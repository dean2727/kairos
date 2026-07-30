"""Central logging configuration for all Kairos services."""

import logging
import os

# %(filename)s is mandatory so every log line traces back to its module.
_FORMAT = "%(asctime)s %(levelname)-7s %(filename)s:%(lineno)d %(name)s — %(message)s"

_LEVEL_ENV = "KAIROS_LOG_LEVEL"


class LoggingConfigError(Exception):
    """Raised when the configured log level is not a recognized name."""


def _level_from_env(fallback: int) -> int:
    """Resolve the root log level from the environment.

    Args:
        fallback: Level used when ``KAIROS_LOG_LEVEL`` is unset or empty.

    Returns:
        The resolved logging level.

    Raises:
        LoggingConfigError: If ``KAIROS_LOG_LEVEL`` names an unknown level
            (wraps the ``getLevelNamesMapping`` lookup miss).
    """
    name = os.environ.get(_LEVEL_ENV, "").strip().upper()
    if not name:
        return fallback
    level = logging.getLevelNamesMapping().get(name)
    if level is None:
        raise LoggingConfigError(f"{_LEVEL_ENV}={name!r} is not a logging level")
    return level


def setup_logging(level: int | None = None) -> None:
    """Configure root logging with a module-traceable formatter.

    Args:
        level: Root log level; when omitted, ``KAIROS_LOG_LEVEL`` decides
            (e.g. ``DEBUG`` for test conversations) and defaults to ``INFO``.

    Returns:
        None.

    Raises:
        LoggingConfigError: If ``KAIROS_LOG_LEVEL`` is set to an unknown name.
    """
    resolved = level if level is not None else _level_from_env(logging.INFO)
    logging.basicConfig(level=resolved, format=_FORMAT)
