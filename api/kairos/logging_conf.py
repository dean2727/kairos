"""Central logging configuration for all Kairos services."""

import logging
from pathlib import Path

from kairos.config import ConfigError, logging_settings

# %(filename)s is mandatory so every log line traces back to its module.
_FORMAT = "%(asctime)s %(levelname)-7s %(filename)s:%(lineno)d %(name)s — %(message)s"

_LOGURU_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS} {level: <7} {name}:{line} — {message}"

# Root DEBUG turns these into audio-frame spam (one line per WebSocket binary).
# Keep kairos/pipecat readable; leave their own WARNING/ERROR intact.
_QUIET_LOGGERS = (
    "websockets",
    "websockets.client",
    "websockets.server",
    "httpcore",
    "httpx",
    "asyncio",
)


class LoggingConfigError(Exception):
    """Raised when the configured logging destination cannot be used."""


def _quiet_noisy_loggers() -> None:
    """Pin chatty third-party loggers to WARNING so DEBUG stays useful.

    Raises:
        TypeError: Never; logger names are fixed strings.
    """
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def _pick_level(explicit: int | None, configured: str | None) -> int:
    """Choose the root level: caller's argument, then config, then ``INFO``.

    Args:
        explicit: Level passed by the caller, if any.
        configured: ``KAIROS_LOG_LEVEL`` value, if set.

    Returns:
        The level to configure the root logger with.

    Raises:
        LoggingConfigError: If ``configured`` is not a recognized level name.
    """
    if explicit is not None:
        return explicit
    if configured is None:
        return logging.INFO
    level = logging.getLevelNamesMapping().get(configured.strip().upper())
    if level is None:
        raise LoggingConfigError(f"KAIROS_LOG_LEVEL={configured!r} is not a logging level")
    return level


def _file_handler(path: Path) -> logging.FileHandler:
    """Open the log file for appending, creating its directory if needed.

    Appending rather than truncating matters under ``uvicorn --reload``, where a
    restart would otherwise discard the conversation logged so far.

    Args:
        path: Destination log file.

    Returns:
        A handler writing to ``path``.

    Raises:
        LoggingConfigError: If the path cannot be opened (wraps ``OSError``).
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return logging.FileHandler(path, mode="a", encoding="utf-8")
    except OSError as exc:
        raise LoggingConfigError(f"cannot log to {path}: {exc}") from exc


def _mirror_loguru(path: Path, level: int) -> None:
    """Send pipecat's loguru output to the same file as our own logs.

    Pipecat logs through loguru, which ignores stdlib handlers; without this the
    file would be missing every STT/LLM/TTS timing line the terminal shows.

    Args:
        path: Destination log file.
        level: Minimum level to record.

    Raises:
        LoggingConfigError: If loguru rejects the sink (wraps ``ValueError``).
    """
    try:
        from loguru import logger as loguru_logger
    except ImportError:
        # loguru arrives with pipecat; scripts that do not pull it in log fine.
        return
    try:
        loguru_logger.add(str(path), level=level, format=_LOGURU_FORMAT, enqueue=True)
    except ValueError as exc:
        raise LoggingConfigError(f"cannot mirror loguru to {path}: {exc}") from exc


def setup_logging(level: int | None = None) -> None:
    """Configure root logging with a module-traceable formatter.

    Args:
        level: Root log level; when omitted, ``KAIROS_LOG_LEVEL`` decides
            (e.g. ``DEBUG`` for test conversations) and defaults to ``INFO``.
            ``KAIROS_LOG_FILE``, when set, is appended to as well as stderr.

    Returns:
        None.

    Raises:
        LoggingConfigError: If the configured level or log file is unusable.
        kairos.config.ConfigError: If logging settings fail validation.
    """
    try:
        settings = logging_settings()
    except ConfigError:
        # Logging must come up even when its own settings are broken, or the
        # reason it is broken has nowhere to be reported.
        logging.basicConfig(level=level or logging.INFO, format=_FORMAT)
        _quiet_noisy_loggers()
        logging.getLogger(__name__).exception("logging settings unusable; using defaults")
        return

    resolved = _pick_level(level, settings.log_level)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.log_file is not None:
        handlers.append(_file_handler(settings.log_file))
        _mirror_loguru(settings.log_file, resolved)
    logging.basicConfig(level=resolved, format=_FORMAT, handlers=handlers)
    _quiet_noisy_loggers()
