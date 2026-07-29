"""Central logging configuration for all Kairos services."""

import logging

# %(filename)s is mandatory so every log line traces back to its module.
_FORMAT = "%(asctime)s %(levelname)-7s %(filename)s:%(lineno)d %(name)s — %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a module-traceable formatter.

    Args:
        level: Root log level; defaults to ``logging.INFO``.

    Returns:
        None.

    Raises:
        ValueError: If ``level`` is not a valid logging level.
    """
    logging.basicConfig(level=level, format=_FORMAT)
