"""One place to configure logging for scripts and the API.

Privacy rule for this project: log *events and counts* (rows scored, alerts
raised, model version, validation failure reason), never raw transaction
values or account identifiers.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
) -> None:
    """Configure the root logger once. Safe to call repeatedly.

    Args:
        level: Logging level name, e.g. ``"INFO"``.
        log_file: If given, also write to this file (rotated at 5 MB, 3 backups).
    """
    root = logging.getLogger()
    root.setLevel(level.upper())

    # Replace handlers so repeated calls (notebook re-runs, tests) do not
    # produce duplicate lines.
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
