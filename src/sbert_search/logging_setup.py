"""Logging configuration.

The original code communicated through ``print`` into a redirected ``log.txt``.
Structured levels make the Jenkins console readable and let a failing stage be
found without scrolling through progress bars.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """Install a single stdout handler. Safe to call more than once."""
    global _CONFIGURED
    root = logging.getLogger("sbert_search")
    root.setLevel(level)
    if not _CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True
    else:
        for existing in root.handlers:
            existing.setLevel(level)
