"""
Logging setup for NeuroWatch AI.

FULL implementation (not a stub). Every entry-point script/module should call
`get_logger(__name__)` rather than using `print()`, so that:
    - Log level is configurable centrally (config.yaml -> logging.level).
    - Logs are optionally persisted to <project_root>/logs/neurowatch.log.
    - Log format is consistent across the whole pipeline (dataset loading,
      feature extraction, training, inference, Streamlit app).

Example:
    >>> from src.utils.logging_utils import get_logger
    >>> logger = get_logger(__name__)
    >>> logger.info("Starting feature extraction for %d samples", 42)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from src.utils.config_loader import get_config, find_project_root

_CONFIGURED = False


def _configure_root_logger() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    cfg = get_config()
    log_cfg = cfg.get("logging", {})
    level_name = str(log_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_cfg.get("log_to_file", True):
        root = find_project_root()
        logs_dir = root / cfg.get("paths", {}).get("logs_dir", "logs")
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / log_cfg.get("log_filename", "neurowatch.log")
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)
    _CONFIGURED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Return a configured logger. Safe to call repeatedly; root configuration
    only happens once per process.

    Args:
        name: typically `__name__` of the calling module.
    """
    _configure_root_logger()
    return logging.getLogger(name if name else "neurowatch")
