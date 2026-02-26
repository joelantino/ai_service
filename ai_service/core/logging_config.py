"""
core/logging_config.py
======================
Structured logging setup for the entire AI service.
Every module should use: logger = get_logger(__name__)
"""

import logging
import sys
from config import LOG_LEVEL, LOG_FORMAT


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger for the given module name.

    Usage
    -----
    from core.logging_config import get_logger
    logger = get_logger(__name__)
    logger.info("Model loaded", extra={"model_version": "1.0.0"})
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    logger.propagate = False
    return logger
