"""Backwards-compatible logging module.

The concrete implementation lives in :mod:`src.logging_config`; this shim keeps
internal imports (``from ..logging import get_logger``) stable.
"""
from .logging_config import configure_logging, get_logger

__all__ = ["configure_logging", "get_logger"]
