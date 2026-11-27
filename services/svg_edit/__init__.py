"""Stable, UI-independent SVG topology editing service."""

from .service import (
    EditError,
    EditSession,
    NeedsClarificationError,
    StaleRevisionError,
)

__all__ = [
    "EditError",
    "EditSession",
    "NeedsClarificationError",
    "StaleRevisionError",
]
