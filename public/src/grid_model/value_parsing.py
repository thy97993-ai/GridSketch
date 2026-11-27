"""Shared strict parsers for logical values used by inspection and conversion."""

from __future__ import annotations

from datetime import datetime


_TIMESTAMP_FORMATS = ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%d %H:%M:%S")


def parse_timestamp(value: str) -> datetime:
    """Parse the two timestamp layouts defined by the SQL data contract."""
    for timestamp_format in _TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(value, timestamp_format)
        except ValueError:
            continue
    raise ValueError(
        "timestamp must use YYYY-MM-DD_HH:MM:SS or YYYY-MM-DD HH:MM:SS"
    )
