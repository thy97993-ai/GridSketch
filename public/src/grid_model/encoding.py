"""Strict, read-only text encoding detection."""

from __future__ import annotations

import codecs
from pathlib import Path


ENCODING_CANDIDATES = ("utf-8-sig", "gb18030", "cp936")


def can_decode_file(path: Path, encoding: str, *, chunk_size: int = 1024 * 1024) -> bool:
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(chunk_size):
                decoder.decode(chunk, final=False)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def detect_encoding(path: Path) -> str:
    """Return the first encoding that strictly decodes the complete file."""
    for encoding in ENCODING_CANDIDATES:
        if can_decode_file(path, encoding):
            return encoding
    raise UnicodeError(
        f"{path} cannot be decoded strictly as any of: {', '.join(ENCODING_CANDIDATES)}"
    )

