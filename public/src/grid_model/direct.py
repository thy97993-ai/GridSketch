"""Small, non-security helpers for project-local labels and IDs.

The project does not use file contents, checksums, or fingerprints as an
acceptance gate.  The two legacy descriptor names below are kept only so old
JSON bundles can still be read; they now return path labels after checking
that the referenced path exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote
from typing import Iterable, Mapping


def stable_text_id(prefix: str, *parts: object) -> str:
    """Return a deterministic, readable ID made from its source fields."""

    encoded: list[str] = []
    for part in parts:
        value = str(part).strip()
        encoded.append(f"{len(value)}_{quote(value, safe='._-')}")
    return f"{prefix}-" + "-".join(encoded)


def canonical_text(value: object) -> str:
    """Serialize structured evidence for direct equality checks."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def path_label(path: Path) -> str:
    """Return a stable path-name label after the minimum existence check."""

    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved.name


def tree_label(roots: Iterable[tuple[str, Path]]) -> str:
    """Return labels for required roots without walking or reading contents."""

    return canonical_text(
        [(str(label), path_label(root)) for label, root in roots]
    )


def file_descriptor(path: Path) -> str:
    """Compatibility name for :func:`path_label`; never reads file contents."""

    return path_label(path)


def tree_descriptor(roots: Iterable[tuple[str, Path]]) -> str:
    """Compatibility name for :func:`tree_label`; never walks a tree."""

    return tree_label(roots)


def canonical_row_key(value: Mapping[str, object]) -> str:
    """Use the complete canonical row text as a direct duplicate key."""

    return canonical_text(tuple(sorted(value.items())))
