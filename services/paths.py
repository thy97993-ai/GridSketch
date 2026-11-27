"""User-configured paths anchored to the current installation, not the CWD."""
from pathlib import Path

from grid_runtime.paths import application_root

REPO_ROOT = application_root()


def resolve_path(value: str, root: Path = REPO_ROOT) -> Path:
    path = Path(value.strip()).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def portable_path(value: str, root: Path = REPO_ROOT) -> str:
    if not value.strip():
        return ""
    resolved = resolve_path(value, root)
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(resolved)
