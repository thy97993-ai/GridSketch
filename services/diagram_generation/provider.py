"""Only this binding knows the current module implementation location."""
from pathlib import Path
import sys
from grid_runtime.paths import application_root


def load_provider():
    root = application_root()
    for relative in ("public/src", "modules/diagrams/src"):
        location = str(root / relative)
        if location not in sys.path:
            sys.path.insert(0, location)
    from grid_diagrams import generation_api
    return generation_api


def load_target_provider():
    load_provider()
    from grid_diagrams import trace_targets
    return trace_targets


def snapshot_data_dir(snapshot, kind):
    """Resolve published and historical snapshot data through the public API."""
    location = str(application_root() / "public/src")
    if location not in sys.path:
        sys.path.insert(0, location)
    from grid_model.snapshot_paths import snapshot_data_dir as resolve
    return resolve(snapshot, kind)
