"""File-backed defaults shared by direct generators and the stable API."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from typing import Mapping


CONFIG_FILES = {
    "single_line": "single_line_output_options.json",
    "tie_relation": "tie_relation_output_options.json",
    "station_total": "station_output_options.json",
    "supply_trace": "supply_trace_output_options.json",
}


def load_generation_defaults(kind: str) -> dict[str, object]:
    """Read one packaged JSON default without consulting active run state."""

    if kind not in CONFIG_FILES:
        raise ValueError(f"unsupported diagram kind {kind!r}")
    path = resource_path("modules/diagrams/src/grid_diagrams/" + CONFIG_FILES[kind])
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"diagram option file is unreadable: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"diagram option file must contain an object: {path}")
    return value


def build_single_line_drawing_rules(
    parameters: Mapping[str, object] | None = None,
):
    """Apply the configured visual/layout subset to production rule objects."""

    from .drawing_rules import default_drawing_rule_set

    values = parameters or load_generation_defaults("single_line")
    style = values.get("style", {})
    layout = values.get("layout", {})
    if not isinstance(style, Mapping) or not isinstance(layout, Mapping):
        raise ValueError("single-line style and layout options must be objects")
    rules = default_drawing_rule_set()
    return replace(
        rules,
        global_style_profile=replace(rules.global_style_profile, **style),
        initial_layout_profile=replace(rules.initial_layout_profile, **layout),
    )


__all__ = [
    "CONFIG_FILES",
    "build_single_line_drawing_rules",
    "load_generation_defaults",
]
