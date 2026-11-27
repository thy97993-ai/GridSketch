"""Stable evidence serialization and paired SVG/JSON output writing."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from .diagrams import DiagramSpec
from .layout import LayoutResult
from .models import OutputTraceability


def to_jsonable(value: Any) -> Any:
    """Convert domain values to a deterministic, JSON-safe representation."""

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError("non-finite floats are not allowed in evidence JSON")
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Enum):
        return to_jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {
            item.name: to_jsonable(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): to_jsonable(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (set, frozenset)):
        converted = [to_jsonable(item) for item in value]
        return sorted(
            converted,
            key=lambda item: json.dumps(
                item, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        )
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]
    return str(value)


def stable_json_dumps(value: Any, *, indent: int = 2) -> str:
    return (
        json.dumps(
            to_jsonable(value),
            ensure_ascii=False,
            sort_keys=True,
            indent=indent,
            allow_nan=False,
        )
        + "\n"
    )


def diagram_payload(
    spec: DiagramSpec,
    layout: LayoutResult,
    *,
    symbol_metadata: Mapping[str, object] | None = None,
    traceability: OutputTraceability | None = None,
) -> dict[str, object]:
    """Return the complete machine-auditable companion payload."""

    positions = {
        node_id: {"x": point.x, "y": point.y}
        for node_id, point in sorted(layout.positions.items())
    }
    payload: dict[str, object] = {
        "schema_version": spec.schema_version,
        "kind": spec.kind,
        "id": spec.diagram_id,
        "title": spec.title,
        "description": spec.description,
        "dataset_fingerprint": spec.dataset_fingerprint,
        "public_api_version": spec.public_api_version,
        "context_version": spec.context_version,
        "schema_contract_version": spec.schema_contract_version,
        "layout": {
            "kind": layout.kind,
            "coordinate_semantics": "non_geographical",
            "width": layout.width,
            "height": layout.height,
            "positions": positions,
            "layers": layout.layers,
        },
        "metadata": spec.metadata,
        "roots": spec.roots,
        "symbols": symbol_metadata or {},
        "nodes": tuple(sorted(spec.nodes, key=lambda item: item.node_id)),
        "edges": tuple(sorted(spec.edges, key=lambda item: item.edge_id)),
        "diagnostics": spec.diagnostics,
    }
    if traceability is not None:
        payload.update(
            {
                "preprocessing_version": traceability.preprocessing_version,
                "module_version": traceability.module_version,
                "code_snapshot": traceability.code_snapshot,
            }
        )
    return payload


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_text_artifact(path: str | Path, content: str) -> Path:
    """Atomically write one deterministic UTF-8 text artifact."""

    destination = Path(path)
    _atomic_write_text(destination, content)
    return destination


def write_output_pair(
    spec: DiagramSpec,
    layout: LayoutResult,
    svg_text: str,
    output_dir: str | Path,
    *,
    symbol_metadata: Mapping[str, object] | None = None,
    traceability: OutputTraceability | None = None,
) -> tuple[Path, Path]:
    """Write ``<kind>.svg`` and the same-basename ``<kind>.json``."""

    destination = Path(output_dir)
    svg_path = destination / f"{spec.kind}.svg"
    json_path = destination / f"{spec.kind}.json"
    _atomic_write_text(
        json_path,
        stable_json_dumps(
            diagram_payload(
                spec,
                layout,
                symbol_metadata=symbol_metadata,
                traceability=traceability,
            )
        ),
    )
    _atomic_write_text(svg_path, svg_text)
    return svg_path, json_path


__all__ = [
    "diagram_payload",
    "stable_json_dumps",
    "to_jsonable",
    "write_output_pair",
    "write_text_artifact",
]
