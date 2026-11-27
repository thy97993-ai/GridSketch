"""Stable, source-frozen generation API for the four module-5.3 views."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
import json
from math import isfinite
from pathlib import Path
from typing import Mapping

from grid_model import GridScope

from .adapter import ContextAdapter
from .dataset_index import ResolvedDiagramInput, load_diagram_context
from .diagrams import build_station_overview_diagram, build_tie_relation_diagram
from .generation_options import (
    build_single_line_drawing_rules,
    load_generation_defaults,
)
from .models import MODULE_VERSION, NodeKind
from .outputs import to_jsonable, write_output_pair
from .relation_color_renderer import render_color_relation_output
from .single_line import generate_single_line_diagram
from .station_interconnection_renderer import (
    _OPTION_CLASSES,
    _build_option_instances,
    prepare_station_interconnection_render,
)
from .svg_trace import generate_supply_trace
from .symbols import symbol_library_metadata
from .tie_catalog import TieRelationCatalog, load_feeder_tie_catalog
from .topology import build_incidence_topology
from .trace import MAX_TRACE_PATHS


SCHEMA_VERSION = 1
PROVIDER_VERSION = {"api": 1, "module": MODULE_VERSION}
KINDS = ("single_line", "tie_relation", "station_total", "supply_trace")

_KIND_LABELS = {
    "single_line": ("单馈线完整单线图", "馈线"),
    "tie_relation": ("单线联络关系图", "馈线"),
    "station_total": ("全站馈线联络总图", "变电站"),
    "supply_trace": ("供电电源追溯图", "目标设备"),
}

_CUSTOM_FIELDS: dict[str, tuple[dict[str, object], ...]] = {
    "single_line": (
        {
            "key": "style.canvas_background",
            "label": "画布背景色",
            "type": "color",
        },
        {
            "key": "style.edge_stroke",
            "label": "线路颜色",
            "type": "color",
        },
        {
            "key": "style.edge_stroke_width",
            "label": "线路宽度",
            "type": "number",
            "minimum": 0.1,
        },
        {
            "key": "style.label_font_size",
            "label": "设备标签字号",
            "type": "number",
            "minimum": 1,
        },
        {
            "key": "style.station_title_font_size",
            "label": "站房标题字号",
            "type": "number",
            "minimum": 1,
        },
        {
            "key": "layout.canvas_margin",
            "label": "画布外边距",
            "type": "number",
            "minimum": 1,
        },
        {
            "key": "layout.obstacle_clearance",
            "label": "线路避障净距",
            "type": "number",
            "minimum": 0,
        },
        {
            "key": "layout.macro_node_gap_x",
            "label": "宏节点水平间距",
            "type": "number",
            "minimum": 1,
        },
        {
            "key": "layout.port_corner_clearance",
            "label": "站房端口拐角留白",
            "type": "number",
            "minimum": 0.1,
            "group": "advanced",
        },
        {
            "key": "layout.route_track_gap",
            "label": "平行线路优选间距",
            "type": "number",
            "minimum": 0.1,
            "group": "advanced",
        },
        {
            "key": "layout.band_gap_y",
            "label": "馈线带垂直间距",
            "type": "number",
            "minimum": 1,
        },
        {
            "key": "layout.component_gap",
            "label": "独立组件间距",
            "type": "number",
            "minimum": 1,
        },
        {
            "key": "quality.strict",
            "label": "严格质量检查",
            "type": "boolean",
            "group": "advanced",
        },
    ),
    "tie_relation": (
        {
            "key": "layout.max_switches_per_panel",
            "label": "每个联络面板最多开关数",
            "type": "integer",
            "minimum": 1,
        },
    ),
    "supply_trace": (
        {
            "key": "trace.mode",
            "label": "供电路径搜索模式",
            "type": "choice",
            "choices": ["definite", "possible"],
        },
        {
            "key": "trace.max_paths",
            "label": "当前电源路径展开上限（默认 10，最多 50；调大将增加耗时和图幅）",
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_TRACE_PATHS,
        },
        {
            "key": "display.backup_path_policy",
            "label": "备供路径显示策略",
            "type": "choice",
            "choices": ["one_representative_per_source_bus", "all"],
        },
    ),
}


def _read_defaults(kind: str) -> dict[str, object]:
    return load_generation_defaults(kind)


def _nested_value(values: Mapping[str, object], key: str) -> object:
    current: object = values
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ValueError(f"missing configured parameter {key!r}")
        current = current[part]
    return current


def _station_fields(defaults: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    result: list[dict[str, object]] = []
    for group, cls in _OPTION_CLASSES.items():
        for item in fields(cls):
            metadata = dict(item.metadata)
            default = _nested_value(defaults, f"{group}.{item.name}")
            field_type = str(metadata.get("type") or "string")
            choices = metadata.get("choices")
            if field_type == "metric_order":
                field_type = "string_list"
            elif field_type == "string" and choices:
                field_type = "choice"
            elif field_type == "string" and (
                item.name.endswith("_color")
                or item.name.endswith("_fill")
                or item.name.endswith("_border")
            ):
                field_type = "color"
            descriptor: dict[str, object] = {
                "key": f"{group}.{item.name}",
                "label": str(metadata.get("label") or item.name),
                "type": field_type,
                "default": to_jsonable(default),
                "group": group,
            }
            if metadata.get("minimum") is not None:
                descriptor["minimum"] = metadata["minimum"]
            if choices:
                descriptor["choices"] = list(choices)
            if default is None:
                descriptor["nullable"] = True
            result.append(descriptor)
    return tuple(result)


def _field_descriptors(kind: str, defaults: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    if kind == "station_total":
        return _station_fields(defaults)
    result = []
    for template in _CUSTOM_FIELDS[kind]:
        descriptor = dict(template)
        descriptor["default"] = to_jsonable(
            _nested_value(defaults, str(descriptor["key"]))
        )
        descriptor.setdefault("group", str(descriptor["key"]).split(".", 1)[0])
        result.append(descriptor)
    return tuple(result)


def describe() -> dict[str, object]:
    """Describe targets and UI-ready parameters for every independent view."""

    kinds = []
    for kind in KINDS:
        defaults = _read_defaults(kind)
        label, target_label = _KIND_LABELS[kind]
        kinds.append(
            {
                "id": kind,
                "label": label,
                "target_label": target_label,
                "defaults": deepcopy(defaults),
                "fields": [deepcopy(item) for item in _field_descriptors(kind, defaults)],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "provider_version": deepcopy(PROVIDER_VERSION),
        "kinds": kinds,
    }


def _merge_known(
    base: dict[str, object],
    override: Mapping[str, object],
    *,
    prefix: str = "",
) -> None:
    for key, value in override.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in base:
            raise ValueError(f"unknown parameter {path!r}")
        current = base[key]
        if isinstance(current, Mapping):
            if not isinstance(value, Mapping):
                raise ValueError(f"parameter section {path!r} must be an object")
            mutable = dict(current)
            _merge_known(mutable, value, prefix=path)
            base[key] = mutable
        else:
            if isinstance(value, Mapping):
                raise ValueError(f"parameter {path!r} must be a scalar or list")
            base[key] = value


def _validate_parameter(descriptor: Mapping[str, object], value: object) -> None:
    key = str(descriptor["key"])
    if value is None:
        if descriptor.get("nullable"):
            return
        raise ValueError(f"parameter {key!r} must not be null")
    kind = descriptor["type"]
    if kind == "integer":
        valid = type(value) is int
    elif kind == "number":
        valid = type(value) in (int, float) and isfinite(float(value))
    elif kind == "boolean":
        valid = type(value) is bool
    elif kind in {"choice", "string", "color"}:
        valid = isinstance(value, str)
    elif kind == "string_list":
        valid = isinstance(value, (list, tuple)) and all(
            isinstance(item, str) for item in value
        )
    else:
        raise ValueError(f"parameter {key!r} has unsupported schema type {kind!r}")
    if not valid:
        raise ValueError(f"parameter {key!r} has invalid {kind} value")
    if descriptor.get("minimum") is not None and value < descriptor["minimum"]:  # type: ignore[operator]
        raise ValueError(f"parameter {key!r} must be >= {descriptor['minimum']}")
    if descriptor.get("maximum") is not None and value > descriptor["maximum"]:  # type: ignore[operator]
        raise ValueError(f"parameter {key!r} must be <= {descriptor['maximum']}")
    if descriptor.get("choices") is not None and value not in descriptor["choices"]:  # type: ignore[operator]
        raise ValueError(f"parameter {key!r} must be one of {descriptor['choices']}")


def resolve_parameters(
    kind: str,
    parameters: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Merge partial nested parameters with file defaults and validate them."""

    defaults = _read_defaults(kind)
    if parameters is not None:
        if not isinstance(parameters, Mapping):
            raise ValueError("parameters must be an object")
        _merge_known(defaults, parameters)
    for descriptor in _field_descriptors(kind, defaults):
        _validate_parameter(descriptor, _nested_value(defaults, str(descriptor["key"])))
    if kind == "station_total":
        # Reuse the renderer's dataclass validation, including its cross-field
        # requirements, before a request is persisted or generation begins.
        _build_option_instances(defaults)
    return deepcopy(to_jsonable(defaults))


def _absolute_path(
    source: Mapping[str, object],
    key: str,
    *,
    required: bool,
    directory: bool,
) -> Path | None:
    value = source.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ValueError(f"source.{key} is required")
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        raise ValueError(f"source.{key} must be an absolute path")
    path = path.resolve()
    exists = path.is_dir() if directory else path.exists()
    if not exists:
        expected = "directory" if directory else "path"
        raise FileNotFoundError(f"source.{key} {expected} does not exist: {path}")
    return path


def _source_paths(source: Mapping[str, object], kind: str) -> dict[str, object]:
    if not isinstance(source, Mapping):
        raise ValueError("source must be an object")
    dataset_dir = _absolute_path(
        source, "dataset_dir", required=True, directory=True
    )
    context_artifact = _absolute_path(
        source, "context_artifact", required=False, directory=False
    )
    catalog = (
        _absolute_path(
            source,
            "feeder_tie_catalog",
            required=True,
            directory=False,
        )
        if kind in {"tie_relation", "station_total"}
        else None
    )
    run_id = source.get("run_id")
    snapshot_id = source.get("snapshot_id")
    if kind in {"tie_relation", "station_total"}:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"{kind} requires source.run_id")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError(f"{kind} requires source.snapshot_id")
    return {
        "dataset_dir": dataset_dir,
        "context_artifact": context_artifact,
        "feeder_tie_catalog": catalog,
        "run_id": run_id.strip() if isinstance(run_id, str) else None,
        "snapshot_id": snapshot_id.strip() if isinstance(snapshot_id, str) else None,
        "run_status": source.get("run_status"),
    }


def _context(paths: Mapping[str, object]):
    context_artifact = paths["context_artifact"]
    dataset_dir = paths["dataset_dir"]
    resolved = ResolvedDiagramInput(
        context_artifact=context_artifact if isinstance(context_artifact, Path) else None,
        dataset_dir=dataset_dir if isinstance(dataset_dir, Path) else None,
        feeder_tie_catalog=None,
        active_index=None,
        mode=(
            "explicit_context_with_dataset_verification"
            if context_artifact is not None
            else "explicit_dataset_dir"
        ),
    )
    return load_diagram_context(resolved)


def _catalog(paths: Mapping[str, object], state_view: str = "auto") -> TieRelationCatalog:
    return load_feeder_tie_catalog(
        paths["feeder_tie_catalog"],
        expected_run_id=str(paths["run_id"]),
        expected_snapshot_id=str(paths["snapshot_id"]),
        state_view=state_view,
    )


def _target(raw_id: object, name: object) -> dict[str, str]:
    identifier = str(raw_id)
    display_name = str(name or identifier)
    return {
        "id": identifier,
        "name": display_name,
        "label": display_name if display_name == identifier else f"{display_name}（{identifier}）",
    }


def list_targets(source: dict, kind: str) -> list[dict[str, str]]:
    """List targets from the request's explicit frozen sources only."""

    paths = _source_paths(source, kind)
    if kind == "single_line":
        adapter = ContextAdapter.from_context(_context(paths))
        values = (
            _target(item.raw_id, item.name)
            for item in adapter.context.catalog.feeders.list(
                scope=GridScope.DISTRIBUTION
            )
        )
    elif kind == "supply_trace":
        from .trace_targets import is_supported_target_type

        adapter = ContextAdapter.from_context(_context(paths))
        topology = build_incidence_topology(adapter).topology
        values = (
            _target(node.key.raw_id, node.name)
            for node in topology.nodes
            if node.key.kind is NodeKind.EQUIPMENT
            and is_supported_target_type(node.equipment_type_code)
        )
    elif kind == "tie_relation":
        values = (
            _target(item["feeder_id"], item.get("feeder_name"))
            for item in _catalog(paths).feeders
        )
    elif kind == "station_total":
        stations = {
            str(item["station_id"]): item.get("station_name")
            for item in _catalog(paths).feeders
            if item.get("station_id")
        }
        values = (_target(identifier, stations[identifier]) for identifier in stations)
    else:
        raise ValueError(f"unsupported diagram kind {kind!r}")
    return sorted(values, key=lambda item: (item["name"].casefold(), item["id"]))


def _diagnostics(json_path: Path) -> list[object]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    diagnostics = payload.get("diagnostics", [])
    return diagnostics if isinstance(diagnostics, list) else []


def _source_metadata(paths: Mapping[str, object]) -> dict[str, object]:
    return {
        "mode": "explicit_frozen_source",
        "dataset_dir": str(paths["dataset_dir"]),
        "context_artifact": (
            str(paths["context_artifact"])
            if paths["context_artifact"] is not None
            else None
        ),
        "feeder_tie_catalog": (
            str(paths["feeder_tie_catalog"])
            if paths["feeder_tie_catalog"] is not None
            else None
        ),
        "run_id": paths["run_id"],
        "snapshot_id": paths["snapshot_id"],
        "run_status": paths["run_status"],
    }


def _preflight_pair(output_dir: Path, kind: str) -> None:
    existing = [
        output_dir / f"{kind}.{suffix}"
        for suffix in ("svg", "json")
        if (output_dir / f"{kind}.{suffix}").exists()
    ]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing outputs: "
            + ", ".join(path.name for path in existing)
        )


def generate(
    kind: str,
    source: dict,
    target: str,
    parameters: dict,
    output_dir: Path,
    progress=None,
    state_view: str = "auto",
) -> dict[str, object]:
    """Generate exactly one selected view from explicit frozen source paths."""

    if kind not in KINDS:
        raise ValueError(f"unsupported diagram kind {kind!r}")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be non-empty text")
    effective = resolve_parameters(kind, parameters)
    paths = _source_paths(source, kind)
    destination = Path(output_dir).expanduser().resolve()
    warnings: list[str] = []

    if kind == "single_line":
        result = generate_single_line_diagram(
            output_dir=destination,
            feeder_selector=target,
            context_artifact=paths["context_artifact"],
            dataset_dir=paths["dataset_dir"],
            strict_quality=bool(effective["quality"]["strict"]),
            drawing_rules=build_single_line_drawing_rules(effective),
        )
        if not result.quality.get("passed", False):
            warnings.append("single-line quality checks did not all pass")
        payload = {
            "svg_path": str(result.svg_path),
            "json_path": str(result.json_path),
            "summary_path": str(result.summary_path),
            "station_audit_dir": str(destination / "station_audit"),
        }
    elif kind == "supply_trace":
        result = generate_supply_trace(
            target_selector=target,
            output_dir=destination,
            trace_mode=str(effective["trace"]["mode"]),
            max_paths=int(effective["trace"]["max_paths"]),
            display_backup_policy=str(effective["display"]["backup_path_policy"]),
            dataset_dir=paths["dataset_dir"],
            context_artifact=paths["context_artifact"],
            progress_callback=progress,
        )
        payload = {
            "svg_path": str(result.output_svg),
            "json_path": str(result.output_json),
            "summary_path": str(result.summary_path),
            "source_svg_path": str(result.source_svg) if result.source_svg is not None else None,
        }
    else:
        _preflight_pair(destination, kind)
        catalog = _catalog(paths, state_view=state_view)
        if kind == "tie_relation":
            spec = build_tie_relation_diagram(catalog, focus_feeder_id=target)
            svg_text, layout = render_color_relation_output(
                spec,
                max_switches_per_panel=int(
                    effective["layout"]["max_switches_per_panel"]
                ),
            )
        else:
            spec = build_station_overview_diagram(
                catalog, station_selector=target
            )
            prepared = prepare_station_interconnection_render(
                spec,
                options=effective,
                progress=progress,
            )
            spec, layout, svg_text = (
                prepared.spec,
                prepared.layout,
                prepared.svg_text,
            )
        spec = replace(
            spec,
            metadata={
                **spec.metadata,
                "input_dataset": _source_metadata(paths),
                "generation_parameters": effective,
            },
        )
        svg_path, json_path = write_output_pair(
            spec,
            layout,
            svg_text,
            destination,
            symbol_metadata=symbol_library_metadata(),
        )
        payload = {"svg_path": str(svg_path), "json_path": str(json_path)}

    json_path = Path(str(payload["json_path"]))
    return {
        "kind": kind,
        "provider_version": deepcopy(PROVIDER_VERSION),
        **payload,
        "diagnostics": _diagnostics(json_path),
        "warnings": warnings,
        "parameters": effective,
    }


__all__ = [
    "KINDS",
    "PROVIDER_VERSION",
    "SCHEMA_VERSION",
    "describe",
    "generate",
    "list_targets",
    "resolve_parameters",
]
