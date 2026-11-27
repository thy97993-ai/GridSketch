"""Formal station_total station-total preparation and rendering entry point."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import json
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from typing import Mapping

from .diagrams import DiagramSpec
from .layout import LayoutResult, Point
from .outputs import to_jsonable
from .station_presentation import (
    StationPresentationOptions,
    finalize_station_presentation,
)
from .station_region_analysis import analyze_station_regions
from .station_region_optimization import (
    RegionOptimizationOptions,
    optimize_expanded_candidates,
    optimize_region_routes,
)
from .station_region_options import (
    RegionAnalysisOptions,
    RegionLayoutOptions,
    RegionPlacementOptions,
    RegionRoutingOptions,
)
from .station_region_placement import place_station_regions
from .station_region_routing import route_station_regions
from .station_svg import render_station_svg
from .station_switch_expansion import SwitchExpansionOptions, expand_station_switches


_OPTION_CLASSES = {
    "analysis": RegionAnalysisOptions,
    "layout": RegionLayoutOptions,
    "placement": RegionPlacementOptions,
    "routing": RegionRoutingOptions,
    "optimization": RegionOptimizationOptions,
    "switch_expansion": SwitchExpansionOptions,
    "presentation": StationPresentationOptions,
}


@dataclass(frozen=True)
class PreparedStationRender:
    """Source-faithful specification plus the completed formal drawing."""

    spec: DiagramSpec
    layout: LayoutResult
    svg_text: str
    drawing: Mapping[str, object]

    @property
    def geometry(self) -> Mapping[str, object]:
        return self.drawing


def _read_options(value: str | Path | Mapping[str, object]) -> dict[str, object]:
    if isinstance(value, Mapping):
        return dict(value)
    path = Path(value).expanduser().resolve()
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"station output options must be a JSON object: {path}")
    return parsed


def _merge_options(base: dict[str, object], override: Mapping[str, object]) -> None:
    unknown = sorted(set(override) - set(_OPTION_CLASSES))
    if unknown:
        raise ValueError(f"unknown station output option sections: {', '.join(unknown)}")
    for section, values in override.items():
        if not isinstance(values, Mapping):
            raise ValueError(f"station output option section {section} must be an object")
        current = base.setdefault(section, {})
        assert isinstance(current, dict)
        current.update(values)


def load_station_output_options(
    *,
    config: str | Path | Mapping[str, object] | None = None,
    options: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Load centralized defaults, then apply a config and call-local overrides."""

    default_path = resource_path("modules/diagrams/src/grid_diagrams/station_output_options.json")
    resolved = _read_options(default_path)
    if config is not None:
        _merge_options(resolved, _read_options(config))
    if options is not None:
        _merge_options(resolved, options)
    return resolved


def _build_option_instances(config: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for section, cls in _OPTION_CLASSES.items():
        values = config.get(section, {})
        if not isinstance(values, Mapping):
            raise ValueError(f"station output option section {section} must be an object")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"unknown {section} options: {', '.join(unknown)}")
        result[section] = cls(**values)
    return result


def _center(box: Mapping[str, object]) -> Point:
    return Point(
        float(box["x"]) + float(box["width"]) / 2,
        float(box["y"]) + float(box["height"]) / 2,
    )


def _formal_layout(spec: DiagramSpec, drawing: Mapping[str, object]) -> LayoutResult:
    regions = tuple(drawing.get("regions", ()))
    switches = tuple(drawing.get("switches", ()))
    region_by_station = {str(row["station_id"]): row for row in regions}
    positions: dict[str, Point] = {}

    for node in spec.nodes:
        if node.kind == "station":
            station_id = str(node.station_id or node.raw_id)
            region = region_by_station.get(station_id)
            if region is not None:
                positions[node.node_id] = _center(region["bounds"])
        elif node.kind == "feeder":
            station_id = str(node.station_id or "")
            region = region_by_station.get(station_id)
            if region is not None and node.node_id in region["nodes"]:
                positions[node.node_id] = _center(region["nodes"][node.node_id])

    for switch in switches:
        center = switch["center"]
        positions[str(switch["node_id"])] = Point(
            float(center["x"]), float(center["y"])
        )

    node_ids = {node.node_id for node in spec.nodes}
    missing = sorted(node_ids - set(positions))
    extra = sorted(set(positions) - node_ids)
    if missing or extra:
        raise ValueError(
            f"formal station layout identity mismatch: missing={missing}, extra={extra}"
        )

    bounds = drawing["bounds"]
    svg_view_box = {
        "x": float(bounds["x"]),
        "y": float(bounds["y"]) - 72.0,
        "width": float(bounds["width"]),
        "height": float(bounds["height"]) + 144.0,
    }
    layers = tuple(
        tuple(sorted(node.node_id for node in spec.nodes if node.kind == kind))
        for kind in ("station", "feeder", "tie_switch")
    )
    layers = tuple(layer for layer in layers if layer)
    return LayoutResult(
        kind="station_region_switch_expanded",
        positions=positions,
        layers=layers,
        width=svg_view_box["width"],
        height=svg_view_box["height"],
        metadata={
            "layout_stage": "formal_station_total",
            "geometry_stage": drawing.get("stage"),
            "coordinate_semantics": "non_geographical",
            "bounds": to_jsonable(bounds),
            "svg_view_box": svg_view_box,
            "step6_passed": bool(drawing.get("step6_passed")),
            "optimization": to_jsonable(drawing.get("optimization", {})),
        },
    )


def _node_geometry(
    spec: DiagramSpec, drawing: Mapping[str, object]
) -> dict[str, object]:
    result: dict[str, object] = {}
    visible_labels = {
        str(label["node_id"]): label for label in drawing.get("visible_labels", ())
    }
    station_nodes = {
        str(node.station_id or node.raw_id): node.node_id
        for node in spec.nodes
        if node.kind == "station"
    }
    for region in drawing.get("regions", ()):
        station_node_id = station_nodes.get(str(region["station_id"]))
        if station_node_id:
            result[station_node_id] = {"body": region["bounds"], "role": "station_region"}
        for feeder_id, box in region["nodes"].items():
            result[str(feeder_id)] = {"body": box, "role": "feeder"}
    for switch in drawing.get("switches", ()):
        switch_id = str(switch["node_id"])
        label = visible_labels[switch_id]
        result[switch_id] = {
            "body": switch["glyph_bounds"],
            "label_bounds": label["bounds"],
            "label_rotation": label["rotation"],
            "role": "tie_switch",
        }
    return result


def _edge_routes(drawing: Mapping[str, object]) -> dict[str, object]:
    return {
        str(edge["edge_id"]): edge["points"]
        for edge in drawing.get("source_edges", ())
    }


def prepare_station_interconnection_render(
    source_spec: DiagramSpec,
    *,
    options: Mapping[str, object] | None = None,
    config: str | Path | Mapping[str, object] | None = None,
    progress=None,
) -> PreparedStationRender:
    """Run the formal analysis-to-SVG chain for one station-total source."""

    if source_spec.kind != "station_total":
        raise ValueError("formal station renderer requires a station_total source")
    resolved_config = load_station_output_options(config=config, options=options)
    selected = _build_option_instances(resolved_config)

    analysis = analyze_station_regions(source_spec, options=selected["analysis"])
    placed = place_station_regions(
        analysis,
        layout_options=selected["layout"],
        options=selected["placement"],
    )
    routed = route_station_regions(placed, options=selected["routing"])
    ranked, report = optimize_region_routes(
        analysis,
        layout_options=selected["layout"],
        placement_options=selected["placement"],
        routing_options=selected["routing"],
        options=selected["optimization"],
        baseline=routed,
        progress=progress,
    )

    def expand(spec: DiagramSpec, candidate: Mapping[str, object]):
        return expand_station_switches(
            spec,
            candidate,
            options=selected["switch_expansion"],
        )

    expanded = optimize_expanded_candidates(
        source_spec,
        ranked,
        report,
        expand=expand,
        metrics=lambda candidate: candidate["metrics"],
        options=selected["optimization"],
        progress=progress,
    )
    drawing = finalize_station_presentation(
        expanded,
        options=selected["presentation"],
    )
    if not drawing.get("step6_passed"):
        raise ValueError("formal station presentation did not pass step 6")

    layout = _formal_layout(source_spec, drawing)
    metadata = {
        **source_spec.metadata,
        "is_complete_diagram": True,
        "expanded_switch_count": len(drawing.get("switches", ())),
        "station_output_options": {
            name: asdict(value) for name, value in selected.items()
        },
        "station_total_geometry": to_jsonable(drawing),
        "edge_routes": to_jsonable(_edge_routes(drawing)),
        "node_geometry": to_jsonable(_node_geometry(source_spec, drawing)),
        "layout_summary": to_jsonable(layout.metadata),
        "step6_passed": True,
    }
    spec = replace(source_spec, metadata=metadata)
    return PreparedStationRender(
        spec=spec,
        layout=layout,
        svg_text=render_station_svg(drawing),
        drawing=drawing,
    )


__all__ = [
    "PreparedStationRender",
    "load_station_output_options",
    "prepare_station_interconnection_render",
]
