"""supply_trace generation from model context, with an explicit semantic-SVG adapter."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from html import escape
import inspect
import json
import re
from math import atan2, cos, pi, sin
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Callable, Mapping

from .diagrams import (
    DiagramEdge,
    DiagramNode,
    DiagramSpec,
    _supply_trace_display_backup_path_indexes,
    build_supply_trace_diagram,
    build_supply_trace_display_projection,
    resolve_target_node,
    resolve_target_node_interactive,
)
from .outputs import stable_json_dumps, write_output_pair, write_text_artifact
from .single_line import prepare_single_line_render
from .svg_contract import (
    SvgTraceInput,
    build_supply_trace_from_svg,
    load_svg_trace_input,
)
from .trace import MAX_TRACE_PATHS
from .trace_visual_style import path_style, switch_record, collapsed_state_markup, STATE_LABELS
from .relation_switch_style import STATE_LEGEND, horizontal_relation_switch_markup
from .trace_context import TraceContext, build_trace_context, build_station_context


_UNRESOLVED_ROOM_AUXILIARY_CODES = frozenset({"1702", "1719"})
# A station whose only drawable equipment is a bus is still a meaningful
# corridor waypoint.  The feeder segments themselves use unresolved room
# ownership (TMP00003683) and remain hidden; their bus-only station endpoints
# are recovered from the single_line semantic SVG and rendered as compact stations.
_FEEDER_ONLY_STATION_EQUIPMENT_CODES = frozenset({"1710"})


_ProgressCallback = Callable[[str], None]

_TRACE_DISPLAY_LABEL_ORDER = (
    "源端已定位（源母线未解析）",
    "跨站可达电源路径",
    "跨馈线可达电源路径",
    "当前供电路径",
    "备供路径",
)


def _trace_path_metadata_by_index(spec: DiagramSpec) -> dict[int, Mapping[str, object]]:
    rows = spec.metadata.get("trace_paths", ())
    if not isinstance(rows, (tuple, list)):
        return {}
    result: dict[int, Mapping[str, object]] = {}
    for fallback_index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        try:
            index = int(row.get("path_index", fallback_index))
        except (TypeError, ValueError):
            index = fallback_index
        result[index] = row
    return result


def _trace_path_resolution(
    path: object | None,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Resolve one current-path display class without inventing ownership."""

    row = metadata or {}
    source_bus = getattr(path, "source_bus", None) if path is not None else None
    source_bus_key = (
        getattr(path, "source_bus_key", None) if path is not None else None
    )
    metadata_source_bus = row.get("source_bus")
    explicit_source_status = (
        getattr(path, "source_status", None) if path is not None else None
    ) or row.get("source_status")
    if explicit_source_status in {"bus_reached", "interface_only"}:
        source_status = str(explicit_source_status)
    else:
        source_status = (
            "bus_reached"
            if source_bus is not None
            or source_bus_key is not None
            or metadata_source_bus is not None
            else "interface_only"
        )

    actual_station_id = str(
        getattr(source_bus, "station_id", None)
        or row.get("actual_station_id")
        or ""
    ).strip() or None
    expected_station_id = str(
        (getattr(path, "expected_station_id", None) if path is not None else None)
        or row.get("expected_station_id")
        or ""
    ).strip() or None
    raw_crossed_feeders = (
        getattr(path, "crossed_feeder_ids", None) if path is not None else None
    )
    if raw_crossed_feeders is None:
        raw_crossed_feeders = row.get("crossed_feeder_ids", ())
    if isinstance(raw_crossed_feeders, str):
        raw_crossed_feeders = (raw_crossed_feeders,)
    crossed_feeder_ids = tuple(
        sorted(
            {
                str(value).strip()
                for value in (raw_crossed_feeders or ())
                if str(value).strip()
            }
        )
    )

    explicit_ownership = (
        getattr(path, "ownership_status", None) if path is not None else None
    ) or row.get("ownership_status")
    if explicit_ownership in {
        "station_mismatch",
        "cross_feeder",
        "aligned",
        "unverified",
    }:
        ownership_status = str(explicit_ownership)
    elif actual_station_id and expected_station_id and actual_station_id != expected_station_id:
        ownership_status = "station_mismatch"
    elif crossed_feeder_ids:
        ownership_status = "cross_feeder"
    elif actual_station_id and expected_station_id:
        ownership_status = "aligned"
    else:
        ownership_status = "unverified"

    explicit_label = (
        getattr(path, "display_label", None) if path is not None else None
    ) or row.get("display_label")
    if explicit_label:
        display_label = str(explicit_label)
    elif source_status == "interface_only":
        display_label = "源端已定位（源母线未解析）"
    elif ownership_status == "station_mismatch":
        display_label = "跨站可达电源路径"
    elif crossed_feeder_ids or ownership_status == "cross_feeder":
        display_label = "跨馈线可达电源路径"
    else:
        display_label = "当前供电路径"
    if display_label == "主供路径":
        display_label = "当前供电路径"

    return {
        "source_status": source_status,
        "ownership_status": ownership_status,
        "display_label": display_label,
        "actual_station_id": actual_station_id,
        "expected_station_id": expected_station_id,
        "crossed_feeder_ids": crossed_feeder_ids,
        "resolution_reason": (
            getattr(path, "resolution_reason", None) if path is not None else None
        )
        or row.get("resolution_reason"),
    }


def _trace_path_resolutions(
    spec: DiagramSpec,
    trace_result: object,
) -> dict[tuple[str, int], dict[str, object]]:
    metadata_by_index = _trace_path_metadata_by_index(spec)
    return {
        ("current", index): _trace_path_resolution(
            path,
            metadata_by_index.get(index),
        )
        for index, path in enumerate(getattr(trace_result, "paths", ()), start=1)
    }


def _source_resolution_summary(
    spec: DiagramSpec,
    trace_result: object,
) -> dict[str, int]:
    resolutions = list(_trace_path_resolutions(spec, trace_result).values())
    if not resolutions:
        resolutions = [
            _trace_path_resolution(None, row)
            for _, row in sorted(_trace_path_metadata_by_index(spec).items())
        ]
    return {
        "bus_reached_path_count": sum(
            row["source_status"] == "bus_reached" for row in resolutions
        ),
        "interface_only_path_count": sum(
            row["source_status"] == "interface_only" for row in resolutions
        ),
        "cross_feeder_path_count": sum(
            bool(row["crossed_feeder_ids"])
            or row["ownership_status"] == "cross_feeder"
            for row in resolutions
        ),
        "station_mismatch_path_count": sum(
            row["ownership_status"] == "station_mismatch"
            for row in resolutions
        ),
    }


def _ordered_trace_display_labels(values: object) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    labels = {
        "当前供电路径" if str(value) == "主供路径" else str(value)
        for value in (values or ())
        if str(value).strip()
    }
    order = {label: index for index, label in enumerate(_TRACE_DISPLAY_LABEL_ORDER)}
    return tuple(sorted(labels, key=lambda label: (order.get(label, len(order)), label)))


def _trace_legend_markup(display_graph: object) -> str:
    current_labels: set[str] = set()
    has_current = False
    has_backup = False
    for edge in getattr(display_graph, "edges", ()):
        attributes = getattr(edge, "attributes", {})
        kind = str(getattr(edge, "kind", ""))
        backup_only = kind == "trace_radial_backup_spoke"
        has_backup = has_backup or backup_only or bool(
            attributes.get("backup_path_indexes")
        )
        has_current = has_current or not backup_only
        labels = attributes.get("trace_display_labels", ())
        if not labels and not backup_only:
            labels = (getattr(edge, "label", ""),)
        current_labels.update(
            label
            for label in _ordered_trace_display_labels(labels)
            if label != "备供路径"
        )
    if has_current and not current_labels:
        current_labels.add("当前供电路径")
    has_open_marker = any(
        getattr(node, "attributes", {}).get("trace_open_switch_labels")
        for node in getattr(display_graph, "nodes", ())
    )
    rows: list[tuple[str, str]] = [
        ("current", label)
        for label in _ordered_trace_display_labels(current_labels)
    ]
    if has_backup:
        rows.append(("backup", "备供路径"))
    if any(len(set(edge.attributes.get("trace_display_labels", ())) - {"备供路径"}) > 1
           for edge in getattr(display_graph, "edges", ())):
        rows.append(("current", "多类路径共用段"))
    if has_open_marker:
        rows.append(("open", "备供断开点"))
    rows.extend(("state", label) for _, _, _, label in STATE_LEGEND)
    if any(
        (record is not None and record["state"] == "unknown")
        or any(item["state"] == "unknown" for item in node.attributes.get("trace_collapsed_switch_states", ()))
        for node in getattr(display_graph, "nodes", ())
        for record in (switch_record(node),)
    ):
        rows.append(("state", "状态未解析"))
    markup: list[str] = [f'<g id="legend" data-count="{len(rows)}">']
    for index, (kind, label) in enumerate(rows):
        y = 28 + index * 20
        if kind == "state":
            state, _, color, _ = next((row for row in STATE_LEGEND if row[3] == label),
                                      ("unknown", False, "#64748b", "状态未解析"))
            symbol = '<g transform="translate(20 0)">' + horizontal_relation_switch_markup('1705', color, state, 28) + '</g>'
            text_x = 50
        elif kind == "open":
            symbol = (
                '<g class="trace-open-switch-marker" transform="translate(8 0)">'
                '<circle cx="0" cy="0" r="10"/><text x="0" y="3" '
                'text-anchor="middle">分位</text></g>'
            )
            text_x = 22
        else:
            edge_class = (
                "edge-trace_radial_backup_spoke"
                if kind == "backup"
                else "edge-trace_radial_spoke"
            )
            symbol = (
                f'<g class="edge edge-derived {edge_class}">'
                f'<path style="{path_style((label,), backup=kind == "backup")}" d="M0 0L40 0"/></g>'
            )
            text_x = 50
        markup.append(
            f'<g class="legend-row" transform="translate(24 {y})">'
            f'{symbol}<text class="legend-label" x="{text_x}" y="4">'
            f'{escape(STATE_LABELS.get(label, label))}</text></g>'
        )
    markup.append("</g>")
    return "".join(markup)


class _ProgressTicker:
    """Emit a phase message and periodic elapsed-time heartbeats.

    SQL snapshot loading and topology construction are intentionally kept in
    the existing library calls.  A small daemon ticker makes those long calls
    observable without changing the public data-loading API or polluting
    stdout (which remains machine-readable JSON in the CLI).
    """

    def __init__(
        self,
        callback: _ProgressCallback | None,
        phase: str,
        *,
        interval_seconds: float = 10.0,
    ) -> None:
        self._callback = callback
        self._phase = phase
        self._interval_seconds = interval_seconds
        self._started = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_ProgressTicker":
        if self._callback is None:
            return self
        self._callback(f"开始：{self._phase}")
        self._thread = threading.Thread(
            target=self._run,
            name="gridsketch-5-3-4-progress",
            daemon=True,
        )
        self._thread.start()
        return self

    def _run(self) -> None:
        assert self._callback is not None
        while not self._stop.wait(self._interval_seconds):
            elapsed = time.monotonic() - self._started
            self._callback(f"仍在处理：{self._phase}（已耗时 {elapsed:.1f} 秒）")

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._callback is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        elapsed = time.monotonic() - self._started
        suffix = "失败" if exc_type is not None else "完成"
        self._callback(f"{suffix}：{self._phase}（耗时 {elapsed:.1f} 秒）")


def _progress(callback: _ProgressCallback | None, message: str) -> None:
    if callback is not None:
        callback(message)


def _target_prompt_output(
    progress_callback: _ProgressCallback | None,
    message: str,
) -> None:
    """Send target-selection messages through the normal progress channel."""

    if progress_callback is not None:
        _progress(progress_callback, message)
    else:
        print(message)


def _resolve_target(
    topology: object,
    target_selector: str,
    *,
    feeder_selector: str | None = None,
    feeder_names: Mapping[str, str] | None = None,
    interactive: bool = False,
    progress_callback: _ProgressCallback | None = None,
) -> object:
    from .trace_targets import is_supported_target_type, TARGET_TYPE_WARNING

    if not interactive:
        target = resolve_target_node(
            topology,
            target_selector,
            feeder_selector=feeder_selector,
            feeder_names=feeder_names,
        )
    else:
        target = resolve_target_node_interactive(
            topology,
            target_selector,
            feeder_selector=feeder_selector,
            feeder_names=feeder_names,
            output_func=lambda message: _target_prompt_output(
                progress_callback, message
            ),
        )
    if not is_supported_target_type(target.equipment_type_code):
        raise ValueError(TARGET_TYPE_WARNING)
    return target


def _feeder_names(adapter: object) -> dict[str, str]:
    from grid_model import GridScope

    return {
        str(item.raw_id): str(item.name or item.raw_id)
        for item in adapter.context.catalog.feeders.list(
            scope=GridScope.DISTRIBUTION
        )
    }


def _feeder_names_from_context(project_context: object) -> dict[str, str]:
    from .adapter import ContextAdapter

    return _feeder_names(ContextAdapter.from_context(project_context))


@dataclass(frozen=True)
class SvgTraceGenerationResult:
    """Trace outputs; source_svg is absent for direct model generation."""

    source_svg: Path | None
    target_raw_id: str
    output_svg: Path
    output_json: Path
    summary_path: Path
    path_count: int
    backup_path_count: int
    quality: Mapping[str, object]


@dataclass(frozen=True)
class _TraceRadialPrepared:
    """Small renderer result for the trace-only radial projection.

    The complete ``DiagramSpec`` is deliberately kept separate from this
    display projection.  The latter is only a compact view passed to the
    canonical SVG primitives; JSON is still written from the complete spec.
    """

    spec: DiagramSpec
    layout: object
    svg_text: str
    display_node_count: int
    display_edge_count: int


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _preflight(destination: Path, *, force: bool) -> None:
    existing = tuple(
        path
        for path in (
            destination / "supply_trace.svg",
            destination / "supply_trace.json",
            destination / "generation_summary.json",
        )
        if path.exists()
    )
    if existing and not force:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"refusing to overwrite existing outputs ({names}); pass --force explicitly"
        )


def _build_supply_trace_from_full_context(
    *,
    dataset_dir: Path,
    target_selector: str,
    trace_mode: str,
    max_paths: int,
    project_context: object,
    target_feeder_selector: str | None = None,
    interactive_target_selection: bool = False,
    progress_callback: _ProgressCallback | None = None,
) -> tuple[DiagramSpec, object, TraceContext]:
    """Trace the complete model; feeder selection never limits supply paths."""
    from .trace import trace_source_paths

    trace_input = build_trace_context(project_context)
    topology, snapshot = trace_input.topology, trace_input.snapshot
    feeder_names = (
        _feeder_names_from_context(project_context)
        if interactive_target_selection or target_feeder_selector is not None
        else None
    )
    target = _resolve_target(
        topology,
        target_selector,
        feeder_selector=target_feeder_selector,
        feeder_names=feeder_names,
        interactive=interactive_target_selection,
        progress_callback=progress_callback,
    )
    trace_input = replace(trace_input, station_topology=build_station_context(
        project_context, trace_input, target.feeder_id,
    ))
    trace_result = trace_source_paths(
        topology, snapshot, target.key, mode=trace_mode, max_paths=max_paths,
        feeder_station=trace_input.feeder_station,
    )
    spec = build_supply_trace_diagram(topology, snapshot, trace_result, complete=True)
    spec = replace(spec, metadata={
        **spec.metadata,
        "input_mode": "project_context_model",
        "source_topology_scope": "full_sql_context",
        "full_context_source": str(dataset_dir),
        "input_graph_diagnostic_count": trace_input.graph_diagnostic_count,
        "input_operating_diagnostic_count": trace_input.operating_diagnostic_count,
        "room_labels": dict(trace_input.room_labels),
    })
    return spec, trace_result, trace_input


def _build_canonical_trace_display_graph(
    spec: DiagramSpec,
    *,
    display_nodes: tuple[object, ...],
    display_edges: tuple[object, ...],
) -> object:
    """Adapt the audited supply_trace route projection to the single_line graph contract.

    The route projection is produced by the same auditable contraction rules
    used by the trace JSON.  The latest single_line renderer additionally requires
    room groups and explicit route-role attributes, so add only that display
    metadata here; no electrical edges or nodes are fabricated.
    """

    from .diagrams import (
        DisplayGraph,
        build_room_groups,
        resolve_room_memberships,
    )

    node_by_id = {node.node_id: node for node in display_nodes}
    enriched_edges: list[object] = []
    for edge in display_edges:
        source = node_by_id.get(edge.source)
        target = node_by_id.get(edge.target)
        if source is None or target is None:
            continue
        projection_role = str(edge.attributes.get("projection_role", ""))
        display_edge_role = (
            "feeder_line_segment"
            if projection_role in {"feeder_segment_chain", "ac_line_segment"}
            else "junction_spoke"
        )
        source_room = source.attributes.get("room_id")
        target_room = target.attributes.get("room_id")
        if source_room and target_room and str(source_room) == str(target_room):
            relation_role = "room_internal"
        elif source_room or target_room:
            relation_role = "room_boundary"
        elif (
            source.attributes.get("view_role") == "boundary_stub"
            or target.attributes.get("view_role") == "boundary_stub"
            or (
                source.feeder_id
                and target.feeder_id
                and source.feeder_id != target.feeder_id
            )
        ):
            relation_role = "cross_link"
        else:
            relation_role = "unassigned"
        route_scope = (
            "feeder_global"
            if display_edge_role == "feeder_line_segment"
            else (
                "cross_link"
                if relation_role in {"room_boundary", "cross_link"}
                else "room_local"
            )
        )
        semantic_render_stage = (
            "final" if display_edge_role == "feeder_line_segment" else "deferred"
        )
        enriched_edges.append(
            replace(
                edge,
                attributes={
                    **edge.attributes,
                    "display_edge_role": display_edge_role,
                    "relation_role": relation_role,
                    "route_scope": route_scope,
                    "semantic_render_stage": semantic_render_stage,
                },
            )
        )
    ordered_nodes = tuple(sorted(display_nodes, key=lambda node: node.node_id))
    ordered_edges = tuple(sorted(enriched_edges, key=lambda edge: edge.edge_id))
    display_graph = DisplayGraph(
        projection_kind="single_line_equipment",
        source_diagram_id=spec.diagram_id,
        nodes=ordered_nodes,
        edges=ordered_edges,
        roots=tuple(
            root
            for root in spec.roots
            if root in {node.node_id for node in ordered_nodes}
        ),
        metadata={
            "source_diagram_kind": spec.kind,
            "source_node_count": len(spec.nodes),
            "source_edge_count": len(spec.edges),
            "display_node_count": len(ordered_nodes),
            "display_edge_count": len(ordered_edges),
            "projection_source": "supply_trace_supply_trace_display_projection",
        },
    )
    resolution = resolve_room_memberships(
        display_graph.nodes,
        display_graph.edges,
    )
    return replace(
        display_graph,
        room_groups=build_room_groups(display_graph, resolution=resolution),
    )


def _trace_path_node_id(value: object) -> str:
    """Return the stable diagram-node ID carried by a trace path key."""

    stable_id = getattr(value, "stable_id", None)
    return str(stable_id if stable_id is not None else value)


def _trace_lane_offsets(path_keys: list[tuple[str, int]], *, central_keys=None) -> dict[tuple[str, int], float]:
    """Centre the own-feeder supply paths, then alternate other lanes outside."""
    current = sorted(key for key in path_keys if key[0] == "current")
    backup = sorted(key for key in path_keys if key[0] != "current")
    if central_keys is not None:
        central = [key for key in current if key in central_keys]
        if not central and current:
            central = current[:1]
        backup = [key for key in current if key not in central] + backup
        current = central
    if not current:
        return {key: index - (len(backup) - 1) / 2 for index, key in enumerate(backup)}
    half = (len(current) - 1) / 2
    offsets = {key: index - half for index, key in enumerate(current)}
    for index, key in enumerate(backup):
        distance = half + 1 + index // 2
        offsets[key] = -distance if index % 2 == 0 else distance
    return offsets


def _build_trace_radial_display_graph(
    spec: DiagramSpec,
    trace_result: object,
    *,
    backup_path_indexes: frozenset[int],
    target_station_svg: str | Path | None = None,
    station_topology: object | None = None,
) -> tuple[object, object, tuple[object, ...], tuple[object, ...]]:
    """Collapse station interiors while retaining external equipment glyphs.

    The trace result remains the authority for path membership.  Every
    selected path is walked in its semantic order (target to source bus),
    while terminals, connectivity nodes, switches, and line segments inside
    a station are contracted to one synthetic ``station`` node.  The target's
    owning station is the intentional exception: it is merged into the target
    display node so the first route hop is not drawn as an external station.
    Equipment with no station membership remains an original display node, so
    switches and disconnectors on the inter-station corridor stay visible. The
    omitted physical edge IDs are retained on each display edge as evidence;
    the complete physical graph is never changed.
    """

    from .diagrams import DisplayGraph
    from .layout import LayoutResult, Point
    from .symbols import resolve_symbol

    source_nodes = {node.node_id: node for node in spec.nodes}
    target_id = str(spec.metadata.get("target_node_key") or "")
    if not target_id:
        target_id = next(
            (
                node.node_id
                for node in spec.nodes
                if node.attributes.get("trace_role") == "target"
            ),
            "",
        )
    if not target_id or target_id not in source_nodes:
        raise ValueError("trace radial projection requires a target node")

    room_labels = spec.metadata.get("room_labels", {})
    if not isinstance(room_labels, Mapping):
        room_labels = {}
    # A room projection is a drawing decision, not a consequence of merely
    # having a non-empty ``DSUBSTATION_ID``.  Only IDs resolved by the station
    # catalog may become collapsed *later-station* glyphs.  The target's own
    # room is handled separately below because it is the target context, not
    # an additional route hop.
    known_room_ids = {
        str(room_id).strip()
        for room_id in room_labels
        if str(room_id).strip()
    }
    target_room_id = str(
        source_nodes[target_id].attributes.get("room_id") or ""
    ).strip()
    # The first station in every selected route is the target equipment's
    # owning station, not an external hop.  Merge only that first station into
    # the target display node; all later stations keep the existing projection.
    target_station_merged = bool(target_room_id and target_room_id in known_room_ids)
    edge_by_id = {edge.edge_id: edge for edge in spec.edges}
    station_members: dict[str, set[str]] = defaultdict(set)
    station_paths: dict[str, set[int]] = defaultdict(set)
    station_backup_paths: dict[str, set[int]] = defaultdict(set)
    station_evidence_edges: dict[str, set[str]] = defaultdict(set)
    station_source_buses: dict[str, set[str]] = defaultdict(set)
    station_depths: dict[str, int] = {}
    retained_original_ids: set[str] = {target_id}
    path_rows: list[tuple[str, int, object]] = []
    path_resolutions = _trace_path_resolutions(spec, trace_result)
    path_entity_sequences: list[
        tuple[
            str,
            int,
            tuple[str, ...],
            tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...],
        ]
    ] = []
    occurrence_member_ids: dict[str, set[str]] = {}
    path_station_members: dict[tuple[str, int, str], set[str]] = {}
    original_path_info: dict[str, dict[str, object]] = {}
    suppressed_unresolved_equipment_ids: set[str] = set()

    for index, path in enumerate(getattr(trace_result, "paths", ()), start=1):
        path_rows.append(("current", index, path))
    for index, path in enumerate(getattr(trace_result, "backup_paths", ()), start=1):
        if index in backup_path_indexes:
            path_rows.append(("backup", index, path))

    def mapped_entity(node_id: str) -> str | None:
        node = source_nodes.get(node_id)
        if node is None:
            return None
        role = str(node.attributes.get("trace_role") or "")
        if role == "upstream_endpoint":
            retained_original_ids.add(node_id)
            return node_id
        # The standard symbol library intentionally exposes an unresolved
        # diagnostic glyph for equipment types that have no drawable symbol.
        # In a supply_trace trace this glyph is not a physical device or a useful
        # route landmark; keep the physical path evidence, but contract the
        # node out of the display projection.  Target and source-bus roles are
        # retained so the trace can still identify its endpoints.
        if (
            node.kind == "equipment"
            and role not in {"target", "source_bus", "backup_source_bus"}
            and not str(node.attributes.get("room_id") or "").strip()
            and resolve_symbol(node).symbol_id == "std-unresolved"
        ):
            suppressed_unresolved_equipment_ids.add(node_id)
            return None
        room_id = str(node.attributes.get("room_id") or "").strip()
        # The target station is the target equipment's owning context, not an
        # external route hop.  Its internal members therefore share the
        # target root in the radial route graph; this suppresses the artificial
        # target->station edge without changing any physical trace evidence.
        if target_station_merged and room_id == target_room_id:
            retained_original_ids.add(target_id)
            return target_id
        if node_id == target_id or role in {
            "target",
            "source_bus",
            "backup_source_bus",
        }:
            retained_original_ids.add(node_id)
            return node_id
        if room_id:
            if room_id not in known_room_ids:
                # The snapshot uses TMP00003683 as an unresolved owner for
                # feeder segments and users.  They are auxiliary corridor
                # records, not drawable stations.  Other equipment (for
                # example a switch or disconnector) must remain visible even
                # when its room ownership is unresolved.
                equipment_code = str(
                    node.attributes.get("equipment_type_code")
                    or node.symbol_key
                    or ""
                ).strip()
                if (
                    node.kind == "equipment"
                    and equipment_code not in _UNRESOLVED_ROOM_AUXILIARY_CODES
                ):
                    retained_original_ids.add(node_id)
                    return node_id
                return None
            return f"derived:trace_station:{room_id}"
        # A roomless equipment node is outside every station container.  Keep
        # it as an original glyph: this is where inter-station switches,
        # disconnectors, and other in-corridor equipment are shown.  Terminals
        # and connectivity points without a room still have no standalone
        # drawing role after station contraction, so their edge IDs remain
        # evidence on the resulting spoke.
        if node.kind == "equipment":
            retained_original_ids.add(node_id)
            return node_id
        return None

    # Recover display-only bus station waypoints from model topology.
    # These rooms are not always present in the selected SQL trace sequence:
    # the physical route can pass through their shared connectivity node via
    # feeder-segment records instead.  They are therefore display-only
    # annotations, never additions to the semantic trace graph.
    feeder_only_station_catalog: dict[str, dict[str, object]] = {}
    source_topology = station_topology
    source_room_labels = {}
    if source_topology is None and target_station_svg is not None:
        source_trace_input = load_svg_trace_input(target_station_svg)
        source_topology = source_trace_input.topology
        source_room_labels = source_trace_input.contract.get("metadata", {}).get("room_labels", {})
    if source_topology is not None:
        source_nodes_by_id = {
            node.key.stable_id: node for node in source_topology.nodes
        }
        source_adjacency: dict[str, set[str]] = defaultdict(set)
        for source_edge in source_topology.edges:
            source_a = source_edge.source.stable_id
            source_b = source_edge.target.stable_id
            source_adjacency[source_a].add(source_b)
            source_adjacency[source_b].add(source_a)
        source_rooms: dict[str, list[object]] = defaultdict(list)
        for source_node in sorted(source_topology.nodes, key=lambda node: node.key.stable_id):
            room_id = str(source_node.room_id or "").strip()
            if room_id:
                source_rooms[room_id].append(source_node)
        for room_id, room_nodes in source_rooms.items():
            if room_id == target_room_id:
                continue
            equipment_nodes = [
                node
                for node in room_nodes
                if getattr(node.key.kind, "value", str(node.key.kind))
                == "equipment"
            ]
            equipment_codes = {
                str(node.equipment_type_code or "").strip()
                for node in equipment_nodes
            }
            if (
                not equipment_nodes
                or not equipment_codes.issubset(_FEEDER_ONLY_STATION_EQUIPMENT_CODES)
            ):
                continue
            connectivity_ids: set[str] = set()
            for equipment_node in equipment_nodes:
                equipment_id = equipment_node.key.stable_id
                frontier = {equipment_id}
                visited = {equipment_id}
                for _ in range(2):
                    next_frontier: set[str] = set()
                    for current_id in frontier:
                        for neighbor_id in source_adjacency.get(current_id, ()):
                            if neighbor_id in visited:
                                continue
                            visited.add(neighbor_id)
                            next_frontier.add(neighbor_id)
                            neighbor = source_nodes_by_id.get(neighbor_id)
                            if (
                                neighbor is not None
                                and getattr(
                                    neighbor.key.kind, "value", str(neighbor.key.kind)
                                )
                                == "connectivity_node"
                            ):
                                connectivity_ids.add(neighbor_id)
                    frontier = next_frontier
                if connectivity_ids:
                    break
            if not connectivity_ids:
                continue
            label = str(
                room_labels.get(room_id)
                or source_room_labels.get(room_id)
                or room_id
            )
            feeder_only_station_catalog[room_id] = {
                "connectivity_node_ids": frozenset(connectivity_ids),
                "label": label,
                "source_nodes": tuple(equipment_nodes),
            }

    # A supply connection is drawn once even when one path records it in the
    # opposite direction (the main path and a counterfactual backup can walk
    # the same station pair from opposite ends).  Keep the path memberships
    # and physical evidence on one undirected display edge; drawing both
    # directions would produce coincident lines that are impossible to read.
    edge_records: dict[tuple[str, str], dict[str, object]] = {}
    for path_kind, path_index, path in path_rows:
        node_ids = tuple(
            _trace_path_node_id(value)
            for value in getattr(path, "node_keys", ())
        )
        edge_ids = tuple(str(value) for value in getattr(path, "edge_ids", ()))
        source_bus = getattr(path, "source_bus", None)
        source_bus_key = getattr(source_bus, "equipment_key", None)
        if source_bus_key is None:
            source_bus_key = getattr(path, "source_bus_key", None)
        path_source_bus_id = (
            _trace_path_node_id(source_bus_key) if source_bus_key is not None else ""
        )
        previous_entity: str | None = None
        previous_node_index: int | None = None
        entity_depth = 0
        entity_sequence: list[str] = []
        entity_member_ids: list[set[str]] = []
        entity_start_indexes: list[int] = []
        transition_records: list[
            tuple[str, str, tuple[str, ...], tuple[str, ...]]
        ] = []
        for node_index, node_id in enumerate(node_ids):
            entity = mapped_entity(node_id)
            if entity is None:
                continue
            if not entity_sequence or entity_sequence[-1] != entity:
                entity_sequence.append(entity)
                entity_member_ids.append(set())
                entity_start_indexes.append(node_index)
            entity_member_ids[-1].add(node_id)
            if previous_entity is not None and entity != previous_entity:
                entity_depth += 1
            node = source_nodes.get(node_id)
            if entity.startswith("derived:trace_station:"):
                room_id = entity.rsplit(":", 1)[-1]
                station_members[room_id].add(node_id)
                station_depths[room_id] = min(
                    station_depths.get(room_id, entity_depth), entity_depth
                )
                station_evidence_edges[room_id].update(
                    edge_ids[max(0, (previous_node_index or 0)):node_index]
                )
                if path_kind == "current":
                    station_paths[room_id].add(path_index)
                else:
                    station_backup_paths[room_id].add(path_index)
                if path_source_bus_id:
                    station_source_buses[room_id].add(path_source_bus_id)
            previous_entity = entity
            previous_node_index = node_index

        # Insert any bus-only station whose source-SVG connectivity node lies
        # between two entities on this path.  The inserted station is
        # path-local in the later materialisation step, just like a normal
        # collapsed station; only the underlying semantic path remains
        # untouched.
        path_room_ids = {
            str(source_nodes[node_id].attributes.get("room_id") or "").strip()
            for node_id in node_ids
            if node_id in source_nodes
            and str(source_nodes[node_id].attributes.get("room_id") or "").strip()
        }
        corridor_insertions: list[tuple[int, str]] = []
        for room_id, station_info in feeder_only_station_catalog.items():
            if room_id in path_room_ids or room_id == target_room_id:
                continue
            connectivity_ids = station_info["connectivity_node_ids"]
            anchor_indexes = [
                node_index
                for node_index, node_id in enumerate(node_ids)
                if node_id in connectivity_ids
            ]
            if anchor_indexes:
                corridor_insertions.append((min(anchor_indexes), room_id))
        if corridor_insertions:
            corridor_insertions.sort(key=lambda item: (item[0], item[1]))
            synthetic_entities: dict[str, str] = {}
            for _anchor_index, room_id in corridor_insertions:
                station_id = f"derived:trace_station:{room_id}"
                synthetic_entities[room_id] = station_id
                synthetic_member_id = (
                    f"derived:trace_station_member:{room_id}"
                )
                if synthetic_member_id not in source_nodes:
                    source_member = feeder_only_station_catalog[room_id][
                        "source_nodes"
                    ][0]
                    source_nodes[synthetic_member_id] = DiagramNode(
                        node_id=synthetic_member_id,
                        raw_id=str(source_member.key.raw_id),
                        kind="equipment",
                        scope="distribution",
                        label=str(source_member.name or "母线"),
                        symbol_key=str(source_member.equipment_type_code or "1710"),
                        feeder_id=(
                            str(source_member.feeder_id)
                            if source_member.feeder_id
                            else None
                        ),
                        station_id=room_id,
                        source_row_ids=tuple(source_member.source_row_ids),
                        attributes={
                            "room_id": room_id,
                            "equipment_type_code": str(
                                source_member.equipment_type_code or "1710"
                            ),
                            "trace_feeder_only_station": True,
                        },
                    )
                station_members[room_id].add(synthetic_member_id)
                station_paths[room_id].add(path_index)
                if path_kind == "backup":
                    station_backup_paths[room_id].add(path_index)
                if path_source_bus_id:
                    station_source_buses[room_id].add(path_source_bus_id)

            original_events = list(zip(entity_start_indexes, entity_sequence))
            original_members = {
                event: set(members)
                for event, members in zip(original_events, entity_member_ids)
            }
            combined_events: list[tuple[int, str]] = list(original_events)
            combined_events.extend(
                (anchor_index, synthetic_entities[room_id])
                for anchor_index, room_id in corridor_insertions
            )
            combined_events.sort(
                key=lambda item: (
                    item[0],
                    0 if item[1] in entity_sequence else 1,
                    item[1],
                )
            )
            deduplicated_events: list[tuple[int, str]] = []
            for event in combined_events:
                if deduplicated_events and event == deduplicated_events[-1]:
                    continue
                deduplicated_events.append(event)
            entity_start_indexes = [item[0] for item in deduplicated_events]
            entity_sequence = [item[1] for item in deduplicated_events]
            entity_member_ids = []
            for event in deduplicated_events:
                _start_index, entity = event
                if event in original_members:
                    entity_member_ids.append(original_members[event])
                    continue
                if entity.startswith("derived:trace_station:"):
                    room_id = entity.rsplit(":", 1)[-1]
                    member_id = f"derived:trace_station_member:{room_id}"
                    entity_member_ids.append({member_id})
                else:
                    entity_member_ids.append(set())
            transition_records = []

        # Build display transitions from the path-order event boundaries.  A
        # feeder-only station insertion splits the long corridor evidence into
        # adjacent display spokes; no physical node or edge is added to the
        # trace result itself.
        for event_index in range(len(entity_sequence) - 1):
            previous = entity_sequence[event_index]
            current = entity_sequence[event_index + 1]
            if previous == current:
                continue
            segment_start_index = entity_start_indexes[event_index]
            segment_end_index = entity_start_indexes[event_index + 1]
            if (
                target_station_merged
                and previous == target_id
                and event_index == 0
            ):
                segment_start_index = entity_start_indexes[event_index]
            segment_edge_ids = tuple(
                edge_ids[segment_start_index:segment_end_index]
            )
            segment_source_rows: set[str] = set()
            for evidence_id in segment_edge_ids:
                evidence_edge = edge_by_id.get(evidence_id)
                if evidence_edge is not None:
                    segment_source_rows.update(evidence_edge.source_row_ids)
            source_rows = tuple(sorted(segment_source_rows))
            for entity in (previous, current):
                if entity.startswith("derived:trace_station:"):
                    room_id = entity.rsplit(":", 1)[-1]
                    station_evidence_edges[room_id].update(segment_edge_ids)
            transition_records.append(
                (previous, current, segment_edge_ids, source_rows)
            )
            display_pair = tuple(sorted((previous, current)))
            record = edge_records.setdefault(
                display_pair,
                {
                    "current": set(),
                    "backup": set(),
                    "evidence": set(),
                    "source_rows": set(),
                },
            )
            record[path_kind].add(path_index)
            record["evidence"].update(segment_edge_ids)
            record["source_rows"].update(source_rows)

        # Keep one display node per physical room.  The same room may occur
        # repeatedly while a topology walk crosses several terminals/bays;
        # those repeated visits are path evidence, not additional station
        # glyphs.  The raw path and every physical edge remain untouched in the
        # JSON artifact, while the display graph contracts the repeated room
        # identity to its canonical station node.
        occurrence_sequence: list[str] = []
        for entity_index, entity in enumerate(entity_sequence):
            path_station_members.setdefault((path_kind, path_index, entity), set()).update(entity_member_ids[entity_index])
            if entity.startswith("derived:trace_station:"):
                room_id = entity.rsplit(":", 1)[-1]
                station_id = f"derived:trace_station:{room_id}"
                occurrence_sequence.append(station_id)
                # Aggregate the members seen through all selected paths.  The
                # path-local clone below carries this union so its open-switch
                # marker remains auditable without drawing station internals.
                occurrence_member_ids.setdefault(station_id, set()).update(
                    entity_member_ids[entity_index]
                )
            else:
                occurrence_sequence.append(entity)
        for entity_ordinal, entity in enumerate(occurrence_sequence, start=1):
            if entity == target_id or entity not in source_nodes:
                continue
            node = source_nodes[entity]
            if node.kind != "equipment":
                continue
            path_priority = (
                0 if path_kind == "current" else 1,
                path_index,
                entity_ordinal,
            )
            info = original_path_info.setdefault(
                entity,
                {
                    "path_kind": path_kind,
                    "path_index": path_index,
                    "entity_ordinal": entity_ordinal,
                    "source_bus_id": path_source_bus_id,
                    "path_refs": set(),
                    "source_bus_ids": set(),
                    "primary_priority": path_priority,
                },
            )
            info["path_refs"].add((path_kind, path_index))
            if path_source_bus_id:
                info["source_bus_ids"].add(path_source_bus_id)
            if path_priority < info["primary_priority"]:
                info.update(
                    {
                        "path_kind": path_kind,
                        "path_index": path_index,
                        "entity_ordinal": entity_ordinal,
                        "source_bus_id": path_source_bus_id,
                        "primary_priority": path_priority,
                    }
                )
        if len(occurrence_sequence) >= 2:
            path_entity_sequences.append(
                (
                    path_kind,
                    path_index,
                    tuple(occurrence_sequence),
                    tuple(transition_records),
                )
            )

    occurrence_nodes: dict[str, dict[str, object]] = {}
    # Keep a separate display edge for each repeated passage through the same
    # station pair within one path.  The same slot can still aggregate
    # memberships from other paths, but opposite passages must not collapse
    # into one undirected edge or the intermediate station becomes visually
    # one-sided.
    occurrence_edges: dict[
        tuple[tuple[str, str], int], dict[str, object]
    ] = {}
    station_occurrence_counts: dict[str, int] = defaultdict(int)
    for path_kind, path_index, sequence, transitions in path_entity_sequences:
        station_ordinal = 0
        pair_occurrence_slots: dict[tuple[str, str], int] = defaultdict(int)
        path_source_bus_id = next(
            (
                entity
                for entity in reversed(sequence)
                if entity in source_nodes
                and source_nodes[entity].attributes.get("trace_role")
                in {"source_bus", "backup_source_bus"}
            ),
            "",
        )
        for entity in sequence:
            if not entity.startswith("derived:trace_station:"):
                continue
            station_ordinal += 1
            parts = entity.split(":")
            room_id = parts[-1]
            station_occurrence_counts[entity] += 1
            source_member_ids = station_members.get(room_id, set())
            member_nodes = [source_nodes[item] for item in sorted(source_member_ids)]
            label = str(room_labels.get(room_id) or room_id)
            source_rows = {
                row_id
                for member in member_nodes
                for row_id in member.source_row_ids
            }
            path_priority = (
                0 if path_kind == "current" else 1,
                path_index,
                station_ordinal,
            )
            info = occurrence_nodes.setdefault(
                entity,
                {
                    "room_id": room_id,
                    "label": label,
                    "member_ids": tuple(sorted(source_member_ids)),
                    "source_rows": tuple(sorted(source_rows)),
                    "path_kind": path_kind,
                    "path_index": path_index,
                    "station_ordinal": station_ordinal,
                    "source_bus_id": path_source_bus_id,
                    "path_refs": set(),
                    "source_bus_ids": set(),
                    "primary_priority": path_priority,
                    "station_occurrence_count": 0,
                },
            )
            info["path_refs"].add((path_kind, path_index))
            if path_source_bus_id:
                info["source_bus_ids"].add(path_source_bus_id)
            info["station_occurrence_count"] = station_occurrence_counts[entity]
            if path_priority < info["primary_priority"]:
                info.update(
                    {
                        "path_kind": path_kind,
                        "path_index": path_index,
                        "station_ordinal": station_ordinal,
                        "source_bus_id": path_source_bus_id,
                        "primary_priority": path_priority,
                    }
                )
        for transition_index, (source, target, evidence, source_rows) in enumerate(
            transitions
        ):
            if transition_index + 1 >= len(sequence):
                break
            display_source = sequence[transition_index]
            display_target = sequence[transition_index + 1]
            if display_source == display_target:
                continue
            display_pair = tuple(sorted((display_source, display_target)))
            parallel_slot = pair_occurrence_slots[display_pair]
            pair_occurrence_slots[display_pair] += 1
            record = occurrence_edges.setdefault(
                (display_pair, parallel_slot),
                {
                    "current": set(),
                    "backup": set(),
                    "evidence": set(),
                    "source_rows": set(),
                    "parallel_slot": parallel_slot,
                    "display_labels": set(),
                    "source_statuses": set(),
                    "ownership_statuses": set(),
                },
            )
            record[path_kind].add(path_index)
            record["evidence"].update(evidence)
            record["source_rows"].update(source_rows)
            if path_kind == "current":
                resolution = path_resolutions.get((path_kind, path_index), {})
                record["display_labels"].add(
                    str(resolution.get("display_label") or "当前供电路径")
                )
                record["source_statuses"].add(
                    str(resolution.get("source_status") or "interface_only")
                )
                record["ownership_statuses"].add(
                    str(resolution.get("ownership_status") or "unverified")
                )

    # Build a temporary physical-room projection first.  It supplies station
    # glyph templates and complete evidence; the path-local projection below
    # materialises the actual display graph used for the SVG.
    edge_records = occurrence_edges

    # Materialise one station glyph per *physical room* as a template.  Do not
    # put ``room_id`` in the visual attributes: the canonical renderer would
    # otherwise reconstruct a station frame around the collapsed node.  The
    # path-local clones retain the room ID and path membership for auditability.
    display_nodes: list[object] = []
    for node_id in sorted(retained_original_ids):
        node = source_nodes[node_id]
        attributes = {
            key: value
            for key, value in node.attributes.items()
            if key not in {"room_id", "visual_room_id", "visual_room_source"}
        }
        attributes.setdefault("display_label", node.label)
        attributes["trace_radial_projection"] = True
        if node_id == target_id and target_station_merged:
            attributes.update(
                {
                    "trace_target_station_merged": True,
                    "trace_collapsed_switch_states": tuple(
                        record for member_id in sorted(set().union(*(
                            members for (kind, index, entity), members in path_station_members.items()
                            if entity == target_id
                        ))) if member_id != target_id
                        and (record := switch_record(source_nodes[member_id])) is not None
                    ),
                    "trace_target_station_room_id": target_room_id,
                    "trace_target_station_label": str(
                        room_labels.get(target_room_id) or target_room_id
                    ),
                }
            )
        route_info = original_path_info.get(node_id)
        if route_info is not None:
            path_refs = tuple(route_info["path_refs"])
            attributes.update(
                {
                    "trace_path_indexes": tuple(
                        sorted(index for kind, index in path_refs if kind == "current")
                    ),
                    "backup_path_indexes": tuple(
                        sorted(index for kind, index in path_refs if kind == "backup")
                    ),
                    "trace_path_kind": str(route_info["path_kind"]),
                    "trace_path_index": int(route_info["path_index"]),
                    "trace_path_ordinal": int(route_info["entity_ordinal"]),
                    "trace_path_refs": tuple(
                        f"{kind}:{index}" for kind, index in sorted(path_refs)
                    ),
                    "trace_source_bus_ids": tuple(
                        sorted(route_info["source_bus_ids"])
                    ),
                    "trace_external_equipment": True,
                }
            )
        display_nodes.append(replace(node, attributes=attributes))

    for occurrence_id, info in sorted(occurrence_nodes.items()):
        room_id = str(info["room_id"])
        member_ids = tuple(info["member_ids"])
        member_nodes = [source_nodes[item] for item in sorted(member_ids)]
        label = str(info["label"])
        feeder_ids = sorted(
            {str(node.feeder_id) for node in member_nodes if node.feeder_id}
        )
        path_kind = str(info["path_kind"])
        path_index = int(info["path_index"])
        path_refs = tuple(info["path_refs"])
        path_indexes = tuple(
            sorted(index for kind, index in path_refs if kind == "current")
        )
        backup_indexes = tuple(
            sorted(index for kind, index in path_refs if kind == "backup")
        )
        source_bus_ids = tuple(sorted(info["source_bus_ids"]))
        open_switch_details: list[tuple[str, str, str]] = []
        for member_id in occurrence_member_ids.get(occurrence_id, ()):
            member = source_nodes.get(member_id)
            if (
                member is not None
                and member.kind == "equipment"
                and str(member.attributes.get("operating_state") or "").lower()
                in {"open", "opened", "断开"}
            ):
                open_switch_details.append(
                    (
                        str(member.raw_id or member.node_id),
                        str(member.label or member.raw_id or member.node_id),
                        str(member.attributes.get("room_id") or ""),
                    )
                )
        open_switch_details = sorted(set(open_switch_details))
        open_switch_ids = tuple(item[0] for item in open_switch_details)
        open_switch_labels = tuple(item[1] for item in open_switch_details)
        attributes = {
            "display_label": label,
            "source_label": label,
            "trace_role": "station",
            "trace_station": True,
            "trace_radial_projection": True,
            "trace_station_room_id": room_id,
            "trace_station_unique": True,
            "trace_station_path_refs": tuple(
                f"{kind}:{index}" for kind, index in sorted(path_refs)
            ),
            "trace_station_occurrence_id": occurrence_id,
            "trace_station_occurrence_index": int(info["station_ordinal"]),
            "trace_station_occurrence_count": int(
                info["station_occurrence_count"]
            ),
            "trace_station_path_kind": path_kind,
            "trace_station_path_index": path_index,
            "collapsed_node_ids": tuple(sorted(member_ids)),
            "collapsed_node_count": len(member_ids),
            "collapsed_evidence_edge_ids": tuple(
                sorted(station_evidence_edges.get(room_id, ()))
            ),
            "trace_path_indexes": path_indexes,
            "backup_path_indexes": backup_indexes,
            "trace_source_bus_ids": source_bus_ids,
            "trace_station_depth": int(info["station_ordinal"]),
            "trace_open_switch_ids": open_switch_ids,
            "trace_open_switch_labels": open_switch_labels,
            "trace_open_switch_count": len(open_switch_details),
            "trace_collapsed_switch_states": tuple(
                record for member_id in sorted(occurrence_member_ids.get(occurrence_id, ()))
                if (member := source_nodes.get(member_id)) is not None
                and (record := switch_record(member)) is not None
            ),
            "trace_switch_state": "open"
            if open_switch_details
            else "closed_or_assumed",
            "topology_semantics": "trace_station_unique_projection",
        }
        display_nodes.append(
            DiagramNode(
                node_id=occurrence_id,
                raw_id=room_id,
                kind="station",
                scope="distribution",
                label=label,
                symbol_key="trace_station",
                feeder_id=feeder_ids[0] if feeder_ids else None,
                station_id=room_id,
                source_row_ids=tuple(info["source_rows"]),
                attributes=attributes,
            )
        )

    node_ids = {node.node_id for node in display_nodes}
    endpoint_degree: dict[str, int] = defaultdict(int)
    parallel_counts: dict[tuple[str, str], int] = defaultdict(int)
    for (source, target), _parallel_slot in edge_records:
        endpoint_degree[source] += 1
        endpoint_degree[target] += 1
        parallel_counts[(source, target)] += 1
    display_edges: list[object] = []
    for edge_index, (edge_key, record) in enumerate(
        sorted(edge_records.items()), start=1
    ):
        (source, target), parallel_slot = edge_key
        if source not in node_ids or target not in node_ids or source == target:
            continue
        current_indexes = tuple(sorted(record["current"]))
        backup_indexes = tuple(sorted(record["backup"]))
        is_backup_only = bool(backup_indexes and not current_indexes)
        current_display_labels = _ordered_trace_display_labels(
            record["display_labels"]
        )
        trace_display_labels = _ordered_trace_display_labels(
            current_display_labels + (("备供路径",) if backup_indexes else ())
        )
        edge_kind = (
            "trace_radial_backup_spoke"
            if is_backup_only
            else "trace_radial_spoke"
        )
        attrs = {
            "display_edge_role": edge_kind,
            "projection_role": "trace_radial_collapsed_station",
            "relation_role": "trace_path_spoke",
            "route_scope": "trace_radial",
            "semantic_render_stage": "final",
            "topology_semantics": "projection_of_physical_trace_path",
            "trace_path_indexes": current_indexes,
            "backup_path_indexes": backup_indexes,
            "trace_display_labels": trace_display_labels,
            "trace_source_statuses": tuple(sorted(record["source_statuses"])),
            "trace_ownership_statuses": tuple(
                sorted(record["ownership_statuses"])
            ),
            "trace_parallel_slot": int(parallel_slot),
            "trace_parallel_count": int(parallel_counts[(source, target)]),
            "trace_incidence_preserved": parallel_counts[(source, target)] > 1,
            "trace_target_terminal_ids": tuple(
                sorted(
                    {
                        (
                            evidence_edge.target
                            if evidence_edge.source == target_id
                            else evidence_edge.source
                        )
                        for evidence_id in record["evidence"]
                        for evidence_edge in (edge_by_id.get(evidence_id),)
                        if evidence_edge is not None
                        and evidence_edge.kind == "equipment_terminal"
                        and target_id
                        in {evidence_edge.source, evidence_edge.target}
                    }
                )
            ),
            # The canonical router uses explicit connectivity keys to fan
            # out high-degree junctions.  A collapsed station is exactly
            # such a junction after several paths are contracted into it.
            "connectivity_node_keys": tuple(
                endpoint
                for endpoint in (source, target)
                if endpoint_degree.get(endpoint, 0) >= 3
            ),
            "collapsed_edge_count": len(record["evidence"]),
            "evidence_edge_ids": tuple(sorted(record["evidence"])),
        }
        display_edges.append(
            DiagramEdge(
                edge_id=f"derived:trace_radial:{edge_index:04d}",
                source=source,
                target=target,
                kind=edge_kind,
                physical=False,
                label=(
                    "备供路径"
                    if is_backup_only
                    else "；".join(current_display_labels or ("当前供电路径",))
                ),
                source_row_ids=tuple(sorted(record["source_rows"])),
                evidence_edge_ids=tuple(sorted(record["evidence"])),
                attributes=attrs,
            )
        )

    graph = DisplayGraph(
        projection_kind="trace_path_local_station_projection",
        source_diagram_id=spec.diagram_id,
        nodes=tuple(sorted(display_nodes, key=lambda item: item.node_id)),
        edges=tuple(sorted(display_edges, key=lambda item: item.edge_id)),
        roots=(target_id,),
        room_groups=(),
        metadata={
            "projection_source": "supply_trace_complete_trace_paths",
            "projection_policy": "target_left_to_sources_right_path_lanes",
            "collapsed_station_count": len(occurrence_nodes),
            "unique_station_count": len(occurrence_nodes),
            "station_occurrence_count": sum(station_occurrence_counts.values()),
            "target_terminal_ids": tuple(
                sorted(
                    {
                        terminal_id
                        for edge in display_edges
                        for terminal_id in edge.attributes.get(
                            "trace_target_terminal_ids", ()
                        )
                    }
                )
            ),
            "open_switch_occurrence_count": sum(
                bool(node.attributes.get("trace_open_switch_count"))
                for node in display_nodes
                if node.kind == "station"
            ),
            "target_station_merged": target_station_merged,
            "target_station_room_id": target_room_id if target_station_merged else "",
            "target_station_label": (
                str(room_labels.get(target_room_id) or target_room_id)
                if target_station_merged
                else ""
            ),
            "selected_backup_path_indexes": tuple(sorted(backup_path_indexes)),
            "suppressed_unresolved_equipment_ids": tuple(
                sorted(suppressed_unresolved_equipment_ids)
            ),
            "complete_semantic_graph_unchanged": True,
        },
    )

    # Materialise a path-local projection for the drawing.  The complete
    # semantic graph above remains the source of evidence, but sharing one
    # station glyph across all selected paths creates a high-degree junction
    # that the radial router cannot make readable.  Each path therefore gets
    # its own station/equipment instances; the target remains the only shared
    # node and each source bus is placed on the corresponding path lane.
    node_templates = {node.node_id: node for node in graph.nodes}
    path_local_nodes: list[object] = []
    path_local_edges: list[object] = []
    path_local_bus_ids: dict[tuple[str, int], str] = {}
    path_local_groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    station_local_count = 0
    # Keep the verified common prefix of all selected paths as one public path,
    # then branch into path-local copies.  Only this positionally identical
    # prefix is shared; later repeated stations remain local so their lanes
    # cannot turn into a high-degree shared junction.
    shared_prefix_entities: tuple[str, ...] = ()
    if len(path_entity_sequences) > 1:
        candidate = path_entity_sequences[0][2]
        common_length = min(
            len(sequence)
            for _, _, sequence, _ in path_entity_sequences
        )
        for index in range(common_length):
            if not all(
                sequence[index] == candidate[index]
                for _, _, sequence, _ in path_entity_sequences
            ):
                break
            # Source buses remain lane endpoints.  Even if every path reaches
            # the same bus, keeping one source glyph per lane preserves the
            # left-to-right supply layout and avoids an unpositioned shared
            # endpoint.
            template = node_templates.get(candidate[index])
            if (
                index > 0
                and template is not None
                and template.attributes.get("trace_role")
                in {"source_bus", "backup_source_bus"}
            ):
                break
            shared_prefix_entities = candidate[: index + 1]
        if not shared_prefix_entities or shared_prefix_entities[0] != target_id:
            shared_prefix_entities = ()
    shared_prefix_entities = tuple(shared_prefix_entities)
    shared_prefix_ids: dict[str, str] = {
        entity: (
            target_id
            if entity == target_id
            else f"derived:trace_common_prefix:{ordinal:02d}:{entity}"
        )
        for ordinal, entity in enumerate(shared_prefix_entities)
    }
    shared_prefix_node_ids = {
        node_id for node_id in shared_prefix_ids.values() if node_id != target_id
    }
    shared_prefix_path_refs = tuple(
        f"{path_kind}:{path_index}"
        for path_kind, path_index, _, _ in path_entity_sequences
    )
    shared_prefix_path_indexes = tuple(
        path_index
        for path_kind, path_index, _, _ in path_entity_sequences
        if path_kind == "current"
    )
    shared_prefix_backup_indexes = tuple(
        path_index
        for path_kind, path_index, _, _ in path_entity_sequences
        if path_kind == "backup"
    )
    selected_path_keys = {
        (path_kind, path_index)
        for path_kind, path_index, _, _ in path_entity_sequences
    }
    shared_prefix_display_labels = _ordered_trace_display_labels(
        tuple(
            "备供路径"
            if path_kind == "backup"
            else str(
                path_resolutions.get((path_kind, path_index), {}).get(
                    "display_label", "当前供电路径"
                )
            )
            for path_kind, path_index, _, _ in path_entity_sequences
        )
    )
    shared_prefix_source_statuses = tuple(
        sorted(
            {
                str(resolution["source_status"])
                for key, resolution in path_resolutions.items()
                if key in selected_path_keys
            }
        )
    )
    shared_prefix_ownership_statuses = tuple(
        sorted(
            {
                str(resolution["ownership_status"])
                for key, resolution in path_resolutions.items()
                if key in selected_path_keys
            }
        )
    )
    for ordinal, entity in enumerate(shared_prefix_entities):
        if entity == target_id:
            continue
        template = node_templates.get(entity)
        if template is None:
            continue
        local_id = shared_prefix_ids[entity]
        attributes = dict(template.attributes)
        attributes.update(
            {
                "trace_path_kind": "common_prefix",
                "trace_path_index": 0,
                "trace_path_ordinal": int(ordinal),
                "trace_path_refs": shared_prefix_path_refs,
                "trace_path_indexes": shared_prefix_path_indexes,
                "backup_path_indexes": shared_prefix_backup_indexes,
                "trace_path_local": False,
                "trace_common_prefix": True,
                "trace_common_prefix_ordinal": int(ordinal),
                "trace_original_node_id": entity,
            }
        )
        if template.kind == "station":
            attributes.update(
                {
                    "trace_station_unique": True,
                    "trace_station_path_local": False,
                    "trace_station_path_refs": shared_prefix_path_refs,
                    "trace_station_occurrence_id": local_id,
                    "trace_station_path_kind": "common_prefix",
                    "trace_station_path_index": 0,
                    "trace_station_occurrence_index": int(ordinal),
                }
            )
        else:
            attributes["trace_external_equipment"] = True
        path_local_nodes.append(
            replace(
                template,
                node_id=local_id,
                attributes=attributes,
            )
        )
    shared_prefix_edge_keys: set[tuple[str, str]] = set()
    for path_kind, path_index, sequence, transitions in path_entity_sequences:
        path_key = (path_kind, path_index)
        local_sequence: list[str] = []
        for ordinal, entity in enumerate(sequence):
            # Match by sequence position as well as entity identity.  A
            # later revisit of the same station is path-local; only the
            # occurrence in the verified common prefix may use the shared ID.
            if (
                ordinal < len(shared_prefix_entities)
                and shared_prefix_entities[ordinal] == entity
            ):
                local_id = shared_prefix_ids[entity]
            elif entity == target_id:
                local_id = target_id
            else:
                template = node_templates.get(entity)
                if template is None:
                    continue
                local_id = (
                    f"derived:trace_path_node:{path_kind}:{path_index}:"
                    f"{ordinal:04d}:{entity}"
                )
                attributes = dict(template.attributes)
                path_refs = (f"{path_kind}:{path_index}",)
                attributes.update(
                    {
                        "trace_path_kind": path_kind,
                        "trace_path_index": int(path_index),
                        "trace_path_ordinal": int(ordinal),
                        "trace_path_refs": path_refs,
                        "trace_path_local": True,
                        "trace_original_node_id": entity,
                        "trace_path_indexes":
                        (path_index,) if path_kind == "current" else (),
                        "backup_path_indexes":
                        (path_index,) if path_kind == "backup" else (),
                    }
                )
                if template.kind == "station":
                    attributes["trace_collapsed_switch_states"] = tuple(
                        record for member_id in sorted(path_station_members.get((path_kind, path_index, entity), ()))
                        if (record := switch_record(source_nodes[member_id])) is not None
                    )
                    station_local_count += 1
                    attributes.update(
                        {
                            "trace_station_unique": False,
                            "trace_station_path_local": True,
                            "trace_station_occurrence_id": local_id,
                            "trace_station_path_refs": path_refs,
                            "trace_station_path_kind": path_kind,
                            "trace_station_path_index": int(path_index),
                            "trace_station_occurrence_index": int(ordinal),
                        }
                    )
                else:
                    attributes["trace_external_equipment"] = True
                local_node = replace(
                    template,
                    node_id=local_id,
                    attributes=attributes,
                )
                path_local_nodes.append(local_node)
                path_local_groups[path_key].append(local_id)
                if template.attributes.get("trace_role") in {
                    "source_bus",
                    "backup_source_bus",
                }:
                    path_local_bus_ids[path_key] = local_id
            local_sequence.append(local_id)

        # ``transitions`` is aligned with every adjacent pair in the mapped
        # sequence.  Keep one display edge per passage, but make it local to
        # this path so another path never forces a shared junction.
        pair_slots: dict[tuple[str, str], int] = defaultdict(int)
        for transition_index, (source, target, evidence, source_rows) in enumerate(
            transitions
        ):
            if transition_index + 1 >= len(local_sequence):
                break
            local_source = local_sequence[transition_index]
            local_target = local_sequence[transition_index + 1]
            if local_source == local_target:
                continue
            shared_edge_key = tuple(sorted((local_source, local_target)))
            if (
                local_source in shared_prefix_node_ids | {target_id}
                and local_target in shared_prefix_node_ids | {target_id}
            ):
                if shared_edge_key in shared_prefix_edge_keys:
                    continue
                shared_prefix_edge_keys.add(shared_edge_key)
            pair = tuple(sorted((local_source, local_target)))
            parallel_slot = pair_slots[pair]
            pair_slots[pair] += 1
            is_backup_only = path_kind == "backup"
            path_resolution = path_resolutions.get((path_kind, path_index), {})
            path_display_labels = _ordered_trace_display_labels(
                (
                    "备供路径"
                    if is_backup_only
                    else str(path_resolution.get("display_label") or "当前供电路径"),
                )
            )
            is_shared_prefix_edge = shared_edge_key in shared_prefix_edge_keys
            edge_display_labels = (
                shared_prefix_display_labels
                if is_shared_prefix_edge
                else path_display_labels
            )
            edge_kind = (
                "trace_radial_backup_spoke"
                if is_backup_only
                else "trace_radial_spoke"
            )
            path_local_edges.append(
                DiagramEdge(
                    edge_id=(
                        f"derived:trace_path_edge:{path_kind}:{path_index}:"
                        f"{transition_index:04d}"
                    ),
                    source=local_source,
                    target=local_target,
                    kind=edge_kind,
                    physical=False,
                    label="；".join(edge_display_labels),
                    source_row_ids=tuple(source_rows),
                    evidence_edge_ids=tuple(evidence),
                    attributes={
                        "display_edge_role": edge_kind,
                        "projection_role": "trace_path_local_station_projection",
                        "relation_role": "trace_path_spoke",
                        "route_scope": "trace_path_lanes",
                        "semantic_render_stage": "final",
                        "topology_semantics": "projection_of_physical_trace_path",
                        "trace_path_kind": path_kind,
                        "trace_path_index": int(path_index),
                        "trace_path_ordinal": int(transition_index),
                        "trace_path_refs": (f"{path_kind}:{path_index}",),
                        "trace_path_indexes":
                        (path_index,) if path_kind == "current" else (),
                        "backup_path_indexes":
                        (path_index,) if path_kind == "backup" else (),
                        "trace_display_labels": edge_display_labels,
                        "trace_source_statuses": (
                            shared_prefix_source_statuses
                            if is_shared_prefix_edge
                            else (
                                (str(path_resolution["source_status"]),)
                                if path_resolution
                                else ()
                            )
                        ),
                        "trace_ownership_statuses": (
                            shared_prefix_ownership_statuses
                            if is_shared_prefix_edge
                            else (
                                (str(path_resolution["ownership_status"]),)
                                if path_resolution
                                else ()
                            )
                        ),
                        "trace_parallel_slot": int(parallel_slot),
                        "trace_parallel_count": 1,
                        "trace_incidence_preserved": True,
                        "collapsed_edge_count": len(evidence),
                        "evidence_edge_ids": tuple(evidence),
                    },
                )
            )

            if shared_edge_key in shared_prefix_edge_keys:
                path_local_edges[-1] = replace(
                    path_local_edges[-1],
                    attributes={
                        **path_local_edges[-1].attributes,
                        "trace_path_refs": shared_prefix_path_refs,
                        "trace_path_indexes": shared_prefix_path_indexes,
                        "backup_path_indexes": shared_prefix_backup_indexes,
                        "trace_common_prefix": True,
                        "trace_display_labels": shared_prefix_display_labels,
                        "trace_source_statuses": shared_prefix_source_statuses,
                        "trace_ownership_statuses": shared_prefix_ownership_statuses,
                    },
                )

    if path_local_nodes and path_local_edges:
        path_local_nodes.append(node_templates[target_id])
        graph = DisplayGraph(
            projection_kind="trace_path_local_station_projection",
            source_diagram_id=spec.diagram_id,
            nodes=tuple(sorted(path_local_nodes, key=lambda item: item.node_id)),
            edges=tuple(sorted(path_local_edges, key=lambda item: item.edge_id)),
            roots=(target_id,),
            room_groups=(),
            metadata={
                **graph.metadata,
                "projection_policy": "target_left_to_sources_right_path_lanes",
                "path_local_station_count": station_local_count,
                "path_local_node_count": len(path_local_nodes),
                "path_local_edge_count": len(path_local_edges),
                "shared_target_node": True,
                "shared_source_bus_nodes": False,
                "shared_prefix_node_count": len(shared_prefix_node_ids),
                "shared_prefix_edge_count": len(shared_prefix_edge_keys),
                "complete_semantic_graph_unchanged": True,
            },
        )

    # Position the target at the far left and put every path's source bus at
    # the far right.  Intermediate path-local nodes are spaced monotonically
    # along their own horizontal lane, so no path needs to route through a
    # shared station junction.
    buses = [
        node
        for node in graph.nodes
        if node.attributes.get("trace_role") in {"source_bus", "backup_source_bus"}
    ]
    buses.sort(
        key=lambda node: (
            0 if node.attributes.get("trace_role") == "source_bus" else 1,
            node.node_id,
        )
    )
    path_keys = sorted(
        path_local_groups,
        key=lambda key: (0 if key[0] == "current" else 1, key[1]),
    )
    max_group_length = max(
        (len(group) for group in path_local_groups.values()),
        default=1,
    )
    left_margin = 180.0
    right_margin = 240.0
    lane_spacing = 150.0
    prefix_pitch = 190.0
    width = max(
        3600.0,
        left_margin + right_margin + max_group_length * lane_spacing,
        left_margin + prefix_pitch * (len(shared_prefix_entities) + 1)
        + right_margin,
    )
    lane_gap = 190.0
    top_margin = 110.0
    bottom_margin = 150.0
    lane_offsets = _trace_lane_offsets(path_keys, central_keys={
        key for key in path_keys
        if key[0] == "current" and path_resolutions.get(key, {}).get("display_label") == "当前供电路径"
    })
    lane_radius = max((abs(offset) for offset in lane_offsets.values()), default=0.0)
    height = max(1200.0, top_margin + bottom_margin + 2 * lane_gap * lane_radius)
    target_y = (height + top_margin - bottom_margin) / 2.0
    positions: dict[str, Point] = {target_id: Point(left_margin, target_y)}
    # Keep the verified common prefix on the target's centre lane.  Only the
    # path-specific suffixes are placed on individual lanes and can branch
    # independently afterwards.
    shared_prefix_x: dict[str, float] = {}
    if shared_prefix_node_ids:
        for ordinal, entity in enumerate(shared_prefix_entities):
            local_id = shared_prefix_ids.get(entity)
            if local_id is None or local_id == target_id:
                continue
            shared_prefix_x[local_id] = left_margin + prefix_pitch * (ordinal + 1)
            positions[local_id] = Point(shared_prefix_x[local_id], target_y)
    station_nodes = [node for node in graph.nodes if node.kind == "station"]
    display_nodes_by_id = {node.node_id: node for node in graph.nodes}
    bus_ids = {node.node_id for node in buses}
    # Leave a dedicated horizontal runway after a shared prefix.  Without
    # this reserve, a long suffix can place its first glyph immediately next
    # to the shared station; the branch channels then collapse into a narrow
    # strip and appear to cross or stack on top of one another.
    shared_prefix_suffix_gap = 260.0
    target_exit_runway = 72.0
    max_suffix_node_count = max(
        (
            sum(node_id not in bus_ids for node_id in group)
            for group in path_local_groups.values()
        ),
        default=0,
    )
    prefix_end_x = max(shared_prefix_x.values(), default=left_margin)
    first_suffix_x = max(
        left_margin + (0.0 if shared_prefix_x else target_exit_runway),
        prefix_end_x + (
            shared_prefix_suffix_gap if shared_prefix_x else 0.0
        ),
    )
    # The previous estimate took the maximum of the common-prefix width and
    # the suffix width.  When both were long, this left only a small remainder
    # after the shared prefix and forced all path-local nodes onto nearly the
    # same x-coordinate.  Reserve the two spans additively and keep at least
    # one lane_spacing per suffix node (plus the source-bus endpoint).
    width = max(
        width,
        first_suffix_x
        + (max_suffix_node_count + 1) * lane_spacing
        + right_margin,
    )
    right_x = width - right_margin
    for key in path_keys:
        lane_y = target_y + lane_offsets[key] * lane_gap
        group = sorted(
            path_local_groups[key],
            key=lambda node_id: int(
                display_nodes_by_id[node_id].attributes.get("trace_path_ordinal", 0)
            ),
        )
        intermediate = [node_id for node_id in group if node_id not in bus_ids]
        # Reserve a short runway after the target before the first path glyph.
        # This gives the target's multiple vertical fan-out channels enough
        # horizontal room to separate before they reach their first station
        # or switch, without changing the path ordering.
        lane_start_x = max(
            left_margin + (0.0 if shared_prefix_x else target_exit_runway),
            max(shared_prefix_x.values(), default=left_margin)
            + (shared_prefix_suffix_gap if shared_prefix_x else 0.0),
        )
        step = (right_x - lane_start_x) / (len(intermediate) + 1)
        for ordinal, node_id in enumerate(intermediate, start=1):
            positions[node_id] = Point(lane_start_x + step * ordinal, lane_y)
        bus_id = path_local_bus_ids.get(key)
        if bus_id:
            positions[bus_id] = Point(right_x, lane_y)
    outer_radius = right_x - left_margin if path_keys else 0.0

    # A disconnected entity is not expected, but keeping a deterministic
    # fallback makes the renderer robust to future trace projection changes.
    for index, node in enumerate(graph.nodes):
        positions.setdefault(
            node.node_id,
            Point(
                left_margin + 80.0 * cos(index),
                target_y + 80.0 * sin(index),
            ),
        )
    layout = LayoutResult(
        kind="trace_path_lanes",
        positions=positions,
        layers=(tuple(node.node_id for node in sorted(graph.nodes, key=lambda node: node.node_id)),),
        width=width,
        height=height,
        metadata={
            "layout_method": "target_left_to_sources_right_path_lanes",
            "path_lane_order_policy": "current_center_backup_alternating_sides",
            "target_node_id": target_id,
            "path_lane_span": outer_radius,
            "station_count": len(station_nodes),
            "source_bus_count": len(buses),
            "shared_prefix_node_count": len(shared_prefix_node_ids),
            "shared_prefix_edge_count": len(shared_prefix_edge_keys),
            "target_station_merged": target_station_merged,
            "target_station_room_id": target_room_id if target_station_merged else "",
            "target_station_label": (
                str(room_labels.get(target_room_id) or target_room_id)
                if target_station_merged
                else ""
            ),
            "canvas_margins": {
                "left": left_margin,
                "right": right_margin,
                "top": top_margin,
                "bottom": bottom_margin,
            },
        },
        room_local_layouts={},
        room_frames={},
    )
    return graph, layout, tuple(graph.nodes), tuple(graph.edges)


def _prepare_trace_radial_render(
    spec: DiagramSpec,
    *,
    display_graph: object,
    display_layout: object,
) -> _TraceRadialPrepared:
    """Render the compact radial graph through the shared drawing interface."""

    from .drawing_rules import default_drawing_rule_set
    from .render_svg import GlyphRoutingGeometry, render_svg
    from .render_primitives import (
        edge_hover_title, edge_svg, glyph_port_axis, glyph_visual_ports,
        port_axis_from_visual_ports,
    )
    from .layout import Point
    from .symbols import resolve_symbol

    radial_metadata = {
        **spec.metadata,
        "render_pipeline": "shared_svg_primitives.trace_radial_projection",
        "render_pipeline_role": "supply_trace_outer_trace_projection",
        "display_projection_policy": spec.metadata.get(
            "display_projection_policy",
            "target_left_to_sources_right_path_lanes",
        ),
        "glyph_orientation_policy": "horizontal_target_and_path_equipment",
        "target_fanout_policy": (
            "right_terminal_common_trunk_outer_lanes_early_middle_lane_latest"
        ),
        "display_graph_metadata": display_graph.metadata,
        "route_status": "complete",
        "render_completeness": "complete",
        "route_attempted": True,
        "rendered_edge_count": len(display_graph.edges),
        "omitted_edge_count": 0,
    }
    display_graph = replace(display_graph, nodes=tuple(
        replace(node, attributes={**node.attributes, "trace_switch_style": record})
        if (record := switch_record(node)) is not None else node
        for node in display_graph.nodes
    ))
    render_spec = replace(
        spec,
        kind="single_line",
        diagnostics=(),
        metadata=radial_metadata,
    )
    drawing_rules = default_drawing_rule_set()
    target_node_id = str(
        display_graph.roots[0]
        if getattr(display_graph, "roots", ())
        else next(
            node.node_id
            for node in display_graph.nodes
            if node.attributes.get("trace_role") == "target"
        )
    )
    # The trace projection is laid out as horizontal lanes.  The canonical
    # contextual orientation is useful for the complete single_line drawing, but
    # would rotate inline switches/transformers vertically when their local
    # neighbours are on different lanes.  Keep the same standard symbols and
    # states while explicitly selecting the horizontal terminal orientation
    # for the target and path equipment in this projection.
    device_profile = drawing_rules.device_glyph_profile
    forced_rotations: dict[str, float] = {}
    for node in display_graph.nodes:
        trace_role = str(node.attributes.get("trace_role") or "")
        if node.node_id == target_node_id or (
            node.kind == "equipment"
            and trace_role not in {"source_bus", "backup_source_bus"}
        ):
            forced_rotations[node.node_id] = 0.0
    visual_ports = {
        node.node_id: glyph_visual_ports(
            node,
            device_profile,
            glyph_rotation=forced_rotations.get(node.node_id, 0.0),
        )
        for node in display_graph.nodes
    }
    port_axes = {
        node.node_id: port_axis_from_visual_ports(
            visual_ports[node.node_id],
            glyph_port_axis(node, device_profile),
        )
        for node in display_graph.nodes
    }
    glyph_geometry = GlyphRoutingGeometry(
        rotations=forced_rotations,
        visual_ports=visual_ports,
        port_axes=port_axes,
    )
    # Ask the canonical renderer for the same canvas, symbol library, labels,
    # rings, metadata envelope, and CSS, but supply trace-only edge paths below.
    # The generic orthogonal router intentionally protects feeder skeletons by
    # sharing trunks; that is the wrong visual grammar for a radial trace and
    # was the source of the dense overlaps around shared stations.
    svg_text = render_svg(
        render_spec,
        display_layout,
        display_graph=display_graph,
        display_layout=display_layout,
        routing_algorithm="disabled",
        drawing_rules=drawing_rules,
        glyph_routing_geometry=glyph_geometry,
    )
    nodes_by_id = {node.node_id: node for node in display_graph.nodes}

    def half_size(node: object) -> tuple[float, float]:
        if getattr(node, "symbol_key", "") == "trace_station":
            return 22.0, 14.0
        try:
            definition = resolve_symbol(node).definition
            return max(8.0, definition.width / 2.0), max(8.0, definition.height / 2.0)
        except Exception:
            return 12.0, 12.0

    def axis_boundary(node: object, other: object, axis: str) -> object:
        """Pick a glyph boundary point whose normal is horizontal/vertical."""

        centre = display_layout.positions[node.node_id]
        other_centre = display_layout.positions[other.node_id]
        half_width, half_height = half_size(node)
        if axis == "h":
            sign = 1.0 if other_centre.x >= centre.x else -1.0
            return Point(centre.x + sign * half_width, centre.y)
        sign = 1.0 if other_centre.y >= centre.y else -1.0
        return Point(centre.x, centre.y + sign * half_height)

    def segment_hits_rect(
        start: object,
        end: object,
        node: object,
        *,
        padding: float = 18.0,
    ) -> bool:
        """Return whether a segment enters a node's padded glyph box."""

        centre = display_layout.positions[node.node_id]
        half_width, half_height = half_size(node)
        left = centre.x - half_width - padding
        right = centre.x + half_width + padding
        top = centre.y - half_height - padding
        bottom = centre.y + half_height + padding
        dx = end.x - start.x
        dy = end.y - start.y
        t_min, t_max = 0.0, 1.0
        for origin, delta, low, high in (
            (start.x, dx, left, right),
            (start.y, dy, top, bottom),
        ):
            if abs(delta) < 1e-9:
                if origin < low or origin > high:
                    return False
                continue
            enter = (low - origin) / delta
            leave = (high - origin) / delta
            if enter > leave:
                enter, leave = leave, enter
            t_min = max(t_min, enter)
            t_max = min(t_max, leave)
            if t_min > t_max:
                return False
        return t_max >= 0.0 and t_min <= 1.0

    def route_hits_station_box(
        route: tuple[object, ...],
        source_id: str,
        target_id: str,
    ) -> bool:
        route_segments = tuple(
            (
                start,
                end,
                min(start.x, end.x),
                max(start.x, end.x),
                min(start.y, end.y),
                max(start.y, end.y),
            )
            for start, end in zip(route, route[1:])
        )
        for station_id, station in nodes_by_id.items():
            if getattr(station, "kind", "") != "station":
                continue
            if station_id in {source_id, target_id}:
                continue
            centre = display_layout.positions[station_id]
            half_width, half_height = half_size(station)
            left = centre.x - half_width - 18.0
            right = centre.x + half_width + 18.0
            top = centre.y - half_height - 18.0
            bottom = centre.y + half_height + 18.0
            for start, end, min_x, max_x, min_y, max_y in route_segments:
                if max_x < left or min_x > right or max_y < top or min_y > bottom:
                    continue
                if segment_hits_rect(start, end, station):
                    return True
        return False

    def route_crossings(
        route: tuple[object, ...],
        source_id: str,
        target_id: str,
        previous: tuple[tuple[str, str, tuple[object, ...]], ...],
    ) -> int:
        """Count crossings with routes already assigned to other edges."""

        def orientation(a: object, b: object, c: object) -> float:
            return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)

        def intersects(a: object, b: object, c: object, d: object) -> bool:
            eps = 1e-7
            first = orientation(a, b, c)
            second = orientation(a, b, d)
            third = orientation(c, d, a)
            fourth = orientation(c, d, b)
            # Collinear overlap is a readability failure.  A common endpoint
            # is allowed because all spokes meet their station glyph there.
            if max(abs(first), abs(second), abs(third), abs(fourth)) < eps:
                return True
            return (first > 0) != (second > 0) and (third > 0) != (fourth > 0)

        route_segments = tuple(
            (
                start,
                end,
                min(start.x, end.x),
                max(start.x, end.x),
                min(start.y, end.y),
                max(start.y, end.y),
            )
            for start, end in zip(route, route[1:])
        )
        crossings = 0
        for other_source, other_target, other_route in previous:
            if {source_id, target_id} & {other_source, other_target}:
                continue
            other_segments = tuple(
                (
                    other_start,
                    other_end,
                    min(other_start.x, other_end.x),
                    max(other_start.x, other_end.x),
                    min(other_start.y, other_end.y),
                    max(other_start.y, other_end.y),
                )
                for other_start, other_end in zip(other_route, other_route[1:])
            )
            for start, end, min_x, max_x, min_y, max_y in route_segments:
                for other_start, other_end, other_min_x, other_max_x, other_min_y, other_max_y in other_segments:
                    if (
                        max_x < other_min_x
                        or min_x > other_max_x
                        or max_y < other_min_y
                        or min_y > other_max_y
                    ):
                        continue
                    if intersects(start, end, other_start, other_end):
                        crossings += 1
        return crossings

    canvas_width = float(getattr(display_layout, "width", 3400.0)) + 180.0
    canvas_height = float(getattr(display_layout, "height", 3534.0)) + 46.0

    def route_outside_canvas(route: tuple[object, ...]) -> bool:
        return any(
            point.x < 24.0
            or point.y < 24.0
            or point.x > canvas_width - 24.0
            or point.y > canvas_height - 24.0
            for point in route
        )

    target_edge_list = sorted(
        (
            edge
            for edge in display_graph.edges
            if edge.source == target_node_id or edge.target == target_node_id
        ),
        key=lambda edge: edge.edge_id,
    )
    target_display_node = nodes_by_id[target_node_id]
    target_origin_centre = display_layout.positions[target_node_id]
    target_half_width, _ = half_size(target_display_node)
    target_station_merged = bool(
        getattr(display_graph, "metadata", {}).get("target_station_merged")
    )
    target_station_room_id = str(
        getattr(display_graph, "metadata", {}).get("target_station_room_id") or ""
    )
    target_station_markup = ""
    if target_station_merged and target_station_room_id:
        station_width = max(96.0, target_half_width * 2.0 + 56.0)
        station_height = 72.0
        target_station_markup = (
            '<g id="target-station-merged" '
            f'data-room-id="{escape(target_station_room_id, quote=True)}" '
            f'data-target-node-id="{escape(target_node_id, quote=True)}" '
            'data-trace-context="target_station_merged" '
            f'transform="translate({target_origin_centre.x:.2f} '
            f'{target_origin_centre.y:.2f})">'
            f'<rect class="trace-target-station-box" '
            f'x="{-station_width / 2.0:.2f}" y="{-station_height / 2.0:.2f}" '
            f'width="{station_width:.2f}" height="{station_height:.2f}"/>'
            f'<text class="trace-target-station-label" x="0" '
            f'y="{-station_height / 2.0 - 10.0:.2f}" '
            'text-anchor="middle">'
            f'{escape(str(getattr(display_graph, "metadata", {}).get("target_station_label") or target_station_room_id))}'
            '</text></g>'
        )
    common_prefix_nodes = tuple(
        sorted(
            (
                node
                for node in display_graph.nodes
                if node.attributes.get("trace_common_prefix")
                and node.node_id != target_node_id
            ),
            key=lambda node: int(
                node.attributes.get("trace_common_prefix_ordinal", 0)
            ),
        )
    )
    common_prefix_tail_id = (
        common_prefix_nodes[-1].node_id if common_prefix_nodes else None
    )

    def parallel_offset(edge: object) -> float:
        """Keep repeated evidence on the spoke's centerline.

        The display graph deliberately retains one edge per physical passage
        so that the JSON evidence remains auditable.  Those passages are not
        separate supply routes, though: a topology walk can enter and leave a
        collapsed station more than once.  Offsetting every retained edge by
        ``trace_parallel_slot`` made one route look like nested parallel
        circuits.  The renderer therefore overlays repeated incidences; the
        edge metadata still carries the slot/count and all physical evidence.
        """

        return 0.0

    # All target spokes leave the single right-hand terminal first.  The
    # short common trunk is followed by ordered vertical branches: the outer
    # lanes turn close to the target, while the middle lane turns latest.
    target_boundary_x = target_origin_centre.x + target_half_width
    ordered_target_edges = sorted(
        target_edge_list,
        key=lambda edge: (
            display_layout.positions[
                edge.target if edge.source == target_node_id else edge.source
            ].y,
            edge.edge_id,
        ),
    )
    target_edge_channels: dict[str, float] = {}
    if ordered_target_edges:
        first_node_clearances = []
        for edge in ordered_target_edges:
            other_id = (
                edge.target if edge.source == target_node_id else edge.source
            )
            other = nodes_by_id[other_id]
            other_x = display_layout.positions[other_id].x
            other_half_width, _ = half_size(other)
            # Keep the vertical branch just outside the first glyph on its
            # own lane.  A small clearance is sufficient because the branch
            # terminates on that glyph's left terminal.
            first_node_clearances.append(other_x - other_half_width - 4.0)
        trunk_x = target_boundary_x + 82.0
        max_branch_x = min(first_node_clearances, default=trunk_x + 300.0)
        span = max(0.0, min(360.0, max_branch_x - trunk_x))
        count = len(ordered_target_edges)
        middle = (count - 1) / 2.0
        max_distance = max(middle, 1.0)
        for index, edge in enumerate(ordered_target_edges):
            # ``order_score`` is zero for the top/bottom lanes and maximal
            # for the middle lane, giving the requested early/late turns.
            order_score = middle - abs(index - middle)
            branch_x = (
                trunk_x
                + span * order_score / max_distance
                + (index - middle) * 2.0
            )
            branch_x = max(trunk_x, branch_x)
            target_edge_channels[edge.edge_id] = branch_x

    branch_edge_channels: dict[str, float] = {}
    if common_prefix_tail_id is not None:
        common_prefix_ids_for_routing = {
            node.node_id for node in common_prefix_nodes
        }
        common_prefix_ids_for_routing.add(target_node_id)
        branch_edges = [
            edge
            for edge in display_graph.edges
            if (
                edge.source == common_prefix_tail_id
                or edge.target == common_prefix_tail_id
            )
            and (
                edge.target if edge.source == common_prefix_tail_id else edge.source
            ) not in common_prefix_ids_for_routing
        ]
        branch_origin = display_layout.positions[common_prefix_tail_id]
        branch_node = nodes_by_id[common_prefix_tail_id]
        branch_half_width, _ = half_size(branch_node)
        ordered_branch_edges = sorted(
            branch_edges,
            key=lambda edge: (
                display_layout.positions[
                    edge.target
                    if edge.source == common_prefix_tail_id
                    else edge.source
                ].y,
                edge.edge_id,
            ),
        )
        if ordered_branch_edges:
            branch_clearances = []
            for edge in ordered_branch_edges:
                other_id = (
                    edge.target
                    if edge.source == common_prefix_tail_id
                    else edge.source
                )
                other = nodes_by_id[other_id]
                other_x = display_layout.positions[other_id].x
                other_half_width, _ = half_size(other)
                branch_clearances.append(other_x - other_half_width - 4.0)
            branch_trunk_x = branch_origin.x + branch_half_width + 82.0
            branch_max_x = min(branch_clearances, default=branch_trunk_x + 300.0)
            branch_span = max(0.0, min(360.0, branch_max_x - branch_trunk_x))
            branch_count = len(ordered_branch_edges)
            branch_middle = (branch_count - 1) / 2.0
            branch_max_distance = max(branch_middle, 1.0)
            for index, edge in enumerate(ordered_branch_edges):
                order_score = branch_middle - abs(index - branch_middle)
                branch_x = (
                    branch_trunk_x
                    + branch_span * order_score / branch_max_distance
                    + (index - branch_middle) * 2.0
                )
                branch_edge_channels[edge.edge_id] = max(
                    branch_trunk_x,
                    branch_x,
                )

    def direct_route(edge: object) -> tuple[object, ...]:
        source = nodes_by_id[edge.source]
        target = nodes_by_id[edge.target]
        source_centre = display_layout.positions[source.node_id]
        target_centre = display_layout.positions[target.node_id]
        dx = target_centre.x - source_centre.x
        dy = target_centre.y - source_centre.y
        candidates: list[tuple[object, ...]] = []

        def add_route(points: tuple[object, ...]) -> None:
            # Remove zero-length legs created when two centres share an axis.
            cleaned: list[object] = []
            for point in points:
                if not cleaned or point != cleaned[-1]:
                    cleaned.append(point)
            if len(cleaned) >= 2:
                candidates.append(tuple(cleaned))

        def endpoint_boundary(node: object, other: object, axis: str) -> object:
            point = axis_boundary(node, other, axis)
            offset = parallel_offset(edge)
            if axis == "h":
                point = Point(point.x, point.y + offset)
            else:
                point = Point(point.x + offset, point.y)
            return point

        if edge.source == target_node_id or edge.target == target_node_id:
            target_glyph = source if source.node_id == target_node_id else target
            other_glyph = target if source.node_id == target_node_id else source
            # Ignore per-edge offsets at the target: every route must visibly
            # originate at the same right-side terminal before branching.
            target_point = Point(target_boundary_x, target_origin_centre.y)
            other_point = endpoint_boundary(other_glyph, target_glyph, "h")
            channel_x = target_edge_channels[edge.edge_id]
            fanout = (
                target_point,
                Point(channel_x, target_point.y),
                Point(channel_x, other_point.y),
                other_point,
            )
            fanout = tuple(
                point
                for index, point in enumerate(fanout)
                if index == 0 or point != fanout[index - 1]
            )
            return (
                fanout
                if source.node_id == target_node_id
                else tuple(reversed(fanout))
            )

        if common_prefix_tail_id is not None and edge.edge_id in branch_edge_channels:
            branch_glyph = source if source.node_id == common_prefix_tail_id else target
            other_glyph = target if source.node_id == common_prefix_tail_id else source
            branch_origin = display_layout.positions[common_prefix_tail_id]
            branch_point = Point(
                branch_origin.x + half_size(branch_glyph)[0],
                branch_origin.y,
            )
            other_point = endpoint_boundary(other_glyph, branch_glyph, "h")
            channel_x = branch_edge_channels.get(edge.edge_id, branch_point.x + 82.0)
            fanout = (
                branch_point,
                Point(channel_x, branch_point.y),
                Point(channel_x, other_point.y),
                other_point,
            )
            fanout = tuple(
                point
                for index, point in enumerate(fanout)
                if index == 0 or point != fanout[index - 1]
            )
            return (
                fanout
                if source.node_id == common_prefix_tail_id
                else tuple(reversed(fanout))
            )

        # Adjacent nodes on one horizontal lane need no detour channel.  A
        # straight boundary-to-boundary segment keeps the newly shared public
        # prefix visually continuous and avoids a needless backtracking jog.
        if abs(dy) <= 1e-9:
            start_h = endpoint_boundary(source, target, "h")
            end_h = endpoint_boundary(target, source, "h")
            straight = (start_h, end_h)
            return (
                straight
                if source_centre.x <= target_centre.x
                else tuple(reversed(straight))
            )

        # Keep the candidate set deliberately bounded.  A selected trace can
        # contain hundreds of occurrence boxes; the previous very wide grid
        # made routing quadratic in both candidates and already-routed edges.
        # These channels still provide deterministic escape lanes while
        # keeping generation interactive on the full derived snapshot.
        offsets = (0.0, 90.0, -90.0, 180.0, -180.0, 320.0, -320.0,
                   500.0, -500.0)
        fractions = (0.30, 0.50, 0.70)

        # Generate only Manhattan routes.  The four endpoint-axis families
        # keep the last leg normal to the target glyph, while their channel
        # offsets provide enough room to go around neighbouring stations.
        start_h = endpoint_boundary(source, target, "h")
        end_h = endpoint_boundary(target, source, "h")
        for fraction in fractions:
            channel_x = source_centre.x + dx * fraction + parallel_offset(edge)
            for offset in offsets:
                x = channel_x + offset
                add_route((start_h, Point(x, start_h.y), Point(x, end_h.y), end_h))

        start_v = endpoint_boundary(source, target, "v")
        end_v = endpoint_boundary(target, source, "v")
        for fraction in fractions:
            channel_y = source_centre.y + dy * fraction + parallel_offset(edge)
            for offset in offsets:
                y = channel_y + offset
                add_route((start_v, Point(start_v.x, y), Point(end_v.x, y), end_v))

        # Mixed-axis routes need two independent channels to keep both the
        # departure and arrival legs aligned with their glyph sides.
        mixed_offsets = (0.0, 90.0, -90.0, 180.0, -180.0, 320.0, -320.0,
                         500.0, -500.0)
        for fraction in fractions:
            base_x = source_centre.x + dx * fraction + parallel_offset(edge)
            base_y = source_centre.y + dy * fraction + parallel_offset(edge)
            start_hv = endpoint_boundary(source, target, "h")
            end_hv = endpoint_boundary(target, source, "v")
            for offset in mixed_offsets:
                for sign in (1.0, -1.0):
                    x = base_x + offset
                    y = base_y + sign * offset * 0.6
                    add_route(
                        (
                            start_hv,
                            Point(x, start_hv.y),
                            Point(x, y),
                            Point(end_hv.x, y),
                            end_hv,
                        )
                    )
            start_vh = endpoint_boundary(source, target, "v")
            end_vh = endpoint_boundary(target, source, "h")
            for offset in mixed_offsets:
                for sign in (1.0, -1.0):
                    x = base_x + sign * offset * 0.6
                    y = base_y + offset
                    add_route(
                        (
                            start_vh,
                            Point(start_vh.x, y),
                            Point(x, y),
                            Point(x, end_vh.y),
                            end_vh,
                        )
                    )
        previous = tuple(routed_edges)
        ranked: list[tuple[tuple[int, int, int, float], tuple[object, ...]]] = []
        for route in candidates:
            blocked = int(route_hits_station_box(route, edge.source, edge.target))
            outside = int(route_outside_canvas(route))
            crossings = route_crossings(
                route,
                edge.source,
                edge.target,
                previous,
            )
            route_length = sum(
                ((b.x - a.x) ** 2 + (b.y - a.y) ** 2) ** 0.5
                for a, b in zip(route, route[1:])
            )
            ranked.append(((blocked, outside, crossings, route_length), route))
        ranked.sort(key=lambda item: item[0])
        return ranked[0][1]

    node_labels = {node.node_id: node.label for node in display_graph.nodes}
    routed_edges: list[tuple[str, str, tuple[object, ...]]] = []
    selected_routes: dict[str, tuple[object, ...]] = {}
    ordered_edges = sorted(display_graph.edges, key=lambda item: item.edge_id)
    # ``direct_route`` consults this list while assigning each edge.  A first
    # pass establishes deterministic routes; a few coordinate-descent passes
    # then let later edges move around earlier ones as well, eliminating
    # avoidable crossings in the shared central fan-out.
    for pass_index in range(2):
        changed = False
        for edge in ordered_edges:
            routed_edges = [
                (
                    other.source,
                    other.target,
                    selected_routes[other.edge_id],
                )
                for other in ordered_edges
                if other.edge_id != edge.edge_id
                and other.edge_id in selected_routes
            ]
            route = direct_route(edge)
            if selected_routes.get(edge.edge_id) != route:
                changed = True
            selected_routes[edge.edge_id] = route
        if not changed and pass_index:
            break
    routed_edges = [
        (edge.source, edge.target, selected_routes[edge.edge_id])
        for edge in ordered_edges
    ]
    edge_markup = "\n    ".join(
        re.sub(r'(<path d="[^"]+")', lambda match: match.group(1) + ' style="' + path_style(
            edge.attributes.get("trace_display_labels", ()),
            backup=edge.kind == "trace_radial_backup_spoke",
        ) + '"', edge_svg(
            edge,
            selected_routes[edge.edge_id],
            hover_title=edge_hover_title(edge, node_labels),
            crossing_gap_enabled=False,
        ))
        for edge in sorted(display_graph.edges, key=lambda item: item.edge_id)
    )
    edges_start = svg_text.find('<g id="edges">')
    edges_end = svg_text.find("</g>", edges_start)
    if edges_start < 0 or edges_end < 0:
        raise ValueError("canonical SVG renderer did not emit an edges group")
    svg_text = (
        svg_text[:edges_start]
        + f'<g id="edges">\n    {edge_markup}\n  </g>'
        + svg_text[edges_end + 4:]
    )
    if target_station_markup:
        nodes_start = svg_text.find('<g id="nodes">')
        if nodes_start < 0:
            raise ValueError("canonical SVG renderer did not emit a nodes group")
        svg_text = (
            svg_text[:nodes_start]
            + target_station_markup
            + "\n  "
            + svg_text[nodes_start:]
        )
    legend = _trace_legend_markup(display_graph)
    rect_end = svg_text.find("/>", svg_text.find('<rect class="canvas"'))
    svg_text = svg_text[: rect_end + 2] + "\n  " + legend + svg_text[rect_end + 2:]
    # Edge inline styles and legend use the same semantic palette.
    radial_css = (
        ".trace-station-box { fill: #ffffff; stroke: #b94842; stroke-width: 1.6; vector-effect: non-scaling-stroke; }"
        ".trace-target-station-box { fill: none; stroke: #b94842; stroke-width: 1.6; vector-effect: non-scaling-stroke; }"
        ".trace-target-station-label { fill: #0f172a; font: 11px \"Microsoft YaHei\", \"Noto Sans CJK SC\", sans-serif; }"
        ".trace-open-switch-marker circle { fill: #dc2626; stroke: #ffffff; stroke-width: 1.2; vector-effect: non-scaling-stroke; }"
        ".trace-open-switch-marker text { fill: #ffffff; font: 8px \"Microsoft YaHei\", \"Noto Sans CJK SC\", sans-serif; font-weight: 700; }"
    )
    svg_text = svg_text.replace("</style>", radial_css + "</style>")
    state_annotations = ''.join(
        collapsed_state_markup(node, display_layout.positions[node.node_id])
        for node in display_graph.nodes if node.node_id in display_layout.positions
    )
    if state_annotations:
        svg_text = svg_text.replace('</svg>', '<g id="trace-collapsed-switch-states">'
                                   + state_annotations + '</g></svg>')
    open_markers: list[str] = []
    for node in display_graph.nodes:
        labels = tuple(
            str(value)
            for value in node.attributes.get("trace_open_switch_labels", ())
            if str(value).strip()
        )
        if not labels or node.node_id not in display_layout.positions:
            continue
        point = display_layout.positions[node.node_id]
        marker_title = escape(
            "；".join(labels),
            quote=False,
        )
        marker_ids = escape(
            ",".join(
                str(value)
                for value in node.attributes.get("trace_open_switch_ids", ())
            ),
            quote=True,
        )
        open_markers.append(
            f'<g class="trace-open-switch-marker" '
            f'data-node-id="{escape(node.node_id, quote=True)}" '
            f'data-switch-ids="{marker_ids}" '
            f'transform="translate({point.x:.2f} {point.y:.2f})">'
            '<circle cx="16" cy="-12" r="10"/>'
            '<text x="16" y="-9" text-anchor="middle">分位</text>'
            f'<title>备供断开点：{marker_title}</title></g>'
        )
    if open_markers:
        svg_text = svg_text.replace(
            "</svg>",
            '<g id="trace-open-switch-markers" aria-label="备供断开点">'
            + "".join(open_markers)
            + "</g></svg>",
        )
    svg_text = svg_text.replace(
        'data-routing-algorithm="disabled"',
        'data-routing-algorithm="trace_radial"',
    )
    svg_text = svg_text.replace(
        '"routing_algorithm": "disabled"',
        '"routing_algorithm": "trace_radial"',
    )
    # ``render_svg`` had no routed edges at the time it built its metadata
    # envelope.  The trace layer replaces that empty edge group with the
    # complete direct boundary routes above, so keep the embedded count in
    # sync with the actual display projection.
    svg_text = svg_text.replace(
        '"display_edge_count": 0',
        f'"display_edge_count": {len(display_graph.edges)}',
    )
    endpoint_annotations = []
    for node in display_graph.nodes:
        if node.attributes.get("trace_role") != "upstream_endpoint" or node.kind == "equipment":
            continue
        point = display_layout.positions[node.node_id]
        endpoint_annotations.append(
            f'<text x="{point.x:.2f}" y="{point.y + 42:.2f}" '
            f'text-anchor="end" font-size="14" fill="#92400e">{escape(node.label)}</text>'
        )
    if endpoint_annotations:
        svg_text = svg_text.replace("</svg>", '<g id="trace-upstream-endpoints">'
                                    + "".join(endpoint_annotations) + '</g></svg>')
    return _TraceRadialPrepared(
        spec=render_spec,
        layout=display_layout,
        svg_text=svg_text,
        display_node_count=len(display_graph.nodes),
        display_edge_count=len(display_graph.edges),
    )


def _prepare_trace_render(
    spec: DiagramSpec,
    *,
    trace_input: SvgTraceInput,
    display_nodes: tuple[object, ...],
    display_edges: tuple[object, ...],
    display_graph: object | None = None,
) -> object:
    """Call whichever single_line preparation contract is present.

    The repository may temporarily contain an older single_line checkout while the
    team branch is being synchronized.  Both contracts are topology-first;
    only their optional inputs differ.  Inspecting the callable keeps supply_trace
    as a thin outer layer and avoids maintaining a second renderer.
    """

    contract_metadata = trace_input.contract.get("metadata", {})
    source_routing_algorithm = (
        contract_metadata.get("routing_algorithm")
        if isinstance(contract_metadata, Mapping)
        else None
    )
    # Keep legacy fixture inputs on the historical renderer.  They predate the
    # single_line feeder-skeleton contract and intentionally exercise the old public
    # preparation hook; synchronized single_line SVGs use the canonical path.
    # Call the public single_line preparation function directly.  The trace remains
    # an outer projection: its complete physical spec is preserved for JSON,
    # while the route-scoped display graph is supplied to the same renderer.
    inspected_callable = getattr(
        prepare_single_line_render, "_mock_wraps", prepare_single_line_render
    )
    parameters = inspect.signature(inspected_callable).parameters
    variadic = any(
        parameter.kind
        in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        for parameter in parameters.values()
    )
    kwargs: dict[str, object] = {}
    if variadic or "routing_algorithm" in parameters:
        kwargs["routing_algorithm"] = (
            "feeder_skeleton"
            if "drawing_rules" in parameters
            else "orthogonal_visibility"
        )
    if variadic or "semantic_topology" in parameters:
        kwargs["semantic_topology"] = trace_input.topology
    if variadic or "semantic_snapshot" in parameters:
        kwargs["semantic_snapshot"] = trace_input.snapshot
    if variadic or "display_projection" in parameters:
        # The current single_line projector contracts physical incidence itself;
        # passing its already-contracted non-physical links would make the
        # eligibility pass discard the route.  Supply the route-scoped
        # physical evidence and keep the candidate projection for diagnostics.
        kwargs["display_projection"] = (tuple(spec.nodes), tuple(spec.edges))
    if variadic or "drawing_eligibility_evidence" in parameters:
        # The single_line drawing eligibility layer treats absent evidence as an
        # empty, reviewable mapping; the source SVG contract remains the
        # authoritative electrical evidence for this supply_trace run.
        kwargs["drawing_eligibility_evidence"] = {}
    if variadic or "room_labels" in parameters:
        room_labels = (
            contract_metadata.get("room_labels")
            if isinstance(contract_metadata, Mapping)
            else None
        )
        if isinstance(room_labels, Mapping):
            kwargs["room_labels"] = room_labels
    return prepare_single_line_render(spec, **kwargs)


def _summary(
    *,
    source_svg: Path | None,
    trace_input: SvgTraceInput | TraceContext,
    spec: DiagramSpec,
    trace_result: object,
    output_svg: Path,
    output_json: Path,
    quality: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "data_source": spec.metadata.get("data_source", {}),
        "input_mode": spec.metadata.get(
            "input_mode", "single_line_svg_semantic_contract"
        ),
        "source_svg": str(source_svg) if source_svg is not None else None,
        "source_single_line_audit": (
            str(source_svg.parent / "source_single_line_audit" / "generation_summary.json")
            if source_svg is not None and source_svg.name == "source_single_line.svg"
            and (source_svg.parent / "source_single_line_audit" / "generation_summary.json").is_file()
            else None
        ),
        "source_diagram_id": trace_input.contract["diagram_id"] if isinstance(trace_input, SvgTraceInput) else None,
        "source_contract_version": trace_input.contract["contract_version"] if isinstance(trace_input, SvgTraceInput) else None,
        "source_topology_scope": spec.metadata.get(
            "source_topology_scope", "unknown"
        ),
        "dataset_fingerprint": spec.dataset_fingerprint,
        "source_svg_dataset_fingerprint": spec.metadata.get(
            "source_svg_dataset_fingerprint",
            trace_input.topology.dataset_fingerprint if source_svg is not None else None,
        ),
        "full_context_source": spec.metadata.get("full_context_source"),
        "target_raw_id": spec.metadata["target_raw_id"],
        "path_count": len(getattr(trace_result, "paths", ())),
        "backup_path_count": len(getattr(trace_result, "backup_paths", ())),
        "source_resolution_scope": "materialized_trace_paths",
        "source_resolution_summary": dict(
            spec.metadata.get(
                "source_resolution_summary",
                _source_resolution_summary(spec, trace_result),
            )
        ),
        "complete_topology": spec.metadata.get("complete_topology", False),
        "complete_current_node_count": spec.metadata.get(
            "complete_current_node_count", 0
        ),
        "complete_current_edge_count": spec.metadata.get(
            "complete_current_edge_count", 0
        ),
        "complete_backup_node_count": spec.metadata.get(
            "complete_backup_node_count", 0
        ),
        "complete_backup_edge_count": spec.metadata.get(
            "complete_backup_edge_count", 0
        ),
        "display_node_count": spec.metadata.get("display_node_count", 0),
        "display_edge_count": spec.metadata.get("display_edge_count", 0),
        "display_projection_policy": spec.metadata.get(
            "display_projection_policy", "unknown"
        ),
        "display_backup_path_policy": spec.metadata.get(
            "display_backup_path_policy", "all"
        ),
        "display_backup_path_count": spec.metadata.get(
            "display_backup_path_count", 0
        ),
        "display_backup_path_indexes": spec.metadata.get(
            "display_backup_path_indexes", ()
        ),
        "display_hidden_terminal_count": spec.metadata.get(
            "display_hidden_terminal_count", 0
        ),
        "display_hidden_feeder_segment_count": spec.metadata.get(
            "display_hidden_feeder_segment_count", 0
        ),
        "canonical_531_renderer_source": spec.metadata.get(
            "canonical_531_renderer_source", "historical_renderer"
        ),
        "node_count": len(spec.nodes),
        "edge_count": len(spec.edges),
        "quality": quality,
        "outputs": {"svg": str(output_svg), "json": str(output_json)},
    }


def _generate_supply_trace(
    *,
    svg_input: str | Path | None = None,
    target_selector: str,
    output_dir: str | Path,
    trace_mode: str | None = None,
    max_paths: int | None = None,
    display_backup_policy: str | None = None,
    dataset_dir: str | Path | None = None,
    context_artifact: str | Path | None = None,
    target_feeder_selector: str | None = None,
    interactive_target_selection: bool = False,
    force: bool = False,
    progress_callback: _ProgressCallback | None = None,
) -> SvgTraceGenerationResult:
    """Shared export pipeline; model input does not generate or parse a feeder SVG."""

    from .generation_options import load_generation_defaults

    configured = load_generation_defaults("supply_trace")
    trace_options = configured["trace"]
    display_options = configured["display"]
    assert isinstance(trace_options, Mapping)
    assert isinstance(display_options, Mapping)
    if trace_mode is None:
        trace_mode = str(trace_options["mode"])
    if max_paths is None:
        max_paths = int(trace_options["max_paths"])
    if display_backup_policy is None:
        display_backup_policy = str(display_options["backup_path_policy"])

    _progress(
        progress_callback,
        f"开始 supply_trace 电源追溯：目标 {target_selector!r}",
    )
    auto_source = svg_input is None
    from .dataset_index import resolve_diagram_input

    if dataset_dir is not None or context_artifact is not None or auto_source:
        resolved_input = (
            resolve_diagram_input(dataset_dir=dataset_dir)
            if context_artifact is None
            else resolve_diagram_input(
                context_artifact=context_artifact,
                dataset_dir=dataset_dir,
            )
        )
        dataset_dir = resolved_input.dataset_dir
        data_source = resolved_input.metadata()
    else:
        data_source = {"mode": "explicit_svg_only", "svg_input": str(_resolved(svg_input))}
    source = _resolved(svg_input) if svg_input is not None else None
    destination = _resolved(output_dir)
    full_context = _resolved(dataset_dir) if dataset_dir is not None else None
    full_context_model: object | None = None
    if source is not None and _is_within(destination, source.parent):
        raise ValueError("output directory must be outside the input SVG directory")
    if full_context is not None and _is_within(destination, full_context):
        raise ValueError("output directory must be outside the full SQL context directory")
    _preflight(destination, force=force)
    if full_context is not None:
        from grid_model import load_project_context, open_project_context

        with _ProgressTicker(
            progress_callback,
            "加载完整 SQL 快照（本次运行后续阶段复用）",
        ):
            full_context_model = (
                open_project_context(
                    resolved_input.context_artifact,
                    dataset_dir=full_context,
                    verify_dataset=True,
                )
                if resolved_input.context_artifact is not None
                else load_project_context(full_context)
            )
    if full_context is None:
        assert source is not None
        _progress(progress_callback, f"读取 single_line 语义 SVG：{source}")
        with _ProgressTicker(progress_callback, "依据 SVG 语义拓扑搜索供电路径"):
            spec, trace_result, trace_input = build_supply_trace_from_svg(
                source,
                target_selector,
                mode=trace_mode,
                max_paths=max_paths,
                target_feeder_selector=target_feeder_selector,
                interactive_target_selection=interactive_target_selection,
                target_selection_output=progress_callback,
            )
    else:
        with _ProgressTicker(
            progress_callback,
            "读取完整 SQL 拓扑并搜索当前供电、可达接口及备供路径",
        ):
            spec, trace_result, trace_input = _build_supply_trace_from_full_context(
                dataset_dir=full_context, target_selector=target_selector,
                trace_mode=trace_mode, max_paths=max_paths,
                project_context=full_context_model,
                target_feeder_selector=target_feeder_selector,
                interactive_target_selection=interactive_target_selection,
                progress_callback=progress_callback,
            )
    selected_backup_indexes = _supply_trace_display_backup_path_indexes(
        spec,
        backup_display_policy=display_backup_policy,
    )
    source_resolution_summary = _source_resolution_summary(spec, trace_result)
    nodes_by_id = {node.node_id: node for node in spec.nodes}
    current_assumed_ids = tuple(
        sorted(
            {
                key.stable_id
                for path in getattr(trace_result, "paths", ())
                for key in getattr(path, "assumed_closed_switch_keys", ())
            }
        )
    )
    current_unknown_ids = tuple(
        sorted(
            {
                key.stable_id
                for path in getattr(trace_result, "paths", ())
                for key in getattr(path, "unknown_switch_keys", ())
            }
        )
    )
    current_switch_ids = {
        node_id
        for path in getattr(trace_result, "paths", ())
        for node_id in (
            _trace_path_node_id(value)
            for value in getattr(path, "node_keys", ())
        )
        if (
            nodes_by_id.get(node_id) is not None
            and nodes_by_id[node_id].kind == "equipment"
            and nodes_by_id[node_id].attributes.get("operating_state")
        )
    }
    selected_backup_open_ids = tuple(
        sorted(
            {
                key.stable_id
                for index in selected_backup_indexes
                if 1 <= index <= len(getattr(trace_result, "backup_paths", ()))
                for key in getattr(
                    trace_result.backup_paths[index - 1], "switches_to_close", ()
                )
            }
        )
    )
    spec = replace(
        spec,
        metadata={
            **spec.metadata,
            "source_svg_mode": "explicit" if source is not None else "not_required",
            "data_source": data_source,
            "source_resolution_summary": source_resolution_summary,
            "source_resolution_scope": "materialized_trace_paths",
            "trace_switch_state_summary": {
                "current_path_switch_count": len(current_switch_ids),
                "current_path_closed_verified_count": max(
                    0,
                    len(current_switch_ids) - len(current_assumed_ids),
                ),
                "current_path_closed_assumed_count": len(current_assumed_ids),
                "current_path_unknown_count": len(current_unknown_ids),
                "current_path_assumed_closed_switch_ids": current_assumed_ids,
                "current_path_unknown_switch_ids": current_unknown_ids,
                "display_backup_open_switch_count": len(selected_backup_open_ids),
                "display_backup_open_switch_ids": selected_backup_open_ids,
                "display_backup_path_indexes": tuple(
                    sorted(selected_backup_indexes)
                ),
            },
        },
    )
    # Model runs use the trace-specific radial projection. Explicit SVG-only
    # CLI inputs retain the published semantic-handoff drawing contract.
    use_radial_projection = full_context is not None
    with _ProgressTicker(progress_callback, "整理追溯显示投影并生成 SVG"):
        if use_radial_projection:
            (
                radial_display_graph,
                radial_layout,
                display_nodes,
                display_edges,
            ) = _build_trace_radial_display_graph(
                spec,
                trace_result,
                backup_path_indexes=selected_backup_indexes,
                station_topology=trace_input.station_topology,
            )
            prepared = _prepare_trace_radial_render(
                replace(spec, kind="single_line"),
                display_graph=radial_display_graph,
                display_layout=radial_layout,
            )
        else:
            display_nodes, display_edges = build_supply_trace_display_projection(
                spec,
                backup_display_policy=display_backup_policy,
            )
            canonical_display_graph = _build_canonical_trace_display_graph(
                spec,
                display_nodes=tuple(display_nodes),
                display_edges=tuple(display_edges),
            )
            # Reuse the single_line preparation path.  The trace projection is supplied
            # as an outer-layer view; the complete physical spec remains untouched
            # for the JSON/audit artifact.
            render_spec = replace(spec, kind="single_line")
            prepared = _prepare_trace_render(
                render_spec,
                trace_input=trace_input,
                display_nodes=tuple(display_nodes),
                display_edges=tuple(display_edges),
                display_graph=canonical_display_graph,
            )
    canonical_renderer_source = "shared_svg_primitives"

    layout = prepared.layout
    spec = replace(
        spec,
        metadata={
            **prepared.spec.metadata,
            "render_pipeline": prepared.spec.metadata.get(
                "render_pipeline", "single_line.prepare_single_line_render"
            ),
            "render_pipeline_role": "supply_trace_outer_trace_projection",
            "canonical_531_renderer_source": canonical_renderer_source,
            "display_projection_policy": (
                "target_left_to_sources_right_path_lanes"
                if use_radial_projection
                else "single_line_projection_route_only_" f"{display_backup_policy}"
            ),
            "display_backup_path_policy": display_backup_policy,
            "display_backup_path_count": len(
                _supply_trace_display_backup_path_indexes(
                    spec,
                    backup_display_policy=display_backup_policy,
                )
            ),
            "display_backup_path_indexes": tuple(
                sorted(
                    _supply_trace_display_backup_path_indexes(
                        spec,
                        backup_display_policy=display_backup_policy,
                    )
                )
            ),
            "display_node_count": prepared.display_node_count,
            "display_edge_count": prepared.display_edge_count,
            "display_hidden_terminal_count": sum(
                node.kind == "terminal" for node in spec.nodes
            ),
            "display_hidden_feeder_segment_count": sum(
                node.symbol_key == "1702"
                and node.node_id not in {item.node_id for item in display_nodes}
                for node in spec.nodes
            ),
        },
    )
    svg_text = prepared.svg_text
    with _ProgressTicker(progress_callback, "写入追溯 SVG、JSON 和摘要"):
        output_svg, output_json = write_output_pair(
            spec,
            layout,
            svg_text,
            destination,
        )
    quality = {
        "semantic_contract": "passed",
        "render_pipeline": spec.metadata.get(
            "render_pipeline", "single_line.prepare_single_line_render"
        ),
        "source_topology_scope": spec.metadata.get(
            "source_topology_scope", "unknown"
        ),
        "physical_edge_count": len(spec.edges),
        "path_count": len(getattr(trace_result, "paths", ())),
        "backup_path_count": len(getattr(trace_result, "backup_paths", ())),
        "complete_topology": spec.metadata.get("complete_topology", False),
        "complete_current_node_count": spec.metadata.get(
            "complete_current_node_count", 0
        ),
        "complete_current_edge_count": spec.metadata.get(
            "complete_current_edge_count", 0
        ),
        "complete_backup_node_count": spec.metadata.get(
            "complete_backup_node_count", 0
        ),
        "complete_backup_edge_count": spec.metadata.get(
            "complete_backup_edge_count", 0
        ),
        # These are the actual single_line renderer display counts.  Keep the
        # historical outer-projection candidate counts separately so the
        # summary cannot imply that the SVG omitted more route content than
        # the canonical renderer actually drew.
        "display_node_count": prepared.display_node_count,
        "display_edge_count": prepared.display_edge_count,
        "route_projection_candidate_node_count": len(display_nodes),
        "route_projection_candidate_edge_count": len(display_edges),
        "display_hidden_terminal_count": spec.metadata.get(
            "display_hidden_terminal_count", 0
        ),
        "display_hidden_feeder_segment_count": spec.metadata.get(
            "display_hidden_feeder_segment_count", 0
        ),
    }
    summary_path = destination / "generation_summary.json"
    write_text_artifact(
        summary_path,
        stable_json_dumps(
            _summary(
                source_svg=source,
                trace_input=trace_input,
                spec=spec,
                trace_result=trace_result,
                output_svg=output_svg,
                output_json=output_json,
                quality=quality,
            )
        ),
    )
    _progress(
        progress_callback,
        (
            f"追溯结果已写入：{destination}（已展开的当前路径 "
            f"{len(getattr(trace_result, 'paths', ()))} 条：母线已达 "
            f"{source_resolution_summary['bus_reached_path_count']}、接口上游未解析 "
            f"{source_resolution_summary['interface_only_path_count']}、跨馈线 "
            f"{source_resolution_summary['cross_feeder_path_count']}、跨站 "
            f"{source_resolution_summary['station_mismatch_path_count']}；备供 "
            f"{len(getattr(trace_result, 'backup_paths', ()))} 条）"
        ),
    )
    return SvgTraceGenerationResult(
        source_svg=source,
        target_raw_id=str(spec.metadata["target_raw_id"]),
        output_svg=output_svg,
        output_json=output_json,
        summary_path=summary_path,
        path_count=len(getattr(trace_result, "paths", ())),
        backup_path_count=len(getattr(trace_result, "backup_paths", ())),
        quality=MappingProxyType(dict(quality)),
    )


def generate_supply_trace(
    *, target_selector: str, output_dir: str | Path,
    dataset_dir: str | Path | None = None,
    context_artifact: str | Path | None = None,
    target_feeder_selector: str | None = None,
    trace_mode: str | None = None, max_paths: int | None = None,
    display_backup_policy: str | None = None, force: bool = False,
    progress_callback: _ProgressCallback | None = None,
) -> SvgTraceGenerationResult:
    """Generate directly from a frozen model source; no single-line SVG prerequisite."""
    return _generate_supply_trace(
        target_selector=target_selector, output_dir=output_dir,
        dataset_dir=dataset_dir, context_artifact=context_artifact,
        target_feeder_selector=target_feeder_selector,
        trace_mode=trace_mode, max_paths=max_paths,
        display_backup_policy=display_backup_policy, force=force,
        progress_callback=progress_callback,
    )


def generate_supply_trace_from_svg(
    *, svg_input: str | Path | None = None, target_selector: str,
    output_dir: str | Path, trace_mode: str | None = None,
    max_paths: int | None = None, display_backup_policy: str | None = None,
    dataset_dir: str | Path | None = None, context_artifact: str | Path | None = None,
    target_feeder_selector: str | None = None,
    interactive_target_selection: bool = False,
    force: bool = False, progress_callback: _ProgressCallback | None = None,
) -> SvgTraceGenerationResult:
    """Compatibility adapter for the published CLI and explicit semantic-SVG inputs.

    Retained while the --svg-input CLI is supported. Missing SVG uses the model
    pipeline; supplying a model always makes that model the topology authority.
    """
    return _generate_supply_trace(
        svg_input=svg_input, target_selector=target_selector, output_dir=output_dir,
        trace_mode=trace_mode, max_paths=max_paths,
        display_backup_policy=display_backup_policy, dataset_dir=dataset_dir,
        context_artifact=context_artifact,
        target_feeder_selector=target_feeder_selector,
        interactive_target_selection=interactive_target_selection,
        force=force, progress_callback=progress_callback,
    )


__all__ = ["SvgTraceGenerationResult", "generate_supply_trace", "generate_supply_trace_from_svg"]
