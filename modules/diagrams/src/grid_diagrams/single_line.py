"""Production pipeline for a general single-feeder SQL single-line diagram."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
import inspect
from pathlib import Path
import shutil
import tempfile
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from grid_model import GridScope

from .adapter import ContextAdapter
from .dataset_index import load_diagram_context, resolve_diagram_input
from .diagrams import (
    DiagramSpec,
    DisplayGraph,
    apply_visual_room_memberships,
    build_single_line_diagram,
    build_single_line_display_projection,
)
from .drawing_eligibility import (
    DrawingEligibilityEvidence,
    DrawingProjectionBundle,
    project_drawing_eligibility,
)
from .feeder_macro_layout import (
    apply_feeder_macro_layout,
    deterministic_feeder_macro_layout,
)
from .feeder_route_layout import (
    audit_atomic_terminal_port_routes,
    build_atomic_terminal_port_binding_plan,
    build_feeder_external_route_plan,
    finalize_route_aware_component_packing,
)
from .layout import (
    LayoutResult,
    attach_room_route_geometry,
    deterministic_station_radial,
    deterministic_station_archetype_layout,
    deterministic_topological,
    layout_quality_metrics,
    separate_group_rectangles,
    separate_ungrouped_nodes_from_group_rectangles,
)
from .layout_graph import build_feeder_layout_graph, build_feeder_skeleton_graph
from .models import Diagnostic, OutputTraceability, ResolvedFeeder
from .operating import build_operating_snapshot
from .outputs import (
    stable_json_dumps,
    to_jsonable,
    write_output_pair,
    write_text_artifact,
)
from .quality import audit_single_line_svg
from .reference_svg_audit import load_reference_svg
from .render_svg import render_svg, resolve_glyph_routing_geometry
from .roomless_component_adjudication import adjudicate_roomless_components
from .station_audit import (
    StationAuditContext,
    audit_station_drawing,
    write_station_audit_artifacts,
)
from .station_local_contract import (
    STATION_LOCAL_LAYOUT_CONTRACT_VERSION,
    freeze_station_local_layout_output_contracts,
)
from .symbols import (
    symbol_library_metadata,
    unsupported_symbol_diagnostics,
)
from .topology import build_incidence_topology


_LAYOUT_PRIORITY_SYMBOL_KEYS = frozenset(
    {"1705", "1706", "1708", "1709", "1321", "1322"}
)
_PHYSICAL_EDGE_KINDS = frozenset(
    {"equipment_terminal", "line_end_terminal", "terminal_connectivity_node"}
)


@dataclass(frozen=True)
class PreparedSingleLine:
    """Fully rendered but not yet written single-line artifact."""

    spec: DiagramSpec
    layout: LayoutResult
    source_display_graph: DisplayGraph
    display_graph: DisplayGraph
    drawing_projection: DrawingProjectionBundle
    display_layout: LayoutResult
    room_plans: Mapping[str, object]
    rendered_edge_ids: frozenset[str]
    svg_text: str
    display_node_count: int
    display_edge_count: int
    visual_room_membership_count: int


@dataclass(frozen=True)
class SingleLineGenerationResult:
    dataset_fingerprint: str
    feeder_id: str
    feeder_name: str
    svg_path: Path
    json_path: Path
    summary_path: Path
    node_count: int
    edge_count: int
    diagnostic_count: int
    quality: Mapping[str, object]


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _validate_output_boundary(
    output_dir: Path,
    *,
    protected_inputs: Iterable[Path | None],
) -> None:
    resolved_output = output_dir.resolve()
    for candidate in protected_inputs:
        if candidate is None:
            continue
        protected = candidate.resolve()
        if _is_within(resolved_output, protected):
            raise ValueError(
                "output directory must not be inside a dataset, SVG, or "
                f"ProjectContext input root: {protected}"
            )


def _preflight_outputs(output_dir: Path, *, force: bool) -> None:
    targets = tuple(
        output_dir / name
        for name in (
            "single_line.svg",
            "single_line.json",
            "generation_summary.json",
            "station_drawing_audit.json",
            "station_drawing_issues.jsonl",
            "station_drawing_audit.md",
            "station_drawing_audit_overlay.svg",
        )
    )
    existing = tuple(path for path in targets if path.exists())
    if existing and not force:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"refusing to overwrite existing outputs ({names}); pass --force explicitly"
        )


def _stage_self_contained_sql(sql_file: Path) -> tempfile.TemporaryDirectory[str]:
    """Expose one self-contained SQL script through the public dataset loader.

    The public loader deliberately distinguishes the schema role (`date.sql`)
    from data files.  Copying the same immutable source into both roles lets
    that layer read CREATE statements and INSERT statements without this
    business module parsing SQL or changing the source file.
    """

    if not sql_file.is_file() or sql_file.suffix.casefold() != ".sql":
        raise FileNotFoundError(
            f"self-contained SQL input does not exist or is not a .sql file: {sql_file}"
        )
    temporary = tempfile.TemporaryDirectory(prefix="gridsketch-single-line-sql-")
    root = Path(temporary.name)
    shutil.copyfile(sql_file, root / "date.sql")
    shutil.copyfile(sql_file, root / "imported.sql")
    return temporary


def _diagnostic_key(item: Diagnostic) -> tuple[str, ...]:
    return (
        item.code,
        item.severity.value,
        item.subject,
        item.message,
        "|".join(item.source_row_ids),
        item.raw_target_id or "",
        "|".join(key.stable_id for key in item.candidate_node_keys),
    )


def _relevant_graph_diagnostics(
    diagnostics: Iterable[Diagnostic],
    spec: DiagramSpec,
) -> tuple[Diagnostic, ...]:
    node_keys = {node.node_id for node in spec.nodes}
    raw_ids = {node.raw_id for node in spec.nodes}
    return tuple(
        item
        for item in diagnostics
        if (
            item.raw_target_id in raw_ids
            or item.subject in node_keys
            or item.subject in raw_ids
            or any(key.stable_id in node_keys for key in item.candidate_node_keys)
        )
    )


def _augment_spec(
    spec: DiagramSpec,
    *,
    diagnostics: Iterable[Diagnostic] = (),
    extra_metadata: Mapping[str, object] | None = None,
) -> DiagramSpec:
    combined = {
        _diagnostic_key(item): item
        for item in (
            *spec.diagnostics,
            *diagnostics,
            *unsupported_symbol_diagnostics(spec.nodes),
        )
    }
    return replace(
        spec,
        diagnostics=tuple(combined[key] for key in sorted(combined)),
        metadata={**spec.metadata, **dict(extra_metadata or {})},
    )


def _display_layout_priority(nodes: Sequence[object]) -> Mapping[str, int]:
    """Keep switches and disconnectors stable during topology compaction."""

    priority: dict[str, int] = {}
    for node in nodes:
        node_id = str(getattr(node, "node_id", ""))
        if not node_id:
            continue
        if str(getattr(node, "symbol_key", "")) in _LAYOUT_PRIORITY_SYMBOL_KEYS:
            priority[node_id] = 0
        elif str(getattr(node, "kind", "")) == "connectivity_node":
            priority[node_id] = 1
        else:
            priority[node_id] = 2
    return MappingProxyType(priority)


def _supplement_room_group_layout_memberships(
    nodes: Sequence[object],
    node_groups: Mapping[str, str],
    room_groups: Sequence[object],
) -> tuple[tuple[object, ...], Mapping[str, str], Mapping[str, int]]:
    """Keep every RoomGroup member attached to its room during macro moves.

    ``apply_visual_room_memberships`` intentionally leaves one-sided
    connectivity nodes outside when it only has neighbour consensus.  A
    topology-derived ``RoomGroup`` is stronger layout evidence: its derived
    junctions are already losslessly assigned to exactly one room and are
    consumed by BusBayGrammar.  This supplement changes only visual/layout
    attributes; SQL ``room_id`` and graph connectivity remain untouched.
    """

    groups = {str(node_id): str(room_id) for node_id, room_id in node_groups.items()}
    authoritative_members: dict[str, str] = {}
    boundary_external_ids: set[str] = set()
    for room in room_groups:
        room_id = str(getattr(room, "room_id", ""))
        if not room_id:
            continue
        for member in getattr(room, "members", ()):
            node_id = str(getattr(member, "node_id", ""))
            if node_id:
                authoritative_members[node_id] = room_id
        for port in getattr(room, "boundary_ports", ()):
            node_id = str(getattr(port, "external_node_id", ""))
            if node_id:
                boundary_external_ids.add(node_id)
    supplemented: set[str] = set()
    conflicts: set[str] = set()
    for node_id, room_id in sorted(authoritative_members.items()):
        existing = groups.get(node_id)
        if existing is not None and existing != room_id:
            conflicts.add(node_id)
        if existing is None:
            supplemented.add(node_id)
        groups[node_id] = room_id
    excluded_external_ids = {
        node_id
        for node_id in boundary_external_ids
        if node_id not in authoritative_members and node_id in groups
    }
    for node_id in excluded_external_ids:
        groups.pop(node_id, None)

    updated = tuple(
        replace(
            node,
            attributes={
                **getattr(node, "attributes", {}),
                "visual_room_id": groups[str(getattr(node, "node_id", ""))],
                "visual_room_source": (
                    "display_graph_room_group"
                    if str(getattr(node, "node_id", "")) in supplemented
                    else getattr(node, "attributes", {}).get(
                        "visual_room_source", "existing_visual_room"
                    )
                ),
            },
        )
        if str(getattr(node, "node_id", "")) in groups
        else node
        for node in nodes
    )
    summary = MappingProxyType({
        "membership_count": len(groups),
        "supplemented_member_count": len(supplemented),
        "conflict_count": len(conflicts),
        "boundary_external_excluded_count": len(excluded_external_ids),
    })
    return updated, MappingProxyType(dict(sorted(groups.items()))), summary


def _load_drawing_rule_set(drawing_rules: object | None) -> object:
    """Return the supplied rules or the package's deterministic defaults.

    The import stays lazy so callers that only use the legacy helpers keep the
    same module-import boundary while the rules module is being introduced.
    """

    if drawing_rules is not None:
        return drawing_rules
    from .generation_options import build_single_line_drawing_rules

    return build_single_line_drawing_rules()


@dataclass(frozen=True)
class _StationTemplateSpacing:
    horizontal_padding: float
    top_padding: float
    bottom_padding: float
    device_gap: float
    bay_gap: float
    bus_to_first_device: float
    boundary_port_inner: float
    boundary_port_outer: float


def _station_template_spacing(
    drawing_rules: object,
) -> _StationTemplateSpacing:
    """Materialise the reusable station spacing contract for layout.

    The profile stores clear gaps rather than centre-to-centre distances so a
    later glyph-size revision does not silently invalidate the station rhythm.
    Unknown/custom profiles retain the conservative historical dimensions.
    """

    style = getattr(drawing_rules, "global_style_profile", None)
    spacing = getattr(style, "spacing_levels", {})
    if not isinstance(spacing, Mapping):
        spacing = {}

    def positive(key: str, default: float) -> float:
        try:
            value = float(spacing.get(key, default))
        except (TypeError, ValueError):
            return default
        return value if value > 0.0 else default

    return _StationTemplateSpacing(
        horizontal_padding=positive("station_horizontal_padding", 8.0),
        top_padding=positive("station_top_padding", 8.0),
        bottom_padding=positive("station_bottom_padding", 12.0),
        device_gap=positive("device", 10.0),
        bay_gap=positive("bay", 16.0),
        bus_to_first_device=positive("bus_to_first_device", 20.0),
        boundary_port_inner=positive("boundary_port_inner", 12.0),
        boundary_port_outer=positive("boundary_port_outer", 12.0),
    )


def _call_drawing_rule(
    drawing_rules: object,
    method_name: str,
    primary: object,
    secondary: object | None = None,
) -> object:
    """Call one rule-set method while accepting its small public API variants."""

    method = getattr(drawing_rules, method_name, None)
    if not callable(method):
        raise AttributeError(
            f"drawing rule set does not provide {method_name}()"
        )
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        signature = None

    candidates: list[tuple[tuple[object, ...], dict[str, object]]] = []
    if secondary is not None:
        candidates.append(((primary, secondary), {}))
        for name in (
            "skeleton",
            "skeleton_graph",
            "feeder_skeleton",
            "feeder_skeleton_graph",
        ):
            candidates.append(((primary,), {name: secondary}))
    candidates.append(((primary,), {}))

    for args, kwargs in candidates:
        if signature is not None:
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                continue
        return method(*args, **kwargs)
    raise TypeError(
        f"unsupported {method_name}() signature on "
        f"{type(drawing_rules).__name__}"
    )


def _drawing_rule_value_metadata(value: object) -> object:
    """Serialize one rule result through its explicit metadata contract."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    serializer = getattr(value, "to_metadata", None)
    if callable(serializer):
        return _drawing_rule_value_metadata(serializer())
    if isinstance(value, Mapping):
        return {
            str(key): _drawing_rule_value_metadata(item)
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_drawing_rule_value_metadata(item) for item in value]
    if is_dataclass(value):
        return {
            field.name: _drawing_rule_value_metadata(getattr(value, field.name))
            for field in fields(value)
        }
    return to_jsonable(value)


def _drawing_rule_fallbacks(*values: object) -> tuple[Mapping[str, object], ...]:
    """Collect and deduplicate fallback records from rule decisions."""

    records: dict[str, Mapping[str, object]] = {}
    for value in values:
        for attribute in ("fallbacks", "fallback_records"):
            if isinstance(value, Mapping):
                candidates = value.get(attribute, ())
            else:
                candidates = getattr(value, attribute, ())
            if candidates is None:
                continue
            if not isinstance(candidates, (tuple, list, set, frozenset)):
                candidates = (candidates,)
            for candidate in candidates:
                metadata = _drawing_rule_value_metadata(candidate)
                if not isinstance(metadata, Mapping):
                    continue
                stable_key = stable_json_dumps(metadata, indent=0)
                records[stable_key] = dict(metadata)
    return tuple(records[key] for key in sorted(records))


def _drawing_rule_set_metadata(drawing_rules: object) -> object:
    metadata = getattr(drawing_rules, "to_metadata", None)
    if callable(metadata):
        return _drawing_rule_value_metadata(metadata())
    return _drawing_rule_value_metadata(drawing_rules)


def _node_footprints_from_glyph_decisions(
    nodes: Sequence[object],
    glyph_decisions: Sequence[object],
) -> Mapping[str, Mapping[str, object]]:
    """Extract optional glyph dimensions without requiring a new rule API.

    The current ``GlyphResolution`` only guarantees glyph identity and axis;
    newer profiles may additionally expose ``width`` and ``height``.  Keep the
    geometry call compatible with both forms and let the layout layer supply
    its conservative default for missing dimensions.
    """

    footprints: dict[str, Mapping[str, object]] = {}
    for node, decision in zip(nodes, glyph_decisions):
        node_id = str(getattr(node, "node_id", ""))
        if not node_id:
            continue
        if isinstance(decision, Mapping):
            width = decision.get("width")
            height = decision.get("height")
            visual_ports = decision.get("visual_ports", {})
            port_axis = decision.get("port_axis")
            nested = decision.get("footprint")
            if isinstance(nested, Mapping):
                width = nested.get("width", width)
                height = nested.get("height", height)
                visual_ports = nested.get("visual_ports", visual_ports)
                port_axis = nested.get("port_axis", port_axis)
        else:
            width = getattr(decision, "width", None)
            height = getattr(decision, "height", None)
            visual_ports = getattr(decision, "visual_ports", {})
            port_axis = getattr(decision, "port_axis", None)
        try:
            width = float(width)
            height = float(height)
        except (TypeError, ValueError):
            continue
        if width > 0.0 and height > 0.0:
            footprints[node_id] = MappingProxyType(
                {
                    "width": width,
                    "height": height,
                    "visual_ports": MappingProxyType(dict(visual_ports))
                    if isinstance(visual_ports, Mapping)
                    else MappingProxyType({}),
                    "port_axis": str(port_axis or ""),
                }
            )
    return MappingProxyType(dict(sorted(footprints.items())))


def _route_footprint_with_rotation(
    footprint: Mapping[str, object],
    rotation: float,
) -> Mapping[str, object]:
    """Swap non-square footprint axes for an orthogonally rotated glyph."""

    values = dict(footprint)
    try:
        width = float(values.get("width"))
        height = float(values.get("height"))
    except (TypeError, ValueError):
        return values
    if abs((rotation % 180.0) - 90.0) <= 1e-9:
        values["width"], values["height"] = height, width
    return values


def prepare_single_line_render(
    spec: DiagramSpec,
    *,
    room_labels: Mapping[str, str] | None = None,
    layout_only: bool = False,
    routing_algorithm: str = "feeder_skeleton",
    drawing_rules: object | None = None,
    drawing_eligibility_evidence: Mapping[
        str, DrawingEligibilityEvidence | Mapping[str, object]
    ]
    | None = None,
    display_projection: DisplayGraph | tuple[Sequence[object], Sequence[object]] | None = None,
    semantic_topology: IncidenceTopology | None = None,
    semantic_snapshot: OperatingSnapshot | None = None,
) -> PreparedSingleLine:
    """Apply feeder macro layout and the station-local rendering template."""

    if spec.kind != "single_line":
        raise ValueError("prepare_single_line_render requires a single_line spec")
    if routing_algorithm not in {"disabled", "station_template", "feeder_skeleton"}:
        raise ValueError(f"unsupported routing algorithm {routing_algorithm!r}")

    drawing_rules = _load_drawing_rule_set(drawing_rules)
    initial_layout_profile = getattr(drawing_rules, "initial_layout_profile", None)
    if initial_layout_profile is None:
        raise ValueError("drawing rules require an initial_layout_profile")

    if room_labels is not None:
        spec = replace(spec, metadata={**spec.metadata, "room_labels": room_labels})
    layout = deterministic_topological(
        (node.node_id for node in spec.nodes),
        ((edge.source, edge.target) for edge in spec.edges if edge.physical),
        roots=spec.roots,
    )
    if display_projection is None:
        source_display_graph = build_single_line_display_projection(spec)
    elif isinstance(display_projection, DisplayGraph):
        source_display_graph = display_projection
    else:
        projection_nodes, projection_edges = display_projection
        source_display_graph = DisplayGraph(
            projection_kind="supply_trace_outer_projection",
            source_diagram_id=spec.diagram_id,
            nodes=tuple(projection_nodes),
            edges=tuple(projection_edges),
            roots=spec.roots,
            metadata={"source_diagram_kind": spec.kind},
        )
    if drawing_eligibility_evidence is None:
        metadata_evidence = spec.metadata.get("drawing_eligibility_evidence", {})
        if not isinstance(metadata_evidence, Mapping):
            raise ValueError("drawing_eligibility_evidence metadata must be a mapping")
        drawing_eligibility_evidence = metadata_evidence
    roomless_adjudication = adjudicate_roomless_components(
        spec,
        source_display_graph,
        upstream_evidence=drawing_eligibility_evidence,
    )
    drawing_projection = project_drawing_eligibility(
        spec,
        source_display_graph,
        evidence_by_node=roomless_adjudication.evidence_by_node,
    )
    display_graph = drawing_projection.drawable_display_graph

    station_archetype_matches: dict[str, object] = {}
    bus_bay_layout_plans: dict[str, object] = {}
    bus_bay_plan_objects: dict[str, object] = {}
    station_plan_objects: dict[str, object] = {}
    station_match_decisions: list[object] = []
    bus_bay_plan_decisions: list[object] = []
    for room_group in display_graph.room_groups:
        station_match = _call_drawing_rule(
            drawing_rules,
            "plan_room",
            room_group,
        )
        bus_bay_plan = _call_drawing_rule(
            drawing_rules,
            "build_bus_bay_plan",
            room_group,
        )
        station_match_decisions.append(station_match)
        bus_bay_plan_decisions.append(bus_bay_plan)
        station_plan_objects[room_group.room_id] = station_match
        bus_bay_plan_objects[room_group.room_id] = bus_bay_plan
        station_archetype_matches[room_group.room_id] = (
            _drawing_rule_value_metadata(station_match)
        )
        bus_bay_layout_plans[room_group.room_id] = (
            _drawing_rule_value_metadata(bus_bay_plan)
        )

    display_node_glyphs: dict[str, object] = {}
    glyph_decisions: list[object] = []
    for node in display_graph.nodes:
        glyph_decision = _call_drawing_rule(
            drawing_rules,
            "resolve_node_glyph",
            node,
        )
        glyph_decisions.append(glyph_decision)
        display_node_glyphs[node.node_id] = _drawing_rule_value_metadata(
            glyph_decision
        )

    feeder_layout_graph = build_feeder_layout_graph(display_graph)
    feeder_skeleton_graph = build_feeder_skeleton_graph(feeder_layout_graph)

    display_edge_route_policies: dict[str, object] = {}
    route_policy_decisions: list[object] = []
    for edge in display_graph.edges:
        route_policy = _call_drawing_rule(
            drawing_rules,
            "resolve_edge_style",
            edge,
            feeder_skeleton_graph,
        )
        route_policy_decisions.append(route_policy)
        display_edge_route_policies[edge.edge_id] = _drawing_rule_value_metadata(
            route_policy
        )

    room_route_plan = _call_drawing_rule(
        drawing_rules,
        "resolve_room_route_constraints",
        display_graph,
    )

    # Decisions are evaluated above exactly once; collect their fallback
    # records from the serialized decisions without changing graph content.
    fallback_records = _drawing_rule_fallbacks(
        drawing_rules,
        *station_match_decisions,
        *bus_bay_plan_decisions,
        *glyph_decisions,
        *route_policy_decisions,
        room_route_plan,
    )
    display_nodes = display_graph.nodes
    display_edges = display_graph.edges
    display_nodes, node_groups = apply_visual_room_memberships(
        display_nodes,
        display_edges,
    )
    room_group_member_ids = {
        member.node_id
        for room_group in display_graph.room_groups
        for member in room_group.members
    }
    room_group_layout_membership_summary = MappingProxyType(
        {
            "membership_count": len(node_groups),
            "supplemented_member_count": 0,
            "conflict_count": 0,
            "boundary_external_excluded_count": sum(
                node.attributes.get("display_role") == "external_feeder_boundary"
                for node in display_nodes
            ),
            "canonical_room_group_member_count": len(room_group_member_ids),
            "canonical_membership_matches_room_groups": (
                set(node_groups) == room_group_member_ids
            ),
        }
    )
    display_layout = deterministic_station_radial(
        (node.node_id for node in display_nodes),
        ((edge.source, edge.target) for edge in display_edges),
        node_groups=node_groups,
        compact=True,
        max_aspect_ratio=4.0 / 3.0,
        node_priority=_display_layout_priority(display_nodes),
        spread_scale=1.0,
    )
    node_footprints = _node_footprints_from_glyph_decisions(
        display_graph.nodes,
        glyph_decisions,
    )
    station_spacing = _station_template_spacing(drawing_rules)
    display_layout = deterministic_station_archetype_layout(
        display_layout,
        display_graph.room_groups,
        station_plan_objects,
        bus_bay_plans=bus_bay_plan_objects,
        node_groups=node_groups,
        node_footprints=node_footprints,
        room_padding=station_spacing.horizontal_padding,
        row_gap=station_spacing.device_gap,
        column_gap=station_spacing.bay_gap,
        bus_to_first_device=station_spacing.bus_to_first_device,
    )
    station_geometry_usage = display_layout.metadata.get(
        "station_archetype_geometric_layout",
        {},
    )
    for room_id, serialized in tuple(station_archetype_matches.items()):
        if not isinstance(serialized, Mapping):
            continue
        usage = station_geometry_usage.get(room_id, {})
        used = (
            bool(usage.get("used_for_geometric_layout"))
            if isinstance(usage, Mapping)
            else False
        )
        station_archetype_matches[room_id] = {
            **serialized,
            "used_for_geometric_layout": used,
        }
    display_layout = separate_group_rectangles(
        display_layout,
        node_groups,
        # Macro-room separation remains independent from the compact internal
        # frame.  It protects labels belonging to neighbouring stations without
        # inflating either station's own rectangle.
        half_width=56.0,
        half_height=56.0,
        gap=24.0,
    )
    display_layout = separate_ungrouped_nodes_from_group_rectangles(
        display_layout,
        node_groups,
        frame_half_width=56.0,
        frame_half_height=56.0,
        # Keep the complete symbol port/stub envelope outside every room.
        # A centre-only 18 px clearance still allowed the 56 px PD routing
        # ports to pierce a neighbouring station boundary.
        node_half_width=72.0,
        node_half_height=72.0,
        gap=12.0,
    )
    display_layout = attach_room_route_geometry(
        display_layout,
        display_graph.room_groups,
        node_groups,
        frame_padding=station_spacing.horizontal_padding,
        frame_padding_top=station_spacing.top_padding,
        frame_padding_bottom=station_spacing.bottom_padding,
        port_inner_gap=station_spacing.boundary_port_inner,
        port_outer_gap=station_spacing.boundary_port_outer,
        port_corner_clearance=initial_layout_profile.port_corner_clearance,
        node_footprints=node_footprints,
    )
    station_local_layout_contract_objects = (
        freeze_station_local_layout_output_contracts(
            display_layout,
            display_graph.room_groups,
            node_footprints=node_footprints,
            room_labels=room_labels,
            station_title_gap=initial_layout_profile.station_title_gap,
            station_title_font_size=(
                drawing_rules.global_style_profile.station_title_font_size
            ),
            obstacle_clearance=initial_layout_profile.obstacle_clearance,
        )
    )
    station_local_layout = display_layout
    feeder_macro_layout = deterministic_feeder_macro_layout(
        feeder_layout_graph,
        feeder_skeleton_graph,
        display_layout,
        node_footprints=node_footprints,
        station_contracts=station_local_layout_contract_objects,
        profile=initial_layout_profile,
    )
    display_layout = apply_feeder_macro_layout(
        display_layout,
        feeder_layout_graph,
        feeder_macro_layout,
    )
    external_route_plan = None
    atomic_terminal_port_bindings = None
    atomic_terminal_port_audit = None
    glyph_routing_geometry = None
    if routing_algorithm == "feeder_skeleton":
        glyph_routing_geometry = resolve_glyph_routing_geometry(
            display_graph.nodes,
            display_graph.edges,
            display_layout,
            getattr(drawing_rules, "device_glyph_profile", None),
            routing_algorithm=routing_algorithm,
        )
        route_node_footprints = MappingProxyType(
            {
                node_id: MappingProxyType(
                    {
                        **dict(
                            _route_footprint_with_rotation(
                                footprint,
                                glyph_routing_geometry.rotations.get(node_id, 0.0),
                            )
                        ),
                        "visual_ports": glyph_routing_geometry.visual_ports.get(
                            node_id,
                            footprint.get("visual_ports", {}),
                        ),
                        "port_axis": glyph_routing_geometry.port_axes.get(
                            node_id,
                            str(footprint.get("port_axis") or ""),
                        ),
                    }
                )
                for node_id, footprint in node_footprints.items()
            }
        )
        atomic_terminal_port_bindings = build_atomic_terminal_port_binding_plan(
            display_graph.edges,
            feeder_layout_graph,
            display_layout,
            node_footprints=route_node_footprints,
        )
        external_route_plan = build_feeder_external_route_plan(
            feeder_layout_graph,
            feeder_skeleton_graph,
            feeder_macro_layout,
            display_layout,
            node_footprints=route_node_footprints,
            atomic_port_bindings=(
                atomic_terminal_port_bindings.by_edge_endpoint
            ),
            profile=initial_layout_profile,
        )
        if not external_route_plan.complete:
            failure_records = tuple(
                external_route_plan.metadata.get("failure_records", ())
            )
            raise ValueError(
                "reserved feeder corridor routing is incomplete: "
                f"{external_route_plan.unresolved_edge_ids}; "
                f"first_failures={failure_records[:5]}"
            )
        atomic_terminal_port_audit = audit_atomic_terminal_port_routes(
            feeder_layout_graph,
            display_layout,
            route_node_footprints,
            atomic_terminal_port_bindings,
            external_route_plan,
        )
        if atomic_terminal_port_audit["status"] != "passed":
            raise ValueError(
                "atomic terminal port routing audit failed: "
                f"{atomic_terminal_port_audit['issues'][:5]}"
            )
        feeder_macro_layout, external_route_plan = (
            finalize_route_aware_component_packing(
                feeder_layout_graph,
                feeder_macro_layout,
                external_route_plan,
                profile=initial_layout_profile,
            )
        )
        display_layout = apply_feeder_macro_layout(
            station_local_layout,
            feeder_layout_graph,
            feeder_macro_layout,
        )
    room_local_layouts = {
        room_id: local.to_metadata()
        for room_id, local in sorted(display_layout.room_local_layouts.items())
    }
    station_local_layout_contracts = {
        room_id: contract.to_metadata()
        for room_id, contract in station_local_layout_contract_objects.items()
    }
    station_local_layout_contract_summary = {
        "schema_version": STATION_LOCAL_LAYOUT_CONTRACT_VERSION,
        "contract_count": len(station_local_layout_contract_objects),
        "downstream_ready_count": sum(
            contract.downstream_ready
            for contract in station_local_layout_contract_objects.values()
        ),
        "incomplete_room_ids": [
            room_id
            for room_id, contract in station_local_layout_contract_objects.items()
            if not contract.downstream_ready
        ],
        "workflow_stage": "station_local_layout_output_frozen",
    }
    display_layout_metadata = dict(display_layout.metadata)
    if layout_only:
        display_layout_metadata["positions"] = {
            node_id: {"x": point.x, "y": point.y}
            for node_id, point in sorted(display_layout.positions.items())
        }
    station_internal_edges = tuple(
        edge
        for edge in display_edges
        if edge.attributes.get("relation_role") == "room_internal"
        and node_groups.get(edge.source)
        and node_groups.get(edge.source) == node_groups.get(edge.target)
    )
    rendered_edges = tuple()
    if not layout_only and routing_algorithm != "disabled":
        rendered_edges = (
            display_edges
            if routing_algorithm == "feeder_skeleton"
            else station_internal_edges
        )
    if external_route_plan is not None and rendered_edges:
        rendered_edges = tuple(
            replace(
                edge,
                attributes={
                    **edge.attributes,
                    "source_atomic_port_name": route.source_atomic_port_name,
                    "target_atomic_port_name": route.target_atomic_port_name,
                },
            )
            if (route := external_route_plan.by_edge_id.get(edge.edge_id))
            is not None
            else edge
            for edge in rendered_edges
        )
    if layout_only:
        render_metadata: dict[str, object] = {
            "render_mode": "layout_only",
            "render_completeness": "partial",
            "route_status": "not_attempted",
            "route_attempted": False,
            "source_display_edge_count": len(display_edges),
            "rendered_edge_count": 0,
            "omitted_edge_count": len(display_edges),
            "omitted_edge_ids": tuple(edge.edge_id for edge in display_edges),
        }
    elif routing_algorithm == "disabled":
        render_metadata = {
            "render_mode": "routing_disabled_semantic_debug",
            "render_completeness": "partial",
            "route_status": "incomplete",
            "route_attempted": False,
            "source_display_edge_count": len(display_edges),
            "semantic_preview_candidate_edge_count": sum(
                edge.attributes.get("semantic_render_stage")
                == "structural_preview"
                for edge in display_edges
            ),
            "deferred_display_edge_count": sum(
                edge.attributes.get("semantic_render_stage") == "deferred"
                for edge in display_edges
            ),
            "rendered_edge_count": 0,
            "omitted_edge_count": len(display_edges),
            "omitted_edge_ids": tuple(edge.edge_id for edge in display_edges),
        }
    elif routing_algorithm == "station_template":
        rendered_ids = {edge.edge_id for edge in rendered_edges}
        omitted_edges = tuple(
            edge for edge in display_edges if edge.edge_id not in rendered_ids
        )
        render_metadata = {
            "render_mode": "station_local_template_debug",
            "render_completeness": "partial",
            "route_status": "partial_station_local",
            "route_attempted": True,
            "global_route_attempted": False,
            "station_local_route_attempted": True,
            "source_display_edge_count": len(display_edges),
            "rendered_edge_count": len(rendered_edges),
            "rendered_station_internal_edge_count": len(rendered_edges),
            "omitted_edge_count": len(omitted_edges),
            "omitted_edge_ids": tuple(edge.edge_id for edge in omitted_edges),
            "omitted_edge_policy": "defer_non_room_internal_edges_to_later_stages",
        }
    elif routing_algorithm == "feeder_skeleton":
        render_metadata = {
            "render_mode": "complete_feeder_skeleton",
            "render_completeness": "complete",
            "route_status": "complete",
            "route_attempted": True,
            "global_route_attempted": True,
            "station_local_route_attempted": True,
            "source_display_edge_count": len(display_edges),
            "rendered_edge_count": len(display_edges),
            "rendered_station_internal_edge_count": len(station_internal_edges),
            "rendered_feeder_external_edge_count": (
                0 if external_route_plan is None else len(external_route_plan.by_edge_id)
            ),
            "omitted_edge_count": 0,
            "omitted_edge_ids": (),
        }
    spec = replace(
        spec,
        metadata={
            **spec.metadata,
            "display_graph": display_graph.metadata,
            "drawing_projection": drawing_projection.to_metadata(),
            "roomless_component_adjudication": {
                **roomless_adjudication.metadata,
                "component_decisions": tuple(
                    item.to_metadata()
                    for item in roomless_adjudication.component_decisions
                ),
            },
            "completeness_basis": "drawable_display_graph",
            "drawing_projection_status": drawing_projection.metadata[
                "projection_status"
            ],
            "drawing_classification_incomplete": bool(
                drawing_projection.retained_review_node_ids
            ),
            "feeder_layout_graph": feeder_layout_graph.metadata,
            "feeder_skeleton_graph": feeder_skeleton_graph.metadata,
            "feeder_macro_layout": feeder_macro_layout.to_metadata(),
            "atomic_terminal_port_bindings": (
                {}
                if atomic_terminal_port_bindings is None
                else atomic_terminal_port_bindings.to_metadata()
            ),
            "atomic_terminal_port_audit": atomic_terminal_port_audit or {},
            "connection_integrity_audit": drawing_projection.metadata[
                "connection_integrity_audit"
            ],
            "feeder_external_route_plan": (
                {}
                if external_route_plan is None
                else external_route_plan.to_metadata()
            ),
            "routing_algorithm": routing_algorithm,
            "routing_method": (
                initial_layout_profile.routing_method
                if routing_algorithm == "feeder_skeleton"
                else (
                    "station_local_orthogonal_template"
                    if routing_algorithm == "station_template"
                    else "disabled_no_edge_routes"
                )
            ),
            "layout_method": initial_layout_profile.layout_method,
            "display_layout_quality": layout_quality_metrics(
                (node.node_id for node in display_nodes),
                ((edge.source, edge.target) for edge in display_edges),
                display_layout.positions,
            ),
            "display_scope_policy": (
                "strict_feeder_body_with_ungrouped_external_boundary_endpoints"
            ),
            "display_boundary_endpoint_count": sum(
                node.attributes.get("display_role")
                == "external_feeder_boundary"
                for node in display_nodes
            ),
            "display_layout": display_layout_metadata,
            "visual_room_membership_count": len(node_groups),
            "visual_room_membership_policy": (
                "model_only_sql_seed_then_one_hop_junction_then_bounded_"
                "equipment_no_target_svg_feedback"
            ),
            "room_group_layout_membership_summary": dict(
                room_group_layout_membership_summary
            ),
            "drawing_rules": _drawing_rule_set_metadata(drawing_rules),
            "station_archetype_matches": station_archetype_matches,
            "station_archetype_geometric_layout": station_geometry_usage,
            "station_archetype_layout_summary": display_layout.metadata.get(
                "station_archetype_layout_summary",
                {},
            ),
            "bus_bay_layout_plans": bus_bay_layout_plans,
            "room_local_layouts": room_local_layouts,
            "station_local_layout_contracts": station_local_layout_contracts,
            "station_local_layout_contract_summary": (
                station_local_layout_contract_summary
            ),
            "initial_layout_profile": initial_layout_profile.to_metadata(),
            "display_node_glyphs": display_node_glyphs,
            "display_edge_route_policies": display_edge_route_policies,
            "room_route_constraints": _drawing_rule_value_metadata(
                room_route_plan
            ),
            "fallback_records": fallback_records,
            **render_metadata,
        },
    )
    render_graph = replace(
        display_graph,
        nodes=display_nodes,
        edges=rendered_edges,
        room_groups=(
            display_graph.room_groups
            if len(rendered_edges) == len(display_edges)
            else ()
        ),
        metadata={
            **display_graph.metadata,
            "visual_room_membership_count": len(node_groups),
        },
    )
    svg_spec = replace(
        spec,
        metadata={
            **spec.metadata,
            "drawing_projection": drawing_projection.to_metadata(
                include_decisions=False
            ),
        },
    )
    svg_text = render_svg(
        svg_spec,
        layout,
        display_graph=render_graph,
        display_layout=display_layout,
        routing_algorithm=routing_algorithm,
        drawing_rules=drawing_rules,
        room_route_plan=room_route_plan,
        external_route_plan=external_route_plan,
        glyph_routing_geometry=glyph_routing_geometry,
        semantic_topology=semantic_topology,
        semantic_snapshot=semantic_snapshot,
    )
    return PreparedSingleLine(
        spec=spec,
        layout=display_layout,
        source_display_graph=source_display_graph,
        display_graph=display_graph,
        drawing_projection=drawing_projection,
        display_layout=display_layout,
        room_plans=MappingProxyType(dict(bus_bay_plan_objects)),
        rendered_edge_ids=frozenset(edge.edge_id for edge in rendered_edges),
        svg_text=svg_text,
        display_node_count=len(display_nodes),
        display_edge_count=len(rendered_edges),
        visual_room_membership_count=len(node_groups),
    )


def _resolve_feeder(
    adapter: ContextAdapter,
    selector: str | None,
) -> ResolvedFeeder:
    if selector is not None and selector.strip():
        return adapter.resolve_feeder(selector)
    feeders = tuple(
        adapter.context.catalog.feeders.list(scope=GridScope.DISTRIBUTION)
    )
    if len(feeders) == 1:
        return adapter.resolve_feeder(feeders[0].raw_id)
    sample = ", ".join(
        f"{item.name or item.raw_id} [{item.raw_id}]" for item in feeders[:12]
    )
    raise ValueError(
        "--feeder may be omitted only when the SQL package contains exactly one "
        f"distribution feeder; found {len(feeders)}"
        + (f" (examples: {sample})" if sample else "")
    )


def _semantic_quality(
    spec: DiagramSpec,
    *,
    topology: object,
    feeder_id: str,
) -> dict[str, object]:
    feeder_body_raw_ids = {
        node.key.raw_id
        for node in getattr(topology, "nodes", ())
        if node.feeder_id == feeder_id
        and node.key.kind.value in {"equipment", "line_end"}
    }
    rendered_raw_ids = {
        node.raw_id for node in spec.nodes if node.kind in {"equipment", "line_end"}
    }
    missing = tuple(sorted(feeder_body_raw_ids - rendered_raw_ids))
    fabricated = tuple(
        sorted(
            edge.edge_id
            for edge in spec.edges
            if edge.physical and not edge.source_row_ids
        )
    )
    illegal_kinds = tuple(
        sorted(
            {
                edge.kind
                for edge in spec.edges
                if edge.physical and edge.kind not in _PHYSICAL_EDGE_KINDS
            }
        )
    )
    return {
        "passed": not missing and not fabricated and not illegal_kinds,
        "feeder_body_count": len(feeder_body_raw_ids),
        "diagram_equipment_count": len(rendered_raw_ids),
        "missing_feeder_body_count": len(missing),
        "missing_feeder_body_raw_ids": missing,
        "fabricated_physical_edge_count": len(fabricated),
        "fabricated_physical_edge_ids": fabricated,
        "illegal_physical_edge_kinds": illegal_kinds,
    }


def generate_single_line_diagram(
    *,
    output_dir: str | Path,
    feeder_selector: str | None = None,
    context_artifact: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    sql_file: str | Path | None = None,
    audit_reference_svg: str | Path | None = None,
    force: bool = False,
    strict_quality: bool | None = None,
    drawing_rules: object | None = None,
) -> SingleLineGenerationResult:
    """Generate one complete SVG/JSON pair for any resolvable feeder."""

    if strict_quality is None:
        from .generation_options import load_generation_defaults

        configured = load_generation_defaults("single_line")
        strict_quality = bool(configured["quality"]["strict"])
    destination = _resolved(output_dir)
    sql_path = _resolved(sql_file) if sql_file else None
    resolved_input = (
        None
        if sql_path is not None
        else resolve_diagram_input(
            context_artifact=context_artifact,
            dataset_dir=dataset_dir,
        )
    )
    artifact_path = (
        resolved_input.context_artifact if resolved_input is not None else None
    )
    dataset_path = resolved_input.dataset_dir if resolved_input is not None else None
    audit_reference_path = (
        _resolved(audit_reference_svg) if audit_reference_svg else None
    )
    if sql_path is not None and (
        context_artifact is not None or dataset_dir is not None
    ):
        raise ValueError(
            "--sql-input FILE is mutually exclusive with --dataset-dir and "
            "--context-artifact"
        )
    _validate_output_boundary(
        destination,
        protected_inputs=(
            artifact_path,
            dataset_path,
            sql_path,
            audit_reference_path,
        ),
    )
    _preflight_outputs(destination, force=force)

    temporary_bundle = _stage_self_contained_sql(sql_path) if sql_path else None
    try:
        load_input = (
            resolve_diagram_input(dataset_dir=Path(temporary_bundle.name))
            if temporary_bundle is not None
            else resolved_input
        )
        assert load_input is not None
        context = load_diagram_context(load_input)
    finally:
        if temporary_bundle is not None:
            temporary_bundle.cleanup()
    adapter = ContextAdapter.from_context(context)
    feeder = _resolve_feeder(adapter, feeder_selector)
    graph_result = build_incidence_topology(adapter)
    topology = graph_result.topology
    snapshot = build_operating_snapshot(adapter, topology)
    spec = build_single_line_diagram(topology, snapshot, feeder)

    room_labels = {
        room.raw_id: room.name
        for room in adapter.context.catalog.rooms.list()
        if room.name
    }
    spec = _augment_spec(
        spec,
        diagnostics=_relevant_graph_diagnostics(graph_result.diagnostics, spec),
        extra_metadata={
            "input_mode": (
                "self_contained_sql_file"
                if sql_path
                else (
                    "project_context_artifact"
                    if artifact_path
                    else "sql_dataset_directory"
                )
            ),
            "input_dataset": (
                resolved_input.metadata()
                if resolved_input is not None
                else {"mode": "self_contained_sql_file", "sql_file": str(sql_path)}
            ),
            "input_graph_diagnostic_count": len(graph_result.diagnostics),
            "input_operating_diagnostic_count": len(snapshot.diagnostics),
            "standard_svg_symbol_library_used": True,
            "generation_semantic_source": "project_context_model_only",
            "target_svg_semantic_inputs_used": False,
            "symbol_source_policy": "offline standard-SVG symbol library; runtime dataset scanning disabled",
        },
    )
    prepared = prepare_single_line_render(
        spec,
        room_labels=room_labels,
        drawing_rules=drawing_rules,
        semantic_topology=topology,
        semantic_snapshot=snapshot,
    )
    semantic_quality = _semantic_quality(
        prepared.spec,
        topology=topology,
        feeder_id=feeder.raw_id,
    )
    geometry_quality = audit_single_line_svg(prepared.svg_text)
    # The target reference is loaded only after rendering has completed.  It is
    # passed exclusively to the read-only audit and never reaches DiagramSpec,
    # DisplayGraph, layout, routing, symbol selection, or SVG rendering.
    reference_inventory = (
        load_reference_svg(
            audit_reference_path,
            feeder_name=feeder.name or feeder.raw_id,
        )
        if audit_reference_path is not None
        else None
    )
    station_audit = audit_station_drawing(
        StationAuditContext(
            spec=prepared.spec,
            display_graph=prepared.display_graph,
            display_layout=prepared.display_layout,
            room_plans=prepared.room_plans,
            rendered_edge_ids=prepared.rendered_edge_ids,
            svg_text=prepared.svg_text,
            reference_inventory=reference_inventory,
        )
    )
    station_audit_summary = {
        key: value for key, value in station_audit.items() if key != "issues"
    }
    render_complete = (
        prepared.spec.metadata.get("render_completeness", "complete")
        == "complete"
    )
    quality = {
        "passed": bool(
            semantic_quality["passed"]
            and geometry_quality["passed"]
            and render_complete
            and station_audit_summary.get("audit_status") != "failed"
        ),
        "semantic": semantic_quality,
        "geometry": geometry_quality,
        "station_audit": station_audit_summary,
        "render_complete": render_complete,
        "route_status": prepared.spec.metadata.get("route_status", "complete"),
    }
    if strict_quality and not quality["passed"]:
        raise RuntimeError(
            "generated single-line diagram failed the hard quality gate; "
            f"semantic={semantic_quality['passed']}, geometry={geometry_quality['passed']}"
            f", station_audit={station_audit_summary.get('audit_status')}"
        )

    traceability = OutputTraceability(preprocessing_version=adapter.preprocessing_version)
    written_svg, written_json = write_output_pair(
        prepared.spec,
        prepared.layout,
        prepared.svg_text,
        destination,
        symbol_metadata=symbol_library_metadata(),
        traceability=traceability,
    )
    station_audit_paths = write_station_audit_artifacts(
        destination,
        svg_text=prepared.svg_text,
        report=station_audit,
    )
    summary = {
        "schema_version": 1,
        "dataset_fingerprint": topology.dataset_fingerprint,
        "feeder_id": feeder.raw_id,
        "feeder_name": feeder.name or feeder.raw_id,
        "node_count": len(prepared.spec.nodes),
        "edge_count": len(prepared.spec.edges),
        "display_node_count": prepared.display_node_count,
        "display_edge_count": prepared.display_edge_count,
        "diagnostic_count": len(prepared.spec.diagnostics),
        "quality": quality,
        "outputs": {
            "svg": str(written_svg),
            "json": str(written_json),
            "station_audit": {
                key: str(value) for key, value in sorted(station_audit_paths.items())
            },
        },
    }
    summary_path = destination / "generation_summary.json"
    write_text_artifact(summary_path, stable_json_dumps(summary))
    return SingleLineGenerationResult(
        dataset_fingerprint=topology.dataset_fingerprint,
        feeder_id=feeder.raw_id,
        feeder_name=feeder.name or feeder.raw_id,
        svg_path=written_svg,
        json_path=written_json,
        summary_path=summary_path,
        node_count=len(prepared.spec.nodes),
        edge_count=len(prepared.spec.edges),
        diagnostic_count=len(prepared.spec.diagnostics),
        quality=MappingProxyType(quality),
    )


__all__ = [
    "PreparedSingleLine",
    "SingleLineGenerationResult",
    "generate_single_line_diagram",
    "prepare_single_line_render",
]
