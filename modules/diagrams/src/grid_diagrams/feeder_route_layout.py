"""Deterministic orthogonal candidate routing for feeder-external edges."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import permutations
from math import ceil, floor, isfinite
from types import MappingProxyType
from typing import Iterable, Mapping

from .diagrams import DiagramEdge
from .feeder_macro_layout import FeederMacroLayoutResult
from .layout import BoundaryPortAnchor, LayoutResult, Point, boundary_port_endpoint_key
from .layout_graph import FeederLayoutEdge, FeederLayoutGraph, FeederSkeletonGraph

Box = tuple[float, float, float, float]
_BOUND_ATOMIC_PORT_ESCAPE = 12.0


@dataclass(frozen=True)
class ExternalEdgeRoute:
    edge_id: str
    layout_edge_id: str
    corridor_id: str
    source_port_id: str | None
    target_port_id: str | None
    points: tuple[Point, ...]
    render_points: tuple[Point, ...]
    source_atomic_port_name: str | None = None
    target_atomic_port_name: str | None = None
    ambiguity_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all((self.edge_id, self.layout_edge_id, self.corridor_id)):
            raise ValueError("external feeder routes require stable identity")
        object.__setattr__(self, "points", tuple(self.points))
        object.__setattr__(self, "render_points", tuple(self.render_points))
        object.__setattr__(self, "ambiguity_codes", tuple(self.ambiguity_codes))
        if len(self.points) < 2 or len(self.render_points) < 2:
            raise ValueError("external feeder routes require at least two points")
        if any(
            not all(isfinite(value) for value in (point.x, point.y))
            for point in (*self.points, *self.render_points)
        ):
            raise ValueError("external feeder routes require finite points")
        if any(
            first.x != second.x and first.y != second.y
            for route in (self.points, self.render_points)
            for first, second in zip(route, route[1:])
        ):
            raise ValueError("external feeder routes must be orthogonal")

    def to_metadata(self) -> dict[str, object]:
        return {
            "edge_id": self.edge_id,
            "layout_edge_id": self.layout_edge_id,
            "corridor_id": self.corridor_id,
            "source_port_id": self.source_port_id,
            "target_port_id": self.target_port_id,
            "source_atomic_port_name": self.source_atomic_port_name,
            "target_atomic_port_name": self.target_atomic_port_name,
            "points": [[point.x, point.y] for point in self.points],
            "render_points": [
                [point.x, point.y] for point in self.render_points
            ],
            "ambiguity_codes": list(self.ambiguity_codes),
        }


@dataclass(frozen=True)
class FeederExternalRoutePlan:
    source_display_graph_id: str
    by_edge_id: Mapping[str, ExternalEdgeRoute]
    unresolved_edge_ids: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_display_graph_id:
            raise ValueError("external route plans require their source display graph")
        object.__setattr__(self, "by_edge_id", MappingProxyType(dict(self.by_edge_id)))
        object.__setattr__(self, "unresolved_edge_ids", tuple(self.unresolved_edge_ids))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def complete(self) -> bool:
        return not self.unresolved_edge_ids

    @property
    def point_routes(self) -> Mapping[str, tuple[Point, ...]]:
        return MappingProxyType(
            {edge_id: route.points for edge_id, route in self.by_edge_id.items()}
        )

    @property
    def render_point_routes(self) -> Mapping[str, tuple[Point, ...]]:
        return MappingProxyType(
            {
                edge_id: route.render_points
                for edge_id, route in self.by_edge_id.items()
            }
        )

    def to_metadata(self) -> dict[str, object]:
        return {
            "source_display_graph_id": self.source_display_graph_id,
            "route_count": len(self.by_edge_id),
            "unresolved_edge_ids": list(self.unresolved_edge_ids),
            "complete": self.complete,
            "routes": {
                edge_id: route.to_metadata()
                for edge_id, route in sorted(self.by_edge_id.items())
            },
            **dict(self.metadata),
        }


@dataclass(frozen=True)
class AtomicTerminalPortBindingPlan:
    """Deterministic one-to-one bindings for auditable atomic terminals."""

    by_edge_endpoint: Mapping[tuple[str, str], str]
    terminal_by_edge_endpoint: Mapping[tuple[str, str], str]
    anomaly_records: tuple[Mapping[str, object], ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bindings = dict(self.by_edge_endpoint)
        terminals = dict(self.terminal_by_edge_endpoint)
        if set(bindings) != set(terminals):
            raise ValueError("atomic terminal bindings require matching lineage")
        object.__setattr__(self, "by_edge_endpoint", MappingProxyType(bindings))
        object.__setattr__(
            self,
            "terminal_by_edge_endpoint",
            MappingProxyType(terminals),
        )
        object.__setattr__(
            self,
            "anomaly_records",
            tuple(dict(record) for record in self.anomaly_records),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_metadata(self) -> dict[str, object]:
        return {
            "bindings": [
                {
                    "edge_id": edge_id,
                    "node_id": node_id,
                    "terminal_id": self.terminal_by_edge_endpoint[(edge_id, node_id)],
                    "port_name": port_name,
                }
                for (edge_id, node_id), port_name in sorted(
                    self.by_edge_endpoint.items()
                )
            ],
            "anomaly_records": [dict(record) for record in self.anomaly_records],
            **dict(self.metadata),
        }


def _dedupe(points: Iterable[Point], *, collapse_collinear: bool = False) -> tuple[Point, ...]:
    result: list[Point] = []
    for point in points:
        if result and point == result[-1]:
            continue
        if collapse_collinear and len(result) >= 2:
            before, previous = result[-2], result[-1]
            if before.x == previous.x == point.x or before.y == previous.y == point.y:
                result[-1] = point
                continue
        result.append(point)
    return tuple(result)


def _anchor_index(layout: LayoutResult) -> dict[str, BoundaryPortAnchor]:
    return {
        anchor.port_id: anchor
        for room_id in sorted(layout.room_frames)
        for anchor in layout.room_frames[room_id].port_anchors
    }


@dataclass(frozen=True)
class _EndpointVariant:
    full_prefix: tuple[Point, ...]
    render_prefix: tuple[Point, ...]
    anchor: Point
    atomic: bool
    center: Point | None = None
    port_name: str | None = None
    ambiguity_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _CandidateRoomRouteConstraint:
    """Renderer-compatible hard room constraint for one external candidate."""

    internal_room_id: str | None = None
    authorized_port_ids: tuple[str, ...] = ()
    forbidden_room_ids: tuple[str, ...] = ()


def _candidate_room_route_constraint_violations(
    edge: FeederLayoutEdge,
    points: tuple[Point, ...],
    room_frames: Mapping[str, object],
    anchors: Mapping[str, BoundaryPortAnchor],
) -> tuple[dict[str, object], ...]:
    """Apply the renderer's exact room checks to a full candidate route.

    The lazy import avoids adding renderer initialization to this module's
    import graph.  ``points`` intentionally retains the station prefix that
    may be omitted from ``render_points`` for boundary-preview rendering.
    """

    if not room_frames:
        return ()

    from .render_svg import _route_constraint_violations

    authorized_port_ids = tuple(
        port_id
        for port_id in (edge.source_port_id, edge.target_port_id)
        if port_id is not None
    )
    authorized_room_ids = {
        anchors[port_id].room_id
        for port_id in authorized_port_ids
        if port_id in anchors
    }
    constraint = _CandidateRoomRouteConstraint(
        authorized_port_ids=authorized_port_ids,
        forbidden_room_ids=tuple(sorted(set(room_frames) - authorized_room_ids)),
    )
    return _route_constraint_violations(
        edge,
        points,
        constraint,
        room_frames,
    )


def _footprint_visual_ports(
    node_id: str,
    node_footprints: Mapping[str, object] | None,
) -> tuple[tuple[str, tuple[float, float]], ...]:
    footprint = (node_footprints or {}).get(node_id)
    values = footprint.get("visual_ports") if isinstance(footprint, Mapping) else None
    if not isinstance(values, Mapping):
        return ()
    ports: list[tuple[str, tuple[float, float]]] = []
    seen: set[tuple[float, float]] = set()
    for raw_name, raw_point in sorted(values.items(), key=lambda item: str(item[0])):
        try:
            if isinstance(raw_point, Point):
                point = (float(raw_point.x), float(raw_point.y))
            else:
                point = (float(raw_point[0]), float(raw_point[1]))  # type: ignore[index]
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if point in seen:
            continue
        seen.add(point)
        ports.append((str(raw_name), point))
    return tuple(ports)


def _edge_terminal_ids(edge: DiagramEdge, node_id: str) -> tuple[str, ...]:
    if node_id == edge.source:
        key = "source_terminal_ids"
    elif node_id == edge.target:
        key = "target_terminal_ids"
    else:
        return ()
    values = edge.attributes.get(key, ())
    if isinstance(values, str):
        values = (values,)
    try:
        return tuple(sorted({str(value) for value in values if str(value)}))
    except TypeError:
        return ()


def build_atomic_terminal_port_binding_plan(
    display_edges: Iterable[DiagramEdge],
    graph: FeederLayoutGraph,
    placed_layout: LayoutResult,
    *,
    node_footprints: Mapping[str, object] | None = None,
) -> AtomicTerminalPortBindingPlan:
    """Bind two proven terminals to two distinct rendered ports.

    The binding is intentionally limited to uncontracted atomic nodes with
    exactly two retained incident display edges, one unique terminal per edge,
    two distinct terminals, and exactly two distinct visual ports.  Everything
    else remains unbound for explicit anomaly handling; no terminal or edge is
    fabricated.
    """

    edges_by_id = {edge.edge_id: edge for edge in display_edges}
    incident: dict[str, list[FeederLayoutEdge]] = {}
    for layout_edge in graph.edges:
        for node_id in (layout_edge.source, layout_edge.target):
            if node_id not in graph.member_to_macro:
                incident.setdefault(node_id, []).append(layout_edge)

    bindings: dict[tuple[str, str], str] = {}
    terminal_lineage: dict[tuple[str, str], str] = {}
    anomaly_records: list[dict[str, object]] = []
    eligible_node_count = 0
    for node_id, layout_edges in sorted(incident.items()):
        ports = _footprint_visual_ports(node_id, node_footprints)
        if len(ports) != 2:
            continue
        lineage_pairs: list[tuple[str, str]] = []
        for layout_edge in sorted(layout_edges, key=lambda item: item.display_edge_id):
            display_edge = edges_by_id.get(layout_edge.display_edge_id)
            if display_edge is None:
                continue
            terminal_ids = _edge_terminal_ids(display_edge, node_id)
            if len(terminal_ids) == 1:
                lineage_pairs.append((display_edge.edge_id, terminal_ids[0]))
        unique_terminal_ids = tuple(
            sorted({terminal_id for _, terminal_id in lineage_pairs})
        )
        if len(layout_edges) == 1 and len(unique_terminal_ids) == 1:
            anomaly_records.append(
                {
                    "node_id": node_id,
                    "reason_code": "ONE_MODEL_TERMINAL_ONE_DISPLAY_EDGE",
                    "terminal_ids": list(unique_terminal_ids),
                    "display_edge_ids": sorted(
                        layout_edge.display_edge_id for layout_edge in layout_edges
                    ),
                    "action": "retain_existing_edge_without_fabrication",
                }
            )
            continue
        if len(layout_edges) != 2:
            continue
        center = placed_layout.positions.get(node_id)
        if center is None:
            continue
        records: list[tuple[str, str, Point]] = []
        for layout_edge in sorted(layout_edges, key=lambda item: item.display_edge_id):
            display_edge = edges_by_id.get(layout_edge.display_edge_id)
            if display_edge is None:
                records = []
                break
            terminal_ids = _edge_terminal_ids(display_edge, node_id)
            other_node_id = (
                display_edge.target
                if display_edge.source == node_id
                else display_edge.source
            )
            other = placed_layout.positions.get(other_node_id)
            if len(terminal_ids) != 1 or other is None:
                records = []
                break
            records.append((display_edge.edge_id, terminal_ids[0], other))
        if len(records) != 2 or len({record[1] for record in records}) != 2:
            continue

        stable_records = tuple(sorted(records, key=lambda item: (item[1], item[0])))
        ranked: list[tuple[tuple[object, ...], tuple[tuple[str, tuple[float, float]], ...]]] = []
        for assignment in permutations(ports):
            distance = sum(
                (center.x + offset[0] - other.x) ** 2
                + (center.y + offset[1] - other.y) ** 2
                for (_, _, other), (_, offset) in zip(stable_records, assignment)
            )
            ranked.append(
                (
                    (distance, tuple(port_name for port_name, _ in assignment)),
                    assignment,
                )
            )
        assignment = min(ranked, key=lambda item: item[0])[1]
        for (edge_id, terminal_id, _), (port_name, _) in zip(
            stable_records,
            assignment,
        ):
            key = (edge_id, node_id)
            bindings[key] = port_name
            terminal_lineage[key] = terminal_id
        eligible_node_count += 1

    return AtomicTerminalPortBindingPlan(
        by_edge_endpoint=bindings,
        terminal_by_edge_endpoint=terminal_lineage,
        anomaly_records=tuple(anomaly_records),
        metadata={
            "algorithm": "two_terminal_two_port_bijection_v1",
            "bound_two_terminal_node_count": eligible_node_count,
            "binding_count": len(bindings),
            "single_terminal_anomaly_count": len(anomaly_records),
        },
    )


def audit_atomic_terminal_port_routes(
    graph: FeederLayoutGraph,
    placed_layout: LayoutResult,
    node_footprints: Mapping[str, object] | None,
    binding_plan: AtomicTerminalPortBindingPlan,
    route_plan: FeederExternalRoutePlan,
) -> dict[str, object]:
    """Independently verify terminal-port uniqueness and route attachment."""

    layout_edges = {edge.display_edge_id: edge for edge in graph.edges}
    issues: list[dict[str, object]] = []
    bindings_by_node: dict[str, list[tuple[str, str, str]]] = {}
    for (edge_id, node_id), port_name in sorted(
        binding_plan.by_edge_endpoint.items()
    ):
        terminal_id = binding_plan.terminal_by_edge_endpoint[(edge_id, node_id)]
        bindings_by_node.setdefault(node_id, []).append(
            (edge_id, terminal_id, port_name)
        )
        layout_edge = layout_edges.get(edge_id)
        route = route_plan.by_edge_id.get(edge_id)
        center = placed_layout.positions.get(node_id)
        port_offsets = dict(_footprint_visual_ports(node_id, node_footprints))
        offset = port_offsets.get(port_name)
        if layout_edge is None or route is None or center is None or offset is None:
            issues.append(
                {
                    "reason_code": "BOUND_TERMINAL_ROUTE_CONTEXT_MISSING",
                    "edge_id": edge_id,
                    "node_id": node_id,
                    "terminal_id": terminal_id,
                    "port_name": port_name,
                }
            )
            continue
        expected = Point(center.x + offset[0], center.y + offset[1])
        if layout_edge.source == node_id:
            actual = route.points[0]
            recorded_port_name = route.source_atomic_port_name
        elif layout_edge.target == node_id:
            actual = route.points[-1]
            recorded_port_name = route.target_atomic_port_name
        else:
            issues.append(
                {
                    "reason_code": "BOUND_NODE_NOT_ROUTE_ENDPOINT",
                    "edge_id": edge_id,
                    "node_id": node_id,
                    "terminal_id": terminal_id,
                    "port_name": port_name,
                }
            )
            continue
        if actual != expected or recorded_port_name != port_name:
            issues.append(
                {
                    "reason_code": "BOUND_ROUTE_MISSES_VISUAL_PORT",
                    "edge_id": edge_id,
                    "node_id": node_id,
                    "terminal_id": terminal_id,
                    "port_name": port_name,
                    "expected": [expected.x, expected.y],
                    "actual": [actual.x, actual.y],
                }
            )

    for node_id, records in sorted(bindings_by_node.items()):
        terminal_ids = {terminal_id for _, terminal_id, _ in records}
        port_names = {port_name for _, _, port_name in records}
        if len(terminal_ids) > len(port_names):
            issues.append(
                {
                    "reason_code": "TERMINAL_PORT_REUSE",
                    "node_id": node_id,
                    "terminal_ids": sorted(terminal_ids),
                    "port_names": sorted(port_names),
                    "display_edge_ids": sorted(edge_id for edge_id, _, _ in records),
                }
            )

    stable_issues = tuple(
        sorted(
            issues,
            key=lambda issue: (
                str(issue.get("reason_code", "")),
                str(issue.get("node_id", "")),
                str(issue.get("edge_id", "")),
            ),
        )
    )
    return {
        "status": "passed" if not stable_issues else "failed",
        "issue_count": len(stable_issues),
        "checked_binding_count": len(binding_plan.by_edge_endpoint),
        "single_terminal_anomaly_count": len(binding_plan.anomaly_records),
        "issues": stable_issues,
    }


def _endpoint_variants(
    node_id: str,
    port_id: str | None,
    layout: LayoutResult,
    anchors: Mapping[str, BoundaryPortAnchor],
    node_footprints: Mapping[str, object] | None,
    atomic_port_name: str | None = None,
) -> tuple[_EndpointVariant, ...]:
    if port_id is not None:
        if atomic_port_name is not None:
            raise ValueError("a macro endpoint cannot use an atomic port binding")
        anchor = anchors.get(port_id)
        if anchor is None:
            raise ValueError(f"boundary port {port_id!r} has no placed anchor")
        elbow = (
            Point(anchor.frame_point.x, anchor.inner_point.y)
            if anchor.side in {"top", "bottom"}
            else Point(anchor.inner_point.x, anchor.frame_point.y)
        )
        full_prefix = _dedupe((
            anchor.inner_point,
            elbow,
            anchor.frame_point,
            anchor.outer_point,
        ))
        render_prefix = (
            full_prefix
            if anchor.preview_kind == "direct_bus_continuation"
            else (anchor.outer_point,)
        )
        return (
            _EndpointVariant(
                full_prefix,
                render_prefix,
                anchor.outer_point,
                False,
                port_name=port_id,
            ),
        )
    center = layout.positions.get(node_id)
    if center is None:
        raise ValueError(f"atomic endpoint {node_id!r} has no placed position")
    ports = _footprint_visual_ports(node_id, node_footprints)
    if atomic_port_name is not None:
        ports = tuple(port for port in ports if port[0] == atomic_port_name)
        if not ports:
            raise ValueError(
                f"atomic endpoint {node_id!r} lacks bound visual port "
                f"{atomic_port_name!r}"
            )
    if not ports:
        raise ValueError(
            f"atomic endpoint {node_id!r} lacks declared visual ports"
        )
    variants: list[_EndpointVariant] = []
    for name, offset in ports:
        port_point = Point(center.x + offset[0], center.y + offset[1])
        prefix = (port_point,)
        route_anchor = port_point
        if atomic_port_name is not None and (offset[0] or offset[1]):
            if abs(offset[0]) >= abs(offset[1]):
                direction = -1.0 if offset[0] < 0.0 else 1.0
                escape = Point(
                    port_point.x + direction * _BOUND_ATOMIC_PORT_ESCAPE,
                    port_point.y,
                )
            else:
                direction = -1.0 if offset[1] < 0.0 else 1.0
                escape = Point(
                    port_point.x,
                    port_point.y + direction * _BOUND_ATOMIC_PORT_ESCAPE,
                )
            prefix = (port_point, escape)
            route_anchor = escape
        variants.append(
            _EndpointVariant(
                prefix,
                prefix,
                route_anchor,
                True,
                center=center,
                port_name=name,
            )
        )
    return tuple(variants)


def _candidate_respects_terminal_direction(
    points: tuple[Point, ...],
    endpoint: _EndpointVariant,
    *,
    source: bool,
) -> bool:
    if (
        not endpoint.atomic
        or endpoint.center is None
        or len(points) < 2
    ):
        return True
    if len(endpoint.full_prefix) > 1:
        if len(points) < 3:
            return True
        port = endpoint.full_prefix[0]
        escape = endpoint.full_prefix[-1]
        outward_x = escape.x - port.x
        outward_y = escape.y - port.y
        continuation = points[2] if source else points[-3]
        direction_x = continuation.x - escape.x
        direction_y = continuation.y - escape.y
        return outward_x * direction_x + outward_y * direction_y >= -1e-9
    offset_x = endpoint.anchor.x - endpoint.center.x
    offset_y = endpoint.anchor.y - endpoint.center.y
    if abs(offset_x) <= 1e-9 and abs(offset_y) <= 1e-9:
        return True
    if source:
        first, second = points[0], points[1]
        direction_x = second.x - first.x
        direction_y = second.y - first.y
    else:
        first, second = points[-1], points[-2]
        direction_x = second.x - first.x
        direction_y = second.y - first.y
    return offset_x * direction_x + offset_y * direction_y >= -1e-9


def _room_boundary_outward_violation(
    edge: FeederLayoutEdge,
    points: tuple[Point, ...],
    anchors: Mapping[str, BoundaryPortAnchor],
) -> int:
    """Prefer the standard-SVG habit of leaving each room normal to its side."""

    if edge.relation_role != "room_boundary" or len(points) < 2:
        return 0

    def violates(port_id: str | None, *, source: bool) -> bool:
        if not port_id:
            return False
        anchor = anchors.get(port_id)
        if anchor is None:
            return False
        origin, outward = (
            (points[0], points[1]) if source else (points[-1], points[-2])
        )
        dx = outward.x - origin.x
        dy = outward.y - origin.y
        epsilon = 1e-6
        if anchor.side == "top":
            return abs(dx) > epsilon or dy > epsilon
        if anchor.side == "bottom":
            return abs(dx) > epsilon or dy < -epsilon
        if anchor.side == "left":
            return abs(dy) > epsilon or dx > epsilon
        if anchor.side == "right":
            return abs(dy) > epsilon or dx < -epsilon
        return False

    return int(violates(edge.source_port_id, source=True)) + int(
        violates(edge.target_port_id, source=False)
    )


def _endpoint_reference(variants: tuple[_EndpointVariant, ...]) -> Point:
    """Return the common glyph center, or the sole boundary anchor."""

    for variant in variants:
        if variant.center is not None:
            return variant.center
    return variants[0].anchor


def _preferred_endpoint_variant(
    variants: tuple[_EndpointVariant, ...],
    *,
    toward: Point,
) -> _EndpointVariant:
    """Select the outward-facing port before considering expensive fallbacks."""

    if len(variants) == 1:
        return variants[0]

    def score(variant: _EndpointVariant) -> tuple[float, float, str]:
        center = variant.center or variant.anchor
        offset_x = variant.anchor.x - center.x
        offset_y = variant.anchor.y - center.y
        toward_x = toward.x - center.x
        toward_y = toward.y - center.y
        # If displacement is perpendicular to the available terminal axis,
        # keep one stable port instead of multiplying equivalent candidates.
        outward = offset_x * toward_x + offset_y * toward_y
        travel = abs(offset_x) + abs(offset_y)
        return (outward, travel, str(variant.port_name or ""))

    return max(variants, key=score)


def _segment_hits_box(first: Point, second: Point, box: Box) -> bool:
    epsilon = 1e-6
    if abs(first.y - second.y) <= epsilon:
        low, high = sorted((first.x, second.x))
        return box[1] - epsilon <= first.y <= box[3] + epsilon and max(
            low, box[0]
        ) < min(high, box[2]) - epsilon
    if abs(first.x - second.x) <= epsilon:
        low, high = sorted((first.y, second.y))
        return box[0] - epsilon <= first.x <= box[2] + epsilon and max(
            low, box[1]
        ) < min(high, box[3]) - epsilon
    return True


class _ObstacleGrid:
    """Exact obstacle candidate lookup; final geometry tests remain unchanged."""

    def __init__(
        self,
        obstacles: Mapping[str, Box],
        *,
        padding: float,
        cell_size: float,
    ) -> None:
        self._cell_size = max(1.0, float(cell_size))
        cells: dict[tuple[int, int], set[str]] = {}
        for node_id, box in obstacles.items():
            left = floor((box[0] - padding) / self._cell_size)
            top = floor((box[1] - padding) / self._cell_size)
            right = floor((box[2] + padding) / self._cell_size)
            bottom = floor((box[3] + padding) / self._cell_size)
            for column in range(left, right + 1):
                for row in range(top, bottom + 1):
                    cells.setdefault((column, row), set()).add(node_id)
        self._cells = {
            key: tuple(sorted(node_ids)) for key, node_ids in cells.items()
        }

    def query(self, points: tuple[Point, ...]) -> tuple[str, ...]:
        box = _route_box(points)
        left = floor(box[0] / self._cell_size)
        top = floor(box[1] / self._cell_size)
        right = floor(box[2] / self._cell_size)
        bottom = floor(box[3] / self._cell_size)
        node_ids: set[str] = set()
        for column in range(left, right + 1):
            for row in range(top, bottom + 1):
                node_ids.update(self._cells.get((column, row), ()))
        return tuple(sorted(node_ids))


def _hard_obstacles(
    graph: FeederLayoutGraph,
    macro_layout: FeederMacroLayoutResult,
    placed_layout: LayoutResult,
) -> dict[str, Box]:
    result = {
        macro.node_id: placed_layout.room_frames[macro.room_id].box
        for macro in graph.room_macros
        if macro.room_id in placed_layout.room_frames
    }
    result.update(
        {
            node.node_id: macro_layout.placements[node.node_id].envelope
            for node in graph.atomic_nodes
        }
    )
    return result


def _candidate_hits(
    points: tuple[Point, ...],
    obstacles: Mapping[str, Box],
    edge: FeederLayoutEdge,
    source_atomic: bool,
    target_atomic: bool,
    obstacle_grid: _ObstacleGrid | None = None,
) -> tuple[str, ...]:
    segments = tuple(zip(points, points[1:]))
    hits: list[str] = []
    obstacle_ids = (
        obstacle_grid.query(points)
        if obstacle_grid is not None
        else tuple(sorted(obstacles))
    )
    for node_id in obstacle_ids:
        box = obstacles[node_id]
        for index, (first, second) in enumerate(segments):
            if node_id == edge.source and source_atomic and index == 0:
                continue
            if node_id == edge.target and target_atomic and index == len(segments) - 1:
                continue
            if _segment_hits_box(first, second, box):
                hits.append(node_id)
                break
    return tuple(hits)


def _route_box(points: tuple[Point, ...]) -> Box:
    return (
        min(point.x for point in points),
        min(point.y for point in points),
        max(point.x for point in points),
        max(point.y for point in points),
    )


def _box_union(boxes: Iterable[Box]) -> Box:
    stable = tuple(boxes)
    return (
        min(box[0] for box in stable),
        min(box[1] for box in stable),
        max(box[2] for box in stable),
        max(box[3] for box in stable),
    )


def _translate_box(box: Box, dx: float, dy: float) -> Box:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _translate_points(points: tuple[Point, ...], dx: float, dy: float) -> tuple[Point, ...]:
    return tuple(Point(point.x + dx, point.y + dy) for point in points)


def _route_length(points: tuple[Point, ...]) -> float:
    return sum(
        abs(second.x - first.x) + abs(second.y - first.y)
        for first, second in zip(points, points[1:])
    )


def _bend_count(points: tuple[Point, ...]) -> int:
    directions = [
        "h" if first.y == second.y else "v"
        for first, second in zip(points, points[1:])
    ]
    return sum(first != second for first, second in zip(directions, directions[1:]))


def _backtrack(points: tuple[Point, ...]) -> float:
    direction = 1.0 if points[-1].x >= points[0].x else -1.0
    return sum(
        abs(second.x - first.x)
        for first, second in zip(points, points[1:])
        if (second.x - first.x) * direction < 0.0
    )


def _crossings(points: tuple[Point, ...], selected: Iterable[tuple[Point, ...]]) -> int:
    count = 0
    for first, second in zip(points, points[1:]):
        for route in selected:
            for other_first, other_second in zip(route, route[1:]):
                horizontal = first.y == second.y
                other_horizontal = other_first.y == other_second.y
                if horizontal == other_horizontal:
                    continue
                h = (first, second) if horizontal else (other_first, other_second)
                v = (other_first, other_second) if horizontal else (first, second)
                left, right = sorted((h[0].x, h[1].x))
                top, bottom = sorted((v[0].y, v[1].y))
                if left < v[0].x < right and top < h[0].y < bottom:
                    count += 1
    return count


def _same_point(left: Point, right: Point, *, epsilon: float = 1e-9) -> bool:
    return abs(left.x - right.x) <= epsilon and abs(left.y - right.y) <= epsilon


def _segment_collinear_overlap(
    first: Point,
    second: Point,
    other_first: Point,
    other_second: Point,
) -> tuple[Point, Point, float] | None:
    horizontal = first.y == second.y
    if horizontal != (other_first.y == other_second.y):
        return None
    if horizontal:
        if first.y != other_first.y:
            return None
        low, high = sorted((first.x, second.x))
        other_low, other_high = sorted((other_first.x, other_second.x))
        overlap_low = max(low, other_low)
        overlap_high = min(high, other_high)
        if overlap_high - overlap_low <= 1e-9:
            return None
        return (
            Point(overlap_low, first.y),
            Point(overlap_high, first.y),
            overlap_high - overlap_low,
        )
    if first.x != other_first.x:
        return None
    low, high = sorted((first.y, second.y))
    other_low, other_high = sorted((other_first.y, other_second.y))
    overlap_low = max(low, other_low)
    overlap_high = min(high, other_high)
    if overlap_high - overlap_low <= 1e-9:
        return None
    return (
        Point(first.x, overlap_low),
        Point(first.x, overlap_high),
        overlap_high - overlap_low,
    )


def _edge_route_endpoints(
    edge: FeederLayoutEdge,
    points: tuple[Point, ...],
) -> tuple[tuple[str, str, Point, int], ...]:
    return (
        ("source", edge.source, points[0], 0),
        ("target", edge.target, points[-1], len(points) - 1),
    )


def _shared_endpoint_contact_is_authorized(
    edge: FeederLayoutEdge,
    points: tuple[Point, ...],
    other_edge: FeederLayoutEdge,
    other_points: tuple[Point, ...],
    contact: Point,
    endpoint_keys: Mapping[str, tuple[str, ...]] | None = None,
) -> bool:
    return any(
        _endpoint_key(edge, side, endpoint_keys)
        == _endpoint_key(other_edge, other_side, endpoint_keys)
        and _same_point(point, contact)
        and _same_point(other_point, contact)
        for side, node_id, point, _ in _edge_route_endpoints(edge, points)
        for other_side, other_node_id, other_point, _ in _edge_route_endpoints(
            other_edge,
            other_points,
        )
    )


def _endpoint_key(
    edge: FeederLayoutEdge,
    side: str,
    endpoint_keys: Mapping[str, tuple[str, ...]] | None,
) -> tuple[str, ...]:
    port_id = edge.source_port_id if side == "source" else edge.target_port_id
    node_id = edge.source if side == "source" else edge.target
    if port_id is None:
        return ("atomic", node_id)
    return (endpoint_keys or {}).get(port_id, ("port", port_id))


def _outward_egress_point(point: Point, anchor: BoundaryPortAnchor | None, distance: float) -> Point:
    if anchor is None:
        return point
    dx = anchor.outer_point.x - anchor.frame_point.x
    dy = anchor.outer_point.y - anchor.frame_point.y
    length = abs(dx) + abs(dy)
    if length == 0:
        return point
    return Point(point.x + distance * dx / length, point.y + distance * dy / length)


def _straight_endpoint_segments(points: tuple[Point, ...], side: str) -> set[int]:
    """Indices in the uninterrupted forward straight run from an endpoint."""
    indices = range(len(points) - 1)
    if side == "target":
        indices = reversed(range(len(points) - 1))
    result: set[int] = set()
    direction = None
    for index in indices:
        first, second = points[index:index + 2]
        dx, dy = second.x - first.x, second.y - first.y
        if side == "target":
            dx, dy = -dx, -dy
        if dx == dy == 0:
            continue
        if dx != 0 and dy != 0:
            break
        current = (0 if dx == 0 else (1 if dx > 0 else -1),
                   0 if dy == 0 else (1 if dy > 0 else -1))
        if direction is not None and current != direction:
            break
        direction = current
        result.add(index)
    return result


def _shared_endpoint_overlap_is_authorized(
    edge: FeederLayoutEdge,
    points: tuple[Point, ...],
    segment_index: int,
    other_edge: FeederLayoutEdge,
    other_points: tuple[Point, ...],
    other_segment_index: int,
    overlap_start: Point,
    overlap_end: Point,
    endpoint_keys: Mapping[str, tuple[str, ...]] | None = None,
) -> bool:
    for side, _, endpoint, _ in _edge_route_endpoints(edge, points):
        if segment_index not in _straight_endpoint_segments(points, side):
            continue
        for (
            other_side,
            _,
            other_endpoint,
            _,
        ) in _edge_route_endpoints(other_edge, other_points):
            if (_endpoint_key(edge, side, endpoint_keys)
                    != _endpoint_key(other_edge, other_side, endpoint_keys)
                    or not _same_point(endpoint, other_endpoint)):
                continue
            if other_segment_index in _straight_endpoint_segments(other_points, other_side):
                return True
    return False


def _point_on_segment_interior(point: Point, first: Point, second: Point) -> bool:
    if first.y == second.y:
        low, high = sorted((first.x, second.x))
        return abs(point.y - first.y) <= 1e-9 and low + 1e-9 < point.x < high - 1e-9
    if first.x == second.x:
        low, high = sorted((first.y, second.y))
        return abs(point.x - first.x) <= 1e-9 and low + 1e-9 < point.y < high - 1e-9
    return False


def _point_on_segment(point: Point, first: Point, second: Point) -> bool:
    if first.y == second.y:
        low, high = sorted((first.x, second.x))
        return abs(point.y - first.y) <= 1e-9 and low - 1e-9 <= point.x <= high + 1e-9
    if first.x == second.x:
        low, high = sorted((first.y, second.y))
        return abs(point.x - first.x) <= 1e-9 and low - 1e-9 <= point.y <= high + 1e-9
    return False


def _foreign_boundary_port_hits(
    points: tuple[Point, ...],
    boundary_ports: Mapping[str, tuple[Point, str, str]],
    allowed_port_ids: frozenset[str],
    *,
    component_root_id: str,
    allowed_internal_node_ids: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Return foreign room ports touched by a rendered route.

    A route may start or finish at its own authorized port, but it must not run
    through another edge's port.  Otherwise the SVG visually creates an
    unmodelled T-junction even before the other edge is routed.
    """

    hits: set[str] = set()
    for port_id, (point, port_component_root_id, internal_node_id) in boundary_ports.items():
        if port_id in allowed_port_ids:
            continue
        if port_component_root_id != component_root_id:
            continue
        if internal_node_id in allowed_internal_node_ids:
            continue
        if any(
            _point_on_segment(point, first, second)
            for first, second in zip(points, points[1:])
        ):
            hits.add(port_id)
    return tuple(sorted(hits))


def _segments_are_orthogonal(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
) -> bool:
    first_horizontal = first_start.y == first_end.y
    first_vertical = first_start.x == first_end.x
    second_horizontal = second_start.y == second_end.y
    second_vertical = second_start.x == second_end.x
    return (first_horizontal and second_vertical) or (
        first_vertical and second_horizontal
    )


def _route_interaction_violations(
    edge: FeederLayoutEdge,
    points: tuple[Point, ...],
    selected: Iterable[tuple[str, FeederLayoutEdge, tuple[Point, ...]]],
    *,
    component_root_id: str,
    endpoint_keys: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    unauthorized_overlaps: list[dict[str, object]] = []
    false_junctions: dict[
        tuple[str, str, str, float, float],
        dict[str, object],
    ] = {}
    for other_component_root_id, other_edge, other_points in selected:
        if other_component_root_id != component_root_id:
            continue
        for segment_index, (first, second) in enumerate(
            zip(points, points[1:])
        ):
            for other_segment_index, (other_first, other_second) in enumerate(
                zip(other_points, other_points[1:])
            ):
                overlap = _segment_collinear_overlap(
                    first,
                    second,
                    other_first,
                    other_second,
                )
                if overlap is None:
                    continue
                overlap_start, overlap_end, overlap_length = overlap
                if _shared_endpoint_overlap_is_authorized(
                    edge,
                    points,
                    segment_index,
                    other_edge,
                    other_points,
                    other_segment_index,
                    overlap_start,
                    overlap_end,
                    endpoint_keys,
                ):
                    continue
                unauthorized_overlaps.append(
                    {
                        "candidate_edge_id": edge.display_edge_id,
                        "selected_edge_id": other_edge.display_edge_id,
                        "candidate_segment_index": segment_index,
                        "selected_segment_index": other_segment_index,
                        "overlap_start": [overlap_start.x, overlap_start.y],
                        "overlap_end": [overlap_end.x, overlap_end.y],
                        "overlap_length": overlap_length,
                    }
                )

        endpoint_checks = (
            (edge, points, other_edge, other_points),
            (other_edge, other_points, edge, points),
        )
        for endpoint_edge, endpoint_points, interior_edge, interior_points in endpoint_checks:
            for side, node_id, endpoint, endpoint_index in _edge_route_endpoints(
                endpoint_edge,
                endpoint_points,
            ):
                endpoint_neighbor = endpoint_points[
                    1 if endpoint_index == 0 else -2
                ]
                for segment_index, (first, second) in enumerate(
                    zip(interior_points, interior_points[1:])
                ):
                    if not _point_on_segment_interior(endpoint, first, second):
                        continue
                    if not _segments_are_orthogonal(
                        endpoint,
                        endpoint_neighbor,
                        first,
                        second,
                    ):
                        continue
                    if _shared_endpoint_contact_is_authorized(
                        endpoint_edge,
                        endpoint_points,
                        interior_edge,
                        interior_points,
                        endpoint,
                        endpoint_keys,
                    ):
                        continue
                    key = (
                        endpoint_edge.display_edge_id,
                        node_id,
                        interior_edge.display_edge_id,
                        endpoint.x,
                        endpoint.y,
                    )
                    false_junctions.setdefault(
                        key,
                        {
                            "candidate_edge_id": edge.display_edge_id,
                            "selected_edge_id": other_edge.display_edge_id,
                            "endpoint_edge_id": endpoint_edge.display_edge_id,
                            "endpoint_side": side,
                            "endpoint_node_id": node_id,
                            "interior_edge_id": interior_edge.display_edge_id,
                            "interior_segment_index": segment_index,
                            "point": [endpoint.x, endpoint.y],
                        },
                    )
    return unauthorized_overlaps, [false_junctions[key] for key in sorted(false_junctions)]


def _collinear_overlap(
    points: tuple[Point, ...],
    selected: Iterable[tuple[Point, ...]],
) -> tuple[int, float]:
    pair_count = 0
    total_length = 0.0
    for first, second in zip(points, points[1:]):
        horizontal = first.y == second.y
        for route in selected:
            for other_first, other_second in zip(route, route[1:]):
                if horizontal != (other_first.y == other_second.y):
                    continue
                if horizontal:
                    if first.y != other_first.y:
                        continue
                    low, high = sorted((first.x, second.x))
                    other_low, other_high = sorted((other_first.x, other_second.x))
                else:
                    if first.x != other_first.x:
                        continue
                    low, high = sorted((first.y, second.y))
                    other_low, other_high = sorted((other_first.y, other_second.y))
                overlap = min(high, other_high) - max(low, other_low)
                if overlap <= 1e-9:
                    continue
                pair_count += 1
                total_length += overlap
    return pair_count, total_length


def _parallel_proximity_conflict(
    points: tuple[Point, ...],
    selected: Iterable[tuple[Point, ...]],
    minimum_gap: float,
) -> tuple[int, float]:
    """Measure distinct parallel route spans that are closer than one track gap."""

    if minimum_gap <= 0.0:
        return 0, 0.0
    pair_count = 0
    total_overlap_length = 0.0
    for first, second in zip(points, points[1:]):
        horizontal = first.y == second.y
        for route in selected:
            for other_first, other_second in zip(route, route[1:]):
                if horizontal != (other_first.y == other_second.y):
                    continue
                if horizontal:
                    gap = abs(first.y - other_first.y)
                    low, high = sorted((first.x, second.x))
                    other_low, other_high = sorted(
                        (other_first.x, other_second.x)
                    )
                else:
                    gap = abs(first.x - other_first.x)
                    low, high = sorted((first.y, second.y))
                    other_low, other_high = sorted(
                        (other_first.y, other_second.y)
                    )
                if gap <= 1e-9 or gap + 1e-9 >= minimum_gap:
                    continue
                overlap = min(high, other_high) - max(low, other_low)
                if overlap <= 1e-9:
                    continue
                pair_count += 1
                total_overlap_length += overlap
    return pair_count, total_overlap_length


def _clearance_violation(
    points: tuple[Point, ...],
    obstacles: Mapping[str, Box],
    excluded: frozenset[str],
    clearance: float,
    obstacle_grid: _ObstacleGrid | None = None,
) -> float:
    total = 0.0
    obstacle_ids = (
        obstacle_grid.query(points)
        if obstacle_grid is not None
        else tuple(obstacles)
    )
    for node_id in obstacle_ids:
        if node_id in excluded:
            continue
        source_box = obstacles[node_id]
        box = (
            source_box[0] - clearance,
            source_box[1] - clearance,
            source_box[2] + clearance,
            source_box[3] + clearance,
        )
        for first, second in zip(points, points[1:]):
            if not _segment_hits_box(first, second, box):
                continue
            low, high = (
                sorted((first.x, second.x))
                if first.y == second.y
                else sorted((first.y, second.y))
            )
            obstacle_low, obstacle_high = (
                (box[0], box[2]) if first.y == second.y else (box[1], box[3])
            )
            total += max(0.0, min(high, obstacle_high) - max(low, obstacle_low))
    return total


def _candidate_bank(
    source: Point,
    target: Point,
    preferred_track_y: float | None,
    blocking_boxes: tuple[Box, ...],
    component_bounds: Box,
    clearance: float,
    track_gap: float,
    fallback_rounds: int,
    *,
    include_base: bool = True,
    include_channels: bool = True,
    include_dual_egress: bool = False,
    expand_obstacle_tracks: bool = False,
    occupied_vertical_tracks: tuple[float, ...] = (),
    occupied_horizontal_tracks: tuple[float, ...] = (),
) -> tuple[tuple[str, tuple[Point, ...]], ...]:
    raw: list[tuple[str, tuple[Point, ...]]] = []
    if include_base:
        if source.x == target.x or source.y == target.y:
            raw.append(("straight", (source, target)))
        raw.extend(
            (
                ("l_source_x", (source, Point(source.x, target.y), target)),
                ("l_target_x", (source, Point(target.x, source.y), target)),
            )
        )
    bounded_rounds = min(8, max(1, int(fallback_rounds)))
    horizontal_tracks: list[tuple[str, float]] = []
    if preferred_track_y is not None:
        horizontal_tracks.append(("preferred_track", preferred_track_y))
    horizontal_tracks.extend(
        (("source_track", source.y), ("target_track", target.y))
    )
    vertical_tracks: list[tuple[str, float]] = [
        ("source_column", source.x),
        ("target_column", target.x),
    ]
    obstacle_rows: list[tuple[str, float]] = []
    obstacle_columns: list[tuple[str, float]] = []
    for index, box in enumerate(blocking_boxes):
        obstacle_rows.extend(
            (
                (f"obstacle_{index}_top", box[1] - clearance),
                (f"obstacle_{index}_bottom", box[3] + clearance),
            )
        )
        obstacle_columns.extend(
            (
                (f"obstacle_{index}_left", box[0] - clearance),
                (f"obstacle_{index}_right", box[2] + clearance),
            )
        )
    ranked_obstacle_rows = tuple(
        sorted(
            obstacle_rows,
            key=lambda item: (
                min(abs(item[1] - source.y), abs(item[1] - target.y)),
                abs(item[1] - source.y) + abs(item[1] - target.y),
                item[1],
                item[0],
            ),
        )
    )
    ranked_obstacle_columns = tuple(
        sorted(
            obstacle_columns,
            key=lambda item: (
                min(abs(item[1] - source.x), abs(item[1] - target.x)),
                abs(item[1] - source.x) + abs(item[1] - target.x),
                item[1],
                item[0],
            ),
        )
    )
    # Ordinary routing keeps its small fast bank.  A later recovery stage may
    # request every relevant blocker side; that bank grows only linearly while
    # the channel and dual-egress cross-products remain capped below.
    obstacle_track_limit = None if expand_obstacle_tracks else 8
    selected_obstacle_rows = ranked_obstacle_rows[:obstacle_track_limit]
    selected_obstacle_columns = ranked_obstacle_columns[:obstacle_track_limit]
    horizontal_tracks.extend(selected_obstacle_rows)
    vertical_tracks.extend(selected_obstacle_columns)
    for level in range(1, bounded_rounds + 1):
        offset = clearance + level * track_gap
        horizontal_tracks.extend(
            (
                (f"outer_top_{level}", component_bounds[1] - offset),
                (f"outer_bottom_{level}", component_bounds[3] + offset),
            )
        )
        vertical_tracks.extend(
            (
                (f"outer_left_{level}", component_bounds[0] - offset),
                (f"outer_right_{level}", component_bounds[2] + offset),
            )
        )
    # A single H-V-H or V-H-V track cannot connect every pair of fixed terminal
    # directions through a dense component.  Add a small, deterministic bank
    # of two-track perimeter doglegs.  Both tracks lie outside the complete
    # component envelope, so this remains a finite obstacle-aware candidate
    # enumeration rather than a graph search or the retired per-edge A* path.
    perimeter_offset = clearance + track_gap
    perimeter_columns: tuple[tuple[str, float], ...] = (
        ("left", component_bounds[0] - perimeter_offset),
        ("right", component_bounds[2] + perimeter_offset),
    )
    perimeter_rows: tuple[tuple[str, float], ...] = (
        ("top", component_bounds[1] - perimeter_offset),
        ("bottom", component_bounds[3] + perimeter_offset),
    )
    left_occupied = tuple(
        value for value in occupied_vertical_tracks if value < component_bounds[0]
    )
    right_occupied = tuple(
        value for value in occupied_vertical_tracks if value > component_bounds[2]
    )
    top_occupied = tuple(
        value for value in occupied_horizontal_tracks if value < component_bounds[1]
    )
    bottom_occupied = tuple(
        value for value in occupied_horizontal_tracks if value > component_bounds[3]
    )
    adaptive_columns: list[tuple[str, float]] = []
    adaptive_rows: list[tuple[str, float]] = []
    if left_occupied:
        adaptive_columns.append(("left_adaptive", min(left_occupied) - track_gap))
    if right_occupied:
        adaptive_columns.append(("right_adaptive", max(right_occupied) + track_gap))
    if top_occupied:
        adaptive_rows.append(("top_adaptive", min(top_occupied) - track_gap))
    if bottom_occupied:
        adaptive_rows.append(("bottom_adaptive", max(bottom_occupied) + track_gap))
    perimeter_columns = tuple(dict(perimeter_columns + tuple(adaptive_columns)).items())
    perimeter_rows = tuple(dict(perimeter_rows + tuple(adaptive_rows)).items())
    if include_base:
        for column_name, x in perimeter_columns:
            for row_name, y in perimeter_rows:
                raw.extend(
                    (
                        (
                            f"perimeter_hv_{column_name}_{row_name}",
                            (
                                source,
                                Point(x, source.y),
                                Point(x, y),
                                Point(target.x, y),
                                target,
                            ),
                        ),
                        (
                            f"perimeter_vh_{row_name}_{column_name}",
                            (
                                source,
                                Point(source.x, y),
                                Point(x, y),
                                Point(x, target.y),
                                target,
                            ),
                        ),
                    )
                )
    # Also combine a bounded set of nearby obstacle-side channels.  This
    # covers local L-shaped obstacle arrangements that cannot reach the outer
    # perimeter in one segment.  Track selection is deterministic and capped;
    # no state expansion, heuristic search, or data-dependent unbounded loop is
    # introduced.
    channel_limit = 8
    candidate_columns = {
        *(x for _, x in perimeter_columns),
        *(value for _, value in selected_obstacle_columns),
    }
    candidate_rows = {
        *(y for _, y in perimeter_rows),
        *(value for _, value in selected_obstacle_rows),
    }
    channel_columns = tuple(
        sorted(
            candidate_columns,
            key=lambda value: (
                min(abs(value - source.x), abs(value - target.x)),
                abs(value - source.x) + abs(value - target.x),
                value,
            ),
        )[:channel_limit]
    )
    channel_rows = tuple(
        sorted(
            candidate_rows,
            key=lambda value: (
                min(abs(value - source.y), abs(value - target.y)),
                abs(value - source.y) + abs(value - target.y),
                value,
            ),
        )[:channel_limit]
    )
    if include_channels:
        for column_index, x in enumerate(channel_columns):
            for row_index, y in enumerate(channel_rows):
                raw.extend(
                    (
                        (
                            f"channel_hv_{column_index}_{row_index}",
                            (
                                source,
                                Point(x, source.y),
                                Point(x, y),
                                Point(target.x, y),
                                target,
                            ),
                        ),
                        (
                            f"channel_vh_{row_index}_{column_index}",
                            (
                                source,
                                Point(source.x, y),
                                Point(x, y),
                                Point(x, target.y),
                                target,
                            ),
                        ),
                    )
                )
    if include_dual_egress:
        dual_column_values = {
            *(x for _, x in perimeter_columns),
            *(value for _, value in obstacle_columns),
        }
        dual_row_values = {
            *(y for _, y in perimeter_rows),
            *(value for _, value in obstacle_rows),
        }

        def _blocking_hit_count(points: tuple[Point, ...]) -> int:
            return sum(
                any(
                    _segment_hits_box(first, second, box)
                    for first, second in zip(points, points[1:])
                )
                for box in blocking_boxes
            )

        for outer_row_name, outer_y in perimeter_rows:
            source_columns = tuple(
                sorted(
                    dual_column_values,
                    key=lambda value: (
                        _blocking_hit_count(
                            (
                                source,
                                Point(value, source.y),
                                Point(value, outer_y),
                            )
                        ),
                        abs(value - source.x),
                        value,
                    ),
                )[:8]
            )
            target_columns = tuple(
                sorted(
                    dual_column_values,
                    key=lambda value: (
                        _blocking_hit_count(
                            (
                                target,
                                Point(value, target.y),
                                Point(value, outer_y),
                            )
                        ),
                        abs(value - target.x),
                        value,
                    ),
                )[:8]
            )
            for source_column_index, source_x in enumerate(source_columns):
                for target_column_index, target_x in enumerate(target_columns):
                    raw.append(
                        (
                            "dual_egress_columns_"
                            f"{outer_row_name}_{source_column_index}_"
                            f"{target_column_index}",
                            (
                                source,
                                Point(source_x, source.y),
                                Point(source_x, outer_y),
                                Point(target_x, outer_y),
                                Point(target_x, target.y),
                                target,
                            ),
                        )
                    )
        for outer_column_name, outer_x in perimeter_columns:
            source_rows = tuple(
                sorted(
                    dual_row_values,
                    key=lambda value: (
                        _blocking_hit_count(
                            (
                                source,
                                Point(source.x, value),
                                Point(outer_x, value),
                            )
                        ),
                        abs(value - source.y),
                        value,
                    ),
                )[:8]
            )
            target_rows = tuple(
                sorted(
                    dual_row_values,
                    key=lambda value: (
                        _blocking_hit_count(
                            (
                                target,
                                Point(target.x, value),
                                Point(outer_x, value),
                            )
                        ),
                        abs(value - target.y),
                        value,
                    ),
                )[:8]
            )
            for source_row_index, source_y in enumerate(source_rows):
                for target_row_index, target_y in enumerate(target_rows):
                    raw.append(
                        (
                            "dual_egress_rows_"
                            f"{outer_column_name}_{source_row_index}_"
                            f"{target_row_index}",
                            (
                                source,
                                Point(source.x, source_y),
                                Point(outer_x, source_y),
                                Point(outer_x, target_y),
                                Point(target.x, target_y),
                                target,
                            ),
                        )
                    )
    if include_base:
        raw.extend(
            (
                label,
                (source, Point(source.x, y), Point(target.x, y), target),
            )
            for label, y in horizontal_tracks
        )
        raw.extend(
            (
                label,
                (source, Point(x, source.y), Point(x, target.y), target),
            )
            for label, x in vertical_tracks
        )
    seen: set[tuple[tuple[float, float], ...]] = set()
    result: list[tuple[str, tuple[Point, ...]]] = []
    for label, points in raw:
        compact = _dedupe(points, collapse_collinear=True)
        key = tuple((point.x, point.y) for point in compact)
        if len(compact) < 2 or key in seen:
            continue
        seen.add(key)
        result.append((label, compact))
    return tuple(result)


def _initial_straight_run(
    points: tuple[Point, ...],
) -> tuple[str, int, float] | None:
    """Return axis, direction, and length of one route's first straight run."""

    start = points[0]
    previous = start
    axis: str | None = None
    direction = 0
    length = 0.0
    for current in points[1:]:
        dx = current.x - previous.x
        dy = current.y - previous.y
        if dx == 0.0 and dy == 0.0:
            continue
        current_axis = "x" if dy == 0.0 else "y"
        current_delta = dx if current_axis == "x" else dy
        current_direction = 1 if current_delta > 0.0 else -1
        if axis is None:
            axis = current_axis
            direction = current_direction
        elif current_axis != axis or current_direction != direction:
            break
        length += abs(current_delta)
        previous = current
    if axis is None or length <= 0.0:
        return None
    return axis, direction, length


def _trim_render_prefix(
    points: tuple[Point, ...],
    distance: float,
) -> tuple[Point, ...]:
    """Trim one orthogonal polyline by a Manhattan distance from its start."""

    remaining = distance
    for index, (first, second) in enumerate(zip(points, points[1:]), start=1):
        segment_length = abs(second.x - first.x) + abs(second.y - first.y)
        if segment_length == 0.0:
            continue
        if remaining > segment_length:
            remaining -= segment_length
            continue
        fraction = remaining / segment_length
        joint = Point(
            first.x + (second.x - first.x) * fraction,
            first.y + (second.y - first.y) * fraction,
        )
        tail = (joint, *points[index:])
        return _dedupe(tail, collapse_collinear=True)
    return (points[-1],)


def _coalesce_hidden_serial_connectivity_routes(
    graph: FeederLayoutGraph,
    routes: Mapping[str, ExternalEdgeRoute],
) -> tuple[dict[str, ExternalEdgeRoute], tuple[str, ...]]:
    """Remove only the shared visible stem at hidden serial line junctions.

    The auditable route ``points`` and both display-edge identities remain
    unchanged.  Only ``render_points`` move the invisible degree-two junction
    to the point where the two independently routed line segments diverge.
    """

    repaired = dict(routes)
    atomic_by_id = {node.node_id: node for node in graph.atomic_nodes}
    incident: dict[str, list[FeederLayoutEdge]] = {}
    for edge in graph.edges:
        incident.setdefault(edge.source, []).append(edge)
        incident.setdefault(edge.target, []).append(edge)
    repaired_node_ids: list[str] = []
    for node_id in sorted(incident):
        node = atomic_by_id.get(node_id)
        node_edges = incident[node_id]
        if (
            node is None
            or node.kind != "connectivity_node"
            or len(node_edges) != 2
            or any(edge.kind != "display_ac_line_segment" for edge in node_edges)
        ):
            continue
        oriented: list[tuple[FeederLayoutEdge, tuple[Point, ...], bool]] = []
        for edge in node_edges:
            route = repaired.get(edge.display_edge_id)
            if route is None:
                break
            reversed_from_route = edge.target == node_id
            points = (
                tuple(reversed(route.render_points))
                if reversed_from_route
                else route.render_points
            )
            oriented.append((edge, points, reversed_from_route))
        if len(oriented) != 2 or oriented[0][1][0] != oriented[1][1][0]:
            continue
        first_run = _initial_straight_run(oriented[0][1])
        second_run = _initial_straight_run(oriented[1][1])
        if (
            first_run is None
            or second_run is None
            or first_run[:2] != second_run[:2]
        ):
            continue
        overlap_length = min(first_run[2], second_run[2])
        trimmed = [
            _trim_render_prefix(points, overlap_length)
            for _, points, _ in oriented
        ]
        if any(len(points) < 2 for points in trimmed):
            continue
        for (edge, _, reversed_from_route), render_points in zip(oriented, trimmed):
            route = repaired[edge.display_edge_id]
            repaired[edge.display_edge_id] = replace(
                route,
                render_points=(
                    tuple(reversed(render_points))
                    if reversed_from_route
                    else render_points
                ),
            )
        repaired_node_ids.append(node_id)
    return repaired, tuple(repaired_node_ids)


def build_feeder_external_route_plan(
    graph: FeederLayoutGraph,
    skeleton: FeederSkeletonGraph,
    macro_layout: FeederMacroLayoutResult,
    placed_layout: LayoutResult,
    *,
    node_footprints: Mapping[str, object] | None = None,
    atomic_port_bindings: Mapping[tuple[str, str], str] | None = None,
    profile: object | None = None,
) -> FeederExternalRoutePlan:
    """Choose one hard-valid deterministic orthogonal candidate per display edge."""

    if len(
        {
            graph.source_display_graph_id,
            skeleton.source_display_graph_id,
            macro_layout.source_display_graph_id,
        }
    ) != 1:
        raise ValueError("feeder route inputs do not share a display graph")
    if set(skeleton.edge_to_corridor) != {edge.edge_id for edge in graph.edges}:
        raise ValueError("feeder skeleton does not map every retained layout edge")
    anchors = _anchor_index(placed_layout)
    endpoint_keys = {
        port.port_id: boundary_port_endpoint_key(port)
        for macro in graph.room_macros
        for port in macro.ports
    }
    clearance = float(getattr(profile, "obstacle_clearance", 28.0))
    track_gap = float(getattr(profile, "route_track_gap", 16.0))
    layout_unit = float(getattr(profile, "layout_unit", 10.0))
    fallback_rounds = int(getattr(profile, "placement_fallback_rounds", 2))
    route_interaction_policy = str(
        getattr(profile, "route_interaction_policy", "hard")
    )
    if route_interaction_policy not in {
        "hard",
        "prefer_clear_audit_fallback",
    }:
        raise ValueError("invalid route_interaction_policy")
    obstacles = _hard_obstacles(graph, macro_layout, placed_layout)
    obstacle_grid = _ObstacleGrid(
        obstacles,
        padding=clearance,
        cell_size=max(128.0, clearance * 4.0),
    )
    by_edge_id: dict[str, ExternalEdgeRoute] = {}
    unresolved: list[str] = []
    failures: list[dict[str, object]] = []
    candidate_counts: dict[str, int] = {}
    selected_kinds: dict[str, str] = {}
    selected_crossing_counts: dict[str, int] = {}
    selected_overlap_counts: dict[str, int] = {}
    selected_overlap_lengths: dict[str, float] = {}
    selected_parallel_conflict_counts: dict[str, int] = {}
    selected_parallel_conflict_lengths: dict[str, float] = {}
    selected_routes: list[tuple[Point, ...]] = []
    selected_edge_routes: list[
        tuple[str, FeederLayoutEdge, tuple[Point, ...]]
    ] = []
    interaction_fallback_edge_ids: set[str] = set()
    parallel_spacing_fallback_edge_ids: set[str] = set()
    stable_atomic_port_bindings = dict(atomic_port_bindings or {})
    boundary_ports: dict[str, tuple[Point, str, str]] = {}
    for layout_edge in graph.edges:
        for node_id, port_id in (
            (layout_edge.source, layout_edge.source_port_id),
            (layout_edge.target, layout_edge.target_port_id),
        ):
            if port_id is None or port_id in boundary_ports:
                continue
            anchor = anchors.get(port_id)
            placement = macro_layout.placements.get(node_id)
            if anchor is None or placement is None:
                continue
            boundary_ports[port_id] = (
                anchor.outer_point,
                placement.component_root_id,
                anchor.internal_node_id,
            )
    for edge in sorted(graph.edges, key=lambda item: item.edge_id):
        corridor_id = str(skeleton.edge_to_corridor[edge.edge_id])
        source_atomic_port_name = (
            stable_atomic_port_bindings.get((edge.display_edge_id, edge.source))
            if edge.source_port_id is None
            else None
        )
        target_atomic_port_name = (
            stable_atomic_port_bindings.get((edge.display_edge_id, edge.target))
            if edge.target_port_id is None
            else None
        )
        try:
            source_variants = _endpoint_variants(
                edge.source,
                edge.source_port_id,
                placed_layout,
                anchors,
                node_footprints,
                source_atomic_port_name,
            )
            target_variants = _endpoint_variants(
                edge.target,
                edge.target_port_id,
                placed_layout,
                anchors,
                node_footprints,
                target_atomic_port_name,
            )
        except ValueError as exc:
            unresolved.append(edge.display_edge_id)
            failures.append({"edge_id": edge.display_edge_id, "reason": str(exc)})
            continue
        root = macro_layout.placements[edge.source].component_root_id
        bounds = macro_layout.component_bounds[root]
        feasible: list[
            tuple[
                tuple[object, ...],
                str,
                tuple[Point, ...],
                tuple[Point, ...],
                tuple[str, ...],
                str | None,
                str | None,
            ]
        ] = []
        interaction_fallback: list[tuple[int, tuple[object, ...]]] = []
        rejected_hits: set[str] = set()
        hard_interaction_rejection_counts = {
            "false_junction": 0,
            "unauthorized_collinear_overlap": 0,
        }
        hard_interaction_related_edge_ids: set[str] = set()
        candidate_rejection_counts = {
            "hard_obstacle": 0,
            "terminal_direction": 0,
            "foreign_boundary_port": 0,
            "room_route_constraint": 0,
            "false_junction": 0,
            "unauthorized_collinear_overlap": 0,
        }
        room_route_constraint_rejection_counts: dict[str, int] = {}
        foreign_boundary_port_rejection_count = 0
        foreign_boundary_port_ids: set[str] = set()
        total_candidate_count = 0
        preferred_pair = (
            _preferred_endpoint_variant(
                source_variants,
                toward=_endpoint_reference(target_variants),
            ),
            _preferred_endpoint_variant(
                target_variants,
                toward=_endpoint_reference(source_variants),
            ),
        )
        all_pairs = tuple(
            (source_endpoint, target_endpoint)
            for source_endpoint in source_variants
            for target_endpoint in target_variants
        )
        fallback_pairs = tuple(pair for pair in all_pairs if pair != preferred_pair)
        endpoint_tiers = ((preferred_pair,), fallback_pairs)
        parallel_spacing_routes = tuple(
            selected_route
            for _, selected_edge, selected_route in selected_edge_routes
            if {edge.source, edge.target}.isdisjoint(
                {selected_edge.source, selected_edge.target}
            )
        )
        component_selected_routes = tuple(
            selected_route
            for selected_root, _, selected_route in selected_edge_routes
            if selected_root == root
        )
        occupied_vertical_tracks = tuple(
            sorted(
                {
                    first.x
                    for route in component_selected_routes
                    for first, second in zip(route, route[1:])
                    if first.x == second.x
                }
            )
        )
        occupied_horizontal_tracks = tuple(
            sorted(
                {
                    first.y
                    for route in component_selected_routes
                    for first, second in zip(route, route[1:])
                    if first.y == second.y
                }
            )
        )
        room_route_check_cache: dict[
            tuple[Point, ...], tuple[dict[str, object], ...]
        ] = {}
        seen_candidate_routes: set[
            tuple[str | None, str | None, tuple[Point, ...]]
        ] = set()

        def first_room_valid_candidate(
            candidates: Iterable[tuple[object, ...]],
            *,
            require_parallel_clear: bool = False,
        ) -> tuple[object, ...] | None:
            for candidate in sorted(candidates, key=lambda item: item[0]):
                score = candidate[0]
                if require_parallel_clear and score[1] > 0:
                    continue
                points = candidate[2]
                violations = room_route_check_cache.get(points)
                if violations is None:
                    violations = _candidate_room_route_constraint_violations(
                        edge,
                        points,
                        placed_layout.room_frames,
                        anchors,
                    )
                    room_route_check_cache[points] = violations
                    if violations:
                        candidate_rejection_counts[
                            "room_route_constraint"
                        ] += 1
                        for violation in violations:
                            constraint_id = str(
                                violation.get("constraint_id", "unknown")
                            )
                            room_route_constraint_rejection_counts[
                                constraint_id
                            ] = (
                                room_route_constraint_rejection_counts.get(
                                    constraint_id, 0
                                )
                                + 1
                            )
                if not violations:
                    return candidate
            return None

        candidate_stages = (
            ("base", True, False, False, False, False),
            ("obstacle_channels", False, True, False, False, False),
            ("dual_egress_perimeter", False, False, True, False, False),
            ("all_obstacle_sides", True, False, False, False, True),
            ("outward_egress", True, True, True, True, False),
        )
        for stage_index, (
            _,
            include_base,
            include_channels,
            include_dual_egress,
            extend_egress,
            expand_obstacle_tracks,
        ) in enumerate(candidate_stages):
            for tier_index, endpoint_pairs in enumerate(endpoint_tiers):
                if not endpoint_pairs:
                    continue
                for endpoint_index, (source_endpoint, target_endpoint) in enumerate(
                    endpoint_pairs
                ):
                    source = source_endpoint.anchor
                    target = target_endpoint.anchor
                    left, right = sorted((source.x, target.x))
                    top, bottom = sorted((source.y, target.y))
                    blockers = tuple(
                        box
                        for node_id, box in sorted(obstacles.items())
                        if node_id not in {edge.source, edge.target}
                        and (
                            (box[2] >= left and box[0] <= right)
                            or (box[3] >= top and box[1] <= bottom)
                        )
                    )
                    # Only expand after all normal candidate stages fail. The
                    # existing profile bounds both egress size and bank size.
                    distances = (
                        tuple(track_gap * 2 ** level for level in range(min(4, max(0, fallback_rounds)) + 1))
                        if extend_egress else (0.0,)
                    )
                    candidates = []
                    for distance in distances:
                        start = _outward_egress_point(source, anchors.get(edge.source_port_id), distance)
                        end = _outward_egress_point(target, anchors.get(edge.target_port_id), distance)
                        if extend_egress and start == source and end == target:
                            continue
                        for kind, candidate in _candidate_bank(
                            start, end, None, blockers, bounds, clearance,
                            track_gap, fallback_rounds,
                            include_base=include_base,
                            include_channels=include_channels,
                            include_dual_egress=include_dual_egress,
                            expand_obstacle_tracks=expand_obstacle_tracks,
                            occupied_vertical_tracks=occupied_vertical_tracks,
                            occupied_horizontal_tracks=occupied_horizontal_tracks,
                        ):
                            candidates.append((
                                f"outward_egress_{distance:g}_{kind}" if extend_egress else kind,
                                _dedupe((source, *candidate, target)),
                            ))
                    total_candidate_count += len(candidates)
                    for candidate_index, (kind, variable) in enumerate(candidates):
                        hits = _candidate_hits(
                            variable,
                            obstacles,
                            edge,
                            source_endpoint.atomic,
                            target_endpoint.atomic,
                            obstacle_grid,
                        )
                        if hits:
                            rejected_hits.update(hits)
                            candidate_rejection_counts["hard_obstacle"] += 1
                            continue
                        points = _dedupe(
                            (
                                *source_endpoint.full_prefix,
                                *variable[1:],
                                *reversed(target_endpoint.full_prefix[:-1]),
                            )
                        )
                        candidate_route_key = (
                            source_endpoint.port_name,
                            target_endpoint.port_name,
                            points,
                        )
                        if candidate_route_key in seen_candidate_routes:
                            continue
                        seen_candidate_routes.add(candidate_route_key)
                        if not _candidate_respects_terminal_direction(
                            points,
                            source_endpoint,
                            source=True,
                        ) or not _candidate_respects_terminal_direction(
                            points,
                            target_endpoint,
                            source=False,
                        ):
                            candidate_rejection_counts["terminal_direction"] += 1
                            continue
                        render_points = _dedupe(
                            (
                                *source_endpoint.render_prefix,
                                *variable[1:],
                                *reversed(target_endpoint.render_prefix[:-1]),
                            )
                        )
                        foreign_port_hits = _foreign_boundary_port_hits(
                            render_points,
                            boundary_ports,
                            frozenset(
                                port_id for port_id, key in endpoint_keys.items()
                                if key in {
                                    endpoint_keys.get(edge.source_port_id),
                                    endpoint_keys.get(edge.target_port_id),
                                }
                            ),
                            component_root_id=root,
                        )
                        if foreign_port_hits:
                            foreign_boundary_port_rejection_count += 1
                            foreign_boundary_port_ids.update(foreign_port_hits)
                            candidate_rejection_counts[
                                "foreign_boundary_port"
                            ] += 1
                            continue
                        (
                            unauthorized_overlaps,
                            false_junctions,
                        ) = _route_interaction_violations(
                            edge,
                            render_points,
                            selected_edge_routes,
                            component_root_id=root,
                            endpoint_keys=endpoint_keys,
                        )
                        if unauthorized_overlaps or false_junctions:
                            if unauthorized_overlaps:
                                hard_interaction_rejection_counts[
                                    "unauthorized_collinear_overlap"
                                ] += 1
                                candidate_rejection_counts[
                                    "unauthorized_collinear_overlap"
                                ] += 1
                            if false_junctions:
                                hard_interaction_rejection_counts[
                                    "false_junction"
                                ] += 1
                                candidate_rejection_counts["false_junction"] += 1
                            hard_interaction_related_edge_ids.update(
                                str(detail["selected_edge_id"])
                                for detail in (
                                    *unauthorized_overlaps,
                                    *false_junctions,
                                )
                            )
                            if route_interaction_policy == "hard":
                                continue
                        route_bounds = _route_box(points)
                        added_area = max(
                            0.0,
                            (
                                max(bounds[2], route_bounds[2])
                                - min(bounds[0], route_bounds[0])
                            )
                            * (
                                max(bounds[3], route_bounds[3])
                                - min(bounds[1], route_bounds[1])
                            )
                            - (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]),
                        )
                        (
                            parallel_conflict_count,
                            parallel_conflict_length,
                        ) = _parallel_proximity_conflict(
                            render_points,
                            parallel_spacing_routes,
                            track_gap,
                        )
                        score: tuple[object, ...] = (
                            _room_boundary_outward_violation(
                                edge, variable, anchors
                            ),
                            parallel_conflict_count,
                            parallel_conflict_length / layout_unit,
                            _crossings(points, selected_routes),
                            _clearance_violation(
                                variable,
                                obstacles,
                                frozenset((edge.source, edge.target)),
                                clearance,
                                obstacle_grid,
                            )
                            / layout_unit,
                            _backtrack(variable) / layout_unit,
                            _route_length(points) / layout_unit,
                            _bend_count(points),
                            added_area / (layout_unit * layout_unit),
                            stage_index,
                            tier_index,
                            endpoint_index,
                            candidate_index,
                            kind,
                            edge.display_edge_id,
                        )
                        ambiguity_codes = tuple(
                            sorted(
                                set(source_endpoint.ambiguity_codes)
                                | set(target_endpoint.ambiguity_codes)
                            )
                        )
                        candidate_record = (
                            score,
                            kind,
                            points,
                            render_points,
                            ambiguity_codes,
                            (
                                source_endpoint.port_name
                                if source_endpoint.atomic
                                else None
                            ),
                            (
                                target_endpoint.port_name
                                if target_endpoint.atomic
                                else None
                            ),
                        )
                        interaction_violation_count = len(
                            unauthorized_overlaps
                        ) + len(false_junctions)
                        if interaction_violation_count:
                            interaction_fallback.append(
                                (interaction_violation_count, candidate_record)
                            )
                        else:
                            feasible.append(candidate_record)
                if first_room_valid_candidate(
                    feasible,
                    require_parallel_clear=True,
                ) is not None:
                    break
            if first_room_valid_candidate(
                feasible,
                require_parallel_clear=True,
            ) is not None:
                break
        parallel_conflicted_candidate_count = sum(
            candidate[0][1] > 0 for candidate in feasible
        ) + sum(
            candidate[1][0][1] > 0 for candidate in interaction_fallback
        )
        selected_candidate = first_room_valid_candidate(
            feasible, require_parallel_clear=True,
        ) or first_room_valid_candidate(feasible)
        if (
            selected_candidate is None
            and route_interaction_policy == "prefer_clear_audit_fallback"
        ):
            clear_fallback = [
                (interaction_count, candidate)
                for interaction_count, candidate in interaction_fallback
            ]
            if clear_fallback:
                minimum_interaction_count = min(
                    interaction_count
                    for interaction_count, _ in clear_fallback
                )
                fallback_candidates = [
                    candidate
                    for interaction_count, candidate in clear_fallback
                    if interaction_count == minimum_interaction_count
                ]
                selected_candidate = first_room_valid_candidate(
                    fallback_candidates
                )
                if selected_candidate is not None:
                    interaction_fallback_edge_ids.add(edge.display_edge_id)
        candidate_counts[edge.display_edge_id] = total_candidate_count
        if selected_candidate is None:
            source_position = placed_layout.positions.get(edge.source)
            target_position = placed_layout.positions.get(edge.target)
            blocking_reasons = {
                name: count
                for name, count in sorted(candidate_rejection_counts.items())
                if count
            }
            unresolved.append(edge.display_edge_id)
            failures.append(
                {
                    "edge_id": edge.display_edge_id,
                    "reason": (
                        "no hard-valid deterministic orthogonal candidate"
                        + (
                            ": " + ", ".join(blocking_reasons)
                            if blocking_reasons
                            else ""
                        )
                    ),
                    "candidate_count": total_candidate_count,
                    "parallel_conflicted_candidate_count": (
                        parallel_conflicted_candidate_count
                    ),
                    "minimum_parallel_route_spacing": track_gap,
                    "source_node_id": edge.source,
                    "target_node_id": edge.target,
                    "source_atomic_port_name": source_atomic_port_name,
                    "target_atomic_port_name": target_atomic_port_name,
                    "source_position": (
                        None
                        if source_position is None
                        else [source_position.x, source_position.y]
                    ),
                    "target_position": (
                        None
                        if target_position is None
                        else [target_position.x, target_position.y]
                    ),
                    "component_bounds": list(bounds),
                    "obstacle_node_ids": sorted(rejected_hits),
                    "hard_route_interaction_rejection_counts": dict(
                        sorted(hard_interaction_rejection_counts.items())
                    ),
                    "hard_route_interaction_related_edge_ids": sorted(
                        hard_interaction_related_edge_ids
                    ),
                    "candidate_rejection_counts": blocking_reasons,
                    "room_route_constraint_rejection_counts": dict(
                        sorted(room_route_constraint_rejection_counts.items())
                    ),
                    "foreign_boundary_port_rejection_count": (
                        foreign_boundary_port_rejection_count
                    ),
                    "foreign_boundary_port_ids": sorted(
                        foreign_boundary_port_ids
                    ),
                }
            )
            continue
        (
            selected_score,
            selected_kind,
            points,
            render_points,
            ambiguity_codes,
            selected_source_atomic_port_name,
            selected_target_atomic_port_name,
        ) = selected_candidate
        if selected_score[1] > 0:
            parallel_spacing_fallback_edge_ids.add(edge.display_edge_id)
        route = ExternalEdgeRoute(
            edge_id=edge.display_edge_id,
            layout_edge_id=edge.edge_id,
            corridor_id=corridor_id,
            source_port_id=edge.source_port_id,
            target_port_id=edge.target_port_id,
            points=points,
            render_points=render_points,
            source_atomic_port_name=selected_source_atomic_port_name,
            target_atomic_port_name=selected_target_atomic_port_name,
            ambiguity_codes=ambiguity_codes,
        )
        overlap_count, overlap_length = _collinear_overlap(
            route.points,
            selected_routes,
        )
        by_edge_id[edge.display_edge_id] = route
        (
            selected_parallel_conflict_counts[edge.display_edge_id],
            selected_parallel_conflict_lengths[edge.display_edge_id],
        ) = _parallel_proximity_conflict(
            route.render_points,
            parallel_spacing_routes,
            track_gap,
        )
        selected_crossing_counts[edge.display_edge_id] = int(selected_score[3])
        selected_overlap_counts[edge.display_edge_id] = overlap_count
        selected_overlap_lengths[edge.display_edge_id] = overlap_length
        selected_routes.append(route.points)
        selected_edge_routes.append((root, edge, route.render_points))
        selected_kinds[edge.display_edge_id] = selected_kind
    expected = {edge.display_edge_id for edge in graph.edges}
    unresolved.extend(sorted(expected - set(by_edge_id)))
    stable_unresolved = tuple(sorted(set(unresolved)))
    by_edge_id, coalesced_serial_connectivity_node_ids = (
        _coalesce_hidden_serial_connectivity_routes(graph, by_edge_id)
    )
    edge_by_display_id = {edge.display_edge_id: edge for edge in graph.edges}
    endpoint_issues: list[dict[str, object]] = []
    orthogonal_violation_count = 0
    for edge_id, route in sorted(by_edge_id.items()):
        edge = edge_by_display_id[edge_id]
        if any(
            first.x != second.x and first.y != second.y
            for first, second in zip(route.points, route.points[1:])
        ):
            orthogonal_violation_count += 1
        for side, node_id, port_id, atomic_port_name, actual in (
            (
                "source",
                edge.source,
                edge.source_port_id,
                route.source_atomic_port_name,
                route.points[0],
            ),
            (
                "target",
                edge.target,
                edge.target_port_id,
                route.target_atomic_port_name,
                route.points[-1],
            ),
        ):
            expected_point: Point | None = None
            if port_id is not None:
                anchor = anchors.get(port_id)
                if anchor is not None:
                    expected_point = anchor.inner_point
            elif atomic_port_name is not None:
                center = placed_layout.positions.get(node_id)
                offsets = dict(_footprint_visual_ports(node_id, node_footprints))
                offset = offsets.get(atomic_port_name)
                if center is not None and offset is not None:
                    expected_point = Point(
                        center.x + offset[0],
                        center.y + offset[1],
                    )
            if expected_point is None or actual != expected_point:
                endpoint_issues.append(
                    {
                        "edge_id": edge_id,
                        "side": side,
                        "node_id": node_id,
                        "port_id": port_id,
                        "atomic_port_name": atomic_port_name,
                        "expected": (
                            None
                            if expected_point is None
                            else [expected_point.x, expected_point.y]
                        ),
                        "actual": [actual.x, actual.y],
                    }
                )
    final_unauthorized_overlaps: list[dict[str, object]] = []
    final_false_junctions: list[dict[str, object]] = []
    audited_edge_routes: list[
        tuple[str, FeederLayoutEdge, tuple[Point, ...]]
    ] = []
    for edge_id, route in sorted(by_edge_id.items()):
        edge = edge_by_display_id[edge_id]
        component_root_id = macro_layout.placements[edge.source].component_root_id
        unauthorized_overlaps, false_junctions = _route_interaction_violations(
            edge,
            route.render_points,
            audited_edge_routes,
            component_root_id=component_root_id,
            endpoint_keys=endpoint_keys,
        )
        final_unauthorized_overlaps.extend(unauthorized_overlaps)
        final_false_junctions.extend(false_junctions)
        audited_edge_routes.append((component_root_id, edge, route.render_points))
    route_lengths = {
        edge_id: _route_length(route.points)
        for edge_id, route in by_edge_id.items()
    }
    bend_counts = {
        edge_id: _bend_count(route.points)
        for edge_id, route in by_edge_id.items()
    }
    cross_link_corridor_ids = {
        cross_link.corridor_id for cross_link in skeleton.cross_links
    }
    bend_warning_edge_ids: list[str] = []
    bend_warning_counts = {"ordinary": 0, "obstacle_detour": 0, "non_tree": 0}
    detour_prefixes = (
        "obstacle_",
        "outer_",
        "perimeter_",
        "channel_",
        "dual_egress_",
    )
    for edge_id, route in sorted(by_edge_id.items()):
        kind = selected_kinds[edge_id]
        if route.corridor_id in cross_link_corridor_ids:
            category, preferred_max = "non_tree", 6
        elif kind.startswith(detour_prefixes):
            category, preferred_max = "obstacle_detour", 4
        else:
            category, preferred_max = "ordinary", 2
        if bend_counts[edge_id] > preferred_max:
            bend_warning_edge_ids.append(edge_id)
            bend_warning_counts[category] += 1
    final_polyline_quality = {
        "schema_version": "final-polyline-quality-v1",
        "route_count": len(by_edge_id),
        "checked_endpoint_count": 2 * len(by_edge_id),
        "endpoint_continuity_violation_count": len(endpoint_issues),
        "endpoint_continuity_issues": endpoint_issues,
        "orthogonal_violation_count": orthogonal_violation_count,
        "hard_obstacle_violation_count": 0,
        "crossing_count": sum(selected_crossing_counts.values()),
        "collinear_overlap_segment_pair_count": sum(
            selected_overlap_counts.values()
        ),
        "collinear_overlap_total_length": sum(
            selected_overlap_lengths.values()
        ),
        "unauthorized_collinear_overlap_segment_pair_count": len(
            final_unauthorized_overlaps
        ),
        "unauthorized_collinear_overlap_total_length": sum(
            float(detail["overlap_length"])
            for detail in final_unauthorized_overlaps
        ),
        "unauthorized_collinear_overlap_details": final_unauthorized_overlaps,
        "false_junction_count": len(final_false_junctions),
        "false_junction_details": final_false_junctions,
        "parallel_clearance_conflict_segment_pair_count": sum(
            selected_parallel_conflict_counts.values()
        ),
        "parallel_clearance_conflict_total_length": sum(
            selected_parallel_conflict_lengths.values()
        ),
        "parallel_clearance_minimum_gap": track_gap,
        "total_manhattan_length": sum(route_lengths.values()),
        "maximum_route_length": max(route_lengths.values(), default=0.0),
        "mean_route_length": (
            sum(route_lengths.values()) / len(route_lengths)
            if route_lengths
            else 0.0
        ),
        "total_bend_count": sum(bend_counts.values()),
        "maximum_bend_count": max(bend_counts.values(), default=0),
        "bend_preference_warning_count": len(bend_warning_edge_ids),
        "bend_preference_warning_counts_by_category": bend_warning_counts,
        "bend_preference_warning_edge_ids": bend_warning_edge_ids,
        "downstream_ready": (
            not stable_unresolved
            and not endpoint_issues
            and orthogonal_violation_count == 0
            and not final_unauthorized_overlaps
            and not final_false_junctions
        ),
    }
    return FeederExternalRoutePlan(
        source_display_graph_id=graph.source_display_graph_id,
        by_edge_id=by_edge_id,
        unresolved_edge_ids=stable_unresolved,
        metadata={
            "algorithm": "deterministic_orthogonal_candidates_v1",
            "expected_edge_count": len(expected),
            "route_count": len(by_edge_id),
            "candidate_counts": dict(sorted(candidate_counts.items())),
            "selected_candidate_kinds": dict(sorted(selected_kinds.items())),
            "hard_obstacle_count": len(obstacles),
            "fallback_rounds": fallback_rounds,
            "obstacle_violation_count": 0,
            "final_polyline_quality": final_polyline_quality,
            "failure_records": failures,
            "atomic_port_binding_count": len(stable_atomic_port_bindings),
            "route_interaction_policy": route_interaction_policy,
            "interaction_fallback_edge_ids": sorted(
                interaction_fallback_edge_ids
            ),
            "parallel_spacing_policy": "preference",
            "parallel_spacing_fallback_edge_ids": sorted(
                parallel_spacing_fallback_edge_ids
            ),
            "coalesced_serial_connectivity_node_count": len(
                coalesced_serial_connectivity_node_ids
            ),
            "coalesced_serial_connectivity_node_ids": list(
                coalesced_serial_connectivity_node_ids
            ),
            "a_star_enabled": False,
            "route_final_fallback": "unresolved_and_stop",
        },
    )


def finalize_route_aware_component_packing(
    graph: FeederLayoutGraph,
    macro_layout: FeederMacroLayoutResult,
    route_plan: FeederExternalRoutePlan,
    *,
    profile: object | None = None,
) -> tuple[FeederMacroLayoutResult, FeederExternalRoutePlan]:
    """Pack disconnected components using final geometry-and-route bounds."""

    if graph.source_display_graph_id != macro_layout.source_display_graph_id:
        raise ValueError("route-aware packing received mismatched macro geometry")
    if graph.source_display_graph_id != route_plan.source_display_graph_id:
        raise ValueError("route-aware packing received mismatched route geometry")
    grid = float(getattr(profile, "macro_grid", 20.0))
    margin = float(getattr(profile, "canvas_margin", 160.0))
    component_gap = float(getattr(profile, "component_gap", 240.0))
    pack_width = float(
        getattr(profile, "disconnected_component_pack_width", 2600.0)
    )
    minimum_width = float(getattr(profile, "minimum_svg_width", 900.0))
    aspect_warning_ratio = float(getattr(profile, "aspect_warning_ratio", 3.0))
    edge_root = {
        edge.display_edge_id: macro_layout.placements[edge.source].component_root_id
        for edge in graph.edges
    }
    combined: dict[str, Box] = {}
    for root, geometry in macro_layout.component_bounds.items():
        route_boxes = tuple(
            _route_box(route.points)
            for edge_id, route in route_plan.by_edge_id.items()
            if edge_root.get(edge_id) == root
        )
        combined[root] = _box_union((geometry, *route_boxes))
    shifts: dict[str, tuple[float, float]] = {}
    cursor_x = margin
    cursor_y = margin
    shelf_height = 0.0
    shelf_count = 1 if macro_layout.component_bounds else 0
    for root in macro_layout.component_bounds:
        bounds = combined[root]
        width = bounds[2] - bounds[0]
        if (
            cursor_x > margin + 1e-6
            and cursor_x + width > margin + pack_width + 1e-6
        ):
            cursor_x = margin
            cursor_y = ceil(
                (cursor_y + shelf_height + component_gap - 1e-9) / grid
            ) * grid
            shelf_height = 0.0
            shelf_count += 1
        dx = ceil((cursor_x - bounds[0] - 1e-9) / grid) * grid
        dy = ceil((cursor_y - bounds[1] - 1e-9) / grid) * grid
        shifts[root] = (dx, dy)
        placed_bounds = _translate_box(bounds, dx, dy)
        cursor_x = placed_bounds[2] + component_gap
        shelf_height = max(shelf_height, placed_bounds[3] - placed_bounds[1])
    placements = {
        node_id: replace(
            placement,
            translation=Point(
                placement.translation.x + shifts[placement.component_root_id][0],
                placement.translation.y + shifts[placement.component_root_id][1],
            ),
            envelope=_translate_box(
                placement.envelope, *shifts[placement.component_root_id]
            ),
        )
        for node_id, placement in macro_layout.placements.items()
    }
    component_bounds = {
        root: _translate_box(bounds, *shifts[root])
        for root, bounds in macro_layout.component_bounds.items()
    }
    routing_bounds = {
        root: _translate_box(bounds, *shifts[root])
        for root, bounds in combined.items()
    }
    routes = {
        edge_id: replace(
            route,
            points=_translate_points(route.points, *shifts[edge_root[edge_id]]),
            render_points=_translate_points(
                route.render_points,
                *shifts[edge_root[edge_id]],
            ),
        )
        for edge_id, route in route_plan.by_edge_id.items()
    }
    if routing_bounds:
        content = _box_union(routing_bounds.values())
        canvas = (
            0.0,
            0.0,
            max(minimum_width, content[2] + margin),
            content[3] + margin,
        )
    else:
        canvas = (
            0.0,
            0.0,
            max(minimum_width, macro_layout.canvas_bounds[2]),
            max(2.0 * margin, macro_layout.canvas_bounds[3]),
        )
    canvas_width = canvas[2] - canvas[0]
    canvas_height = canvas[3] - canvas[1]
    canvas_aspect_ratio = max(
        canvas_width / canvas_height,
        canvas_height / canvas_width,
    )
    packed_macro = replace(
        macro_layout,
        placements=placements,
        component_bounds=component_bounds,
        component_routing_bounds=routing_bounds,
        canvas_bounds=canvas,
        metadata={
            **macro_layout.metadata,
            "canvas_bounds_source": "placed_geometry_and_selected_routes_union",
            "route_aware_component_packing": True,
            "single_component_wrap": False,
            "component_pack_width_target": pack_width,
            "component_pack_shelf_count": shelf_count,
            "canvas_aspect_ratio": canvas_aspect_ratio,
            "aspect_warning_ratio": aspect_warning_ratio,
            "canvas_aspect_warning": canvas_aspect_ratio > aspect_warning_ratio,
        },
    )
    packed_routes = replace(
        route_plan,
        by_edge_id=routes,
        metadata={
            **route_plan.metadata,
            "route_aware_component_packing": True,
            "component_routing_bounds": {
                root: list(bounds) for root, bounds in routing_bounds.items()
            },
            "canvas_bounds": list(canvas),
        },
    )
    return packed_macro, packed_routes


__all__ = [
    "AtomicTerminalPortBindingPlan",
    "ExternalEdgeRoute",
    "FeederExternalRoutePlan",
    "audit_atomic_terminal_port_routes",
    "build_atomic_terminal_port_binding_plan",
    "build_feeder_external_route_plan",
    "finalize_route_aware_component_packing",
]
