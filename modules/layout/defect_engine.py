from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Literal

from layout_config import CONFIG


WorldPoint = tuple[float, float]
CanvasBounds = tuple[float, float, float, float]
CONTACT_TOLERANCE = CONFIG["contact_tolerance"]


class EndpointSide(str, Enum):
    START = "start"
    END = "end"


class AnchorKind(str, Enum):
    DEVICE_TERMINAL = "device_terminal"
    JUNCTION = "junction"
    STATION_PORT = "station_port"
    NETWORK_NODE = "network_node"
    LINE_POINT = "line_point"
    VIRTUAL_JUNCTION = "virtual_junction"


SignedDirection = Literal["L", "R", "U", "D"]


class TopologyNodeKind(str, Enum):
    DEVICE_TERMINAL = "device_terminal"
    JUNCTION = "junction"
    STATION_PORT = "station_port"
    NETWORK_NODE = "network_node"
    VIRTUAL_JUNCTION = "virtual_junction"
    FREE_ENDPOINT = "free_endpoint"


class EvidenceGrade(str, Enum):
    A = "A"
    B = "B"


class DefectKind(str, Enum):
    UNRESOLVED_BREAK = "unresolved_break"
    FLYING_SUSPECT = "flying_suspect"
    BOUNDARY_EXIT = "boundary_exit"
    UNSUPPORTED = "unsupported"


class ReasonCode(str, Enum):
    REPAIRED_RECIPROCAL_REF = "REPAIRED_RECIPROCAL_REF"
    REPAIRED_DIRECT_REF_NEAR = "REPAIRED_DIRECT_REF_NEAR"
    AMBIGUOUS_TARGETS = "AMBIGUOUS_TARGETS"
    TARGET_NOT_FIXED = "TARGET_NOT_FIXED"
    TARGET_OFF_FORWARD_RAY = "TARGET_OFF_FORWARD_RAY"
    GEOMETRY_UNSAFE = "GEOMETRY_UNSAFE"
    UNSUPPORTED_PRIMITIVE = "UNSUPPORTED_PRIMITIVE"
    NO_SEMANTIC_TARGET = "NO_SEMANTIC_TARGET"
    BOUNDARY_EXIT_CANDIDATE = "BOUNDARY_EXIT_CANDIDATE"
    FLOATING_CHAIN = "FLOATING_CHAIN"
    CHAIN_REFERENCE_CONFLICT = "CHAIN_REFERENCE_CONFLICT"
    AMBIGUOUS_GLOBAL_TIE = "AMBIGUOUS_GLOBAL_TIE"
    NO_ORTHOGONAL_PATH = "NO_ORTHOGONAL_PATH"
    STATION_EXIT_BLOCKED = "STATION_EXIT_BLOCKED"
    TARGET_APPROACH_BLOCKED = "TARGET_APPROACH_BLOCKED"
    ROUTE_OVERLAP_CONFLICT = "ROUTE_OVERLAP_CONFLICT"


@dataclass(frozen=True, slots=True, order=True)
class EndpointKey:
    path: tuple[int, ...]
    side: EndpointSide


@dataclass(frozen=True, slots=True)
class EndpointRecord:
    key: EndpointKey
    svg_id: str
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    point: WorldPoint
    adjacent: WorldPoint
    supported: bool
    outward_direction: SignedDirection | None = None


@dataclass(frozen=True, slots=True)
class AnchorRecord:
    key: str
    kind: AnchorKind
    point: WorldPoint
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    exclusive: bool
    target_path: tuple[int, ...] | None = None
    station_id: str | None = None
    outward_direction: SignedDirection | None = None


@dataclass(frozen=True, slots=True)
class LineTargetRecord:
    key: str
    path: tuple[int, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    points: tuple[WorldPoint, ...]
    fixed: bool


@dataclass(frozen=True, slots=True)
class DefectSnapshot:
    endpoints: tuple[EndpointRecord, ...]
    anchors: tuple[AnchorRecord, ...]
    line_targets: tuple[LineTargetRecord, ...]
    segment_length_p25: float | None
    canvas_bounds: CanvasBounds
    inspected_primitives: int
    unsupported_primitives: int


@dataclass(frozen=True, slots=True)
class RepairDecision:
    endpoint: EndpointRecord
    target: AnchorRecord
    old_point: WorldPoint
    new_point: WorldPoint
    evidence: EvidenceGrade
    reason: ReasonCode
    distance: float
    route_points: tuple[WorldPoint, ...] = ()
    route_length: float = 0.0
    route_bends: int = 0
    route_crossings: int = 0


@dataclass(frozen=True, slots=True)
class DefectReportItem:
    endpoint: EndpointRecord
    kind: DefectKind
    reason: ReasonCode
    candidate_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DefectAnalysis:
    inspected_primitives: int
    inspected_endpoints: int
    valid_contacts: int
    repair_candidates: tuple[RepairDecision, ...]
    unresolved: tuple[DefectReportItem, ...]
    flying: tuple[DefectReportItem, ...]
    boundary_exits: tuple[DefectReportItem, ...]
    unsupported: tuple[DefectReportItem, ...]
    unsupported_primitives: int
    logical_chain_count: int = 0


@dataclass(frozen=True, slots=True)
class DefectCorrectionResult:
    inspected_primitives: int
    inspected_endpoints: int
    valid_contacts: int
    repairs: tuple[RepairDecision, ...]
    unresolved: tuple[DefectReportItem, ...]
    flying: tuple[DefectReportItem, ...]
    boundary_exits: tuple[DefectReportItem, ...]
    unsupported: tuple[DefectReportItem, ...]
    unsupported_primitives: int
    logical_chain_count: int = 0


@dataclass(frozen=True, slots=True)
class TopologyNode:
    key: str
    kind: TopologyNodeKind
    point: WorldPoint
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    exclusive: bool
    outward_direction: SignedDirection | None = None
    station_id: str | None = None


@dataclass(frozen=True, slots=True)
class TopologyEdge:
    key: str
    path: tuple[int, ...]
    start_node: str
    end_node: str
    points: tuple[WorldPoint, ...]
    source_interval: tuple[float, float]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    rigid: bool


@dataclass(frozen=True, slots=True)
class LogicalLineChain:
    key: str
    member_edge_keys: tuple[str, ...]
    member_paths: tuple[tuple[int, ...], ...]
    endpoint_nodes: tuple[str, str]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    fixed: bool
    reference_conflict: bool


@dataclass(frozen=True, slots=True)
class LogicalTopology:
    nodes: tuple[TopologyNode, ...]
    edges: tuple[TopologyEdge, ...]
    chains: tuple[LogicalLineChain, ...]
    path_to_chains: tuple[tuple[tuple[int, ...], tuple[str, ...]], ...]


@dataclass(frozen=True, slots=True)
class CandidateIntent:
    key: str
    endpoint: EndpointRecord
    target: AnchorRecord
    evidence: EvidenceGrade
    semantic_rank: tuple[int, int]
    distance: float
    requires_connector: bool


@dataclass(frozen=True, slots=True)
class RouteOption:
    candidate_key: str
    points: tuple[WorldPoint, ...]
    length: float
    bends: int
    crossings: int


@dataclass(frozen=True, slots=True)
class DefectDiscovery:
    snapshot: DefectSnapshot
    topology: LogicalTopology
    valid_contacts: int
    candidates: tuple[CandidateIntent, ...]
    unresolved: tuple[DefectReportItem, ...]
    flying: tuple[DefectReportItem, ...]
    boundary_exits: tuple[DefectReportItem, ...]
    unsupported: tuple[DefectReportItem, ...]


SafetyRejection = tuple[RepairDecision, ReasonCode]


@dataclass(frozen=True, slots=True)
class _Candidate:
    semantic_key: str
    target: AnchorRecord
    evidence: EvidenceGrade
    distance: float


@dataclass(frozen=True, slots=True)
class _RawBreakPoint:
    route: LineTargetRecord
    distance: float
    point: WorldPoint
    kind: TopologyNodeKind
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    exclusive: bool
    outward_direction: SignedDirection | None
    station_id: str | None
    source_key: str


def _topology_kind(anchor_kind: AnchorKind) -> TopologyNodeKind:
    return {
        AnchorKind.DEVICE_TERMINAL: TopologyNodeKind.DEVICE_TERMINAL,
        AnchorKind.JUNCTION: TopologyNodeKind.JUNCTION,
        AnchorKind.STATION_PORT: TopologyNodeKind.STATION_PORT,
        AnchorKind.NETWORK_NODE: TopologyNodeKind.NETWORK_NODE,
        AnchorKind.VIRTUAL_JUNCTION: TopologyNodeKind.VIRTUAL_JUNCTION,
        AnchorKind.LINE_POINT: TopologyNodeKind.NETWORK_NODE,
    }[anchor_kind]


def _route_distance_at_point(
    point: WorldPoint,
    route: LineTargetRecord,
    tolerance: float = CONTACT_TOLERANCE,
) -> float | None:
    distance = 0.0
    for start, end in zip(route.points, route.points[1:]):
        segment_length = _distance(start, end)
        if _point_on_segment(point, start, end, tolerance):
            if segment_length <= tolerance:
                return distance
            ratio = _distance(start, point) / segment_length
            return distance + max(0.0, min(1.0, ratio)) * segment_length
        distance += segment_length
    if route.points and _close(point, route.points[-1], tolerance):
        return distance
    return None


def _route_slice(
    route: LineTargetRecord,
    start_distance: float,
    end_distance: float,
    start_point: WorldPoint,
    end_point: WorldPoint,
) -> tuple[WorldPoint, ...]:
    if end_distance < start_distance:
        start_distance, end_distance = end_distance, start_distance
        start_point, end_point = end_point, start_point
    values: list[WorldPoint] = [start_point]
    distance = 0.0
    for index in range(1, len(route.points) - 1):
        previous = route.points[index - 1]
        point = route.points[index]
        distance += _distance(previous, point)
        if start_distance + CONTACT_TOLERANCE < distance < end_distance - CONTACT_TOLERANCE:
            values.append(point)
    values.append(end_point)
    result: list[WorldPoint] = []
    for point in values:
        if not result or not _close(result[-1], point, CONTACT_TOLERANCE):
            result.append(point)
    return tuple(result)


def _raw_breakpoint_compatible(
    first: _RawBreakPoint,
    second: _RawBreakPoint,
) -> bool:
    return _graph_references_compatible(
        first.object_ids,
        first.glink_refs,
        second.object_ids,
        second.glink_refs,
    )


def _distance(first: WorldPoint, second: WorldPoint) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


GRAPH_COORDINATE_SCALE = 1_000_000


def _coordinate_key(point: WorldPoint) -> tuple[int, int]:
    return (
        round(point[0] * GRAPH_COORDINATE_SCALE),
        round(point[1] * GRAPH_COORDINATE_SCALE),
    )


def _graph_references_compatible(
    first_ids: frozenset[str],
    first_refs: frozenset[str],
    second_ids: frozenset[str],
    second_refs: frozenset[str],
) -> bool:
    return bool(
        (first_ids & second_ids)
        or (first_refs & second_ids)
        or (second_refs & first_ids)
        or (first_refs & second_refs)
    )


def _close(first: WorldPoint, second: WorldPoint, tolerance: float) -> bool:
    return _distance(first, second) <= tolerance


def _evidence(
    endpoint: EndpointRecord,
    target_object_ids: frozenset[str],
    target_refs: frozenset[str],
) -> EvidenceGrade | None:
    forward = bool(endpoint.glink_refs & target_object_ids)
    reverse = bool(target_refs & endpoint.object_ids)
    if forward and reverse:
        return EvidenceGrade.A
    if forward or reverse:
        return EvidenceGrade.B
    return None


def _on_forward_ray(
    endpoint: EndpointRecord,
    target: WorldPoint,
    tolerance: float,
) -> bool:
    vx = endpoint.point[0] - endpoint.adjacent[0]
    vy = endpoint.point[1] - endpoint.adjacent[1]
    wx = target[0] - endpoint.adjacent[0]
    wy = target[1] - endpoint.adjacent[1]
    source_length = math.hypot(vx, vy)
    target_length = math.hypot(wx, wy)
    if source_length <= tolerance or target_length <= tolerance:
        return False
    cross = abs(vx * wy - vy * wx)
    scale = max(source_length * target_length, 1.0)
    return cross <= tolerance * scale and vx * wx + vy * wy > 0.0


def _is_boundary_exit(endpoint: EndpointRecord, bounds: CanvasBounds) -> bool:
    min_x, min_y, max_x, max_y = bounds
    band = 0.005 * max(max_x - min_x, max_y - min_y)
    x, y = endpoint.point
    ax, ay = endpoint.adjacent
    candidates = (
        (abs(x - min_x), x <= min_x + band and x < ax),
        (abs(x - max_x), x >= max_x - band and x > ax),
        (abs(y - min_y), y <= min_y + band and y < ay),
        (abs(y - max_y), y >= max_y - band and y > ay),
    )
    nearest = min(distance for distance, _ in candidates)
    return any(
        flag
        for distance, flag in candidates
        if abs(distance - nearest) <= CONTACT_TOLERANCE
    )


def _grade_allowed(
    grade: EvidenceGrade,
    distance: float,
    p25: float | None,
) -> bool:
    if grade is EvidenceGrade.A:
        return True
    return p25 is not None and distance <= 0.25 * p25 + CONTACT_TOLERANCE


def _point_on_segment(
    point: WorldPoint,
    start: WorldPoint,
    end: WorldPoint,
    tolerance: float,
) -> bool:
    segment_x = end[0] - start[0]
    segment_y = end[1] - start[1]
    point_x = point[0] - start[0]
    point_y = point[1] - start[1]
    cross = abs(segment_x * point_y - segment_y * point_x)
    scale = max(math.hypot(segment_x, segment_y), 1.0)
    if cross > tolerance * scale:
        return False
    return (
        min(start[0], end[0]) - tolerance
        <= point[0]
        <= max(start[0], end[0]) + tolerance
        and min(start[1], end[1]) - tolerance
        <= point[1]
        <= max(start[1], end[1]) + tolerance
    )


def _point_on_route(
    point: WorldPoint,
    route: LineTargetRecord,
    tolerance: float,
) -> bool:
    return any(
        _point_on_segment(point, start, end, tolerance)
        for start, end in zip(route.points, route.points[1:])
    )


def _line_target_points(
    endpoint: EndpointRecord,
    route: LineTargetRecord,
    tolerance: float,
) -> tuple[WorldPoint, ...]:
    values: dict[tuple[float, float], WorldPoint] = {}
    for point in route.points:
        if _on_forward_ray(endpoint, point, tolerance):
            values[(round(point[0], 8), round(point[1], 8))] = point
    for start, end in zip(route.points, route.points[1:]):
        if abs(start[1] - end[1]) <= tolerance:
            projection = (endpoint.point[0], start[1])
        elif abs(start[0] - end[0]) <= tolerance:
            projection = (start[0], endpoint.point[1])
        else:
            continue
        if (
            _point_on_segment(projection, start, end, tolerance)
            and _on_forward_ray(endpoint, projection, tolerance)
        ):
            values[(round(projection[0], 8), round(projection[1], 8))] = projection
    return tuple(
        sorted(
            values.values(),
            key=lambda point: (_distance(endpoint.point, point), point[0], point[1]),
        )
    )


def build_logical_topology(snapshot: DefectSnapshot) -> LogicalTopology:
    """Build a deterministic, reference-aware graph over line primitives.

    The graph is intentionally conservative: geometry alone can split a route
    at an existing vertex, but it cannot establish a new electrical contact.
    A line primitive may therefore contribute several edge fragments when a
    referenced branch lands in its interior.
    """

    endpoint_by_key = {item.key: item for item in snapshot.endpoints}
    raw: list[_RawBreakPoint] = []
    for route in snapshot.line_targets:
        if len(route.points) < 2:
            continue
        raw.append(
            _RawBreakPoint(
                route=route,
                distance=0.0,
                point=route.points[0],
                kind=TopologyNodeKind.FREE_ENDPOINT,
                object_ids=route.object_ids,
                glink_refs=route.glink_refs,
                exclusive=False,
                outward_direction=(
                    endpoint_by_key.get(
                        EndpointKey(route.path, EndpointSide.START)
                    ).outward_direction
                    if endpoint_by_key.get(
                        EndpointKey(route.path, EndpointSide.START)
                    )
                    else None
                ),
                station_id=None,
                source_key=f"{route.key}:start",
            )
        )
        total_distance = sum(
            _distance(first, second)
            for first, second in zip(route.points, route.points[1:])
        )
        raw.append(
            _RawBreakPoint(
                route=route,
                distance=total_distance,
                point=route.points[-1],
                kind=TopologyNodeKind.FREE_ENDPOINT,
                object_ids=route.object_ids,
                glink_refs=route.glink_refs,
                exclusive=False,
                outward_direction=(
                    endpoint_by_key.get(
                        EndpointKey(route.path, EndpointSide.END)
                    ).outward_direction
                    if endpoint_by_key.get(
                        EndpointKey(route.path, EndpointSide.END)
                    )
                    else None
                ),
                station_id=None,
                source_key=f"{route.key}:end",
            )
        )

    for route in snapshot.line_targets:
        for anchor in snapshot.anchors:
            if anchor.target_path == route.path:
                distance = _route_distance_at_point(anchor.point, route)
                if distance is None:
                    continue
            else:
                if not _point_on_route(anchor.point, route, CONTACT_TOLERANCE):
                    continue
                if not _graph_references_compatible(
                    route.object_ids,
                    route.glink_refs,
                    anchor.object_ids,
                    anchor.glink_refs,
                ):
                    continue
                distance = _route_distance_at_point(anchor.point, route)
                if distance is None:
                    continue
            raw.append(
                _RawBreakPoint(
                    route=route,
                    distance=distance,
                    point=anchor.point,
                    kind=_topology_kind(anchor.kind),
                    object_ids=anchor.object_ids,
                    glink_refs=anchor.glink_refs,
                    exclusive=anchor.exclusive,
                    outward_direction=anchor.outward_direction,
                    station_id=anchor.station_id,
                    source_key=anchor.key,
                )
            )

    for endpoint in snapshot.endpoints:
        for route in snapshot.line_targets:
            if endpoint.key.path == route.path:
                continue
            if not _point_on_route(endpoint.point, route, CONTACT_TOLERANCE):
                continue
            if not _graph_references_compatible(
                endpoint.object_ids,
                endpoint.glink_refs,
                route.object_ids,
                route.glink_refs,
            ):
                continue
            distance = _route_distance_at_point(endpoint.point, route)
            if distance is None:
                continue
            raw.append(
                _RawBreakPoint(
                    route=route,
                    distance=distance,
                    point=endpoint.point,
                    kind=TopologyNodeKind.FREE_ENDPOINT,
                    object_ids=endpoint.object_ids,
                    glink_refs=endpoint.glink_refs,
                    exclusive=False,
                    outward_direction=endpoint.outward_direction,
                    station_id=None,
                    source_key=(
                        f"endpoint:{endpoint.key.path}:"
                        f"{endpoint.key.side.value}"
                    ),
                )
            )

    by_coordinate: dict[tuple[int, int], list[_RawBreakPoint]] = defaultdict(list)
    for item in raw:
        by_coordinate[_coordinate_key(item.point)].append(item)

    groups: list[list[_RawBreakPoint]] = []
    for coordinate in sorted(by_coordinate):
        entries = sorted(
            by_coordinate[coordinate],
            key=lambda item: (item.source_key, item.route.key, item.distance),
        )
        local_groups: list[list[_RawBreakPoint]] = []
        for entry in entries:
            compatible_group = next(
                (
                    group
                    for group in local_groups
                    if any(_raw_breakpoint_compatible(entry, member) for member in group)
                ),
                None,
            )
            if compatible_group is None:
                local_groups.append([entry])
            else:
                compatible_group.append(entry)
        groups.extend(local_groups)

    priority = {
        TopologyNodeKind.DEVICE_TERMINAL: 0,
        TopologyNodeKind.STATION_PORT: 1,
        TopologyNodeKind.JUNCTION: 2,
        TopologyNodeKind.NETWORK_NODE: 3,
        TopologyNodeKind.VIRTUAL_JUNCTION: 4,
        TopologyNodeKind.FREE_ENDPOINT: 5,
    }
    node_by_group: dict[int, TopologyNode] = {}
    occurrence_node: dict[str, str] = {}
    nodes: list[TopologyNode] = []
    for index, group in enumerate(
        sorted(
            groups,
            key=lambda values: (
                _coordinate_key(values[0].point),
                min(item.source_key for item in values),
            ),
        )
    ):
        point = min(group, key=lambda item: item.source_key).point
        coordinate = _coordinate_key(point)
        kind_item = min(group, key=lambda item: priority[item.kind])
        node_key = f"node:{coordinate[0]}:{coordinate[1]}:{index}"
        node = TopologyNode(
            key=node_key,
            kind=kind_item.kind,
            point=point,
            object_ids=frozenset(
                value for item in group for value in item.object_ids
            ),
            glink_refs=frozenset(
                value for item in group for value in item.glink_refs
            ),
            exclusive=any(item.exclusive for item in group),
            outward_direction=next(
                (
                    item.outward_direction
                    for item in group
                    if item.outward_direction is not None
                ),
                None,
            ),
            station_id=next(
                (item.station_id for item in group if item.station_id),
                None,
            ),
        )
        node_by_group[index] = node
        nodes.append(node)
        for item in group:
            occurrence_node[item.source_key] = node_key

    edges: list[TopologyEdge] = []
    route_groups: dict[tuple[int, ...], list[tuple[float, str, WorldPoint]]] = defaultdict(list)
    for item in raw:
        node_key = occurrence_node.get(item.source_key)
        if node_key is not None:
            route_groups[item.route.path].append((item.distance, node_key, item.point))

    route_by_path = {route.path: route for route in snapshot.line_targets}
    for path, values in sorted(route_groups.items()):
        route = route_by_path[path]
        ordered: list[tuple[float, str, WorldPoint]] = []
        for value in sorted(values, key=lambda item: (item[0], item[1])):
            if not ordered or value[1] != ordered[-1][1]:
                ordered.append(value)
        for index in range(len(ordered) - 1):
            start_distance, start_node, start_point = ordered[index]
            end_distance, end_node, end_point = ordered[index + 1]
            if end_distance - start_distance <= CONTACT_TOLERANCE:
                continue
            points = _route_slice(
                route,
                start_distance,
                end_distance,
                start_point,
                end_point,
            )
            edge_key = (
                f"{route.key}@{start_distance:.8f}-{end_distance:.8f}"
            )
            edges.append(
                TopologyEdge(
                    key=edge_key,
                    path=path,
                    start_node=start_node,
                    end_node=end_node,
                    points=points,
                    source_interval=(start_distance, end_distance),
                    object_ids=route.object_ids,
                    glink_refs=route.glink_refs,
                    rigid=False,
                )
            )

    incident: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        incident[edge.start_node].append(edge.key)
        incident[edge.end_node].append(edge.key)
    node_lookup = {node.key: node for node in nodes}
    for node_key, edge_keys in incident.items():
        node = node_lookup[node_key]
        if len(edge_keys) < 3 or node.kind is not TopologyNodeKind.FREE_ENDPOINT:
            continue
        replacement = replace(node, kind=TopologyNodeKind.VIRTUAL_JUNCTION)
        node_lookup[node_key] = replacement
    nodes = [node_lookup[node.key] for node in nodes]

    edge_lookup = {edge.key: edge for edge in edges}
    adjacency: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        adjacency[edge.start_node].append(edge.key)
        adjacency[edge.end_node].append(edge.key)
    for values in adjacency.values():
        values.sort()

    def is_terminal(node_key: str) -> bool:
        node = node_lookup[node_key]
        return len(adjacency[node_key]) != 2 or node.kind not in {
            TopologyNodeKind.FREE_ENDPOINT,
        }

    visited: set[str] = set()
    chains: list[LogicalLineChain] = []

    def other_node(edge: TopologyEdge, node_key: str) -> str:
        return edge.end_node if edge.start_node == node_key else edge.start_node

    starts: list[tuple[str, str]] = []
    for node_key in sorted(adjacency):
        if is_terminal(node_key):
            starts.extend((node_key, edge_key) for edge_key in adjacency[node_key])
    starts.sort()
    for start_node, start_edge_key in starts:
        if start_edge_key in visited:
            continue
        member_edges: list[str] = []
        current_node = start_node
        current_edge_key = start_edge_key
        endpoint_node = start_node
        while current_edge_key not in visited:
            visited.add(current_edge_key)
            member_edges.append(current_edge_key)
            edge = edge_lookup[current_edge_key]
            next_node = other_node(edge, current_node)
            endpoint_node = next_node
            if is_terminal(next_node):
                break
            next_edges = [
                value for value in adjacency[next_node] if value not in visited
            ]
            if not next_edges:
                break
            current_node = next_node
            current_edge_key = next_edges[0]
        if not member_edges:
            continue
        chain_key = "chain:" + "|".join(member_edges)
        member_values = [edge_lookup[key] for key in member_edges]
        object_ids = frozenset(
            value for edge in member_values for value in edge.object_ids
        )
        glink_refs = frozenset(
            value for edge in member_values for value in edge.glink_refs
        )
        chains.append(
            LogicalLineChain(
                key=chain_key,
                member_edge_keys=tuple(member_edges),
                member_paths=tuple(edge.path for edge in member_values),
                endpoint_nodes=(start_node, endpoint_node),
                object_ids=object_ids,
                glink_refs=glink_refs,
                fixed=any(
                    node_lookup[node_key].kind
                    in {
                        TopologyNodeKind.DEVICE_TERMINAL,
                        TopologyNodeKind.JUNCTION,
                        TopologyNodeKind.STATION_PORT,
                        TopologyNodeKind.NETWORK_NODE,
                    }
                    for node_key in (start_node, endpoint_node)
                ),
                reference_conflict=(len(object_ids) > 1 and not glink_refs),
            )
        )

    for edge_key in sorted(edge_lookup):
        if edge_key in visited:
            continue
        edge = edge_lookup[edge_key]
        visited.add(edge_key)
        chains.append(
            LogicalLineChain(
                key=f"chain:{edge_key}",
                member_edge_keys=(edge_key,),
                member_paths=(edge.path,),
                endpoint_nodes=(edge.start_node, edge.end_node),
                object_ids=edge.object_ids,
                glink_refs=edge.glink_refs,
                fixed=False,
                reference_conflict=False,
            )
        )

    chains.sort(key=lambda item: item.key)
    path_to_chains: dict[tuple[int, ...], set[str]] = defaultdict(set)
    for chain in chains:
        for path in chain.member_paths:
            path_to_chains[path].add(chain.key)
    return LogicalTopology(
        nodes=tuple(sorted(nodes, key=lambda item: item.key)),
        edges=tuple(sorted(edges, key=lambda item: item.key)),
        chains=tuple(chains),
        path_to_chains=tuple(
            (path, tuple(sorted(keys)))
            for path, keys in sorted(path_to_chains.items())
        ),
    )


def chains_for_path(
    topology: LogicalTopology,
    path: tuple[int, ...],
) -> tuple[LogicalLineChain, ...]:
    mapping = dict(topology.path_to_chains)
    keys = frozenset(mapping.get(path, ()))
    return tuple(chain for chain in topology.chains if chain.key in keys)


def chain_for_target_point(
    topology: LogicalTopology,
    path: tuple[int, ...],
    point: WorldPoint,
) -> LogicalLineChain | None:
    matches: list[LogicalLineChain] = []
    for chain in chains_for_path(topology, path):
        for edge in topology.edges:
            if edge.key not in chain.member_edge_keys or edge.path != path:
                continue
            if _point_on_route(
                point,
                LineTargetRecord(
                    key=edge.key,
                    path=edge.path,
                    object_ids=edge.object_ids,
                    glink_refs=edge.glink_refs,
                    points=edge.points,
                    fixed=edge.rigid,
                ),
                CONTACT_TOLERANCE,
            ):
                matches.append(chain)
                break
    unique = {chain.key: chain for chain in matches}
    if len(unique) != 1:
        return None
    return next(iter(unique.values()))


def _line_target_connector_points(
    endpoint: EndpointRecord,
    route: LineTargetRecord,
) -> tuple[WorldPoint, ...]:
    values: dict[tuple[float, float], WorldPoint] = {}
    for point in route.points:
        values[(round(point[0], 8), round(point[1], 8))] = point
    for start, end in zip(route.points, route.points[1:]):
        if abs(start[1] - end[1]) <= CONTACT_TOLERANCE:
            projection = (endpoint.point[0], start[1])
        elif abs(start[0] - end[0]) <= CONTACT_TOLERANCE:
            projection = (start[0], endpoint.point[1])
        else:
            continue
        if _point_on_segment(
            projection,
            start,
            end,
            CONTACT_TOLERANCE,
        ):
            values[(round(projection[0], 8), round(projection[1], 8))] = projection
    return tuple(
        sorted(
            values.values(),
            key=lambda point: (
                _distance(endpoint.point, point),
                point[0],
                point[1],
            ),
        )
    )


def _anchor_rank(anchor: AnchorRecord) -> tuple[int, int]:
    kind_rank = {
        AnchorKind.DEVICE_TERMINAL: 0,
        AnchorKind.STATION_PORT: 1,
        AnchorKind.JUNCTION: 2,
        AnchorKind.NETWORK_NODE: 3,
        AnchorKind.VIRTUAL_JUNCTION: 4,
        AnchorKind.LINE_POINT: 5,
    }
    return (kind_rank[anchor.kind], 0 if anchor.exclusive else 1)


def discover_defects(snapshot: DefectSnapshot) -> DefectDiscovery:
    """Discover semantic candidates without requiring a straight-line target.

    This is the upgraded front half of topology correction. It never mutates
    XML and deliberately keeps off-ray candidates for the route planner.
    """

    topology = build_logical_topology(snapshot)
    chains_by_path: dict[tuple[int, ...], tuple[LogicalLineChain, ...]] = {
        path: chains_for_path(topology, path)
        for path, _keys in topology.path_to_chains
    }
    edges_by_path: dict[tuple[int, ...], tuple[TopologyEdge, ...]] = defaultdict(tuple)
    edge_groups: dict[tuple[int, ...], list[TopologyEdge]] = defaultdict(list)
    for edge in topology.edges:
        edge_groups[edge.path].append(edge)
    edges_by_path = {
        path: tuple(values) for path, values in edge_groups.items()
    }
    route_fixed_cache: dict[tuple[tuple[int, ...], tuple[int, int]], tuple[bool, bool]] = {}
    valid_contacts = 0
    candidates: list[CandidateIntent] = []
    unresolved: list[DefectReportItem] = []
    flying: list[DefectReportItem] = []
    boundary: list[DefectReportItem] = []
    unsupported: list[DefectReportItem] = []

    def target_route_fixed(route: LineTargetRecord, point: WorldPoint) -> tuple[bool, bool]:
        cache_key = (route.path, (round(point[0] * 1_000_000), round(point[1] * 1_000_000)))
        cached = route_fixed_cache.get(cache_key)
        if cached is not None:
            return cached
        chains = chains_by_path.get(route.path, ())
        chain = chains[0] if len(chains) == 1 else None
        if chain is None and chains:
            for edge in edges_by_path.get(route.path, ()):
                candidate_chain = next(
                    (
                        candidate
                        for candidate in chains
                        if edge.key in candidate.member_edge_keys
                    ),
                    None,
                )
                if candidate_chain is None:
                    continue
                if _point_on_route(
                    point,
                    LineTargetRecord(
                        key=edge.key,
                        path=edge.path,
                        object_ids=edge.object_ids,
                        glink_refs=edge.glink_refs,
                        points=edge.points,
                        fixed=edge.rigid,
                    ),
                    CONTACT_TOLERANCE,
                ):
                    chain = candidate_chain
                    break
        if chain is None:
            result = (route.fixed, False)
        else:
            result = (chain.fixed, chain.reference_conflict)
        route_fixed_cache[cache_key] = result
        return result

    for endpoint in sorted(snapshot.endpoints, key=lambda item: item.key):
        if not endpoint.supported:
            unsupported.append(
                _report(
                    endpoint,
                    DefectKind.UNSUPPORTED,
                    ReasonCode.UNSUPPORTED_PRIMITIVE,
                )
            )
            continue

        anchor_contact = any(
            _close(endpoint.point, anchor.point, CONTACT_TOLERANCE)
            and _compatible_existing_contact(
                endpoint,
                anchor.object_ids,
                anchor.glink_refs,
            )
            for anchor in snapshot.anchors
        )
        line_contact = any(
            route.path != endpoint.key.path
            and _point_on_route(endpoint.point, route, CONTACT_TOLERANCE)
            and target_route_fixed(route, endpoint.point)[0]
            and _compatible_existing_contact(
                endpoint,
                route.object_ids,
                route.glink_refs,
            )
            for route in snapshot.line_targets
        )
        if anchor_contact or line_contact:
            valid_contacts += 1
            continue

        semantic_keys: set[str] = set()
        saw_unfixed = False
        saw_conflict = False
        saw_too_far = False
        local_candidates: list[CandidateIntent] = []

        for anchor in snapshot.anchors:
            grade = _evidence(endpoint, anchor.object_ids, anchor.glink_refs)
            if grade is None:
                continue
            semantic_keys.add(anchor.key)
            distance = _distance(endpoint.point, anchor.point)
            if not _grade_allowed(grade, distance, snapshot.segment_length_p25):
                saw_too_far = True
                continue
            local_candidates.append(
                CandidateIntent(
                    key=(
                        f"{endpoint.key.path}:{endpoint.key.side.value}->"
                        f"{anchor.key}"
                    ),
                    endpoint=endpoint,
                    target=anchor,
                    evidence=grade,
                    semantic_rank=_anchor_rank(anchor),
                    distance=distance,
                    requires_connector=not _on_forward_ray(
                        endpoint,
                        anchor.point,
                        CONTACT_TOLERANCE,
                    ),
                )
            )

        for route in snapshot.line_targets:
            if route.path == endpoint.key.path:
                continue
            grade = _evidence(endpoint, route.object_ids, route.glink_refs)
            if grade is None:
                continue
            semantic_keys.add(route.key)
            for point in _line_target_connector_points(endpoint, route):
                fixed, conflict = target_route_fixed(route, point)
                if conflict:
                    saw_conflict = True
                    continue
                if not fixed:
                    saw_unfixed = True
                    continue
                distance = _distance(endpoint.point, point)
                if not _grade_allowed(grade, distance, snapshot.segment_length_p25):
                    saw_too_far = True
                    continue
                kind = (
                    AnchorKind.LINE_POINT
                    if point in route.points
                    else AnchorKind.VIRTUAL_JUNCTION
                )
                target = AnchorRecord(
                    key=f"{route.key}@{point[0]:.8f},{point[1]:.8f}",
                    kind=kind,
                    point=point,
                    object_ids=route.object_ids,
                    glink_refs=route.glink_refs,
                    exclusive=False,
                    target_path=route.path,
                )
                local_candidates.append(
                    CandidateIntent(
                        key=(
                            f"{endpoint.key.path}:{endpoint.key.side.value}->"
                            f"{target.key}"
                        ),
                        endpoint=endpoint,
                        target=target,
                        evidence=grade,
                        semantic_rank=_anchor_rank(target),
                        distance=distance,
                        requires_connector=True,
                    )
                )

        candidates.extend(local_candidates)
        if local_candidates:
            continue
        if semantic_keys:
            if saw_conflict:
                reason = ReasonCode.CHAIN_REFERENCE_CONFLICT
            elif saw_unfixed:
                reason = ReasonCode.FLOATING_CHAIN
            elif saw_too_far:
                reason = ReasonCode.GEOMETRY_UNSAFE
            else:
                reason = ReasonCode.AMBIGUOUS_TARGETS
            unresolved.append(
                _report(
                    endpoint,
                    DefectKind.UNRESOLVED_BREAK,
                    reason,
                    tuple(sorted(semantic_keys)),
                )
            )
        elif _is_boundary_exit(endpoint, snapshot.canvas_bounds):
            boundary.append(
                _report(
                    endpoint,
                    DefectKind.BOUNDARY_EXIT,
                    ReasonCode.BOUNDARY_EXIT_CANDIDATE,
                )
            )
        else:
            flying.append(
                _report(
                    endpoint,
                    DefectKind.FLYING_SUSPECT,
                    ReasonCode.NO_SEMANTIC_TARGET,
                )
            )

    # A single broken endpoint can be semantically close to many points on a
    # long referenced chain.  Keeping every projection would make the route
    # planner quadratic on domain-sized drawings and would not improve
    # the deterministic decision: the nearest semantic points are the only
    # ones that can win the lexicographic objective.  Preserve a larger set of
    # exclusive device/station targets for global matching and a smaller set
    # of non-exclusive virtual line points.
    unique_candidates: dict[tuple[EndpointKey, str], CandidateIntent] = {}
    for candidate in candidates:
        key = (candidate.endpoint.key, candidate.target.key)
        previous = unique_candidates.get(key)
        if previous is None or (
            candidate.evidence.value,
            candidate.distance,
            candidate.key,
        ) < (
            previous.evidence.value,
            previous.distance,
            previous.key,
        ):
            unique_candidates[key] = candidate
    grouped_candidates: dict[EndpointKey, list[CandidateIntent]] = defaultdict(list)
    for candidate in unique_candidates.values():
        grouped_candidates[candidate.endpoint.key].append(candidate)
    bounded_candidates: list[CandidateIntent] = []
    for endpoint_key in sorted(grouped_candidates):
        values = sorted(
            grouped_candidates[endpoint_key],
            key=lambda item: (
                0 if item.target.exclusive else 1,
                item.evidence.value,
                item.semantic_rank,
                item.distance,
                item.key,
            ),
        )
        best_evidence = min(
            0 if item.evidence is EvidenceGrade.A else 1
            for item in values
        )
        values = [
            item
            for item in values
            if (0 if item.evidence is EvidenceGrade.A else 1) == best_evidence
        ]
        if any(item.target.exclusive for item in values):
            values = [item for item in values if item.target.exclusive]
        exclusive = [item for item in values if item.target.exclusive][:8]
        nonexclusive = [item for item in values if not item.target.exclusive][:4]
        bounded_candidates.extend(exclusive + nonexclusive)

    return DefectDiscovery(
        snapshot=snapshot,
        topology=topology,
        valid_contacts=valid_contacts,
        candidates=tuple(sorted(bounded_candidates, key=lambda item: item.key)),
        unresolved=tuple(sorted(unresolved, key=lambda item: item.endpoint.key)),
        flying=tuple(sorted(flying, key=lambda item: item.endpoint.key)),
        boundary_exits=tuple(sorted(boundary, key=lambda item: item.endpoint.key)),
        unsupported=tuple(sorted(unsupported, key=lambda item: item.endpoint.key)),
    )


def _route_cost_tuple(
    intent: CandidateIntent,
    option: RouteOption,
) -> tuple[int, int, int, int, int, str]:
    evidence_rank = 0 if intent.evidence is EvidenceGrade.A else 1
    return (
        evidence_rank,
        intent.semantic_rank[0],
        int(intent.requires_connector),
        round(option.length * 1_000),
        option.bends,
        intent.key,
    )


def _route_scalar_cost(cost: tuple[int, int, int, int, int, str]) -> int:
    # A stable scalar is used only by the residual-flow implementation. The
    # final string key is deliberately not included in business cost.
    return (
        cost[0] * 10**15
        + cost[1] * 10**12
        + cost[2] * 10**10
        + cost[3] * 10**3
        + cost[4]
    )


def _min_cost_matching(
    endpoint_keys: tuple[EndpointKey, ...],
    edges: tuple[tuple[EndpointKey, str, int, CandidateIntent], ...],
    blocked: tuple[tuple[EndpointKey, str], ...] = (),
) -> tuple[int, int, dict[EndpointKey, tuple[str, CandidateIntent]]]:
    """Maximum-cardinality, minimum-cost bipartite matching.

    This compact successive-shortest-augmenting-path implementation avoids a
    new runtime dependency and is deterministic after the business cost tie.
    """

    blocked_set = set(blocked)
    endpoint_index = {key: index for index, key in enumerate(endpoint_keys)}
    target_keys = tuple(sorted({target for _, target, _, _ in edges}))
    target_index = {key: index for index, key in enumerate(target_keys)}
    source = 0
    endpoint_base = 1
    target_base = endpoint_base + len(endpoint_keys)
    sink = target_base + len(target_keys)
    size = sink + 1
    graph: list[list[list[int]]] = [[] for _ in range(size)]
    edge_payload: dict[tuple[int, int], tuple[EndpointKey, str, CandidateIntent]] = {}

    def add_edge(start: int, end: int, capacity: int, cost: int) -> None:
        graph[start].append([end, len(graph[end]), capacity, cost])
        graph[end].append([start, len(graph[start]) - 1, 0, -cost])

    for endpoint_key in endpoint_keys:
        add_edge(source, endpoint_base + endpoint_index[endpoint_key], 1, 0)
    for target_key in target_keys:
        add_edge(target_base + target_index[target_key], sink, 1, 0)
    ordered_edges = sorted(
        edges,
        key=lambda item: (item[0], item[1], item[2], item[3].key),
    )
    for endpoint_key, target_key, cost, intent in ordered_edges:
        if (endpoint_key, target_key) in blocked_set:
            continue
        start = endpoint_base + endpoint_index[endpoint_key]
        end = target_base + target_index[target_key]
        edge_index = len(graph[start])
        edge_payload[(start, edge_index)] = (
            endpoint_key,
            target_key,
            intent,
        )
        add_edge(start, end, 1, cost)

    flow = 0
    total_cost = 0
    while True:
        distances: list[int | None] = [None] * size
        previous: list[tuple[int, int] | None] = [None] * size
        in_queue = [False] * size
        distances[source] = 0
        queue: deque[int] = deque([source])
        in_queue[source] = True
        while queue:
            current = queue.popleft()
            in_queue[current] = False
            current_distance = distances[current]
            if current_distance is None:
                continue
            for edge_index, edge in enumerate(graph[current]):
                target, _reverse, capacity, cost = edge
                if capacity <= 0:
                    continue
                candidate_distance = current_distance + cost
                if (
                    distances[target] is None
                    or candidate_distance < distances[target]
                ):
                    distances[target] = candidate_distance
                    previous[target] = (current, edge_index)
                    if not in_queue[target]:
                        queue.append(target)
                        in_queue[target] = True
        if distances[sink] is None:
            break
        current = sink
        while current != source:
            previous_item = previous[current]
            if previous_item is None:
                break
            previous_node, edge_index = previous_item
            edge = graph[previous_node][edge_index]
            reverse_index = edge[1]
            edge[2] -= 1
            graph[current][reverse_index][2] += 1
            current = previous_node
        else:
            flow += 1
            total_cost += distances[sink]
            continue
        break

    selected: dict[EndpointKey, tuple[str, CandidateIntent]] = {}
    for endpoint_key in endpoint_keys:
        node = endpoint_base + endpoint_index[endpoint_key]
        for edge_index, edge in enumerate(graph[node]):
            target = edge[0]
            if not (target_base <= target < sink):
                continue
            if edge[2] != 0:
                continue
            payload = edge_payload.get((node, edge_index))
            if payload is not None:
                selected[payload[0]] = (payload[1], payload[2])
    return flow, total_cost, selected


def _repair_decision_from_option(
    intent: CandidateIntent,
    option: RouteOption,
) -> RepairDecision:
    reason = (
        ReasonCode.REPAIRED_RECIPROCAL_REF
        if intent.evidence is EvidenceGrade.A
        else ReasonCode.REPAIRED_DIRECT_REF_NEAR
    )
    return RepairDecision(
        endpoint=intent.endpoint,
        target=intent.target,
        old_point=intent.endpoint.point,
        new_point=intent.target.point,
        evidence=intent.evidence,
        reason=reason,
        distance=intent.distance,
        route_points=option.points,
        route_length=option.length,
        route_bends=option.bends,
        route_crossings=option.crossings,
    )


def resolve_global_candidates(
    discovery: DefectDiscovery,
    route_options: tuple[RouteOption, ...],
    route_failures: tuple[DefectReportItem, ...] = (),
) -> DefectAnalysis:
    """Resolve semantic candidates after the SVG layer has planned routes."""

    options_by_key = {option.candidate_key: option for option in route_options}
    by_endpoint: dict[EndpointKey, list[tuple[CandidateIntent, RouteOption]]] = defaultdict(list)
    for intent in discovery.candidates:
        option = options_by_key.get(intent.key)
        if option is not None:
            by_endpoint[intent.endpoint.key].append((intent, option))

    selected: dict[EndpointKey, RepairDecision] = {}
    unresolved: list[DefectReportItem] = list(discovery.unresolved)
    unresolved.extend(route_failures)
    exclusive_edges: list[tuple[EndpointKey, str, int, CandidateIntent]] = []
    edge_intents: dict[tuple[EndpointKey, str], CandidateIntent] = {}
    edge_options: dict[tuple[EndpointKey, str], RouteOption] = {}

    for endpoint_key, values in sorted(by_endpoint.items()):
        exclusive_values = [item for item in values if item[0].target.exclusive]
        nonexclusive_values = [item for item in values if not item[0].target.exclusive]
        if nonexclusive_values and not exclusive_values:
            ordered = sorted(
                nonexclusive_values,
                key=lambda item: _route_cost_tuple(*item),
            )
            best_score = _route_cost_tuple(*ordered[0])[:-1]
            best = [item for item in ordered if _route_cost_tuple(*item)[:-1] == best_score]
            if len({item[0].target.key for item in best}) > 1:
                unresolved.append(
                    _report(
                        ordered[0][0].endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.AMBIGUOUS_GLOBAL_TIE,
                        tuple(sorted(item[0].target.key for item in best)),
                    )
                )
                continue
            selected[endpoint_key] = _repair_decision_from_option(*best[0])
            continue
        for intent, option in exclusive_values:
            edge_key = (endpoint_key, intent.target.key)
            cost = _route_scalar_cost(_route_cost_tuple(intent, option))
            exclusive_edges.append((endpoint_key, intent.target.key, cost, intent))
            edge_intents[edge_key] = intent
            edge_options[edge_key] = option
        if not exclusive_values and nonexclusive_values:
            unresolved.append(
                _report(
                    nonexclusive_values[0][0].endpoint,
                    DefectKind.UNRESOLVED_BREAK,
                    ReasonCode.AMBIGUOUS_TARGETS,
                    tuple(sorted(item[0].target.key for item in nonexclusive_values)),
                )
            )

    endpoint_keys = tuple(sorted({item[0] for item in exclusive_edges}))
    neighbours: dict[object, set[object]] = defaultdict(set)
    for endpoint_key, target_key, _cost, _intent in exclusive_edges:
        endpoint_node = ("endpoint", endpoint_key)
        target_node = ("target", target_key)
        neighbours[endpoint_node].add(target_node)
        neighbours[target_node].add(endpoint_node)

    components: list[tuple[tuple[EndpointKey, ...], tuple[str, ...]]] = []
    unseen = set(neighbours)
    while unseen:
        start = min(unseen, key=repr)
        queue: deque[object] = deque([start])
        component: set[object] = set()
        unseen.remove(start)
        while queue:
            node = queue.popleft()
            component.add(node)
            for neighbour in neighbours[node]:
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    queue.append(neighbour)
        component_endpoints = tuple(
            sorted(node[1] for node in component if node[0] == "endpoint")
        )
        component_targets = tuple(
            sorted(node[1] for node in component if node[0] == "target")
        )
        components.append((component_endpoints, component_targets))

    for component_endpoints, component_targets in components:
        component_set = set(component_endpoints)
        component_edges = tuple(
            edge for edge in exclusive_edges if edge[0] in component_set
        )
        flow, cost, matching = _min_cost_matching(
            component_endpoints,
            component_edges,
        )
        tied_endpoints: set[EndpointKey] = set()
        if len(component_endpoints) <= 32:
            for endpoint_key, (target_key, _intent) in matching.items():
                alternative_flow, alternative_cost, alternative = _min_cost_matching(
                    component_endpoints,
                    component_edges,
                    blocked=((endpoint_key, target_key),),
                )
                if alternative_flow == flow and alternative_cost == cost:
                    tied_endpoints.add(endpoint_key)
                    tied_endpoints.update(
                        key
                        for key in component_endpoints
                        if matching.get(key, (None, None))[0]
                        != alternative.get(key, (None, None))[0]
                    )
        for endpoint_key in component_endpoints:
            if endpoint_key in tied_endpoints:
                candidates = tuple(
                    sorted(
                        target_key
                        for candidate_endpoint, target_key, _cost, _intent in component_edges
                        if candidate_endpoint == endpoint_key
                    )
                )
                endpoint = next(
                    item[0].endpoint
                    for item in by_endpoint[endpoint_key]
                    if item[0].target.exclusive
                )
                unresolved.append(
                    _report(
                        endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.AMBIGUOUS_GLOBAL_TIE,
                        candidates,
                    )
                )
                continue
            match = matching.get(endpoint_key)
            if match is None:
                endpoint = by_endpoint[endpoint_key][0][0].endpoint
                unresolved.append(
                    _report(
                        endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.AMBIGUOUS_TARGETS,
                        tuple(
                            sorted(
                                target_key
                                for candidate_endpoint, target_key, _cost, _intent in component_edges
                                if candidate_endpoint == endpoint_key
                            )
                        ),
                    )
                )
                continue
            target_key, intent = match
            option = edge_options[(endpoint_key, target_key)]
            selected[endpoint_key] = _repair_decision_from_option(intent, option)

    return DefectAnalysis(
        inspected_primitives=discovery.snapshot.inspected_primitives,
        inspected_endpoints=len(discovery.snapshot.endpoints),
        valid_contacts=discovery.valid_contacts,
        repair_candidates=tuple(
            sorted(selected.values(), key=lambda item: item.endpoint.key)
        ),
        unresolved=tuple(
            sorted(unresolved, key=lambda item: item.endpoint.key)
        ),
        flying=discovery.flying,
        boundary_exits=discovery.boundary_exits,
        unsupported=discovery.unsupported,
        unsupported_primitives=discovery.snapshot.unsupported_primitives,
        logical_chain_count=len(discovery.topology.chains),
    )


def _compatible_existing_contact(
    endpoint: EndpointRecord,
    target_object_ids: frozenset[str],
    target_refs: frozenset[str],
) -> bool:
    return (
        _evidence(endpoint, target_object_ids, target_refs) is not None
        or bool(endpoint.glink_refs & target_refs)
    )


def _report(
    endpoint: EndpointRecord,
    kind: DefectKind,
    reason: ReasonCode,
    candidate_keys: tuple[str, ...] = (),
) -> DefectReportItem:
    return DefectReportItem(endpoint, kind, reason, candidate_keys)


def analyze_defects(
    snapshot: DefectSnapshot,
    contact_tolerance: float = CONTACT_TOLERANCE,
) -> DefectAnalysis:
    valid_contacts = 0
    repairs: list[RepairDecision] = []
    unresolved: list[DefectReportItem] = []
    flying: list[DefectReportItem] = []
    boundary: list[DefectReportItem] = []
    unsupported: list[DefectReportItem] = []

    for endpoint in sorted(snapshot.endpoints, key=lambda item: item.key):
        if not endpoint.supported:
            unsupported.append(
                _report(
                    endpoint,
                    DefectKind.UNSUPPORTED,
                    ReasonCode.UNSUPPORTED_PRIMITIVE,
                )
            )
            continue

        anchor_contact = any(
            _close(endpoint.point, anchor.point, contact_tolerance)
            and _compatible_existing_contact(
                endpoint,
                anchor.object_ids,
                anchor.glink_refs,
            )
            for anchor in snapshot.anchors
        )
        line_contact = any(
            route.path != endpoint.key.path
            and route.fixed
            and _point_on_route(endpoint.point, route, contact_tolerance)
            and _compatible_existing_contact(
                endpoint,
                route.object_ids,
                route.glink_refs,
            )
            for route in snapshot.line_targets
        )
        if anchor_contact or line_contact:
            valid_contacts += 1
            continue

        candidates: list[_Candidate] = []
        semantic_keys: set[str] = set()
        saw_unfixed = False
        saw_off_ray = False
        saw_grade_b_too_far = False

        for anchor in snapshot.anchors:
            grade = _evidence(endpoint, anchor.object_ids, anchor.glink_refs)
            if grade is None:
                continue
            semantic_keys.add(anchor.key)
            distance = _distance(endpoint.point, anchor.point)
            if not _on_forward_ray(endpoint, anchor.point, contact_tolerance):
                saw_off_ray = True
                continue
            if not _grade_allowed(grade, distance, snapshot.segment_length_p25):
                saw_grade_b_too_far = True
                continue
            candidates.append(_Candidate(anchor.key, anchor, grade, distance))

        for route in snapshot.line_targets:
            if route.path == endpoint.key.path:
                continue
            grade = _evidence(endpoint, route.object_ids, route.glink_refs)
            if grade is None:
                continue
            semantic_keys.add(route.key)
            if not route.fixed:
                saw_unfixed = True
                continue
            points = _line_target_points(endpoint, route, contact_tolerance)
            if not points:
                saw_off_ray = True
                continue
            for point in points:
                distance = _distance(endpoint.point, point)
                if not _grade_allowed(grade, distance, snapshot.segment_length_p25):
                    saw_grade_b_too_far = True
                    continue
                target = AnchorRecord(
                    key=f"{route.key}@{point[0]:.8f},{point[1]:.8f}",
                    kind=AnchorKind.LINE_POINT,
                    point=point,
                    object_ids=route.object_ids,
                    glink_refs=route.glink_refs,
                    exclusive=False,
                    target_path=route.path,
                )
                candidates.append(_Candidate(route.key, target, grade, distance))

        if candidates:
            best_grade = min(
                (item.evidence for item in candidates),
                key=lambda grade: 0 if grade is EvidenceGrade.A else 1,
            )
            best = [item for item in candidates if item.evidence is best_grade]
            target_groups: dict[str, list[_Candidate]] = defaultdict(list)
            for item in best:
                target_groups[item.semantic_key].append(item)
            if len(target_groups) != 1:
                unresolved.append(
                    _report(
                        endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.AMBIGUOUS_TARGETS,
                        tuple(sorted(target_groups)),
                    )
                )
                continue
            group = next(iter(target_groups.values()))
            group.sort(key=lambda item: (item.distance, item.target.key))
            if (
                len(group) > 1
                and abs(group[0].distance - group[1].distance) <= contact_tolerance
                and group[0].target.point != group[1].target.point
            ):
                unresolved.append(
                    _report(
                        endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.AMBIGUOUS_TARGETS,
                        tuple(item.target.key for item in group),
                    )
                )
                continue
            chosen = group[0]
            reason = (
                ReasonCode.REPAIRED_RECIPROCAL_REF
                if chosen.evidence is EvidenceGrade.A
                else ReasonCode.REPAIRED_DIRECT_REF_NEAR
            )
            repairs.append(
                RepairDecision(
                    endpoint=endpoint,
                    target=chosen.target,
                    old_point=endpoint.point,
                    new_point=chosen.target.point,
                    evidence=chosen.evidence,
                    reason=reason,
                    distance=chosen.distance,
                )
            )
            continue

        if semantic_keys:
            if saw_unfixed:
                reason = ReasonCode.TARGET_NOT_FIXED
            elif saw_off_ray:
                reason = ReasonCode.TARGET_OFF_FORWARD_RAY
            elif saw_grade_b_too_far:
                reason = ReasonCode.GEOMETRY_UNSAFE
            else:
                reason = ReasonCode.AMBIGUOUS_TARGETS
            unresolved.append(
                _report(
                    endpoint,
                    DefectKind.UNRESOLVED_BREAK,
                    reason,
                    tuple(sorted(semantic_keys)),
                )
            )
        elif _is_boundary_exit(endpoint, snapshot.canvas_bounds):
            boundary.append(
                _report(
                    endpoint,
                    DefectKind.BOUNDARY_EXIT,
                    ReasonCode.BOUNDARY_EXIT_CANDIDATE,
                )
            )
        else:
            flying.append(
                _report(
                    endpoint,
                    DefectKind.FLYING_SUSPECT,
                    ReasonCode.NO_SEMANTIC_TARGET,
                )
            )

    conflicts: dict[str, list[RepairDecision]] = defaultdict(list)
    for repair in repairs:
        if repair.target.exclusive:
            conflicts[repair.target.key].append(repair)
    conflicted = {
        repair.endpoint.key
        for values in conflicts.values()
        if len(values) > 1
        for repair in values
    }
    accepted_repairs: list[RepairDecision] = []
    for repair in repairs:
        if repair.endpoint.key in conflicted:
            unresolved.append(
                _report(
                    repair.endpoint,
                    DefectKind.UNRESOLVED_BREAK,
                    ReasonCode.AMBIGUOUS_TARGETS,
                    (repair.target.key,),
                )
            )
        else:
            accepted_repairs.append(repair)

    return DefectAnalysis(
        inspected_primitives=snapshot.inspected_primitives,
        inspected_endpoints=len(snapshot.endpoints),
        valid_contacts=valid_contacts,
        repair_candidates=tuple(
            sorted(accepted_repairs, key=lambda item: item.endpoint.key)
        ),
        unresolved=tuple(sorted(unresolved, key=lambda item: item.endpoint.key)),
        flying=tuple(sorted(flying, key=lambda item: item.endpoint.key)),
        boundary_exits=tuple(sorted(boundary, key=lambda item: item.endpoint.key)),
        unsupported=tuple(sorted(unsupported, key=lambda item: item.endpoint.key)),
        unsupported_primitives=snapshot.unsupported_primitives,
    )


def finalize_analysis(
    analysis: DefectAnalysis,
    accepted: tuple[RepairDecision, ...],
    rejected: tuple[SafetyRejection, ...],
) -> DefectCorrectionResult:
    rejected_items = tuple(
        _report(
            decision.endpoint,
            DefectKind.UNRESOLVED_BREAK,
            reason,
            (decision.target.key,),
        )
        for decision, reason in rejected
    )
    return DefectCorrectionResult(
        inspected_primitives=analysis.inspected_primitives,
        inspected_endpoints=analysis.inspected_endpoints,
        valid_contacts=analysis.valid_contacts,
        repairs=tuple(sorted(accepted, key=lambda item: item.endpoint.key)),
        unresolved=tuple(
            sorted(
                analysis.unresolved + rejected_items,
                key=lambda item: item.endpoint.key,
            )
        ),
        flying=analysis.flying,
        boundary_exits=analysis.boundary_exits,
        unsupported=analysis.unsupported,
        unsupported_primitives=analysis.unsupported_primitives,
        logical_chain_count=analysis.logical_chain_count,
    )
