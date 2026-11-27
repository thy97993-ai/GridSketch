"""Deterministic external orthogonal routing over immutable geometry.

The module deliberately has no XML or UI dependency.  ``svg_core`` adapts
the reference-aware topology into these records and applies the resulting
plan transactionally.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from typing import Iterable, Sequence

from layout_config import CONFIG

WorldPoint = tuple[float, float]
WorldBox = tuple[float, float, float, float]
XmlPath = tuple[int, ...]

GEOMETRY_TOLERANCE = CONFIG["geometry_tolerance"]
MAX_TRACKS_PER_AXIS = CONFIG["external_max_tracks_per_axis"]
MAX_ASTAR_STATES_PER_CHAIN = CONFIG["external_max_astar_states_per_chain"]
MAX_ASTAR_CHAIN_ATTEMPTS = CONFIG["external_max_astar_chain_attempts"]
MAX_RIPUP_PASSES = CONFIG["external_max_ripup_passes"]
MAX_RIPUP_COMPONENT = CONFIG["external_max_ripup_component"]


class ExternalNodeKind(str, Enum):
    STATION_PORT = "station_port"
    DEVICE_TERMINAL = "device_terminal"
    JUNCTION = "junction"
    BRANCH = "branch"
    NETWORK_NODE = "network_node"
    FREE_ENDPOINT = "free_endpoint"


class ExternalObstacleKind(str, Enum):
    STATION = "station"
    DEVICE = "device"
    FIXED_ROUTE = "fixed_route"


class ExternalPriority(IntEnum):
    TRUNK = 0
    STATION_FEEDER = 1
    BRANCH_STRING = 2
    ORDINARY = 3


class ExternalIssueCode(str, Enum):
    CHAIN_REFERENCE_CONFLICT = "CHAIN_REFERENCE_CONFLICT"
    CHAIN_SCOPE_AMBIGUOUS = "CHAIN_SCOPE_AMBIGUOUS"
    ENDPOINT_DIRECTION_MISSING = "ENDPOINT_DIRECTION_MISSING"
    UNSUPPORTED_GEOMETRY = "UNSUPPORTED_GEOMETRY"
    NO_SAFE_EXTERNAL_ROUTE = "NO_SAFE_EXTERNAL_ROUTE"
    COLLINEAR_OVERLAP_UNRESOLVED = "COLLINEAR_OVERLAP_UNRESOLVED"
    MEMBER_REPARTITION_FAILED = "MEMBER_REPARTITION_FAILED"
    SEARCH_BUDGET_EXHAUSTED = "SEARCH_BUDGET_EXHAUSTED"
    NO_STRICT_IMPROVEMENT = "NO_STRICT_IMPROVEMENT"


@dataclass(frozen=True, slots=True)
class ExternalNode:
    key: str
    kind: ExternalNodeKind
    point: WorldPoint
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    outward_direction: str | None
    station_id: str | None


@dataclass(frozen=True, slots=True)
class ExternalEdge:
    key: str
    path: XmlPath
    start_node: str
    end_node: str
    points: tuple[WorldPoint, ...]
    source_interval: tuple[float, float]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    rigid: bool
    document_order: int


@dataclass(frozen=True, slots=True)
class ExternalChain:
    key: str
    member_edge_keys: tuple[str, ...]
    member_paths: tuple[XmlPath, ...]
    endpoint_nodes: tuple[str, str]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    reference_conflict: bool
    priority: ExternalPriority
    fixed: bool = False


@dataclass(frozen=True, slots=True)
class ExternalObstacle:
    key: str
    kind: ExternalObstacleKind
    bounds: WorldBox
    owner_key: str | None


@dataclass(frozen=True, slots=True)
class OccupiedSegment:
    owner_key: str
    start: WorldPoint
    end: WorldPoint
    object_ids: frozenset[str] = frozenset()
    glink_refs: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ExternalRoutingSnapshot:
    nodes: tuple[ExternalNode, ...]
    edges: tuple[ExternalEdge, ...]
    chains: tuple[ExternalChain, ...]
    obstacles: tuple[ExternalObstacle, ...]
    fixed_segments: tuple[OccupiedSegment, ...]
    clearance: float
    max_tracks_per_axis: int = MAX_TRACKS_PER_AXIS
    max_astar_states_per_chain: int = MAX_ASTAR_STATES_PER_CHAIN
    max_astar_chain_attempts: int = MAX_ASTAR_CHAIN_ATTEMPTS
    max_ripup_passes: int = MAX_RIPUP_PASSES
    # Optional broad-phase indexes.  They are populated by the SVG adapter;
    # small unit-test snapshots may omit them and transparently use the
    # immutable obstacle tuple instead.
    obstacles_by_min_x: tuple[ExternalObstacle, ...] = ()
    obstacles_by_min_y: tuple[ExternalObstacle, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalRoutingMetrics:
    chain_count: int
    orthogonal_chain_count: int
    total_length: float
    total_bends: int
    diagonal_segments: int
    perpendicular_crossings: int
    collinear_overlaps: int
    station_penetrations: int
    device_penetrations: int
    zero_length_segments: int


@dataclass(frozen=True, slots=True)
class ExternalRouteScore:
    length: float
    bends: int
    crossings: int
    deviation: float
    path_key: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ExternalRouteCandidate:
    points: tuple[WorldPoint, ...]
    score: ExternalRouteScore
    method: str


@dataclass(frozen=True, slots=True)
class ExternalMemberRoute:
    path: XmlPath
    source_interval: tuple[float, float]
    old_points: tuple[WorldPoint, ...]
    new_points: tuple[WorldPoint, ...]


@dataclass(frozen=True, slots=True)
class ExternalRouteProposal:
    chain_key: str
    priority: ExternalPriority
    combined_old_points: tuple[WorldPoint, ...]
    combined_new_points: tuple[WorldPoint, ...]
    member_routes: tuple[ExternalMemberRoute, ...]
    score: ExternalRouteScore
    method: str


@dataclass(frozen=True, slots=True)
class ExternalRouteSkip:
    chain_key: str
    code: ExternalIssueCode
    detail: str


@dataclass(frozen=True, slots=True)
class ExternalRoutingPlan:
    proposals: tuple[ExternalRouteProposal, ...]
    skipped: tuple[ExternalRouteSkip, ...]
    metrics_before: ExternalRoutingMetrics
    metrics_after: ExternalRoutingMetrics
    retained_chain_keys: tuple[str, ...]
    astar_routes: int
    ripup_components: int


@dataclass(frozen=True, slots=True)
class SparseTrackGraph:
    nodes: tuple[WorldPoint, ...]
    neighbours: tuple[tuple[int, tuple[int, ...]], ...]


@dataclass(frozen=True, slots=True)
class _RouteAttempt:
    candidate: ExternalRouteCandidate | None
    code: ExternalIssueCode | None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class _SingleChainResult:
    proposal: ExternalRouteProposal | None
    skip: ExternalRouteSkip | None
    retained: bool
    astar_routes: int
    forced_orthogonal: bool
    astar_attempts: int = 0


def _close(a: WorldPoint, b: WorldPoint, tolerance: float = GEOMETRY_TOLERANCE) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tolerance


def _segment_length(a: WorldPoint, b: WorldPoint) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _route_length(points: Sequence[WorldPoint]) -> float:
    return sum(_segment_length(a, b) for a, b in zip(points, points[1:]))


def _direction(a: WorldPoint, b: WorldPoint) -> str | None:
    if abs(a[0] - b[0]) <= GEOMETRY_TOLERANCE and b[1] > a[1] + GEOMETRY_TOLERANCE:
        return "DOWN"
    if abs(a[0] - b[0]) <= GEOMETRY_TOLERANCE and b[1] < a[1] - GEOMETRY_TOLERANCE:
        return "UP"
    if abs(a[1] - b[1]) <= GEOMETRY_TOLERANCE and b[0] > a[0] + GEOMETRY_TOLERANCE:
        return "RIGHT"
    if abs(a[1] - b[1]) <= GEOMETRY_TOLERANCE and b[0] < a[0] - GEOMETRY_TOLERANCE:
        return "LEFT"
    return None


def _remove_duplicate_points(points: Iterable[WorldPoint]) -> tuple[WorldPoint, ...]:
    result: list[WorldPoint] = []
    for point in points:
        if not result or not _close(result[-1], point):
            result.append((float(point[0]), float(point[1])))
    return tuple(result)


def _merge_monotonic_collinear(
    points: Iterable[WorldPoint],
    protected: Iterable[WorldPoint] = (),
) -> tuple[WorldPoint, ...]:
    values = list(_remove_duplicate_points(points))
    protected_keys = {
        (round(point[0], 8), round(point[1], 8)) for point in protected
    }
    changed = True
    while changed and len(values) > 2:
        changed = False
        result = [values[0]]
        for index in range(1, len(values) - 1):
            previous, current, following = values[index - 1:index + 2]
            current_key = (round(current[0], 8), round(current[1], 8))
            horizontal = (
                abs(previous[1] - current[1]) <= GEOMETRY_TOLERANCE
                and abs(current[1] - following[1]) <= GEOMETRY_TOLERANCE
                and min(previous[0], following[0]) - GEOMETRY_TOLERANCE
                <= current[0]
                <= max(previous[0], following[0]) + GEOMETRY_TOLERANCE
            )
            vertical = (
                abs(previous[0] - current[0]) <= GEOMETRY_TOLERANCE
                and abs(current[0] - following[0]) <= GEOMETRY_TOLERANCE
                and min(previous[1], following[1]) - GEOMETRY_TOLERANCE
                <= current[1]
                <= max(previous[1], following[1]) + GEOMETRY_TOLERANCE
            )
            if (horizontal or vertical) and current_key not in protected_keys:
                changed = True
                continue
            result.append(current)
        result.append(values[-1])
        values = result
    return tuple(values)


def _is_orthogonal(points: Sequence[WorldPoint]) -> bool:
    return all(
        _direction(a, b) is not None
        for a, b in zip(points, points[1:])
        if not _close(a, b)
    )


def _is_orthogonal_points(points: Sequence[WorldPoint]) -> bool:
    return _is_orthogonal(points)


def _bend_count(points: Sequence[WorldPoint]) -> int:
    directions = [
        _direction(a, b)
        for a, b in zip(points, points[1:])
        if not _close(a, b)
    ]
    return sum(first != second for first, second in zip(directions, directions[1:]))


def _point_on_segment(
    point: WorldPoint,
    start: WorldPoint,
    end: WorldPoint,
    tolerance: float = GEOMETRY_TOLERANCE,
) -> bool:
    if _direction(start, end) in {"LEFT", "RIGHT"}:
        return (
            abs(point[1] - start[1]) <= tolerance
            and min(start[0], end[0]) - tolerance <= point[0] <= max(start[0], end[0]) + tolerance
        )
    if _direction(start, end) in {"UP", "DOWN"}:
        return (
            abs(point[0] - start[0]) <= tolerance
            and min(start[1], end[1]) - tolerance <= point[1] <= max(start[1], end[1]) + tolerance
        )
    return _close(point, start, tolerance) or _close(point, end, tolerance)


def _segment_box_interior(
    start: WorldPoint,
    end: WorldPoint,
    bounds: WorldBox,
    tolerance: float,
) -> bool:
    min_x, min_y, max_x, max_y = bounds
    direction = _direction(start, end)
    if direction in {"LEFT", "RIGHT"}:
        if not (min_y + tolerance < start[1] < max_y - tolerance):
            return False
        return max(min(start[0], end[0]), min_x + tolerance) < min(max(start[0], end[0]), max_x - tolerance)
    if direction in {"UP", "DOWN"}:
        if not (min_x + tolerance < start[0] < max_x - tolerance):
            return False
        return max(min(start[1], end[1]), min_y + tolerance) < min(max(start[1], end[1]), max_y - tolerance)
    return True


def _point_in_box_interior(
    point: WorldPoint,
    bounds: WorldBox,
    tolerance: float = GEOMETRY_TOLERANCE,
) -> bool:
    min_x, min_y, max_x, max_y = bounds
    return (
        min_x + tolerance < point[0] < max_x - tolerance
        and min_y + tolerance < point[1] < max_y - tolerance
    )


def _collinear_overlap_length(
    first_start: WorldPoint,
    first_end: WorldPoint,
    second_start: WorldPoint,
    second_end: WorldPoint,
) -> float:
    first_direction = _direction(first_start, first_end)
    second_direction = _direction(second_start, second_end)
    if first_direction not in {"LEFT", "RIGHT", "UP", "DOWN"} or first_direction is None:
        return 0.0
    if second_direction not in {"LEFT", "RIGHT", "UP", "DOWN"} or second_direction is None:
        return 0.0
    if first_direction in {"LEFT", "RIGHT"} and second_direction in {"LEFT", "RIGHT"}:
        if abs(first_start[1] - second_start[1]) > GEOMETRY_TOLERANCE:
            return 0.0
        return max(
            0.0,
            min(max(first_start[0], first_end[0]), max(second_start[0], second_end[0]))
            - max(min(first_start[0], first_end[0]), min(second_start[0], second_end[0])),
        )
    if first_direction in {"UP", "DOWN"} and second_direction in {"UP", "DOWN"}:
        if abs(first_start[0] - second_start[0]) > GEOMETRY_TOLERANCE:
            return 0.0
        return max(
            0.0,
            min(max(first_start[1], first_end[1]), max(second_start[1], second_end[1]))
            - max(min(first_start[1], first_end[1]), min(second_start[1], second_end[1])),
        )
    return 0.0


def _proper_perpendicular_crossing(
    first_start: WorldPoint,
    first_end: WorldPoint,
    second_start: WorldPoint,
    second_end: WorldPoint,
) -> bool:
    first_direction = _direction(first_start, first_end)
    second_direction = _direction(second_start, second_end)
    if first_direction not in {"LEFT", "RIGHT"} or second_direction not in {"UP", "DOWN"}:
        if second_direction not in {"LEFT", "RIGHT"} or first_direction not in {"UP", "DOWN"}:
            return False
        first_start, first_end, second_start, second_end = second_start, second_end, first_start, first_end
    crossing = (second_start[0], first_start[1])
    return (
        _point_on_segment(crossing, first_start, first_end)
        and _point_on_segment(crossing, second_start, second_end)
        and not _close(crossing, first_start)
        and not _close(crossing, first_end)
        and not _close(crossing, second_start)
        and not _close(crossing, second_end)
    )


def _compatible_segment(a: OccupiedSegment, b: ExternalEdge | OccupiedSegment) -> bool:
    return bool(
        (a.object_ids & b.object_ids)
        or (a.object_ids & b.glink_refs)
        or (a.glink_refs & b.object_ids)
        or (a.glink_refs & b.glink_refs)
    )


def _segment_violates_occupancy(
    start: WorldPoint,
    end: WorldPoint,
    owner_key: str,
    object_ids: frozenset[str],
    glink_refs: frozenset[str],
    occupied: Sequence[OccupiedSegment],
) -> tuple[bool, int]:
    candidate = OccupiedSegment(owner_key, start, end, object_ids, glink_refs)
    direction = _direction(start, end)
    if direction not in {"LEFT", "RIGHT", "UP", "DOWN"}:
        return True, 0
    min_x, max_x = sorted((start[0], end[0]))
    min_y, max_y = sorted((start[1], end[1]))
    crossings = 0
    for other in occupied:
        if other.owner_key == owner_key:
            continue
        other_direction = _direction(other.start, other.end)
        if other_direction not in {"LEFT", "RIGHT", "UP", "DOWN"}:
            continue
        other_min_x, other_max_x = sorted((other.start[0], other.end[0]))
        other_min_y, other_max_y = sorted((other.start[1], other.end[1]))
        if direction in {"LEFT", "RIGHT"}:
            if other_direction in {"LEFT", "RIGHT"}:
                if abs(start[1] - other.start[1]) > GEOMETRY_TOLERANCE:
                    continue
                if other_max_x <= min_x + GEOMETRY_TOLERANCE or max_x <= other_min_x + GEOMETRY_TOLERANCE:
                    continue
                if not _compatible_segment(candidate, other):
                    return True, crossings
            else:
                if other_max_x < min_x - GEOMETRY_TOLERANCE or other_min_x > max_x + GEOMETRY_TOLERANCE:
                    continue
                if other_max_y < min_y - GEOMETRY_TOLERANCE or other_min_y > max_y + GEOMETRY_TOLERANCE:
                    continue
                crossings += int(_proper_perpendicular_crossing(start, end, other.start, other.end))
        else:
            if other_direction in {"UP", "DOWN"}:
                if abs(start[0] - other.start[0]) > GEOMETRY_TOLERANCE:
                    continue
                if other_max_y <= min_y + GEOMETRY_TOLERANCE or max_y <= other_min_y + GEOMETRY_TOLERANCE:
                    continue
                if not _compatible_segment(candidate, other):
                    return True, crossings
            else:
                if other_max_x < min_x - GEOMETRY_TOLERANCE or other_min_x > max_x + GEOMETRY_TOLERANCE:
                    continue
                if other_max_y < min_y - GEOMETRY_TOLERANCE or other_min_y > max_y + GEOMETRY_TOLERANCE:
                    continue
                crossings += int(_proper_perpendicular_crossing(start, end, other.start, other.end))
    return False, crossings


def _route_deviation(source: Sequence[WorldPoint], candidate: Sequence[WorldPoint]) -> float:
    if not source or not candidate:
        return 0.0
    return sum(
        min(_segment_distance_to_point(point, source) for point in candidate)
        for point in source
    )


def _segment_distance_to_point(point: WorldPoint, route: Sequence[WorldPoint]) -> float:
    best = math.inf
    for start, end in zip(route, route[1:]):
        direction = _direction(start, end)
        if direction in {"LEFT", "RIGHT"}:
            projection = (min(max(point[0], min(start[0], end[0])), max(start[0], end[0])), start[1])
        elif direction in {"UP", "DOWN"}:
            projection = (start[0], min(max(point[1], min(start[1], end[1])), max(start[1], end[1])))
        else:
            length_sq = _segment_length(start, end) ** 2
            if length_sq <= GEOMETRY_TOLERANCE:
                projection = start
            else:
                ratio = ((point[0] - start[0]) * (end[0] - start[0]) + (point[1] - start[1]) * (end[1] - start[1])) / length_sq
                ratio = max(0.0, min(1.0, ratio))
                projection = (start[0] + ratio * (end[0] - start[0]), start[1] + ratio * (end[1] - start[1]))
        best = min(best, _segment_length(point, projection))
    return best


def _path_key(points: Sequence[WorldPoint]) -> tuple[tuple[int, int], ...]:
    return tuple((round(point[0] * 1_000_000), round(point[1] * 1_000_000)) for point in points)


def _endpoint_direction_ok(
    points: Sequence[WorldPoint],
    start_direction: str | None,
    end_direction: str | None,
) -> bool:
    segments = [
        _direction(a, b)
        for a, b in zip(points, points[1:])
        if not _close(a, b)
    ]
    if not segments:
        return False
    if start_direction and segments[0] != start_direction:
        return False
    if end_direction:
        opposite = {"LEFT": "RIGHT", "RIGHT": "LEFT", "UP": "DOWN", "DOWN": "UP"}
        if segments[-1] != opposite[end_direction]:
            return False
    return True


def _candidate(
    points: Iterable[WorldPoint],
    source: Sequence[WorldPoint],
    start_node: ExternalNode,
    end_node: ExternalNode,
    snapshot: ExternalRoutingSnapshot,
    occupied: Sequence[OccupiedSegment],
    owner_key: str,
    object_ids: frozenset[str],
    glink_refs: frozenset[str],
    method: str,
) -> ExternalRouteCandidate | None:
    normalized = _merge_monotonic_collinear(points, (start_node.point, end_node.point))
    if len(normalized) < 2 or not _is_orthogonal(normalized):
        return None
    if not _close(normalized[0], start_node.point) or not _close(normalized[-1], end_node.point):
        return None
    start_direction = (
        start_node.outward_direction
        if start_node.kind in {
            ExternalNodeKind.STATION_PORT,
            ExternalNodeKind.DEVICE_TERMINAL,
        }
        else None
    )
    end_direction = (
        end_node.outward_direction
        if end_node.kind in {
            ExternalNodeKind.STATION_PORT,
            ExternalNodeKind.DEVICE_TERMINAL,
        }
        else None
    )
    if not _endpoint_direction_ok(normalized, start_direction, end_direction):
        return None
    crossings = 0
    for segment_index, (start, end) in enumerate(zip(normalized, normalized[1:])):
        if _close(start, end):
            return None
        for obstacle in _relevant_obstacles(snapshot, start, end):
            target_contact = (
                segment_index == 0
                and start_node.kind is ExternalNodeKind.DEVICE_TERMINAL
                and obstacle.owner_key is not None
                and obstacle.owner_key in start_node.object_ids
            ) or (
                segment_index == len(normalized) - 2
                and end_node.kind is ExternalNodeKind.DEVICE_TERMINAL
                and obstacle.owner_key is not None
                and obstacle.owner_key in end_node.object_ids
            )
            if target_contact:
                continue
            expanded = _expand_box(obstacle.bounds, snapshot.clearance)
            if _segment_box_interior(start, end, expanded, GEOMETRY_TOLERANCE):
                return None
        bad, added_crossings = _segment_violates_occupancy(
            start, end, owner_key, object_ids, glink_refs, occupied
        )
        if bad:
            return None
        crossings += added_crossings
    score = ExternalRouteScore(
        length=_route_length(normalized),
        bends=_bend_count(normalized),
        crossings=crossings,
        deviation=_route_deviation(source, normalized),
        path_key=_path_key(normalized),
    )
    return ExternalRouteCandidate(normalized, score, method)


def _expand_box(bounds: WorldBox, clearance: float) -> WorldBox:
    min_x, min_y, max_x, max_y = bounds
    return (min_x - clearance, min_y - clearance, max_x + clearance, max_y + clearance)


def _relevant_obstacles(
    snapshot: ExternalRoutingSnapshot,
    start: WorldPoint,
    end: WorldPoint,
) -> Iterable[ExternalObstacle]:
    """Yield only obstacles whose broad bounding interval meets a segment.

    The exact interior test still happens in ``_candidate`` and the sparse
    graph builder.  This broad phase is deliberately conservative, but avoids
    repeatedly scanning every device for every candidate segment on a large
    SVG such as EXAMPLE-A.
    """

    direction = _direction(start, end)
    if direction in {"LEFT", "RIGHT"}:
        low, high = sorted((start[0], end[0]))
        indexed = snapshot.obstacles_by_min_x or tuple(
            sorted(snapshot.obstacles, key=lambda item: (item.bounds[0], item.key))
        )
        for obstacle in indexed:
            if obstacle.bounds[0] - snapshot.clearance > high + GEOMETRY_TOLERANCE:
                break
            if obstacle.bounds[2] + snapshot.clearance < low - GEOMETRY_TOLERANCE:
                continue
            yield obstacle
        return
    if direction in {"UP", "DOWN"}:
        low, high = sorted((start[1], end[1]))
        indexed = snapshot.obstacles_by_min_y or tuple(
            sorted(snapshot.obstacles, key=lambda item: (item.bounds[1], item.key))
        )
        for obstacle in indexed:
            if obstacle.bounds[1] - snapshot.clearance > high + GEOMETRY_TOLERANCE:
                break
            if obstacle.bounds[3] + snapshot.clearance < low - GEOMETRY_TOLERANCE:
                continue
            yield obstacle
        return
    yield from snapshot.obstacles


def choose_best_route(candidates: Sequence[ExternalRouteCandidate]) -> ExternalRouteCandidate:
    if not candidates:
        raise ValueError("候选路线为空")
    return min(
        candidates,
        key=lambda item: (
            item.score.length,
            item.score.bends,
            item.score.crossings,
            item.score.deviation,
            item.score.path_key,
        ),
    )


def _tracks_for(
    chain: ExternalChain,
    snapshot: ExternalRoutingSnapshot,
    start: ExternalNode,
    end: ExternalNode,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    xs = {start.point[0], end.point[0]}
    ys = {start.point[1], end.point[1]}
    span = max(
        abs(start.point[0] - end.point[0]),
        abs(start.point[1] - end.point[1]),
        snapshot.clearance,
    )
    margin = max(4.0 * snapshot.clearance, 0.5 * span, 1.0)
    window = (
        min(start.point[0], end.point[0]) - margin,
        min(start.point[1], end.point[1]) - margin,
        max(start.point[0], end.point[0]) + margin,
        max(start.point[1], end.point[1]) + margin,
    )

    def in_window(bounds: WorldBox) -> bool:
        return not (
            bounds[2] < window[0]
            or bounds[0] > window[2]
            or bounds[3] < window[1]
            or bounds[1] > window[3]
        )

    edge_by_key = {edge.key: edge for edge in snapshot.edges}
    for edge_key in chain.member_edge_keys:
        edge = edge_by_key.get(edge_key)
        if edge is None:
            continue
        for point in edge.points:
            xs.add(point[0])
            ys.add(point[1])
    for obstacle in snapshot.obstacles:
        if not in_window(obstacle.bounds):
            continue
        min_x, min_y, max_x, max_y = _expand_box(obstacle.bounds, snapshot.clearance)
        xs.update((min_x, max_x))
        ys.update((min_y, max_y))
    for segment in snapshot.fixed_segments:
        if not in_window((
            min(segment.start[0], segment.end[0]),
            min(segment.start[1], segment.end[1]),
            max(segment.start[0], segment.end[0]),
            max(segment.start[1], segment.end[1]),
        )):
            continue
        xs.update((segment.start[0], segment.end[0]))
        ys.update((segment.start[1], segment.end[1]))
    # Keep the graph sparse and local to the chain.  The closest tracks are
    # more useful than a dense pixel grid and are scale-independent.
    def limit(values: set[float], reference: float) -> tuple[float, ...]:
        ordered = sorted(values, key=lambda value: (abs(value - reference), value))
        return tuple(sorted(ordered[: snapshot.max_tracks_per_axis]))

    return limit(xs, (start.point[0] + end.point[0]) / 2), limit(ys, (start.point[1] + end.point[1]) / 2)


def build_sparse_track_graph(
    chain: ExternalChain,
    snapshot: ExternalRoutingSnapshot,
    occupied: Sequence[OccupiedSegment] = (),
) -> SparseTrackGraph:
    node_by_key = {node.key: node for node in snapshot.nodes}
    start = node_by_key[chain.endpoint_nodes[0]]
    end = node_by_key[chain.endpoint_nodes[1]]
    xs, ys = _tracks_for(chain, snapshot, start, end)
    values = sorted({(x, y) for x in xs for y in ys})
    visible: list[WorldPoint] = []
    for point in values:
        if any(
            _point_in_box_interior(
                point,
                _expand_box(obstacle.bounds, snapshot.clearance),
                GEOMETRY_TOLERANCE,
            )
            for obstacle in snapshot.obstacles
        ):
            continue
        visible.append(point)
    for point in (start.point, end.point):
        if point not in visible:
            visible.append(point)
    visible = sorted(set(visible))
    neighbours: dict[int, set[int]] = defaultdict(set)
    by_x: dict[int, list[int]] = defaultdict(list)
    by_y: dict[int, list[int]] = defaultdict(list)
    for index, point in enumerate(visible):
        by_x[round(point[0] / GEOMETRY_TOLERANCE)].append(index)
        by_y[round(point[1] / GEOMETRY_TOLERANCE)].append(index)

    def connect_adjacent(groups: dict[int, list[int]], axis: int) -> None:
        for values in groups.values():
            values.sort(key=lambda index: (visible[index][axis], visible[index]))
            for first_index, second_index in zip(values, values[1:]):
                a, b = visible[first_index], visible[second_index]
                if _direction(a, b) is None:
                    continue
                if any(
                    _segment_box_interior(
                        a,
                        b,
                        _expand_box(item.bounds, snapshot.clearance),
                        GEOMETRY_TOLERANCE,
                    )
                    for item in _relevant_obstacles(snapshot, a, b)
                ):
                    continue
                bad, _ = _segment_violates_occupancy(
                    a,
                    b,
                    chain.key,
                    chain.object_ids,
                    chain.glink_refs,
                    occupied,
                )
                if bad:
                    continue
                neighbours[first_index].add(second_index)
                neighbours[second_index].add(first_index)

    connect_adjacent(by_x, 1)
    connect_adjacent(by_y, 0)
    return SparseTrackGraph(
        tuple(visible),
        tuple((index, tuple(sorted(neighbours.get(index, ())))) for index in range(len(visible))),
    )


def _astar(
    chain: ExternalChain,
    source: Sequence[WorldPoint],
    start_node: ExternalNode,
    end_node: ExternalNode,
    snapshot: ExternalRoutingSnapshot,
    occupied: Sequence[OccupiedSegment],
    edge: ExternalEdge,
) -> _RouteAttempt:
    graph = build_sparse_track_graph(chain, snapshot, occupied)
    index_by_point = {point: index for index, point in enumerate(graph.nodes)}
    start = index_by_point.get(start_node.point)
    goal = index_by_point.get(end_node.point)
    if start is None or goal is None:
        return _RouteAttempt(None, ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE, "端点不在稀疏轨道图中")
    neighbour_map = dict(graph.neighbours)
    queue: list[tuple[float, float, int, int, tuple[tuple[int, int], ...], int, str | None, tuple[int, ...]]] = []
    initial = graph.nodes[start]
    heapq.heappush(queue, (_segment_length(initial, end_node.point), 0.0, 0, 0, (_path_key((initial,))[0],), start, None, (start,)))
    best: dict[tuple[int, str | None], tuple[float, int, int, tuple[tuple[int, int], ...]]] = {}
    popped = 0
    while queue:
        estimate, length, bends, crossings, path_key, current, incoming, path_indices = heapq.heappop(queue)
        popped += 1
        if popped > snapshot.max_astar_states_per_chain:
            return _RouteAttempt(None, ExternalIssueCode.SEARCH_BUDGET_EXHAUSTED, "超过单链 A* 状态上限")
        state = (current, incoming)
        old = best.get(state)
        score_prefix = (length, bends, crossings, path_key)
        if old is not None and old <= score_prefix:
            continue
        best[state] = score_prefix
        if current == goal:
            points = tuple(graph.nodes[index] for index in path_indices)
            result = _candidate(points, source, start_node, end_node, snapshot, occupied, chain.key, edge.object_ids, edge.glink_refs, "ASTAR")
            if result is not None:
                return _RouteAttempt(result, None)
        for neighbour in neighbour_map.get(current, ()):
            next_point = graph.nodes[neighbour]
            direction = _direction(graph.nodes[current], next_point)
            if direction is None:
                continue
            new_length = length + _segment_length(graph.nodes[current], next_point)
            new_bends = bends + int(incoming is not None and direction != incoming)
            bad, added_crossings = _segment_violates_occupancy(
                graph.nodes[current], next_point, chain.key, edge.object_ids, edge.glink_refs, occupied
            )
            if bad:
                continue
            new_crossings = crossings + added_crossings
            new_key = path_key + (_path_key((next_point,))[0],)
            heuristic = abs(next_point[0] - end_node.point[0]) + abs(next_point[1] - end_node.point[1])
            heapq.heappush(queue, (new_length + heuristic, new_length, new_bends, new_crossings, new_key, neighbour, direction, path_indices + (neighbour,)))
    return _RouteAttempt(None, ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE, "稀疏轨道图无可行路径")


def _candidate_routes(
    chain: ExternalChain,
    edge: ExternalEdge,
    start_node: ExternalNode,
    end_node: ExternalNode,
    snapshot: ExternalRoutingSnapshot,
    occupied: Sequence[OccupiedSegment],
    allow_astar: bool = True,
) -> tuple[ExternalRouteCandidate, ...]:
    candidates: list[ExternalRouteCandidate] = []
    source = _merge_monotonic_collinear(
        _oriented_points(edge, start_node.key),
        (start_node.point, end_node.point),
    )
    if _is_orthogonal(source):
        item = _candidate(source, source, start_node, end_node, snapshot, occupied, chain.key, edge.object_ids, edge.glink_refs, "ORIGINAL")
        if item is not None:
            candidates.append(item)
            # A legal Manhattan route is already globally shortest.  It may
            # still cross another route (crossings are only a secondary
            # metric), so do not spend the expensive obstacle/A* search on a
            # route that cannot improve the primary objective.
            manhattan = abs(start_node.point[0] - end_node.point[0]) + abs(start_node.point[1] - end_node.point[1])
            if abs(item.score.length - manhattan) <= GEOMETRY_TOLERANCE:
                return (item,)
            # Try the two direct L-shaped alternatives before constructing
            # obstacle tracks.  Existing multi-bend routes often collapse to
            # one of these in constant time; only a blocked/improvable case
            # needs the wider Z/A* search below.
            quick_options = (
                (start_node.point, (end_node.point[0], start_node.point[1]), end_node.point),
                (start_node.point, (start_node.point[0], end_node.point[1]), end_node.point),
            )
            quick_candidates = [
                candidate
                for option in quick_options
                for candidate in (
                    _candidate(option, source, start_node, end_node, snapshot, occupied, chain.key, edge.object_ids, edge.glink_refs, "L"),
                )
                if candidate is not None
            ]
            if quick_candidates:
                quick_best = choose_best_route(quick_candidates)
                if (
                    quick_best.score.length,
                    quick_best.score.bends,
                    quick_best.score.crossings,
                    quick_best.score.deviation,
                ) < (
                    item.score.length,
                    item.score.bends,
                    item.score.crossings,
                    item.score.deviation,
                ):
                    return (quick_best,)
    start, end = start_node.point, end_node.point
    direct_options: list[tuple[WorldPoint, ...]] = []
    if abs(start[0] - end[0]) <= GEOMETRY_TOLERANCE or abs(start[1] - end[1]) <= GEOMETRY_TOLERANCE:
        direct_options.append((start, end))
    direct_options.extend(((start, (end[0], start[1]), end), (start, (start[0], end[1]), end)))
    xs, ys = _tracks_for(chain, snapshot, start_node, end_node)
    candidate_xs = tuple(
        sorted(xs, key=lambda value: (abs(value - start[0]), value))[:4]
    )
    candidate_ys = tuple(
        sorted(ys, key=lambda value: (abs(value - start[1]), value))[:4]
    )
    for x in candidate_xs:
        direct_options.append((start, (x, start[1]), (x, end[1]), end))
    for y in candidate_ys:
        direct_options.append((start, (start[0], y), (end[0], y), end))
    for points in direct_options:
        item = _candidate(points, source, start_node, end_node, snapshot, occupied, chain.key, edge.object_ids, edge.glink_refs, "DIRECT" if len(points) == 2 else ("L" if len(_remove_duplicate_points(points)) == 3 else "Z"))
        if item is not None:
            candidates.append(item)
    # A* is an explicitly bounded fallback.  Most station/device intervals
    # are solved by the direct/L/Z candidates and do not pay the graph cost.
    if not candidates and allow_astar:
        astar = _astar(chain, source, start_node, end_node, snapshot, occupied, edge)
        if astar.candidate is not None:
            candidates.append(astar.candidate)
    return tuple({(item.score.path_key, item.method): item for item in candidates}.values())


def _ordered_edges(chain: ExternalChain, snapshot: ExternalRoutingSnapshot) -> tuple[ExternalEdge, ...]:
    edges = {edge.key: edge for edge in snapshot.edges}
    remaining = [edges[key] for key in chain.member_edge_keys if key in edges]
    if not remaining:
        return ()
    ordered: list[ExternalEdge] = []
    current = chain.endpoint_nodes[0]
    while remaining:
        match = next((edge for edge in remaining if edge.start_node == current or edge.end_node == current), None)
        if match is None:
            return ()
        ordered.append(match)
        remaining.remove(match)
        current = match.end_node if match.start_node == current else match.start_node
    if current != chain.endpoint_nodes[1]:
        return ()
    return tuple(ordered)


def _oriented_points(edge: ExternalEdge, start_node: str) -> tuple[WorldPoint, ...]:
    if edge.start_node == start_node:
        return edge.points
    return tuple(reversed(edge.points))


def _combined(points: Sequence[Sequence[WorldPoint]]) -> tuple[WorldPoint, ...]:
    result: list[WorldPoint] = []
    for route in points:
        for point in route:
            if not result or not _close(result[-1], point):
                result.append(point)
    return tuple(result)


def _aggregate_score(points: Sequence[WorldPoint], source: Sequence[WorldPoint], crossings: int) -> ExternalRouteScore:
    normalized = _merge_monotonic_collinear(points)
    return ExternalRouteScore(_route_length(normalized), _bend_count(normalized), crossings, _route_deviation(source, normalized), _path_key(normalized))


def _segments_for_snapshot(snapshot: ExternalRoutingSnapshot) -> tuple[OccupiedSegment, ...]:
    nodes = {node.key: node for node in snapshot.nodes}
    edges = {edge.key: edge for edge in snapshot.edges}
    values: list[OccupiedSegment] = list(snapshot.fixed_segments)
    for chain in snapshot.chains:
        for edge_key in chain.member_edge_keys:
            edge = edges.get(edge_key)
            if edge is None or edge.rigid:
                continue
            for start, end in zip(edge.points, edge.points[1:]):
                values.append(OccupiedSegment(chain.key, start, end, edge.object_ids, edge.glink_refs))
    return tuple(values)


def measure_external_routing(snapshot: ExternalRoutingSnapshot) -> ExternalRoutingMetrics:
    edges = {edge.key: edge for edge in snapshot.edges}
    segments = _segments_for_snapshot(snapshot)
    total_length = 0.0
    total_bends = 0
    diagonals = 0
    orthogonal_chains = 0
    for chain in snapshot.chains:
        chain_points: list[WorldPoint] = []
        chain_orthogonal = True
        has_external_edge = False
        for edge_key in chain.member_edge_keys:
            edge = edges.get(edge_key)
            if edge is None or edge.rigid:
                continue
            has_external_edge = True
            chain_points.extend(edge.points if not chain_points else edge.points[1:])
            for start, end in zip(edge.points, edge.points[1:]):
                total_length += _segment_length(start, end)
                if _direction(start, end) is None:
                    diagonals += 1
                    chain_orthogonal = False
        total_bends += _bend_count(_remove_duplicate_points(chain_points))
        orthogonal_chains += int(has_external_edge and chain_orthogonal)
    overlaps = 0
    crossings = 0
    for index, first in enumerate(segments):
        for second in segments[index + 1:]:
            if first.owner_key == second.owner_key:
                continue
            overlap = _collinear_overlap_length(first.start, first.end, second.start, second.end)
            if overlap > GEOMETRY_TOLERANCE and not _compatible_segment(first, second):
                overlaps += 1
            elif _proper_perpendicular_crossing(first.start, first.end, second.start, second.end):
                crossings += 1
    station_penetrations = 0
    device_penetrations = 0
    zero_lengths = 0
    for segment in segments:
        if _close(segment.start, segment.end):
            zero_lengths += 1
        for obstacle in snapshot.obstacles:
            if _segment_box_interior(segment.start, segment.end, _expand_box(obstacle.bounds, snapshot.clearance), GEOMETRY_TOLERANCE):
                if obstacle.kind is ExternalObstacleKind.STATION:
                    station_penetrations += 1
                elif obstacle.kind is ExternalObstacleKind.DEVICE:
                    device_penetrations += 1
    return ExternalRoutingMetrics(
        chain_count=len(snapshot.chains),
        orthogonal_chain_count=orthogonal_chains,
        total_length=total_length,
        total_bends=total_bends,
        diagonal_segments=diagonals,
        perpendicular_crossings=crossings,
        collinear_overlaps=overlaps,
        station_penetrations=station_penetrations,
        device_penetrations=device_penetrations,
        zero_length_segments=zero_lengths,
    )


def _replace_snapshot_edges(
    snapshot: ExternalRoutingSnapshot,
    proposals: Sequence[ExternalRouteProposal],
) -> ExternalRoutingSnapshot:
    replacements = {
        member.path: member.new_points
        for proposal in proposals
        for member in proposal.member_routes
    }
    edges = tuple(
        replace(edge, points=replacements.get(edge.path, edge.points))
        for edge in snapshot.edges
    )
    return replace(snapshot, edges=edges)


def _proposal_segments(
    proposal: ExternalRouteProposal,
    chain: ExternalChain,
) -> tuple[OccupiedSegment, ...]:
    return tuple(
        OccupiedSegment(
            owner_key=chain.key,
            start=start,
            end=end,
            object_ids=chain.object_ids,
            glink_refs=chain.glink_refs,
        )
        for member in proposal.member_routes
        for start, end in zip(member.new_points, member.new_points[1:])
    )


def _plan_single_chain(
    chain: ExternalChain,
    snapshot: ExternalRoutingSnapshot,
    occupied: Sequence[OccupiedSegment],
    allow_astar: bool = True,
) -> _SingleChainResult:
    if chain.fixed:
        return _SingleChainResult(None, None, True, 0, False)
    if chain.reference_conflict:
        return _SingleChainResult(
            None,
            ExternalRouteSkip(chain.key, ExternalIssueCode.CHAIN_REFERENCE_CONFLICT, "逻辑链引用集合冲突"),
            False,
            0,
            False,
        )
    nodes = {node.key: node for node in snapshot.nodes}
    ordered = _ordered_edges(chain, snapshot)
    start_node = nodes.get(chain.endpoint_nodes[0])
    end_node = nodes.get(chain.endpoint_nodes[1])
    if not ordered or start_node is None or end_node is None:
        return _SingleChainResult(
            None,
            ExternalRouteSkip(chain.key, ExternalIssueCode.CHAIN_SCOPE_AMBIGUOUS, "逻辑链成员无法按固定端点连续排序"),
            False,
            0,
            False,
        )
    member_routes: list[ExternalMemberRoute] = []
    old_routes: list[tuple[WorldPoint, ...]] = []
    new_routes: list[tuple[WorldPoint, ...]] = []
    methods: list[str] = []
    current_node = start_node.key
    astar_routes = 0
    astar_attempts = 0
    for edge in ordered:
        next_node_key = edge.end_node if edge.start_node == current_node else edge.start_node
        next_node = nodes.get(next_node_key)
        if next_node is None:
            return _SingleChainResult(
                None,
                ExternalRouteSkip(chain.key, ExternalIssueCode.CHAIN_SCOPE_AMBIGUOUS, f"成员边 {edge.key} 的端点不存在"),
                False,
                astar_routes,
                False,
                astar_attempts,
            )
        source = _oriented_points(edge, current_node)
        candidates = _candidate_routes(
            chain,
            edge,
            nodes[current_node],
            next_node,
            snapshot,
            occupied,
            allow_astar=allow_astar,
        )
        if allow_astar and (not candidates or any(candidate.method == "ASTAR" for candidate in candidates)):
            astar_attempts += 1
        if not candidates:
            issue_code = (
                ExternalIssueCode.SEARCH_BUDGET_EXHAUSTED
                if not allow_astar
                else ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE
            )
            detail = (
                f"成员边 {edge.key} 未找到安全正交候选（A* 全局预算已用尽）"
                if not allow_astar
                else f"成员边 {edge.key} 无安全正交候选"
            )
            return _SingleChainResult(
                None,
                ExternalRouteSkip(chain.key, issue_code, detail),
                False,
                astar_routes,
                False,
                astar_attempts,
            )
        chosen = choose_best_route(candidates)
        astar_routes += int(chosen.method == "ASTAR")
        oriented_new = chosen.points if current_node == edge.start_node else tuple(reversed(chosen.points))
        member_routes.append(ExternalMemberRoute(edge.path, edge.source_interval, edge.points, oriented_new))
        old_routes.append(source)
        new_routes.append(oriented_new)
        methods.append(chosen.method)
        current_node = next_node_key
    old_combined = _combined(old_routes)
    new_combined = _combined(new_routes)
    source_invalid = (
        not _is_orthogonal_points(old_combined)
        or any(
            _close(start, end)
            for route in old_routes
            for start, end in zip(route, route[1:])
        )
    )
    crossings = sum(
        _proper_perpendicular_crossing(a, b, other.start, other.end)
        for a, b in zip(new_combined, new_combined[1:])
        for other in occupied
        if other.owner_key != chain.key
    )
    score = _aggregate_score(new_combined, old_combined, crossings)
    old_score = _aggregate_score(old_combined, old_combined, 0)
    if not source_invalid and (
        score.length,
        score.bends,
        score.crossings,
        score.deviation,
    ) >= (
        old_score.length,
        old_score.bends,
        old_score.crossings,
        old_score.deviation,
    ):
        return _SingleChainResult(None, None, True, astar_routes, False, astar_attempts)
    proposal = ExternalRouteProposal(
        chain.key,
        chain.priority,
        old_combined,
        new_combined,
        tuple(member_routes),
        score,
        "+".join(sorted(set(methods))),
    )
    return _SingleChainResult(proposal, None, False, astar_routes, source_invalid, astar_attempts)


def route_external_chains(
    snapshot: ExternalRoutingSnapshot,
) -> ExternalRoutingPlan:
    chains = sorted(snapshot.chains, key=lambda chain: (int(chain.priority), chain.key))
    chain_by_key = {chain.key: chain for chain in chains}
    occupied: list[OccupiedSegment] = list(snapshot.fixed_segments)
    proposals: dict[str, ExternalRouteProposal] = {}
    skipped: dict[str, ExternalRouteSkip] = {}
    retained: set[str] = set()
    astar_routes = 0
    astar_budget = max(0, snapshot.max_astar_chain_attempts)
    # A* is valuable for small/medium drawings, but a domain export can
    # contain thousands of chains.  Keep the desktop action responsive on
    # those inputs: direct/L/Z candidates still run for every chain, while
    # chains needing graph search are reported with SEARCH_BUDGET_EXHAUSTED.
    if len(chains) > 500:
        astar_budget = 0
    forced_orthogonal = 0
    segments_by_chain: dict[str, tuple[OccupiedSegment, ...]] = {}
    for chain in chains:
        attempt = _plan_single_chain(
            chain,
            snapshot,
            occupied,
            allow_astar=astar_budget > 0,
        )
        astar_routes += attempt.astar_routes
        astar_budget = max(0, astar_budget - attempt.astar_attempts)
        forced_orthogonal += int(attempt.forced_orthogonal)
        if attempt.proposal is not None:
            proposals[chain.key] = attempt.proposal
            segments = _proposal_segments(attempt.proposal, chain)
            segments_by_chain[chain.key] = segments
            occupied.extend(segments)
        elif attempt.skip is not None:
            skipped[chain.key] = attempt.skip
        elif attempt.retained:
            retained.add(chain.key)

    ripup_components = 0
    if snapshot.max_ripup_passes:
        for chain in chains:
            failed = skipped.get(chain.key)
            if failed is None or failed.code not in {
                ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE,
                ExternalIssueCode.COLLINEAR_OVERLAP_UNRESOLVED,
            }:
                continue
            victims = [
                chain_by_key[key]
                for key in sorted(proposals)
                if chain_by_key[key].priority >= chain.priority
            ][:MAX_RIPUP_COMPONENT - 1]
            if not victims:
                continue
            victim_keys = {victim.key for victim in victims}
            retry_occupied = list(snapshot.fixed_segments)
            for key, segments in segments_by_chain.items():
                if key not in victim_keys and key != chain.key:
                    retry_occupied.extend(segments)
            local_results: list[tuple[ExternalChain, _SingleChainResult]] = []
            local_occupied = list(retry_occupied)
            all_local = sorted((*victims, chain), key=lambda item: (int(item.priority), item.key))
            failed_local = False
            for local_chain in all_local:
                result = _plan_single_chain(
                    local_chain,
                    snapshot,
                    local_occupied,
                    allow_astar=astar_budget > 0,
                )
                local_results.append((local_chain, result))
                astar_budget = max(0, astar_budget - result.astar_attempts)
                if result.skip is not None:
                    failed_local = True
                    break
                if result.proposal is not None:
                    local_occupied.extend(_proposal_segments(result.proposal, local_chain))
            if failed_local:
                continue
            for key in victim_keys:
                proposals.pop(key, None)
                retained.discard(key)
                skipped.pop(key, None)
                segments_by_chain.pop(key, None)
            skipped.pop(chain.key, None)
            retained.discard(chain.key)
            occupied = retry_occupied
            for local_chain, result in local_results:
                astar_routes += result.astar_routes
                forced_orthogonal += int(result.forced_orthogonal)
                if result.proposal is not None:
                    proposals[local_chain.key] = result.proposal
                    segments = _proposal_segments(result.proposal, local_chain)
                    segments_by_chain[local_chain.key] = segments
                    occupied.extend(segments)
                elif result.retained:
                    retained.add(local_chain.key)
            ripup_components += 1
            break
    ordered_proposals = tuple(proposals[key] for key in sorted(proposals))
    ordered_skips = tuple(skipped[key] for key in sorted(skipped))
    derived = _replace_snapshot_edges(snapshot, ordered_proposals)
    return ExternalRoutingPlan(
        proposals=ordered_proposals,
        skipped=ordered_skips,
        metrics_before=measure_external_routing(snapshot),
        metrics_after=measure_external_routing(derived),
        retained_chain_keys=tuple(sorted(retained)),
        astar_routes=astar_routes,
        ripup_components=ripup_components,
    )


def repartition_route_to_members(
    chain: ExternalChain,
    edges: Sequence[ExternalEdge],
    new_points: Sequence[WorldPoint],
) -> tuple[ExternalMemberRoute, ...] | ExternalRouteSkip:
    """Partition one continuous route without changing member XML identities.

    Semantic edge endpoints are fixed.  Pure degree-2 member boundaries are
    placed by cumulative source-interval ratios, always on a horizontal or
    vertical segment of the new route.
    """
    edge_by_key = {edge.key: edge for edge in edges}
    ordered = [edge_by_key[key] for key in chain.member_edge_keys if key in edge_by_key]
    if len(ordered) != len(chain.member_edge_keys) or len(new_points) < 2:
        return ExternalRouteSkip(chain.key, ExternalIssueCode.MEMBER_REPARTITION_FAILED, "成员边缺失或新路线为空")
    lengths = [max(abs(edge.source_interval[1] - edge.source_interval[0]), _route_length(edge.points)) for edge in ordered]
    total = sum(lengths)
    if total <= GEOMETRY_TOLERANCE:
        return ExternalRouteSkip(chain.key, ExternalIssueCode.MEMBER_REPARTITION_FAILED, "成员累计长度为零")
    cumulative = [0.0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    route_lengths = [0.0]
    for start, end in zip(new_points, new_points[1:]):
        route_lengths.append(route_lengths[-1] + _segment_length(start, end))

    def at_distance(distance: float) -> WorldPoint:
        for index, (start, end) in enumerate(zip(new_points, new_points[1:])):
            if route_lengths[index + 1] + GEOMETRY_TOLERANCE >= distance:
                length = route_lengths[index + 1] - route_lengths[index]
                if length <= GEOMETRY_TOLERANCE:
                    return start
                ratio = (distance - route_lengths[index]) / length
                return (start[0] + ratio * (end[0] - start[0]), start[1] + ratio * (end[1] - start[1]))
        return new_points[-1]

    def route_slice(
        start_distance: float,
        end_distance: float,
    ) -> tuple[WorldPoint, ...]:
        values: list[WorldPoint] = [at_distance(start_distance)]
        values.extend(
            point
            for index, point in enumerate(new_points[1:-1], start=1)
            if start_distance + GEOMETRY_TOLERANCE
            < route_lengths[index]
            < end_distance - GEOMETRY_TOLERANCE
        )
        values.append(at_distance(end_distance))
        deduplicated: list[WorldPoint] = []
        for point in values:
            if not deduplicated or not _close(deduplicated[-1], point):
                deduplicated.append(point)
        return tuple(deduplicated)

    result: list[ExternalMemberRoute] = []
    for index, edge in enumerate(ordered):
        start_distance = route_lengths[-1] * cumulative[index] / total
        end_distance = route_lengths[-1] * cumulative[index + 1] / total
        member_points = route_slice(start_distance, end_distance)
        start_point = member_points[0]
        end_point = member_points[-1]
        if _close(start_point, end_point):
            return ExternalRouteSkip(chain.key, ExternalIssueCode.MEMBER_REPARTITION_FAILED, f"成员边 {edge.key} 分段后为零长度")
        result.append(ExternalMemberRoute(edge.path, edge.source_interval, edge.points, member_points))
    return tuple(result)
