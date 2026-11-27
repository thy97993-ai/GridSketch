"""Deterministic, XML-free station-internal orthogonal routing.

The module deliberately knows nothing about lxml or PySide.  ``svg_core`` turns
its world-coordinate SVG snapshot into these immutable records, applies the
returned plan, and performs the authoritative semantic validation.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from layout_config import CONFIG

WorldPoint = tuple[float, float]
WorldBox = tuple[float, float, float, float]
XmlPath = tuple[int, ...]

EPSILON = CONFIG["station_epsilon"]


def _coordinate_key(value: float) -> float:
    return round(float(value), 7)


class _OccupancyIndex:
    """Orientation/coordinate buckets for fast collinear-overlap checks."""

    def __init__(self) -> None:
        self.horizontal: dict[float, list[tuple[XmlPath, float, float]]] = {}
        self.vertical: dict[float, list[tuple[XmlPath, float, float]]] = {}

    def add(self, path: XmlPath, start: WorldPoint, end: WorldPoint) -> None:
        if abs(start[1] - end[1]) <= EPSILON:
            self.horizontal.setdefault(_coordinate_key(start[1]), []).append(
                (path, min(start[0], end[0]), max(start[0], end[0]))
            )
        elif abs(start[0] - end[0]) <= EPSILON:
            self.vertical.setdefault(_coordinate_key(start[0]), []).append(
                (path, min(start[1], end[1]), max(start[1], end[1]))
            )

    def add_all(self, segments: Iterable[tuple[XmlPath, WorldPoint, WorldPoint]]) -> None:
        for path, start, end in segments:
            self.add(path, start, end)

    def query(self, horizontal: bool, coordinate: float) -> tuple[tuple[XmlPath, float, float], ...]:
        buckets = self.horizontal if horizontal else self.vertical
        return tuple(buckets.get(_coordinate_key(coordinate), ()))


class StationAnchorKind(str, Enum):
    DEVICE_TERMINAL = "device_terminal"
    BUS_CONTACT = "bus_contact"
    JUNCTION = "junction"
    BRANCH = "branch"
    TOPOLOGY_REPAIR = "topology_repair"
    EXTERNAL_FIXED = "external_fixed"


class StationObstacleKind(str, Enum):
    DEVICE = "device"
    UNRELATED_STATION = "unrelated_station"
    OCCUPIED_LINE = "occupied_line"


class StationIssueCode(str, Enum):
    STATION_FRAME_AMBIGUOUS = "STATION_FRAME_AMBIGUOUS"
    STATION_OWNERSHIP_AMBIGUOUS = "STATION_OWNERSHIP_AMBIGUOUS"
    INTERNAL_ANCHOR_AMBIGUOUS = "INTERNAL_ANCHOR_AMBIGUOUS"
    BOTTOM_PORT_BLOCKED = "BOTTOM_PORT_BLOCKED"
    NO_SAFE_STATION_ROUTE = "NO_SAFE_STATION_ROUTE"
    UNRELATED_STATION_PENETRATION = "UNRELATED_STATION_PENETRATION"
    UNSUPPORTED_GEOMETRY = "UNSUPPORTED_GEOMETRY"


@dataclass(frozen=True, slots=True)
class StationFrame:
    key: str
    station_id: str
    room_bounds: WorldBox
    member_bounds: WorldBox
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    source_path: XmlPath


@dataclass(frozen=True, slots=True)
class StationAnchor:
    key: str
    kind: StationAnchorKind
    point: WorldPoint
    station_id: str
    path: XmlPath
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    outward_direction: str | None = None


@dataclass(frozen=True, slots=True)
class StationLine:
    path: XmlPath
    svg_id: str
    points: tuple[WorldPoint, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    anchor_keys: tuple[str, ...]
    rigid_bus: bool
    document_order: int


@dataclass(frozen=True, slots=True)
class StationObstacle:
    key: str
    kind: StationObstacleKind
    bounds: WorldBox
    station_id: str | None


@dataclass(frozen=True, slots=True)
class StationSkip:
    station_id: str | None
    path: XmlPath | None
    code: StationIssueCode
    detail: str


@dataclass(frozen=True, slots=True)
class StationRoutingSnapshot:
    stations: tuple[StationFrame, ...]
    lines: tuple[StationLine, ...]
    anchors: tuple[StationAnchor, ...]
    obstacles: tuple[StationObstacle, ...]
    clearance: float
    preflight_skips: tuple[StationSkip, ...] = ()


@dataclass(frozen=True, slots=True)
class BoundaryCrossing:
    side: str
    point: WorldPoint
    segment_index: int
    segment_fraction: float


@dataclass(frozen=True, slots=True)
class StationRouteScope:
    key: str
    station_id: str
    path: XmlPath
    points: tuple[WorldPoint, ...]
    crossings: tuple[BoundaryCrossing, ...]
    anchor_keys: tuple[str, ...]
    mutable_interval: tuple[float, float]
    document_order: int


class ExitClassification(str, Enum):
    RELIABLE_BOTTOM = "reliable_bottom"
    MIGRATABLE = "migratable"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class StationPort:
    station_id: str
    path: XmlPath
    point: WorldPoint
    stub_end: WorldPoint
    reliable: bool
    source_side: str


@dataclass(frozen=True, slots=True)
class StationExitObservation:
    kind: ExitClassification
    port: StationPort | None
    source_sides: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StationRouteProposal:
    station_ids: tuple[str, ...]
    path: XmlPath
    old_points: tuple[WorldPoint, ...]
    new_points: tuple[WorldPoint, ...]
    anchor_keys: tuple[str, ...]
    ports: tuple[StationPort, ...]
    bends: int
    length: float
    crossings: int
    deviation: float


@dataclass(frozen=True, slots=True)
class StationOptimizationPlan:
    proposals: tuple[StationRouteProposal, ...]
    ports: tuple[StationPort, ...]
    skipped: tuple[StationSkip, ...]


def _point_close(first: WorldPoint, second: WorldPoint, tolerance: float = EPSILON) -> bool:
    return abs(first[0] - second[0]) <= tolerance and abs(first[1] - second[1]) <= tolerance


def _inside(point: WorldPoint, box: WorldBox, tolerance: float = EPSILON) -> bool:
    return (
        box[0] + tolerance < point[0] < box[2] - tolerance
        and box[1] + tolerance < point[1] < box[3] - tolerance
    )


def _inside_or_on(point: WorldPoint, box: WorldBox, tolerance: float = EPSILON) -> bool:
    return (
        box[0] - tolerance <= point[0] <= box[2] + tolerance
        and box[1] - tolerance <= point[1] <= box[3] + tolerance
    )


def _on_boundary(point: WorldPoint, box: WorldBox, tolerance: float = EPSILON) -> bool:
    return (
        box[0] - tolerance <= point[0] <= box[2] + tolerance
        and box[1] - tolerance <= point[1] <= box[3] + tolerance
        and (
            abs(point[0] - box[0]) <= tolerance
            or abs(point[0] - box[2]) <= tolerance
            or abs(point[1] - box[1]) <= tolerance
            or abs(point[1] - box[3]) <= tolerance
        )
    )


def _segment_crossings(start: WorldPoint, end: WorldPoint, box: WorldBox) -> tuple[tuple[float, str, WorldPoint], ...]:
    min_x, min_y, max_x, max_y = box
    dx, dy = end[0] - start[0], end[1] - start[1]
    raw: list[tuple[float, str, WorldPoint]] = []
    for side, value, delta, low, high, axis in (
        ("left", min_x, dx, min_y, max_y, 0),
        ("right", max_x, dx, min_y, max_y, 0),
        ("top", min_y, dy, min_x, max_x, 1),
        ("bottom", max_y, dy, min_x, max_x, 1),
    ):
        if abs(delta) <= EPSILON:
            continue
        origin = start[0] if axis == 0 else start[1]
        ratio = (value - origin) / delta
        if ratio < -EPSILON or ratio > 1.0 + EPSILON:
            continue
        point = (start[0] + ratio * dx, start[1] + ratio * dy)
        coordinate = point[1] if axis == 0 else point[0]
        if low - EPSILON <= coordinate <= high + EPSILON:
            raw.append((max(0.0, min(1.0, ratio)), side, point))
    unique: dict[tuple[int, str, int, int], tuple[float, str, WorldPoint]] = {}
    for ratio, side, point in raw:
        key = (round(ratio * 1e9), side, round(point[0] * 1e9), round(point[1] * 1e9))
        unique[key] = (ratio, side, point)
    return tuple(sorted(unique.values(), key=lambda item: (item[0], item[1])))


def segment_box_crossings(
    start: WorldPoint,
    end: WorldPoint,
    bounds: WorldBox,
) -> tuple[tuple[str, WorldPoint], ...]:
    """Return boundary intersections in segment order, without XML semantics."""

    return tuple((side, point) for _, side, point in _segment_crossings(start, end, bounds))


def _route_distance(points: Iterable[WorldPoint]) -> float:
    values = tuple(points)
    return sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(values, values[1:]))


def _cumulative_distances(points: tuple[WorldPoint, ...]) -> tuple[float, ...]:
    result = [0.0]
    for start, end in zip(points, points[1:]):
        result.append(result[-1] + abs(end[0] - start[0]) + abs(end[1] - start[1]))
    return tuple(result)


def _station_mutable_interval(
    line: StationLine,
    station: StationFrame,
    crossings: tuple[BoundaryCrossing, ...],
    anchors: dict[str, StationAnchor],
) -> tuple[float, float]:
    distances = _cumulative_distances(line.points)
    crossing_distances = [
        distances[item.segment_index] + item.segment_fraction * (
            distances[item.segment_index + 1] - distances[item.segment_index]
        )
        for item in crossings
    ]
    if len(crossing_distances) != 1:
        return (0.0, distances[-1])
    crossing = crossing_distances[0]
    internal = [
        _distance_on_route(anchor.point, line.points)
        for anchor in anchors.values()
        if anchor.path == line.path and anchor.station_id == station.station_id and _inside(anchor.point, station.room_bounds)
    ]
    internal = [value for value in internal if value is not None and value <= crossing + EPSILON]
    start = max(internal) if internal else max(0.0, crossing - min(distances[-1] * 0.25, max(station.room_bounds[2] - station.room_bounds[0], station.room_bounds[3] - station.room_bounds[1])))
    external = [
        _distance_on_route(anchor.point, line.points)
        for anchor in anchors.values()
        if anchor.path == line.path and anchor.station_id == station.station_id and not _inside(anchor.point, station.room_bounds)
    ]
    external = [value for value in external if value is not None and value >= crossing - EPSILON]
    end = min(external) if external else min(distances[-1], crossing + max(1.0, distances[-1] * 0.25))
    return (min(start, end), max(start, end))


def _distance_on_route(point: WorldPoint, route: tuple[WorldPoint, ...]) -> float | None:
    total = 0.0
    for start, end in zip(route, route[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = abs(dx) + abs(dy)
        if length <= EPSILON:
            continue
        cross = (point[0] - start[0]) * dy - (point[1] - start[1]) * dx
        if abs(cross) <= EPSILON * max(length, 1.0) and min(start[0], end[0]) - EPSILON <= point[0] <= max(start[0], end[0]) + EPSILON and min(start[1], end[1]) - EPSILON <= point[1] <= max(start[1], end[1]) + EPSILON:
            return total + abs(point[0] - start[0]) + abs(point[1] - start[1])
        total += length
    if route and _point_close(point, route[-1]):
        return total
    return None


def build_station_scopes(snapshot: StationRoutingSnapshot) -> tuple[StationRouteScope, ...]:
    anchor_by_key = {item.key: item for item in snapshot.anchors}
    scopes: list[StationRouteScope] = []
    for line in sorted(snapshot.lines, key=lambda item: (item.document_order, item.path)):
        if line.rigid_bus or len(line.points) < 2:
            continue
        anchored_station_ids = {
            anchor_by_key[key].station_id
            for key in line.anchor_keys
            if key in anchor_by_key
        }
        matching = [
            station for station in snapshot.stations
            if (line.glink_refs & station.object_ids)
            or (line.object_ids & station.glink_refs)
            or station.station_id in anchored_station_ids
        ]
        for station in matching:
            crossings: list[BoundaryCrossing] = []
            for index, (start, end) in enumerate(zip(line.points, line.points[1:])):
                length = abs(end[0] - start[0]) + abs(end[1] - start[1])
                if length <= EPSILON:
                    continue
                for side, point in segment_box_crossings(start, end, station.room_bounds):
                    ratio = (abs(point[0] - start[0]) + abs(point[1] - start[1])) / length
                    crossings.append(BoundaryCrossing(side, point, index, ratio))
            if not crossings:
                # A line wholly contained by the station is still a station
                # scope: its original vertices are semantic/geometry anchors
                # and its diagonal segments may be orthogonalized in place.
                if not all(
                    _inside_or_on(point, station.room_bounds)
                    for point in line.points
                ):
                    continue
            station_keys = tuple(
                key for key in line.anchor_keys
                if key in anchor_by_key and anchor_by_key[key].station_id == station.station_id
            )
            scopes.append(StationRouteScope(
                key=f"{station.station_id}:{line.path}",
                station_id=station.station_id,
                path=line.path,
                points=line.points,
                crossings=tuple(sorted(crossings, key=lambda item: (item.segment_index, item.segment_fraction, item.side))),
                anchor_keys=station_keys,
                mutable_interval=_station_mutable_interval(line, station, tuple(crossings), anchor_by_key),
                document_order=line.document_order,
            ))
    return tuple(sorted(scopes, key=lambda item: (item.station_id, item.document_order, item.path)))


def station_stub_length(station: StationFrame, clearance: float) -> float:
    return max(2.0 * clearance, 0.10 * (station.room_bounds[3] - station.room_bounds[1]))


def classify_station_exit(
    scope: StationRouteScope,
    station: StationFrame,
    clearance: float,
) -> StationExitObservation:
    bottom = [item for item in scope.crossings if item.side == "bottom"]
    sides = tuple(item.side for item in scope.crossings)
    if len(bottom) == 1 and len(scope.crossings) == 1:
        crossing = bottom[0]
        start, end = scope.points[crossing.segment_index:crossing.segment_index + 2]
        vertical = abs(start[0] - end[0]) <= EPSILON
        downward = max(start[1], end[1]) > station.room_bounds[3] + EPSILON
        if vertical and downward:
            point = crossing.point
            return StationExitObservation(
                ExitClassification.RELIABLE_BOTTOM,
                StationPort(scope.station_id, scope.path, point, (point[0], max(start[1], end[1])), True, "bottom"),
                sides,
            )
    return StationExitObservation(ExitClassification.MIGRATABLE, None, sides)


def bottom_port_candidates(
    station: StationFrame,
    *,
    internal_x: float,
    external_x: float,
    occupied_x: tuple[float, ...],
    obstacle_boxes: tuple[WorldBox, ...],
    clearance: float,
) -> tuple[WorldPoint, ...]:
    min_x, _, max_x, bottom_y = station.room_bounds
    margin = max(2.0 * clearance, 0.05 * (max_x - min_x))
    values = sorted({internal_x, external_x, *occupied_x})
    result: list[WorldPoint] = []
    for value in values:
        x = min(max(value, min_x + margin), max_x - margin)
        if any(
            box[0] - clearance <= x <= box[2] + clearance
            and box[1] - clearance <= bottom_y <= box[3] + clearance
            for box in obstacle_boxes
        ):
            continue
        result.append((x, bottom_y))
    return tuple(dict.fromkeys(result))


def _normalize_route(points: Iterable[WorldPoint]) -> tuple[WorldPoint, ...]:
    values: list[WorldPoint] = []
    for point in points:
        if values and _point_close(values[-1], point):
            continue
        values.append(point)
    changed = True
    while changed and len(values) >= 3:
        changed = False
        output = [values[0]]
        for index, point in enumerate(values[1:-1], start=1):
            previous = output[-1]
            following = values[index + 1]
            if (abs(previous[0] - point[0]) <= EPSILON and abs(point[0] - following[0]) <= EPSILON) or (abs(previous[1] - point[1]) <= EPSILON and abs(point[1] - following[1]) <= EPSILON):
                changed = True
                continue
            output.append(point)
        output.append(values[-1])
        values = output
    return tuple(values)


def _insert_required_points(
    route: tuple[WorldPoint, ...],
    required: Iterable[WorldPoint],
) -> tuple[WorldPoint, ...]:
    values = list(route)
    for point in required:
        if any(_point_close(point, current) for current in values):
            continue
        inserted = False
        for index, (start, end) in enumerate(zip(values, values[1:])):
            horizontal = abs(start[1] - end[1]) <= EPSILON
            vertical = abs(start[0] - end[0]) <= EPSILON
            if horizontal and abs(point[1] - start[1]) <= EPSILON and min(start[0], end[0]) - EPSILON <= point[0] <= max(start[0], end[0]) + EPSILON:
                values.insert(index + 1, point)
                inserted = True
                break
            if vertical and abs(point[0] - start[0]) <= EPSILON and min(start[1], end[1]) - EPSILON <= point[1] <= max(start[1], end[1]) + EPSILON:
                values.insert(index + 1, point)
                inserted = True
                break
        if not inserted:
            # A required semantic point must never be appended as a new
            # endpoint: doing so would silently detach the original line end.
            # The caller treats an empty result as an unsafe candidate and
            # reports/skips it instead.
            return ()
    return tuple(values)


def _all_orthogonal(points: Iterable[WorldPoint]) -> bool:
    values = tuple(points)
    return all(abs(a[0] - b[0]) <= EPSILON or abs(a[1] - b[1]) <= EPSILON for a, b in zip(values, values[1:]))


def _segment_box_interior(start: WorldPoint, end: WorldPoint, box: WorldBox, *, allow_boundary: bool = False) -> bool:
    if abs(start[0] - end[0]) > EPSILON and abs(start[1] - end[1]) > EPSILON:
        return True
    if abs(start[0] - end[0]) <= EPSILON:
        x = start[0]
        lo, hi = sorted((start[1], end[1]))
        return box[0] + (0 if allow_boundary else EPSILON) < x < box[2] - (0 if allow_boundary else EPSILON) and hi > box[1] + EPSILON and lo < box[3] - EPSILON
    y = start[1]
    lo, hi = sorted((start[0], end[0]))
    return box[1] + (0 if allow_boundary else EPSILON) < y < box[3] - (0 if allow_boundary else EPSILON) and hi > box[0] + EPSILON and lo < box[2] - EPSILON


def _illegal_overlap(
    route: tuple[WorldPoint, ...],
    occupied: _OccupancyIndex | Iterable[tuple[WorldPoint, WorldPoint] | tuple[XmlPath, WorldPoint, WorldPoint]],
    *,
    exclude_path: XmlPath | None = None,
) -> bool:
    return _illegal_overlap_for_path(route, occupied, exclude_path=exclude_path)


def _illegal_overlap_for_path(
    route: tuple[WorldPoint, ...],
    occupied: _OccupancyIndex | Iterable[tuple[WorldPoint, WorldPoint] | tuple[XmlPath, WorldPoint, WorldPoint]],
    *,
    exclude_path: XmlPath | None = None,
) -> bool:
    for start, end in zip(route, route[1:]):
        if abs(start[0] - end[0]) <= EPSILON and abs(start[1] - end[1]) <= EPSILON:
            return True
        horizontal = abs(start[1] - end[1]) <= EPSILON
        if isinstance(occupied, _OccupancyIndex):
            for owner, other_min, other_max in occupied.query(
                horizontal,
                start[1] if horizontal else start[0],
            ):
                if exclude_path is not None and owner == exclude_path:
                    continue
                current_min, current_max = (
                    (min(start[0], end[0]), max(start[0], end[0]))
                    if horizontal
                    else (min(start[1], end[1]), max(start[1], end[1]))
                )
                if min(current_max, other_max) - max(current_min, other_min) > EPSILON:
                    return True
            continue
        candidates = (
            item if len(item) == 3 else (None, item[0], item[1])
            for item in occupied
        )
        for owner, other_start, other_end in candidates:
            if exclude_path is not None and owner == exclude_path:
                continue
            if horizontal and abs(other_start[1] - other_end[1]) <= EPSILON and abs(start[1] - other_start[1]) <= EPSILON:
                if min(max(start[0], end[0]), max(other_start[0], other_end[0])) - max(min(start[0], end[0]), min(other_start[0], other_end[0])) > EPSILON:
                    return True
            elif not horizontal and abs(other_start[0] - other_end[0]) <= EPSILON and abs(start[0] - other_start[0]) <= EPSILON:
                if min(max(start[1], end[1]), max(other_start[1], other_end[1])) - max(min(start[1], end[1]), min(other_start[1], other_end[1])) > EPSILON:
                    return True
    return False


def _hits_obstacles(route: tuple[WorldPoint, ...], obstacles: Iterable[StationObstacle], owner_station_id: str, *, inside_owner: bool) -> bool:
    for obstacle in obstacles:
        if (
            obstacle.kind is StationObstacleKind.UNRELATED_STATION
            and obstacle.station_id != owner_station_id
        ):
            if any(_segment_box_interior(start, end, obstacle.bounds) for start, end in zip(route, route[1:])):
                return True
        elif obstacle.kind is StationObstacleKind.DEVICE:
            if any(_segment_box_interior(start, end, obstacle.bounds) for start, end in zip(route, route[1:])):
                return True
    return False


def _candidate_routes(start: WorldPoint, end: WorldPoint, tracks_x: Iterable[float], tracks_y: Iterable[float]) -> tuple[tuple[WorldPoint, ...], ...]:
    raw: list[tuple[WorldPoint, ...]] = []
    if abs(start[0] - end[0]) <= EPSILON or abs(start[1] - end[1]) <= EPSILON:
        raw.append((start, end))
    raw.extend(((start, (end[0], start[1]), end), (start, (start[0], end[1]), end)))
    # Keep the cheap candidate set small on a large SVG.  The nearest tracks
    # to either endpoint retain the direct/Z choices; if all are blocked, the
    # bounded A* fallback below still receives the complete track arrangement.
    nearest_x = sorted(
        {float(value) for value in tracks_x},
        key=lambda value: (min(abs(value - start[0]), abs(value - end[0])), value),
    )[:3]
    nearest_y = sorted(
        {float(value) for value in tracks_y},
        key=lambda value: (min(abs(value - start[1]), abs(value - end[1])), value),
    )[:3]
    raw.extend((start, (x, start[1]), (x, end[1]), end) for x in nearest_x)
    raw.extend((start, (start[0], y), (end[0], y), end) for y in nearest_y)
    unique = {_normalize_route(route) for route in raw}
    return tuple(sorted(unique, key=lambda route: (_route_score(route, (start, end)), route)))


def _sparse_orthogonal_route(
    start: WorldPoint,
    end: WorldPoint,
    tracks_x: Iterable[float],
    tracks_y: Iterable[float],
    obstacles: Iterable[StationObstacle],
    owner_station_id: str,
) -> tuple[WorldPoint, ...] | None:
    """Find a bounded route on the finite x/y track arrangement.

    This is intentionally small and deterministic.  A station-local snapshot
    normally resolves with direct/L/Z candidates; A* is the bounded fallback
    for a device or unrelated station that blocks those elbows.
    """

    xs = tuple(sorted({float(start[0]), float(end[0]), *map(float, tracks_x)}))
    ys = tuple(sorted({float(start[1]), float(end[1]), *map(float, tracks_y)}))
    nodes = {(x, y) for x in xs for y in ys}
    if start not in nodes or end not in nodes:
        return None

    def edge_is_clear(first: WorldPoint, second: WorldPoint) -> bool:
        return not any(
            obstacle.kind is StationObstacleKind.DEVICE
            and obstacle.station_id == owner_station_id
            and _segment_box_interior(first, second, obstacle.bounds)
            for obstacle in obstacles
        ) and not any(
            obstacle.kind is StationObstacleKind.UNRELATED_STATION
            and obstacle.station_id != owner_station_id
            and _segment_box_interior(first, second, obstacle.bounds)
            for obstacle in obstacles
        )

    def neighbors(node: WorldPoint) -> tuple[WorldPoint, ...]:
        x, y = node
        candidates = [
            (candidate, y) for candidate in xs if candidate != x
        ] + [
            (x, candidate) for candidate in ys if candidate != y
        ]
        visible = [candidate for candidate in candidates if candidate in nodes and edge_is_clear(node, candidate)]
        return tuple(sorted(visible, key=lambda item: (abs(item[0] - x) + abs(item[1] - y), item)))

    queue: list[tuple[tuple[float, ...], WorldPoint, str | None, tuple[WorldPoint, ...]]] = []
    heapq.heappush(queue, ((0.0, 0.0, 0.0, start[0], start[1]), start, None, (start,)))
    best: dict[tuple[WorldPoint, str | None], tuple[float, float, float]] = {}
    while queue and len(best) <= 20000:
        score, node, previous_direction, route = heapq.heappop(queue)
        if node == end:
            return _normalize_route(route)
        for candidate in neighbors(node):
            direction = "H" if abs(candidate[1] - node[1]) <= EPSILON else "V"
            length = score[1] + abs(candidate[0] - node[0]) + abs(candidate[1] - node[1])
            bends = score[0] + (1.0 if previous_direction and previous_direction != direction else 0.0)
            state = (candidate, direction)
            state_score = (bends, length, float(len(route)))
            if state in best and best[state] <= state_score:
                continue
            best[state] = state_score
            heapq.heappush(
                queue,
                ((bends, length, float(len(route)), candidate[0], candidate[1]), candidate, direction, (*route, candidate)),
            )
    return None


def _route_score(points: tuple[WorldPoint, ...], source: tuple[WorldPoint, ...]) -> tuple[float, float, float, tuple[WorldPoint, ...]]:
    directions = [
        "H" if abs(a[1] - b[1]) <= EPSILON else "V"
        for a, b in zip(points, points[1:])
        if not _point_close(a, b)
    ]
    bends = sum(first != second for first, second in zip(directions, directions[1:]))
    deviation = sum(min(abs(point[0] - original[0]) + abs(point[1] - original[1]) for original in source) for point in points)
    return (float(bends), _route_distance(points), deviation, points)


def _segments(points: Iterable[WorldPoint]) -> tuple[tuple[WorldPoint, WorldPoint], ...]:
    values = tuple(points)
    return tuple((start, end) for start, end in zip(values, values[1:]) if not _point_close(start, end))


def _initial_occupied_segments(
    snapshot: StationRoutingSnapshot,
    *,
    exclude_path: XmlPath | None = None,
) -> list[tuple[XmlPath, WorldPoint, WorldPoint]]:
    return [
        (line.path, *segment)
        for line in snapshot.lines
        if line.path != exclude_path
        for segment in _segments(line.points)
    ]


def _scope_line(snapshot: StationRoutingSnapshot, scope: StationRouteScope) -> StationLine:
    return next(line for line in snapshot.lines if line.path == scope.path)


def _plan_internal_scope(
    scope: StationRouteScope,
    station: StationFrame,
    line: StationLine,
    snapshot: StationRoutingSnapshot,
    occupied: _OccupancyIndex,
) -> StationRouteProposal | StationSkip:
    """Orthogonalize a wholly internal line while retaining every vertex.

    Internal vertices may represent terminal, bus-contact or branch geometry.
    Keeping each source vertex in the assembled route is conservative: a
    station-local optimization can remove no electrical meaning and can only
    replace a diagonal interval by a horizontal/vertical detour.
    """

    if not all(_inside_or_on(point, station.room_bounds) for point in line.points):
        return StationSkip(
            station.station_id,
            scope.path,
            StationIssueCode.STATION_OWNERSHIP_AMBIGUOUS,
            "站内线路的顶点未全部落在所属站房边界内",
        )
    obstacle_boxes = tuple(
        item.bounds
        for item in snapshot.obstacles
        if item.kind is StationObstacleKind.DEVICE
        and item.station_id == station.station_id
    )
    tracks_x = {
        point[0]
        for point in line.points
    } | {station.room_bounds[0], station.room_bounds[2]}
    tracks_y = {
        point[1]
        for point in line.points
    } | {station.room_bounds[1], station.room_bounds[3]}
    assembled: list[WorldPoint] = [line.points[0]]
    for start, end in zip(line.points, line.points[1:]):
        candidates = _candidate_routes(start, end, tracks_x, tracks_y)
        safe = []
        for candidate in candidates:
            candidate = _normalize_route(candidate)
            if not _all_orthogonal(candidate):
                continue
            if _hits_obstacles(candidate, snapshot.obstacles, station.station_id, inside_owner=True):
                continue
            if _illegal_overlap(candidate, occupied, exclude_path=scope.path):
                continue
            safe.append(candidate)
        if not safe:
            # A* is intentionally a fallback.  Calling it for every ordinary
            # internal segment makes a large SVG needlessly explore a full
            # Cartesian track arrangement even when a simple L route works.
            fallback = _sparse_orthogonal_route(
                start,
                end,
                tracks_x,
                tracks_y,
                snapshot.obstacles,
                station.station_id,
            )
            if fallback is not None:
                fallback = _normalize_route(fallback)
                if (
                    _all_orthogonal(fallback)
                    and not _hits_obstacles(fallback, snapshot.obstacles, station.station_id, inside_owner=True)
                    and not _illegal_overlap(fallback, occupied, exclude_path=scope.path)
                ):
                    safe.append(fallback)
        if not safe:
            return StationSkip(
                station.station_id,
                scope.path,
                StationIssueCode.NO_SAFE_STATION_ROUTE,
                "站内区间的正交候选触碰设备或已有线路",
            )
        chosen = min(safe, key=lambda value: _route_score(value, (start, end)))
        assembled.extend(chosen[1:])
    route = _normalize_route(assembled)
    if len(route) < 2 or not _all_orthogonal(route):
        return StationSkip(
            station.station_id,
            scope.path,
            StationIssueCode.NO_SAFE_STATION_ROUTE,
            "站内线路无法生成有效正交路径",
        )
    proposal = StationRouteProposal(
        station_ids=(station.station_id,),
        path=scope.path,
        old_points=line.points,
        new_points=route,
        anchor_keys=scope.anchor_keys,
        ports=(),
        bends=int(_route_score(route, line.points)[0]),
        length=_route_distance(route),
        crossings=0,
        deviation=_route_score(route, line.points)[2],
    )
    return proposal


def _plan_scope(
    scope: StationRouteScope,
    station: StationFrame,
    line: StationLine,
    snapshot: StationRoutingSnapshot,
    occupied: _OccupancyIndex,
) -> StationRouteProposal | StationSkip:
    if not scope.crossings:
        return _plan_internal_scope(scope, station, line, snapshot, occupied)
    observation = classify_station_exit(scope, station, snapshot.clearance)
    if len(scope.crossings) != 1:
        return StationSkip(station.station_id, scope.path, StationIssueCode.STATION_OWNERSHIP_AMBIGUOUS, "一条线路在同一站房边界有多个交点")
    crossing = scope.crossings[0]
    before = scope.points[crossing.segment_index]
    after = scope.points[crossing.segment_index + 1]
    if not _inside(before, station.room_bounds) and not _inside(after, station.room_bounds):
        return StationSkip(station.station_id, scope.path, StationIssueCode.INTERNAL_ANCHOR_AMBIGUOUS, "边界交点两侧都没有站内固定点")
    forward_inside = _inside(before, station.room_bounds)
    internal = before if forward_inside else after
    external = after if forward_inside else before
    obstacle_boxes = tuple(item.bounds for item in snapshot.obstacles if item.kind is StationObstacleKind.DEVICE and item.station_id == station.station_id)
    if observation.kind is ExitClassification.RELIABLE_BOTTOM and observation.port is not None:
        port = observation.port
        candidate_ports = (port,)
    else:
        candidate_points = bottom_port_candidates(
            station,
            internal_x=internal[0],
            external_x=external[0],
            occupied_x=tuple(item.point[0] for item in snapshot.anchors if item.station_id == station.station_id),
            obstacle_boxes=obstacle_boxes,
            clearance=snapshot.clearance,
        )
        candidate_ports = tuple(
            StationPort(station.station_id, scope.path, point, (point[0], point[1] + station_stub_length(station, snapshot.clearance)), False, crossing.side)
            for point in candidate_points
        )
    if not candidate_ports:
        return StationSkip(station.station_id, scope.path, StationIssueCode.BOTTOM_PORT_BLOCKED, "站房底边没有满足安全间距的端口轨道")

    tracks_x = {internal[0], external[0], *(port.point[0] for port in candidate_ports)}
    tracks_y = {internal[1], external[1], station.room_bounds[1], station.room_bounds[3], *(port.stub_end[1] for port in candidate_ports)}
    prefix = scope.points[:crossing.segment_index]
    suffix = scope.points[crossing.segment_index + 2:]
    best: tuple[tuple[float, ...], StationRouteProposal] | None = None
    for port in candidate_ports:
        inside_routes = list(_candidate_routes(internal, port.point, tracks_x, tracks_y))
        outside_routes = list(_candidate_routes(port.stub_end, external, tracks_x, tracks_y))
        for inside_route in inside_routes:
            for outside_route in outside_routes:
                # The snapshot preserves the original XML point order.  A
                # valid line may therefore be stored either from the station
                # toward the outside or in the reverse direction.  Build the
                # replacement in that same order so the untouched prefix and
                # suffix remain connected to the new port/stub.
                if forward_inside:
                    route = _normalize_route(
                        (*prefix, *inside_route, *outside_route, *suffix)
                    )
                else:
                    route = _normalize_route(
                        (
                            *prefix,
                            *tuple(reversed(outside_route)),
                            *tuple(reversed(inside_route)),
                            *suffix,
                        )
                    )
                required = [port.point, port.stub_end]
                required.extend(
                    anchor.point
                    for anchor in snapshot.anchors
                    if anchor.key in scope.anchor_keys
                )
                route = _insert_required_points(route, required)
                if len(route) < 2 or not _all_orthogonal(route):
                    continue
                if _hits_obstacles(route, snapshot.obstacles, station.station_id, inside_owner=True):
                    continue
                if _illegal_overlap(route, occupied, exclude_path=scope.path):
                    continue
                crossing_sides = {
                    side
                    for start, end in zip(route, route[1:])
                    for side, _ in segment_box_crossings(start, end, station.room_bounds)
                }
                if crossing_sides - {"bottom"}:
                    continue
                proposal = StationRouteProposal(
                    station_ids=(station.station_id,),
                    path=scope.path,
                    old_points=line.points,
                    new_points=route,
                    anchor_keys=scope.anchor_keys,
                    ports=(port,),
                    bends=int(_route_score(route, line.points)[0]),
                    length=_route_distance(route),
                    crossings=0,
                    deviation=_route_score(route, line.points)[2],
                )
                key = (proposal.bends, proposal.length, proposal.deviation, route)
                if best is None or key < best[0]:
                    best = (key, proposal)
        if best is None:
            # Explore sparse A* only after all cheap L/Z candidates fail for
            # this port.  This bounds the common case on large station maps.
            inside_fallback = _sparse_orthogonal_route(
                internal, port.point, tracks_x, tracks_y, snapshot.obstacles, station.station_id
            )
            outside_fallback = _sparse_orthogonal_route(
                port.stub_end, external, tracks_x, tracks_y, snapshot.obstacles, station.station_id
            )
            if inside_fallback is not None and outside_fallback is not None:
                inside_routes.append(inside_fallback)
                outside_routes.append(outside_fallback)
                for inside_route in (inside_fallback,):
                    for outside_route in (outside_fallback,):
                        if forward_inside:
                            route = _normalize_route((*prefix, *inside_route, *outside_route, *suffix))
                        else:
                            route = _normalize_route(
                                (*prefix, *tuple(reversed(outside_route)), *tuple(reversed(inside_route)), *suffix)
                            )
                        required = [port.point, port.stub_end]
                        required.extend(
                            anchor.point
                            for anchor in snapshot.anchors
                            if anchor.key in scope.anchor_keys
                        )
                        route = _insert_required_points(route, required)
                        if len(route) < 2 or not _all_orthogonal(route):
                            continue
                        if _hits_obstacles(route, snapshot.obstacles, station.station_id, inside_owner=True):
                            continue
                        if _illegal_overlap(route, occupied, exclude_path=scope.path):
                            continue
                        crossing_sides = {
                            side
                            for start, end in zip(route, route[1:])
                            for side, _ in segment_box_crossings(start, end, station.room_bounds)
                        }
                        if crossing_sides - {"bottom"}:
                            continue
                        proposal = StationRouteProposal(
                            station_ids=(station.station_id,),
                            path=scope.path,
                            old_points=line.points,
                            new_points=route,
                            anchor_keys=scope.anchor_keys,
                            ports=(port,),
                            bends=int(_route_score(route, line.points)[0]),
                            length=_route_distance(route),
                            crossings=0,
                            deviation=_route_score(route, line.points)[2],
                        )
                        key = (proposal.bends, proposal.length, proposal.deviation, route)
                        if best is None or key < best[0]:
                            best = (key, proposal)
    if best is None:
        code = StationIssueCode.NO_SAFE_STATION_ROUTE
        return StationSkip(station.station_id, scope.path, code, "直线、L/Z 和局部正交候选均触碰障碍或共线占用")
    return best[1]


def plan_station_optimization(snapshot: StationRoutingSnapshot) -> StationOptimizationPlan:
    scopes = build_station_scopes(snapshot)
    stations = {station.station_id: station for station in snapshot.stations}
    lines = {line.path: line for line in snapshot.lines}
    proposals: list[StationRouteProposal] = []
    skipped: list[StationSkip] = list(snapshot.preflight_skips)
    # Keep one global occupancy index.  The previous per-path rebuild scanned
    # every line for every station scope; path-aware overlap checks now skip
    # the candidate's own source geometry in O(number of segments).
    occupied = _OccupancyIndex()
    occupied.add_all(_initial_occupied_segments(snapshot))
    scopes_by_path: dict[XmlPath, list[StationRouteScope]] = {}
    for scope in scopes:
        scopes_by_path.setdefault(scope.path, []).append(scope)
    for path in sorted(scopes_by_path):
        path_proposals: list[StationRouteProposal] = []
        path_failures: list[StationSkip] = []
        for scope in scopes_by_path[path]:
            station = stations.get(scope.station_id)
            line = lines.get(path)
            if station is None or line is None:
                continue
            result = _plan_scope(scope, station, line, snapshot, occupied)
            if isinstance(result, StationSkip):
                path_failures.append(result)
            else:
                path_proposals.append(result)
        if path_failures and not path_proposals:
            skipped.extend(path_failures)
            continue
        if len(path_proposals) > 1:
            # Multiple station claims on one XML primitive must not be applied
            # independently.  Keep only a non-overlapping, semantically stable
            # candidate; overlapping claims are reported as ambiguous.
            first = path_proposals[0]
            if any(set(item.ports) & set(first.ports) for item in path_proposals[1:]):
                skipped.append(StationSkip(first.station_ids[0], path, StationIssueCode.STATION_OWNERSHIP_AMBIGUOUS, "同一 XML 线路的站房修改区间重叠"))
                continue
        proposal = min(path_proposals, key=lambda item: (item.bends, item.length, item.deviation, item.new_points))
        proposals.append(proposal)
        for segment in _segments(proposal.new_points):
            occupied.add(proposal.path, *segment)
        skipped.extend(path_failures)
    return StationOptimizationPlan(
        proposals=tuple(sorted(proposals, key=lambda item: item.path)),
        ports=tuple(sorted((port for item in proposals for port in item.ports), key=lambda item: (item.station_id, item.path, item.point))),
        skipped=tuple(sorted(skipped, key=lambda item: (item.code.value, item.station_id or "", item.path or ()))),
    )


__all__ = [
    "BoundaryCrossing",
    "ExitClassification",
    "StationAnchor",
    "StationAnchorKind",
    "StationExitObservation",
    "StationFrame",
    "StationIssueCode",
    "StationLine",
    "StationObstacle",
    "StationObstacleKind",
    "StationOptimizationPlan",
    "StationPort",
    "StationRouteProposal",
    "StationRouteScope",
    "StationRoutingSnapshot",
    "StationSkip",
    "bottom_port_candidates",
    "build_station_scopes",
    "classify_station_exit",
    "plan_station_optimization",
    "segment_box_crossings",
    "station_stub_length",
]
