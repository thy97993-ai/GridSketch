from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, replace

from .model import (
    BoundaryPort,
    CancelCheck,
    LayoutForest,
    LayoutGraph,
    MacroIssue,
    MacroIssueCode,
    MacroLayoutCancelled,
    MacroLayoutConfig,
    MacroRoute,
    MacroRoutingResult,
    PhysicalLayoutCandidate,
    StructuralEdge,
    WorldBox,
    WorldPoint,
)

_EPSILON = 1e-8


@dataclass(frozen=True, slots=True)
class _Endpoint:
    node_key: str
    exact: WorldPoint
    escape: WorldPoint
    fanout: WorldPoint
    shared_group: str | None


@dataclass(frozen=True, slots=True)
class _Occupied:
    start: WorldPoint
    end: WorldPoint
    edge_key: str
    shared_group: str | None = None


def _center(bounds: WorldBox) -> WorldPoint:
    return (bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0


def _expand(bounds: WorldBox, clearance: float) -> WorldBox:
    return (
        bounds[0] - clearance,
        bounds[1] - clearance,
        bounds[2] + clearance,
        bounds[3] + clearance,
    )


def _same(first: WorldPoint, second: WorldPoint) -> bool:
    return abs(first[0] - second[0]) <= _EPSILON and abs(first[1] - second[1]) <= _EPSILON


def _direction(first: WorldPoint, second: WorldPoint) -> str | None:
    if _same(first, second):
        return None
    if abs(first[0] - second[0]) <= _EPSILON:
        return "V"
    if abs(first[1] - second[1]) <= _EPSILON:
        return "H"
    return None


def _normalize(points: tuple[WorldPoint, ...]) -> tuple[WorldPoint, ...]:
    result: list[WorldPoint] = []
    for point in points:
        if not result or not _same(result[-1], point):
            result.append(point)
    return tuple(result)


def _merge_collinear(points: tuple[WorldPoint, ...]) -> tuple[WorldPoint, ...]:
    result: list[WorldPoint] = []
    for point in _normalize(points):
        if len(result) >= 2 and _direction(result[-2], result[-1]) == _direction(result[-1], point):
            result[-1] = point
        else:
            result.append(point)
    return tuple(result)


def _length(points: tuple[WorldPoint, ...]) -> float:
    return sum(math.dist(first, second) for first, second in zip(points, points[1:]))


def _bends(points: tuple[WorldPoint, ...]) -> int:
    directions = [
        _direction(first, second) for first, second in zip(points, points[1:])
    ]
    return sum(
        first is not None and second is not None and first != second
        for first, second in zip(directions, directions[1:])
    )


def _segment_enters_box(start: WorldPoint, end: WorldPoint, box: WorldBox) -> bool:
    direction = _direction(start, end)
    if direction == "H":
        y = start[1]
        return box[1] + _EPSILON < y < box[3] - _EPSILON and min(start[0], end[0]) < box[2] - _EPSILON and max(start[0], end[0]) > box[0] + _EPSILON
    if direction == "V":
        x = start[0]
        return box[0] + _EPSILON < x < box[2] - _EPSILON and min(start[1], end[1]) < box[3] - _EPSILON and max(start[1], end[1]) > box[1] + _EPSILON
    return True


def _point_in_box(point: WorldPoint, box: WorldBox) -> bool:
    return (
        box[0] - _EPSILON <= point[0] <= box[2] + _EPSILON
        and box[1] - _EPSILON <= point[1] <= box[3] + _EPSILON
    )


def _collinear_overlap(
    first_start: WorldPoint,
    first_end: WorldPoint,
    second_start: WorldPoint,
    second_end: WorldPoint,
) -> float:
    first_direction = _direction(first_start, first_end)
    if first_direction is None or first_direction != _direction(second_start, second_end):
        return 0.0
    if first_direction == "H":
        if abs(first_start[1] - second_start[1]) > _EPSILON:
            return 0.0
        return max(0.0, min(max(first_start[0], first_end[0]), max(second_start[0], second_end[0])) - max(min(first_start[0], first_end[0]), min(second_start[0], second_end[0])))
    if abs(first_start[0] - second_start[0]) > _EPSILON:
        return 0.0
    return max(0.0, min(max(first_start[1], first_end[1]), max(second_start[1], second_end[1])) - max(min(first_start[1], first_end[1]), min(second_start[1], second_end[1])))


def _proper_crossing(
    first_start: WorldPoint,
    first_end: WorldPoint,
    second_start: WorldPoint,
    second_end: WorldPoint,
) -> bool:
    first_direction = _direction(first_start, first_end)
    second_direction = _direction(second_start, second_end)
    if {first_direction, second_direction} != {"H", "V"}:
        return False
    horizontal = (first_start, first_end) if first_direction == "H" else (second_start, second_end)
    vertical = (first_start, first_end) if first_direction == "V" else (second_start, second_end)
    x = vertical[0][0]
    y = horizontal[0][1]
    return (
        min(horizontal[0][0], horizontal[1][0]) + _EPSILON < x < max(horizontal[0][0], horizontal[1][0]) - _EPSILON
        and min(vertical[0][1], vertical[1][1]) + _EPSILON < y < max(vertical[0][1], vertical[1][1]) - _EPSILON
    )


def _segments_valid(
    points: tuple[WorldPoint, ...],
    obstacles: tuple[WorldBox, ...],
    occupied: tuple[_Occupied, ...],
) -> tuple[bool, int]:
    crossings = 0
    for start, end in zip(points, points[1:]):
        if _direction(start, end) is None:
            return False, 0
        if any(_segment_enters_box(start, end, obstacle) for obstacle in obstacles):
            return False, 0
        for segment in occupied:
            if _collinear_overlap(start, end, segment.start, segment.end) > _EPSILON:
                return False, 0
            crossings += _proper_crossing(start, end, segment.start, segment.end)
    return True, crossings


def _candidate_routes(
    start: WorldPoint,
    end: WorldPoint,
    xs: tuple[float, ...],
    ys: tuple[float, ...],
) -> tuple[tuple[WorldPoint, ...], ...]:
    values: list[tuple[WorldPoint, ...]] = []
    if _direction(start, end) is not None:
        values.append((start, end))
    values.extend(
        (
            (start, (end[0], start[1]), end),
            (start, (start[0], end[1]), end),
        )
    )
    for x in xs:
        values.append((start, (x, start[1]), (x, end[1]), end))
    for y in ys:
        values.append((start, (start[0], y), (end[0], y), end))
    unique: dict[tuple[WorldPoint, ...], tuple[WorldPoint, ...]] = {}
    for value in values:
        normalized = _merge_collinear(value)
        if len(normalized) >= 2:
            unique[normalized] = normalized
    return tuple(unique.values())


def _boxes_intersect(first: WorldBox, second: WorldBox) -> bool:
    return not (
        first[2] < second[0]
        or second[2] < first[0]
        or first[3] < second[1]
        or second[3] < first[1]
    )


def _segment_box(start: WorldPoint, end: WorldPoint) -> WorldBox:
    return (
        min(start[0], end[0]),
        min(start[1], end[1]),
        max(start[0], end[0]),
        max(start[1], end[1]),
    )


def _compact_tracks(
    values: set[float] | tuple[float, ...],
    required: tuple[float, ...] = (),
) -> tuple[float, ...]:
    """Collapse numerically equivalent tracks to one deterministic value.

    Endpoint coordinates take precedence over generated obstacle and occupancy
    coordinates. When both endpoints fall in one epsilon cluster, the first
    endpoint is its search-grid representative; ``_astar`` maps both exact
    endpoints to that representative and restores them on the returned route.
    """

    required_values = tuple(dict.fromkeys(required))
    ordered = sorted(set(values) | set(required_values))
    clusters: list[list[float]] = []
    for value in ordered:
        if clusters and value - clusters[-1][0] <= _EPSILON:
            clusters[-1].append(value)
        else:
            clusters.append([value])

    representatives: list[float] = []
    for cluster in clusters:
        representative = next(
            (value for value in required_values if value in cluster),
            cluster[0],
        )
        representatives.append(representative)
    return tuple(representatives)


def _track_representative(value: float, tracks: tuple[float, ...]) -> float | None:
    if not tracks:
        return None
    representative = min(tracks, key=lambda track: (abs(track - value), track))
    return representative if abs(representative - value) <= _EPSILON else None


def _limited_tracks(
    values: set[float],
    start: float,
    end: float,
    limit: int = 64,
) -> tuple[float, ...]:
    compacted = _compact_tracks(values, (start, end))
    if len(compacted) <= limit:
        return compacted
    midpoint = (start + end) / 2.0
    required = {
        representative
        for value in (start, end)
        if (representative := _track_representative(value, compacted)) is not None
    }
    ranked = sorted(
        set(compacted) - required,
        key=lambda value: (
            min(abs(value - start), abs(value - end), abs(value - midpoint)),
            value,
        ),
    )
    return tuple(sorted(required | set(ranked[: max(0, limit - len(required))])))


def _astar(
    start: WorldPoint,
    end: WorldPoint,
    xs: tuple[float, ...],
    ys: tuple[float, ...],
    obstacles: tuple[WorldBox, ...],
    occupied: tuple[_Occupied, ...],
    max_states: int,
    heuristic_weight: float = 1.0,
) -> tuple[WorldPoint, ...] | None:
    xs = _compact_tracks(xs, (start[0], end[0]))
    ys = _compact_tracks(ys, (start[1], end[1]))
    start_x = _track_representative(start[0], xs)
    start_y = _track_representative(start[1], ys)
    end_x = _track_representative(end[0], xs)
    end_y = _track_representative(end[1], ys)
    if None in (start_x, start_y, end_x, end_y):
        return None
    search_start = (start_x, start_y)
    search_end = (end_x, end_y)
    x_index = {value: index for index, value in enumerate(xs)}
    y_index = {value: index for index, value in enumerate(ys)}

    def neighbours(point: WorldPoint):
        xi = x_index[point[0]]
        yi = y_index[point[1]]
        for nx, ny in ((xi - 1, yi), (xi + 1, yi), (xi, yi - 1), (xi, yi + 1)):
            if 0 <= nx < len(xs) and 0 <= ny < len(ys):
                yield (xs[nx], ys[ny])

    positive_steps = tuple(
        second - first
        for values in (xs, ys)
        for first, second in zip(values, values[1:])
        if second - first > _EPSILON
    )
    scale = min(positive_steps, default=1.0)
    crossing_weight = scale
    bend_weight = 2.0 * scale

    def heuristic(point: WorldPoint) -> float:
        return abs(point[0] - search_end[0]) + abs(point[1] - search_end[1])

    queue: list[
        tuple[
            tuple[float, int, float, int, tuple[WorldPoint, ...]],
            int,
            WorldPoint,
            str | None,
            tuple[WorldPoint, ...],
        ]
    ] = []
    counter = 0
    heapq.heappush(
        queue,
        (
            (heuristic(search_start), 0, 0.0, 0, (search_start,)),
            counter,
            search_start,
            None,
            (search_start,),
        ),
    )
    best: dict[tuple[WorldPoint, str | None], float] = {}
    states = 0
    while queue and states < max_states:
        score, _counter, point, incoming, route = heapq.heappop(queue)
        crossings, travelled, bends = score[1:4]
        travelled_cost = (
            travelled + crossings * crossing_weight + bends * bend_weight
        )
        state = (point, incoming)
        if travelled_cost >= best.get(state, math.inf) - _EPSILON:
            continue
        best[state] = travelled_cost
        # Stale queue entries do not represent newly explored states and must
        # not consume the caller's search budget.
        states += 1
        if point == search_end:
            merged = _merge_collinear(route)
            if len(merged) == 1:
                if start == end:
                    return (start,)
                if _direction(start, end) is not None:
                    return (start, end)
                return None
            anchored = list(merged)
            anchored[0] = start
            anchored[-1] = end
            return tuple(anchored)
        for neighbour in neighbours(point):
            valid, crossing_count = _segments_valid((point, neighbour), obstacles, occupied)
            if not valid:
                continue
            direction = _direction(point, neighbour)
            bend = int(incoming is not None and incoming != direction)
            next_route = route + (neighbour,)
            next_crossings = crossings + crossing_count
            next_travelled = travelled + math.dist(point, neighbour)
            next_bends = bends + bend
            next_cost = (
                next_travelled
                + next_crossings * crossing_weight
                + next_bends * bend_weight
            )
            next_score = (
                next_cost + heuristic(neighbour) * heuristic_weight,
                next_crossings,
                next_travelled,
                next_bends,
                next_route,
            )
            counter += 1
            heapq.heappush(queue, (next_score, counter, neighbour, direction, next_route))
    return None


def _route_core(
    start: WorldPoint,
    end: WorldPoint,
    obstacles: tuple[WorldBox, ...],
    occupied: tuple[_Occupied, ...],
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
) -> tuple[tuple[WorldPoint, ...], int] | None:
    base_margin = max(
        config.node_gap * 2.0,
        config.unit_distance,
        config.track_spacing * 6.0,
    )
    for multiplier in (1.0, 2.0, 4.0):
        margin = base_margin * multiplier
        local_box = (
            min(start[0], end[0]) - margin,
            min(start[1], end[1]) - margin,
            max(start[0], end[0]) + margin,
            max(start[1], end[1]) + margin,
        )
        local_obstacles = tuple(
            box for box in obstacles if _boxes_intersect(box, local_box)
        )
        local_occupied = tuple(
            segment
            for segment in occupied
            if _boxes_intersect(_segment_box(segment.start, segment.end), local_box)
        )
        xs = {start[0], end[0], local_box[0], local_box[2]}
        ys = {start[1], end[1], local_box[1], local_box[3]}
        for box in local_obstacles:
            xs.update(
                (
                    box[0] - config.track_spacing,
                    box[0],
                    box[2],
                    box[2] + config.track_spacing,
                )
            )
            ys.update(
                (
                    box[1] - config.track_spacing,
                    box[1],
                    box[3],
                    box[3] + config.track_spacing,
                )
            )
        for segment in local_occupied:
            xs.update(
                (
                    segment.start[0] - config.track_spacing,
                    segment.start[0],
                    segment.end[0],
                    segment.end[0] + config.track_spacing,
                )
            )
            ys.update(
                (
                    segment.start[1] - config.track_spacing,
                    segment.start[1],
                    segment.end[1],
                    segment.end[1] + config.track_spacing,
                )
            )
        stable_xs = _limited_tracks(xs, start[0], end[0])
        stable_ys = _limited_tracks(ys, start[1], end[1])
        ranked: list[
            tuple[
                tuple[int, float, int, tuple[WorldPoint, ...]],
                tuple[WorldPoint, ...],
                int,
            ]
        ] = []
        for candidate in _candidate_routes(start, end, stable_xs, stable_ys):
            valid, crossings = _segments_valid(
                candidate, local_obstacles, local_occupied
            )
            if valid:
                ranked.append(
                    (
                        (crossings, _length(candidate), _bends(candidate), candidate),
                        candidate,
                        crossings,
                    )
                )
        if ranked:
            for _score, route, _local_crossings in sorted(
                ranked, key=lambda item: item[0]
            ):
                globally_valid, global_crossings = _segments_valid(
                    route, obstacles, occupied
                )
                if globally_valid:
                    return route, global_crossings
        route = _astar(
            start,
            end,
            stable_xs,
            stable_ys,
            local_obstacles,
            local_occupied,
            config.max_astar_states,
            config.astar_heuristic_weight,
        )
        if route is not None:
            valid, crossings = _segments_valid(
                route, obstacles, occupied
            )
            if valid:
                return route, crossings

    # Dense diagrams can need a track outside the local window. Keep every
    # obstacle boundary and both sides of every occupied line as a sparse
    # visibility grid. Crossings remain a weighted soft cost in ``_astar``;
    # obstacles and collinear overlap remain hard constraints.
    margin = base_margin * 2.0
    xs = {
        start[0],
        end[0],
        physical.canvas_bounds[0] - margin,
        physical.canvas_bounds[2] + margin,
    }
    ys = {
        start[1],
        end[1],
        physical.canvas_bounds[1] - margin,
        physical.canvas_bounds[3] + margin,
    }
    for box in obstacles:
        xs.update(
            (
                box[0] - config.track_spacing,
                box[0],
                box[2],
                box[2] + config.track_spacing,
            )
        )
        ys.update(
            (
                box[1] - config.track_spacing,
                box[1],
                box[3],
                box[3] + config.track_spacing,
            )
        )
    for segment in occupied:
        direction = _direction(segment.start, segment.end)
        if direction == "V":
            xs.update(
                (
                    segment.start[0] - config.track_spacing,
                    segment.start[0],
                    segment.start[0] + config.track_spacing,
                )
            )
            ys.update((segment.start[1], segment.end[1]))
        elif direction == "H":
            ys.update(
                (
                    segment.start[1] - config.track_spacing,
                    segment.start[1],
                    segment.start[1] + config.track_spacing,
                )
            )
            xs.update((segment.start[0], segment.end[0]))
    route = _astar(
        start,
        end,
        tuple(sorted(xs)),
        tuple(sorted(ys)),
        obstacles,
        occupied,
        config.max_astar_states,
        config.astar_heuristic_weight,
    )
    if route is not None:
        valid, crossings = _segments_valid(route, obstacles, occupied)
        if valid:
            return route, crossings
    return None


def _route_in_order(
    edge_order: tuple[StructuralEdge, ...],
    graph: LayoutGraph,
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
    cancel_check: CancelCheck,
) -> MacroRoutingResult:
    if cancel_check():
        raise MacroLayoutCancelled()
    placement_by_key = {item.node_key: item for item in physical.placements}
    port_by_key: dict[str, BoundaryPort] = {
        port.key: port
        for node in graph.station_nodes + graph.atomic_nodes
        for port in node.ports
    }
    endpoint_specs: dict[tuple[str, bool], tuple[str, WorldPoint, BoundaryPort | None]] = {}
    groups: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for edge in graph.edges:
        for is_start, node_key, port_key in (
            (True, edge.start_node, edge.start_port),
            (False, edge.end_node, edge.end_port),
        ):
            placement = placement_by_key[node_key]
            port = port_by_key.get(port_key or "")
            exact = dict(placement.port_points)[port.key] if port is not None else _center(placement.bounds)
            endpoint_specs[(edge.key, is_start)] = (node_key, exact, port)
            if port is not None:
                groups[port.shared_group_key].append((edge.key, is_start))

    atomic_groups: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    atomic_outward: dict[tuple[str, bool], WorldPoint] = {}
    for token, (node_key, exact, port) in endpoint_specs.items():
        if port is not None:
            continue
        other_exact = endpoint_specs[(token[0], not token[1])][1]
        dx = other_exact[0] - exact[0]
        dy = other_exact[1] - exact[1]
        if abs(dx) >= abs(dy):
            outward = (1.0 if dx >= 0 else -1.0, 0.0)
        else:
            outward = (0.0, 1.0 if dy >= 0 else -1.0)
        atomic_outward[token] = outward
        group_key = f"atomic:{node_key}:{outward[0]}:{outward[1]}"
        atomic_groups[group_key].append(token)

    endpoints: dict[tuple[str, bool], _Endpoint] = {}
    for token, (node_key, exact, port) in endpoint_specs.items():
        if port is None:
            outward = atomic_outward[token]
            group_key = f"atomic:{node_key}:{outward[0]}:{outward[1]}"
            members = sorted(atomic_groups[group_key])
            if len(members) == 1:
                endpoints[token] = _Endpoint(node_key, exact, exact, exact, None)
                continue
            index = members.index(token)
            offset_index = index - (len(members) - 1) / 2.0
            # Four or more exits otherwise share overlapping transverse arms.
            stagger = index * config.track_spacing if len(members) >= 4 else 0.0
            escape = (
                exact[0] + outward[0] * (config.port_stub_length + stagger),
                exact[1] + outward[1] * (config.port_stub_length + stagger),
            )
            perpendicular = (-outward[1], outward[0])
            fanout = (
                escape[0] + perpendicular[0] * offset_index * config.track_spacing,
                escape[1] + perpendicular[1] * offset_index * config.track_spacing,
            )
            endpoints[token] = _Endpoint(
                node_key, exact, escape, fanout, group_key
            )
            continue
        members = sorted(groups[port.shared_group_key])
        index = members.index(token)
        offset_index = index - (len(members) - 1) / 2.0
        offset = offset_index * config.track_spacing
        placement = placement_by_key[node_key]
        stagger = index * config.track_spacing if len(members) >= 4 else 0.0
        escape = (
            placement.bounds[0] + port.local_stub_end[0] + port.outward_direction[0] * stagger,
            placement.bounds[1] + port.local_stub_end[1] + port.outward_direction[1] * stagger,
        )
        perpendicular = (-port.outward_direction[1], port.outward_direction[0])
        fanout = (
            escape[0] + perpendicular[0] * offset,
            escape[1] + perpendicular[1] * offset,
        )
        endpoints[token] = _Endpoint(node_key, exact, escape, fanout, port.shared_group_key)

    expanded_boxes = {
        item.node_key: _expand(item.bounds, config.clearance)
        for item in physical.placements
    }
    endpoint_stems_by_edge: dict[str, tuple[_Occupied, ...]] = {}
    for edge in graph.edges:
        start = endpoints[(edge.key, True)]
        end = endpoints[(edge.key, False)]
        endpoint_stems_by_edge[edge.key] = tuple(
            _Occupied(
                first,
                second,
                edge.key,
                (
                    endpoint.shared_group
                    if endpoint.shared_group is not None
                    and _same(first, endpoint.exact)
                    and _same(second, endpoint.escape)
                    else None
                ),
            )
            for endpoint, first, second in (
                (start, start.exact, start.escape),
                (start, start.escape, start.fanout),
                (end, end.fanout, end.escape),
                (end, end.escape, end.exact),
            )
            if not _same(first, second)
        )
    occupied: list[_Occupied] = []
    routed_edge_keys: set[str] = set()
    routes: list[MacroRoute] = []
    for edge in edge_order:
        if cancel_check():
            raise MacroLayoutCancelled()
        start = endpoints[(edge.key, True)]
        end = endpoints[(edge.key, False)]
        excluded = {
            endpoint.node_key
            for endpoint in (start, end)
            if endpoint.shared_group is None
        }
        obstacles = tuple(
            box for key, box in sorted(expanded_boxes.items()) if key not in excluded
        )
        endpoint_stems = endpoint_stems_by_edge[edge.key]
        future_endpoint_stems = tuple(
            segment
            for other_key, segments in endpoint_stems_by_edge.items()
            if other_key != edge.key and other_key not in routed_edge_keys
            for segment in segments
        )
        core = _route_core(
            start.fanout,
            end.fanout,
            obstacles,
            tuple(occupied) + endpoint_stems + future_endpoint_stems,
            physical,
            config,
        )
        if core is None:
            issue = MacroIssue(
                MacroIssueCode.MACRO_ROUTE_FAILED,
                edge.key,
                "no hard-safe orthogonal route exists for structural edge",
                paths=edge.member_paths,
            )
            return MacroRoutingResult((), (issue,), 0, 0, 0.0)
        core_points, core_crossings = core
        start_prefix = _normalize((start.exact, start.escape, start.fanout))
        end_suffix = _normalize((end.fanout, end.escape, end.exact))
        points = _normalize(start_prefix[:-1] + core_points + end_suffix[1:])
        # Core validity has already excluded every illegal overlap. Shared
        # exact-to-escape segments are registered with their explicit group.
        for index, (first, second) in enumerate(zip(points, points[1:])):
            shared_group = None
            if index == 0 and start.shared_group is not None and _same(second, start.escape):
                shared_group = start.shared_group
            if index == len(points) - 2 and end.shared_group is not None and _same(first, end.escape):
                shared_group = end.shared_group
            occupied.append(_Occupied(first, second, edge.key, shared_group))
        shared_stubs = tuple(
            stub
            for stub in (
                _normalize((start.exact, start.escape))
                if start.shared_group is not None
                else (),
                _normalize((end.exact, end.escape))
                if end.shared_group is not None
                else (),
            )
            if len(stub) >= 2
        )
        shared_prefix = shared_stubs[0] if shared_stubs else ()
        routes.append(
            MacroRoute(
                edge.key,
                edge.chain_key,
                points,
                shared_prefix,
                core_crossings,
                _bends(points),
                _length(points),
                shared_stubs,
            )
        )
        routed_edge_keys.add(edge.key)
    return MacroRoutingResult(tuple(routes), (), 0, 0, 0.0)


def _edge_orders(
    graph: LayoutGraph,
    forest: LayoutForest,
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
) -> tuple[tuple[StructuralEdge, ...], ...]:
    """Return a small, stable family of route orders for deterministic retry."""

    tree_keys = {
        key for component in forest.components for key in component.tree_edge_keys
    }
    chord_keys = {
        key for component in forest.components for key in component.chord_edge_keys
    }
    component_by_edge = {
        edge_key: component.key
        for component in forest.components
        for edge_key in component.tree_edge_keys + component.chord_edge_keys
    }
    placement_by_key = {item.node_key: item for item in physical.placements}

    def edge_class(edge: StructuralEdge) -> int:
        if edge.key in tree_keys:
            return 0
        if edge.key in chord_keys:
            return 2
        return 1

    def geometry_rank(edge: StructuralEdge) -> tuple[int, float, int]:
        start = placement_by_key[edge.start_node]
        end = placement_by_key[edge.end_node]
        start_center = _center(start.bounds)
        end_center = _center(end.bounds)
        corridor = _expand(_segment_box(start_center, end_center), config.clearance)
        excluded = {edge.start_node, edge.end_node}
        obstacle_count = sum(
            _boxes_intersect(corridor, placement.bounds)
            for placement in physical.placements
            if placement.node_key not in excluded
        )
        distance = abs(start_center[0] - end_center[0]) + abs(
            start_center[1] - end_center[1]
        )
        port_count = int(edge.start_port is not None) + int(edge.end_port is not None)
        return obstacle_count, distance, port_count

    canonical = tuple(
        sorted(
            graph.edges,
            key=lambda edge: (
                edge_class(edge),
                component_by_edge.get(edge.key, ""),
                edge.key,
            ),
        )
    )
    constrained = tuple(
        sorted(
            graph.edges,
            key=lambda edge: (
                edge_class(edge),
                -geometry_rank(edge)[0],
                -geometry_rank(edge)[1],
                -geometry_rank(edge)[2],
                component_by_edge.get(edge.key, ""),
                edge.key,
            ),
        )
    )
    reverse_within_class = tuple(
        edge
        for class_value in (0, 1, 2)
        for edge in reversed(
            tuple(item for item in canonical if edge_class(item) == class_value)
        )
    )
    unique: list[tuple[StructuralEdge, ...]] = []
    signatures: set[tuple[str, ...]] = set()
    for order in (canonical, constrained, reverse_within_class):
        signature = tuple(edge.key for edge in order)
        if signature not in signatures:
            signatures.add(signature)
            unique.append(order)
    return tuple(unique)


def _segment_is_shared_stub(
    route: MacroRoute,
    start: WorldPoint,
    end: WorldPoint,
) -> bool:
    return any(
        (_same(start, stub_start) and _same(end, stub_end))
        or (_same(start, stub_end) and _same(end, stub_start))
        for stub in route.shared_stubs
        for stub_start, stub_end in zip(stub, stub[1:])
    )


def _finalize_route_metrics(routes: tuple[MacroRoute, ...]) -> MacroRoutingResult:
    """Validate and measure pairwise route geometry after endpoint checks."""

    ordered = tuple(sorted(routes, key=lambda item: item.edge_key))
    crossing_counts = [0 for _route in ordered]
    segments_by_route: list[tuple[tuple[WorldPoint, WorldPoint], ...]] = []
    for route in ordered:
        segments = tuple(zip(route.points, route.points[1:]))
        for start, end in segments:
            if _same(start, end):
                issue = MacroIssue(
                    MacroIssueCode.MACRO_ROUTE_FAILED,
                    route.edge_key,
                    "final route contains a zero-length segment",
                )
                return MacroRoutingResult((), (issue,), 0, 0, 0.0)
            if _direction(start, end) is None:
                issue = MacroIssue(
                    MacroIssueCode.MACRO_ROUTE_FAILED,
                    route.edge_key,
                    "final route contains a non-orthogonal segment",
                )
                return MacroRoutingResult((), (issue,), 0, 0, 0.0)
        segments_by_route.append(segments)

    for first_index, first_route in enumerate(ordered):
        for second_index in range(first_index + 1, len(ordered)):
            second_route = ordered[second_index]
            for first_start, first_end in segments_by_route[first_index]:
                for second_start, second_end in segments_by_route[second_index]:
                    overlap = _collinear_overlap(
                        first_start, first_end, second_start, second_end
                    )
                    if overlap > _EPSILON and not (
                        _segment_is_shared_stub(
                            first_route, first_start, first_end
                        )
                        and _segment_is_shared_stub(
                            second_route, second_start, second_end
                        )
                    ):
                        issue = MacroIssue(
                            MacroIssueCode.MACRO_ROUTE_FAILED,
                            second_route.edge_key,
                            "final routes contain an illegal collinear overlap",
                        )
                        return MacroRoutingResult((), (issue,), 0, 0, 0.0)
                    if _proper_crossing(
                        first_start, first_end, second_start, second_end
                    ):
                        crossing_counts[second_index] += 1

    finalized = tuple(
        replace(
            route,
            crossings=crossing_counts[index],
            bends=_bends(route.points),
            length=_length(route.points),
        )
        for index, route in enumerate(ordered)
    )
    return MacroRoutingResult(
        finalized,
        (),
        sum(item.crossings for item in finalized),
        sum(item.bends for item in finalized),
        sum(item.length for item in finalized),
    )


def _endpoint_glyph_issue(graph, physical, routes) -> MacroIssue | None:
    """Apply restoration's real-glyph endpoint rule before ranking routes.

    Junction layout rectangles can be larger than their source glyphs. A
    continuous arrival inside that rectangle must not pass through the glyph,
    leave it, and then return to the endpoint.
    """
    placements = {item.node_key: item for item in physical.placements}
    boxes = {}
    for node in graph.atomic_nodes:
        bounds = getattr(node, "source_bounds", None)
        if bounds is None or node.key not in placements:
            continue
        if bounds[2] - bounds[0] <= _EPSILON or bounds[3] - bounds[1] <= _EPSILON:
            continue
        center = _center(placements[node.key].bounds)
        dx, dy = center[0] - node.source_point[0], center[1] - node.source_point[1]
        boxes[node.key] = (bounds[0] + dx, bounds[1] + dy, bounds[2] + dx, bounds[3] + dy)
    edges = {edge.key: edge for edge in graph.edges}
    for route in routes:
        edge = edges.get(route.edge_key)
        if edge is None:
            continue
        segments = tuple(zip(route.points, route.points[1:]))
        for key in {edge.start_node, edge.end_node}:
            box = boxes.get(key)
            if box is None:
                continue
            contacts = set()
            if key == edge.start_node:
                for index, (start, _end) in enumerate(segments):
                    if index == 0 or _point_in_box(start, box):
                        contacts.add(index)
                    else:
                        break
            if key == edge.end_node:
                for index in range(len(segments) - 1, -1, -1):
                    if index == len(segments) - 1 or _point_in_box(segments[index][1], box):
                        contacts.add(index)
                    else:
                        break
            if any(index not in contacts and _segment_enters_box(start, end, box)
                   for index, (start, end) in enumerate(segments)):
                return MacroIssue(MacroIssueCode.MACRO_ROUTE_FAILED, route.edge_key,
                                  f"route reenters its endpoint glyph {key}")
    return None


def finalize_macro_routes(
    graph: LayoutGraph,
    physical: PhysicalLayoutCandidate,
    routes: tuple[MacroRoute, ...],
    config: MacroLayoutConfig,
) -> MacroRoutingResult:
    """Run the public hard-constraint check for a complete macro route set.

    This is intentionally shared by the initial router and every later aesthetic
    refinement pass.  It keeps the soft crossing count separate from the hard
    endpoint, orthogonality, obstacle and illegal-overlap checks.
    """
    edge_by_key = {edge.key: edge for edge in graph.edges}
    route_by_key = {route.edge_key: route for route in routes}
    if set(route_by_key) != set(edge_by_key) or len(route_by_key) != len(routes):
        issue = MacroIssue(
            MacroIssueCode.MACRO_ROUTE_FAILED,
            "routes",
            "final route set does not cover every structural edge exactly once",
        )
        return MacroRoutingResult((), (issue,), 0, 0, 0.0)
    placement_by_key = {item.node_key: item for item in physical.placements}
    port_by_key = {
        port.key: port
        for node in graph.station_nodes + graph.atomic_nodes
        for port in node.ports
    }
    endpoint_by_edge: dict[str, tuple[WorldPoint, WorldPoint, str, str]] = {}
    for edge in graph.edges:
        try:
            first_placement = placement_by_key[edge.start_node]
            second_placement = placement_by_key[edge.end_node]
        except KeyError as error:
            issue = MacroIssue(MacroIssueCode.MACRO_ROUTE_FAILED, edge.key, f"missing placement: {error}")
            return MacroRoutingResult((), (issue,), 0, 0, 0.0)
        first_port = port_by_key.get(edge.start_port or "")
        second_port = port_by_key.get(edge.end_port or "")
        if (edge.start_port and first_port is None) or (edge.end_port and second_port is None):
            issue = MacroIssue(MacroIssueCode.MACRO_ROUTE_FAILED, edge.key, "final route references an unknown macro port")
            return MacroRoutingResult((), (issue,), 0, 0, 0.0)
        first_point = dict(first_placement.port_points).get(
            first_port.key if first_port else "", _center(first_placement.bounds)
        )
        second_point = dict(second_placement.port_points).get(
            second_port.key if second_port else "", _center(second_placement.bounds)
        )
        endpoint_by_edge[edge.key] = (
            first_point,
            second_point,
            edge.start_node,
            edge.end_node,
        )
    expanded = {
        key: _expand(placement.bounds, config.clearance)
        for key, placement in placement_by_key.items()
    }
    for edge_key, route in route_by_key.items():
        expected_start, expected_end, start_node, end_node = endpoint_by_edge[edge_key]
        if not route.points or not _same(route.points[0], expected_start) or not _same(route.points[-1], expected_end):
            issue = MacroIssue(MacroIssueCode.MACRO_ROUTE_FAILED, edge_key, "final route endpoint does not match its macro port")
            return MacroRoutingResult((), (issue,), 0, 0, 0.0)
        start_box = expanded[start_node]
        end_box = expanded[end_node]
        start_prefix = set()
        for segment_index, (start, _end) in enumerate(zip(route.points, route.points[1:])):
            if segment_index == 0 or _point_in_box(start, start_box):
                start_prefix.add(segment_index)
            else:
                break
        end_suffix = set()
        for segment_index in range(len(route.points) - 2, -1, -1):
            if segment_index == len(route.points) - 2 or _point_in_box(route.points[segment_index + 1], end_box):
                end_suffix.add(segment_index)
            else:
                break
        for segment_index, (start, end) in enumerate(zip(route.points, route.points[1:])):
            if _direction(start, end) is None:
                issue = MacroIssue(MacroIssueCode.MACRO_ROUTE_FAILED, edge_key, "final route contains a zero-length or non-orthogonal segment")
                return MacroRoutingResult((), (issue,), 0, 0, 0.0)
            for node_key, box in expanded.items():
                if node_key == start_node and segment_index in start_prefix:
                    continue
                if node_key == end_node and segment_index in end_suffix:
                    continue
                if _segment_enters_box(start, end, box):
                    issue = MacroIssue(MacroIssueCode.MACRO_ROUTE_FAILED, edge_key, f"final route enters unrelated macro {node_key}")
                    return MacroRoutingResult((), (issue,), 0, 0, 0.0)
    glyph_issue = _endpoint_glyph_issue(graph, physical, routes)
    if glyph_issue is not None:
        return MacroRoutingResult((), (glyph_issue,), 0, 0, 0.0)
    return _finalize_route_metrics(routes)


def _finalize_routes(routes: tuple[MacroRoute, ...]) -> MacroRoutingResult:
    """Backward-compatible metric-only finalizer used by older callers/tests."""
    return _finalize_route_metrics(routes)


def route_macro_layout(
    graph: LayoutGraph,
    forest: LayoutForest,
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
    cancel_check: CancelCheck,
) -> MacroRoutingResult:
    if cancel_check():
        raise MacroLayoutCancelled()
    orders = _edge_orders(graph, forest, physical, config)
    # ``max_ripup_passes`` is the caller's explicit bound on additional
    # failure-driven orders.  Do not cap it by the three seed orders: every
    # failed edge can create a new, deterministic promotion order that was not
    # present in that initial family.
    attempt_limit = max(1, 1 + max(config.max_ripup_passes, 0))
    successes: list[MacroRoutingResult] = []
    failures: list[MacroRoutingResult] = []
    pending_orders = list(orders[:attempt_limit])
    attempted_signatures: set[tuple[str, ...]] = set()
    difficult_edge_keys: list[str] = []
    attempts = 0
    while pending_orders and attempts < attempt_limit:
        edge_order = pending_orders.pop(0)
        signature = tuple(edge.key for edge in edge_order)
        if signature in attempted_signatures:
            continue
        attempted_signatures.add(signature)
        attempts += 1
        attempt = _route_in_order(
            edge_order,
            graph,
            physical,
            config,
            cancel_check,
        )
        if attempt.issues:
            failures.append(attempt)
            failed_key = attempt.issues[0].key
            failed_edge = next(
                (edge for edge in edge_order if edge.key == failed_key),
                None,
            )
            if failed_edge is not None:
                if failed_key not in difficult_edge_keys:
                    difficult_edge_keys.append(failed_key)
                priority = {
                    edge_key: index
                    for index, edge_key in enumerate(difficult_edge_keys)
                }
                original_index = {
                    edge.key: index for index, edge in enumerate(edge_order)
                }
                promoted = tuple(
                    sorted(
                        edge_order,
                        key=lambda edge: (
                            0 if edge.key in priority else 1,
                            priority.get(edge.key, original_index[edge.key]),
                            original_index[edge.key],
                        ),
                    )
                )
                if tuple(edge.key for edge in promoted) not in attempted_signatures:
                    pending_orders.insert(0, promoted)
            continue
        # Check route metrics and real endpoint contact before comparing orders.
        # The orchestrator/refinement boundary also invokes the full public
        # hard validator on the selected complete route set.
        finalized = _finalize_route_metrics(attempt.routes)
        if finalized.issues:
            failures.append(finalized)
            continue
        glyph_issue = _endpoint_glyph_issue(graph, physical, finalized.routes)
        if glyph_issue is not None:
            failures.append(MacroRoutingResult((), (glyph_issue,), 0, 0, 0.0))
            continue
        successes.append(finalized)
        if len(successes) >= config.routing_success_limit:
            break
    if successes:
        return min(
            successes,
            key=lambda item: (
                item.crossings,
                item.total_length,
                item.bends,
                tuple(route.edge_key for route in item.routes),
                tuple(route.points for route in item.routes),
            ),
        )
    if failures:
        return min(
            failures,
            key=lambda item: tuple(
                (issue.code.value, issue.key, issue.detail) for issue in item.issues
            ),
        )
    return MacroRoutingResult((), (), 0, 0, 0.0)
