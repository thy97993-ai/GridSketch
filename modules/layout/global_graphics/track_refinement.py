from __future__ import annotations

import math
from dataclasses import dataclass, replace
from statistics import median

from .model import (
    CancelCheck,
    LayoutGraph,
    MacroLayoutConfig,
    MacroLayoutCancelled,
    MacroRoute,
    MacroRoutingResult,
    PhysicalLayoutCandidate,
    WorldBox,
    WorldPoint,
)

_EPSILON = 1e-8


@dataclass(frozen=True, slots=True)
class ParallelSegment:
    edge_key: str
    segment_index: int
    direction: str
    fixed_coordinate: float
    interval: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ParallelCorridor:
    direction: str
    segments: tuple[ParallelSegment, ...]
    target_spacing: float


@dataclass(frozen=True, slots=True)
class TrackSlide:
    edge_key: str
    segment_index: int
    coordinate: float


@dataclass(frozen=True, slots=True)
class TrackRefinementResult:
    routing: MacroRoutingResult
    line_spacing_penalty: float
    evaluated_candidates: int
    accepted_moves: int
    timed_out: bool


def _direction(first: WorldPoint, second: WorldPoint) -> str | None:
    if abs(first[0] - second[0]) <= _EPSILON and abs(first[1] - second[1]) <= _EPSILON:
        return None
    if abs(first[0] - second[0]) <= _EPSILON:
        return "V"
    if abs(first[1] - second[1]) <= _EPSILON:
        return "H"
    return None


def _shared_segment(route: MacroRoute, start: WorldPoint, end: WorldPoint) -> bool:
    return any(
        (abs(start[0] - a[0]) <= _EPSILON and abs(start[1] - a[1]) <= _EPSILON and abs(end[0] - b[0]) <= _EPSILON and abs(end[1] - b[1]) <= _EPSILON)
        or (abs(start[0] - b[0]) <= _EPSILON and abs(start[1] - b[1]) <= _EPSILON and abs(end[0] - a[0]) <= _EPSILON and abs(end[1] - a[1]) <= _EPSILON)
        for stub in route.shared_stubs
        for a, b in zip(stub, stub[1:])
    )


def _node_box_for_edge(graph: LayoutGraph, edge_key: str) -> tuple[str, str]:
    edge = next(edge for edge in graph.edges if edge.key == edge_key)
    return edge.start_node, edge.end_node


def _strip_intersects_box(segment: ParallelSegment, other: ParallelSegment, box: WorldBox, spacing: float) -> bool:
    # A strip between two parallel segments is blocked if an unrelated macro
    # box occupies the projection overlap and lies between their coordinates.
    lo = max(segment.interval[0], other.interval[0])
    hi = min(segment.interval[1], other.interval[1])
    if hi - lo <= _EPSILON:
        return False
    if segment.direction == "H":
        return box[0] < hi and box[2] > lo and box[1] < max(segment.fixed_coordinate, other.fixed_coordinate) and box[3] > min(segment.fixed_coordinate, other.fixed_coordinate)
    return box[1] < hi and box[3] > lo and box[0] < max(segment.fixed_coordinate, other.fixed_coordinate) and box[2] > min(segment.fixed_coordinate, other.fixed_coordinate)


def parallel_corridors(
    routes: tuple[MacroRoute, ...],
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
    graph: LayoutGraph | None = None,
) -> tuple[ParallelCorridor, ...]:
    segments: list[ParallelSegment] = []
    for route in routes:
        endpoints = _node_box_for_edge(graph, route.edge_key) if graph is not None else ("", "")
        for index, (start, end) in enumerate(zip(route.points, route.points[1:])):
            direction = _direction(start, end)
            if direction is None or _shared_segment(route, start, end):
                continue
            interval = (min(start[0], end[0]), max(start[0], end[0])) if direction == "H" else (min(start[1], end[1]), max(start[1], end[1]))
            if interval[1] - interval[0] <= _EPSILON:
                continue
            segments.append(ParallelSegment(route.edge_key, index, direction, start[1] if direction == "H" else start[0], interval))
    corridors: list[ParallelCorridor] = []
    for direction in ("H", "V"):
        group = [item for item in segments if item.direction == direction]
        pairs: list[tuple[ParallelSegment, ParallelSegment, float]] = []
        for index, first in enumerate(group):
            for second in group[index + 1 :]:
                gap = abs(first.fixed_coordinate - second.fixed_coordinate)
                overlap = min(first.interval[1], second.interval[1]) - max(first.interval[0], second.interval[0])
                if overlap <= _EPSILON or gap > config.node_gap * 4.0:
                    continue
                if graph is not None:
                    f_nodes = set(_node_box_for_edge(graph, first.edge_key))
                    s_nodes = set(_node_box_for_edge(graph, second.edge_key))
                    allowed = f_nodes | s_nodes
                    blocked = False
                    for placement in physical.placements:
                        if placement.node_key in allowed:
                            continue
                        if _strip_intersects_box(first, second, placement.bounds, gap):
                            blocked = True
                            break
                    if blocked:
                        continue
                pairs.append((first, second, gap))
        if not pairs:
            continue
        adjacency: dict[ParallelSegment, set[ParallelSegment]] = {}
        for first, second, _gap in pairs:
            adjacency.setdefault(first, set()).add(second)
            adjacency.setdefault(second, set()).add(first)
        seen: set[ParallelSegment] = set()
        for root in sorted(adjacency, key=lambda item: (item.edge_key, item.segment_index)):
            if root in seen:
                continue
            stack = [root]
            component: set[ParallelSegment] = set()
            while stack:
                item = stack.pop()
                if item in component:
                    continue
                component.add(item)
                stack.extend(adjacency.get(item, ()))
            seen.update(component)
            ordered_component = sorted(component, key=lambda item: (item.fixed_coordinate, item.edge_key, item.segment_index))
            gaps = [
                abs(first.fixed_coordinate - second.fixed_coordinate)
                for first, second in zip(ordered_component, ordered_component[1:])
                if abs(first.fixed_coordinate - second.fixed_coordinate) > _EPSILON
            ]
            target = max(config.track_spacing, median(gaps) if gaps else config.track_spacing)
            corridors.append(ParallelCorridor(direction, tuple(sorted(component, key=lambda item: (item.fixed_coordinate, item.edge_key, item.segment_index))), target))
    return tuple(corridors)


def line_spacing_penalty(
    routes: tuple[MacroRoute, ...],
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
    graph: LayoutGraph | None = None,
) -> float:
    penalty = 0.0
    for corridor in parallel_corridors(routes, physical, config, graph):
        total_span = max(
            (max(item.interval[1] for item in corridor.segments) - min(item.interval[0] for item in corridor.segments)),
            _EPSILON,
        )
        for first, second in zip(corridor.segments, corridor.segments[1:]):
            if abs(first.fixed_coordinate - second.fixed_coordinate) <= _EPSILON:
                continue
            overlap = min(first.interval[1], second.interval[1]) - max(first.interval[0], second.interval[0])
            if overlap <= _EPSILON:
                continue
            gap = abs(first.fixed_coordinate - second.fixed_coordinate)
            normalized_overlap = overlap / total_span
            penalty += normalized_overlap * ((gap - corridor.target_spacing) / max(corridor.target_spacing, _EPSILON)) ** 2
    return penalty


def apply_track_slide(route: MacroRoute, slide: TrackSlide) -> MacroRoute | None:
    if route.edge_key != slide.edge_key or slide.segment_index <= 0 or slide.segment_index >= len(route.points) - 2:
        return None
    points = list(route.points)
    first, second = points[slide.segment_index], points[slide.segment_index + 1]
    direction = _direction(first, second)
    if direction is None:
        return None
    if direction == "H":
        points[slide.segment_index] = (first[0], slide.coordinate)
        points[slide.segment_index + 1] = (second[0], slide.coordinate)
    else:
        points[slide.segment_index] = (slide.coordinate, first[1])
        points[slide.segment_index + 1] = (slide.coordinate, second[1])
    compact: list[WorldPoint] = []
    for point in points:
        if compact and abs(compact[-1][0] - point[0]) <= _EPSILON and abs(compact[-1][1] - point[1]) <= _EPSILON:
            continue
        compact.append(point)
    # Preserve orthogonal identity and do not allow slide through a collapsed
    # zero-length segment.
    if any(_direction(a, b) is None for a, b in zip(compact, compact[1:])):
        return None
    return replace(route, points=tuple(compact))


def generate_track_slides(
    graph: LayoutGraph,
    physical: PhysicalLayoutCandidate,
    routing: MacroRoutingResult,
    config: MacroLayoutConfig,
) -> tuple[TrackSlide, ...]:
    corridors = parallel_corridors(routing.routes, physical, config, graph)
    candidates: list[TrackSlide] = []
    route_by_key = {route.edge_key: route for route in routing.routes}
    for corridor in corridors:
        coords = sorted({item.fixed_coordinate for item in corridor.segments})
        for segment in corridor.segments:
            route = route_by_key[segment.edge_key]
            index = segment.segment_index
            if index == 0 or index >= len(route.points) - 2:
                continue
            for coordinate in coords:
                if abs(coordinate - segment.fixed_coordinate) > _EPSILON:
                    candidates.append(TrackSlide(segment.edge_key, index, coordinate))
    unique: dict[tuple[str, int, float], TrackSlide] = {(item.edge_key, item.segment_index, item.coordinate): item for item in candidates}
    return tuple(sorted(unique.values(), key=lambda item: (item.edge_key, item.segment_index, item.coordinate)))[: config.refinement_slide_limit]


def refine_route_tracks(
    graph: LayoutGraph,
    physical: PhysicalLayoutCandidate,
    routing: MacroRoutingResult,
    config: MacroLayoutConfig,
    cancel_check: CancelCheck,
    evaluate,
    finalize,
) -> TrackRefinementResult:
    current = routing
    current_penalty = line_spacing_penalty(current.routes, physical, config, graph)
    evaluated = 0
    accepted = 0
    for slide in generate_track_slides(graph, physical, current, config):
        if cancel_check():
            raise MacroLayoutCancelled()
        evaluated += 1
        route = next((item for item in current.routes if item.edge_key == slide.edge_key), None)
        if route is None:
            continue
        shifted = apply_track_slide(route, slide)
        if shifted is None:
            continue
        candidate_routes = tuple(shifted if item.edge_key == shifted.edge_key else item for item in current.routes)
        candidate = finalize(graph, physical, candidate_routes, config)
        if candidate.issues or candidate.total_length > routing.total_length * config.refinement_length_limit_ratio:
            continue
        penalty = line_spacing_penalty(candidate.routes, physical, config, graph)
        if penalty + _EPSILON < current_penalty and evaluate(candidate) <= evaluate(current):
            current, current_penalty = candidate, penalty
            accepted += 1
    return TrackRefinementResult(current, current_penalty, evaluated, accepted, False)
