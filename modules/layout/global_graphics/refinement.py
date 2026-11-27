from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Callable

from .layout import pack_component_layouts
from .model import (
    AbstractLayoutCandidate,
    AbstractPlacement,
    AestheticMetrics,
    CancelCheck,
    FeederOrder,
    LayoutForest,
    LayoutGraph,
    MacroLayoutCancelled,
    MacroLayoutConfig,
    MacroRefinementResult,
    MacroRefinementStopReason,
    MacroRoute,
    MacroRoutingResult,
    PhysicalLayoutCandidate,
    WorldBox,
    WorldPoint,
)
from .physicalize import physicalize_candidate
from .routing import finalize_macro_routes, route_macro_layout
from .track_refinement import line_spacing_penalty, refine_route_tracks


def _center(bounds: WorldBox) -> tuple[float, float]:
    return ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)


def node_spacing_penalty(
    forest: LayoutForest,
    abstract: AbstractLayoutCandidate,
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
) -> float:
    component_nodes = {key for component in forest.components for key in component.node_keys}
    component_by_node = {key: component.key for component in forest.components for key in component.node_keys}
    abstract_by_key = {item.node_key: item for item in abstract.placements}
    placement_by_key = {item.node_key: item for item in physical.placements}
    penalty = 0.0
    placements = tuple(sorted(abstract.placements, key=lambda item: item.node_key))
    pairs: list[tuple[AbstractPlacement, AbstractPlacement]] = []
    for component in forest.components:
        members = [item for item in placements if item.node_key in component.node_keys]
        for group in (
            sorted(members, key=lambda item: (item.grid_y, item.grid_x, item.node_key)),
            sorted(members, key=lambda item: (item.grid_x, item.grid_y, item.node_key)),
        ):
            for first, second in zip(group, group[1:]):
                if first.grid_y == second.grid_y or first.grid_x == second.grid_x:
                    pairs.append((first, second))
    seen_pairs: set[tuple[str, str]] = set()
    for first, second in pairs:
            pair_key = tuple(sorted((first.node_key, second.node_key)))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            same_row = first.grid_y == second.grid_y
            same_col = first.grid_x == second.grid_x
            if not (same_row or same_col):
                continue
            first_box = placement_by_key[first.node_key].bounds
            second_box = placement_by_key[second.node_key].bounds
            if same_row:
                gap = max(0.0, max(first_box[0], second_box[0]) - min(first_box[2], second_box[2]))
                if first_box[0] <= second_box[0]:
                    gap = second_box[0] - first_box[2]
                else:
                    gap = first_box[0] - second_box[2]
            else:
                gap = second_box[1] - first_box[3] if first_box[1] <= second_box[1] else first_box[1] - second_box[3]
            normalized = (gap - config.node_gap) / max(config.unit_distance, 1e-8)
            penalty += normalized * normalized
    return penalty


def measure_aesthetics(
    graph: LayoutGraph,
    forest: LayoutForest,
    baseline_physical: PhysicalLayoutCandidate,
    abstract: AbstractLayoutCandidate,
    physical: PhysicalLayoutCandidate,
    routing: MacroRoutingResult,
    config: MacroLayoutConfig,
) -> AestheticMetrics:
    baseline_centers = {item.node_key: _center(item.bounds) for item in baseline_physical.placements}
    movement = sum(
        math.dist(baseline_centers[key], _center(item.bounds))
        for item in physical.placements
        if (key := item.node_key) in baseline_centers
    )
    line_penalty = line_spacing_penalty(routing.routes, physical, config, graph)
    node_penalty = node_spacing_penalty(forest, abstract, physical, config)
    cost = (
        routing.total_length / max(config.unit_distance, 1e-8)
        + config.refinement_bend_weight * routing.bends
        + config.refinement_crossing_weight * routing.crossings
        + config.refinement_line_spacing_weight * line_penalty
        + config.refinement_node_spacing_weight * node_penalty
        + config.refinement_movement_weight * movement / max(config.unit_distance, 1e-8)
    )
    return AestheticMetrics(
        routing.total_length,
        routing.bends,
        routing.crossings,
        line_penalty,
        node_penalty,
        movement,
        cost,
    )


def within_length_limit(candidate: MacroRoutingResult, baseline: MacroRoutingResult, config: MacroLayoutConfig) -> bool:
    return candidate.total_length <= baseline.total_length * config.refinement_length_limit_ratio + 1e-8


def aesthetic_rank(metrics: AestheticMetrics, key: str = "") -> tuple[int, float, int, float, float, float, str]:
    # Keep the same primary priorities as the route-order comparison. Spacing
    # and movement distinguish otherwise equally good routes.
    return (metrics.crossings, metrics.total_length, metrics.bends, metrics.aesthetic_cost, metrics.line_spacing_penalty, metrics.node_spacing_penalty, key)


def problem_node_keys(
    graph: LayoutGraph,
    forest: LayoutForest,
    abstract: AbstractLayoutCandidate,
    physical: PhysicalLayoutCandidate,
    routing: MacroRoutingResult,
    config: MacroLayoutConfig,
) -> tuple[str, ...]:
    del abstract, physical
    scores: dict[str, float] = {item.key: 0.0 for item in graph.station_nodes + graph.atomic_nodes}
    edge_by_key = {edge.key: edge for edge in graph.edges}
    for route in routing.routes:
        edge = edge_by_key.get(route.edge_key)
        if edge is None:
            continue
        contribution = route.length / max(config.unit_distance, 1e-8) + route.bends * config.refinement_bend_weight + route.crossings * config.refinement_crossing_weight
        scores[edge.start_node] = scores.get(edge.start_node, 0.0) + contribution
        scores[edge.end_node] = scores.get(edge.end_node, 0.0) + contribution
    component_keys = {key for component in forest.components for key in component.node_keys}
    return tuple(sorted((key for key in component_keys if scores.get(key, 0.0) > 0.0), key=lambda key: (-scores[key], key)))[: config.refinement_problem_node_limit]


def _neighbor_key(placements: tuple[AbstractPlacement, ...], suffix: str) -> str:
    signature = tuple((item.node_key, item.grid_x, item.grid_y, item.side.value) for item in sorted(placements, key=lambda item: item.node_key))
    coordinates = ";".join(
        f"{node_key}@{grid_x},{grid_y},{side}"
        for node_key, grid_x, grid_y, side in signature
    )
    return f"refined:{suffix}:{coordinates}"


def generate_abstract_neighbors(
    graph: LayoutGraph,
    forest: LayoutForest,
    abstract: AbstractLayoutCandidate,
    problem_keys: tuple[str, ...],
    config: MacroLayoutConfig,
) -> tuple[AbstractLayoutCandidate, ...]:
    placements = tuple(sorted(abstract.placements, key=lambda item: item.node_key))
    by_component = {key: component.key for component in forest.components for key in component.node_keys}
    occupancy = {(item.grid_x, item.grid_y): item.node_key for item in placements}
    generated: dict[str, AbstractLayoutCandidate] = {}

    def add(candidate_placements: tuple[AbstractPlacement, ...], suffix: str) -> None:
        # Repack connected components as whole rectangles after every local
        # mutation so a component cannot drift into another component's grid
        # region.  Internal relative coordinates are retained by the packer.
        component_layouts = tuple(
            (
                component.key,
                tuple(item for item in candidate_placements if item.node_key in component.node_keys),
            )
            for component in forest.components
        )
        repacked = pack_component_layouts(
            component_layouts,
            config.component_gap_cells,
            config.target_canvas_aspect,
        )
        candidate_placements = tuple(sorted(repacked, key=lambda item: item.node_key))
        key = _neighbor_key(candidate_placements, suffix)
        if key == abstract.key:
            return
        generated[key] = AbstractLayoutCandidate(key, abstract.mode, tuple(sorted(candidate_placements, key=lambda item: item.node_key)), abstract.estimated_score)

    # Pair swaps are the most useful local equivalent of an order mutation.
    for index, first in enumerate(placements):
        if problem_keys and first.node_key not in problem_keys:
            continue
        for second in placements[index + 1 :]:
            if by_component.get(first.node_key) != by_component.get(second.node_key):
                continue
            values = list(placements)
            values[index] = replace(first, grid_x=second.grid_x, grid_y=second.grid_y)
            values[placements.index(second)] = replace(second, grid_x=first.grid_x, grid_y=first.grid_y)
            add(tuple(values), "swap")
    # Empty-neighbour moves compact a problematic macro without changing its
    # side assignment or crossing a component's existing grid cell.
    for item in placements:
        if problem_keys and item.node_key not in problem_keys:
            continue
        component = by_component.get(item.node_key)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            target = (item.grid_x + dx, item.grid_y + dy)
            if target in occupancy:
                continue
            values = [replace(value, grid_x=target[0], grid_y=target[1]) if value.node_key == item.node_key else value for value in placements]
            add(tuple(values), "empty")
    # Component mirror and compact operations preserve the feeder side model.
    for component in forest.components:
        members = [item for item in placements if item.node_key in component.node_keys]
        if not members:
            continue
        min_x, max_x = min(item.grid_x for item in members), max(item.grid_x for item in members)
        mirrored = tuple(replace(item, grid_x=min_x + max_x - item.grid_x) if item.node_key in component.node_keys else item for item in placements)
        add(mirrored, "mirror")
        compacted = tuple(replace(item, grid_x=item.grid_x - min_x) if item.node_key in component.node_keys else item for item in placements)
        add(compacted, "compact")
    return tuple(sorted(generated.values(), key=lambda item: item.key))


_EPSILON = 1e-8


def _same(first: WorldPoint, second: WorldPoint) -> bool:
    return (
        abs(first[0] - second[0]) <= _EPSILON
        and abs(first[1] - second[1]) <= _EPSILON
    )


def _direction(first: WorldPoint, second: WorldPoint) -> str | None:
    if _same(first, second):
        return None
    if abs(first[0] - second[0]) <= _EPSILON:
        return "V"
    if abs(first[1] - second[1]) <= _EPSILON:
        return "H"
    return None


def _merge_collinear(points: tuple[WorldPoint, ...]) -> tuple[WorldPoint, ...]:
    result: list[WorldPoint] = []
    for point in points:
        if result and _same(result[-1], point):
            continue
        if (
            len(result) >= 2
            and _direction(result[-2], result[-1])
            == _direction(result[-1], point)
        ):
            result[-1] = point
        else:
            result.append(point)
    return tuple(result)


def _segment_enters_box(
    start: WorldPoint,
    end: WorldPoint,
    box: WorldBox,
) -> bool:
    direction = _direction(start, end)
    if direction == "H":
        return (
            box[1] + _EPSILON < start[1] < box[3] - _EPSILON
            and min(start[0], end[0]) < box[2] - _EPSILON
            and max(start[0], end[0]) > box[0] + _EPSILON
        )
    if direction == "V":
        return (
            box[0] + _EPSILON < start[0] < box[2] - _EPSILON
            and min(start[1], end[1]) < box[3] - _EPSILON
            and max(start[1], end[1]) > box[1] + _EPSILON
        )
    return True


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
    horizontal = (
        (first_start, first_end)
        if first_direction == "H"
        else (second_start, second_end)
    )
    vertical = (
        (first_start, first_end)
        if first_direction == "V"
        else (second_start, second_end)
    )
    x = vertical[0][0]
    y = horizontal[0][1]
    return (
        min(horizontal[0][0], horizontal[1][0]) + _EPSILON
        < x
        < max(horizontal[0][0], horizontal[1][0]) - _EPSILON
        and min(vertical[0][1], vertical[1][1]) + _EPSILON
        < y
        < max(vertical[0][1], vertical[1][1]) - _EPSILON
    )


def _proxy_route(
    start: WorldPoint,
    end: WorldPoint,
    obstacles: tuple[WorldBox, ...],
) -> tuple[tuple[WorldPoint, ...], int, float, int]:
    candidates: list[tuple[WorldPoint, ...]] = []
    if _direction(start, end) is not None:
        candidates.append((start, end))
    candidates.extend(
        (
            _merge_collinear((start, (end[0], start[1]), end)),
            _merge_collinear((start, (start[0], end[1]), end)),
        )
    )
    unique = tuple(dict.fromkeys(route for route in candidates if len(route) >= 2))
    ranked = []
    for route in unique:
        obstacle_hits = sum(
            _segment_enters_box(first, second, box)
            for first, second in zip(route, route[1:])
            for box in obstacles
        )
        length = sum(
            math.dist(first, second)
            for first, second in zip(route, route[1:])
        )
        bends = max(0, len(route) - 2)
        ranked.append(((obstacle_hits, length, bends, route), route))
    _score, route = min(ranked, key=lambda item: item[0])
    return route, _score[0], _score[1], _score[2]


def _rough_route_score(
    graph: LayoutGraph,
    physical: PhysicalLayoutCandidate,
) -> tuple[int, int, float, int]:
    placement_by_key = {item.node_key: item for item in physical.placements}
    routes: list[tuple[WorldPoint, ...]] = []
    obstacle_hits = 0
    length = 0.0
    bends = 0
    for edge in graph.edges:
        first = placement_by_key[edge.start_node]
        second = placement_by_key[edge.end_node]
        first_point = dict(first.port_points).get(edge.start_port or "", _center(first.bounds))
        second_point = dict(second.port_points).get(edge.end_port or "", _center(second.bounds))
        obstacles = tuple(
            placement.bounds
            for node_key, placement in sorted(placement_by_key.items())
            if node_key not in {edge.start_node, edge.end_node}
        )
        route, route_hits, route_length, route_bends = _proxy_route(
            first_point,
            second_point,
            obstacles,
        )
        routes.append(route)
        obstacle_hits += route_hits
        length += route_length
        bends += route_bends
    crossings = 0
    for first_index, first in enumerate(routes):
        for second in routes[first_index + 1 :]:
            crossings += sum(
                _proper_crossing(
                    first_start,
                    first_end,
                    second_start,
                    second_end,
                )
                for first_start, first_end in zip(first, first[1:])
                for second_start, second_end in zip(second, second[1:])
            )
    return crossings, obstacle_hits, length, bends


def proxy_rank(
    graph: LayoutGraph,
    forest: LayoutForest,
    candidate: AbstractLayoutCandidate,
    physical: PhysicalLayoutCandidate,
    config: MacroLayoutConfig,
) -> tuple[float, ...]:
    del forest
    rough_crossings, obstacle_hits, rough_length, rough_bends = _rough_route_score(
        graph,
        physical,
    )
    area = max(physical.canvas_bounds[2] - physical.canvas_bounds[0], 0.0) * max(physical.canvas_bounds[3] - physical.canvas_bounds[1], 0.0)
    width = max(physical.canvas_bounds[2] - physical.canvas_bounds[0], 1e-8)
    height = max(physical.canvas_bounds[3] - physical.canvas_bounds[1], 1e-8)
    aspect = abs(math.log((width / height) / max(config.target_canvas_aspect, 1e-8)))
    return (
        float(rough_crossings),
        float(obstacle_hits),
        rough_length,
        float(rough_bends),
        aspect,
        area,
        float(len(graph.edges)),
        candidate.key,
    )


RouteFunction = Callable[[LayoutGraph, LayoutForest, PhysicalLayoutCandidate, MacroLayoutConfig, CancelCheck], MacroRoutingResult]


def _abstract_route_span(graph: LayoutGraph, candidate: AbstractLayoutCandidate):
    """Cheap advisory preselection before quadratic route proxy scoring."""
    positions = {item.node_key: (item.grid_x, item.grid_y) for item in candidate.placements}
    span = sum(
        abs(positions[edge.start_node][0] - positions[edge.end_node][0])
        + abs(positions[edge.start_node][1] - positions[edge.end_node][1])
        for edge in graph.edges
    )
    return span, candidate.key


def _baseline_result(
    forest: LayoutForest,
    graph: LayoutGraph,
    baseline_abstract: AbstractLayoutCandidate,
    baseline_physical: PhysicalLayoutCandidate,
    baseline_routing: MacroRoutingResult,
    config: MacroLayoutConfig,
    reason: MacroRefinementStopReason,
    diagnostics: tuple[str, ...] = (),
    elapsed: float = 0.0,
) -> MacroRefinementResult:
    metrics = measure_aesthetics(graph, forest, baseline_physical, baseline_abstract, baseline_physical, baseline_routing, config)
    return MacroRefinementResult(baseline_abstract, baseline_physical, baseline_routing, metrics, metrics, 0, 0, 0, 0, reason, elapsed, diagnostics)


def refine_macro_layout(
    graph: LayoutGraph,
    forest: LayoutForest,
    orders: tuple[FeederOrder, ...],
    baseline_abstract: AbstractLayoutCandidate,
    baseline_physical: PhysicalLayoutCandidate,
    baseline_routing: MacroRoutingResult,
    config: MacroLayoutConfig,
    cancel_check: CancelCheck,
    progress,
    *,
    route_fn: RouteFunction = route_macro_layout,
    monotonic=time.monotonic,
) -> MacroRefinementResult:
    del orders
    started = monotonic()
    if not config.refinement_enabled:
        return _baseline_result(forest, graph, baseline_abstract, baseline_physical, baseline_routing, config, MacroRefinementStopReason.BASELINE_RETAINED, ("refinement_disabled",), monotonic() - started)
    try:
        if cancel_check():
            raise MacroLayoutCancelled()
        current_abstract, current_physical, current_routing = baseline_abstract, baseline_physical, baseline_routing
        baseline_metrics = measure_aesthetics(graph, forest, baseline_physical, baseline_abstract, baseline_physical, baseline_routing, config)
        current_metrics = baseline_metrics
        evaluated_proxy = routed = accepted = 0
        diagnostics: list[str] = []
        stop_reason = MacroRefinementStopReason.NO_IMPROVEMENT
        hit_evaluation_limit = False
        for round_index in range(config.refinement_move_rounds):
            if monotonic() - started >= config.refinement_time_limit_seconds:
                stop_reason = MacroRefinementStopReason.TIME_LIMIT
                break
            keys = problem_node_keys(graph, forest, current_abstract, current_physical, current_routing, config)
            neighbors = generate_abstract_neighbors(graph, forest, current_abstract, keys, config)
            if len(neighbors) > config.refinement_proxy_candidate_limit:
                hit_evaluation_limit = True
                neighbors = tuple(sorted(
                    neighbors, key=lambda item: _abstract_route_span(graph, item)
                )[: config.refinement_proxy_candidate_limit])
            ranked: list[tuple[tuple[float, ...], AbstractLayoutCandidate, PhysicalLayoutCandidate]] = []
            for candidate in neighbors:
                if monotonic() - started >= config.refinement_time_limit_seconds:
                    stop_reason = MacroRefinementStopReason.TIME_LIMIT
                    break
                try:
                    physical = physicalize_candidate(graph, candidate, config)
                except Exception:
                    continue
                ranked.append((proxy_rank(graph, forest, candidate, physical, config), candidate, physical))
            evaluated_proxy += len(ranked)
            ranked.sort(key=lambda item: item[0])
            shortlist = ranked
            if len(shortlist) > config.refinement_route_candidate_limit:
                hit_evaluation_limit = True
            shortlist = shortlist[: config.refinement_route_candidate_limit]
            best = (current_metrics, current_abstract, current_physical, current_routing)
            for _proxy, candidate, physical in shortlist:
                if cancel_check():
                    raise MacroLayoutCancelled()
                if monotonic() - started >= config.refinement_time_limit_seconds:
                    stop_reason = MacroRefinementStopReason.TIME_LIMIT
                    break
                routed += 1
                result = route_fn(graph, forest, physical, config, cancel_check)
                if result.issues:
                    continue
                result = finalize_macro_routes(graph, physical, result.routes, config)
                if result.issues or not within_length_limit(result, baseline_routing, config):
                    continue
                metrics = measure_aesthetics(graph, forest, baseline_physical, candidate, physical, result, config)
                if aesthetic_rank(metrics, candidate.key) < aesthetic_rank(best[0], best[1].key):
                    best = (metrics, candidate, physical, result)
            if best[1].key == current_abstract.key:
                stop_reason = MacroRefinementStopReason.EVALUATION_LIMIT if hit_evaluation_limit else MacroRefinementStopReason.NO_IMPROVEMENT
                break
            current_metrics, current_abstract, current_physical, current_routing = best
            accepted += 1
            if progress is not None:
                progress(f"宏节点精修轮次 {round_index + 1}", 86 + min(round_index + 1, 2) * 2)
        # Track-slide refinement is deliberately after node moves.  It never
        # changes node positions and must pass the same public hard validator.
        if stop_reason != MacroRefinementStopReason.TIME_LIMIT and config.refinement_slide_limit:
            track = refine_route_tracks(
                graph,
                current_physical,
                current_routing,
                config,
                cancel_check,
                lambda value: aesthetic_rank(measure_aesthetics(graph, forest, baseline_physical, current_abstract, current_physical, value, config)),
                finalize_macro_routes,
            )
            if track.accepted_moves:
                current_routing = track.routing
                current_metrics = measure_aesthetics(graph, forest, baseline_physical, current_abstract, current_physical, current_routing, config)
            accepted_track = track.accepted_moves
        else:
            accepted_track = 0
        if current_metrics.aesthetic_cost + 1e-8 >= baseline_metrics.aesthetic_cost and accepted == 0 and accepted_track == 0:
            current_abstract, current_physical, current_routing, current_metrics = baseline_abstract, baseline_physical, baseline_routing, baseline_metrics
            stop_reason = MacroRefinementStopReason.BASELINE_RETAINED
        elif hit_evaluation_limit and stop_reason == MacroRefinementStopReason.NO_IMPROVEMENT:
            stop_reason = MacroRefinementStopReason.EVALUATION_LIMIT
        return MacroRefinementResult(current_abstract, current_physical, current_routing, baseline_metrics, current_metrics, evaluated_proxy, routed, accepted, accepted_track, stop_reason, monotonic() - started, tuple(diagnostics))
    except MacroLayoutCancelled:
        raise
    except Exception:
        return _baseline_result(forest, graph, baseline_abstract, baseline_physical, baseline_routing, config, MacroRefinementStopReason.BASELINE_RETAINED, ("refinement_internal_error",), monotonic() - started)
