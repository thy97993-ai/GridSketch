"""Station pair projection and shared orthogonal-routing primitives.

The aggregated feeder-pair projection is an internal analysis input. Formal
station output keeps the source ``station_total`` specification and expands
every original switch relation before rendering.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
import heapq

from .diagrams import DiagramEdge, DiagramSpec
from .layout import Point
from .models import TieAuditClass


PAIR_KIND = "feeder_pair_skeleton"
FUNCTIONAL_TIE_EDGE_KINDS = frozenset(
    {
        TieAuditClass.CONFIRMED_OPEN_TIE.value,
        TieAuditClass.OPEN_STRUCTURAL_RELATION.value,
        TieAuditClass.CLOSED_CROSS_FEEDER.value,
        TieAuditClass.ASSUMED_CLOSED_CROSS_FEEDER.value,
        TieAuditClass.UNKNOWN_STATE_CROSS_FEEDER.value,
        TieAuditClass.CONFLICT_STATE_CROSS_FEEDER.value,
    }
)


@dataclass(frozen=True)
class FeederPairGroup:
    feeder_node_ids: tuple[str, str]
    switch_node_ids: tuple[str, ...]
    source_edge_ids: tuple[str, ...]


def group_station_ties(spec: DiagramSpec) -> tuple[FeederPairGroup, ...]:
    """Group existing two-sided relations without losing member identity."""

    nodes = {node.node_id: node for node in spec.nodes}
    feeder_by_raw = {
        node.raw_id: node.node_id for node in spec.nodes if node.kind == "feeder"
    }
    endpoints: dict[str, set[str]] = defaultdict(set)
    incident: dict[str, list[str]] = defaultdict(list)
    for edge in spec.edges:
        if edge.kind not in FUNCTIONAL_TIE_EDGE_KINDS:
            continue
        if nodes[edge.source].kind == "tie_switch":
            switch, endpoint = edge.source, edge.target
        elif nodes[edge.target].kind == "tie_switch":
            switch, endpoint = edge.target, edge.source
        else:
            raise ValueError(f"{edge.edge_id}: functional relation has no switch")
        node = nodes[endpoint]
        feeder = endpoint if node.kind == "feeder" else feeder_by_raw.get(node.feeder_id)
        if feeder is None:
            raise ValueError(f"{edge.edge_id}: endpoint has no displayed feeder")
        endpoints[switch].add(feeder)
        incident[switch].append(edge.edge_id)

    pairs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for node in spec.nodes:
        if node.kind != "tie_switch":
            continue
        pair = tuple(sorted(endpoints[node.node_id]))
        if len(pair) != 2:
            raise ValueError(
                f"{node.node_id}: expected two distinct displayed feeder sides"
            )
        pairs[pair].append(node.node_id)
    order = lambda key: (nodes[key].label, nodes[key].raw_id, key)
    return tuple(
        FeederPairGroup(
            pair,
            tuple(sorted(switches, key=order)),
            tuple(
                sorted(
                    edge for switch in switches for edge in incident[switch]
                )
            ),
        )
        for pair, switches in sorted(
            pairs.items(), key=lambda item: tuple(order(key) for key in item[0])
        )
    )


def build_station_skeleton(spec: DiagramSpec) -> DiagramSpec:
    """Build the lossless internal feeder-pair projection used by analysis."""

    if spec.kind != "station_total":
        raise ValueError("station pair projection requires a station_total source")
    groups = group_station_ties(spec)
    kept_nodes = tuple(
        node for node in spec.nodes if node.kind in {"station", "feeder"}
    )
    known = {node.node_id for node in kept_nodes}
    memberships = tuple(
        edge
        for edge in spec.edges
        if edge.kind == "administrative_membership"
        and edge.source in known
        and edge.target in known
    )
    pair_edges = tuple(
        DiagramEdge(
            edge_id="display:pair:" + "|".join(group.feeder_node_ids),
            source=group.feeder_node_ids[0],
            target=group.feeder_node_ids[1],
            kind=PAIR_KIND,
            physical=False,
            label=f"{len(group.switch_node_ids)} 个联络开关",
            attributes={
                "source_switch_node_ids": group.switch_node_ids,
                "source_edge_ids": group.source_edge_ids,
                "switch_count": len(group.switch_node_ids),
                "display_only": True,
                "operating_state_aggregated": False,
            },
        )
        for group in groups
    )
    source_switches = tuple(
        node for node in spec.nodes if node.kind == "tie_switch"
    )
    source_ties = tuple(
        edge for edge in spec.edges if edge.kind in FUNCTIONAL_TIE_EDGE_KINDS
    )
    return replace(
        spec,
        kind="station_pair_projection",
        diagram_id=spec.diagram_id + ":pair-projection",
        title=spec.title + " · 内部馈线配对投影",
        description="用于区域分析的站—馈线归属与馈线配对投影。",
        nodes=kept_nodes,
        edges=memberships + pair_edges,
        roots=tuple(key for key in spec.roots if key in known),
        layout_kind="station_region_analysis",
        metadata={
            "layout_stage": "internal_pair_projection",
            "is_complete_diagram": False,
            "focus_station_id": spec.metadata.get("focus_station_id"),
            "source_diagram_id": spec.diagram_id,
            "source_metadata": spec.metadata,
            "source_node_count": len(spec.nodes),
            "source_edge_count": len(spec.edges),
            "source_switch_nodes": source_switches,
            "source_tie_edges": source_ties,
            "source_switch_count": len(source_switches),
            "expanded_switch_count": 0,
            "feeder_pair_count": len(groups),
            "membership_semantics": "administrative_not_electrical_bus",
            "pair_semantics": "feeder_level_analysis_relation",
        },
    )


def _segment_hits(a, b, rectangle):
    if a.y == b.y:
        return (
            rectangle.y < a.y < rectangle.bottom
            and max(min(a.x, b.x), rectangle.x)
            < min(max(a.x, b.x), rectangle.right)
        )
    if a.x == b.x:
        return (
            rectangle.x < a.x < rectangle.right
            and max(min(a.y, b.y), rectangle.y)
            < min(max(a.y, b.y), rectangle.bottom)
        )
    return True


def _simplify(points):
    result = []
    for point in points:
        if result and point == result[-1]:
            continue
        while len(result) > 1 and (
            (result[-2].x == result[-1].x == point.x)
            or (result[-2].y == result[-1].y == point.y)
        ):
            result.pop()
        result.append(point)
    return tuple(result)


def _overlap(a, b, c, d):
    if a.y == b.y == c.y == d.y:
        return (
            min(max(a.x, b.x), max(c.x, d.x))
            - max(min(a.x, b.x), min(c.x, d.x))
            > 0.01
        )
    if a.x == b.x == c.x == d.x:
        return (
            min(max(a.y, b.y), max(c.y, d.y))
            - max(min(a.y, b.y), min(c.y, d.y))
            > 0.01
        )
    return False


def _cross(a, b, c, d):
    if a.y == b.y and c.x == d.x:
        return (
            min(a.x, b.x) < c.x < max(a.x, b.x)
            and min(c.y, d.y) < a.y < max(c.y, d.y)
        )
    if a.x == b.x and c.y == d.y:
        return _cross(c, d, a, b)
    return False


class OrthogonalRouter:
    """Compressed rectilinear grid with obstacle and lane separation."""

    def __init__(
        self,
        geometry,
        ports,
        width,
        height,
        *,
        optimize=True,
        bounds=None,
        clearance=8,
        grid_pitch=12,
        bend_cost=60,
        crossing_cost=120,
    ):
        self.obstacles = tuple(
            geometry_item.body.expanded(clearance)
            for geometry_item in geometry.values()
        )
        self.bend_cost, self.crossing_cost = bend_cost, crossing_cost
        xmin, ymin, xmax, ymax = (
            (bounds.x, bounds.y, bounds.right, bounds.bottom)
            if bounds
            else (0, 130, width, height)
        )
        xs = {xmin + grid_pitch, xmax - grid_pitch} if bounds else {24.0, width - 24.0}
        ys = {ymin + grid_pitch, ymax - grid_pitch} if bounds else {140.0, height - 24.0}
        escape_pitch = grid_pitch if bounds else 10
        for rectangle in self.obstacles:
            xs.update((rectangle.x - grid_pitch, rectangle.right + grid_pitch))
            ys.update((rectangle.y - grid_pitch, rectangle.bottom + grid_pitch))
        for pair in ports.values():
            for port in pair:
                xs.update(
                    (
                        port.escape.x - escape_pitch,
                        port.escape.x,
                        port.escape.x + escape_pitch,
                    )
                )
                ys.update(
                    (
                        port.escape.y - escape_pitch,
                        port.escape.y,
                        port.escape.y + escape_pitch,
                    )
                )
        self.xs = sorted(x for x in xs if xmin < x < xmax)
        self.ys = sorted(y for y in ys if ymin < y < ymax)
        self.xindex = {x: index for index, x in enumerate(self.xs)}
        self.yindex = {y: index for index, y in enumerate(self.ys)}
        self.blocked = {}
        self.occupied = set()
        self.penalty = defaultdict(float)
        self.used = []
        self.horizontal = defaultdict(list)
        self.vertical = defaultdict(list)
        self.optimize = optimize

    def _cost(self, a, b):
        aligned = self.horizontal[a.y] if a.y == b.y else self.vertical[a.x]
        if any(_overlap(a, b, c, d) for c, d in aligned):
            return None
        if any(_segment_hits(a, b, rectangle) for rectangle in self.obstacles):
            return None
        crossings = (
            sum(_cross(a, b, c, d) for c, d in self.used) if self.optimize else 0
        )
        return (
            abs(a.x - b.x)
            + abs(a.y - b.y)
            + crossings * self.crossing_cost
        )

    def _extra_blocked(self, a, b):
        return False

    def _can_turn(self, point):
        return True

    def route(self, pair):
        start, end = pair[0].escape, pair[1].escape
        candidates = [(start, end)] if start.x == end.x or start.y == end.y else []
        candidates.extend(
            (
                (start, Point(start.x, end.y), end),
                (start, Point(end.x, start.y), end),
            )
        )
        accepted = []
        for route in candidates:
            route = _simplify(route)
            costs = [self._cost(a, b) for a, b in zip(route, route[1:])]
            if all(cost is not None for cost in costs):
                accepted.append(
                    (
                        sum(costs)
                        + self.bend_cost * max(0, len(route) - 2),
                        route,
                    )
                )
        best = min(accepted, key=lambda item: item[0]) if accepted else None
        straight_cost = (
            sum(
                abs(a.x - b.x) + abs(a.y - b.y)
                for a, b in zip(best[1], best[1][1:])
            )
            + self.bend_cost * max(0, len(best[1]) - 2)
            if best
            else 0
        )
        if best and (not self.optimize or best[0] <= straight_cost):
            route = best[1]
        else:
            route = self._search(start, end)
        route = _simplify((pair[0].point, *route, pair[1].point))
        for a, b in zip(route, route[1:]):
            self.used.append((a, b))
            (
                self.horizontal[a.y] if a.y == b.y else self.vertical[a.x]
            ).append((a, b))
            self._reserve(a, b)
        return route

    def _reserve(self, a, b):
        horizontal = a.y == b.y
        along = self.xs if horizontal else self.ys
        across = self.ys if horizontal else self.xs
        lo, hi = sorted((a.x, b.x) if horizontal else (a.y, b.y))
        fixed = a.y if horizontal else a.x
        fixed_index = bisect_left(across, fixed)
        exact = fixed_index < len(across) and across[fixed_index] == fixed
        for index in range(
            max(0, bisect_right(along, lo) - 1),
            min(len(along) - 1, bisect_left(along, hi)),
        ):
            if exact:
                key = (
                    (index, fixed_index, 1)
                    if horizontal
                    else (fixed_index, index, 2)
                )
                self.occupied.add(key)
        for index in range(bisect_right(along, lo), bisect_left(along, hi)):
            intervals = (fixed_index - 1, fixed_index) if exact else (fixed_index - 1,)
            for across_index in intervals:
                if 0 <= across_index < len(across) - 1:
                    key = (
                        (index, across_index, 2)
                        if horizontal
                        else (across_index, index, 1)
                    )
                    self.penalty[key] += (
                        self.crossing_cost / 2 if exact else self.crossing_cost
                    )

    def _search(self, start, end):
        source = (self.xindex[start.x], self.yindex[start.y], 0)
        target = (self.xindex[end.x], self.yindex[end.y])
        distance = {source: 0}
        parent = {}
        queue = [(0, 0, source)]
        found = None
        while queue:
            _, cost, state = heapq.heappop(queue)
            if cost != distance.get(state):
                continue
            ix, iy, direction = state
            if (ix, iy) == target:
                found = state
                break
            a = Point(self.xs[ix], self.ys[iy])
            for jx, jy, next_direction in (
                (ix - 1, iy, 1),
                (ix + 1, iy, 1),
                (ix, iy - 1, 2),
                (ix, iy + 1, 2),
            ):
                if not (0 <= jx < len(self.xs) and 0 <= jy < len(self.ys)):
                    continue
                b = Point(self.xs[jx], self.ys[jy])
                key = (min(ix, jx), min(iy, jy), next_direction)
                blocked = self.blocked.get(key)
                if blocked is None:
                    blocked = any(
                        _segment_hits(a, b, rectangle)
                        for rectangle in self.obstacles
                    )
                    self.blocked[key] = blocked
                if blocked or self._extra_blocked(a, b):
                    continue
                if key in self.occupied:
                    continue
                if (
                    direction
                    and direction != next_direction
                    and not self._can_turn(a)
                ):
                    continue
                step = abs(a.x - b.x) + abs(a.y - b.y)
                if self.optimize:
                    step += self.penalty[key]
                value = cost + step + (
                    self.bend_cost
                    if direction and direction != next_direction
                    else 0
                )
                next_state = (jx, jy, next_direction)
                if value >= distance.get(next_state, float("inf")):
                    continue
                distance[next_state] = value
                parent[next_state] = state
                heuristic = abs(b.x - end.x) + abs(b.y - end.y)
                heapq.heappush(queue, (value + heuristic, value, next_state))
        if found is None:
            raise ValueError(
                f"no obstacle-free distinct orthogonal route: {start} -> {end}"
            )
        path = []
        while True:
            path.append(Point(self.xs[found[0]], self.ys[found[1]]))
            if found == source:
                break
            found = parent[found]
        return _simplify(reversed(path))


__all__ = [
    "FUNCTIONAL_TIE_EDGE_KINDS",
    "PAIR_KIND",
    "FeederPairGroup",
    "OrthogonalRouter",
    "build_station_skeleton",
    "group_station_ties",
]
