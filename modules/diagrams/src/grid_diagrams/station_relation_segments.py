"""Compile switch-side relationship polylines into shared drawable segments.

Only source edges with the same ``(pair_edge_id, feeder_node_id)`` owner may
share geometry.  The returned source mapping retains every source edge while
the segment list contains each visible piece once.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Iterable


Point = tuple[int | float, int | float]
Owner = tuple[str, str]
LineKey = tuple[str, int | float]
AtomicKey = tuple[str, int | float, int | float, int | float]


@dataclass(frozen=True)
class _Primitive:
    edge_id: str
    piece_index: int
    start: Point
    end: Point
    axis: str
    fixed: int | float
    lo: int | float
    hi: int | float

    @property
    def line_key(self) -> LineKey:
        return self.axis, self.fixed


@dataclass(frozen=True)
class _Route:
    edge_id: str
    source: str
    target: str
    pair_edge_id: str
    feeder_node_id: str
    switch_node_id: str
    points: tuple[Point, ...]
    primitives: tuple[_Primitive, ...]

    @property
    def owner(self) -> Owner:
        return self.pair_edge_id, self.feeder_node_id

    @property
    def feeder_point(self) -> Point:
        return self.points[0] if self.source == self.feeder_node_id else self.points[-1]

    @property
    def switch_point(self) -> Point:
        return self.points[0] if self.source == self.switch_node_id else self.points[-1]


@dataclass(frozen=True)
class _Atomic:
    owner: Owner
    key: AtomicKey
    start: Point
    end: Point
    source_edge_ids: tuple[str, ...]


def _required_id(edge: dict[str, Any], name: str) -> str:
    value = edge.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"source edge requires non-empty {name}")
    return value


def _coordinate(value: Any, edge_id: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
        raise ValueError(f"{edge_id}: points require finite numeric coordinates")
    return 0 if value == 0 else value


def _route(edge: Any) -> _Route:
    if not isinstance(edge, dict):
        raise ValueError("source edges must be dictionaries")
    edge_id = _required_id(edge, "edge_id")
    source = _required_id(edge, "source")
    target = _required_id(edge, "target")
    pair_edge_id = _required_id(edge, "pair_edge_id")
    feeder_node_id = _required_id(edge, "feeder_node_id")
    switch_node_id = _required_id(edge, "switch_node_id")
    if source == target or feeder_node_id == switch_node_id:
        raise ValueError(f"{edge_id}: source edge endpoints must be distinct")
    if {source, target} != {feeder_node_id, switch_node_id}:
        raise ValueError(f"{edge_id}: source/target do not match feeder/switch ownership")
    if edge.get("physical") is not False:
        raise ValueError(f"{edge_id}: relationship source edge must have physical=False")
    raw_points = edge.get("points")
    if not isinstance(raw_points, (list, tuple)) or len(raw_points) < 2:
        raise ValueError(f"{edge_id}: points require at least two coordinates")
    points: list[Point] = []
    for raw in raw_points:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            raise ValueError(f"{edge_id}: each point must be [x, y]")
        points.append((_coordinate(raw[0], edge_id), _coordinate(raw[1], edge_id)))
    primitives: list[_Primitive] = []
    for index, (start, end) in enumerate(zip(points, points[1:])):
        if start == end:
            raise ValueError(f"{edge_id}: zero-length path piece at index {index}")
        if start[1] == end[1]:
            axis, fixed, a, b = "h", start[1], start[0], end[0]
        elif start[0] == end[0]:
            axis, fixed, a, b = "v", start[0], start[1], end[1]
        else:
            raise ValueError(f"{edge_id}: path piece {index} is not orthogonal")
        primitives.append(_Primitive(edge_id, index, start, end, axis, fixed, min(a, b), max(a, b)))
    return _Route(edge_id, source, target, pair_edge_id, feeder_node_id,
                  switch_node_id, tuple(points), tuple(primitives))


def _atomic_points(key: AtomicKey) -> tuple[Point, Point]:
    axis, fixed, lo, hi = key
    if axis == "h":
        return (lo, fixed), (hi, fixed)
    return (fixed, lo), (fixed, hi)


def _group_atomics(owner: Owner, routes: list[_Route]) -> tuple[list[_Atomic], dict[LineKey, tuple[int | float, ...]]]:
    primitives = [piece for route in routes for piece in route.primitives]
    by_line: dict[LineKey, list[_Primitive]] = defaultdict(list)
    cuts: dict[LineKey, set[int | float]] = defaultdict(set)
    for piece in primitives:
        by_line[piece.line_key].append(piece)
        cuts[piece.line_key].update((piece.lo, piece.hi))

    horizontal = [piece for piece in primitives if piece.axis == "h"]
    vertical = [piece for piece in primitives if piece.axis == "v"]
    for h_piece in horizontal:
        for v_piece in vertical:
            x, y = v_piece.fixed, h_piece.fixed
            if h_piece.lo <= x <= h_piece.hi and v_piece.lo <= y <= v_piece.hi:
                cuts[h_piece.line_key].add(x)
                cuts[v_piece.line_key].add(y)

    sorted_cuts = {line: tuple(sorted(values)) for line, values in cuts.items()}
    atomics: list[_Atomic] = []
    for line, values in sorted(sorted_cuts.items()):
        axis, fixed = line
        pieces = by_line[line]
        for lo, hi in zip(values, values[1:]):
            owners = tuple(sorted({piece.edge_id for piece in pieces
                                   if piece.lo <= lo and hi <= piece.hi}))
            if not owners:
                continue
            key = axis, fixed, lo, hi
            start, end = _atomic_points(key)
            atomics.append(_Atomic(owner, key, start, end, owners))
    return atomics, sorted_cuts


def _route_atomic_keys(route: _Route, cuts: dict[LineKey, tuple[int | float, ...]]) -> list[AtomicKey]:
    result: list[AtomicKey] = []
    for piece in route.primitives:
        coordinates = [value for value in cuts[piece.line_key]
                       if piece.lo <= value <= piece.hi]
        if (piece.axis == "h" and piece.start[0] > piece.end[0]) or (
                piece.axis == "v" and piece.start[1] > piece.end[1]):
            coordinates.reverse()
        for first, second in zip(coordinates, coordinates[1:]):
            lo, hi = sorted((first, second))
            result.append((piece.axis, piece.fixed, lo, hi))
    if len(result) != len(set(result)):
        raise ValueError(f"{route.edge_id}: source path repeats a visible segment")
    return result


def _tree_check(owner: Owner, routes: list[_Route], atomics: list[_Atomic],
                route_keys: dict[str, list[AtomicKey]]) -> int:
    feeder_points = {route.feeder_point for route in routes}
    if len(feeder_points) != 1:
        raise ValueError(f"owner {owner!r}: source edges do not share one feeder endpoint")
    root = next(iter(feeder_points))
    adjacency: dict[Point, set[Point]] = defaultdict(set)
    edge_key: dict[frozenset[Point], AtomicKey] = {}
    for atomic in atomics:
        adjacency[atomic.start].add(atomic.end)
        adjacency[atomic.end].add(atomic.start)
        edge_key[frozenset((atomic.start, atomic.end))] = atomic.key
    if root not in adjacency:
        raise ValueError(f"owner {owner!r}: feeder endpoint is absent from segment union")

    parent: dict[Point, Point | None] = {root: None}
    queue = deque([root])
    while queue:
        point = queue.popleft()
        for neighbor in adjacency[point]:
            if neighbor not in parent:
                parent[neighbor] = point
                queue.append(neighbor)
    if len(parent) != len(adjacency):
        raise ValueError(f"owner {owner!r}: segment union is disconnected")
    if len(atomics) != len(adjacency) - 1:
        raise ValueError(f"owner {owner!r}: segment union contains a cycle or shortcut")

    for route in routes:
        node = route.switch_point
        if node not in parent:
            raise ValueError(f"{route.edge_id}: switch endpoint is absent from segment union")
        tree_path: list[AtomicKey] = []
        while node != root:
            previous = parent[node]
            if previous is None:
                raise ValueError(f"{route.edge_id}: invalid tree parent chain")
            tree_path.append(edge_key[frozenset((node, previous))])
            node = previous
        tree_path.reverse()
        source_path = route_keys[route.edge_id]
        if route.source == route.switch_node_id:
            source_path = list(reversed(source_path))
        if source_path != tree_path:
            raise ValueError(f"{route.edge_id}: source path is not the unique feeder-to-switch tree path")

    bends = 0
    for point, neighbors in adjacency.items():
        if len(neighbors) != 2:
            continue
        first, second = tuple(neighbors)
        first_axis = "h" if first[1] == point[1] else "v"
        second_axis = "h" if second[1] == point[1] else "v"
        bends += first_axis != second_axis
    return bends


def _strokes(owner: Owner, atomics: Iterable[_Atomic]) -> list[tuple[Owner, str, int | float, int | float, int | float]]:
    intervals: dict[LineKey, list[tuple[int | float, int | float]]] = defaultdict(list)
    for atomic in atomics:
        axis, fixed, lo, hi = atomic.key
        intervals[(axis, fixed)].append((lo, hi))
    result = []
    for (axis, fixed), pieces in sorted(intervals.items()):
        pieces.sort()
        lo, hi = pieces[0]
        for next_lo, next_hi in pieces[1:]:
            if next_lo <= hi:
                hi = max(hi, next_hi)
            else:
                result.append((owner, axis, fixed, lo, hi))
                lo, hi = next_lo, next_hi
        result.append((owner, axis, fixed, lo, hi))
    return result


def _cross_owner_checks(group_atomics: dict[Owner, list[_Atomic]]) -> int:
    strokes = [stroke for owner, atomics in sorted(group_atomics.items())
               for stroke in _strokes(owner, atomics)]
    proper_points: set[tuple[Owner, Owner, int | float, int | float]] = set()
    for index, first in enumerate(strokes):
        owner_a, axis_a, fixed_a, lo_a, hi_a = first
        for second in strokes[index + 1:]:
            owner_b, axis_b, fixed_b, lo_b, hi_b = second
            if owner_a == owner_b:
                continue
            if axis_a == axis_b:
                if fixed_a != fixed_b:
                    continue
                overlap_lo, overlap_hi = max(lo_a, lo_b), min(hi_a, hi_b)
                if overlap_lo < overlap_hi:
                    raise ValueError(f"owners {owner_a!r} and {owner_b!r}: collinear overlap")
                if overlap_lo == overlap_hi:
                    raise ValueError(f"owners {owner_a!r} and {owner_b!r}: endpoint touch")
                continue
            h = first if axis_a == "h" else second
            v = first if axis_a == "v" else second
            _, _, y, h_lo, h_hi = h
            _, _, x, v_lo, v_hi = v
            if not (h_lo <= x <= h_hi and v_lo <= y <= v_hi):
                continue
            if h_lo < x < h_hi and v_lo < y < v_hi:
                pair = tuple(sorted((owner_a, owner_b)))
                proper_points.add((pair[0], pair[1], x, y))
            else:
                raise ValueError(f"owners {owner_a!r} and {owner_b!r}: T or endpoint touch")
    return len(proper_points)


def compile_relation_segments(source_edges: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Split, validate, and deduplicate orthogonal relationship paths.

    Deduplication is strictly scoped to ``(pair_edge_id, feeder_node_id)``.
    Invalid ownership geometry raises :class:`ValueError` instead of silently
    connecting different electrical relationships.
    """
    try:
        routes = [_route(edge) for edge in source_edges]
    except TypeError as exc:
        raise ValueError("source_edges must be iterable") from exc
    edge_ids = [route.edge_id for route in routes]
    if len(edge_ids) != len(set(edge_ids)):
        raise ValueError("source edge IDs must be unique")
    if not routes:
        return {
            "segments": [],
            "source_edge_segment_ids": {},
            "checks": {
                "passed": True,
                "source_edge_count": 0,
                "segment_count": 0,
                "owner_group_count": 0,
                "proper_crossings": 0,
                "bend_count": 0,
                "total_length": 0,
            },
        }

    grouped: dict[Owner, list[_Route]] = defaultdict(list)
    for route in routes:
        grouped[route.owner].append(route)

    group_atomics: dict[Owner, list[_Atomic]] = {}
    group_route_keys: dict[Owner, dict[str, list[AtomicKey]]] = {}
    bend_count = 0
    for owner, owner_routes in sorted(grouped.items()):
        atomics, cuts = _group_atomics(owner, owner_routes)
        keys = {route.edge_id: _route_atomic_keys(route, cuts) for route in owner_routes}
        atomic_keys = {atomic.key for atomic in atomics}
        if any(key not in atomic_keys for values in keys.values() for key in values):
            raise ValueError(f"owner {owner!r}: source path could not be reconstructed")
        bend_count += _tree_check(owner, owner_routes, atomics, keys)
        group_atomics[owner] = atomics
        group_route_keys[owner] = keys

    proper_crossings = _cross_owner_checks(group_atomics)
    ordered_atomics = sorted(
        (atomic for atomics in group_atomics.values() for atomic in atomics),
        key=lambda atomic: (atomic.owner, atomic.key),
    )
    segment_id_by_owner_key: dict[tuple[Owner, AtomicKey], str] = {}
    segments = []
    for ordinal, atomic in enumerate(ordered_atomics, start=1):
        segment_id = f"relation-segment:{ordinal:06d}"
        segment_id_by_owner_key[(atomic.owner, atomic.key)] = segment_id
        segments.append({
            "segment_id": segment_id,
            "points": [[atomic.start[0], atomic.start[1]], [atomic.end[0], atomic.end[1]]],
            "pair_edge_id": atomic.owner[0],
            "feeder_node_id": atomic.owner[1],
            "source_edge_ids": list(atomic.source_edge_ids),
        })

    source_edge_segment_ids = {
        route.edge_id: [segment_id_by_owner_key[(route.owner, key)]
                        for key in group_route_keys[route.owner][route.edge_id]]
        for route in routes
    }
    total_length = sum(abs(atomic.end[0] - atomic.start[0])
                       + abs(atomic.end[1] - atomic.start[1])
                       for atomic in ordered_atomics)
    return {
        "segments": segments,
        "source_edge_segment_ids": source_edge_segment_ids,
        "checks": {
            "passed": True,
            "source_edge_count": len(routes),
            "segment_count": len(segments),
            "owner_group_count": len(grouped),
            "proper_crossings": proper_crossings,
            "bend_count": bend_count,
            "total_length": total_length,
        },
    }


__all__ = ["compile_relation_segments"]
