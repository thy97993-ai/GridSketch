from __future__ import annotations

import math
from collections import defaultdict, deque

from .model import (
    AbstractLayoutCandidate,
    AbstractPlacement,
    BoundarySide,
    FeederOrder,
    LayoutFeeder,
    LayoutForest,
    LayoutGraph,
    MacroLayoutConfig,
    MacroLayoutMode,
)
from .balanced import balanced_component

_MODE_SIDES = {
    MacroLayoutMode.ONE_SIDE: (BoundarySide.BOTTOM,),
    MacroLayoutMode.TWO_HORIZONTAL: (BoundarySide.LEFT, BoundarySide.RIGHT),
    MacroLayoutMode.TWO_VERTICAL: (BoundarySide.TOP, BoundarySide.BOTTOM),
    MacroLayoutMode.FOUR_SIDE: (
        BoundarySide.LEFT,
        BoundarySide.BOTTOM,
        BoundarySide.RIGHT,
        BoundarySide.TOP,
    ),
}

_DIRECTION = {
    BoundarySide.LEFT: (-1, 0),
    BoundarySide.RIGHT: (1, 0),
    BoundarySide.TOP: (0, -1),
    BoundarySide.BOTTOM: (0, 1),
}


def _tree_adjacency(graph: LayoutGraph, edge_keys: set[str]) -> dict[str, tuple[str, ...]]:
    values: dict[str, list[str]] = defaultdict(list)
    for edge in graph.edges:
        if edge.key not in edge_keys:
            continue
        values[edge.start_node].append(edge.end_node)
        values[edge.end_node].append(edge.start_node)
    return {key: tuple(sorted(neighbours)) for key, neighbours in values.items()}


def _rooted_parent(
    feeder: LayoutFeeder,
    tree_adjacency: dict[str, tuple[str, ...]],
) -> tuple[dict[str, str | None], dict[str, int]]:
    parent: dict[str, str | None] = {feeder.root_node: None}
    depth = {feeder.root_node: 0}
    queue = deque([feeder.root_node])
    allowed = set(feeder.node_keys)
    while queue:
        node = queue.popleft()
        for neighbour in tree_adjacency.get(node, ()):
            if neighbour not in allowed or neighbour in parent:
                continue
            parent[neighbour] = node
            depth[neighbour] = depth[node] + 1
            queue.append(neighbour)
    return parent, depth


def _longest_trunk(
    feeder: LayoutFeeder,
    tree_adjacency: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    parent, depth = _rooted_parent(feeder, tree_adjacency)
    if not parent:
        return ()
    deepest = min(parent, key=lambda key: (-depth[key], key))
    route: list[str] = []
    current: str | None = deepest
    while current is not None:
        route.append(current)
        current = parent[current]
    return tuple(reversed(route))


def _side_from_direction(outward: tuple[int, int]) -> BoundarySide:
    return next(side for side, direction in _DIRECTION.items() if direction == outward)


def _free_cell(
    preferred: tuple[int, int],
    direction: tuple[int, int],
    occupied: set[tuple[int, int]],
) -> tuple[int, int]:
    value = preferred
    advance = direction if direction != (0, 0) else (1, 0)
    while value in occupied:
        value = value[0] + advance[0], value[1] + advance[1]
    occupied.add(value)
    return value


def _place_feeder(
    feeder: LayoutFeeder,
    tree_adjacency: dict[str, tuple[str, ...]],
    origin: tuple[int, int],
    outward: tuple[int, int],
    occupied: set[tuple[int, int]],
) -> tuple[AbstractPlacement, ...]:
    side = _side_from_direction(outward)
    parent, _depth = _rooted_parent(feeder, tree_adjacency)
    children: dict[str, list[str]] = defaultdict(list)
    for node, owner in parent.items():
        if owner is not None:
            children[owner].append(node)
    for values in children.values():
        values.sort()
    trunk = _longest_trunk(feeder, tree_adjacency)
    trunk_set = set(trunk)
    positions: dict[str, tuple[int, int]] = {}
    perpendicular = (-outward[1], outward[0])
    for index, node in enumerate(trunk, 1):
        preferred = origin[0] + outward[0] * index, origin[1] + outward[1] * index
        positions[node] = _free_cell(preferred, outward, occupied)

    def place_branch(
        node: str,
        parent_position: tuple[int, int],
        sign: int,
    ) -> None:
        branch_direction = (perpendicular[0] * sign, perpendicular[1] * sign)
        # Move one grid cell per tree edge.  The former level multiplier made
        # an N-node branch drift 1+2+...+N cells away from its trunk.
        preferred = (
            parent_position[0] + branch_direction[0] + outward[0],
            parent_position[1] + branch_direction[1] + outward[1],
        )
        position = _free_cell(preferred, branch_direction, occupied)
        positions[node] = position
        branch_children = children.get(node, ())
        for child_index, child in enumerate(branch_children):
            place_branch(
                child,
                position,
                sign if child_index % 2 == 0 else -sign,
            )

    for trunk_node in trunk:
        non_trunk = [child for child in children.get(trunk_node, ()) if child not in trunk_set]
        for index, child in enumerate(non_trunk):
            place_branch(
                child,
                positions[trunk_node],
                -1 if index % 2 == 0 else 1,
            )

    # Defensive fallback for malformed-but-connected fixture ordering.
    for node in feeder.node_keys:
        if node not in positions:
            positions[node] = _free_cell(
                (origin[0] + outward[0], origin[1] + outward[1]),
                outward,
                occupied,
            )
    return tuple(
        AbstractPlacement(node, positions[node][0], positions[node][1], side)
        for node in feeder.node_keys
    )


def _partition_contiguous(
    feeder_keys: tuple[str, ...],
    side_count: int,
    sizes: dict[str, int],
) -> tuple[tuple[str, ...], ...]:
    if side_count == 1:
        return (feeder_keys,)
    result: list[tuple[str, ...]] = []
    cursor = 0
    remaining_load = sum(sizes[key] for key in feeder_keys)
    for side_index in range(side_count):
        remaining_sides = side_count - side_index
        if side_index == side_count - 1:
            result.append(feeder_keys[cursor:])
            break
        target = remaining_load / remaining_sides if remaining_sides else 0
        start = cursor
        load = 0
        max_cursor = len(feeder_keys) - (remaining_sides - 1)
        while cursor < max_cursor:
            candidate = sizes[feeder_keys[cursor]]
            if cursor > start and abs(load - target) <= abs(load + candidate - target):
                break
            load += candidate
            cursor += 1
        result.append(feeder_keys[start:cursor])
        remaining_load -= load
    while len(result) < side_count:
        result.append(())
    return tuple(result)


def _component_placements(
    graph: LayoutGraph,
    component,
    order: FeederOrder,
    mode: MacroLayoutMode,
) -> tuple[AbstractPlacement, ...]:
    occupied = {(0, 0)}
    placements = [AbstractPlacement(component.hub_key, 0, 0, BoundarySide.BOTTOM)]
    feeder_by_key = {item.key: item for item in component.feeders}
    sizes = {key: len(feeder_by_key[key].node_keys) for key in order.feeder_keys}
    sides = _MODE_SIDES[mode]
    groups = _partition_contiguous(order.feeder_keys, len(sides), sizes)
    tree_adjacency = _tree_adjacency(graph, set(component.tree_edge_keys))
    for side, feeder_keys in zip(sides, groups):
        outward = _DIRECTION[side]
        perpendicular = (-outward[1], outward[0])
        offset = -(len(feeder_keys) - 1)
        for feeder_index, feeder_key in enumerate(feeder_keys):
            lane = offset + 2 * feeder_index
            origin = (perpendicular[0] * lane, perpendicular[1] * lane)
            placements.extend(
                _place_feeder(
                    feeder_by_key[feeder_key],
                    tree_adjacency,
                    origin,
                    outward,
                    occupied,
                )
            )
    return tuple(placements)


def pack_component_layouts(
    layouts: tuple[tuple[str, tuple[AbstractPlacement, ...]], ...],
    gap_cells: int,
    target_aspect: float,
) -> tuple[AbstractPlacement, ...]:
    if not layouts:
        return ()
    if gap_cells < 1:
        raise ValueError("component gap cells must be positive")
    if target_aspect <= 0.0:
        raise ValueError("target canvas aspect must be positive")

    normalized: list[
        tuple[str, tuple[AbstractPlacement, ...], int, int]
    ] = []
    for component_key, placements in layouts:
        if not placements:
            continue
        min_x = min(item.grid_x for item in placements)
        min_y = min(item.grid_y for item in placements)
        shifted = tuple(
            AbstractPlacement(
                item.node_key,
                item.grid_x - min_x,
                item.grid_y - min_y,
                item.side,
            )
            for item in sorted(placements, key=lambda item: item.node_key)
        )
        width = max(item.grid_x for item in shifted) + 1
        height = max(item.grid_y for item in shifted) + 1
        normalized.append((component_key, shifted, width, height))
    normalized.sort(
        key=lambda item: (
            -(item[2] * item[3]),
            -item[3],
            -item[2],
            item[0],
        )
    )

    placed_boxes: list[tuple[int, int, int, int]] = []
    placed_layouts: list[tuple[str, tuple[AbstractPlacement, ...]]] = []
    anchors: set[tuple[int, int]] = {(0, 0)}

    def separated(
        candidate: tuple[int, int, int, int],
        existing: tuple[int, int, int, int],
    ) -> bool:
        return (
            candidate[2] + gap_cells <= existing[0]
            or existing[2] + gap_cells <= candidate[0]
            or candidate[3] + gap_cells <= existing[1]
            or existing[3] + gap_cells <= candidate[1]
        )

    for component_key, placements, width, height in normalized:
        ranked: list[tuple[tuple[float, int, int, int, int], int, int]] = []
        for x, y in sorted(anchors):
            candidate = (x, y, x + width, y + height)
            if any(not separated(candidate, existing) for existing in placed_boxes):
                continue
            boxes = placed_boxes + [candidate]
            canvas_width = max(box[2] for box in boxes)
            canvas_height = max(box[3] for box in boxes)
            aspect_distance = abs(
                math.log(
                    max(canvas_width / max(canvas_height, 1), 1e-9)
                    / target_aspect
                )
            )
            ranked.append(
                (
                    (
                        aspect_distance,
                        canvas_width * canvas_height,
                        max(canvas_width, canvas_height),
                        y,
                        x,
                    ),
                    x,
                    y,
                )
            )
        if not ranked:
            max_bottom = max((box[3] for box in placed_boxes), default=0)
            ranked.append(((0.0, width * height, max(width, height), max_bottom, 0), 0, max_bottom + gap_cells))
        _score, x, y = min(ranked, key=lambda item: item[0])
        box = (x, y, x + width, y + height)
        placed_boxes.append(box)
        shifted = tuple(
            AbstractPlacement(
                item.node_key,
                item.grid_x + x,
                item.grid_y + y,
                item.side,
            )
            for item in placements
        )
        placed_layouts.append((component_key, shifted))
        anchors.add((box[2] + gap_cells, box[1]))
        anchors.add((box[0], box[3] + gap_cells))
        anchors.add((0, box[3] + gap_cells))
        anchors.add((box[2] + gap_cells, 0))

    return tuple(
        sorted(
            (
                placement
                for _component_key, placements in placed_layouts
                for placement in placements
            ),
            key=lambda item: item.node_key,
        )
    )


def generate_abstract_candidates(
    graph: LayoutGraph,
    forest: LayoutForest,
    orders: tuple[FeederOrder, ...],
    config: MacroLayoutConfig,
) -> tuple[AbstractLayoutCandidate, ...]:
    order_by_component = {item.component_key: item for item in orders}
    candidates: list[AbstractLayoutCandidate] = []
    for mode in MacroLayoutMode:
        component_layouts: list[
            tuple[str, tuple[AbstractPlacement, ...]]
        ] = []
        for component in forest.components:
            local = balanced_component(graph, component, config) if mode is MacroLayoutMode.BALANCED else _component_placements(
                graph,
                component,
                order_by_component[component.key],
                mode,
            )
            component_layouts.append((component.key, local))
        combined = pack_component_layouts(
            tuple(component_layouts),
            config.component_gap_cells,
            config.target_canvas_aspect,
        )
        xs = [item.grid_x for item in combined]
        ys = [item.grid_y for item in combined]
        area = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) if combined else 0
        aspect = abs((max(xs) - min(xs) + 1) - (max(ys) - min(ys) + 1)) if combined else 0
        candidates.append(
            AbstractLayoutCandidate(
                key=f"abstract:{mode.value}",
                mode=mode,
                placements=combined,
                estimated_score=(float(area), float(aspect)),
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.estimated_score, item.key)))


# Compatibility for the original private helper used by existing callers.
_pack_component_layouts = pack_component_layouts
