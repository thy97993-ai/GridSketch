from __future__ import annotations

from .model import (
    AbstractLayoutCandidate,
    LayoutGraph,
    MacroIssue,
    MacroIssueCode,
    MacroLayoutConfig,
    MacroLayoutFailure,
    PhysicalLayoutCandidate,
    PhysicalPlacement,
    WorldBox,
)


def _overlap(first: WorldBox, second: WorldBox, clearance: float) -> bool:
    return not (
        first[2] + clearance <= second[0]
        or second[2] + clearance <= first[0]
        or first[3] + clearance <= second[1]
        or second[3] + clearance <= first[1]
    )


def _axis_centers(
    coordinates: tuple[int, ...],
    sizes: dict[int, float],
    gap: float,
) -> dict[int, float]:
    if not coordinates:
        return {}
    centers = {coordinates[0]: 0.0}
    for previous, current in zip(coordinates, coordinates[1:]):
        empty_cells = max(0, current - previous - 1)
        centers[current] = (
            centers[previous]
            + sizes[previous] / 2.0
            + gap * (empty_cells + 1)
            + sizes[current] / 2.0
        )
    return centers


def physicalize_candidate(
    graph: LayoutGraph,
    candidate: AbstractLayoutCandidate,
    config: MacroLayoutConfig,
) -> PhysicalLayoutCandidate:
    node_by_key = {item.key: item for item in graph.station_nodes}
    node_by_key.update({item.key: item for item in graph.atomic_nodes})
    if {item.node_key for item in candidate.placements} != set(node_by_key):
        raise MacroLayoutFailure(
            MacroIssue(
                MacroIssueCode.MACRO_PHYSICALIZATION_FAILED,
                candidate.key,
                "abstract candidate does not cover every macro node exactly once",
            )
        )
    width_by_column: dict[int, float] = {}
    height_by_row: dict[int, float] = {}
    for placement in candidate.placements:
        node = node_by_key[placement.node_key]
        width_by_column[placement.grid_x] = max(
            width_by_column.get(placement.grid_x, 0.0), node.width
        )
        height_by_row[placement.grid_y] = max(
            height_by_row.get(placement.grid_y, 0.0), node.height
        )
    x_coordinates = tuple(sorted(width_by_column))
    y_coordinates = tuple(sorted(height_by_row))
    x_centers = _axis_centers(x_coordinates, width_by_column, config.node_gap)
    y_centers = _axis_centers(y_coordinates, height_by_row, config.node_gap)

    physical: list[PhysicalPlacement] = []
    ported_node_by_key = {
        item.key: item
        for item in graph.station_nodes + graph.atomic_nodes
        if item.ports
    }
    for abstract in sorted(candidate.placements, key=lambda item: item.node_key):
        node = node_by_key[abstract.node_key]
        center_x = x_centers[abstract.grid_x]
        center_y = y_centers[abstract.grid_y]
        bounds = (
            center_x - node.width / 2.0,
            center_y - node.height / 2.0,
            center_x + node.width / 2.0,
            center_y + node.height / 2.0,
        )
        ported_node = ported_node_by_key.get(node.key)
        port_points = (
            tuple(
                (port.key, (bounds[0] + port.local_point[0], bounds[1] + port.local_point[1]))
                for port in ported_node.ports
            )
            if ported_node is not None
            else ()
        )
        physical.append(PhysicalPlacement(node.key, bounds, port_points))

    for index, first in enumerate(physical):
        for second in physical[index + 1 :]:
            if _overlap(first.bounds, second.bounds, config.clearance):
                raise MacroLayoutFailure(
                    MacroIssue(
                        MacroIssueCode.MACRO_PHYSICALIZATION_FAILED,
                        f"{first.node_key}:{second.node_key}",
                        "real-size macro rectangles overlap or violate clearance",
                    )
                )
    min_x = min(item.bounds[0] for item in physical)
    min_y = min(item.bounds[1] for item in physical)
    max_x = max(item.bounds[2] for item in physical)
    max_y = max(item.bounds[3] for item in physical)
    pad_x = max(config.clearance, (max_x - min_x) * config.canvas_padding_ratio)
    pad_y = max(config.clearance, (max_y - min_y) * config.canvas_padding_ratio)
    return PhysicalLayoutCandidate(
        candidate.key,
        candidate.mode,
        tuple(physical),
        (min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y),
    )
