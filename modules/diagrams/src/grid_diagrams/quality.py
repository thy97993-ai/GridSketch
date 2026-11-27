"""Machine-readable geometry checks for rendered single-line SVG output."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import Iterable


_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_TRANSLATE_RE = re.compile(
    r"translate\(\s*([-+\d.eE]+)(?:[ ,]+([-+\d.eE]+))?\s*\)"
)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _classes(element: ET.Element) -> frozenset[str]:
    return frozenset(element.attrib.get("class", "").split())


def _path_points(path_data: str) -> tuple[tuple[float, float], ...]:
    numbers = tuple(float(value) for value in _NUMBER_RE.findall(path_data))
    if len(numbers) % 2:
        return ()
    return tuple(zip(numbers[0::2], numbers[1::2]))


def _node_position(element: ET.Element) -> tuple[float, float] | None:
    match = _TRANSLATE_RE.fullmatch(element.attrib.get("transform", "").strip())
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2) or 0.0)


def _node_visual_box(
    element: ET.Element,
    position: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Return the rendered glyph envelope, with a legacy-safe fallback."""

    try:
        relative = tuple(
            float(value)
            for value in element.attrib.get("data-glyph-envelope", "").split(",")
        )
    except ValueError:
        relative = ()
    if len(relative) != 4:
        relative = (-18.0, -18.0, 18.0, 18.0)
    return (
        position[0] + relative[0],
        position[1] + relative[1],
        position[0] + relative[2],
        position[1] + relative[3],
    )


def _box_inside(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> bool:
    return (
        outer[0] - 1e-6 <= inner[0]
        and outer[1] - 1e-6 <= inner[1]
        and inner[2] <= outer[2] + 1e-6
        and inner[3] <= outer[3] + 1e-6
    )


def _inside(
    point: tuple[float, float],
    box: tuple[float, float, float, float],
    *,
    inset: float = 0.0,
) -> bool:
    return (
        box[0] + inset <= point[0] <= box[2] - inset
        and box[1] + inset <= point[1] <= box[3] - inset
    )


def _boxes_separated(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    *,
    gap: float,
) -> bool:
    return (
        first[2] + gap <= second[0]
        or second[2] + gap <= first[0]
        or first[3] + gap <= second[1]
        or second[3] + gap <= first[1]
    )


def _first_route_points(element: ET.Element) -> tuple[tuple[float, float], ...]:
    for child in element:
        local_name = _local_name(child.tag)
        if local_name == "path" and "edge-crossing-gap" not in _classes(child):
            return _path_points(child.attrib.get("d", ""))
        if local_name == "polyline":
            return _path_points(child.attrib.get("points", ""))
    return ()


def _count_non_orthogonal_segments(
    points: Iterable[tuple[float, float]],
    *,
    tolerance: float = 1e-6,
) -> int:
    stable = tuple(points)
    return sum(
        1
        for first, second in zip(stable, stable[1:])
        if abs(first[0] - second[0]) > tolerance
        and abs(first[1] - second[1]) > tolerance
    )


def audit_single_line_svg(svg_text: str) -> dict[str, object]:
    """Audit the hard visual invariants encoded by the production renderer.

    The check intentionally uses only output SVG attributes and geometry.  It
    can therefore be rerun independently of the Python object graph and is
    included in every generation summary.
    """

    root = ET.fromstring(svg_text)
    metadata_payload: dict[str, object] = {}
    metadata_element = next(
        (element for element in root if _local_name(element.tag) == "metadata"),
        None,
    )
    if metadata_element is not None and metadata_element.text:
        try:
            parsed_metadata = json.loads(metadata_element.text)
        except (TypeError, ValueError):
            parsed_metadata = {}
        if isinstance(parsed_metadata, dict):
            metadata_payload = parsed_metadata
    rooms: dict[str, tuple[float, float, float, float]] = {}
    nodes: dict[
        str,
        tuple[
            tuple[float, float],
            str,
            tuple[float, float, float, float],
        ],
    ] = {}
    edges: list[ET.Element] = []
    label_overlap_count = 0

    for element in root.iter():
        classes = _classes(element)
        if "room-container" in classes:
            room_id = element.attrib.get("data-room-id", "")
            rect = next(
                (
                    child
                    for child in element
                    if _local_name(child.tag) == "rect"
                ),
                None,
            )
            if room_id and rect is not None:
                x = float(rect.attrib["x"])
                y = float(rect.attrib["y"])
                width = float(rect.attrib["width"])
                height = float(rect.attrib["height"])
                rooms[room_id] = (x, y, x + width, y + height)
        if "node" in classes and element.attrib.get("data-node-key"):
            position = _node_position(element)
            if position is not None:
                nodes[element.attrib["data-node-key"]] = (
                    position,
                    element.attrib.get("data-visual-room-id", ""),
                    _node_visual_box(element, position),
                )
        if "edge" in classes and element.attrib.get("data-edge-id"):
            edges.append(element)
        if "node-label" in classes or "room-label" in classes:
            try:
                label_overlap_count += int(element.attrib.get("data-line-overlaps", "0"))
            except ValueError:
                label_overlap_count += 1

    room_items = tuple(sorted(rooms.items()))
    room_gap_violation_count = sum(
        1
        for index, (_, first) in enumerate(room_items)
        for _, second in room_items[index + 1 :]
        if not _boxes_separated(first, second, gap=24.0)
    )

    inside_symbol_violation_count = 0
    outside_symbol_frame_clearance_violation_count = 0
    for position, room_id, node_box in nodes.values():
        if room_id:
            room = rooms.get(room_id)
            if room is None or not _box_inside(node_box, room):
                inside_symbol_violation_count += 1
            continue
        if any(
            not _boxes_separated(node_box, room, gap=12.0)
            for room in rooms.values()
        ):
            outside_symbol_frame_clearance_violation_count += 1

    missing_route_count = 0
    non_orthogonal_segment_count = 0
    internal_edge_count = 0
    internal_route_violation_count = 0
    for edge in edges:
        points = _first_route_points(edge)
        if len(points) < 2:
            missing_route_count += 1
            continue
        non_orthogonal_segment_count += _count_non_orthogonal_segments(points)
        source = nodes.get(edge.attrib.get("data-source-node", ""))
        target = nodes.get(edge.attrib.get("data-target-node", ""))
        if source is None or target is None:
            continue
        source_room = source[1]
        if not source_room or source_room != target[1]:
            continue
        internal_edge_count += 1
        room = rooms.get(source_room)
        if room is None or any(not _inside(point, room) for point in points):
            internal_route_violation_count += 1

    violations = {
        "inside_symbol_violation_count": inside_symbol_violation_count,
        "outside_symbol_frame_clearance_violation_count": (
            outside_symbol_frame_clearance_violation_count
        ),
        "room_gap_violation_count": room_gap_violation_count,
        "internal_route_violation_count": internal_route_violation_count,
        "non_orthogonal_segment_count": non_orthogonal_segment_count,
        "missing_route_count": missing_route_count,
    }
    render_complete = metadata_payload.get("render_completeness", "complete") == "complete"
    route_complete = metadata_payload.get("route_status", "complete") == "complete"
    return {
        "passed": bool(
            not any(violations.values()) and render_complete and route_complete
        ),
        "routing_algorithm": metadata_payload.get("routing_algorithm", "unknown"),
        "route_status": metadata_payload.get("route_status", "unknown"),
        "render_completeness": metadata_payload.get(
            "render_completeness", "unknown"
        ),
        "room_count": len(rooms),
        "display_node_count": len(nodes),
        "display_edge_count": len(edges),
        "internal_edge_count": internal_edge_count,
        "label_line_overlap_count": label_overlap_count,
        **violations,
    }


__all__ = ["audit_single_line_svg"]
