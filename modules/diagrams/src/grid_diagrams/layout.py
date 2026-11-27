"""Deterministic, explicitly non-geographical diagram layout.

The layout is intentionally small and dependency-free.  It layers each
connected component by breadth-first distance from deterministic roots and
orders nodes by their stable IDs.  Consequently the same topology always
produces the same coordinates, while no coordinate is presented as a field
location or a geographic claim.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import heapq
from math import ceil, cos, hypot, pi, sin
from statistics import median
from types import MappingProxyType
from typing import Iterable, Mapping


@dataclass(frozen=True, order=True)
class Point:
    x: float
    y: float


RoomBox = tuple[float, float, float, float]
STATION_SINGLE_BAY_PITCH = 40.0


def _coerce_geometry_point(value: object) -> Point:
    if isinstance(value, Point):
        return value
    if isinstance(value, Mapping):
        return Point(float(value["x"]), float(value["y"]))
    try:
        x, y = value  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError("geometry point must contain x and y") from None
    return Point(float(x), float(y))


def _coerce_room_box(value: object) -> RoomBox:
    if isinstance(value, Mapping):
        values = tuple(value.get(key) for key in ("min_x", "min_y", "max_x", "max_y"))
    else:
        try:
            values = tuple(value)  # type: ignore[arg-type]
        except TypeError:
            raise ValueError("room box must contain four coordinates") from None
    if len(values) != 4:
        raise ValueError("room box must contain four coordinates")
    box = tuple(float(item) for item in values)
    if box[0] > box[2] or box[1] > box[3]:
        raise ValueError("room box minimum must not exceed its maximum")
    return box  # type: ignore[return-value]


def _normalise_boundary_side(value: object) -> str:
    side = str(value or "").strip().casefold()
    aliases = {
        "l": "left", "west": "left",
        "r": "right", "east": "right",
        "t": "top", "north": "top", "up": "top",
        "b": "bottom", "south": "bottom", "down": "bottom",
    }
    side = aliases.get(side, side)
    if side not in {"left", "right", "top", "bottom"}:
        raise ValueError("boundary port side must be left, right, top, or bottom")
    return side


@dataclass(frozen=True)
class BoundaryPortAnchor:
    """Inner, frame, and outer routing points for one room boundary port."""

    port_id: str
    room_id: str
    inner_point: Point
    frame_point: Point
    outer_point: Point
    side: str
    display_edge_id: str | None = None
    internal_node_id: str | None = None
    preview_kind: str = "line_end"

    def __post_init__(self) -> None:
        object.__setattr__(self, "port_id", str(self.port_id))
        object.__setattr__(self, "room_id", str(self.room_id))
        for name in ("inner_point", "frame_point", "outer_point"):
            object.__setattr__(self, name, _coerce_geometry_point(getattr(self, name)))
        object.__setattr__(self, "side", _normalise_boundary_side(self.side))
        if self.display_edge_id is not None:
            object.__setattr__(self, "display_edge_id", str(self.display_edge_id))
        if self.internal_node_id is not None:
            object.__setattr__(self, "internal_node_id", str(self.internal_node_id))
        preview_kind = str(self.preview_kind or "line_end")
        if preview_kind not in {"line_end", "direct_bus_continuation"}:
            raise ValueError(
                "boundary port preview_kind must be line_end or direct_bus_continuation"
            )
        object.__setattr__(self, "preview_kind", preview_kind)

    def to_metadata(self) -> dict[str, object]:
        point = lambda item: {"x": item.x, "y": item.y}
        return {
            "port_id": self.port_id,
            "room_id": self.room_id,
            "display_edge_id": self.display_edge_id,
            "internal_node_id": self.internal_node_id,
            "inner_point": point(self.inner_point),
            "frame_point": point(self.frame_point),
            "outer_point": point(self.outer_point),
            "side": self.side,
            "preview_kind": self.preview_kind,
        }


@dataclass(frozen=True)
class RoomFrame:
    """A room frame and its hard routing interior/port anchors."""

    room_id: str
    box: RoomBox
    interior: RoomBox | None = None
    port_anchors: tuple[BoundaryPortAnchor, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "room_id", str(self.room_id))
        box = _coerce_room_box(self.box)
        interior = box if self.interior is None else _coerce_room_box(self.interior)
        object.__setattr__(self, "box", box)
        object.__setattr__(self, "interior", interior)
        anchors = (
            (self.port_anchors,)
            if isinstance(self.port_anchors, BoundaryPortAnchor)
            else tuple(self.port_anchors)
        )
        object.__setattr__(self, "port_anchors", tuple(anchors))

    @property
    def bounds(self) -> RoomBox:
        return self.box

    def to_metadata(self) -> dict[str, object]:
        box = lambda item: {
            "min_x": item[0], "min_y": item[1],
            "max_x": item[2], "max_y": item[3],
        }
        return {
            "room_id": self.room_id,
            "box": box(self.box),
            "interior": box(self.interior),
            "port_anchors": [anchor.to_metadata() for anchor in self.port_anchors],
        }


def make_boundary_port_anchor(
    room_box: RoomBox | Mapping[str, object],
    port_x: float | None = None,
    *,
    side: str = "right",
    order: int = 0,
    port_count: int | None = None,
    port_id: str = "",
    room_id: str = "",
    display_edge_id: str | None = None,
    internal_node_id: str | None = None,
    preview_kind: str = "line_end",
    inner_gap: float = 24.0,
    outer_gap: float = 24.0,
) -> BoundaryPortAnchor:
    """Build a boundary anchor from a box, along-edge coordinate, and side."""

    if inner_gap < 0.0 or outer_gap < 0.0:
        raise ValueError("anchor gaps must not be negative")
    box = _coerce_room_box(room_box)
    side = _normalise_boundary_side(side)
    span_min, span_max = (
        (box[1], box[3]) if side in {"left", "right"} else (box[0], box[2])
    )
    if port_x is None:
        count = max(0, int(port_count or 0))
        fraction = (max(0, int(order)) + 1.0) / (count + 1.0) if count else 0.5
        port_x = span_min + fraction * (span_max - span_min)
    coordinate = min(span_max, max(span_min, float(port_x)))
    min_x, min_y, max_x, max_y = box
    if side == "left":
        inner, frame, outer = (
            Point(min_x + inner_gap, coordinate),
            Point(min_x, coordinate),
            Point(min_x - outer_gap, coordinate),
        )
    elif side == "right":
        inner, frame, outer = (
            Point(max_x - inner_gap, coordinate),
            Point(max_x, coordinate),
            Point(max_x + outer_gap, coordinate),
        )
    elif side == "top":
        inner, frame, outer = (
            Point(coordinate, min_y + inner_gap),
            Point(coordinate, min_y),
            Point(coordinate, min_y - outer_gap),
        )
    else:
        inner, frame, outer = (
            Point(coordinate, max_y - inner_gap),
            Point(coordinate, max_y),
            Point(coordinate, max_y + outer_gap),
        )
    return BoundaryPortAnchor(
        port_id=port_id,
        room_id=room_id,
        inner_point=inner,
        frame_point=frame,
        outer_point=outer,
        side=side,
        display_edge_id=display_edge_id,
        internal_node_id=internal_node_id,
        preview_kind=preview_kind,
    )


boundary_port_anchor_from_box = make_boundary_port_anchor
build_boundary_port_anchor = make_boundary_port_anchor


def boundary_port_endpoint_key(port: object) -> tuple[str, ...]:
    """Resolve one room endpoint from direct fields or its incidence evidence."""

    port_id = str(getattr(port, "port_id", ""))
    room_id = str(getattr(port, "room_id", ""))
    internal_node_id = str(getattr(port, "internal_node_id", ""))
    connectivity_node_key = str(
        getattr(port, "connectivity_node_key", "") or ""
    ).strip()
    if internal_node_id and connectivity_node_key:
        return ("room", room_id, internal_node_id, connectivity_node_key)

    internal_terminals: set[str] = set()
    connectivity_by_terminal: dict[str, set[str]] = defaultdict(set)
    for raw_evidence_id in getattr(port, "evidence_edge_ids", ()):
        parts = str(raw_evidence_id).split("|")
        if len(parts) != 3:
            continue
        evidence_kind, source_id, target_id = parts
        if evidence_kind in {
            "incidence:equipment_terminal",
            "incidence:line_end_terminal",
        }:
            if source_id == internal_node_id and ":terminal:" in target_id:
                internal_terminals.add(target_id)
            elif target_id == internal_node_id and ":terminal:" in source_id:
                internal_terminals.add(source_id)
        elif evidence_kind == "incidence:terminal_connectivity_node":
            if ":terminal:" in source_id and ":connectivity_node:" in target_id:
                connectivity_by_terminal[source_id].add(target_id)
            elif ":terminal:" in target_id and ":connectivity_node:" in source_id:
                connectivity_by_terminal[target_id].add(source_id)
    if len(internal_terminals) == 1:
        terminal_id = next(iter(internal_terminals))
        connectivity_keys = connectivity_by_terminal.get(terminal_id, set())
        if len(connectivity_keys) == 1:
            return (
                "room",
                room_id,
                internal_node_id,
                next(iter(connectivity_keys)),
            )
    return ("port", port_id)


def _allocate_boundary_port_coordinates(
    requests: Iterable[tuple[str, tuple[str, ...], float | None]],
    *,
    span_min: float,
    span_max: float,
    minimum_gap: float,
) -> dict[str, float]:
    """Spread distinct endpoint groups while keeping proven peers coincident.

    The isotonic projection moves a colliding block around its original centre
    instead of pushing every later endpoint in one direction.  One endpoint
    group may contain multiple display ports, all of which receive the same
    coordinate by construction.
    """

    stable_requests = tuple(requests)
    if not stable_requests:
        return {}
    if span_min > span_max:
        raise ValueError("boundary port coordinate span is invalid")
    grouped: dict[tuple[str, ...], list[tuple[str, float | None]]] = defaultdict(list)
    for port_id, endpoint_identity, requested in stable_requests:
        grouped[endpoint_identity].append((port_id, requested))

    ordered_groups: list[tuple[tuple[str, ...], float]] = []
    stable_identities = tuple(sorted(grouped))
    for fallback_index, endpoint_identity in enumerate(stable_identities):
        requested_values = tuple(
            float(value)
            for _, value in grouped[endpoint_identity]
            if value is not None
        )
        requested = (
            float(median(requested_values))
            if requested_values
            else span_min
            + (fallback_index + 1.0)
            / (len(stable_identities) + 1.0)
            * (span_max - span_min)
        )
        ordered_groups.append((endpoint_identity, requested))
    ordered_groups.sort(key=lambda item: (item[1], item[0]))

    gap = max(0.0, float(minimum_gap))
    transformed = [
        requested - index * gap
        for index, (_, requested) in enumerate(ordered_groups)
    ]
    blocks: list[list[float | int]] = []
    for index, value in enumerate(transformed):
        blocks.append([index, index, value, 1])
        while len(blocks) >= 2:
            left = blocks[-2]
            right = blocks[-1]
            if float(left[2]) / int(left[3]) <= float(right[2]) / int(right[3]):
                break
            blocks[-2:] = [[
                int(left[0]),
                int(right[1]),
                float(left[2]) + float(right[2]),
                int(left[3]) + int(right[3]),
            ]]
    projected = [0.0] * len(ordered_groups)
    transformed_min = span_min
    transformed_max = span_max - (len(ordered_groups) - 1) * gap
    if transformed_max < transformed_min - 1e-9:
        raise ValueError("boundary port coordinate span cannot provide the minimum gap")
    for start, end, total, count in blocks:
        value = min(
            max(float(total) / int(count), transformed_min),
            transformed_max,
        )
        for index in range(int(start), int(end) + 1):
            projected[index] = value + index * gap

    allocated: dict[str, float] = {}
    for (endpoint_identity, _), coordinate in zip(ordered_groups, projected):
        for port_id, _ in grouped[endpoint_identity]:
            allocated[port_id] = coordinate
    return allocated


def attach_room_route_geometry(
    layout: "LayoutResult",
    room_groups: Iterable[object],
    node_groups: Mapping[str, str],
    *,
    frame_padding: float = 72.0,
    frame_padding_top: float | None = None,
    frame_padding_bottom: float | None = None,
    port_inner_gap: float = 24.0,
    port_outer_gap: float = 24.0,
    port_corner_clearance: float = 28.0,
    node_footprints: Mapping[str, object] | None = None,
    bus_overhang_pitch_ratio: float = 0.5,
    single_bay_pitch: float = STATION_SINGLE_BAY_PITCH,
    default_port_side: str = "bottom",
    port_sides: Mapping[str, str] | None = None,
) -> "LayoutResult":
    """Attach the canonical room frames consumed by routing and SVG output.

    Room membership and authorized ports come from topology-derived room
    groups.  Coordinates come from the final layout after every separation
    pass, so the renderer never needs to reconstruct a second room box.
    """

    top_padding = frame_padding if frame_padding_top is None else frame_padding_top
    bottom_padding = frame_padding if frame_padding_bottom is None else frame_padding_bottom
    if min(frame_padding, top_padding, bottom_padding, port_inner_gap, port_outer_gap) < 0.0:
        raise ValueError("room frame padding and port gaps must not be negative")
    if port_corner_clearance <= 0.0:
        raise ValueError("room port corner clearance must be positive")
    stable_groups = tuple(
        sorted(room_groups, key=lambda group: str(getattr(group, "room_id", "")))
    )
    frames: dict[str, RoomFrame] = {}
    for group in stable_groups:
        room_id = str(getattr(group, "room_id", "")).strip()
        if not room_id:
            continue
        member_ids = tuple(
            sorted(
                str(getattr(member, "node_id", ""))
                for member in getattr(group, "members", ())
                if str(getattr(member, "node_id", "")) in layout.positions
            )
        )
        points = tuple(layout.positions[node_id] for node_id in member_ids)
        if not points:
            continue
        def member_route_box(node_id: str) -> RoomBox:
            center = layout.positions[node_id]
            width, height = _layout_footprint(node_id, node_footprints)
            offsets = [
                (-width / 2.0, -height / 2.0),
                (width / 2.0, height / 2.0),
            ]
            for port_side in ("left", "right", "top", "bottom"):
                visual_port = _layout_visual_port(
                    node_id,
                    port_side,
                    node_footprints,
                )
                if visual_port is not None:
                    offsets.append(visual_port)
            return (
                center.x + min(point[0] for point in offsets),
                center.y + min(point[1] for point in offsets),
                center.x + max(point[0] for point in offsets),
                center.y + max(point[1] for point in offsets),
            )

        member_boxes = tuple(member_route_box(node_id) for node_id in member_ids)
        content_min_x = min(item[0] for item in member_boxes)
        content_min_y = min(item[1] for item in member_boxes)
        content_max_x = max(item[2] for item in member_boxes)
        content_max_y = max(item[3] for item in member_boxes)
        local_layout = layout.room_local_layouts.get(room_id)
        rail_min_x: float | None = None
        rail_max_x: float | None = None
        bus_top_y: float | None = None
        if local_layout is not None:
            origin = local_layout.origin
            bus_positions = local_layout.bus_positions
            bay_positions = local_layout.bay_positions
            for bus_id, bay_ids in local_layout.bay_order_by_bus.items():
                bus_point = bus_positions.get(bus_id)
                if bus_point is None:
                    continue
                absolute_bus_y = origin.y + bus_point.y
                bus_top_y = absolute_bus_y if bus_top_y is None else min(bus_top_y, absolute_bus_y)
                bay_xs = sorted(
                    origin.x + bay_positions[bay_id].x
                    for bay_id in bay_ids
                    if bay_id in bay_positions
                )
                if not bay_xs:
                    continue
                gaps = tuple(
                    right - left
                    for left, right in zip(bay_xs, bay_xs[1:])
                    if right - left > 1e-6
                )
                pitch = float(median(gaps)) if gaps else float(single_bay_pitch)
                extension = max(0.0, float(bus_overhang_pitch_ratio)) * pitch
                current_min = bay_xs[0] - extension
                current_max = bay_xs[-1] + extension
                rail_min_x = current_min if rail_min_x is None else min(rail_min_x, current_min)
                rail_max_x = current_max if rail_max_x is None else max(rail_max_x, current_max)
        box = (
            min(content_min_x, rail_min_x if rail_min_x is not None else content_min_x) - frame_padding,
            (bus_top_y if bus_top_y is not None else content_min_y) - top_padding,
            max(content_max_x, rail_max_x if rail_max_x is not None else content_max_x) + frame_padding,
            content_max_y + bottom_padding,
        )
        side = _normalise_boundary_side(
            (port_sides or {}).get(room_id, default_port_side)
        )
        ports = tuple(
            sorted(
                getattr(group, "boundary_ports", ()),
                key=lambda port: str(getattr(port, "port_id", "")),
            )
        )
        direct_port_sides: dict[str, str] = {}
        if local_layout is not None:
            for bus_group in getattr(group, "bus_groups", ()):
                bus_id = str(getattr(bus_group, "bus_group_id", ""))
                bus_point = local_layout.bus_positions.get(bus_id)
                if bus_point is None:
                    continue
                absolute_bus_y = local_layout.origin.y + bus_point.y
                bus_side = (
                    "top"
                    if abs(absolute_bus_y - box[1])
                    <= abs(box[3] - absolute_bus_y)
                    else "bottom"
                )
                for port in getattr(bus_group, "direct_boundary_ports", ()):
                    port_id = str(getattr(port, "port_id", ""))
                    if port_id:
                        direct_port_sides[port_id] = bus_side
        port_records: list[tuple[object, str, str, bool, str, float | None]] = []
        for index, port in enumerate(ports):
            port_id = str(getattr(port, "port_id", ""))
            internal_node_id = str(getattr(port, "internal_node_id", ""))
            is_direct_bus_port = port_id in direct_port_sides
            port_side = direct_port_sides.get(port_id, side)
            along_edge: float | None = None
            internal_position = layout.positions.get(internal_node_id)
            if is_direct_bus_port and internal_position is not None:
                along_edge = (
                    internal_position.y
                    if port_side in {"left", "right"}
                    else internal_position.x
                )
            elif local_layout is not None:
                local_point = local_layout.port_positions.get(port_id)
                if local_point is not None:
                    along_edge = (
                        local_layout.origin.y + local_point.y
                        if port_side in {"left", "right"}
                        else local_layout.origin.x + local_point.x
                    )
            if along_edge is None and internal_node_id in layout.positions:
                point = layout.positions[internal_node_id]
                along_edge = (
                    point.y if port_side in {"left", "right"} else point.x
                )
            port_records.append((
                port,
                port_id,
                internal_node_id,
                is_direct_bus_port,
                port_side,
                along_edge,
            ))

        boundary_port_gap = max(
            1.0,
            2.0 * float(port_outer_gap),
            float(single_bay_pitch),
        )
        endpoint_counts_by_side: dict[str, int] = {}
        for port_side in {record[4] for record in port_records}:
            endpoint_counts_by_side[port_side] = len({
                boundary_port_endpoint_key(record[0])
                for record in port_records
                if record[4] == port_side
            })
        required_width = max(
            (
                max(0, endpoint_counts_by_side.get(port_side, 0) - 1)
                * boundary_port_gap
                + 2.0 * port_corner_clearance
                for port_side in ("top", "bottom")
                if endpoint_counts_by_side.get(port_side, 0)
            ),
            default=0.0,
        )
        required_height = max(
            (
                max(0, endpoint_counts_by_side.get(port_side, 0) - 1)
                * boundary_port_gap
                + 2.0 * port_corner_clearance
                for port_side in ("left", "right")
                if endpoint_counts_by_side.get(port_side, 0)
            ),
            default=0.0,
        )
        width_shortfall = max(0.0, required_width - (box[2] - box[0]))
        height_shortfall = max(0.0, required_height - (box[3] - box[1]))
        if width_shortfall or height_shortfall:
            box = (
                box[0] - width_shortfall / 2.0,
                box[1] - height_shortfall / 2.0,
                box[2] + width_shortfall / 2.0,
                box[3] + height_shortfall / 2.0,
            )

        allocated_coordinates: dict[str, float] = {}
        for port_side in sorted({record[4] for record in port_records}):
            span_min, span_max = (
                (box[1], box[3])
                if port_side in {"left", "right"}
                else (box[0], box[2])
            )
            allocated_coordinates.update(_allocate_boundary_port_coordinates(
                (
                    (
                        record[1],
                        boundary_port_endpoint_key(record[0]),
                        record[5],
                    )
                    for record in port_records
                    if record[4] == port_side
                ),
                # A corner is on two sides: an orthogonal lead to it can run
                # along the neighbouring wall instead of crossing one port.
                span_min=span_min + port_corner_clearance,
                span_max=span_max - port_corner_clearance,
                minimum_gap=boundary_port_gap,
            ))

        anchors: list[BoundaryPortAnchor] = []
        for index, (
            port,
            port_id,
            internal_node_id,
            is_direct_bus_port,
            port_side,
            along_edge,
        ) in enumerate(port_records):
            internal_position = layout.positions.get(internal_node_id)
            anchor = make_boundary_port_anchor(
                box,
                allocated_coordinates.get(port_id, along_edge),
                side=port_side,
                order=index,
                port_count=len(ports),
                port_id=port_id,
                room_id=room_id,
                display_edge_id=str(getattr(port, "display_edge_id", "")) or None,
                internal_node_id=internal_node_id or None,
                preview_kind=(
                    "direct_bus_continuation"
                    if is_direct_bus_port
                    else "line_end"
                ),
                inner_gap=port_inner_gap,
                outer_gap=port_outer_gap,
            )
            visual_port = _layout_visual_port(
                internal_node_id,
                port_side,
                node_footprints,
            )
            if visual_port is not None and internal_position is not None:
                anchor = BoundaryPortAnchor(
                    port_id=anchor.port_id,
                    room_id=anchor.room_id,
                    display_edge_id=anchor.display_edge_id,
                    internal_node_id=anchor.internal_node_id,
                    inner_point=Point(
                        internal_position.x + visual_port[0],
                        internal_position.y + visual_port[1],
                    ),
                    frame_point=anchor.frame_point,
                    outer_point=anchor.outer_point,
                    side=anchor.side,
                    preview_kind=anchor.preview_kind,
                )
            elif is_direct_bus_port and internal_position is not None:
                # A compact one-device room can be shallower than the configured
                # inner stub.  The direct-bus endpoint is the actual internal
                # device position, which is already enclosed by the room frame;
                # using an oversized synthetic stub would start outside the room
                # and create two unintended boundary crossings.
                anchor = BoundaryPortAnchor(
                    port_id=anchor.port_id,
                    room_id=anchor.room_id,
                    display_edge_id=anchor.display_edge_id,
                    internal_node_id=anchor.internal_node_id,
                    inner_point=internal_position,
                    frame_point=anchor.frame_point,
                    outer_point=anchor.outer_point,
                    side=anchor.side,
                    preview_kind=anchor.preview_kind,
                )
            anchors.append(anchor)
        frames[room_id] = RoomFrame(
            room_id=room_id,
            box=box,
            interior=box,
            port_anchors=tuple(anchors),
        )
    return LayoutResult(
        kind=layout.kind,
        positions=layout.positions,
        layers=layout.layers,
        width=layout.width,
        height=layout.height,
        metadata={**layout.metadata, "station_bus_geometry": {
            "single_bay_pitch": float(single_bay_pitch),
            "overhang_pitch_ratio": float(bus_overhang_pitch_ratio),
        }},
        room_local_layouts=layout.room_local_layouts,
        room_frames=frames,
    )


def _translate_room_frame(frame: RoomFrame, dx: float, dy: float) -> RoomFrame:
    translate = lambda point: Point(point.x + dx, point.y + dy)
    return RoomFrame(
        room_id=frame.room_id,
        box=(frame.box[0] + dx, frame.box[1] + dy, frame.box[2] + dx, frame.box[3] + dy),
        interior=(
            frame.interior[0] + dx, frame.interior[1] + dy,
            frame.interior[2] + dx, frame.interior[3] + dy,
        ),
        port_anchors=tuple(
            BoundaryPortAnchor(
                port_id=anchor.port_id,
                room_id=anchor.room_id,
                inner_point=translate(anchor.inner_point),
                frame_point=translate(anchor.frame_point),
                outer_point=translate(anchor.outer_point),
                side=anchor.side,
                display_edge_id=anchor.display_edge_id,
                internal_node_id=anchor.internal_node_id,
                preview_kind=anchor.preview_kind,
                )
            for anchor in frame.port_anchors
        ),
    )


def _translate_room_frames(
    room_frames: Mapping[str, RoomFrame],
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    offsets: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, RoomFrame]:
    result: dict[str, RoomFrame] = {}
    for key, frame in room_frames.items():
        if not isinstance(frame, RoomFrame):
            continue
        room_id = frame.room_id
        offset = (offsets or {}).get(room_id, (0.0, 0.0))
        offset = (offsets or {}).get(str(key), offset)
        result[str(key)] = _translate_room_frame(
            frame,
            dx + float(offset[0]),
            dy + float(offset[1]),
        )
    return result


@dataclass(frozen=True)
class LayoutResult:
    kind: str
    positions: Mapping[str, Point]
    layers: tuple[tuple[str, ...], ...]
    width: float
    height: float
    metadata: Mapping[str, object] = field(default_factory=dict)
    room_local_layouts: Mapping[str, "RoomLocalLayout"] = field(default_factory=dict)
    room_frames: Mapping[str, RoomFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", MappingProxyType(dict(self.positions)))
        object.__setattr__(
            self,
            "layers",
            tuple(tuple(layer) for layer in self.layers),
        )
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )
        object.__setattr__(
            self,
            "room_local_layouts",
            MappingProxyType(dict(self.room_local_layouts)),
        )
        object.__setattr__(
            self,
            "room_frames",
            MappingProxyType(dict(self.room_frames)),
        )


@dataclass(frozen=True)
class RoomLocalLayout:
    """Auditable local geometry for one topology-derived room hierarchy.

    Coordinates in this object are local to ``origin``; the enclosing
    ``LayoutResult.positions`` contains the translated display coordinates.
    The order/mapping fields are copied from ``BusBayLayoutPlan`` so a SVG
    reviewer can trace every column, chain member, and boundary port back to
    the stable topology partition without re-running layout heuristics.
    """

    room_id: str
    rule_id: str
    grammar_id: str
    origin: Point
    positions: Mapping[str, Point]
    bus_positions: Mapping[str, Point] = field(default_factory=dict)
    bus_member_ids_by_bus: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    bay_positions: Mapping[str, Point] = field(default_factory=dict)
    port_positions: Mapping[str, Point] = field(default_factory=dict)
    unassigned_positions: Mapping[str, Point] = field(default_factory=dict)
    unassigned_member_positions: Mapping[str, Point] = field(default_factory=dict)
    unassigned_port_positions: Mapping[str, Point] = field(default_factory=dict)
    bay_order_by_bus: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    member_order_by_bay: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    port_order: tuple[str, ...] = ()
    port_bay_map: Mapping[str, str | None] = field(default_factory=dict)
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    fallback_records: tuple[Mapping[str, object], ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "positions",
            "bus_positions",
            "bus_member_ids_by_bus",
            "bay_positions",
            "port_positions",
            "unassigned_positions",
            "unassigned_member_positions",
            "unassigned_port_positions",
            "bay_order_by_bus",
            "member_order_by_bay",
            "port_bay_map",
            "metadata",
        ):
            value = getattr(self, name)
            if name in {
                "bus_member_ids_by_bus",
                "bay_order_by_bus",
                "member_order_by_bay",
            }:
                value = {
                    str(key): tuple(str(item) for item in items)
                    for key, items in value.items()
                }
            elif name == "port_bay_map":
                value = {
                    str(key): None if item is None else str(item)
                    for key, item in value.items()
                }
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        object.__setattr__(self, "port_order", tuple(str(item) for item in self.port_order))
        object.__setattr__(
            self,
            "fallback_records",
            tuple(dict(record) for record in self.fallback_records),
        )
        object.__setattr__(self, "bounds", tuple(float(item) for item in self.bounds))

    @property
    def member_positions(self) -> Mapping[str, Point]:
        """Compatibility alias for callers that name the node map explicitly."""

        return self.positions

    def to_metadata(self) -> dict[str, object]:
        point_map = lambda values: {
            key: {"x": point.x, "y": point.y}
            for key, point in sorted(values.items())
        }
        room_box = {
            "min_x": self.bounds[0],
            "min_y": self.bounds[1],
            "max_x": self.bounds[2],
            "max_y": self.bounds[3],
            "width": self.bounds[2] - self.bounds[0],
            "height": self.bounds[3] - self.bounds[1],
        }
        unassigned_points = tuple(self.unassigned_positions.values())
        unassigned_region = (
            {
                "min_x": min(point.x for point in unassigned_points),
                "min_y": min(point.y for point in unassigned_points),
                "max_x": max(point.x for point in unassigned_points),
                "max_y": max(point.y for point in unassigned_points),
            }
            if unassigned_points
            else None
        )
        return {
            "room_id": self.room_id,
            "rule_id": self.rule_id,
            "grammar_id": self.grammar_id,
            "origin": {"x": self.origin.x, "y": self.origin.y},
            "positions": point_map(self.positions),
            "node_local_positions": point_map(self.positions),
            "bus_positions": point_map(self.bus_positions),
            "busbar_positions": point_map(self.bus_positions),
            "bus_member_ids_by_bus": {
                key: list(value)
                for key, value in self.bus_member_ids_by_bus.items()
            },
            "bay_positions": point_map(self.bay_positions),
            "bay_column_positions": point_map(self.bay_positions),
            "port_positions": point_map(self.port_positions),
            "boundary_port_anchors": point_map(self.port_positions),
            "unassigned_positions": point_map(self.unassigned_positions),
            "unassigned_member_positions": point_map(self.unassigned_member_positions),
            "unassigned_port_positions": point_map(self.unassigned_port_positions),
            "bay_order_by_bus": {
                key: list(value) for key, value in self.bay_order_by_bus.items()
            },
            "member_order_by_bay": {
                key: list(value) for key, value in self.member_order_by_bay.items()
            },
            "port_order": list(self.port_order),
            "port_bay_map": dict(self.port_bay_map),
            "bounds": list(self.bounds),
            "room_box": room_box,
            "unassigned_region": unassigned_region,
            "fallback_records": [dict(record) for record in self.fallback_records],
            "metadata": dict(self.metadata),
        }


def _translated_room_local_layout(
    layout: RoomLocalLayout,
    dx: float,
    dy: float,
) -> RoomLocalLayout:
    """Translate only the macro origin; room-local coordinates stay stable."""

    return RoomLocalLayout(
        room_id=layout.room_id,
        rule_id=layout.rule_id,
        grammar_id=layout.grammar_id,
        origin=Point(layout.origin.x + dx, layout.origin.y + dy),
        positions=layout.positions,
        bus_positions=layout.bus_positions,
        bus_member_ids_by_bus=layout.bus_member_ids_by_bus,
        bay_positions=layout.bay_positions,
        port_positions=layout.port_positions,
        unassigned_positions=layout.unassigned_positions,
        unassigned_member_positions=layout.unassigned_member_positions,
        unassigned_port_positions=layout.unassigned_port_positions,
        bay_order_by_bus=layout.bay_order_by_bus,
        member_order_by_bay=layout.member_order_by_bay,
        port_order=layout.port_order,
        port_bay_map=layout.port_bay_map,
        bounds=layout.bounds,
        fallback_records=layout.fallback_records,
        metadata={
            **dict(layout.metadata),
            "macro_translation": {"x": dx, "y": dy},
        },
    )


def _normalise_edges(
    node_ids: tuple[str, ...],
    edges: Iterable[tuple[str, str]],
) -> dict[str, set[str]]:
    known = set(node_ids)
    adjacency = {node_id: set() for node_id in node_ids}
    for source, target in edges:
        if source not in known or target not in known or source == target:
            continue
        adjacency[source].add(target)
        adjacency[target].add(source)
    return adjacency


def _components(
    node_ids: tuple[str, ...], adjacency: Mapping[str, set[str]]
) -> tuple[tuple[str, ...], ...]:
    remaining = set(node_ids)
    components: list[tuple[str, ...]] = []
    while remaining:
        start = min(remaining)
        queue = deque([start])
        component: set[str] = set()
        remaining.remove(start)
        while queue:
            current = queue.popleft()
            component.add(current)
            for neighbor in sorted(adjacency[current]):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
        components.append(tuple(sorted(component)))
    return tuple(components)


def deterministic_topological(
    node_ids: Iterable[str],
    edges: Iterable[tuple[str, str]],
    *,
    roots: Iterable[str] = (),
    node_groups: Mapping[str, str] | None = None,
    x_gap: float = 180.0,
    y_gap: float = 92.0,
    margin_x: float = 90.0,
    margin_y: float = 100.0,
    component_gap: float = 120.0,
    max_rows_per_layer: int = 18,
    max_columns_per_band: int = 12,
    max_pack_width: float = 1800.0,
) -> LayoutResult:
    """Lay out a possibly cyclic graph deterministically.

    ``topological`` here means topology-derived rather than a directed-acyclic
    graph algorithm.  Cycles are retained; their nodes are assigned to the
    first stable breadth-first layer in which they are reached.
    """

    stable_nodes = tuple(sorted({str(node_id) for node_id in node_ids}))
    groups = dict(node_groups or {})
    if max_rows_per_layer < 1:
        raise ValueError("max_rows_per_layer must be at least 1")
    if max_columns_per_band < 2:
        raise ValueError("max_columns_per_band must be at least 2")
    if max_pack_width <= 2 * margin_x:
        raise ValueError("max_pack_width must exceed the horizontal margins")
    if not stable_nodes:
        return LayoutResult(
            kind="deterministic_topological",
            positions={},
            layers=(),
            width=2 * margin_x,
            height=2 * margin_y,
        )

    edge_pairs = tuple((str(source), str(target)) for source, target in edges)
    adjacency = _normalise_edges(stable_nodes, edge_pairs)
    preferred = tuple(dict.fromkeys(str(root) for root in roots))
    preferred_set = set(preferred)

    all_layers: list[tuple[str, ...]] = []
    component_layouts: list[tuple[dict[str, Point], float, float]] = []

    for component in _components(stable_nodes, adjacency):
        component_set = set(component)
        component_roots = tuple(root for root in preferred if root in component_set)
        if not component_roots:
            leaves = tuple(
                node_id for node_id in component if len(adjacency[node_id]) <= 1
            )
            component_roots = (leaves[0] if leaves else component[0],)

        distance: dict[str, int] = {}
        queue: deque[str] = deque()
        for root in component_roots:
            if root not in distance:
                distance[root] = 0
                queue.append(root)
        while queue:
            current = queue.popleft()
            for neighbor in sorted(adjacency[current]):
                if neighbor not in distance:
                    distance[neighbor] = distance[current] + 1
                    queue.append(neighbor)

        # Defensive fallback for malformed adjacency; every component member
        # must still receive a deterministic layer.
        next_distance = max(distance.values(), default=-1) + 1
        for node_id in component:
            if node_id not in distance:
                distance[node_id] = next_distance
                next_distance += 1

        by_layer: dict[int, list[str]] = defaultdict(list)
        for node_id in component:
            by_layer[distance[node_id]].append(node_id)

        ordered_layers: list[tuple[tuple[str, ...], int, int, int]] = []
        band = 0
        used_columns = 0
        band_widths: dict[int, int] = {}
        band_rows: dict[int, int] = {}
        previous_order: dict[str, int] = {}
        for layer_index in sorted(by_layer):
            if not previous_order:
                ordered = tuple(
                    sorted(
                        by_layer[layer_index],
                        key=lambda item: (
                            groups.get(item, ""),
                            item not in preferred_set,
                            -len(adjacency[item]),
                            item,
                        ),
                    )
                )
            else:
                def _barycenter(node_id: str) -> tuple[object, ...]:
                    neighbor_positions = [
                        previous_order[neighbor]
                        for neighbor in sorted(adjacency[node_id])
                        if neighbor in previous_order
                    ]
                    if not neighbor_positions:
                        return (
                            groups.get(node_id, ""),
                            float("inf"),
                            -len(adjacency[node_id]),
                            node_id,
                        )
                    return (
                        groups.get(node_id, ""),
                        sum(neighbor_positions) / len(neighbor_positions),
                        -len(adjacency[node_id]),
                        node_id,
                    )

                ordered = tuple(
                    sorted(by_layer[layer_index], key=_barycenter)
                )
            previous_order = {
                node_id: index for index, node_id in enumerate(ordered)
            }
            all_layers.append(ordered)
            layer_column_count = max(1, ceil(len(ordered) / max_rows_per_layer))
            if used_columns and (
                used_columns + layer_column_count > max_columns_per_band
            ):
                band += 1
                used_columns = 0
            ordered_layers.append(
                (ordered, band, used_columns, layer_column_count)
            )
            used_columns += layer_column_count
            band_widths[band] = max(band_widths.get(band, 0), used_columns)
            band_rows[band] = max(
                band_rows.get(band, 1),
                min(max_rows_per_layer, max(1, len(ordered))),
            )

        band_y: dict[int, float] = {}
        next_y = 0.0
        for band_index in sorted(band_widths):
            band_y[band_index] = next_y
            next_y += band_rows[band_index] * y_gap + component_gap

        component_positions: dict[str, Point] = {}
        for ordered, band_index, start_column, _ in ordered_layers:
            band_width = band_widths[band_index]
            for row_index, node_id in enumerate(ordered):
                column_offset = row_index // max_rows_per_layer
                wrapped_row = row_index % max_rows_per_layer
                raw_column = start_column + column_offset
                display_column = (
                    raw_column
                    if band_index % 2 == 0
                    else band_width - 1 - raw_column
                )
                component_positions[node_id] = Point(
                    display_column * x_gap,
                    band_y[band_index] + wrapped_row * y_gap,
                )
        component_width = max(x_gap, max(band_widths.values(), default=1) * x_gap)
        component_height = max(y_gap, next_y - component_gap)
        component_layouts.append(
            (component_positions, component_width, component_height)
        )

    # Pack disconnected components onto deterministic shelves.  This turns a
    # list of independent feeder-pair relations into a compact grid and keeps
    # fragmented real feeder drawings from becoming a single very tall page.
    positions: dict[str, Point] = {}
    usable_width = max_pack_width - 2 * margin_x
    shelf_x = 0.0
    shelf_y = 0.0
    shelf_height = 0.0
    for component_positions, component_width, component_height in component_layouts:
        if shelf_x and shelf_x + component_width > usable_width:
            shelf_x = 0.0
            shelf_y += shelf_height + component_gap
            shelf_height = 0.0
        for node_id, point in component_positions.items():
            positions[node_id] = Point(
                margin_x + shelf_x + point.x,
                margin_y + shelf_y + point.y,
            )
        shelf_x += component_width + component_gap
        shelf_height = max(shelf_height, component_height)

    width = max(
        2 * margin_x,
        max((point.x for point in positions.values()), default=margin_x) + margin_x,
    )
    height = max(
        2 * margin_y,
        max((point.y for point in positions.values()), default=margin_y)
        + margin_y,
    )
    return LayoutResult(
        kind="deterministic_topological",
        positions=positions,
        layers=tuple(all_layers),
        width=width,
        height=height,
    )


def _station_group_complexity(
    node_ids: tuple[str, ...],
    adjacency: Mapping[str, set[str]],
    node_groups: Mapping[str, str],
) -> tuple[
    dict[str, tuple[int, int, int]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    members: dict[str, set[str]] = defaultdict(set)
    for node_id in node_ids:
        group_id = node_groups.get(node_id)
        if group_id:
            members[group_id].add(node_id)

    neighbor_groups: dict[str, set[str]] = {
        group_id: set() for group_id in members
    }
    boundary_counts: dict[str, int] = {group_id: 0 for group_id in members}
    for group_id, group_members in members.items():
        boundary_starts: set[str] = set()
        for member in group_members:
            for neighbor in adjacency.get(member, ()):
                neighbor_group = node_groups.get(neighbor)
                if neighbor_group == group_id:
                    continue
                boundary_counts[group_id] += 1
                if neighbor_group:
                    neighbor_groups[group_id].add(neighbor_group)
                else:
                    boundary_starts.add(neighbor)

        # Each station exit is traced only until the first other station is
        # reached.  This avoids treating every station on one large feeder
        # component as directly connected to every other station.
        for start in sorted(boundary_starts):
            queue: deque[tuple[str, int]] = deque([(start, 0)])
            visited = {start}
            first_hit_distance: int | None = None
            while queue:
                current, distance = queue.popleft()
                if first_hit_distance is not None and distance > first_hit_distance:
                    break
                for neighbor in sorted(adjacency.get(current, ())):
                    neighbor_group = node_groups.get(neighbor)
                    if neighbor_group:
                        if neighbor_group != group_id:
                            neighbor_groups[group_id].add(neighbor_group)
                            first_hit_distance = distance + 1
                        continue
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, distance + 1))

    complexity = {
        group_id: (
            len(neighbor_groups[group_id]),
            boundary_counts[group_id],
            len(group_members),
        )
        for group_id, group_members in members.items()
    }
    return (
        complexity,
        {
            group_id: tuple(sorted(group_members))
            for group_id, group_members in members.items()
        },
        {
            group_id: tuple(sorted(neighbor_groups[group_id]))
            for group_id in members
        },
    )


def _nearest_group_hosts(
    node_ids: tuple[str, ...],
    adjacency: Mapping[str, set[str]],
    node_groups: Mapping[str, str],
    group_order: tuple[str, ...],
) -> dict[str, str]:
    priority = {group_id: index for index, group_id in enumerate(group_order)}
    best: dict[str, tuple[int, int, str]] = {}
    queue: list[tuple[int, int, str, str]] = []
    for node_id in node_ids:
        group_id = node_groups.get(node_id)
        if not group_id:
            continue
        candidate = (0, priority[group_id], group_id)
        if node_id not in best or candidate < best[node_id]:
            best[node_id] = candidate
            heapq.heappush(queue, (*candidate[:2], group_id, node_id))

    while queue:
        distance, group_priority, group_id, current = heapq.heappop(queue)
        if best.get(current) != (distance, group_priority, group_id):
            continue
        for neighbor in sorted(adjacency.get(current, ())):
            fixed_group = node_groups.get(neighbor)
            if fixed_group and fixed_group != group_id:
                continue
            candidate = (distance + 1, group_priority, group_id)
            if neighbor not in best or candidate < best[neighbor]:
                best[neighbor] = candidate
                heapq.heappush(
                    queue,
                    (candidate[0], candidate[1], group_id, neighbor),
                )
    return {node_id: value[2] for node_id, value in best.items()}


def _spiral_grid_offsets(limit: int = 40) -> tuple[tuple[int, int], ...]:
    result: list[tuple[int, int]] = [(0, 0)]
    for radius in range(1, limit + 1):
        ring = [
            (x, y)
            for x in range(-radius, radius + 1)
            for y in range(-radius, radius + 1)
            if max(abs(x), abs(y)) == radius
        ]
        result.extend(
            sorted(
                ring,
                key=lambda item: (
                    abs(item[0]) + abs(item[1]),
                    abs(item[1]),
                    item[1],
                    item[0],
                ),
            )
        )
    return tuple(result)


def compact_group_leaf_neighbors(
    positions: Mapping[str, Point],
    edges: Iterable[tuple[str, str]],
    *,
    node_groups: Mapping[str, str],
    node_priority: Mapping[str, int] | None = None,
    node_gap_x: float = 180.0,
    node_gap_y: float = 140.0,
) -> tuple[dict[str, Point], int]:
    """Pull low-priority station leaves next to their switching parent.

    Topology and the current deterministic placement choose the preferred side
    of the parent. Switching equipment remains anchored because it has higher
    layout priority than transformers and other terminal leaves.
    """

    result = dict(positions)
    if not result:
        return result, 0
    groups = {
        str(node_id): str(group_id)
        for node_id, group_id in node_groups.items()
        if str(node_id) in result and str(group_id)
    }
    adjacency = _normalise_edges(
        tuple(sorted(result)),
        ((str(source), str(target)) for source, target in edges),
    )
    priorities = {str(node_id): int(value) for node_id, value in (node_priority or {}).items()}
    members_by_group: dict[str, list[str]] = defaultdict(list)
    for node_id, group_id in groups.items():
        members_by_group[group_id].append(node_id)
    original_limits = {
        group_id: (
            min(result[node_id].x for node_id in members),
            min(result[node_id].y for node_id in members),
            max(result[node_id].x for node_id in members),
            max(result[node_id].y for node_id in members),
        )
        for group_id, members in members_by_group.items()
    }
    occupied = {
        (round(point.x / node_gap_x), round(point.y / node_gap_y))
        for point in result.values()
    }

    def direction_order(node_id: str, parent_id: str) -> tuple[tuple[int, int], ...]:
        delta_x = result[node_id].x - result[parent_id].x
        delta_y = result[node_id].y - result[parent_id].y
        horizontal = (1 if delta_x >= 0.0 else -1, 0)
        vertical = (0, 1 if delta_y >= 0.0 else -1)
        if abs(delta_y) >= abs(delta_x):
            primary, secondary = vertical, horizontal
        else:
            primary, secondary = horizontal, vertical
        return (
            primary,
            secondary,
            (-secondary[0], -secondary[1]),
            (-primary[0], -primary[1]),
        )

    leaves: list[tuple[int, str, str]] = []
    for node_id in sorted(result):
        neighbors = tuple(sorted(adjacency[node_id]))
        if len(neighbors) != 1:
            continue
        parent_id = neighbors[0]
        if groups.get(node_id) is None or groups.get(node_id) != groups.get(parent_id):
            continue
        node_rank = priorities.get(node_id, 1)
        parent_rank = priorities.get(parent_id, 1)
        if node_rank <= parent_rank:
            continue
        node_cell = (
            round(result[node_id].x / node_gap_x),
            round(result[node_id].y / node_gap_y),
        )
        parent_cell = (
            round(result[parent_id].x / node_gap_x),
            round(result[parent_id].y / node_gap_y),
        )
        distance = abs(node_cell[0] - parent_cell[0]) + abs(node_cell[1] - parent_cell[1])
        if distance > 1:
            leaves.append((-distance, node_id, parent_id))

    moved_count = 0
    for _, node_id, parent_id in sorted(leaves):
        group_id = groups[node_id]
        min_x, min_y, max_x, max_y = original_limits[group_id]
        old_cell = (
            round(result[node_id].x / node_gap_x),
            round(result[node_id].y / node_gap_y),
        )
        parent_cell = (
            round(result[parent_id].x / node_gap_x),
            round(result[parent_id].y / node_gap_y),
        )
        occupied.remove(old_cell)
        selected: tuple[int, int] | None = None
        for offset_x, offset_y in direction_order(node_id, parent_id):
            candidate = (parent_cell[0] + offset_x, parent_cell[1] + offset_y)
            candidate_x = candidate[0] * node_gap_x
            candidate_y = candidate[1] * node_gap_y
            if candidate in occupied:
                continue
            if not (min_x <= candidate_x <= max_x and min_y <= candidate_y <= max_y):
                continue
            selected = candidate
            break
        if selected is None:
            occupied.add(old_cell)
            continue
        result[node_id] = Point(selected[0] * node_gap_x, selected[1] * node_gap_y)
        occupied.add(selected)
        moved_count += 1
    return result, moved_count


def separate_group_rectangles(
    layout: LayoutResult,
    node_groups: Mapping[str, str],
    *,
    half_width: float = 44.0,
    half_height: float = 40.0,
    gap: float = 24.0,
    canvas_margin: float = 220.0,
) -> LayoutResult:
    """Move whole node groups until their enclosing frames are disjoint.

    The operation is deliberately group-rigid: every member receives the
    same translation, so station-internal geometry remains unchanged.  Groups
    nearer the original canvas centre keep priority, while every later group
    is placed at the nearest deterministic non-overlapping position.
    """

    members_by_group: dict[str, list[str]] = defaultdict(list)
    for node_id, group_id in sorted(node_groups.items()):
        if node_id in layout.positions:
            members_by_group[str(group_id)].append(str(node_id))
    framed_groups = {
        group_id: tuple(members)
        for group_id, members in members_by_group.items()
        if members
    }
    if len(framed_groups) < 2:
        return layout

    def bounds(members: tuple[str, ...]) -> tuple[float, float, float, float]:
        points = tuple(layout.positions[node_id] for node_id in members)
        return (
            min(point.x for point in points) - half_width,
            min(point.y for point in points) - half_height,
            max(point.x for point in points) + half_width,
            max(point.y for point in points) + half_height,
        )

    original_bounds = {
        group_id: bounds(members)
        for group_id, members in framed_groups.items()
    }
    canvas_center = Point(layout.width / 2.0, layout.height / 2.0)

    def centre(box: tuple[float, float, float, float]) -> Point:
        return Point((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    group_order = sorted(
        framed_groups,
        key=lambda group_id: (
            hypot(
                centre(original_bounds[group_id]).x - canvas_center.x,
                centre(original_bounds[group_id]).y - canvas_center.y,
            ),
            -(
                (original_bounds[group_id][2] - original_bounds[group_id][0])
                * (original_bounds[group_id][3] - original_bounds[group_id][1])
            ),
            group_id,
        ),
    )

    def shifted(
        box: tuple[float, float, float, float],
        dx: float,
        dy: float,
    ) -> tuple[float, float, float, float]:
        return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)

    def separated(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> bool:
        return (
            first[2] + gap <= second[0]
            or second[2] + gap <= first[0]
            or first[3] + gap <= second[1]
            or second[3] + gap <= first[1]
        )

    placed: list[tuple[str, tuple[float, float, float, float]]] = []
    group_offsets: dict[str, tuple[float, float]] = {}
    for group_id in group_order:
        box = original_bounds[group_id]
        x_offsets = {0.0}
        y_offsets = {0.0}
        for _, occupied in placed:
            x_offsets.add(occupied[0] - gap - box[2])
            x_offsets.add(occupied[2] + gap - box[0])
            y_offsets.add(occupied[1] - gap - box[3])
            y_offsets.add(occupied[3] + gap - box[1])
        candidates = sorted(
            (
                (dx, dy)
                for dx in x_offsets
                for dy in y_offsets
            ),
            key=lambda offset: (
                offset[0] * offset[0] + offset[1] * offset[1],
                abs(offset[0]) + abs(offset[1]),
                abs(offset[1]),
                offset[1],
                offset[0],
            ),
        )
        selected = next(
            (
                (dx, dy, shifted(box, dx, dy))
                for dx, dy in candidates
                if all(
                    separated(shifted(box, dx, dy), occupied)
                    for _, occupied in placed
                )
            ),
            None,
        )
        if selected is None:
            raise RuntimeError("group frame separation exhausted candidates")
        dx, dy, selected_box = selected
        group_offsets[group_id] = (dx, dy)
        placed.append((group_id, selected_box))

    positions = dict(layout.positions)
    for group_id, members in framed_groups.items():
        dx, dy = group_offsets[group_id]
        for node_id in members:
            point = positions[node_id]
            positions[node_id] = Point(point.x + dx, point.y + dy)

    min_x = min(point.x for point in positions.values()) - half_width
    min_y = min(point.y for point in positions.values()) - half_height
    normalise_x = max(0.0, canvas_margin - min_x)
    normalise_y = max(0.0, canvas_margin - min_y)
    if normalise_x or normalise_y:
        positions = {
            node_id: Point(point.x + normalise_x, point.y + normalise_y)
            for node_id, point in positions.items()
        }

    max_x = max(point.x for point in positions.values()) + half_width
    max_y = max(point.y for point in positions.values()) + half_height
    width = max(layout.width + normalise_x, max_x + canvas_margin)
    height = max(layout.height + normalise_y, max_y + canvas_margin)
    metadata = dict(layout.metadata)
    metadata.update(
        {
            "canvas_width": width,
            "canvas_height": height,
            "canvas_aspect_ratio": max(width, height) / min(width, height),
            "group_frame_separation": {
                "framed_group_count": len(framed_groups),
                "gap": gap,
                "moved_group_count": sum(
                    1
                    for dx, dy in group_offsets.values()
                    if abs(dx) > 1e-6 or abs(dy) > 1e-6
                ),
            },
            "group_centers": {
                group_id: {
                    "x": sum(positions[node_id].x for node_id in members)
                    / len(members),
                    "y": sum(positions[node_id].y for node_id in members)
                    / len(members),
                }
                for group_id, members in sorted(members_by_group.items())
            },
        }
    )
    room_local_layouts = {
        room_id: _translated_room_local_layout(
            local,
            group_offsets.get(room_id, (0.0, 0.0))[0] + normalise_x,
            group_offsets.get(room_id, (0.0, 0.0))[1] + normalise_y,
        )
        for room_id, local in layout.room_local_layouts.items()
    }
    return LayoutResult(
        kind=layout.kind,
        positions=positions,
        layers=layout.layers,
        width=width,
        height=height,
        metadata=metadata,
        room_local_layouts=room_local_layouts,
        room_frames=_translate_room_frames(
            layout.room_frames,
            offsets=group_offsets,
            dx=normalise_x,
            dy=normalise_y,
        ),
    )


def separate_ungrouped_nodes_from_group_rectangles(
    layout: LayoutResult,
    node_groups: Mapping[str, str],
    *,
    frame_half_width: float = 44.0,
    frame_half_height: float = 40.0,
    node_half_width: float = 18.0,
    node_half_height: float = 18.0,
    gap: float = 12.0,
    canvas_margin: float = 220.0,
) -> LayoutResult:
    """Move ungrouped symbols clear of every rendered room boundary.

    Group-frame separation is intentionally rigid and can move a room onto an
    otherwise valid unassigned node.  This deterministic post-pass restores a
    clear gap without changing any station-internal geometry.
    """

    members_by_group: dict[str, list[str]] = defaultdict(list)
    for node_id, group_id in sorted(node_groups.items()):
        if node_id in layout.positions:
            members_by_group[str(group_id)].append(str(node_id))
    room_boxes = tuple(
        (
            min(layout.positions[node_id].x for node_id in members) - frame_half_width,
            min(layout.positions[node_id].y for node_id in members) - frame_half_height,
            max(layout.positions[node_id].x for node_id in members) + frame_half_width,
            max(layout.positions[node_id].y for node_id in members) + frame_half_height,
        )
        for _, members in sorted(members_by_group.items())
        if members
    )
    if not room_boxes:
        return layout

    def clear(point: Point) -> bool:
        node_box = (
            point.x - node_half_width,
            point.y - node_half_height,
            point.x + node_half_width,
            point.y + node_half_height,
        )
        return all(
            node_box[2] + gap <= room[0]
            or room[2] + gap <= node_box[0]
            or node_box[3] + gap <= room[1]
            or room[3] + gap <= node_box[1]
            for room in room_boxes
        )

    grouped_ids = set(node_groups)
    positions = dict(layout.positions)
    moved_count = 0
    for node_id in sorted(positions):
        if node_id in grouped_ids or clear(positions[node_id]):
            continue
        origin = positions[node_id]
        candidates: set[Point] = set()
        for room in room_boxes:
            candidates.update(
                {
                    Point(room[0] - gap - node_half_width, origin.y),
                    Point(room[2] + gap + node_half_width, origin.y),
                    Point(origin.x, room[1] - gap - node_half_height),
                    Point(origin.x, room[3] + gap + node_half_height),
                    Point(room[0] - gap - node_half_width, room[1] - gap - node_half_height),
                    Point(room[2] + gap + node_half_width, room[1] - gap - node_half_height),
                    Point(room[0] - gap - node_half_width, room[3] + gap + node_half_height),
                    Point(room[2] + gap + node_half_width, room[3] + gap + node_half_height),
                }
            )
        valid = [candidate for candidate in candidates if clear(candidate)]
        if not valid:
            raise RuntimeError("ungrouped node separation exhausted candidates")
        positions[node_id] = min(
            valid,
            key=lambda point: (
                (point.x - origin.x) ** 2 + (point.y - origin.y) ** 2,
                abs(point.x - origin.x) + abs(point.y - origin.y),
                point.y,
                point.x,
            ),
        )
        moved_count += 1

    min_x = min(point.x for point in positions.values()) - node_half_width
    min_y = min(point.y for point in positions.values()) - node_half_height
    normalise_x = max(0.0, canvas_margin - min_x)
    normalise_y = max(0.0, canvas_margin - min_y)
    if normalise_x or normalise_y:
        positions = {
            node_id: Point(point.x + normalise_x, point.y + normalise_y)
            for node_id, point in positions.items()
        }
    max_x = max(point.x for point in positions.values()) + node_half_width
    max_y = max(point.y for point in positions.values()) + node_half_height
    width = max(layout.width + normalise_x, max_x + canvas_margin)
    height = max(layout.height + normalise_y, max_y + canvas_margin)
    metadata = dict(layout.metadata)
    metadata["ungrouped_room_boundary_separation"] = {
        "room_count": len(room_boxes),
        "gap": gap,
        "moved_node_count": moved_count,
    }
    metadata["canvas_width"] = width
    metadata["canvas_height"] = height
    metadata["canvas_aspect_ratio"] = max(width, height) / min(width, height)
    room_local_layouts = {
        room_id: _translated_room_local_layout(local, normalise_x, normalise_y)
        for room_id, local in layout.room_local_layouts.items()
    }
    return LayoutResult(
        kind=layout.kind,
        positions=positions,
        layers=layout.layers,
        width=width,
        height=height,
        metadata=metadata,
        room_local_layouts=room_local_layouts,
        room_frames=_translate_room_frames(
            layout.room_frames,
            dx=normalise_x,
            dy=normalise_y,
        ),
    )


def deterministic_station_radial(
    node_ids: Iterable[str],
    edges: Iterable[tuple[str, str]],
    *,
    node_groups: Mapping[str, str],
    margin: float = 220.0,
    node_gap_x: float = 300.0,
    node_gap_y: float = 220.0,
    max_aspect_ratio: float = 4.0 / 3.0,
    compact: bool = False,
    node_priority: Mapping[str, int] | None = None,
    spread_scale: float = 1.0,
    node_footprints: Mapping[str, object] | None = None,
    station_archetype: str | None = None,
) -> LayoutResult:
    """Lay out a single feeder as compact station clusters on a radial canvas.

    Station complexity controls radius and deterministic group order controls
    angular placement. SQL-derived display edges are the only connectivity
    input.
    """

    stable_nodes = tuple(sorted({str(node_id) for node_id in node_ids}))
    if not stable_nodes:
        return LayoutResult(
            kind="deterministic_station_radial",
            positions={},
            layers=(),
            width=2 * margin,
            height=2 * margin,
            metadata={
                "center_group_id": None,
                "group_count": 0,
                "placement_basis": "sql_topology_and_station_groups",
                "group_centers": {},
            },
        )
    if max_aspect_ratio < 1.0:
        raise ValueError("max_aspect_ratio must be at least 1")
    if spread_scale <= 0.0:
        raise ValueError("spread_scale must be greater than 0")

    edge_pairs = tuple((str(source), str(target)) for source, target in edges)
    adjacency = _normalise_edges(stable_nodes, edge_pairs)
    groups = {
        str(node_id): str(group_id)
        for node_id, group_id in node_groups.items()
        if str(node_id) in adjacency and str(group_id)
    }
    complexity, members_by_group, neighbor_groups = _station_group_complexity(
        stable_nodes,
        adjacency,
        groups,
    )
    if not complexity:
        return deterministic_topological(
            stable_nodes,
            edge_pairs,
            max_pack_width=2200.0,
        )

    group_order = tuple(
        sorted(
            complexity,
            key=lambda group_id: (
                -complexity[group_id][0],
                -complexity[group_id][1],
                -complexity[group_id][2],
                group_id,
            ),
        )
    )
    center_group = group_order[0]
    hosts = _nearest_group_hosts(stable_nodes, adjacency, groups, group_order)
    host_counts: dict[str, int] = defaultdict(int)
    for group_id in hosts.values():
        host_counts[group_id] += 1

    footprint_dimensions: dict[str, tuple[float, float]] = {}
    for node_id, value in (node_footprints or {}).items():
        if isinstance(value, Mapping):
            width = value.get("width")
            height = value.get("height")
        else:
            try:
                width, height = value  # type: ignore[misc]
            except (TypeError, ValueError):
                continue
        try:
            width = float(width)
            height = float(height)
        except (TypeError, ValueError):
            continue
        if width > 0.0 and height > 0.0 and str(node_id) in adjacency:
            footprint_dimensions[str(node_id)] = (width, height)

    archetype = str(station_archetype or "")
    if archetype == "single_bus_row":
        max_width = max(
            (width for width, _ in footprint_dimensions.values()),
            default=36.0,
        )
        max_height = max(
            (height for _, height in footprint_dimensions.values()),
            default=36.0,
        )
        node_gap_x = max(node_gap_x, max_width + 84.0)
        node_gap_y = max(node_gap_y, max_height + 72.0)
    elif archetype == "compact_transformer":
        max_width = max(
            (width for width, _ in footprint_dimensions.values()),
            default=36.0,
        )
        max_height = max(
            (height for _, height in footprint_dimensions.values()),
            default=36.0,
        )
        node_gap_x = max(node_gap_x, max_width + 48.0)
        node_gap_y = max(node_gap_y, max_height + 48.0)

    if compact:
        if archetype == "single_bus_row":
            node_gap_x = min(node_gap_x, 180.0)
            node_gap_y = min(node_gap_y, 140.0)
        elif archetype == "compact_transformer":
            node_gap_x = min(node_gap_x, 150.0)
            node_gap_y = min(node_gap_y, 180.0)
        else:
            node_gap_x = min(node_gap_x, 180.0)
            node_gap_y = min(node_gap_y, 140.0)
    angular_groups = group_order[1:]
    angular_count = len(angular_groups)
    even_angles = [
        -pi + (2.0 * pi * index / max(1, angular_count))
        for index in range(angular_count)
    ]
    phase = 0.0
    angle_by_group = {
        group_id: even_angles[index] + phase
        for index, group_id in enumerate(angular_groups)
    }

    rank_by_group = {group_id: index for index, group_id in enumerate(group_order)}
    cluster_radius = max(
        1100.0 if compact else 1800.0,
        (0.45 if compact else 0.75)
        * (max(host_counts.values(), default=1) ** 0.5)
        * node_gap_x,
    )
    inner_radius = cluster_radius * (1.50 if compact else 1.55)
    outer_radius = max(
        inner_radius + (1400.0 if compact else 2600.0),
        (650.0 if compact else 1000.0) * (len(group_order) ** 0.5),
    )
    target_group_centers: dict[str, Point] = {center_group: Point(0.0, 0.0)}
    for group_id in group_order[1:]:
        rank_fraction = (rank_by_group[group_id] - 1) / max(1, len(group_order) - 2)
        radius = inner_radius + rank_fraction * (outer_radius - inner_radius)
        angle = angle_by_group[group_id]
        target_group_centers[group_id] = Point(
            radius * cos(angle),
            radius * sin(angle),
        )

    desired: dict[str, Point] = {}
    unresolved_by_host: dict[str, list[str]] = defaultdict(list)
    unhosted: list[str] = []
    for node_id in stable_nodes:
        host = hosts.get(node_id)
        if host is None:
            unhosted.append(node_id)
            continue
        unresolved_by_host[host].append(node_id)

    unresolved = {
        node_id
        for node_list in unresolved_by_host.values()
        for node_id in node_list
    }
    topology_interpolated_node_count = 0
    while unresolved:
        interpolated_batch: dict[str, Point] = {}
        for node_id in sorted(unresolved):
            host = hosts[node_id]
            positioned_neighbors = [
                desired[neighbor]
                for neighbor in adjacency[node_id]
                if neighbor in desired and hosts.get(neighbor) == host
            ]
            if not positioned_neighbors:
                continue
            interpolated_batch[node_id] = Point(
                sum(point.x for point in positioned_neighbors) / len(positioned_neighbors),
                sum(point.y for point in positioned_neighbors) / len(positioned_neighbors),
            )
        if not interpolated_batch:
            break
        desired.update(interpolated_batch)
        unresolved.difference_update(interpolated_batch)
        topology_interpolated_node_count += len(interpolated_batch)

    for host, node_list in sorted(unresolved_by_host.items()):
        target = target_group_centers[host]
        fallback_nodes = sorted(node_id for node_id in node_list if node_id in unresolved)
        for index, node_id in enumerate(fallback_nodes):
            column_count = max(1, ceil(len(fallback_nodes) ** 0.5))
            column = index % column_count
            row = index // column_count
            desired[node_id] = Point(
                target.x + (column - (column_count - 1) / 2.0) * node_gap_x,
                target.y + 180.0 + row * node_gap_y,
            )

    # Components without any station evidence are retained as compact
    # satellites around the outside instead of being stacked below the page.
    unhosted_set = set(unhosted)
    unhosted_components = tuple(
        component
        for component in _components(tuple(sorted(unhosted_set)), adjacency)
        if component
    )
    satellite_radius = outer_radius + (700.0 if compact else 1300.0)
    satellite_count = len(unhosted_components)
    for component_index, component in enumerate(unhosted_components):
        angle = phase + 2.0 * pi * component_index / max(1, satellite_count)
        center = Point(satellite_radius * cos(angle), satellite_radius * sin(angle))
        for index, node_id in enumerate(component):
            columns = max(1, ceil(len(component) ** 0.5))
            local_x = (index % columns - (columns - 1) / 2.0) * node_gap_x
            local_y = (index // columns) * node_gap_y
            desired[node_id] = Point(center.x + local_x, center.y + local_y)

    occupied: set[tuple[int, int]] = set()
    snapped: dict[str, Point] = {}
    spiral = _spiral_grid_offsets()
    placement_order = sorted(
        stable_nodes,
        key=lambda node_id: (
            # Place all room-assigned members first.  Otherwise an
            # unassigned switch can be snapped before its eventual room box
            # is complete and end up visually inside that box.
            groups.get(node_id, "") == "",
            rank_by_group.get(hosts.get(node_id, ""), len(group_order)),
            (node_priority or {}).get(node_id, 1),
            desired[node_id].y,
            desired[node_id].x,
            node_id,
        ),
    )

    def _room_boxes() -> tuple[tuple[float, float, float, float], ...]:
        boxes: list[tuple[float, float, float, float]] = []
        for group_id, members in sorted(members_by_group.items()):
            points = [snapped[node_id] for node_id in members if node_id in snapped]
            if len(points) < 2:
                continue
            boxes.append(
                (
                    min(point.x for point in points) - 44.0,
                    min(point.y for point in points) - 40.0,
                    max(point.x for point in points) + 44.0,
                    max(point.y for point in points) + 40.0,
                )
            )
        return tuple(boxes)

    for node_id in placement_order:
        point = desired[node_id]
        base_cell = (
            round(point.x / node_gap_x),
            round(point.y / node_gap_y),
        )
        # The room boxes are determined by the nodes already placed before
        # this node.  They do not change while this node searches its spiral
        # candidates, so compute them once rather than once per candidate.
        room_boxes = _room_boxes()
        selected = None
        for offset_x, offset_y in spiral:
            candidate = (base_cell[0] + offset_x, base_cell[1] + offset_y)
            if candidate not in occupied:
                if not groups.get(node_id) and any(
                    min_x - 10.0 <= candidate[0] * node_gap_x <= max_x + 10.0
                    and min_y - 10.0 <= candidate[1] * node_gap_y <= max_y + 10.0
                    for min_x, min_y, max_x, max_y in room_boxes
                ):
                    continue
                selected = candidate
                break
        if selected is None:
            raise RuntimeError("station radial layout exhausted its placement grid")
        occupied.add(selected)
        snapped[node_id] = Point(selected[0] * node_gap_x, selected[1] * node_gap_y)

    snapped, compacted_group_leaf_count = compact_group_leaf_neighbors(
        snapped,
        edge_pairs,
        node_groups=groups,
        node_priority=node_priority,
        node_gap_x=node_gap_x,
        node_gap_y=node_gap_y,
    )

    raw_group_centers = {
        group_id: Point(
            sum(snapped[node_id].x for node_id in members) / len(members),
            sum(snapped[node_id].y for node_id in members) / len(members),
        )
        for group_id, members in members_by_group.items()
    }
    if compact and spread_scale != 1.0:
        # Expand around the complex centre group.  Scaling before the canvas
        # normalisation keeps all relative alignments and station clusters
        # intact, while increasing the usable drawing area in both axes.
        spread_center = raw_group_centers[center_group]
        snapped = {
            node_id: Point(
                spread_center.x + (point.x - spread_center.x) * spread_scale,
                spread_center.y + (point.y - spread_center.y) * spread_scale,
            )
            for node_id, point in snapped.items()
        }
        raw_group_centers = {
            group_id: Point(
                sum(snapped[node_id].x for node_id in members) / len(members),
                sum(snapped[node_id].y for node_id in members) / len(members),
            )
            for group_id, members in members_by_group.items()
        }
    raw_center = raw_group_centers[center_group]
    half_width = max(abs(point.x - raw_center.x) for point in snapped.values()) + margin
    half_height = max(abs(point.y - raw_center.y) for point in snapped.values()) + margin
    width = 2.0 * half_width
    height = 2.0 * half_height
    if width / height > max_aspect_ratio:
        height = width / max_aspect_ratio
        half_height = height / 2.0
    elif height / width > max_aspect_ratio:
        width = height / max_aspect_ratio
        half_width = width / 2.0
    shift_x = half_width - raw_center.x
    shift_y = half_height - raw_center.y
    positions = {
        node_id: Point(point.x + shift_x, point.y + shift_y)
        for node_id, point in snapped.items()
    }
    final_group_centers = {
        group_id: Point(point.x + shift_x, point.y + shift_y)
        for group_id, point in raw_group_centers.items()
    }
    metadata = {
        "center_group_id": center_group,
        "group_count": len(group_order),
        "canvas_width": width,
        "canvas_height": height,
        "canvas_aspect_ratio": max(width, height) / min(width, height),
        "placement_basis": "sql_topology_and_station_groups",
        "topology_interpolated_node_count": topology_interpolated_node_count,
        "fallback_group_member_count": len(unresolved),
        "cluster_radius": cluster_radius,
        "inner_radius": inner_radius,
        "outer_radius": outer_radius,
        "max_aspect_ratio": max_aspect_ratio,
        "compact": compact,
        "spread_scale": spread_scale,
        "compacted_group_leaf_count": compacted_group_leaf_count,
        "priority_node_count": sum(
            1 for node_id in stable_nodes if node_id in (node_priority or {})
        ),
        "group_centers": {
            group_id: {"x": point.x, "y": point.y}
            for group_id, point in sorted(final_group_centers.items())
        },
        "group_complexity": {
            group_id: {
                "direct_neighbor_count": complexity[group_id][0],
                "boundary_link_count": complexity[group_id][1],
                "member_node_count": complexity[group_id][2],
                "neighbor_group_ids": neighbor_groups[group_id],
                "radial_rank": rank_by_group[group_id],
            }
            for group_id in group_order
        },
        "unhosted_component_count": len(unhosted_components),
        "host_node_counts": dict(sorted(host_counts.items())),
    }
    if station_archetype is not None:
        metadata.update(
            {
                "station_archetype": archetype,
                "used_for_geometric_layout": archetype
                in {"single_bus_row", "compact_transformer"},
                "node_footprint_count": len(footprint_dimensions),
            }
        )
    layers = tuple(members_by_group[group_id] for group_id in group_order)
    if unhosted:
        layers += (tuple(sorted(unhosted)),)
    return LayoutResult(
        kind="deterministic_station_radial",
        positions=positions,
        layers=layers,
        width=width,
        height=height,
        metadata=metadata,
    )


def _layout_rule_value(plan: object | None, key: str, default: object = None) -> object:
    if plan is None:
        return default
    if isinstance(plan, Mapping):
        return plan.get(key, default)
    return getattr(plan, key, default)


def _layout_rule_id(plan: object | None) -> str:
    value = _layout_rule_value(plan, "rule_id")
    if value:
        return str(value)
    grammar = str(_layout_rule_value(plan, "grammar_id", "generic_room") or "generic_room")
    return {
        "single_bus_bays": "single_bus_row",
        "compact_transformer_bays": "compact_transformer",
        "multi_bus_bays": "multi_bus_multi_bay",
    }.get(grammar, "generic_room")


def _layout_fallback_metadata(plan: object | None) -> list[Mapping[str, object]]:
    values = _layout_rule_value(plan, "fallbacks", ())
    if values is None:
        return []
    if not isinstance(values, (tuple, list, set, frozenset)):
        values = (values,)
    result: list[Mapping[str, object]] = []
    for value in values:
        if isinstance(value, Mapping):
            result.append(dict(value))
            continue
        serializer = getattr(value, "to_metadata", None)
        if callable(serializer):
            metadata = serializer()
            if isinstance(metadata, Mapping):
                result.append(dict(metadata))
    return result


def _layout_point_map(value: object) -> Mapping[str, Point]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Point] = {}
    for key, item in value.items():
        if isinstance(item, Point):
            result[str(key)] = item
            continue
        if isinstance(item, Mapping):
            try:
                result[str(key)] = Point(float(item["x"]), float(item["y"]))
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            try:
                result[str(key)] = Point(float(item[0]), float(item[1]))
            except (TypeError, ValueError):
                continue
    return result


def _layout_footprint(
    node_id: str,
    node_footprints: Mapping[str, object] | None,
) -> tuple[float, float]:
    value = (node_footprints or {}).get(node_id)
    if isinstance(value, Mapping):
        width, height = value.get("width", 36.0), value.get("height", 36.0)
    else:
        try:
            width, height = value  # type: ignore[misc]
        except (TypeError, ValueError):
            width, height = 36.0, 36.0
    try:
        width, height = float(width), float(height)
    except (TypeError, ValueError):
        width, height = 36.0, 36.0
    return (max(1.0, width), max(1.0, height))


def _layout_visual_port(
    node_id: str,
    side: str,
    node_footprints: Mapping[str, object] | None,
) -> tuple[float, float] | None:
    value = (node_footprints or {}).get(node_id)
    ports = value.get("visual_ports") if isinstance(value, Mapping) else None
    if not isinstance(ports, Mapping):
        return None
    aliases = {
        "left": ("left", "west", "in", "source"),
        "right": ("right", "east", "out", "target"),
        "top": ("up", "top", "north"),
        "bottom": ("down", "bottom", "south"),
    }
    for key in aliases[side]:
        point = ports.get(key)
        if isinstance(point, (tuple, list)) and len(point) >= 2:
            try:
                return float(point[0]), float(point[1])
            except (TypeError, ValueError):
                continue
    return None


def _layout_order_mapping(
    value: object,
) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): tuple(str(item) for item in items)
        for key, items in value.items()
        if isinstance(items, (tuple, list, set, frozenset))
    }


def _unassigned_member_points(
    node_ids: Iterable[str], *, x: float, y: float, row_gap: float,
    column_gap: float, node_heights: Mapping[str, float], node_widths: Mapping[str, float],
) -> dict[str, Point]:
    """Keep groups of up to eight; pack larger unresolved groups into four rows."""
    ids = tuple(node_ids)
    if len(ids) <= 8:
        return {node_id: Point(x, y + index * (row_gap + node_heights.get(node_id, 36.0)))
                for index, node_id in enumerate(ids)}
    result: dict[str, Point] = {}
    column_x = x
    for start in range(0, len(ids), 4):
        column = ids[start:start + 4]
        row_y = y
        for index, node_id in enumerate(column):
            if index:
                row_y += (node_heights.get(column[index - 1], 36.0)
                          + node_heights.get(node_id, 36.0)) / 2.0 + row_gap
            result[node_id] = Point(column_x, row_y)
        column_x += max(node_widths.get(node_id, 32.0) for node_id in column) + column_gap
    return result


def _layout_unassigned_mapping(plan: object | None, room: object) -> dict[str, tuple[str, ...]]:
    value = _layout_rule_value(plan, "unassigned", {})
    result = _layout_order_mapping(value)
    if not result:
        result = {
            "member_node_ids": tuple(
                str(item) for item in getattr(room, "unassigned_member_node_ids", ())
            ),
            "boundary_port_ids": tuple(
                str(item) for item in getattr(room, "unassigned_boundary_port_ids", ())
            ),
        }
    result.setdefault(
        "member_node_ids",
        tuple(str(item) for item in getattr(room, "unassigned_member_node_ids", ())),
    )
    result.setdefault(
        "boundary_port_ids",
        tuple(str(item) for item in getattr(room, "unassigned_boundary_port_ids", ())),
    )
    return result


def layout_room_local(
    room: object,
    plan: object | None,
    base_positions: Mapping[str, Point],
    *,
    node_footprints: Mapping[str, object] | None = None,
    room_padding: float = 72.0,
    row_gap: float = 84.0,
    column_gap: float = 150.0,
    bus_to_first_device: float = 20.0,
) -> RoomLocalLayout:
    """Build one room's local geometry directly from a BusBayLayoutPlan.

    The function accepts the older ``StationArchetypePlan`` as a compatibility
    input.  In that case the topology-derived ``BusBayLayoutPlan`` is built
    lazily from the supplied ``RoomGroup``; no node or edge is changed.
    """

    room_id = str(getattr(room, "room_id", ""))
    nodes = tuple(getattr(room, "members", ()))
    member_ids = tuple(
        sorted(
            str(getattr(node, "node_id", ""))
            for node in nodes
            if str(getattr(node, "node_id", "")) in base_positions
        )
    )
    if member_ids:
        origin = Point(
            sum(base_positions[node_id].x for node_id in member_ids) / len(member_ids),
            sum(base_positions[node_id].y for node_id in member_ids) / len(member_ids),
        )
    else:
        origin = Point(0.0, 0.0)
    local_base = {
        node_id: Point(base_positions[node_id].x - origin.x, base_positions[node_id].y - origin.y)
        for node_id in member_ids
    }

    # Use the existing topology partition if the caller supplied one.  The
    # lazy derivation only serves old archetype-only callers and tiny fixtures.
    enriched = room
    generated_plan = None
    if not getattr(room, "bus_groups", ()) and not getattr(room, "bay_groups", ()):
        try:
            from .diagrams import build_bus_bay_groups

            enriched = build_bus_bay_groups(room)
        except (ImportError, TypeError, ValueError):
            enriched = room
    if not _layout_rule_value(plan, "bay_order_by_bus"):
        try:
            from .drawing_rules import DrawingRuleSet

            generated_plan = DrawingRuleSet().build_bus_bay_plan(enriched)
        except (ImportError, TypeError, ValueError):
            generated_plan = None
    order_plan = generated_plan or plan
    rule_id = _layout_rule_id(plan or order_plan)
    bus_groups = tuple(
        getattr(order_plan, "bus_groups", ())
        or getattr(enriched, "bus_groups", ())
    )
    bay_groups = tuple(
        getattr(order_plan, "bay_groups", ())
        or getattr(enriched, "bay_groups", ())
    )
    bus_by_id = {
        str(getattr(group, "bus_group_id", "")): group for group in bus_groups
    }
    bay_by_id = {
        str(getattr(group, "bay_id", "")): group for group in bay_groups
    }
    bus_order = tuple(
        str(item)
        for item in (_layout_rule_value(order_plan, "bus_group_order", ()) or ())
    ) or tuple(sorted(bus_by_id))
    bay_order_by_bus = _layout_order_mapping(
        _layout_rule_value(order_plan, "bay_order_by_bus", {})
    )
    if not bay_order_by_bus:
        bay_order_by_bus = {
            bus_id: tuple(
                str(item)
                for item in getattr(bus_by_id[bus_id], "bay_ids", ())
                if str(item) in bay_by_id
            )
            for bus_id in bus_order
            if bus_id in bus_by_id
        }
    for bus_id in bus_order:
        bay_order_by_bus.setdefault(bus_id, ())
    if rule_id == "single_bus_row":
        # A station archetype plan without an explicit BusBayLayoutPlan is an
        # older caller.  Re-apply the single-bus grammar's stable boundary /
        # role / ID order rather than accidentally inheriting the transformer
        # grammar selected by the lazy compatibility plan.
        def _single_bay_key(bay_id: str) -> tuple[object, ...]:
            bay = bay_by_id.get(bay_id)
            if bay is None:
                return (1, 9, bay_id)
            has_boundary = bool(getattr(bay, "boundary_ports", ()))
            role = str(getattr(bay, "role", ""))
            role_rank = {
                "transformer_circuit": 0,
                "external_circuit": 1,
                "bus_coupler": 2,
                "internal_or_spare_circuit": 3,
            }.get(role, 9)
            return (0 if has_boundary else 1, role_rank, bay_id)

        bay_order_by_bus = {
            bus_id: tuple(sorted(bay_ids, key=_single_bay_key))
            for bus_id, bay_ids in bay_order_by_bus.items()
        }
    member_order_by_bay = _layout_order_mapping(
        _layout_rule_value(order_plan, "member_order_by_bay", {})
    )
    if not member_order_by_bay:
        member_order_by_bay = {
            bay_id: tuple(
                sorted(
                    str(getattr(node, "node_id", ""))
                    for node in getattr(bay, "members", ())
                )
            )
            for bay_id, bay in bay_by_id.items()
        }
    port_order = tuple(
        str(item)
        for item in (_layout_rule_value(order_plan, "port_order", ()) or ())
    )
    ports = tuple(getattr(enriched, "boundary_ports", ()))
    if not port_order:
        port_order = tuple(sorted(str(getattr(port, "port_id", "")) for port in ports))
    port_bay_map = {
        str(key): None if value is None else str(value)
        for key, value in (
            _layout_rule_value(order_plan, "port_bay_map", {}) or {}
        ).items()
    }
    for port_id in port_order:
        port_bay_map.setdefault(port_id, None)
    unassigned = _layout_unassigned_mapping(order_plan, enriched)
    grammar_id = str(
        _layout_rule_value(order_plan, "grammar_id", "generic_room") or "generic_room"
    )
    fallback_records = _layout_fallback_metadata(plan)
    if generated_plan is not None:
        fallback_records.extend(_layout_fallback_metadata(generated_plan))

    supported = rule_id in {"single_bus_row", "compact_transformer", "multi_bus_multi_bay"}
    if not supported or not bus_groups:
        metadata = {
            "geometry_mode": "existing_layout_generic_fallback",
            "used_for_geometric_layout": False,
            "reason": "unsupported_or_missing_bus_bay_plan",
        }
        if not fallback_records:
            fallback_records.append({
                "scope": "room_local_layout",
                "object_id": room_id or "unknown_room",
                "rule_id": rule_id or "generic_room",
                "reason": "room archetype has no executable bus/bay grammar",
                "fallback": "preserve_existing_layout",
                "source_ids": [],
            })
        unassigned_ids = set(unassigned.get("member_node_ids", ()))
        unassigned_positions = {
            node_id: local_base[node_id]
            for node_id in unassigned_ids
            if node_id in local_base
        }
        return RoomLocalLayout(
            room_id=room_id,
            rule_id=rule_id,
            grammar_id=grammar_id,
            origin=origin,
            positions=local_base,
            unassigned_positions=unassigned_positions,
            unassigned_member_positions=unassigned_positions,
            bay_order_by_bus=bay_order_by_bus,
            member_order_by_bay=member_order_by_bay,
            port_order=port_order,
            port_bay_map=port_bay_map,
            fallback_records=fallback_records,
            metadata=metadata,
        )

    # The archetype remains a coarse envelope policy, while BusBayGrammar
    # supplies the actual ordering.  Compact transformer rooms consume the
    # same topology plan with tighter, still deterministic spacing.
    if rule_id == "compact_transformer":
        row_gap = min(row_gap, 68.0)
        column_gap = min(column_gap, 112.0)

    node_width = {
        node_id: _layout_footprint(node_id, node_footprints)[0]
        for node_id in member_ids
    }
    node_height = {
        node_id: _layout_footprint(node_id, node_footprints)[1]
        for node_id in member_ids
    }
    local: dict[str, Point] = {}
    bus_positions: dict[str, Point] = {}
    bay_positions: dict[str, Point] = {}
    port_positions: dict[str, Point] = {}
    unassigned_positions: dict[str, Point] = {}
    unassigned_member_positions: dict[str, Point] = {}
    unassigned_port_positions: dict[str, Point] = {}

    unique_bays: list[str] = []
    for bus_id in bus_order:
        for bay_id in bay_order_by_bus.get(bus_id, ()):
            if bay_id in bay_by_id and bay_id not in unique_bays:
                unique_bays.append(bay_id)
    unique_bays.extend(
        bay_id for bay_id in sorted(bay_by_id) if bay_id not in unique_bays
    )
    # The drawing-rule plan is the sole authority for one-terminal shunt
    # semantics.  It combines standard-symbol terminal information with both
    # internal and direct-bus topology edges; layout must not re-classify
    # devices from local type-code literals.
    raw_shunt_attachments = tuple(
        _layout_rule_value(order_plan, "shunt_attachments", ()) or ()
    )
    shunt_attachments: list[dict[str, str]] = []
    for item in raw_shunt_attachments:
        def attachment_value(name: str) -> str:
            value = item.get(name, "") if isinstance(item, Mapping) else getattr(item, name, "")
            return str(value or "")

        record = {
            name: attachment_value(name)
            for name in (
                "member_node_id",
                "attachment_role",
                "parent_node_id",
                "evidence_edge_id",
                "room_id",
                "bus_group_id",
                "bay_id",
                "bus_attachment_node_id",
            )
        }
        if (
            record["member_node_id"] in local_base
            and record["bay_id"] in bay_by_id
            and record["bus_group_id"] in bus_by_id
            and record["attachment_role"]
            in {"bay_internal_shunt", "bus_attached_shunt"}
        ):
            shunt_attachments.append(record)
    shunt_branches_by_bay: dict[str, tuple[tuple[str, str], ...]] = {}
    for bay_id in unique_bays:
        shunt_branches_by_bay[bay_id] = tuple(
            sorted(
                (
                    record["member_node_id"],
                    record["parent_node_id"],
                )
                for record in shunt_attachments
                if record["bay_id"] == bay_id
                and record["attachment_role"] == "bay_internal_shunt"
            )
        )

    branch_clear_gap = max(12.0, row_gap * 0.5)
    bay_horizontal_extents: dict[str, tuple[float, float]] = {}
    for bay_id in unique_bays:
        ordered_ids = member_order_by_bay.get(bay_id, ())
        branch_ids = {
            node_id for node_id, _ in shunt_branches_by_bay.get(bay_id, ())
        }
        chain_ids = tuple(
            node_id for node_id in ordered_ids if node_id not in branch_ids
        )
        if not chain_ids:
            chain_ids = tuple(
                str(getattr(node, "node_id", ""))
                for node in getattr(bay_by_id[bay_id], "members", ())
                if str(getattr(node, "node_id", "")) not in branch_ids
            )
        base_half_width = max(
            (node_width.get(node_id, 36.0) / 2.0 for node_id in chain_ids),
            default=18.0,
        )
        left_extent = base_half_width
        right_extent = base_half_width
        branches_by_parent: dict[str, list[str]] = defaultdict(list)
        for branch_id, parent_id in shunt_branches_by_bay.get(bay_id, ()):
            branches_by_parent[parent_id].append(branch_id)
        for parent_id, grouped_branch_ids in sorted(branches_by_parent.items()):
            parent_half_width = node_width.get(parent_id, 36.0) / 2.0
            for index, branch_id in enumerate(sorted(grouped_branch_ids)):
                branch_width = node_width.get(branch_id, 36.0)
                direction = 1.0 if index % 2 == 0 else -1.0
                level = index // 2
                horizontal_offset = (
                    parent_half_width
                    + branch_clear_gap
                    + branch_width / 2.0
                    + level * (branch_width + branch_clear_gap)
                )
                branch_min_x = direction * horizontal_offset - branch_width / 2.0
                branch_max_x = direction * horizontal_offset + branch_width / 2.0
                left_extent = max(left_extent, -branch_min_x)
                right_extent = max(right_extent, branch_max_x)
        # A grounding leaf occupies only the side on which it is drawn.  Keep
        # that true asymmetric envelope so a right-hand shunt does not create
        # an equal amount of fictitious empty space on the bay's left side.
        bay_horizontal_extents[bay_id] = (left_extent, right_extent)
    bay_x_by_id: dict[str, float] = {}
    bay_bus_by_id: dict[str, str] = {}
    for bay_id in unique_bays:
        for bus_id in bus_order:
            if bay_id in bay_order_by_bus.get(bus_id, ()):
                bay_bus_by_id[bay_id] = bus_id
                break

    # A coupler may reference more than one real BusGroup.  It is rendered
    # once in the first stable partition and remains traceable to all groups
    # through the unchanged BusBayLayoutPlan; nodes are never duplicated.
    owned_bays_by_bus = {
        bus_id: tuple(
            bay_id
            for bay_id in unique_bays
            if bay_bus_by_id.get(bay_id) == bus_id
        )
        for bus_id in bus_order
    }
    backbone_ids_by_bus: dict[str, tuple[str, ...]] = {}
    partition_widths: dict[str, float] = {}
    for bus_id in bus_order:
        group = bus_by_id.get(bus_id)
        if group is None:
            continue
        backbone_ids = tuple(
            sorted(
                str(getattr(node, "node_id", ""))
                for node in (
                    *getattr(group, "busbar_nodes", ()),
                    *getattr(group, "backbone_junction_nodes", ()),
                )
                if str(getattr(node, "node_id", "")) in local_base
            )
        )
        backbone_ids_by_bus[bus_id] = backbone_ids
        backbone_width = sum(node_width.get(node_id, 36.0) for node_id in backbone_ids)
        backbone_width += column_gap * max(0, len(backbone_ids) - 1)
        owned_bays = owned_bays_by_bus.get(bus_id, ())
        bays_width = sum(
            sum(bay_horizontal_extents[bay_id]) for bay_id in owned_bays
        )
        bays_width += column_gap * max(0, len(owned_bays) - 1)
        partition_widths[bus_id] = max(72.0, backbone_width, bays_width)

    # Keep independent bus partitions visibly separate without creating the
    # very wide empty bands produced by the earlier whole-feeder layout.
    partition_gap = max(140.0, column_gap * 1.5)
    total_partition_width = sum(partition_widths.values())
    total_partition_width += partition_gap * max(0, len(partition_widths) - 1)
    partition_cursor = -total_partition_width / 2.0
    partition_centers: dict[str, float] = {}
    for bus_id in bus_order:
        if bus_id not in partition_widths:
            continue
        width = partition_widths[bus_id]
        partition_centers[bus_id] = partition_cursor + width / 2.0
        partition_cursor += width + partition_gap

    bus_y_by_id: dict[str, float] = {}
    bus_x_by_id: dict[str, float] = {}
    for bus_id in bus_order:
        if bus_id not in partition_centers:
            continue
        bus_y = -180.0
        center_x = partition_centers[bus_id]
        bus_y_by_id[bus_id] = bus_y
        backbone_ids = backbone_ids_by_bus.get(bus_id, ())
        widths = [node_width.get(node_id, 36.0) for node_id in backbone_ids]
        backbone_width = sum(widths) + column_gap * max(0, len(widths) - 1)
        cursor = center_x - backbone_width / 2.0
        for node_id, width in zip(backbone_ids, widths):
            local[node_id] = Point(cursor + width / 2.0, bus_y)
            cursor += width + column_gap
        bus_x_by_id[bus_id] = center_x
        bus_positions[bus_id] = Point(center_x, bus_y)

        owned_bays = owned_bays_by_bus.get(bus_id, ())
        owned_width = sum(
            sum(bay_horizontal_extents[bay_id]) for bay_id in owned_bays
        )
        owned_width += column_gap * max(0, len(owned_bays) - 1)
        cursor = center_x - owned_width / 2.0
        for bay_id in owned_bays:
            left_extent, right_extent = bay_horizontal_extents[bay_id]
            bay_x_by_id[bay_id] = cursor + left_extent
            cursor += left_extent + right_extent + column_gap

    for bay_id in unique_bays:
        if bay_id not in bay_x_by_id:
            continue
        bus_id = bay_bus_by_id[bay_id]
        bus_y = bus_y_by_id.get(bus_id, -180.0)
        # ``row_gap`` is the registered clear gap between glyph envelopes.
        # The first bay device follows the same compact rhythm instead of a
        # second, unrelated hard-coded spacing scale.
        bay_y = bus_y + bus_to_first_device
        x = bay_x_by_id[bay_id]
        bay_positions[bay_id] = Point(x, bay_y)
        chain = tuple(
            node_id
            for node_id in member_order_by_bay.get(bay_id, ())
            if node_id in local_base
            and node_id not in local
            and node_id
            not in {
                branch_id
                for branch_id, _ in shunt_branches_by_bay.get(bay_id, ())
            }
        )
        cursor_y = bay_y
        for index, node_id in enumerate(chain):
            height = node_height.get(node_id, 36.0)
            if index:
                cursor_y += row_gap
            local[node_id] = Point(x, cursor_y + height / 2.0)
            cursor_y += height

        branches_by_parent: dict[str, list[str]] = defaultdict(list)
        for branch_id, parent_id in shunt_branches_by_bay.get(bay_id, ()):
            branches_by_parent[parent_id].append(branch_id)
        for parent_id, branch_ids in sorted(branches_by_parent.items()):
            parent_point = local.get(parent_id)
            if parent_point is None:
                continue
            parent_width = node_width.get(parent_id, 36.0)
            parent_height = node_height.get(parent_id, 36.0)
            for index, branch_id in enumerate(sorted(branch_ids)):
                branch_width = node_width.get(branch_id, 36.0)
                branch_height = node_height.get(branch_id, 36.0)
                direction = 1.0 if index % 2 == 0 else -1.0
                level = index // 2
                horizontal_offset = (
                    parent_width / 2.0
                    + branch_clear_gap
                    + branch_width / 2.0
                    + level * (branch_width + branch_clear_gap)
                )
                # Keep the source-SVG grounding convention executable: the
                # sole electrical terminal approaches from above and the
                # earth mark hangs below.  The extra clear gap makes the
                # vertical displacement dominant, so contextual rotation
                # resolves to the upright terminating orientation rather than
                # a horizontal variant.
                vertical_offset = (
                    parent_height / 2.0
                    + 2.0 * branch_clear_gap
                    + branch_height / 2.0
                    + level * (branch_height + branch_clear_gap)
                )
                local[branch_id] = Point(
                    parent_point.x + direction * horizontal_offset,
                    parent_point.y + vertical_offset,
                )

    unowned_bays = tuple(
        bay_id for bay_id in unique_bays if bay_id not in bay_x_by_id
    )
    if unowned_bays:
        fallback_records.append({
            "scope": "room_local_layout",
            "object_id": room_id or "unknown_room",
            "rule_id": rule_id,
            "reason": "bay groups have no unique executable bus partition",
            "fallback": "preserve_members_in_unassigned_region",
            "source_ids": list(unowned_bays),
        })

    # Boundary ports are deliberately ordered by the same bay columns.  A
    # direct-bus port sits above its bus; an unassigned port gets its own
    # region and is never silently attached to a bay.
    direct_port_bus: dict[str, str] = {}
    direct_port_internal_node: dict[str, str] = {}
    for bus_id, group in bus_by_id.items():
        for port in getattr(group, "direct_boundary_ports", ()):
            port_id = str(getattr(port, "port_id", ""))
            direct_port_bus[port_id] = bus_id
            direct_port_internal_node[port_id] = str(
                getattr(port, "internal_node_id", "")
            )
    for index, port_id in enumerate(port_order):
        bay_id = port_bay_map.get(port_id)
        if bay_id in bay_positions:
            bus_id = bay_bus_by_id.get(bay_id, "")
            port_positions[port_id] = Point(
                bay_positions[bay_id].x,
                bus_y_by_id.get(bus_id, bay_positions[bay_id].y) - 34.0,
            )
        elif port_id in direct_port_bus:
            bus_id = direct_port_bus[port_id]
            internal_point = local.get(direct_port_internal_node.get(port_id, ""))
            port_positions[port_id] = Point(
                internal_point.x
                if internal_point is not None
                else bus_x_by_id.get(bus_id, 0.0),
                bus_y_by_id.get(bus_id, -180.0) - 34.0,
            )

    right_edge = max(
        [
            bay_x_by_id[bay_id] + bay_horizontal_extents[bay_id][1]
            for bay_id in unique_bays
            if bay_id in bay_x_by_id
        ]
        + [
            partition_centers[bus_id] + partition_widths[bus_id] / 2.0
            for bus_id in partition_centers
        ],
        default=0.0,
    )
    unassigned_x = right_edge + max(column_gap, 180.0)
    unassigned_y = max(bus_y_by_id.values(), default=-180.0) + 76.0
    pending_members = tuple(node_id for node_id in unassigned.get("member_node_ids", ())
                            if node_id in local_base and node_id not in local)
    pending_points = _unassigned_member_points(
        pending_members, x=unassigned_x, y=unassigned_y, row_gap=row_gap,
        column_gap=max(column_gap, 80.0), node_heights=node_height,
        node_widths={node_id: _layout_footprint(node_id, node_footprints)[0]
                     for node_id in pending_members},
    )
    local.update(pending_points)
    unassigned_member_positions.update(pending_points)
    unassigned_positions.update(pending_points)
    for index, port_id in enumerate(unassigned.get("boundary_port_ids", ())):
        point = Point(unassigned_x, unassigned_y - 34.0 + index * row_gap)
        port_positions.setdefault(port_id, point)
        unassigned_port_positions[port_id] = point
        unassigned_positions[port_id] = point

    missing = tuple(node_id for node_id in member_ids if node_id not in local)
    if missing:
        fallback_x = unassigned_x + max(column_gap, 180.0)
        for index, node_id in enumerate(missing):
            point = Point(fallback_x, unassigned_y + index * row_gap)
            local[node_id] = point
            unassigned_member_positions[node_id] = point
            unassigned_positions[node_id] = point
        fallback_records.append({
            "scope": "room_local_layout",
            "object_id": room_id or "unknown_room",
            "rule_id": rule_id,
            "reason": "room members were not covered by the executable bus/bay order",
            "fallback": "append_missing_members_to_unassigned_region",
            "source_ids": list(missing),
        })

    def bounds_for(points: Mapping[str, Point]) -> tuple[float, float, float, float]:
        boxes = []
        for node_id, point in points.items():
            width, height = _layout_footprint(node_id, node_footprints)
            boxes.append((point.x - width / 2.0, point.y - height / 2.0, point.x + width / 2.0, point.y + height / 2.0))
        if not boxes:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(item[0] for item in boxes), min(item[1] for item in boxes), max(item[2] for item in boxes), max(item[3] for item in boxes))

    bounds = bounds_for(local)
    materialized_shunt_attachments: list[dict[str, object]] = []
    for record in shunt_attachments:
        if record["attachment_role"] == "bus_attached_shunt":
            bay_x = bay_x_by_id.get(record["bay_id"])
            bus_y = bus_y_by_id.get(record["bus_group_id"])
            anchor = (
                Point(bay_x, bus_y)
                if bay_x is not None and bus_y is not None
                else None
            )
        else:
            anchor = local.get(record["parent_node_id"])
        if anchor is None or record["member_node_id"] not in local:
            continue
        materialized_shunt_attachments.append(
            {
                **record,
                "attachment_anchor": [anchor.x, anchor.y],
            }
        )
    metadata = {
        "geometry_mode": "bus_bay_local",
        "used_for_geometric_layout": True,
        "bus_orientation": "horizontal_upper_rows",
        "bay_orientation": "vertical_from_bus_outward",
        "boundary_port_alignment": "bay_column_order",
        "unassigned_region": "independent_right_region",
        "bus_group_order": list(bus_order),
        "bay_columns": list(unique_bays),
        "bay_partition_by_bus": {
            bus_id: list(owned_bays_by_bus.get(bus_id, ()))
            for bus_id in bus_order
        },
        "shared_bay_policy": "render_once_in_first_stable_bus_partition",
        "shunt_branch_policy": (
            "plan_driven_one_terminal_grounding_attachment"
        ),
        "shunt_attachments": materialized_shunt_attachments,
        "shunt_branch_member_ids": sorted(
            record["member_node_id"] for record in shunt_attachments
        ),
        "bus_attached_shunt_member_ids": sorted(
            record["member_node_id"]
            for record in shunt_attachments
            if record["attachment_role"] == "bus_attached_shunt"
        ),
        "spacing_contract": {
            "room_padding": room_padding,
            "device_clear_gap": row_gap,
            "bay_clear_gap": column_gap,
            "bus_to_first_device_clear_gap": bus_to_first_device,
            "partition_gap": partition_gap,
        },
    }
    return RoomLocalLayout(
        room_id=room_id,
        rule_id=rule_id,
        grammar_id=grammar_id,
        origin=origin,
        positions=local,
        bus_positions=bus_positions,
        bus_member_ids_by_bus=backbone_ids_by_bus,
        bay_positions=bay_positions,
        port_positions=port_positions,
        unassigned_positions=unassigned_positions,
        unassigned_member_positions=unassigned_member_positions,
        unassigned_port_positions=unassigned_port_positions,
        bay_order_by_bus=bay_order_by_bus,
        member_order_by_bay=member_order_by_bay,
        port_order=port_order,
        port_bay_map=port_bay_map,
        bounds=bounds,
        fallback_records=fallback_records,
        metadata=metadata,
    )


def deterministic_station_archetype_layout(
    layout: LayoutResult,
    room_groups: Iterable[object],
    station_plans: Mapping[str, object],
    *,
    bus_bay_plans: Mapping[str, object] | None = None,
    node_groups: Mapping[str, str] | None = None,
    node_footprints: Mapping[str, object] | None = None,
    room_padding: float = 72.0,
    row_gap: float = 84.0,
    column_gap: float = 150.0,
    bus_to_first_device: float = 20.0,
) -> LayoutResult:
    """Apply plan-driven room-local geometry on top of feeder placement.

    station_plans may contain BusBayLayoutPlan objects, serialized plan
    mappings, or the older StationArchetypePlan.  The latter is upgraded
    lazily to a bus/bay plan from the same RoomGroup.  Generic and unsupported
    rooms retain their existing coordinates and carry an explicit fallback
    record.
    """

    del node_groups  # visual grouping is consumed by the later frame pass
    stable_rooms = tuple(room_groups)
    plans = {str(room_id): plan for room_id, plan in station_plans.items()}
    explicit_bus_bay_plans = {
        str(room_id): plan for room_id, plan in (bus_bay_plans or {}).items()
    }
    positions = dict(layout.positions)
    room_local_layouts: dict[str, RoomLocalLayout] = {}
    usage: dict[str, dict[str, object]] = {}
    transformed_nodes: set[str] = set()

    if room_padding < 0.0 or row_gap <= 0.0 or column_gap <= 0.0 or bus_to_first_device <= 0.0:
        raise ValueError("station archetype spacing values must be positive")

    for room in sorted(
        stable_rooms,
        key=lambda item: str(getattr(item, "room_id", "")),
    ):
        room_id = str(getattr(room, "room_id", ""))
        local_layout = layout_room_local(
            room,
            explicit_bus_bay_plans.get(room_id, plans.get(room_id)),
            positions,
            node_footprints=node_footprints,
            room_padding=room_padding,
            row_gap=row_gap,
            column_gap=column_gap,
            bus_to_first_device=bus_to_first_device,
        )
        room_local_layouts[room_id] = local_layout
        for node_id, point in local_layout.positions.items():
            positions[node_id] = Point(
                local_layout.origin.x + point.x,
                local_layout.origin.y + point.y,
            )
        if local_layout.metadata.get("used_for_geometric_layout"):
            transformed_nodes.update(local_layout.positions)
        bounds = local_layout.bounds
        usage[room_id] = {
            **dict(local_layout.metadata),
            "rule_id": local_layout.rule_id,
            "grammar_id": local_layout.grammar_id,
            "used_for_geometric_layout": bool(
                local_layout.metadata.get("used_for_geometric_layout")
            ),
            "member_count": len(local_layout.positions),
            "local_envelope": {
                "min_x": bounds[0] - room_padding,
                "min_y": bounds[1] - room_padding,
                "max_x": bounds[2] + room_padding,
                "max_y": bounds[3] + room_padding,
                "width": bounds[2] - bounds[0] + 2.0 * room_padding,
                "height": bounds[3] - bounds[1] + 2.0 * room_padding,
            },
            "fallback_records": [
                dict(record) for record in local_layout.fallback_records
            ],
        }

    # Keep the canvas positive for SVG renderers while retaining local
    # coordinates as an auditable origin-relative contract.
    if positions:
        min_x = min(
            point.x - _layout_footprint(node_id, node_footprints)[0] / 2.0
            for node_id, point in positions.items()
        )
        min_y = min(
            point.y - _layout_footprint(node_id, node_footprints)[1] / 2.0
            for node_id, point in positions.items()
        )
        shift_x = max(0.0, room_padding - min_x)
        shift_y = max(0.0, room_padding - min_y)
    else:
        shift_x = shift_y = 0.0
    if shift_x or shift_y:
        positions = {
            node_id: Point(point.x + shift_x, point.y + shift_y)
            for node_id, point in positions.items()
        }
        room_local_layouts = {
            room_id: RoomLocalLayout(
                room_id=local.room_id,
                rule_id=local.rule_id,
                grammar_id=local.grammar_id,
                origin=Point(
                    local.origin.x + shift_x,
                    local.origin.y + shift_y,
                ),
                positions=local.positions,
                bus_positions=local.bus_positions,
                bus_member_ids_by_bus=local.bus_member_ids_by_bus,
                bay_positions=local.bay_positions,
                port_positions=local.port_positions,
                unassigned_positions=local.unassigned_positions,
                unassigned_member_positions=local.unassigned_member_positions,
                unassigned_port_positions=local.unassigned_port_positions,
                bay_order_by_bus=local.bay_order_by_bus,
                member_order_by_bay=local.member_order_by_bay,
                port_order=local.port_order,
                port_bay_map=local.port_bay_map,
                bounds=local.bounds,
                fallback_records=local.fallback_records,
                metadata={
                    **dict(local.metadata),
                    "canvas_shift": {"x": shift_x, "y": shift_y},
                },
            )
            for room_id, local in room_local_layouts.items()
        }

    if positions:
        max_x = max(
            point.x + _layout_footprint(node_id, node_footprints)[0] / 2.0
            for node_id, point in positions.items()
        )
        max_y = max(
            point.y + _layout_footprint(node_id, node_footprints)[1] / 2.0
            for node_id, point in positions.items()
        )
        width = max(layout.width + shift_x, max_x + room_padding)
        height = max(layout.height + shift_y, max_y + room_padding)
    else:
        width, height = layout.width, layout.height

    metadata = dict(layout.metadata)
    metadata["station_archetype_geometric_layout"] = {
        room_id: dict(record) for room_id, record in sorted(usage.items())
    }
    metadata["station_archetype_layout_summary"] = {
        "room_count": len(stable_rooms),
        "used_room_count": sum(
            bool(record.get("used_for_geometric_layout"))
            for record in usage.values()
        ),
        "generic_room_count": sum(
            record.get("rule_id") == "generic_room" for record in usage.values()
        ),
        "unsupported_plan_count": sum(
            bool(record.get("fallback_records"))
            and not bool(record.get("used_for_geometric_layout"))
            for record in usage.values()
        ),
        "transformed_node_count": len(transformed_nodes),
        "room_local_layout_count": len(room_local_layouts),
        "node_footprint_count": len(node_footprints or {}),
    }
    metadata["canvas_width"] = width
    metadata["canvas_height"] = height
    metadata["canvas_aspect_ratio"] = (
        max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    )
    return LayoutResult(
        kind=layout.kind,
        positions=positions,
        layers=layout.layers,
        width=width,
        height=height,
        metadata=metadata,
        room_local_layouts=room_local_layouts,
        room_frames=_translate_room_frames(
            layout.room_frames,
            dx=shift_x,
            dy=shift_y,
        ),
    )


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _point_segment_distance(point: Point, a: Point, b: Point) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    if dx == 0.0 and dy == 0.0:
        return ((point.x - a.x) ** 2 + (point.y - a.y) ** 2) ** 0.5
    t = ((point.x - a.x) * dx + (point.y - a.y) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    px = a.x + t * dx
    py = a.y + t * dy
    return ((point.x - px) ** 2 + (point.y - py) ** 2) ** 0.5


def layout_quality_metrics(
    node_ids: Iterable[str],
    edges: Iterable[tuple[str, str]],
    positions: Mapping[str, Point],
    *,
    node_radius: float = 18.0,
) -> dict[str, int]:
    """Report deterministic display-layout quality metrics."""

    node_list = tuple(sorted({str(node_id) for node_id in node_ids}))
    positions = {node_id: positions[node_id] for node_id in node_list}
    edge_list = tuple(
        (str(source), str(target))
        for source, target in edges
        if str(source) in positions
        and str(target) in positions
        and str(source) != str(target)
    )

    adjacency: dict[str, set[str]] = defaultdict(set)
    for source, target in edge_list:
        adjacency[source].add(target)
        adjacency[target].add(source)
    isolated_count = sum(
        1 for node_id in node_list if not adjacency.get(node_id)
    )
    remaining = set(node_list)
    component_count = 0
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        stack = [start]
        while stack:
            current = stack.pop()
            for neighbor in adjacency.get(current, ()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        component_count += 1

    crossing_count = 0
    for index in range(len(edge_list)):
        source_a, target_a = edge_list[index]
        point_a = positions[source_a]
        point_b = positions[target_a]
        endpoints = {source_a, target_a}
        for source_b, target_b in edge_list[index + 1 :]:
            if endpoints & {source_b, target_b}:
                continue
            if _segments_cross(
                point_a,
                point_b,
                positions[source_b],
                positions[target_b],
            ):
                crossing_count += 1

    through_node_count = 0
    for source, target in edge_list:
        point_a = positions[source]
        point_b = positions[target]
        for node_id in node_list:
            if node_id in {source, target}:
                continue
            if _point_segment_distance(
                positions[node_id], point_a, point_b
            ) <= node_radius:
                through_node_count += 1

    return {
        "node_count": len(node_list),
        "edge_count": len(edge_list),
        "connected_component_count": component_count,
        "isolated_node_count": isolated_count,
        "edge_crossing_count": crossing_count,
        "edge_through_node_count": through_node_count,
    }


__all__ = [
    "BoundaryPortAnchor",
    "LayoutResult",
    "Point",
    "RoomFrame",
    "RoomLocalLayout",
    "attach_room_route_geometry",
    "compact_group_leaf_neighbors",
    "deterministic_station_archetype_layout",
    "deterministic_station_radial",
    "deterministic_topological",
    "layout_room_local",
    "layout_quality_metrics",
    "separate_group_rectangles",
    "separate_ungrouped_nodes_from_group_rectangles",
]
