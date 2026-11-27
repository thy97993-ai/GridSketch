"""Translation-free station-local layout output contracts.

This module is the workflow boundary between room-local placement and every
later macro-layout or routing stage.  It freezes the *shape and semantics* of
one run's local result; it deliberately does not retain a station's canvas
position or any feeder-global coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping
from unicodedata import east_asian_width

from .layout import LayoutResult, Point, _layout_footprint


STATION_LOCAL_LAYOUT_CONTRACT_VERSION = "station-local-layout-v1"


def _point_metadata(point: Point | None) -> dict[str, float] | None:
    if point is None:
        return None
    return {"x": point.x, "y": point.y}


def _local_point(point: Point, placement: Point) -> Point:
    return Point(point.x - placement.x, point.y - placement.y)


@dataclass(frozen=True)
class StationLocalObstacle:
    """One hard node footprint expressed in the station-local coordinate space."""

    obstacle_id: str
    owner_node_id: str
    kind: str
    box: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "box", tuple(float(value) for value in self.box))

    def to_metadata(self) -> dict[str, object]:
        return {
            "obstacle_id": self.obstacle_id,
            "owner_node_id": self.owner_node_id,
            "kind": self.kind,
            "hard": True,
            "box": {
                "min_x": self.box[0],
                "min_y": self.box[1],
                "max_x": self.box[2],
                "max_y": self.box[3],
                "width": self.box[2] - self.box[0],
                "height": self.box[3] - self.box[1],
            },
        }


@dataclass(frozen=True)
class StationLocalBoundaryPort:
    """Topology identity plus the frozen local anchors of one room interface."""

    port_id: str
    display_edge_id: str
    internal_node_id: str
    external_node_id: str
    order: int
    preview_kind: str = "line_end"
    side: str | None = None
    inner_point: Point | None = None
    frame_point: Point | None = None
    outer_point: Point | None = None

    def to_metadata(self) -> dict[str, object]:
        return {
            "port_id": self.port_id,
            "display_edge_id": self.display_edge_id,
            "internal_node_id": self.internal_node_id,
            "external_node_id": self.external_node_id,
            "order": self.order,
            "preview_kind": self.preview_kind,
            "side": self.side,
            "inner_point": _point_metadata(self.inner_point),
            "frame_point": _point_metadata(self.frame_point),
            "outer_point": _point_metadata(self.outer_point),
        }


@dataclass(frozen=True)
class StationLocalLayoutContract:
    """Immutable, reusable output of the station-local layout workflow stage."""

    room_id: str
    rule_id: str
    grammar_id: str
    node_positions: Mapping[str, Point]
    bus_positions: Mapping[str, Point] = field(default_factory=dict)
    bay_positions: Mapping[str, Point] = field(default_factory=dict)
    bus_member_ids_by_bus: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    bay_order_by_bus: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    member_order_by_bay: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    boundary_ports: tuple[StationLocalBoundaryPort, ...] = ()
    obstacles: tuple[StationLocalObstacle, ...] = ()
    envelope: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    placement_envelope: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    hard_obstacle: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    preferred_obstacle: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    unassigned_member_ids: tuple[str, ...] = ()
    unassigned_port_ids: tuple[str, ...] = ()
    completion_status: str = "incomplete"
    downstream_ready: bool = False
    fallback_records: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        for name in ("node_positions", "bus_positions", "bay_positions"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in (
            "bus_member_ids_by_bus",
            "bay_order_by_bus",
            "member_order_by_bay",
        ):
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    {
                        str(key): tuple(str(item) for item in values)
                        for key, values in getattr(self, name).items()
                    }
                ),
            )
        object.__setattr__(self, "boundary_ports", tuple(self.boundary_ports))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        object.__setattr__(self, "envelope", tuple(float(value) for value in self.envelope))
        for name in ("placement_envelope", "hard_obstacle", "preferred_obstacle"):
            box = tuple(float(value) for value in getattr(self, name))
            if len(box) != 4 or box[0] > box[2] or box[1] > box[3]:
                raise ValueError(f"station-local {name} is invalid")
            object.__setattr__(self, name, box)
        object.__setattr__(
            self,
            "unassigned_member_ids",
            tuple(str(value) for value in self.unassigned_member_ids),
        )
        object.__setattr__(
            self,
            "unassigned_port_ids",
            tuple(str(value) for value in self.unassigned_port_ids),
        )
        object.__setattr__(
            self,
            "fallback_records",
            tuple(MappingProxyType(dict(record)) for record in self.fallback_records),
        )

    def to_metadata(self) -> dict[str, object]:
        point_map = lambda values: {
            key: _point_metadata(point)
            for key, point in sorted(values.items())
        }
        return {
            "schema_version": STATION_LOCAL_LAYOUT_CONTRACT_VERSION,
            "room_id": self.room_id,
            "rule_id": self.rule_id,
            "grammar_id": self.grammar_id,
            "coordinate_space": "station_local",
            "axis_convention": "x_right_y_down",
            "unit": "layout_unit",
            "placement_rule": (
                "downstream_stages_may_translate_the_station_without_mutating_"
                "this_local_geometry"
            ),
            "node_positions": point_map(self.node_positions),
            "bus_positions": point_map(self.bus_positions),
            "bay_positions": point_map(self.bay_positions),
            "bus_member_ids_by_bus": {
                key: list(values)
                for key, values in sorted(self.bus_member_ids_by_bus.items())
            },
            "bay_order_by_bus": {
                key: list(values)
                for key, values in sorted(self.bay_order_by_bus.items())
            },
            "member_order_by_bay": {
                key: list(values)
                for key, values in sorted(self.member_order_by_bay.items())
            },
            "boundary_ports": [port.to_metadata() for port in self.boundary_ports],
            "obstacles": [obstacle.to_metadata() for obstacle in self.obstacles],
            "envelope": {
                "min_x": self.envelope[0],
                "min_y": self.envelope[1],
                "max_x": self.envelope[2],
                "max_y": self.envelope[3],
                "width": self.envelope[2] - self.envelope[0],
                "height": self.envelope[3] - self.envelope[1],
            },
            "placement_envelope": _box_metadata(self.placement_envelope),
            "hard_obstacle": _box_metadata(self.hard_obstacle),
            "preferred_obstacle": _box_metadata(self.preferred_obstacle),
            "unassigned_member_ids": list(self.unassigned_member_ids),
            "unassigned_port_ids": list(self.unassigned_port_ids),
            "completion_status": self.completion_status,
            "downstream_ready": self.downstream_ready,
            "fallback_records": [dict(record) for record in self.fallback_records],
        }


def _box_metadata(box: tuple[float, float, float, float]) -> dict[str, float]:
    return {
        "min_x": box[0],
        "min_y": box[1],
        "max_x": box[2],
        "max_y": box[3],
        "width": box[2] - box[0],
        "height": box[3] - box[1],
    }


def _local_frame_box(local_layout: object, frame: object | None) -> tuple[float, float, float, float] | None:
    frame_box = getattr(frame, "box", None)
    if frame_box is None:
        return None
    placement = getattr(local_layout, "origin")
    return (
        float(frame_box[0]) - placement.x,
        float(frame_box[1]) - placement.y,
        float(frame_box[2]) - placement.x,
        float(frame_box[3]) - placement.y,
    )


def _estimated_title_width(value: str, font_size: float) -> float:
    units = sum(1.0 if east_asian_width(char) in {"W", "F"} else 0.6 for char in value)
    return max(font_size, units * font_size)


def _contract_envelope(
    local_layout: object,
    frame: object | None,
    obstacles: tuple[StationLocalObstacle, ...],
    boundary_ports: tuple[StationLocalBoundaryPort, ...],
    *,
    room_label: str,
    station_title_gap: float,
    station_title_font_size: float,
) -> tuple[float, float, float, float]:
    placement = getattr(local_layout, "origin")
    boxes: list[tuple[float, float, float, float]] = [item.box for item in obstacles]
    frame_box = getattr(frame, "box", None)
    if frame_box is not None:
        boxes.append(
            (
                float(frame_box[0]) - placement.x,
                float(frame_box[1]) - placement.y,
                float(frame_box[2]) - placement.x,
                float(frame_box[3]) - placement.y,
            )
        )
        local_frame = _local_frame_box(local_layout, frame)
        if local_frame is not None:
            center_x = (local_frame[0] + local_frame[2]) / 2.0
            title_width = _estimated_title_width(room_label, station_title_font_size)
            boxes.append(
                (
                    center_x - title_width / 2.0,
                    local_frame[1] - station_title_gap - station_title_font_size,
                    center_x + title_width / 2.0,
                    local_frame[1] - station_title_gap,
                )
            )
    for port in boundary_ports:
        for point in (port.inner_point, port.frame_point, port.outer_point):
            if point is not None:
                boxes.append((point.x, point.y, point.x, point.y))
    if not boxes:
        bounds = tuple(float(value) for value in getattr(local_layout, "bounds", ()))
        if len(bounds) == 4:
            boxes.append(bounds)  # type: ignore[arg-type]
    if not boxes:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def freeze_station_local_layout_output_contracts(
    layout: LayoutResult,
    room_groups: Iterable[object],
    *,
    node_footprints: Mapping[str, object] | None = None,
    room_labels: Mapping[str, str] | None = None,
    station_title_gap: float = 8.0,
    station_title_font_size: float = 28.0,
    obstacle_clearance: float = 28.0,
) -> Mapping[str, StationLocalLayoutContract]:
    """Freeze generic station-local outputs for downstream workflow stages.

    The function is intentionally run-specific: it captures the local result
    produced from the current topology and rules.  It is also translation-free:
    changing a room's canvas placement, macro placement, or canvas normalisation
    produces the same contract.
    """

    contracts: dict[str, StationLocalLayoutContract] = {}
    for room in sorted(room_groups, key=lambda value: str(getattr(value, "room_id", ""))):
        room_id = str(getattr(room, "room_id", ""))
        if not room_id:
            continue
        local_layout = layout.room_local_layouts.get(room_id)
        if local_layout is None:
            contracts[room_id] = StationLocalLayoutContract(
                room_id=room_id,
                rule_id="missing_local_layout",
                grammar_id="missing_local_layout",
                node_positions={},
                unassigned_member_ids=tuple(
                    str(getattr(member, "node_id", ""))
                    for member in getattr(room, "members", ())
                    if str(getattr(member, "node_id", ""))
                ),
                unassigned_port_ids=tuple(
                    str(getattr(port, "port_id", ""))
                    for port in getattr(room, "boundary_ports", ())
                    if str(getattr(port, "port_id", ""))
                ),
                completion_status="incomplete",
                downstream_ready=False,
                fallback_records=(
                    {
                        "reason_code": "STATION_LOCAL_LAYOUT_NOT_PRODUCED",
                        "stage": "freeze_station_local_layout_output_contracts",
                    },
                ),
            )
            continue

        placement = local_layout.origin
        frame = layout.room_frames.get(room_id)
        anchors = {
            anchor.port_id: anchor
            for anchor in getattr(frame, "port_anchors", ())
        }
        topology_ports = tuple(getattr(room, "boundary_ports", ()))
        topology_by_id = {
            str(getattr(port, "port_id", "")): port for port in topology_ports
        }
        authoritative_order = tuple(
            port_id
            for port_id in local_layout.port_order
            if port_id in topology_by_id
        )
        remaining_order = tuple(
            str(getattr(port, "port_id", ""))
            for port in topology_ports
            if str(getattr(port, "port_id", "")) not in authoritative_order
        )
        port_order = authoritative_order + remaining_order
        boundary_ports: list[StationLocalBoundaryPort] = []
        for order, port_id in enumerate(port_order):
            port = topology_by_id[port_id]
            anchor = anchors.get(port_id)
            fallback_point = local_layout.port_positions.get(port_id)
            boundary_ports.append(
                StationLocalBoundaryPort(
                    port_id=port_id,
                    display_edge_id=str(getattr(port, "display_edge_id", "")),
                    internal_node_id=str(getattr(port, "internal_node_id", "")),
                    external_node_id=str(getattr(port, "external_node_id", "")),
                    order=order,
                    preview_kind=str(
                        getattr(anchor, "preview_kind", "line_end")
                        if anchor is not None
                        else "line_end"
                    ),
                    side=str(getattr(anchor, "side", "")) or None,
                    inner_point=(
                        _local_point(anchor.inner_point, placement)
                        if anchor is not None
                        else fallback_point
                    ),
                    frame_point=(
                        _local_point(anchor.frame_point, placement)
                        if anchor is not None
                        else None
                    ),
                    outer_point=(
                        _local_point(anchor.outer_point, placement)
                        if anchor is not None
                        else None
                    ),
                )
            )

        obstacles = tuple(
            StationLocalObstacle(
                obstacle_id=f"node:{node_id}",
                owner_node_id=node_id,
                kind="node_footprint",
                box=(
                    point.x - _layout_footprint(node_id, node_footprints)[0] / 2.0,
                    point.y - _layout_footprint(node_id, node_footprints)[1] / 2.0,
                    point.x + _layout_footprint(node_id, node_footprints)[0] / 2.0,
                    point.y + _layout_footprint(node_id, node_footprints)[1] / 2.0,
                ),
            )
            for node_id, point in sorted(local_layout.positions.items())
        )
        frozen_ports = tuple(boundary_ports)
        room_label = str((room_labels or {}).get(room_id) or room_id)
        envelope = _contract_envelope(
            local_layout,
            frame,
            obstacles,
            frozen_ports,
            room_label=room_label,
            station_title_gap=station_title_gap,
            station_title_font_size=station_title_font_size,
        )
        hard_obstacle = _local_frame_box(local_layout, frame) or envelope
        preferred_obstacle = (
            hard_obstacle[0] - obstacle_clearance,
            hard_obstacle[1] - obstacle_clearance,
            hard_obstacle[2] + obstacle_clearance,
            hard_obstacle[3] + obstacle_clearance,
        )
        fallback_records = tuple(local_layout.fallback_records)
        has_geometry = (
            bool(local_layout.positions)
            and envelope[2] >= envelope[0]
            and envelope[3] >= envelope[1]
        )
        used_for_layout = bool(local_layout.metadata.get("used_for_geometric_layout"))
        completion_status = (
            "complete"
            if has_geometry and used_for_layout and not fallback_records
            else "complete_with_fallbacks"
            if has_geometry
            else "incomplete"
        )
        contracts[room_id] = StationLocalLayoutContract(
            room_id=room_id,
            rule_id=local_layout.rule_id,
            grammar_id=local_layout.grammar_id,
            node_positions=local_layout.positions,
            bus_positions=local_layout.bus_positions,
            bay_positions=local_layout.bay_positions,
            bus_member_ids_by_bus=local_layout.bus_member_ids_by_bus,
            bay_order_by_bus=local_layout.bay_order_by_bus,
            member_order_by_bay=local_layout.member_order_by_bay,
            boundary_ports=frozen_ports,
            obstacles=obstacles,
            envelope=envelope,
            placement_envelope=envelope,
            hard_obstacle=hard_obstacle,
            preferred_obstacle=preferred_obstacle,
            unassigned_member_ids=tuple(
                sorted(local_layout.unassigned_member_positions)
            ),
            unassigned_port_ids=tuple(
                sorted(local_layout.unassigned_port_positions)
            ),
            completion_status=completion_status,
            downstream_ready=has_geometry,
            fallback_records=fallback_records,
        )
    return MappingProxyType(dict(sorted(contracts.items())))
