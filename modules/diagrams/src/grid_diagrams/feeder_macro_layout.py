"""Deterministic feeder-level placement of rigid room and atomic macro nodes.

The coordinate-free feeder skeleton decides ordering and branch ownership.  This
module assigns grid-aligned translations to whole display blocks; it never
changes room-local geometry or topology.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, isfinite
from types import MappingProxyType
from typing import Mapping

from .feeder_band_layout import FeederBandPlan, FeederBandStrip, build_feeder_band_plan
from .layout import BoundaryPortAnchor, LayoutResult, Point, RoomFrame
from .layout_graph import (
    FeederLayoutGraph,
    FeederSkeletonGraph,
    SerialCorridor,
)
from .station_local_contract import StationLocalLayoutContract


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class MacroLayoutConfig:
    grid: float = 20.0
    node_gap: float = 120.0
    component_gap: float = 240.0
    canvas_margin: float = 160.0
    obstacle_clearance: float = 28.0
    route_track_gap: float = 16.0
    boundary_port_outer_stub: float = 12.0
    ordinary_port_bank_distance: float = 42.0
    ordinary_port_bank_gap: float = 28.0
    branch_port_bank_distance: float = 56.0
    branch_port_bank_gap: float = 42.0
    band_gap_y: float = 100.0
    band_interval_gap_x: float = 40.0
    preferred_content_aspect: float = 1.4138

    def __post_init__(self) -> None:
        if min(
            self.grid,
            self.node_gap,
            self.component_gap,
            self.canvas_margin,
            self.route_track_gap,
            self.boundary_port_outer_stub,
            self.ordinary_port_bank_distance,
            self.ordinary_port_bank_gap,
            self.branch_port_bank_distance,
            self.branch_port_bank_gap,
            self.band_gap_y,
            self.band_interval_gap_x,
            self.preferred_content_aspect,
        ) <= 0.0:
            raise ValueError("macro layout spacing values must be positive")
        if self.obstacle_clearance < 0.0:
            raise ValueError("macro obstacle clearance must not be negative")


@dataclass(frozen=True)
class MacroPlacement:
    translation: Point
    envelope: Box
    component_root_id: str
    role: str = "backbone"

    def __post_init__(self) -> None:
        if not self.component_root_id or not self.role:
            raise ValueError("macro placements require component and role")
        if len(self.envelope) != 4 or not all(isfinite(value) for value in self.envelope):
            raise ValueError("macro placement envelope must be finite")
        if self.envelope[0] > self.envelope[2] or self.envelope[1] > self.envelope[3]:
            raise ValueError("macro placement envelope is inverted")


@dataclass(frozen=True)
class MacroLayoutFallback:
    scope_id: str
    reason_code: str


@dataclass(frozen=True)
class FeederMacroLayoutResult:
    source_display_graph_id: str
    placements: Mapping[str, MacroPlacement]
    component_bounds: Mapping[str, Box]
    component_routing_bounds: Mapping[str, Box]
    cross_link_sides: Mapping[str, str]
    canvas_bounds: Box
    fallback_records: tuple[MacroLayoutFallback, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_display_graph_id:
            raise ValueError("macro layout requires its source display graph")
        object.__setattr__(self, "placements", MappingProxyType(dict(self.placements)))
        object.__setattr__(
            self, "component_bounds", MappingProxyType(dict(self.component_bounds))
        )
        object.__setattr__(
            self,
            "component_routing_bounds",
            MappingProxyType(dict(self.component_routing_bounds)),
        )
        object.__setattr__(
            self, "cross_link_sides", MappingProxyType(dict(self.cross_link_sides))
        )
        object.__setattr__(self, "fallback_records", tuple(self.fallback_records))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if len(self.canvas_bounds) != 4 or not all(
            isfinite(value) for value in self.canvas_bounds
        ):
            raise ValueError("macro layout canvas bounds must be finite")

    def to_metadata(self) -> dict[str, object]:
        return {
            "source_display_graph_id": self.source_display_graph_id,
            "placement_count": len(self.placements),
            "component_count": len(self.component_bounds),
            "cross_link_side_count": len(self.cross_link_sides),
            "canvas_bounds": list(self.canvas_bounds),
            "placements": {
                node_id: {
                    "translation": {
                        "x": placement.translation.x,
                        "y": placement.translation.y,
                    },
                    "envelope": list(placement.envelope),
                    "component_root_id": placement.component_root_id,
                    "role": placement.role,
                }
                for node_id, placement in sorted(self.placements.items())
            },
            "cross_link_sides": dict(sorted(self.cross_link_sides.items())),
            "component_routing_bounds": {
                root_id: list(bounds)
                for root_id, bounds in sorted(self.component_routing_bounds.items())
            },
            "fallback_records": [
                {
                    "scope_id": record.scope_id,
                    "reason_code": record.reason_code,
                }
                for record in self.fallback_records
            ],
            **dict(self.metadata),
        }


def _ceil_to_grid(value: float, grid: float) -> float:
    return ceil((value - 1e-9) / grid) * grid


def _round_to_grid(value: float, grid: float) -> float:
    return round(value / grid) * grid


def _translate_box(box: Box, dx: float, dy: float) -> Box:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _box_union(boxes: tuple[Box, ...]) -> Box:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _coerce_footprint(value: object | None) -> tuple[float, float]:
    if isinstance(value, Mapping):
        width = value.get("width", 36.0)
        height = value.get("height", 36.0)
    elif value is not None:
        try:
            width, height = value  # type: ignore[misc]
        except (TypeError, ValueError):
            width = height = 36.0
    else:
        width = height = 36.0
    try:
        result = (float(width), float(height))
    except (TypeError, ValueError):
        result = (36.0, 36.0)
    return (
        result[0] if result[0] > 0.0 else 36.0,
        result[1] if result[1] > 0.0 else 36.0,
    )


def _source_envelopes(
    graph: FeederLayoutGraph,
    layout: LayoutResult,
    node_footprints: Mapping[str, object] | None,
    station_contracts: Mapping[str, StationLocalLayoutContract] | None = None,
) -> dict[str, Box]:
    envelopes: dict[str, Box] = {}
    for macro in graph.room_macros:
        contract = (station_contracts or {}).get(macro.room_id)
        if contract is not None and contract.downstream_ready:
            local = layout.room_local_layouts.get(macro.room_id)
            if local is None:
                raise ValueError(f"room macro {macro.node_id!r} has no local placement")
            envelopes[macro.node_id] = _translate_box(
                contract.placement_envelope,
                local.origin.x,
                local.origin.y,
            )
            continue
        frame = layout.room_frames.get(macro.room_id)
        if frame is not None:
            envelopes[macro.node_id] = frame.box
            continue
        local = layout.room_local_layouts.get(macro.room_id)
        if local is None:
            raise ValueError(f"room macro {macro.node_id!r} has no local envelope")
        envelopes[macro.node_id] = _translate_box(
            local.bounds,
            local.origin.x,
            local.origin.y,
        )
    for node in graph.atomic_nodes:
        point = layout.positions.get(node.node_id)
        if point is None:
            raise ValueError(f"atomic macro node {node.node_id!r} has no position")
        width, height = _coerce_footprint((node_footprints or {}).get(node.node_id))
        envelopes[node.node_id] = (
            point.x - width / 2.0,
            point.y - height / 2.0,
            point.x + width / 2.0,
            point.y + height / 2.0,
        )
    expected = set(graph.source_display_node_ids)
    represented = set(graph.member_to_macro) | {node.node_id for node in graph.atomic_nodes}
    if represented != expected:
        raise ValueError("feeder macro input does not cover every display node")
    return envelopes


def _oriented_corridor_nodes(
    corridor: SerialCorridor,
    start_anchor_id: str,
) -> tuple[str, ...]:
    if corridor.start_anchor_id == start_anchor_id:
        return (*corridor.member_node_ids, corridor.end_anchor_id)
    if corridor.end_anchor_id == start_anchor_id:
        return (*reversed(corridor.member_node_ids), corridor.start_anchor_id)
    raise ValueError(
        f"corridor {corridor.corridor_id!r} is not incident to {start_anchor_id!r}"
    )


def _dynamic_gap_x(settings: MacroLayoutConfig, reserved_tracks: int = 1) -> float:
    return _ceil_to_grid(
        max(
            settings.node_gap,
            2.0 * settings.obstacle_clearance
            + max(0, reserved_tracks) * settings.route_track_gap,
        ),
        settings.grid,
    )


def _dynamic_gap_y(settings: MacroLayoutConfig, reserved_tracks: int = 1) -> float:
    return _ceil_to_grid(
        max(
            settings.band_gap_y,
            2.0 * settings.obstacle_clearance
            + max(0, reserved_tracks) * settings.route_track_gap,
        ),
        settings.grid,
    )


@dataclass
class _BandState:
    index: int
    intervals: list[Box]
    node_ids: list[str]
    height: float
    capacity_right: float


@dataclass(frozen=True)
class _BoundaryAttachment:
    atomic_node_id: str
    room_macro_id: str
    port_id: str
    side: str
    anchor: BoundaryPortAnchor
    display_edge_id: str


def _strip_span(
    strip: FeederBandStrip,
    source_boxes: Mapping[str, Box],
    settings: MacroLayoutConfig,
) -> float:
    widths = [source_boxes[node_id][2] - source_boxes[node_id][0] for node_id in strip.node_ids]
    return sum(widths) + _dynamic_gap_x(settings) * max(0, len(widths) - 1)


def _place_horizontal_strip(
    strip: FeederBandStrip,
    root_id: str,
    source_boxes: Mapping[str, Box],
    settings: MacroLayoutConfig,
    left: float,
) -> tuple[dict[str, MacroPlacement], Box]:
    placements: dict[str, MacroPlacement] = {}
    cursor = left
    role = "backbone" if strip.role == "root" else "branch"
    for node_id in strip.node_ids:
        source_box = source_boxes[node_id]
        dx = _ceil_to_grid(cursor - source_box[0], settings.grid)
        envelope = _translate_box(source_box, dx, 0.0)
        placements[node_id] = MacroPlacement(
            translation=Point(dx, 0.0),
            envelope=envelope,
            component_root_id=root_id,
            role=role,
        )
        cursor = envelope[2] + _dynamic_gap_x(settings)
    bounds = _box_union(tuple(item.envelope for item in placements.values()))
    return placements, bounds


def _interval_is_available(
    intervals: list[Box],
    candidate: Box,
    settings: MacroLayoutConfig,
) -> bool:
    gap = settings.band_interval_gap_x
    return all(
        candidate[2] + gap <= interval[0]
        or interval[2] + gap <= candidate[0]
        for interval in intervals
    )


def _new_band_index(bands: Mapping[int, _BandState]) -> int:
    top_count = sum(1 for index in bands if index < 0)
    bottom_count = sum(1 for index in bands if index > 0)
    return -(top_count + 1) if top_count <= bottom_count else bottom_count + 1


def _band_centers(
    bands: Mapping[int, _BandState],
    settings: MacroLayoutConfig,
) -> dict[int, float]:
    centers = {0: 0.0}
    cursor = -bands[0].height / 2.0
    for index in sorted((item for item in bands if item < 0), reverse=True):
        cursor -= settings.band_gap_y + bands[index].height / 2.0
        centers[index] = cursor
        cursor -= bands[index].height / 2.0
    cursor = bands[0].height / 2.0
    for index in sorted(item for item in bands if item > 0):
        cursor += settings.band_gap_y + bands[index].height / 2.0
        centers[index] = cursor
        cursor += bands[index].height / 2.0
    return centers


def _place_tree_bands(
    root_id: str,
    plan: FeederBandPlan,
    source_boxes: Mapping[str, Box],
    settings: MacroLayoutConfig,
) -> tuple[dict[str, MacroPlacement], int]:
    strip_by_id = {strip.strip_id: strip for strip in plan.strips}
    strip_ids = plan.tree_strip_ids_by_component[root_id]
    root_strip = strip_by_id[strip_ids[0]]
    placements, root_bounds = _place_horizontal_strip(
        root_strip, root_id, source_boxes, settings, 0.0
    )
    root_height = max(
        source_boxes[node_id][3] - source_boxes[node_id][1]
        for node_id in root_strip.node_ids
    )
    bands: dict[int, _BandState] = {
        0: _BandState(0, [root_bounds], list(root_strip.node_ids), root_height, root_bounds[2])
    }
    node_to_band = {node_id: 0 for node_id in root_strip.node_ids}
    branch_strips = [strip_by_id[strip_id] for strip_id in strip_ids[1:]]
    max_branch_span = max(
        (_strip_span(strip, source_boxes, settings) for strip in branch_strips),
        default=0.0,
    )
    target_right = root_bounds[2]
    interval_slack = max_branch_span + settings.band_interval_gap_x

    for strip in branch_strips:
        if strip.parent_node_id not in placements:
            raise ValueError(
                f"branch strip {strip.strip_id!r} has an unplaced parent"
            )
        parent_id = strip.parent_node_id
        parent_band = node_to_band[parent_id]
        preferred_left = placements[parent_id].envelope[2] + _dynamic_gap_x(settings)
        candidate_indices = sorted(
            (index for index in bands if index != 0),
            key=lambda index: (
                0 if index == parent_band else 1,
                abs(index - parent_band),
                abs(index),
                index > 0,
            ),
        )
        chosen: tuple[int, dict[str, MacroPlacement], Box] | None = None
        for band_index in candidate_indices:
            band = bands[band_index]
            trial, trial_bounds = _place_horizontal_strip(
                strip, root_id, source_boxes, settings, preferred_left
            )
            continues_parent_strip = band_index == parent_band and parent_band != 0
            if not _interval_is_available(band.intervals, trial_bounds, settings):
                continue
            if continues_parent_strip or trial_bounds[2] <= band.capacity_right + 1e-6:
                chosen = (band_index, trial, trial_bounds)
                break
        if chosen is None:
            band_index = _new_band_index(bands)
            trial, trial_bounds = _place_horizontal_strip(
                strip, root_id, source_boxes, settings, preferred_left
            )
            band_height = max(
                source_boxes[node_id][3] - source_boxes[node_id][1]
                for node_id in strip.node_ids
            )
            bands[band_index] = _BandState(
                band_index,
                [],
                [],
                band_height,
                max(target_right, trial_bounds[2]) + interval_slack,
            )
            chosen = (band_index, trial, trial_bounds)
        band_index, strip_placements, strip_bounds = chosen
        band = bands[band_index]
        band.intervals.append(strip_bounds)
        band.node_ids.extend(strip.node_ids)
        band.height = max(
            band.height,
            max(
                source_boxes[node_id][3] - source_boxes[node_id][1]
                for node_id in strip.node_ids
            ),
        )
        if band_index == parent_band and parent_band != 0:
            band.capacity_right = max(band.capacity_right, strip_bounds[2])
        placements.update(strip_placements)
        node_to_band.update({node_id: band_index for node_id in strip.node_ids})

    centers = _band_centers(bands, settings)
    for node_id, placement in tuple(placements.items()):
        source_box = source_boxes[node_id]
        center_y = (source_box[1] + source_box[3]) / 2.0
        dy = _round_to_grid(centers[node_to_band[node_id]] - center_y, settings.grid)
        placements[node_id] = _shift_placement(placement, 0.0, dy)
    return placements, len(bands)


def _shift_placement(placement: MacroPlacement, dx: float, dy: float) -> MacroPlacement:
    return replace(
        placement,
        translation=Point(
            placement.translation.x + dx,
            placement.translation.y + dy,
        ),
        envelope=_translate_box(placement.envelope, dx, dy),
    )


def _boxes_overlap(left: Box, right: Box) -> bool:
    return not (
        left[2] <= right[0]
        or right[2] <= left[0]
        or left[3] <= right[1]
        or right[3] <= left[1]
    )


def _room_boundary_leaf_attachments(
    graph: FeederLayoutGraph,
    source_layout: LayoutResult,
) -> tuple[_BoundaryAttachment, ...]:
    """Select only unambiguous degree-one nodes attached directly to a room port."""

    atomic_ids = {node.node_id for node in graph.atomic_nodes}
    room_by_macro = {macro.node_id: macro for macro in graph.room_macros}
    degree = {node_id: 0 for node_id in atomic_ids}
    for edge in graph.edges:
        if edge.source in degree:
            degree[edge.source] += 1
        if edge.target in degree:
            degree[edge.target] += 1

    attachments: list[_BoundaryAttachment] = []
    for edge in sorted(graph.edges, key=lambda item: item.display_edge_id):
        if edge.relation_role != "room_boundary":
            continue
        source_is_room = edge.source in room_by_macro
        target_is_room = edge.target in room_by_macro
        if source_is_room == target_is_room:
            continue
        room_macro_id = edge.source if source_is_room else edge.target
        atomic_node_id = edge.target if source_is_room else edge.source
        if atomic_node_id not in atomic_ids or degree[atomic_node_id] != 1:
            continue
        port_id = edge.source_port_id if source_is_room else edge.target_port_id
        if not port_id:
            continue
        macro = room_by_macro[room_macro_id]
        macro_port = next(
            (port for port in macro.ports if port.port_id == port_id),
            None,
        )
        if (
            macro_port is None
            or macro_port.external_node_id != atomic_node_id
            or macro_port.display_edge_id != edge.display_edge_id
        ):
            continue
        frame = source_layout.room_frames.get(macro.room_id)
        if frame is None:
            continue
        anchor = next(
            (item for item in frame.port_anchors if item.port_id == port_id),
            None,
        )
        if anchor is None or anchor.side not in {"top", "bottom", "left", "right"}:
            continue
        attachments.append(
            _BoundaryAttachment(
                atomic_node_id=atomic_node_id,
                room_macro_id=room_macro_id,
                port_id=port_id,
                side=anchor.side,
                anchor=anchor,
                display_edge_id=edge.display_edge_id,
            )
        )
    return tuple(attachments)


def _place_room_boundary_leaf_banks(
    graph: FeederLayoutGraph,
    source_layout: LayoutResult,
    source_boxes: Mapping[str, Box],
    placements: dict[str, MacroPlacement],
    settings: MacroLayoutConfig,
) -> int:
    """Move terminal room-boundary nodes into compact outward-facing port banks."""

    candidates = tuple(
        item
        for item in _room_boundary_leaf_attachments(graph, source_layout)
        if item.atomic_node_id in placements and item.room_macro_id in placements
    )
    if not candidates:
        return 0

    candidate_ids = {item.atomic_node_id for item in candidates}
    occupied = [
        placement.envelope
        for node_id, placement in placements.items()
        if node_id not in candidate_ids
    ]
    grouped: dict[tuple[str, str, float, float], list[_BoundaryAttachment]] = {}
    for item in candidates:
        key = (
            item.room_macro_id,
            item.side,
            round(item.anchor.outer_point.x, 6),
            round(item.anchor.outer_point.y, 6),
        )
        grouped.setdefault(key, []).append(item)

    placed_count = 0
    for group_key in sorted(grouped):
        group = sorted(
            grouped[group_key],
            key=lambda item: (item.display_edge_id, item.atomic_node_id),
        )
        radial_sizes = [
            (
                source_boxes[item.atomic_node_id][2]
                - source_boxes[item.atomic_node_id][0]
                if item.side in {"left", "right"}
                else source_boxes[item.atomic_node_id][3]
                - source_boxes[item.atomic_node_id][1]
            )
            for item in group
        ]
        tangential_sizes = [
            (
                source_boxes[item.atomic_node_id][3]
                - source_boxes[item.atomic_node_id][1]
                if item.side in {"left", "right"}
                else source_boxes[item.atomic_node_id][2]
                - source_boxes[item.atomic_node_id][0]
            )
            for item in group
        ]
        radial_step = max(settings.ordinary_port_bank_gap, *radial_sizes)
        tangential_step = max(settings.ordinary_port_bank_gap, *tangential_sizes) + 4.0
        for rank, item in enumerate(group):
            owner = placements[item.room_macro_id]
            source_box = source_boxes[item.atomic_node_id]
            source_center_x = (source_box[0] + source_box[2]) / 2.0
            source_center_y = (source_box[1] + source_box[3]) / 2.0
            anchor = Point(
                item.anchor.outer_point.x + owner.translation.x,
                item.anchor.outer_point.y + owner.translation.y,
            )
            radial_distance = settings.ordinary_port_bank_distance + rank * radial_step
            target_center_x = anchor.x
            target_center_y = anchor.y
            tangential_offset = 0.0
            if len(group) > 1:
                tangential_offset = (
                    (-1.0 if rank % 2 == 0 else 1.0)
                    * (rank // 2 + 1)
                    * tangential_step
                )
            if item.side == "top":
                target_center_y -= radial_distance
                target_center_x += tangential_offset
            elif item.side == "bottom":
                target_center_y += radial_distance
                target_center_x += tangential_offset
            elif item.side == "left":
                target_center_x -= radial_distance
                target_center_y += tangential_offset
            else:
                target_center_x += radial_distance
                target_center_y += tangential_offset

            placement: MacroPlacement | None = None
            for collision_round in range(128):
                extra = collision_round * radial_step
                center_x = target_center_x
                center_y = target_center_y
                if item.side == "top":
                    center_y -= extra
                elif item.side == "bottom":
                    center_y += extra
                elif item.side == "left":
                    center_x -= extra
                else:
                    center_x += extra
                dx = center_x - source_center_x
                dy = center_y - source_center_y
                envelope = _translate_box(source_box, dx, dy)
                if any(_boxes_overlap(envelope, other) for other in occupied):
                    continue
                placement = MacroPlacement(
                    translation=Point(dx, dy),
                    envelope=envelope,
                    component_root_id=owner.component_root_id,
                    role="boundary_attachment",
                )
                break
            if placement is None:
                continue
            placements[item.atomic_node_id] = placement
            occupied.append(placement.envelope)
            placed_count += 1
    return placed_count


def deterministic_feeder_macro_layout(
    graph: FeederLayoutGraph,
    skeleton: FeederSkeletonGraph,
    source_layout: LayoutResult,
    *,
    node_footprints: Mapping[str, object] | None = None,
    config: MacroLayoutConfig | None = None,
    station_contracts: Mapping[str, StationLocalLayoutContract] | None = None,
    profile: object | None = None,
) -> FeederMacroLayoutResult:
    """Place feeder trees and cross-link rows from measured rigid envelopes."""

    if graph.source_display_graph_id != skeleton.source_display_graph_id:
        raise ValueError("feeder layout graph and skeleton do not share a source")
    if set(skeleton.source_layout_node_ids) != {
        *(node.node_id for node in graph.atomic_nodes),
        *(macro.node_id for macro in graph.room_macros),
    }:
        raise ValueError("feeder skeleton does not cover the layout graph")
    settings = config or MacroLayoutConfig(
        grid=float(getattr(profile, "macro_grid", 20.0)),
        node_gap=float(getattr(profile, "macro_node_gap_x", 120.0)),
        component_gap=float(getattr(profile, "component_gap", 240.0)),
        canvas_margin=float(getattr(profile, "canvas_margin", 160.0)),
        obstacle_clearance=float(getattr(profile, "obstacle_clearance", 28.0)),
        route_track_gap=float(getattr(profile, "route_track_gap", 16.0)),
        boundary_port_outer_stub=float(
            getattr(profile, "boundary_port_outer_stub", 12.0)
        ),
        ordinary_port_bank_distance=float(
            getattr(profile, "ordinary_port_bank_distance", 42.0)
        ),
        ordinary_port_bank_gap=float(
            getattr(profile, "ordinary_port_bank_gap", 28.0)
        ),
        branch_port_bank_distance=float(
            getattr(profile, "branch_port_bank_distance", 56.0)
        ),
        branch_port_bank_gap=float(
            getattr(profile, "branch_port_bank_gap", 42.0)
        ),
        band_gap_y=float(getattr(profile, "band_gap_y", 100.0)),
        band_interval_gap_x=float(
            getattr(profile, "band_interval_gap_x", 40.0)
        ),
        preferred_content_aspect=float(
            getattr(profile, "preferred_content_aspect", 1.4138)
        ),
    )
    source_boxes = _source_envelopes(
        graph,
        source_layout,
        node_footprints,
        station_contracts,
    )
    unpacked_components: dict[str, dict[str, MacroPlacement]] = {}
    cross_link_sides: dict[str, str] = {}
    corridor_by_id = {
        corridor.corridor_id: corridor for corridor in skeleton.corridors
    }
    band_plan = build_feeder_band_plan(
        graph,
        skeleton,
        node_envelopes=source_boxes,
    )

    fallback_records: list[MacroLayoutFallback] = []
    band_count = 0
    boundary_attachment_count = 0
    for root_id in skeleton.component_roots:
        component_placements, component_band_count = _place_tree_bands(
            root_id,
            band_plan,
            source_boxes,
            settings,
        )
        band_count += component_band_count
        tree_bounds = _box_union(
            tuple(placement.envelope for placement in component_placements.values())
        )
        top_cursor = tree_bounds[1] - settings.obstacle_clearance
        bottom_cursor = tree_bounds[3] + settings.obstacle_clearance
        top_row_count = 0
        bottom_row_count = 0
        component_cross_links = tuple(
            sorted(
                (
                    link
                    for link in skeleton.cross_links
                    if link.component_root_id == root_id
                ),
                key=lambda item: item.cross_link_id,
            )
        )
        for index, link in enumerate(component_cross_links):
            source = component_placements.get(link.source_anchor_id)
            target = component_placements.get(link.target_anchor_id)
            if source is None or target is None:
                raise ValueError(
                    f"cross link {link.cross_link_id!r} has an unplaced anchor"
                )
            side = -1 if index % 2 == 0 else 1
            if side < 0:
                top_row_count += 1
            else:
                bottom_row_count += 1
            cross_link_sides[link.cross_link_id] = "top" if side < 0 else "bottom"
            corridor = corridor_by_id[link.corridor_id]
            member_ids = _oriented_corridor_nodes(
                corridor,
                link.source_anchor_id,
            )[:-1]
            if not member_ids:
                continue
            member_heights = {
                node_id: source_boxes[node_id][3] - source_boxes[node_id][1]
                for node_id in member_ids
            }
            row_height = max(member_heights.values())
            if side < 0:
                row_center_y = top_cursor - row_height / 2.0
                top_cursor -= row_height + _dynamic_gap_y(settings)
            else:
                row_center_y = bottom_cursor + row_height / 2.0
                bottom_cursor += row_height + _dynamic_gap_y(settings)
            source_center_x = (source.envelope[0] + source.envelope[2]) / 2.0
            target_center_x = (target.envelope[0] + target.envelope[2]) / 2.0
            widths = {
                node_id: source_boxes[node_id][2] - source_boxes[node_id][0]
                for node_id in member_ids
            }
            member_gap = _dynamic_gap_x(settings)
            required_width = sum(widths.values())
            required_width += member_gap * (len(member_ids) - 1)
            interval_left = min(source_center_x, target_center_x)
            interval_right = max(source_center_x, target_center_x)
            start_left = interval_left + max(
                0.0,
                (interval_right - interval_left - required_width) / 2.0,
            )
            ordered_member_ids = (
                member_ids
                if source_center_x <= target_center_x
                else tuple(reversed(member_ids))
            )
            desired_left_by_node: dict[str, float] = {}
            cursor = start_left
            for node_id in ordered_member_ids:
                desired_left_by_node[node_id] = cursor
                cursor += widths[node_id] + member_gap
            for node_id in member_ids:
                source_box = source_boxes[node_id]
                dx = _ceil_to_grid(
                    desired_left_by_node[node_id] - source_box[0],
                    settings.grid,
                )
                dy = _round_to_grid(
                    row_center_y - (source_box[1] + source_box[3]) / 2.0,
                    settings.grid,
                )
                component_placements[node_id] = MacroPlacement(
                    translation=Point(dx, dy),
                    envelope=_translate_box(source_box, dx, dy),
                    component_root_id=root_id,
                    role="cross_link",
                )

        boundary_attachment_count += _place_room_boundary_leaf_banks(
            graph,
            source_layout,
            source_boxes,
            component_placements,
            settings,
        )
        stable_component_placements = tuple(sorted(component_placements.items()))
        for placement_index, (node_id, placement) in enumerate(
            stable_component_placements
        ):
            for other_id, other in stable_component_placements[placement_index + 1 :]:
                if _boxes_overlap(placement.envelope, other.envelope):
                    raise RuntimeError(
                        f"macro collision between {node_id!r} and {other_id!r}"
                    )
        unpacked_components[root_id] = component_placements

    placements: dict[str, MacroPlacement] = {}
    component_bounds: dict[str, Box] = {}
    component_routing_bounds: dict[str, Box] = {}
    cursor_x = settings.canvas_margin
    for root_id in skeleton.component_roots:
        component_placements = unpacked_components[root_id]
        bounds = _box_union(
            tuple(placement.envelope for placement in component_placements.values())
        )
        shift_x = _ceil_to_grid(cursor_x - bounds[0], settings.grid)
        shift_y = _ceil_to_grid(settings.canvas_margin - bounds[1], settings.grid)
        packed = {
            node_id: _shift_placement(placement, shift_x, shift_y)
            for node_id, placement in component_placements.items()
        }
        packed_bounds = _box_union(
            tuple(placement.envelope for placement in packed.values())
        )
        packed_routing_bounds = packed_bounds
        placements.update(packed)
        component_bounds[root_id] = packed_bounds
        component_routing_bounds[root_id] = packed_routing_bounds
        cursor_x = packed_routing_bounds[2] + settings.component_gap

    if set(placements) != set(skeleton.source_layout_node_ids):
        missing = sorted(set(skeleton.source_layout_node_ids) - set(placements))
        raise ValueError(f"macro layout did not place every layout node: {missing}")
    if component_routing_bounds:
        canvas = _box_union(tuple(component_routing_bounds.values()))
        canvas_bounds = (
            0.0,
            0.0,
            canvas[2] + settings.canvas_margin,
            canvas[3] + settings.canvas_margin,
        )
    else:
        canvas_bounds = (
            0.0,
            0.0,
            max(source_layout.width, settings.canvas_margin * 2.0),
            max(source_layout.height, settings.canvas_margin * 2.0),
        )
    return FeederMacroLayoutResult(
        source_display_graph_id=graph.source_display_graph_id,
        placements=placements,
        component_bounds=component_bounds,
        component_routing_bounds=component_routing_bounds,
        cross_link_sides=cross_link_sides,
        canvas_bounds=canvas_bounds,
        fallback_records=tuple(fallback_records),
        metadata={
            "algorithm": "deterministic_feeder_band_macro_v1",
            "grid": settings.grid,
            "macro_node_gap_x": settings.node_gap,
            "band_gap_y": settings.band_gap_y,
            "band_interval_gap_x": settings.band_interval_gap_x,
            "preferred_content_aspect": settings.preferred_content_aspect,
            "obstacle_clearance": settings.obstacle_clearance,
            "route_track_gap": settings.route_track_gap,
            "placement_basis": "topology_aware_horizontal_strips",
            "boundary_attachment_basis": "degree_one_room_boundary_port_bank",
            "boundary_attachment_count": boundary_attachment_count,
            "band_count": band_count,
            "band_plan_tree_strip_count": band_plan.metadata["tree_strip_count"],
            "band_plan_cross_link_strip_count": band_plan.metadata[
                "cross_link_strip_count"
            ],
            "branch_count": len(skeleton.branches),
            "cross_link_count": len(skeleton.cross_links),
            "component_count": len(skeleton.component_roots),
        },
    )


def _translate_frame(frame: RoomFrame, dx: float, dy: float) -> RoomFrame:
    def shift(point: Point) -> Point:
        return Point(point.x + dx, point.y + dy)

    return RoomFrame(
        room_id=frame.room_id,
        box=_translate_box(frame.box, dx, dy),
        interior=_translate_box(frame.interior, dx, dy),
        port_anchors=tuple(
            BoundaryPortAnchor(
                port_id=anchor.port_id,
                room_id=anchor.room_id,
                inner_point=shift(anchor.inner_point),
                frame_point=shift(anchor.frame_point),
                outer_point=shift(anchor.outer_point),
                side=anchor.side,
                display_edge_id=anchor.display_edge_id,
                internal_node_id=anchor.internal_node_id,
                preview_kind=anchor.preview_kind,
            )
            for anchor in frame.port_anchors
        ),
    )


def apply_feeder_macro_layout(
    source_layout: LayoutResult,
    graph: FeederLayoutGraph,
    macro_layout: FeederMacroLayoutResult,
) -> LayoutResult:
    """Apply macro translations without changing any room-local coordinates."""

    if macro_layout.source_display_graph_id != graph.source_display_graph_id:
        raise ValueError("macro placement does not belong to the feeder layout graph")
    expected_layout_ids = {
        *(node.node_id for node in graph.atomic_nodes),
        *(macro.node_id for macro in graph.room_macros),
    }
    if set(macro_layout.placements) != expected_layout_ids:
        raise ValueError("macro placement keys do not match feeder layout nodes")

    positions = dict(source_layout.positions)
    room_offsets: dict[str, Point] = {}
    for macro in graph.room_macros:
        offset = macro_layout.placements[macro.node_id].translation
        room_offsets[macro.room_id] = offset
        for member_id in macro.member_node_ids:
            point = positions[member_id]
            positions[member_id] = Point(point.x + offset.x, point.y + offset.y)
    for node in graph.atomic_nodes:
        offset = macro_layout.placements[node.node_id].translation
        point = positions[node.node_id]
        positions[node.node_id] = Point(point.x + offset.x, point.y + offset.y)

    room_local_layouts = {
        room_id: replace(
            local,
            origin=Point(
                local.origin.x + room_offsets.get(room_id, Point(0.0, 0.0)).x,
                local.origin.y + room_offsets.get(room_id, Point(0.0, 0.0)).y,
            ),
        )
        for room_id, local in source_layout.room_local_layouts.items()
    }
    room_frames = {
        room_id: _translate_frame(
            frame,
            room_offsets.get(room_id, Point(0.0, 0.0)).x,
            room_offsets.get(room_id, Point(0.0, 0.0)).y,
        )
        for room_id, frame in source_layout.room_frames.items()
    }
    metadata = dict(source_layout.metadata)
    metadata["feeder_macro_layout"] = macro_layout.to_metadata()
    return LayoutResult(
        kind="deterministic_feeder_macro",
        positions=positions,
        layers=source_layout.layers,
        width=macro_layout.canvas_bounds[2],
        height=macro_layout.canvas_bounds[3],
        metadata=metadata,
        room_local_layouts=room_local_layouts,
        room_frames=room_frames,
    )


__all__ = [
    "FeederMacroLayoutResult",
    "MacroLayoutConfig",
    "MacroLayoutFallback",
    "MacroPlacement",
    "apply_feeder_macro_layout",
    "deterministic_feeder_macro_layout",
]
