"""Data-driven drawing-rule objects for the task-2.3.1 single-line view.

The rule layer constrains presentation only.  It consumes ``DisplayGraph``
objects and their topology-derived room/bus/bay/skeleton abstractions; it does
not change ``DiagramSpec`` evidence or invent electrical connectivity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from collections import deque
from typing import Iterable, Mapping
from unicodedata import east_asian_width

from .diagrams import (
    BayGroup,
    BusGroup,
    DiagramEdge,
    DiagramNode,
    DisplayGraph,
    RoomGroup,
    build_bus_bay_groups,
)
from .symbols import SVG_FAMILY_BY_KEY, resolve_symbol, resolve_symbol_key


DRAWING_RULE_SCHEMA_VERSION = "1.0.0"
DEFAULT_ROOM_ROUTE_CONSTRAINT_ID = "room_boundary_hard_route_v1"
# Official SVG connection lines use a 1:1 dash/gap pattern in the source
# coordinate system.  The station-template layout uses ten layout units for
# one model-SVG unit (for example, 0.1 -> 1.0 stroke width), so the same
# visual pattern must be converted to 10:10 rather than copied as literal
# 1:1 layout-unit lengths.
OFFICIAL_CONNECTION_DASH_RATIO = (1.0, 1.0)
OFFICIAL_SVG_TO_STATION_LAYOUT_SCALE = 10.0
STATION_BOUNDARY_PREVIEW_DASHARRAY = tuple(
    value * OFFICIAL_SVG_TO_STATION_LAYOUT_SCALE
    for value in OFFICIAL_CONNECTION_DASH_RATIO
)
_BUSBAR_CODE = "1710"
_TRANSFORMER_CODE = "1703"


def _frozen_mapping(values: Mapping[str, object] | None) -> Mapping[str, object]:
    return MappingProxyType(dict(values or {}))


def _node_type_code(node: DiagramNode) -> str:
    return str(node.attributes.get("equipment_type_code") or "")


@dataclass(frozen=True)
class FallbackRecord:
    """Auditable record of one conservative drawing-rule fallback."""

    scope: str
    object_id: str
    rule_id: str
    reason: str
    fallback: str
    source_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all((self.scope, self.object_id, self.rule_id, self.reason, self.fallback)):
            raise ValueError("fallback records require complete audit fields")
        object.__setattr__(self, "source_ids", tuple(self.source_ids))

    def to_metadata(self) -> dict[str, object]:
        return {
            "scope": self.scope,
            "object_id": self.object_id,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "fallback": self.fallback,
            "source_ids": list(self.source_ids),
        }


@dataclass(frozen=True)
class RuleRecord:
    """Human-readable provenance and strength of one drawing rule."""

    rule_id: str
    scope: str
    authority: str
    strength: str
    applies_when: str
    preferred_result: str
    exceptions: tuple[str, ...] = ()
    evidence_examples: tuple[str, ...] = ()

    def to_metadata(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "scope": self.scope,
            "authority": self.authority,
            "strength": self.strength,
            "applies_when": self.applies_when,
            "preferred_result": self.preferred_result,
            "exceptions": list(self.exceptions),
            "evidence_examples": list(self.evidence_examples),
        }


@dataclass(frozen=True)
class GlobalStyleProfile:
    """Stable visual constants shared by every 2.3.1 drawing."""

    profile_id: str = "model_svg_station_template_v3"
    canvas_background: str = "#ffffff"
    edge_stroke: str = "#b94842"
    edge_stroke_width: float = 1.2
    node_fill: str = "#ffffff"
    node_stroke: str = "#b94842"
    node_stroke_width: float = 1.2
    station_node_fill: str = "#ffffff"
    station_node_stroke: str = "#b94842"
    station_boundary_fill: str = "none"
    station_boundary_stroke: str = "#b94842"
    station_boundary_width: float = 1.0
    station_route_inset: float = 8.0
    station_bus_stroke: str = "#b94842"
    station_internal_conductor_stroke: str = "#b94842"
    terminal_marker_stroke: str = "#00c8ff"
    boundary_port_stroke: str = "#b94842"
    bus_overhang_pitch_ratio: float = 0.5
    label_font_family: str = '"Microsoft YaHei", "Noto Sans CJK SC", sans-serif'
    label_font_size: float = 10.0
    station_title_font_size: float = 28.0
    label_fill: str = "#111111"
    right_label_gutter: float = 180.0
    spacing_levels: Mapping[str, float] = field(
        default_factory=lambda: {
            # Values are clear gaps, not centre-to-centre distances.  Station
            # geometry deliberately does not inherit the generic equal-padding
            # layout: model diagrams keep the bus close to the upper frame,
            # allow controlled label overlap, and reserve only a short lower
            # exit stub.
            "device": 10.0,
            "bay": 16.0,
            "station_horizontal_padding": 8.0,
            "station_top_padding": 8.0,
            "station_bottom_padding": 12.0,
            "bus_to_first_device": 20.0,
            "boundary_port_inner": 48.0,
            "boundary_port_outer": 12.0,
            # Compatibility key for third-party rule readers.  It is no longer
            # used as a four-sided station padding by the 2.3.1 pipeline.
            "station_padding": 8.0,
            "room": 120.0,
            "feeder": 210.0,
        }
    )
    layer_order: tuple[str, ...] = (
        "station_boundaries",
        "line_routes",
        "device_glyphs",
        "labels",
        "diagnostics",
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "spacing_levels", _frozen_mapping(self.spacing_levels))
        object.__setattr__(self, "layer_order", tuple(self.layer_order))

    def to_metadata(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "canvas_background": self.canvas_background,
            "edge_stroke": self.edge_stroke,
            "edge_stroke_width": self.edge_stroke_width,
            "node_fill": self.node_fill,
            "node_stroke": self.node_stroke,
            "node_stroke_width": self.node_stroke_width,
            "station_node_fill": self.station_node_fill,
            "station_node_stroke": self.station_node_stroke,
            "station_boundary_fill": self.station_boundary_fill,
            "station_boundary_stroke": self.station_boundary_stroke,
            "station_boundary_width": self.station_boundary_width,
            "station_route_inset": self.station_route_inset,
            "station_bus_stroke": self.station_bus_stroke,
            "station_internal_conductor_stroke": self.station_internal_conductor_stroke,
            "terminal_marker_stroke": self.terminal_marker_stroke,
            "boundary_port_stroke": self.boundary_port_stroke,
            "bus_overhang_pitch_ratio": self.bus_overhang_pitch_ratio,
            "label_font_family": self.label_font_family,
            "label_font_size": self.label_font_size,
            "station_title_font_size": self.station_title_font_size,
            "label_fill": self.label_fill,
            "right_label_gutter": self.right_label_gutter,
            "spacing_levels": dict(self.spacing_levels),
            "layer_order": list(self.layer_order),
        }


@dataclass(frozen=True)
class DeterministicInitialLayoutProfile:
    """Single production configuration for the 2.3.1 initial layout stage."""

    schema_version: str = "deterministic-initial-layout-profile-v1"
    profile_id: str = "standard-svg-initial-layout-v1"
    layout_method: str = "deterministic_initial_layout_v1"
    routing_method: str = "deterministic_orthogonal_candidates_v1"
    layout_unit: float = 10.0
    macro_grid: float = 20.0
    geometry_epsilon: float = 1e-6
    local_geometry_quantum: float = 2.0
    macro_node_gap_x: float = 120.0
    preferred_content_aspect: float = 1.4138
    band_gap_y: float = 100.0
    band_interval_gap_x: float = 40.0
    band_side_policy: str = "balanced_parent_relative"
    band_fold_policy: str = "oversized_chain_only"
    component_gap: float = 240.0
    disconnected_component_pack_width: float = 2600.0
    obstacle_clearance: float = 28.0
    route_track_gap: float = 16.0
    port_corner_clearance: float = 28.0
    boundary_port_outer_stub: float = 12.0
    ordinary_port_bank_distance: float = 42.0
    ordinary_port_bank_gap: float = 28.0
    branch_port_bank_distance: float = 56.0
    branch_port_bank_gap: float = 42.0
    canvas_margin: float = 160.0
    minimum_svg_width: float = 900.0
    aspect_warning_ratio: float = 3.0
    right_label_gutter: float = 180.0
    station_title_gap: float = 8.0
    compaction_passes: int = 2
    vertical_compaction_passes: int = 2
    placement_fallback_rounds: int = 2
    chain_macro_enabled: bool = False
    a_star_enabled: bool = False
    route_final_fallback: str = "unresolved_and_stop"
    route_interaction_policy: str = "hard"

    def __post_init__(self) -> None:
        positive = (
            self.layout_unit,
            self.macro_grid,
            self.geometry_epsilon,
            self.local_geometry_quantum,
            self.macro_node_gap_x,
            self.preferred_content_aspect,
            self.band_gap_y,
            self.band_interval_gap_x,
            self.component_gap,
            self.disconnected_component_pack_width,
            self.route_track_gap,
            self.port_corner_clearance,
            self.boundary_port_outer_stub,
            self.ordinary_port_bank_distance,
            self.ordinary_port_bank_gap,
            self.branch_port_bank_distance,
            self.branch_port_bank_gap,
            self.canvas_margin,
            self.minimum_svg_width,
            self.aspect_warning_ratio,
            self.right_label_gutter,
        )
        if min(positive) <= 0.0:
            raise ValueError("initial layout profile spacing values must be positive")
        if self.obstacle_clearance < 0.0 or self.station_title_gap < 0.0:
            raise ValueError("initial layout clearances must not be negative")
        if (
            self.compaction_passes < 0
            or self.vertical_compaction_passes < 1
            or self.placement_fallback_rounds < 1
        ):
            raise ValueError("initial layout iteration counts are invalid")
        if self.band_side_policy not in {"balanced_parent_relative"}:
            raise ValueError("invalid band_side_policy")
        if self.band_fold_policy not in {"oversized_chain_only"}:
            raise ValueError("invalid band_fold_policy")
        if self.chain_macro_enabled or self.a_star_enabled:
            raise ValueError("retired chain-macro and A* workflows cannot be enabled")
        if self.route_interaction_policy not in {
            "hard",
            "prefer_clear_audit_fallback",
        }:
            raise ValueError("invalid route_interaction_policy")

    def to_metadata(self) -> dict[str, object]:
        return {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class StationMatchSpec:
    min_busbar_count: int = 1
    max_busbar_count: int | None = 1
    requires_transformer: bool | None = None
    requires_topology_partition: bool = False

    def to_metadata(self) -> dict[str, object]:
        return {
            "min_busbar_count": self.min_busbar_count,
            "max_busbar_count": self.max_busbar_count,
            "requires_transformer": self.requires_transformer,
            "requires_topology_partition": self.requires_topology_partition,
        }


@dataclass(frozen=True)
class StationArchetype:
    rule_id: str
    grammar_id: str
    match: StationMatchSpec
    description: str
    record: RuleRecord

    def to_metadata(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "grammar_id": self.grammar_id,
            "match": self.match.to_metadata(),
            "description": self.description,
            "record": self.record.to_metadata(),
        }


@dataclass(frozen=True)
class StationArchetypePlan:
    room_id: str
    rule_id: str
    grammar_id: str
    match_basis: str
    feature_summary: Mapping[str, object]
    fallbacks: tuple[FallbackRecord, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_summary", _frozen_mapping(self.feature_summary))
        object.__setattr__(self, "fallbacks", tuple(self.fallbacks))

    def to_metadata(self) -> dict[str, object]:
        return {
            "room_id": self.room_id,
            "rule_id": self.rule_id,
            "grammar_id": self.grammar_id,
            "match_basis": self.match_basis,
            "feature_summary": dict(self.feature_summary),
            "fallbacks": [record.to_metadata() for record in self.fallbacks],
        }


@dataclass(frozen=True)
class BusBayGrammar:
    grammar_id: str
    bus_orientation: str
    bay_orientation: str
    bay_order: str
    preserve_unassigned: bool = True

    def to_metadata(self) -> dict[str, object]:
        return {
            "grammar_id": self.grammar_id,
            "bus_orientation": self.bus_orientation,
            "bay_orientation": self.bay_orientation,
            "bay_order": self.bay_order,
            "preserve_unassigned": self.preserve_unassigned,
        }


@dataclass(frozen=True)
class ShuntAttachment:
    """One topology-proven single-terminal grounding attachment.

    The record keeps electrical evidence separate from display coordinates.
    A direct bus attachment remains an independent bay; sharing one raw
    connectivity node never creates a device-to-device display chain.
    """

    member_node_id: str
    attachment_role: str
    parent_node_id: str
    evidence_edge_id: str
    room_id: str
    bus_group_id: str
    bay_id: str
    bus_attachment_node_id: str = ""

    def __post_init__(self) -> None:
        if self.attachment_role not in {
            "bay_internal_shunt",
            "bus_attached_shunt",
        }:
            raise ValueError("unsupported shunt attachment role")
        if not all(
            (
                self.member_node_id,
                self.parent_node_id,
                self.evidence_edge_id,
                self.room_id,
                self.bus_group_id,
                self.bay_id,
            )
        ):
            raise ValueError("shunt attachments require complete topology evidence")
        if (
            self.attachment_role == "bus_attached_shunt"
            and not self.bus_attachment_node_id
        ):
            raise ValueError("direct bus shunts require a bus attachment node")

    def to_metadata(self) -> dict[str, str]:
        return {
            "member_node_id": self.member_node_id,
            "attachment_role": self.attachment_role,
            "parent_node_id": self.parent_node_id,
            "evidence_edge_id": self.evidence_edge_id,
            "room_id": self.room_id,
            "bus_group_id": self.bus_group_id,
            "bay_id": self.bay_id,
            "bus_attachment_node_id": self.bus_attachment_node_id,
        }


@dataclass(frozen=True)
class BusBayLayoutPlan:
    room_id: str
    grammar_id: str
    bus_groups: tuple[BusGroup, ...]
    bay_groups: tuple[BayGroup, ...]
    unassigned_member_node_ids: tuple[str, ...]
    unassigned_boundary_port_ids: tuple[str, ...]
    bus_group_order: tuple[str, ...]
    bay_group_order: tuple[str, ...]
    fallbacks: tuple[FallbackRecord, ...] = ()
    # The first version of this object exposed the topology objects and a
    # pair of flat ID lists.  Keep those fields for compatibility, but also
    # materialise the exact stable order consumed by room-local geometry.
    bay_order_by_bus: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    member_order_by_bay: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    port_order: tuple[str, ...] = ()
    port_bay_map: Mapping[str, str | None] = field(default_factory=dict)
    unassigned: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    shunt_attachments: tuple[ShuntAttachment, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "bus_groups",
            "bay_groups",
            "unassigned_member_node_ids",
            "unassigned_boundary_port_ids",
            "bus_group_order",
            "bay_group_order",
            "fallbacks",
            "shunt_attachments",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))

        bus_order = tuple(
            str(value)
            for value in (self.bus_group_order or tuple(
                sorted(group.bus_group_id for group in self.bus_groups)
            ))
        )
        bay_order = tuple(
            str(value)
            for value in (self.bay_group_order or tuple(
                sorted(group.bay_id for group in self.bay_groups)
            ))
        )
        object.__setattr__(self, "bus_group_order", bus_order)
        object.__setattr__(self, "bay_group_order", bay_order)

        bus_ids = set(bus_order)
        known_bays = {group.bay_id: group for group in self.bay_groups}
        if self.bay_order_by_bus:
            bay_order_by_bus = {
                str(bus_id): tuple(
                    str(bay_id)
                    for bay_id in bay_ids_for_bus
                    if str(bay_id) in known_bays
                )
                for bus_id, bay_ids_for_bus in self.bay_order_by_bus.items()
                if str(bus_id) in bus_ids
            }
        else:
            bay_order_by_bus = {
                bus_id: tuple(
                    bay_id
                    for bay_id in bay_order
                    if bus_id in known_bays[bay_id].bus_group_ids
                )
                for bus_id in bus_order
            }
        for bus_id in bus_order:
            bay_order_by_bus.setdefault(bus_id, ())
        object.__setattr__(
            self,
            "bay_order_by_bus",
            MappingProxyType({
                bus_id: tuple(bay_order_by_bus[bus_id])
                for bus_id in bus_order
            }),
        )

        if self.member_order_by_bay:
            member_order_by_bay = {
                str(bay_id): tuple(
                    str(node_id) for node_id in member_ids
                    if str(node_id) in {
                        node.node_id
                        for node in known_bays.get(str(bay_id), ()).members
                    }
                )
                for bay_id, member_ids in self.member_order_by_bay.items()
                if str(bay_id) in known_bays
            }
        else:
            member_order_by_bay = {
                bay_id: tuple(sorted(node.node_id for node in bay.members))
                for bay_id, bay in known_bays.items()
            }
        for bay_id in bay_order:
            member_order_by_bay.setdefault(bay_id, ())
        object.__setattr__(
            self,
            "member_order_by_bay",
            MappingProxyType({
                bay_id: tuple(member_order_by_bay[bay_id])
                for bay_id in bay_order
            }),
        )

        known_ports = {
            port.port_id
            for group in self.bus_groups
            for port in group.direct_boundary_ports
        } | {
            port.port_id
            for group in self.bay_groups
            for port in group.boundary_ports
        }
        if self.port_order:
            stable_port_order = tuple(
                str(port_id)
                for port_id in self.port_order
                if str(port_id) in known_ports
            )
        else:
            stable_port_order = tuple(sorted(known_ports))
        # Include legacy/unassigned port IDs even when a caller constructed a
        # plan from the flat fields only.
        stable_port_order += tuple(
            port_id
            for port_id in self.unassigned_boundary_port_ids
            if port_id not in stable_port_order
        )
        object.__setattr__(self, "port_order", stable_port_order)

        if self.port_bay_map:
            port_bay_map = {
                str(port_id): (
                    None
                    if bay_id is None
                    else str(bay_id)
                )
                for port_id, bay_id in self.port_bay_map.items()
                if str(port_id) in set(stable_port_order)
            }
        else:
            port_bay_map = {
                port.port_id: bay.bay_id
                for bay in self.bay_groups
                for port in bay.boundary_ports
            }
            port_bay_map.update({
                port_id: None
                for port_id in stable_port_order
                if port_id not in port_bay_map
            })
        for port_id in stable_port_order:
            port_bay_map.setdefault(port_id, None)
        object.__setattr__(
            self,
            "port_bay_map",
            MappingProxyType({
                port_id: port_bay_map[port_id]
                for port_id in stable_port_order
            }),
        )

        if self.unassigned:
            unassigned = {
                str(key): tuple(str(value) for value in values)
                for key, values in self.unassigned.items()
            }
        else:
            unassigned = {
                "member_node_ids": tuple(self.unassigned_member_node_ids),
                "boundary_port_ids": tuple(self.unassigned_boundary_port_ids),
            }
        unassigned.setdefault(
            "member_node_ids", tuple(self.unassigned_member_node_ids)
        )
        unassigned.setdefault(
            "boundary_port_ids", tuple(self.unassigned_boundary_port_ids)
        )
        object.__setattr__(
            self,
            "unassigned",
            MappingProxyType({key: tuple(values) for key, values in sorted(unassigned.items())}),
        )
        member_ids = [item.member_node_id for item in self.shunt_attachments]
        if len(member_ids) != len(set(member_ids)):
            raise ValueError("one device cannot have multiple shunt attachments")
        known_member_ids = {
            node.node_id for bay in self.bay_groups for node in bay.members
        }
        if any(item.member_node_id not in known_member_ids for item in self.shunt_attachments):
            raise ValueError("shunt attachment references a node outside the room bays")

    def to_metadata(self) -> dict[str, object]:
        return {
            "room_id": self.room_id,
            "grammar_id": self.grammar_id,
            "bus_group_ids": list(self.bus_group_order),
            "bay_group_ids": list(self.bay_group_order),
            "unassigned_member_node_ids": list(self.unassigned_member_node_ids),
            "unassigned_boundary_port_ids": list(self.unassigned_boundary_port_ids),
            "bay_order_by_bus": {
                bus_id: list(bay_ids)
                for bus_id, bay_ids in self.bay_order_by_bus.items()
            },
            "member_order_by_bay": {
                bay_id: list(member_ids)
                for bay_id, member_ids in self.member_order_by_bay.items()
            },
            "port_order": list(self.port_order),
            "port_bay_map": dict(self.port_bay_map),
            "unassigned": {
                key: list(values) for key, values in self.unassigned.items()
            },
            "shunt_attachments": [
                item.to_metadata() for item in self.shunt_attachments
            ],
            "fallbacks": [record.to_metadata() for record in self.fallbacks],
        }


_GLYPH_AXES = frozenset({"horizontal", "vertical", "omni"})
_SIZE_LEVELS = frozenset({"tiny", "small", "standard", "medium", "large", "xlarge"})


def _finite_float(value: object, default: float) -> float:
    """Coerce one geometric value without allowing NaN/inf into SVG output."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number and abs(number) != float("inf") else default


def _point_tuple(value: object, default: tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, Mapping):
        x = value.get("x", value.get("dx", default[0]))
        y = value.get("y", value.get("dy", default[1]))
        return (_finite_float(x, default[0]), _finite_float(y, default[1]))
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return (_finite_float(value[0], default[0]), _finite_float(value[1], default[1]))
    return default


def _normalise_envelope(
    value: object,
    *,
    width: object | None,
    height: object | None,
) -> tuple[tuple[float, float, float, float], float, float]:
    """Return ``(left, top, right, bottom)`` and its positive dimensions."""

    envelope: tuple[float, float, float, float] | None = None
    if isinstance(value, Mapping):
        envelope = (
            _finite_float(value.get("left", value.get("min_x", -18.0)), -18.0),
            _finite_float(value.get("top", value.get("min_y", -18.0)), -18.0),
            _finite_float(value.get("right", value.get("max_x", 18.0)), 18.0),
            _finite_float(value.get("bottom", value.get("max_y", 18.0)), 18.0),
        )
    elif isinstance(value, (tuple, list)) and len(value) >= 4:
        envelope = tuple(_finite_float(item, fallback) for item, fallback in zip(value[:4], (-18.0, -18.0, 18.0, 18.0)))  # type: ignore[assignment]
    if envelope is None:
        resolved_width = max(1.0, _finite_float(width, 36.0))
        resolved_height = max(1.0, _finite_float(height, 36.0))
        envelope = (
            -resolved_width / 2.0,
            -resolved_height / 2.0,
            resolved_width / 2.0,
            resolved_height / 2.0,
        )
    left, top, right, bottom = envelope
    if right <= left:
        right = left + max(1.0, _finite_float(width, 36.0))
    if bottom <= top:
        bottom = top + max(1.0, _finite_float(height, 36.0))
    resolved_width = max(1.0, _finite_float(width, right - left))
    resolved_height = max(1.0, _finite_float(height, bottom - top))
    return (left, top, right, bottom), resolved_width, resolved_height


def _default_visual_ports(axis: str, *, distance: float = 18.0) -> Mapping[str, tuple[float, float]]:
    if axis == "vertical":
        return {"up": (0.0, -distance), "down": (0.0, distance)}
    if axis == "omni":
        return {
            "right": (distance, 0.0),
            "down": (0.0, distance),
            "left": (-distance, 0.0),
            "up": (0.0, -distance),
        }
    return {"left": (-distance, 0.0), "right": (distance, 0.0)}


def _normalise_visual_ports(
    value: Mapping[object, object] | tuple[object, ...] | list[object] | None,
    axis: str,
    *,
    distance: float = 18.0,
) -> Mapping[str, tuple[float, float]]:
    if isinstance(value, Mapping):
        source: Mapping[object, object] = value or _default_visual_ports(axis, distance=distance)
    elif isinstance(value, (tuple, list)) and value:
        names = tuple(_default_visual_ports(axis, distance=distance))
        source = {
            name: point for name, point in zip(names, value)
        }
    else:
        source = _default_visual_ports(axis, distance=distance)
    result: dict[str, tuple[float, float]] = {}
    for key, point in source.items():
        name = str(key).strip().casefold()
        if not name:
            continue
        result[name] = _point_tuple(point, (0.0, 0.0))
    return MappingProxyType(result or dict(_default_visual_ports(axis, distance=distance)))


@dataclass(frozen=True)
class GlyphSpec:
    """Executable visual contract for one device glyph.

    ``relative_envelope`` is an axis-aligned box in the glyph's local SVG
    coordinates, expressed relative to the layout point.  ``visual_ports``
    use the same local coordinate system; their names are the preferred
    approach sides (``left/right/up/down``), not electrical topology IDs.
    The first four positional fields are retained for the original public
    constructor, while all geometry fields are optional and deterministic.
    """

    glyph_key: str
    terminal_axis: str
    terminal_anchor_distance: float
    footprint_class: str
    allowed_orientations: tuple[str, ...] = ("horizontal", "vertical")
    width: float | None = None
    height: float | None = None
    relative_envelope: tuple[float, float, float, float] | Mapping[str, float] | None = None
    size_level: str = "standard"
    visual_ports: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    port_axis: str | None = None
    anchor: tuple[float, float] = (0.0, 0.0)
    rotation: float | None = None

    def __post_init__(self) -> None:
        axis = str(self.terminal_axis).strip().casefold()
        if axis not in _GLYPH_AXES:
            axis = "horizontal"
        port_axis = str(self.port_axis or axis).strip().casefold()
        if port_axis not in _GLYPH_AXES:
            port_axis = axis
        allowed = tuple(
            item
            for item in (str(value).strip().casefold() for value in self.allowed_orientations)
            if item in _GLYPH_AXES or item in {"horizontal", "vertical"}
        ) or ("horizontal", "vertical")
        anchor_distance = max(0.1, _finite_float(self.terminal_anchor_distance, 16.0))
        envelope, resolved_width, resolved_height = _normalise_envelope(
            self.relative_envelope,
            width=self.width,
            height=self.height,
        )
        size_level = str(self.size_level).strip().casefold() or "standard"
        if size_level not in _SIZE_LEVELS:
            size_level = "standard"
        object.__setattr__(self, "terminal_axis", axis)
        object.__setattr__(self, "port_axis", port_axis)
        object.__setattr__(self, "terminal_anchor_distance", anchor_distance)
        object.__setattr__(self, "allowed_orientations", allowed)
        object.__setattr__(self, "width", resolved_width)
        object.__setattr__(self, "height", resolved_height)
        object.__setattr__(self, "relative_envelope", envelope)
        object.__setattr__(
            self,
            "visual_ports",
            _normalise_visual_ports(
                self.visual_ports,
                port_axis,
                distance=max(1.0, min(resolved_width, resolved_height) / 2.0),
            ),
        )
        object.__setattr__(self, "size_level", size_level)
        if isinstance(self.anchor, (int, float)):
            scalar = _finite_float(self.anchor, 0.0)
            anchor = (scalar, 0.0) if port_axis == "horizontal" else (0.0, scalar)
        else:
            anchor = _point_tuple(self.anchor, (0.0, 0.0))
        object.__setattr__(self, "anchor", anchor)
        rotation = None if self.rotation is None else _finite_float(self.rotation, 0.0)
        object.__setattr__(self, "rotation", rotation)

    @property
    def envelope(self) -> tuple[float, float, float, float]:
        """Compatibility alias for callers that call the box ``envelope``."""

        return self.relative_envelope  # type: ignore[return-value]

    @property
    def ports(self) -> Mapping[str, tuple[float, float]]:
        """Compatibility alias for the visual-port mapping."""

        return self.visual_ports

    @property
    def half_width(self) -> float:
        return float(self.width) / 2.0

    @property
    def half_height(self) -> float:
        return float(self.height) / 2.0

    @property
    def rotation_degrees(self) -> float | None:
        return self.rotation

    def to_metadata(self) -> dict[str, object]:
        return {
            "glyph_key": self.glyph_key,
            "terminal_axis": self.terminal_axis,
            "port_axis": self.port_axis,
            "terminal_anchor_distance": self.terminal_anchor_distance,
            "anchor": list(self.anchor),
            "footprint_class": self.footprint_class,
            "allowed_orientations": list(self.allowed_orientations),
            "width": self.width,
            "height": self.height,
            "relative_envelope": list(self.relative_envelope),
            "size_level": self.size_level,
            "visual_ports": {
                key: list(point) for key, point in sorted(self.visual_ports.items())
            },
            "rotation": self.rotation,
        }


def _default_glyphs() -> Mapping[str, GlyphSpec]:
    glyphs: dict[str, GlyphSpec] = {}
    for key in sorted(SVG_FAMILY_BY_KEY):
        definition = resolve_symbol_key(key).definition
        scale = (
            1.0
            if definition.terminal_axis == "omni"
            else min(definition.width, definition.height) / 32.0
        )
        visual_ports = {
            name: (point[0] * scale, point[1] * scale)
            for name, point in definition.visual_ports.items()
        }
        distance = max(
            ((x * x + y * y) ** 0.5 for x, y in visual_ports.values()),
            default=max(definition.width, definition.height) / 2.0,
        )
        glyphs[key] = GlyphSpec(
            key,
            definition.terminal_axis,
            distance,
            definition.footprint_class,
            width=definition.width,
            height=definition.height,
            relative_envelope=(-2.0, -2.0, 2.0, 2.0) if definition.terminal_axis == "omni" else None,
            size_level=definition.size_level,
            visual_ports=visual_ports,
        )
    return glyphs


@dataclass(frozen=True)
class GlyphResolution:
    object_id: str
    glyph_key: str
    terminal_axis: str
    terminal_anchor_distance: float
    footprint_class: str
    width: float
    height: float
    relative_envelope: tuple[float, float, float, float]
    size_level: str
    visual_ports: Mapping[str, tuple[float, float]]
    port_axis: str
    anchor: tuple[float, float]
    rotation: float | None = None
    fallbacks: tuple[FallbackRecord, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "visual_ports", MappingProxyType(dict(self.visual_ports)))
        object.__setattr__(self, "relative_envelope", tuple(self.relative_envelope))
        object.__setattr__(self, "anchor", tuple(self.anchor))
        object.__setattr__(self, "fallbacks", tuple(self.fallbacks))

    @property
    def envelope(self) -> tuple[float, float, float, float]:
        return self.relative_envelope

    @property
    def ports(self) -> Mapping[str, tuple[float, float]]:
        return self.visual_ports

    @property
    def half_width(self) -> float:
        return self.width / 2.0

    @property
    def half_height(self) -> float:
        return self.height / 2.0

    @property
    def rotation_degrees(self) -> float | None:
        return self.rotation

    def to_metadata(self) -> dict[str, object]:
        return {
            "object_id": self.object_id,
            "glyph_key": self.glyph_key,
            "terminal_axis": self.terminal_axis,
            "port_axis": self.port_axis,
            "terminal_anchor_distance": self.terminal_anchor_distance,
            "anchor": list(self.anchor),
            "footprint_class": self.footprint_class,
            "width": self.width,
            "height": self.height,
            "relative_envelope": list(self.relative_envelope),
            "size_level": self.size_level,
            "visual_ports": {
                key: list(point) for key, point in sorted(self.visual_ports.items())
            },
            "rotation": self.rotation,
            "fallbacks": [record.to_metadata() for record in self.fallbacks],
        }


@dataclass(frozen=True)
class DeviceGlyphProfile:
    profile_id: str = "standard_svg_symbol_geometry_v1"
    glyphs: Mapping[str, GlyphSpec] = field(default_factory=_default_glyphs)

    def __post_init__(self) -> None:
        object.__setattr__(self, "glyphs", MappingProxyType(dict(self.glyphs)))

    def resolve(self, node: DiagramNode) -> GlyphResolution:
        spec = self.glyphs.get(node.symbol_key)
        fallbacks: tuple[FallbackRecord, ...] = ()
        if spec is None:
            definition = resolve_symbol_key(node.symbol_key).definition
            spec = GlyphSpec(
                node.symbol_key,
                definition.terminal_axis,
                max(definition.width, definition.height) / 2.0,
                definition.footprint_class,
                width=definition.width,
                height=definition.height,
                size_level=definition.size_level,
            )
            fallbacks = (
                FallbackRecord(
                    scope="device_glyph",
                    object_id=node.node_id,
                    rule_id=self.profile_id,
                    reason=f"unregistered symbol_key {node.symbol_key!r}",
                    fallback=definition.symbol_id,
                    source_ids=node.source_row_ids,
                ),
            )
        return GlyphResolution(
            object_id=node.node_id,
            glyph_key=spec.glyph_key,
            terminal_axis=spec.terminal_axis,
            terminal_anchor_distance=spec.terminal_anchor_distance,
            footprint_class=spec.footprint_class,
            width=float(spec.width),
            height=float(spec.height),
            relative_envelope=spec.relative_envelope,
            size_level=spec.size_level,
            visual_ports=spec.visual_ports,
            port_axis=str(spec.port_axis),
            anchor=spec.anchor,
            rotation=spec.rotation,
            fallbacks=fallbacks,
        )

    def terminal_axis_for(self, node: DiagramNode) -> str:
        return self.resolve(node).terminal_axis

    def terminal_anchor_distance_for(self, node: DiagramNode) -> float:
        return self.resolve(node).terminal_anchor_distance

    def footprint_class_for(self, node: DiagramNode) -> str:
        return self.resolve(node).footprint_class

    def glyph_key_for(self, node: DiagramNode) -> str:
        return self.resolve(node).glyph_key

    def width_for(self, node: DiagramNode) -> float:
        return self.resolve(node).width

    def height_for(self, node: DiagramNode) -> float:
        return self.resolve(node).height

    def relative_envelope_for(self, node: DiagramNode) -> tuple[float, float, float, float]:
        return self.resolve(node).relative_envelope

    def size_level_for(self, node: DiagramNode) -> str:
        return self.resolve(node).size_level

    def visual_ports_for(self, node: DiagramNode) -> Mapping[str, tuple[float, float]]:
        return self.resolve(node).visual_ports

    def port_axis_for(self, node: DiagramNode) -> str:
        return self.resolve(node).port_axis

    visual_port_axis_for = port_axis_for

    def anchor_for(self, node: DiagramNode) -> tuple[float, float]:
        return self.resolve(node).anchor

    anchor_point_for = anchor_for

    def rotation_for(self, node: DiagramNode) -> float | None:
        return self.resolve(node).rotation

    def footprint_for(self, node: DiagramNode) -> GlyphResolution:
        """Return the complete geometry decision used by layout and renderer."""

        return self.resolve(node)

    node_footprint_for = footprint_for

    def to_metadata(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "glyphs": {key: value.to_metadata() for key, value in sorted(self.glyphs.items())},
            "unresolved_symbol_id": "std-unresolved",
        }


@dataclass(frozen=True)
class EdgeRoutePolicy:
    policy_id: str
    style_key: str
    route_role: str
    edge_kinds: tuple[str, ...] = ()
    physical: bool | None = None
    stroke: str | None = None
    stroke_width: float | None = None
    dasharray: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "edge_kinds", tuple(self.edge_kinds))

    def to_metadata(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "style_key": self.style_key,
            "route_role": self.route_role,
            "edge_kinds": list(self.edge_kinds),
            "physical": self.physical,
            "stroke": self.stroke,
            "stroke_width": self.stroke_width,
            "dasharray": self.dasharray,
        }


@dataclass(frozen=True)
class EdgeRouteResolution:
    object_id: str
    policy_id: str
    style_key: str
    route_role: str
    fallbacks: tuple[FallbackRecord, ...] = ()

    def to_metadata(self) -> dict[str, object]:
        return {
            "object_id": self.object_id,
            "policy_id": self.policy_id,
            "style_key": self.style_key,
            "route_role": self.route_role,
            "fallbacks": [record.to_metadata() for record in self.fallbacks],
        }


@dataclass(frozen=True)
class RoomRouteConstraint:
    """One immutable hard-routing contract for a display edge.

    The contract is intentionally expressed in terms of the already-derived
    ``DisplayGraph.room_groups`` facts.  ``internal_room_id`` identifies an
    edge whose two endpoints are in one room; boundary edges instead expose
    the exact ``BoundaryPort`` IDs through ``authorized_port_ids``.  Room IDs
    not involved in either fact are listed in ``forbidden_room_ids`` so a
    geometry router can keep the route out of unrelated station containers.
    """

    edge_id: str
    internal_room_id: str | None = None
    authorized_port_ids: tuple[str, ...] = ()
    forbidden_room_ids: tuple[str, ...] = ()
    fallbacks: tuple[FallbackRecord, ...] = ()

    def __post_init__(self) -> None:
        if not self.edge_id:
            raise ValueError("room route constraints require an edge ID")
        internal_room = self.internal_room_id
        if internal_room in (None, ""):
            internal_room = None
        else:
            internal_room = str(internal_room).strip() or None
        object.__setattr__(self, "internal_room_id", internal_room)
        object.__setattr__(
            self,
            "authorized_port_ids",
            tuple(sorted({str(value) for value in self.authorized_port_ids if str(value)})),
        )
        object.__setattr__(
            self,
            "forbidden_room_ids",
            tuple(sorted({str(value) for value in self.forbidden_room_ids if str(value)})),
        )
        object.__setattr__(self, "fallbacks", tuple(self.fallbacks))

    @property
    def object_id(self) -> str:
        """Compatibility alias matching other drawing-rule resolutions."""

        return self.edge_id

    @property
    def constraint_failures(self) -> tuple[FallbackRecord, ...]:
        """Fallback records are the explicit constraint-failure metadata."""

        return self.fallbacks

    def to_metadata(self) -> dict[str, object]:
        fallback_metadata = [record.to_metadata() for record in self.fallbacks]
        return {
            "edge_id": self.edge_id,
            "internal_room_id": self.internal_room_id,
            "authorized_port_ids": list(self.authorized_port_ids),
            "forbidden_room_ids": list(self.forbidden_room_ids),
            "fallbacks": fallback_metadata,
            # Keep a descriptive key for consumers that distinguish route
            # failures from the generic drawing-rule fallback collection.
            "constraint_failures": list(fallback_metadata),
        }


@dataclass(frozen=True)
class RoomRouteConstraintPlan:
    """Stable collection of room hard-routing contracts keyed by edge ID."""

    by_edge_id: Mapping[str, RoomRouteConstraint] = field(default_factory=dict)
    constraint_id: str = DEFAULT_ROOM_ROUTE_CONSTRAINT_ID
    fallbacks: tuple[FallbackRecord, ...] = ()

    def __post_init__(self) -> None:
        if not self.constraint_id:
            raise ValueError("room route constraint plans require a constraint ID")
        contracts: dict[str, RoomRouteConstraint] = {}
        for edge_id, contract in self.by_edge_id.items():
            key = str(edge_id)
            if not isinstance(contract, RoomRouteConstraint):
                raise TypeError("room route plans require RoomRouteConstraint values")
            if key != contract.edge_id:
                raise ValueError("room route plan key does not match edge ID")
            contracts[key] = contract
        object.__setattr__(
            self,
            "by_edge_id",
            MappingProxyType({key: contracts[key] for key in sorted(contracts)}),
        )
        object.__setattr__(self, "fallbacks", tuple(self.fallbacks))

    @property
    def rule_id(self) -> str:
        """Compatibility alias for callers that name registered rules."""

        return self.constraint_id

    @property
    def profile_id(self) -> str:
        """Compatibility alias for metadata-oriented profile consumers."""

        return self.constraint_id

    @property
    def constraint_failures(self) -> tuple[FallbackRecord, ...]:
        return self.fallbacks

    def to_metadata(self) -> dict[str, object]:
        fallback_metadata = [record.to_metadata() for record in self.fallbacks]
        return {
            "constraint_id": self.constraint_id,
            "by_edge_id": {
                edge_id: contract.to_metadata()
                for edge_id, contract in self.by_edge_id.items()
            },
            "fallbacks": fallback_metadata,
            "constraint_failures": list(fallback_metadata),
        }


def _default_route_policies() -> tuple[EdgeRoutePolicy, ...]:
    return (
        EdgeRoutePolicy(
            "ac_line_segment",
            "ordinary",
            "electrical_ac_line_segment",
            edge_kinds=("display_ac_line_segment",),
            physical=None,
        ),
        EdgeRoutePolicy(
            "display_projection", "ordinary", "electrical_display_projection",
            edge_kinds=("display_equipment_link",), physical=None,
        ),
        EdgeRoutePolicy(
            "physical_primary", "ordinary", "electrical_connection",
            edge_kinds=("equipment_connection", "terminal_incidence", "connectivity"),
            physical=True,
        ),
        EdgeRoutePolicy(
            "derived_context", "derived", "derived_context",
            edge_kinds=("derived_relation", "station_membership", "feeder_membership"),
            physical=False, dasharray="3 4",
        ),
    )


@dataclass(frozen=True)
class LineRoutingProfile:
    profile_id: str = "model_line_routing_v1"
    policies: tuple[EdgeRoutePolicy, ...] = field(default_factory=_default_route_policies)
    fallback_policy: EdgeRoutePolicy = field(
        default_factory=lambda: EdgeRoutePolicy(
            "conservative_ordinary", "ordinary", "unclassified", physical=None
        )
    )
    # Hard constraints are registered separately from style policies.  This
    # keeps existing edge-style resolution unchanged while allowing future
    # route-contract layers to be added in a stable order.
    hard_constraint_ids: tuple[str, ...] = field(
        default_factory=lambda: (DEFAULT_ROOM_ROUTE_CONSTRAINT_ID,)
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "policies", tuple(self.policies))
        object.__setattr__(
            self,
            "hard_constraint_ids",
            tuple(
                dict.fromkeys(
                    str(value).strip()
                    for value in self.hard_constraint_ids
                    if str(value).strip()
                )
            ),
        )

    @property
    def registered_hard_constraint_ids(self) -> tuple[str, ...]:
        """Return the immutable registry used by future hard route layers."""

        return self.hard_constraint_ids

    @property
    def constraint_ids(self) -> tuple[str, ...]:
        """Compatibility alias for consumers naming the registry generically."""

        return self.hard_constraint_ids

    def resolve(self, edge: DiagramEdge, skeleton: object | None = None) -> EdgeRouteResolution:
        del skeleton  # reserved for skeleton-role refinement; never alters evidence
        for policy in self.policies:
            if edge.kind not in policy.edge_kinds:
                continue
            if policy.physical is not None and edge.physical != policy.physical:
                continue
            return EdgeRouteResolution(
                edge.edge_id, policy.policy_id, policy.style_key, policy.route_role
            )
        fallback = FallbackRecord(
            scope="line_routing",
            object_id=edge.edge_id,
            rule_id=self.profile_id,
            reason=f"unclassified edge kind {edge.kind!r} (physical={edge.physical})",
            fallback=self.fallback_policy.style_key,
            source_ids=edge.source_row_ids or edge.evidence_edge_ids,
        )
        return EdgeRouteResolution(
            edge.edge_id,
            self.fallback_policy.policy_id,
            self.fallback_policy.style_key,
            self.fallback_policy.route_role,
            (fallback,),
        )

    def to_metadata(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "policies": [policy.to_metadata() for policy in self.policies],
            "fallback_policy": self.fallback_policy.to_metadata(),
            "hard_constraint_ids": list(self.hard_constraint_ids),
        }


@dataclass(frozen=True)
class LabelPolicy:
    label_kind: str
    preferred_positions: tuple[str, ...]
    max_lines: int
    avoid_edges: bool = True
    avoid_nodes: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "preferred_positions", tuple(self.preferred_positions))

    def to_metadata(self) -> dict[str, object]:
        return {
            "label_kind": self.label_kind,
            "preferred_positions": list(self.preferred_positions),
            "max_lines": self.max_lines,
            "avoid_edges": self.avoid_edges,
            "avoid_nodes": self.avoid_nodes,
        }


@dataclass(frozen=True)
class LabelPlacementProfile:
    profile_id: str = "model_label_placement_v2"
    station_inline_offset: float = 18.0
    station_lane_gap: float = 20.0
    station_compact_shift: float = 10.0
    station_max_lanes: int = 2
    policies: Mapping[str, LabelPolicy] = field(
        default_factory=lambda: {
            "device": LabelPolicy(
                "device",
                ("above", "below"),
                2,
                avoid_edges=False,
            ),
            "room": LabelPolicy("room", ("top_left",), 1),
            "feeder": LabelPolicy("feeder", ("right_safe_area",), 2),
        }
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "policies", MappingProxyType(dict(self.policies)))

    def to_metadata(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "station_inline_offset": self.station_inline_offset,
            "station_lane_gap": self.station_lane_gap,
            "station_compact_shift": self.station_compact_shift,
            "station_max_lanes": self.station_max_lanes,
            "policies": {key: value.to_metadata() for key, value in sorted(self.policies.items())},
        }


def persistent_device_label(node: DiagramNode) -> str | None:
    """Return the canonical on-canvas label consumed by SVG rendering."""

    if (
        node.symbol_key in {"1702", "1710"}
        or node.kind in {"bus", "connectivity_node"}
        or node.attributes.get("display_role") == "cross_feeder_station_context"
    ):
        return None
    value = str(node.attributes.get("display_label") or node.label)
    return value if len(value) <= 32 else f"{value[:29]}..."


def estimated_label_text_width(value: str, *, font_size: float = 11.0) -> float:
    """Match the renderer's deterministic browser-independent width estimate."""

    units = 0.0
    for character in value:
        if east_asian_width(character) in {"W", "F"}:
            units += 1.0
        elif character.isspace():
            units += 0.35
        else:
            units += 0.58
    return max(font_size, units * font_size + 0.5)


def _station_archetypes() -> Mapping[str, StationArchetype]:
    authority = "dataset_standard_svg_observation"
    return {
        "single_bus_row": StationArchetype(
            "single_bus_row", "single_bus_bays", StationMatchSpec(),
            "One physical bus backbone with ordered attached bays.",
            RuleRecord("single_bus_row", "station", authority, "preferred", "one physical busbar and no transformer", "single bus row with topology-derived bays"),
        ),
        "compact_transformer": StationArchetype(
            "compact_transformer", "compact_transformer_bays", StationMatchSpec(requires_transformer=True),
            "Compact transformer room preserving bus and transformer circuit hierarchy.",
            RuleRecord("compact_transformer", "station", authority, "preferred", "one physical busbar and transformer equipment", "compact transformer grammar"),
        ),
        "multi_bus_multi_bay": StationArchetype(
            "multi_bus_multi_bay", "multi_bus_bays", StationMatchSpec(min_busbar_count=2, max_busbar_count=None, requires_topology_partition=True),
            "Multiple independently derived bus groups with their bays.",
            RuleRecord("multi_bus_multi_bay", "station", authority, "conditional", "two or more topology-separated bus groups", "multi-bus topology grammar"),
        ),
        "generic_room": StationArchetype(
            "generic_room", "generic_room", StationMatchSpec(min_busbar_count=0, max_busbar_count=None),
            "Lossless conservative container used when a stronger room grammar is unsupported.",
            RuleRecord("generic_room", "station", authority, "fallback", "no unambiguous supported archetype", "preserve every member and boundary port"),
        ),
    }


def _bus_bay_grammars() -> Mapping[str, BusBayGrammar]:
    return {
        "single_bus_bays": BusBayGrammar("single_bus_bays", "horizontal", "vertical", "boundary_then_role_then_id"),
        "compact_transformer_bays": BusBayGrammar("compact_transformer_bays", "horizontal", "vertical", "transformer_first_then_boundary_then_id"),
        "multi_bus_bays": BusBayGrammar("multi_bus_bays", "parallel_horizontal", "vertical", "bus_then_role_then_id"),
        "generic_room": BusBayGrammar("generic_room", "unchanged", "unchanged", "stable_id"),
    }


def _bay_order_key(
    bay: BayGroup,
    *,
    grammar_id: str,
    bus_position: int,
) -> tuple[object, ...]:
    """Return the stable presentation order for one bus-attached bay.

    The key is deliberately derived only from the already-built bus/bay
    hierarchy.  It is therefore a presentation order, not a new electrical
    classification.  A boundary-bearing bay is kept adjacent to the
    boundary-port sequence so the port row can be aligned with its column.
    """

    role_rank = {
        "transformer_circuit": 0,
        "external_circuit": 1,
        "bus_coupler": 2,
        "internal_or_spare_circuit": 3,
    }
    boundary_ids = tuple(sorted(port.port_id for port in bay.boundary_ports))
    if grammar_id == "compact_transformer_bays":
        return (
            role_rank.get(bay.role, 9),
            0 if boundary_ids else 1,
            boundary_ids,
            bus_position,
            bay.bay_id,
        )
    if grammar_id == "multi_bus_bays":
        return (
            bus_position,
            0 if boundary_ids else 1,
            role_rank.get(bay.role, 9),
            boundary_ids,
            bay.bay_id,
        )
    return (
        0 if boundary_ids else 1,
        role_rank.get(bay.role, 9),
        boundary_ids,
        bay.bay_id,
    )


def _member_order_from_bus(bay: BayGroup) -> tuple[str, ...]:
    """Order bay members by topology distance from the bus attachment.

    ``BayGroup`` already stores the bus-connection edges and internal edges.
    A deterministic breadth-first traversal makes the intended direction
    explicit for a chain, while retaining every branch member exactly once.
    Any malformed/disconnected remainder is appended by stable ID; the
    caller records the hierarchy itself as the evidence and does not invent a
    connection for that remainder.
    """

    member_ids = {node.node_id for node in bay.members}
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in member_ids}
    for edge in bay.internal_edges:
        if edge.source in member_ids and edge.target in member_ids:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)
    anchors: set[str] = set()
    for edge in bay.bus_connection_edges:
        if edge.source in member_ids:
            anchors.add(edge.source)
        if edge.target in member_ids:
            anchors.add(edge.target)
    if not anchors:
        return tuple(sorted(member_ids))

    ordered: list[str] = []
    seen: set[str] = set()
    queue: deque[str] = deque(sorted(anchors))
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        ordered.append(current)
        for neighbor in sorted(adjacency[current]):
            if neighbor not in seen:
                queue.append(neighbor)
    ordered.extend(sorted(member_ids - seen))
    return tuple(ordered)


def _single_terminal_shunt_attachments(
    room: RoomGroup,
) -> tuple[ShuntAttachment, ...]:
    """Classify station shunts from symbol terminals plus topology evidence."""

    bus_nodes_by_group = {
        group.bus_group_id: {
            node.node_id
            for node in (*group.busbar_nodes, *group.backbone_junction_nodes)
        }
        for group in room.bus_groups
    }
    attachments: list[ShuntAttachment] = []
    for bay in sorted(room.bay_groups, key=lambda item: item.bay_id):
        members = {node.node_id: node for node in bay.members}
        internal_edges = tuple(bay.internal_edges)
        bus_edges = tuple(bay.bus_connection_edges)
        for member_id, node in sorted(members.items()):
            definition = resolve_symbol(node).definition
            if (
                definition.family not in {"GroundDisconnector", "SurgeArrester"}
                or len(definition.terminals) != 1
            ):
                continue
            incident_internal = tuple(
                edge
                for edge in internal_edges
                if member_id in {edge.source, edge.target}
            )
            incident_bus = tuple(
                edge for edge in bus_edges if member_id in {edge.source, edge.target}
            )
            incident = incident_internal + incident_bus
            if len(incident) != 1:
                continue
            edge = incident[0]
            parent_id = edge.target if edge.source == member_id else edge.source
            if incident_bus:
                candidate_bus_ids = tuple(
                    sorted(
                        bus_id
                        for bus_id in bay.bus_group_ids
                        if parent_id in bus_nodes_by_group.get(bus_id, set())
                    )
                )
                if len(candidate_bus_ids) != 1:
                    continue
                attachments.append(
                    ShuntAttachment(
                        member_node_id=member_id,
                        attachment_role="bus_attached_shunt",
                        parent_node_id=parent_id,
                        evidence_edge_id=edge.edge_id,
                        room_id=room.room_id,
                        bus_group_id=candidate_bus_ids[0],
                        bay_id=bay.bay_id,
                        bus_attachment_node_id=parent_id,
                    )
                )
                continue
            if parent_id not in members or len(bay.bus_group_ids) != 1:
                continue
            attachments.append(
                ShuntAttachment(
                    member_node_id=member_id,
                    attachment_role="bay_internal_shunt",
                    parent_node_id=parent_id,
                    evidence_edge_id=edge.edge_id,
                    room_id=room.room_id,
                    bus_group_id=bay.bus_group_ids[0],
                    bay_id=bay.bay_id,
                )
            )
    return tuple(
        sorted(
            attachments,
            key=lambda item: (
                item.bus_group_id,
                item.bay_id,
                item.member_node_id,
                item.evidence_edge_id,
            ),
        )
    )


def _build_stable_bus_bay_orders(
    room: RoomGroup,
    *,
    grammar_id: str,
) -> tuple[
    Mapping[str, tuple[str, ...]],
    Mapping[str, tuple[str, ...]],
    tuple[str, ...],
    Mapping[str, str | None],
    Mapping[str, tuple[str, ...]],
]:
    """Materialise all ID order/mapping inputs required by local geometry."""

    bus_groups = tuple(sorted(room.bus_groups, key=lambda group: group.bus_group_id))
    bay_by_id = {bay.bay_id: bay for bay in room.bay_groups}
    bus_order = {group.bus_group_id: index for index, group in enumerate(bus_groups)}
    bay_order_by_bus: dict[str, tuple[str, ...]] = {}
    for group in bus_groups:
        candidates = [
            bay_by_id[bay_id]
            for bay_id in group.bay_ids
            if bay_id in bay_by_id
        ]
        candidates.sort(
            key=lambda bay: _bay_order_key(
                bay,
                grammar_id=grammar_id,
                bus_position=bus_order[group.bus_group_id],
            )
        )
        bay_order_by_bus[group.bus_group_id] = tuple(
            bay.bay_id for bay in candidates
        )

    member_order_by_bay = {
        bay_id: _member_order_from_bus(bay_by_id[bay_id])
        for bay_id in sorted(bay_by_id)
    }

    port_bay_map: dict[str, str | None] = {}
    ports_by_bay: dict[str, tuple[str, ...]] = {}
    for bay_id, bay in bay_by_id.items():
        port_ids = tuple(sorted(port.port_id for port in bay.boundary_ports))
        ports_by_bay[bay_id] = port_ids
        for port_id in port_ids:
            port_bay_map[port_id] = bay_id
    direct_ports_by_bus = {
        group.bus_group_id: tuple(
            sorted(port.port_id for port in group.direct_boundary_ports)
        )
        for group in bus_groups
    }

    port_order: list[str] = []
    seen_ports: set[str] = set()
    for bus_group in bus_groups:
        bus_id = bus_group.bus_group_id
        # Direct bus ports share the bus row; keep them before the attached
        # bay columns while preserving each bay's stable order.
        for port_id in direct_ports_by_bus.get(bus_id, ()):
            if port_id not in seen_ports:
                port_order.append(port_id)
                seen_ports.add(port_id)
        for bay_id in bay_order_by_bus.get(bus_id, ()):
            for port_id in ports_by_bay.get(bay_id, ()):
                if port_id not in seen_ports:
                    port_order.append(port_id)
                    seen_ports.add(port_id)

    all_port_ids = {
        port.port_id for port in room.boundary_ports
    }
    unassigned_member_ids = tuple(sorted(room.unassigned_member_node_ids))
    unassigned_port_ids = tuple(sorted(
        set(room.unassigned_boundary_port_ids)
        | (all_port_ids - set(port_order))
    ))
    for port_id in unassigned_port_ids:
        port_bay_map.setdefault(port_id, None)
        if port_id not in seen_ports:
            port_order.append(port_id)
            seen_ports.add(port_id)

    unassigned = {
        "member_node_ids": unassigned_member_ids,
        "boundary_port_ids": unassigned_port_ids,
    }
    return (
        MappingProxyType({key: tuple(value) for key, value in bay_order_by_bus.items()}),
        MappingProxyType({key: tuple(value) for key, value in member_order_by_bay.items()}),
        tuple(port_order),
        MappingProxyType(dict(sorted(port_bay_map.items()))),
        MappingProxyType(unassigned),
    )


@dataclass(frozen=True)
class DrawingRuleSet:
    global_style_profile: GlobalStyleProfile = field(default_factory=GlobalStyleProfile)
    station_archetypes: Mapping[str, StationArchetype] = field(default_factory=_station_archetypes)
    bus_bay_grammars: Mapping[str, BusBayGrammar] = field(default_factory=_bus_bay_grammars)
    device_glyph_profile: DeviceGlyphProfile = field(default_factory=DeviceGlyphProfile)
    line_routing_profile: LineRoutingProfile = field(default_factory=LineRoutingProfile)
    label_placement_profile: LabelPlacementProfile = field(default_factory=LabelPlacementProfile)
    initial_layout_profile: DeterministicInitialLayoutProfile = field(
        default_factory=DeterministicInitialLayoutProfile
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "station_archetypes", MappingProxyType(dict(self.station_archetypes)))
        object.__setattr__(self, "bus_bay_grammars", MappingProxyType(dict(self.bus_bay_grammars)))

    @property
    def global_style(self) -> GlobalStyleProfile:
        return self.global_style_profile

    @property
    def device_glyphs(self) -> DeviceGlyphProfile:
        return self.device_glyph_profile

    @property
    def line_routing(self) -> LineRoutingProfile:
        return self.line_routing_profile

    @property
    def label_placement(self) -> LabelPlacementProfile:
        return self.label_placement_profile

    def plan_room(self, room: RoomGroup) -> StationArchetypePlan:
        enriched = room if room.bus_groups or room.bay_groups else build_bus_bay_groups(room)
        busbars = tuple(node for node in room.members if _node_type_code(node) == _BUSBAR_CODE)
        has_transformer = any(_node_type_code(node) == _TRANSFORMER_CODE for node in room.members)
        features = {
            "busbar_count": len(busbars),
            "bus_group_count": len(enriched.bus_groups),
            "bay_group_count": len(enriched.bay_groups),
            "has_transformer": has_transformer,
            "unassigned_member_count": len(enriched.unassigned_member_node_ids),
            "unassigned_boundary_port_count": len(enriched.unassigned_boundary_port_ids),
        }
        fallback: tuple[FallbackRecord, ...] = ()
        if len(busbars) == 1 and has_transformer:
            rule_id = "compact_transformer"
            basis = "one_busbar_and_transformer"
        elif len(busbars) == 1:
            rule_id = "single_bus_row"
            basis = "one_busbar"
        elif len(busbars) >= 2 and len(enriched.bus_groups) >= 2 and enriched.bay_groups:
            rule_id = "multi_bus_multi_bay"
            basis = "multiple_topology_separated_bus_groups_with_bays"
        else:
            rule_id = "generic_room"
            basis = "conservative_fallback"
            reason = "no physical busbar" if not busbars else "ambiguous multi-bus topology"
            fallback = (
                FallbackRecord(
                    scope="station_archetype",
                    object_id=room.room_id,
                    rule_id="station_archetype_match",
                    reason=reason,
                    fallback=rule_id,
                    source_ids=tuple(sorted({source_id for node in room.members for source_id in node.source_row_ids})),
                ),
            )
        archetype = self.station_archetypes[rule_id]
        return StationArchetypePlan(room.room_id, rule_id, archetype.grammar_id, basis, features, fallback)

    def build_bus_bay_plan(self, room: RoomGroup) -> BusBayLayoutPlan:
        enriched = room if room.bus_groups or room.bay_groups else build_bus_bay_groups(room)
        station_plan = self.plan_room(enriched)
        fallbacks = list(station_plan.fallbacks)
        if enriched.unassigned_member_node_ids or enriched.unassigned_boundary_port_ids:
            fallbacks.append(
                FallbackRecord(
                    scope="bus_bay_grammar",
                    object_id=room.room_id,
                    rule_id=station_plan.grammar_id,
                    reason="topology partition contains unassigned room content",
                    fallback="preserve_unassigned_in_generic_stable_order",
                    source_ids=(
                        tuple(enriched.unassigned_member_node_ids)
                        + tuple(enriched.unassigned_boundary_port_ids)
                    ),
                )
            )
        (
            bay_order_by_bus,
            member_order_by_bay,
            port_order,
            port_bay_map,
            unassigned,
        ) = _build_stable_bus_bay_orders(
            enriched,
            grammar_id=station_plan.grammar_id,
        )
        return BusBayLayoutPlan(
            room_id=room.room_id,
            grammar_id=station_plan.grammar_id,
            bus_groups=enriched.bus_groups,
            bay_groups=enriched.bay_groups,
            unassigned_member_node_ids=enriched.unassigned_member_node_ids,
            unassigned_boundary_port_ids=enriched.unassigned_boundary_port_ids,
            bus_group_order=tuple(group.bus_group_id for group in enriched.bus_groups),
            bay_group_order=tuple(group.bay_id for group in enriched.bay_groups),
            fallbacks=tuple(fallbacks),
            bay_order_by_bus=bay_order_by_bus,
            member_order_by_bay=member_order_by_bay,
            port_order=port_order,
            port_bay_map=port_bay_map,
            unassigned=unassigned,
            shunt_attachments=_single_terminal_shunt_attachments(enriched),
        )

    def resolve_node_glyph(self, node: DiagramNode) -> GlyphResolution:
        return self.device_glyph_profile.resolve(node)

    def resolve_edge_style(self, edge: DiagramEdge, skeleton: object | None = None) -> EdgeRouteResolution:
        return self.line_routing_profile.resolve(edge, skeleton)

    def resolve_room_route_constraints(
        self,
        display_graph: DisplayGraph,
    ) -> RoomRouteConstraintPlan:
        """Resolve immutable station hard-route contracts from room facts.

        Room membership and boundary interfaces are deliberately read only
        from ``DisplayGraph.room_groups``.  In particular, this method does
        not consult node attributes or infer a missing ``BoundaryPort`` from
        an endpoint's apparent station ID.
        """

        constraint_id = DEFAULT_ROOM_ROUTE_CONSTRAINT_ID
        room_groups = tuple(
            sorted(display_graph.room_groups, key=lambda group: group.room_id)
        )
        all_room_ids = tuple(sorted({group.room_id for group in room_groups}))

        member_rooms: dict[str, set[str]] = {}
        internal_rooms_by_edge: dict[str, set[str]] = {}
        ports_by_edge: dict[str, list[tuple[str, object]]] = {}
        for room in room_groups:
            for node in room.members:
                member_rooms.setdefault(node.node_id, set()).add(room.room_id)
            for edge in room.internal_edges:
                internal_rooms_by_edge.setdefault(edge.edge_id, set()).add(
                    room.room_id
                )
            for port in room.boundary_ports:
                ports_by_edge.setdefault(port.display_edge_id, []).append(
                    (room.room_id, port)
                )

        contracts: dict[str, RoomRouteConstraint] = {}
        plan_fallbacks: list[FallbackRecord] = []
        for edge in sorted(display_graph.edges, key=lambda item: item.edge_id):
            source_rooms = tuple(sorted(member_rooms.get(edge.source, ())))
            target_rooms = tuple(sorted(member_rooms.get(edge.target, ())))
            endpoint_rooms = tuple(sorted(set(source_rooms) | set(target_rooms)))
            same_room_ids = tuple(sorted(set(source_rooms) & set(target_rooms)))
            edge_ports = tuple(
                sorted(
                    ports_by_edge.get(edge.edge_id, ()),
                    key=lambda item: (item[0], str(item[1].port_id)),
                )
            )

            source_ids = set(edge.source_row_ids or edge.evidence_edge_ids)
            for _, port in edge_ports:
                source_ids.update(port.source_row_ids or port.evidence_edge_ids)
            fallback_source_ids = tuple(sorted(source_ids))
            edge_fallbacks: list[FallbackRecord] = []

            def record_failure(reason: str) -> None:
                record = FallbackRecord(
                    scope="room_route_constraints",
                    object_id=edge.edge_id,
                    rule_id=constraint_id,
                    reason=reason,
                    fallback="preserve_confirmed_room_route_facts_only",
                    source_ids=fallback_source_ids,
                )
                edge_fallbacks.append(record)
                plan_fallbacks.append(record)

            valid_ports: list[tuple[str, object]] = []
            seen_port_ids: set[str] = set()
            invalid_port_evidence = False
            endpoint_ids = {edge.source, edge.target}
            for room_id, port in edge_ports:
                port_id = str(port.port_id)
                port_endpoints = {port.internal_node_id, port.external_node_id}
                valid = (
                    port.room_id == room_id
                    and port_id not in seen_port_ids
                    and port_endpoints == endpoint_ids
                    and port.internal_node_id in member_rooms
                    and room_id in member_rooms.get(port.internal_node_id, set())
                    and room_id
                    not in member_rooms.get(port.external_node_id, set())
                )
                if not valid:
                    invalid_port_evidence = True
                    continue
                seen_port_ids.add(port_id)
                valid_ports.append((room_id, port))

            valid_port_ids = tuple(sorted(str(port.port_id) for _, port in valid_ports))
            valid_port_rooms = {room_id for room_id, _ in valid_ports}
            internal_room_id: str | None = None

            if len(source_rooms) > 1 or len(target_rooms) > 1:
                record_failure("ambiguous room membership for display edge")
            elif len(same_room_ids) > 1:
                record_failure("ambiguous internal room for display edge")
            elif same_room_ids:
                internal_room_id = same_room_ids[0]
                if edge_ports:
                    record_failure(
                        "ambiguous BoundaryPort evidence for an internal edge"
                    )
                listed_internal = internal_rooms_by_edge.get(edge.edge_id, set())
                if listed_internal and listed_internal != {internal_room_id}:
                    record_failure("conflicting internal room evidence")
            else:
                listed_internal = internal_rooms_by_edge.get(edge.edge_id, set())
                if listed_internal:
                    record_failure("internal edge does not have same-room endpoints")

                if endpoint_rooms:
                    if invalid_port_evidence or set(valid_port_rooms) != set(endpoint_rooms):
                        if edge_ports:
                            record_failure(
                                "ambiguous BoundaryPort evidence for a room-boundary edge"
                            )
                        else:
                            record_failure(
                                "missing BoundaryPort for a room-boundary edge"
                            )
                elif edge_ports:
                    record_failure(
                        "BoundaryPort evidence has no room-group endpoint"
                    )

            involved_rooms = set(endpoint_rooms) | valid_port_rooms
            forbidden_room_ids = tuple(
                room_id for room_id in all_room_ids if room_id not in involved_rooms
            )
            contract = RoomRouteConstraint(
                edge_id=edge.edge_id,
                internal_room_id=internal_room_id,
                authorized_port_ids=valid_port_ids,
                forbidden_room_ids=forbidden_room_ids,
                fallbacks=tuple(edge_fallbacks),
            )
            contracts[edge.edge_id] = contract

        return RoomRouteConstraintPlan(
            by_edge_id=contracts,
            constraint_id=constraint_id,
            fallbacks=tuple(plan_fallbacks),
        )

    def to_metadata(self) -> dict[str, object]:
        return {
            "schema_version": DRAWING_RULE_SCHEMA_VERSION,
            "global_style_profile": self.global_style_profile.to_metadata(),
            "station_archetypes": {key: value.to_metadata() for key, value in sorted(self.station_archetypes.items())},
            "bus_bay_grammars": {key: value.to_metadata() for key, value in sorted(self.bus_bay_grammars.items())},
            "device_glyph_profile": self.device_glyph_profile.to_metadata(),
            "line_routing_profile": self.line_routing_profile.to_metadata(),
            "label_placement_profile": self.label_placement_profile.to_metadata(),
            "initial_layout_profile": self.initial_layout_profile.to_metadata(),
        }


def default_drawing_rule_set() -> DrawingRuleSet:
    return DrawingRuleSet()


__all__ = [
    "BusBayGrammar", "BusBayLayoutPlan", "DEFAULT_ROOM_ROUTE_CONSTRAINT_ID",
    "DeterministicInitialLayoutProfile", "DeviceGlyphProfile", "DrawingRuleSet", "EdgeRoutePolicy",
    "EdgeRouteResolution", "FallbackRecord", "GlobalStyleProfile",
    "GlyphResolution", "GlyphSpec", "LabelPlacementProfile", "LabelPolicy",
    "LineRoutingProfile", "RoomRouteConstraint", "RoomRouteConstraintPlan",
    "RuleRecord", "StationArchetype", "StationArchetypePlan", "StationMatchSpec",
    "default_drawing_rule_set",
]
