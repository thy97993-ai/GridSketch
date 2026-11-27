"""Self-contained, script-free SVG renderer for auditable diagram specs."""

from __future__ import annotations

import base64
import gzip
import re
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from itertools import permutations
from math import atan2, cos, degrees, hypot, isfinite, radians, sin
from statistics import median
from types import MappingProxyType

from .diagrams import DiagramEdge, DiagramNode, DiagramSpec, DisplayGraph
from .drawing_rules import (
    STATION_BOUNDARY_PREVIEW_DASHARRAY,
    estimated_label_text_width,
    persistent_device_label,
)
from .layout import BoundaryPortAnchor, LayoutResult, Point, RoomFrame, STATION_SINGLE_BAY_PITCH
from .outputs import stable_json_dumps
from .svg_contract import SVG_SEMANTIC_CONTRACT_ID, build_svg_semantic_contract
from .models import IncidenceTopology, OperatingSnapshot
from .symbols import (
    STATEFUL_SYMBOL_KEYS,
    parameterized_symbol_rule,
    resolve_symbol,
    resolve_symbol_key,
    state_overlay_for,
    symbol_library_defs,
)


_CSS_TOKEN = re.compile(r"[^a-z0-9_-]+")
_RIGHT_LABEL_GUTTER = 260.0
_NODE_LABEL_FONT_SIZE = 11.0
_ONE_TERMINAL_GROUNDING_SYMBOL_KEYS = frozenset(
    {"1323", "1709", "1328", "surge_arrester"}
)


_MISSING = object()
_DEFAULT_CANVAS_BACKGROUND = "#fbfdff"
_DEFAULT_EDGE_STROKE = "#64748b"
_DEFAULT_NODE_FILL = "#ffffff"
_DEFAULT_NODE_STROKE = "#0f172a"
_DEFAULT_STATION_NODE_FILL = "#ecfeff"
_DEFAULT_STATION_NODE_STROKE = "#0e7490"
_DEFAULT_STATION_BOUNDARY_FILL = "#f8fafc"
_DEFAULT_STATION_BOUNDARY_STROKE = "#94a3b8"
_DEFAULT_STATION_BUS_STROKE = "#111111"
_DEFAULT_STATION_INTERNAL_CONDUCTOR_STROKE = "#808080"
_DEFAULT_TERMINAL_MARKER_STROKE = "#00c8ff"
_DEFAULT_BOUNDARY_PORT_STROKE = "#ff0000"
_DEFAULT_LABEL_FONT_FAMILY = '"Microsoft YaHei", "Noto Sans CJK SC", sans-serif'
_DEFAULT_LABEL_FILL = "#0f172a"


@dataclass(frozen=True)
class _ResolvedDrawingRules:
    """Renderer view of the optional DrawingRuleSet profiles."""

    canvas_background: str = _DEFAULT_CANVAS_BACKGROUND
    edge_stroke: str = _DEFAULT_EDGE_STROKE
    edge_stroke_width: float = 1.6
    node_fill: str = _DEFAULT_NODE_FILL
    node_stroke: str = _DEFAULT_NODE_STROKE
    node_stroke_width: float = 1.7
    station_node_fill: str = _DEFAULT_STATION_NODE_FILL
    station_node_stroke: str = _DEFAULT_STATION_NODE_STROKE
    station_boundary_fill: str = _DEFAULT_STATION_BOUNDARY_FILL
    station_boundary_stroke: str = _DEFAULT_STATION_BOUNDARY_STROKE
    station_boundary_width: float = 1.2
    station_route_inset: float = 0.0
    station_bus_stroke: str = _DEFAULT_STATION_BUS_STROKE
    station_internal_conductor_stroke: str = _DEFAULT_STATION_INTERNAL_CONDUCTOR_STROKE
    terminal_marker_stroke: str = _DEFAULT_TERMINAL_MARKER_STROKE
    boundary_port_stroke: str = _DEFAULT_BOUNDARY_PORT_STROKE
    boundary_marker_inset: float = 12.0
    bus_overhang_pitch_ratio: float = 0.5
    label_font_family: str = _DEFAULT_LABEL_FONT_FAMILY
    label_font_size: float = _NODE_LABEL_FONT_SIZE
    station_title_font_size: float = 28.0
    label_fill: str = _DEFAULT_LABEL_FILL
    right_label_gutter: float = _RIGHT_LABEL_GUTTER
    device_glyph_profile: object | None = None
    line_routing_profile: object | None = None
    label_placement_profile: object | None = None


def _rule_member(source: object | None, name: str) -> object:
    if source is None:
        return _MISSING
    if isinstance(source, Mapping) and name in source:
        return source[name]
    try:
        return getattr(source, name)
    except AttributeError:
        return _MISSING


def _rule_lookup(source: object | None, names: tuple[str, ...]) -> object:
    for name in names:
        value = _rule_member(source, name)
        if value is not _MISSING and value is not None:
            return value
    return _MISSING


def _rule_section(source: object | None, names: tuple[str, ...]) -> object | None:
    value = _rule_lookup(source, names)
    return None if value is _MISSING else value


def _first_rule(
    sources: tuple[object | None, ...],
    names: tuple[str, ...],
    default: object,
) -> object:
    for source in sources:
        value = _rule_lookup(source, names)
        if value is not _MISSING:
            return value
    return default


def _css_value(value: object, default: str) -> str:
    if isinstance(value, (tuple, list)):
        value = ", ".join(str(item) for item in value)
    text = str(value).strip()
    return text if text and not any(char in text for char in ";{}<>") else default


def _positive_float(value: object, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) and number > 0.0 else default


def _css_number(value: float, default: str) -> str:
    return default if abs(value - float(default)) < 1e-9 else f"{value:g}"


def _resolve_drawing_rules(drawing_rules: object | None) -> _ResolvedDrawingRules:
    """Resolve the three profiles while keeping legacy calls unchanged."""

    if drawing_rules is None:
        return _ResolvedDrawingRules()
    global_style = _rule_section(drawing_rules, ("global_style", "global_style_profile"))
    if global_style is None:
        global_style = drawing_rules

    def section(*names: str) -> object | None:
        return _rule_section(global_style, tuple(names))

    def value(sources: tuple[object | None, ...], *names: str, default: object) -> object:
        return _first_rule(sources, tuple(names), default)

    canvas = section("canvas", "canvas_style")
    edge = section("edge", "edge_style")
    node = section("node", "node_style")
    station = section("station_boundary", "station_boundary_style", "station")
    label = section("label", "label_style", "typography")
    layout = section("layout", "label_safety", "right_label_safety")
    spacing = section("spacing_levels", "spacing", "station_spacing")
    root = (global_style, drawing_rules)
    canvas_sources = (canvas, *root)
    edge_sources = (edge, *root)
    node_sources = (node, *root)
    station_sources = (station, *root)
    label_sources = (label, *root)
    layout_sources = (layout, *root)
    return _ResolvedDrawingRules(
        canvas_background=_css_value(value(canvas_sources, "background", "canvas_background", "canvas_fill", default=_DEFAULT_CANVAS_BACKGROUND), _DEFAULT_CANVAS_BACKGROUND),
        edge_stroke=_css_value(value(edge_sources, "stroke", "edge_stroke", "edge_color", "color", default=_DEFAULT_EDGE_STROKE), _DEFAULT_EDGE_STROKE),
        edge_stroke_width=_positive_float(value(edge_sources, "stroke_width", "edge_stroke_width", "width", default=1.6), 1.6),
        node_fill=_css_value(value(node_sources, "fill", "node_fill", default=_DEFAULT_NODE_FILL), _DEFAULT_NODE_FILL),
        node_stroke=_css_value(value(node_sources, "stroke", "node_stroke", "border_color", default=_DEFAULT_NODE_STROKE), _DEFAULT_NODE_STROKE),
        node_stroke_width=_positive_float(value(node_sources, "stroke_width", "node_stroke_width", "width", default=1.7), 1.7),
        station_node_fill=_css_value(value(station_sources, "station_node_fill", "station_fill", "fill", default=_DEFAULT_STATION_NODE_FILL), _DEFAULT_STATION_NODE_FILL),
        station_node_stroke=_css_value(value(station_sources, "station_node_stroke", "station_stroke", "stroke", default=_DEFAULT_STATION_NODE_STROKE), _DEFAULT_STATION_NODE_STROKE),
        station_boundary_fill=_css_value(value(station_sources, "station_boundary_fill", "room_fill", "boundary_fill", "fill", default=_DEFAULT_STATION_BOUNDARY_FILL), _DEFAULT_STATION_BOUNDARY_FILL),
        station_boundary_stroke=_css_value(value(station_sources, "station_boundary_stroke", "room_stroke", "boundary_stroke", "stroke", default=_DEFAULT_STATION_BOUNDARY_STROKE), _DEFAULT_STATION_BOUNDARY_STROKE),
        station_boundary_width=_positive_float(value(station_sources, "boundary_width", "station_boundary_width", "stroke_width", "width", default=1.2), 1.2),
        station_route_inset=_positive_float(value(station_sources, "station_route_inset", "route_inset", default=1e-9), 1e-9),
        station_bus_stroke=_css_value(value(station_sources, "station_bus_stroke", "bus_stroke", default=_DEFAULT_STATION_BUS_STROKE), _DEFAULT_STATION_BUS_STROKE),
        station_internal_conductor_stroke=_css_value(value(station_sources, "station_internal_conductor_stroke", "internal_conductor_stroke", default=_DEFAULT_STATION_INTERNAL_CONDUCTOR_STROKE), _DEFAULT_STATION_INTERNAL_CONDUCTOR_STROKE),
        terminal_marker_stroke=_css_value(value(station_sources, "terminal_marker_stroke", "connection_marker_stroke", default=_DEFAULT_TERMINAL_MARKER_STROKE), _DEFAULT_TERMINAL_MARKER_STROKE),
        boundary_port_stroke=_css_value(value(station_sources, "boundary_port_stroke", "outgoing_marker_stroke", default=_DEFAULT_BOUNDARY_PORT_STROKE), _DEFAULT_BOUNDARY_PORT_STROKE),
        boundary_marker_inset=_positive_float(value((spacing, *station_sources), "boundary_port_inner", "boundary_marker_inset", default=12.0), 12.0),
        bus_overhang_pitch_ratio=_positive_float(value(station_sources, "bus_overhang_pitch_ratio", default=0.5), 0.5),
        label_font_family=_css_value(value(label_sources, "font_family", "label_font_family", "font", default=_DEFAULT_LABEL_FONT_FAMILY), _DEFAULT_LABEL_FONT_FAMILY),
        label_font_size=_positive_float(value(label_sources, "font_size", "label_font_size", "size", default=_NODE_LABEL_FONT_SIZE), _NODE_LABEL_FONT_SIZE),
        station_title_font_size=_positive_float(value(label_sources, "station_title_font_size", "room_title_font_size", default=28.0), 28.0),
        label_fill=_css_value(value(label_sources, "fill", "label_fill", "color", default=_DEFAULT_LABEL_FILL), _DEFAULT_LABEL_FILL),
        right_label_gutter=_positive_float(value(layout_sources, "right_label_gutter", "right_label_safety_area", "gutter", "width", default=_RIGHT_LABEL_GUTTER), _RIGHT_LABEL_GUTTER),
        device_glyph_profile=_rule_section(drawing_rules, ("device_glyphs", "device_glyph_profile", "device_glyph")),
        line_routing_profile=_rule_section(drawing_rules, ("line_routing", "line_routing_profile", "routing")),
        label_placement_profile=_rule_section(drawing_rules, ("label_placement", "label_placement_profile", "labels")),
    )

@dataclass(frozen=True)
class _LabelPlacement:
    x: float
    y: float
    anchor: str
    box: tuple[float, float, float, float]
    font_size: float = _NODE_LABEL_FONT_SIZE
    room_overflow_count: int = 0
    line_overlap_count: int = 0
    node_overlap_count: int = 0
    label_overlap_count: int = 0
    owner_ambiguity_count: int = 0
    detached_count: int = 0
    strategy: str = "generic"


@dataclass(frozen=True)
class _RoomGeometry:
    room_id: str
    name: str
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class _StationTemplateNodeGeometry:
    """Topology-derived station role consumed by the local SVG router."""

    room_id: str
    bus_id: str
    bay_id: str | None
    bus_y: float
    bay_x: float | None
    bay_order: int | None = None
    member_order: int | None = None
    attachment_role: str = ""
    attachment_edge_id: str = ""
    attachment_anchor: Point | None = None


@dataclass(frozen=True)
class _StationBusRail:
    room_id: str
    bus_id: str
    start: Point
    end: Point
    pitch: float
    bay_count: int
    bay_xs: tuple[float, ...] = ()


@dataclass(frozen=True)
class _LocalCrossingOverlay:
    """One local visual separation for an unrelated strict route crossing."""

    point: Point
    start: Point
    end: Point
    overpass_edge: DiagramEdge
    underpass_edge_id: str
    kind: str = "unconnected-strict-interior"


@dataclass(frozen=True)
class GlyphRoutingGeometry:
    """Final rotations and electrical ports shared by routing and SVG."""

    rotations: Mapping[str, float]
    visual_ports: Mapping[str, Mapping[str, tuple[float, float]]]
    port_axes: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "rotations",
            MappingProxyType(dict(self.rotations)),
        )
        object.__setattr__(
            self,
            "visual_ports",
            MappingProxyType(
                {
                    node_id: MappingProxyType(dict(ports))
                    for node_id, ports in self.visual_ports.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "port_axes",
            MappingProxyType(dict(self.port_axes)),
        )


@dataclass(frozen=True)
class _StationBoundaryPortIncomingRoute:
    inner_point: Point
    port_ids: tuple[str, ...]


@dataclass(frozen=True)
class _StationBoundaryPortPreview:
    room_id: str
    side: str
    incoming_routes: tuple[_StationBoundaryPortIncomingRoute, ...]
    marker_point: Point
    frame_point: Point
    outer_point: Point
    port_ids: tuple[str, ...]
    preview_kind: str = "line_end"


def _station_template_node_geometry(
    room_local_layouts: Mapping[str, object],
) -> dict[str, _StationTemplateNodeGeometry]:
    """Materialise BusGroup/BayGroup membership in display coordinates."""

    geometry: dict[str, _StationTemplateNodeGeometry] = {}
    for room_id, local in sorted(room_local_layouts.items()):
        origin = getattr(local, "origin", Point(0.0, 0.0))
        bus_positions = getattr(local, "bus_positions", {})
        bay_positions = getattr(local, "bay_positions", {})
        bus_members = getattr(local, "bus_member_ids_by_bus", {})
        bay_order_by_bus = getattr(local, "bay_order_by_bus", {})
        member_order_by_bay = getattr(local, "member_order_by_bay", {})
        local_metadata = getattr(local, "metadata", {})
        raw_attachments = (
            local_metadata.get("shunt_attachments", ())
            if isinstance(local_metadata, Mapping)
            else ()
        )
        attachments_by_member: dict[str, tuple[str, str, Point]] = {}
        for raw_attachment in raw_attachments:
            if not isinstance(raw_attachment, Mapping):
                continue
            member_id = str(raw_attachment.get("member_node_id") or "")
            role = str(raw_attachment.get("attachment_role") or "")
            edge_id = str(raw_attachment.get("evidence_edge_id") or "")
            anchor = raw_attachment.get("attachment_anchor")
            if (
                not member_id
                or role not in {"bay_internal_shunt", "bus_attached_shunt"}
                or not isinstance(anchor, (tuple, list))
                or len(anchor) != 2
            ):
                continue
            try:
                anchor_point = Point(
                    origin.x + float(anchor[0]),
                    origin.y + float(anchor[1]),
                )
            except (TypeError, ValueError):
                continue
            attachments_by_member[member_id] = (role, edge_id, anchor_point)

        bus_y_by_id = {
            str(bus_id): origin.y + point.y
            for bus_id, point in bus_positions.items()
        }
        bus_id_by_bay = {}
        bay_order_by_id = {}
        for bus_id, bay_ids in bay_order_by_bus.items():
            for bay_order, bay_id in enumerate(bay_ids):
                bus_id_by_bay[str(bay_id)] = str(bus_id)
                bay_order_by_id[str(bay_id)] = bay_order
        for bus_id, node_ids in bus_members.items():
            stable_bus_id = str(bus_id)
            bus_y = bus_y_by_id.get(stable_bus_id)
            if bus_y is None:
                continue
            for node_id in node_ids:
                geometry.setdefault(
                    str(node_id),
                    _StationTemplateNodeGeometry(
                        room_id=str(room_id),
                        bus_id=stable_bus_id,
                        bay_id=None,
                        bus_y=bus_y,
                        bay_x=None,
                        bay_order=None,
                        member_order=None,
                    ),
                )
        for bay_id, node_ids in member_order_by_bay.items():
            stable_bay_id = str(bay_id)
            bus_id = bus_id_by_bay.get(stable_bay_id)
            bay_position = bay_positions.get(stable_bay_id)
            if bus_id is None or bay_position is None or bus_id not in bus_y_by_id:
                continue
            for member_order, node_id in enumerate(node_ids):
                attachment = attachments_by_member.get(str(node_id))
                geometry.setdefault(
                    str(node_id),
                    _StationTemplateNodeGeometry(
                        room_id=str(room_id),
                        bus_id=bus_id,
                        bay_id=stable_bay_id,
                        bus_y=bus_y_by_id[bus_id],
                        bay_x=origin.x + bay_position.x,
                        bay_order=bay_order_by_id.get(stable_bay_id),
                        member_order=member_order,
                        attachment_role=attachment[0] if attachment else "",
                        attachment_edge_id=attachment[1] if attachment else "",
                        attachment_anchor=attachment[2] if attachment else None,
                    ),
                )
    return geometry


def _station_bus_rails(
    room_local_layouts: Mapping[str, object],
    *,
    overhang_pitch_ratio: float = 0.5,
    single_bay_pitch: float = STATION_SINGLE_BAY_PITCH,
) -> tuple[_StationBusRail, ...]:
    """Build visual bus rails from BusGroup/BayGroup geometry only.

    The rail is a drawing primitive, not a synthetic electrical edge.  Its
    extent follows the model SVG convention: one half of the local bay
    pitch beyond the first and last outgoing bay.
    """

    rails: list[_StationBusRail] = []
    ratio = max(0.0, float(overhang_pitch_ratio))
    for room_id, local in sorted(room_local_layouts.items()):
        origin = getattr(local, "origin", Point(0.0, 0.0))
        bus_positions = getattr(local, "bus_positions", {})
        bay_positions = getattr(local, "bay_positions", {})
        bay_order_by_bus = getattr(local, "bay_order_by_bus", {})
        for bus_id, bay_ids in sorted(bay_order_by_bus.items()):
            bus_position = bus_positions.get(bus_id)
            if bus_position is None:
                continue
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
            extension = ratio * pitch
            y = origin.y + bus_position.y
            rails.append(
                _StationBusRail(
                    room_id=str(room_id),
                    bus_id=str(bus_id),
                    start=Point(bay_xs[0] - extension, y),
                    end=Point(bay_xs[-1] + extension, y),
                    pitch=pitch,
                    bay_count=len(bay_xs),
                    bay_xs=tuple(bay_xs),
                )
            )
    return tuple(rails)


def _station_boundary_port_previews(
    room_frames: Mapping[str, RoomFrame],
    *,
    marker_inset: float = 12.0,
) -> tuple[_StationBoundaryPortPreview, ...]:
    """Collapse coincident evidence-backed BoundaryPorts into one exit glyph."""

    grouped: dict[tuple[str, str, str, float, float], list[BoundaryPortAnchor]] = {}
    for room_id, frame in sorted(room_frames.items()):
        for anchor in sorted(frame.port_anchors, key=lambda item: item.port_id):
            key = (
                str(room_id),
                anchor.side,
                str(getattr(anchor, "preview_kind", "line_end")),
                round(anchor.frame_point.x, 6),
                round(anchor.frame_point.y, 6),
            )
            grouped.setdefault(key, []).append(anchor)
    previews = []
    inset = max(0.0, float(marker_inset))
    for (
        room_id,
        side,
        preview_kind,
        _,
        _,
    ), anchors in sorted(grouped.items()):
        representative = anchors[0]
        frame = representative.frame_point
        marker_point = frame
        if preview_kind != "direct_bus_continuation":
            marker_point = {
                "top": Point(frame.x, frame.y + inset),
                "bottom": Point(frame.x, frame.y - inset),
                "left": Point(frame.x + inset, frame.y),
                "right": Point(frame.x - inset, frame.y),
            }.get(side, frame)
            if side in {"top", "bottom"}:
                lower = max(min(anchor.inner_point.y, frame.y) for anchor in anchors)
                upper = min(max(anchor.inner_point.y, frame.y) for anchor in anchors)
                marker_point = Point(
                    marker_point.x,
                    min(max(marker_point.y, lower), upper),
                )
            elif side in {"left", "right"}:
                lower = max(min(anchor.inner_point.x, frame.x) for anchor in anchors)
                upper = min(max(anchor.inner_point.x, frame.x) for anchor in anchors)
                marker_point = Point(
                    min(max(marker_point.x, lower), upper),
                    marker_point.y,
                )

        anchors_by_inner: dict[tuple[float, float], list[BoundaryPortAnchor]] = {}
        for anchor in anchors:
            inner_key = (
                round(anchor.inner_point.x, 6),
                round(anchor.inner_point.y, 6),
            )
            anchors_by_inner.setdefault(inner_key, []).append(anchor)
        unique_inner_anchors = tuple(group[0] for group in anchors_by_inner.values())
        if side in {"top", "bottom"}:
            collinear = all(
                abs(anchor.inner_point.x - frame.x) <= 1e-6
                for anchor in unique_inner_anchors
            )
        elif side in {"left", "right"}:
            collinear = all(
                abs(anchor.inner_point.y - frame.y) <= 1e-6
                for anchor in unique_inner_anchors
            )
        else:
            collinear = False
        if collinear:
            farthest = max(
                unique_inner_anchors,
                key=lambda anchor: (
                    (anchor.inner_point.x - marker_point.x) ** 2
                    + (anchor.inner_point.y - marker_point.y) ** 2,
                    anchor.port_id,
                ),
            )
            incoming_routes = (
                _StationBoundaryPortIncomingRoute(
                    inner_point=farthest.inner_point,
                    port_ids=tuple(sorted(anchor.port_id for anchor in anchors)),
                ),
            )
        else:
            incoming_routes = tuple(
                _StationBoundaryPortIncomingRoute(
                    inner_point=inner_anchors[0].inner_point,
                    port_ids=tuple(
                        sorted(anchor.port_id for anchor in inner_anchors)
                    ),
                )
                for _, inner_anchors in sorted(anchors_by_inner.items())
            )
        previews.append(
            _StationBoundaryPortPreview(
                room_id=room_id,
                side=side,
                incoming_routes=incoming_routes,
                marker_point=marker_point,
                frame_point=representative.frame_point,
                outer_point=representative.outer_point,
                port_ids=tuple(sorted(anchor.port_id for anchor in anchors)),
                preview_kind=preview_kind,
            )
        )
    return tuple(previews)


def _dom_id(prefix: str, stable_value: str) -> str:
    reversible_token = "-".join(f"{ord(character):x}" for character in stable_value)
    return f"{prefix}-{reversible_token}"


def _attr(value: object) -> str:
    return escape(str(value), quote=True)


def _text(value: object) -> str:
    return escape(str(value), quote=False)


def _css_token(value: str) -> str:
    token = _CSS_TOKEN.sub("-", value.casefold()).strip("-")
    return token or "unknown"


def _route_segments(route: tuple[Point, ...]) -> tuple[tuple[Point, Point], ...]:
    return tuple(zip(route, route[1:]))


def _normalise_route(points: tuple[Point, ...]) -> tuple[Point, ...]:
    compact: list[Point] = []
    for point in points:
        if compact and point == compact[-1]:
            continue
        compact.append(point)
    changed = True
    while changed and len(compact) > 2:
        changed = False
        reduced = [compact[0]]
        for index in range(1, len(compact) - 1):
            previous = reduced[-1]
            current = compact[index]
            following = compact[index + 1]
            if (
                abs(previous.x - current.x) < 1e-6
                and abs(current.x - following.x) < 1e-6
            ) or (
                abs(previous.y - current.y) < 1e-6
                and abs(current.y - following.y) < 1e-6
            ):
                changed = True
                continue
            reduced.append(current)
        reduced.append(compact[-1])
        compact = reduced
    return tuple(compact)


def _estimated_text_width(
    value: str,
    *,
    font_size: float = _NODE_LABEL_FONT_SIZE,
) -> float:
    """Conservatively estimate browser text width without a font runtime."""

    return estimated_label_text_width(value, font_size=font_size)


def _text_box(
    x: float,
    y: float,
    width: float,
    anchor: str,
    *,
    font_size: float = _NODE_LABEL_FONT_SIZE,
) -> tuple[float, float, float, float]:
    if anchor == "end":
        min_x, max_x = x - width, x
    elif anchor == "middle":
        min_x, max_x = x - width / 2.0, x + width / 2.0
    else:
        min_x, max_x = x, x + width
    return (min_x, y - font_size, max_x, y + font_size * 0.30)


def _boxes_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    *,
    padding: float = 0.0,
) -> bool:
    return not (
        first[2] + padding <= second[0]
        or second[2] + padding <= first[0]
        or first[3] + padding <= second[1]
        or second[3] + padding <= first[1]
    )


def _box_distance(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return the Euclidean clearance between two axis-aligned boxes."""

    horizontal = max(first[0] - second[2], second[0] - first[2], 0.0)
    vertical = max(first[1] - second[3], second[1] - first[3], 0.0)
    return hypot(horizontal, vertical)


def _label_box_intersects_segment(
    box: tuple[float, float, float, float],
    start: Point,
    end: Point,
    *,
    padding: float = 2.5,
) -> bool:
    """Return whether an orthogonal line enters a padded text rectangle."""

    min_x, min_y, max_x, max_y = box
    min_x -= padding
    min_y -= padding
    max_x += padding
    max_y += padding
    epsilon = 1e-6
    if abs(start.y - end.y) <= epsilon:
        low, high = sorted((start.x, end.x))
        return min_y <= start.y <= max_y and max(low, min_x) < min(high, max_x)
    if abs(start.x - end.x) <= epsilon:
        low, high = sorted((start.y, end.y))
        return min_x <= start.x <= max_x and max(low, min_y) < min(high, max_y)
    return False


def _rotated_label_envelope(
    envelope: tuple[float, float, float, float],
    rotation: float,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned bounds of a rotated glyph envelope."""

    left, top, right, bottom = envelope
    angle = radians(rotation)
    cosine, sine = cos(angle), sin(angle)
    corners = (
        (left, top),
        (right, top),
        (right, bottom),
        (left, bottom),
    )
    rotated = tuple(
        (x * cosine - y * sine, x * sine + y * cosine)
        for x, y in corners
    )
    xs = tuple(point[0] for point in rotated)
    ys = tuple(point[1] for point in rotated)
    return min(xs), min(ys), max(xs), max(ys)


def _node_label_candidates(
    point: Point,
    width: float,
) -> tuple[tuple[float, float, str, int], ...]:
    """Return close positions first, then deterministic escape positions."""

    return (
        (point.x + 23.0, point.y + 3.0, "start", 0),
        (point.x - 23.0, point.y + 3.0, "end", 1),
        (point.x, point.y - 26.0, "middle", 2),
        (point.x, point.y + 35.0, "middle", 3),
        (point.x + 23.0, point.y - 19.0, "start", 4),
        (point.x - 23.0, point.y - 19.0, "end", 5),
        (point.x + 23.0, point.y + 34.0, "start", 6),
        (point.x - 23.0, point.y + 34.0, "end", 7),
        (point.x + 44.0, point.y - 32.0, "start", 8),
        (point.x - 44.0, point.y - 32.0, "end", 9),
        (point.x + 44.0, point.y + 43.0, "start", 10),
        (point.x - 44.0, point.y + 43.0, "end", 11),
        (point.x, point.y - 52.0, "middle", 12),
        (point.x, point.y + 61.0, "middle", 13),
        (point.x + max(60.0, width * 0.30), point.y + 3.0, "start", 14),
        (point.x - max(60.0, width * 0.30), point.y + 3.0, "end", 15),
    )


def _extended_node_label_candidates(
    point: Point,
) -> tuple[tuple[float, float, str, int], ...]:
    result: list[tuple[float, float, str, int]] = []
    preference = 100
    for radius in (82.0, 108.0, 136.0, 168.0, 210.0, 230.0, 260.0, 320.0):
        offsets = (
            (radius, 0.0),
            (-radius, 0.0),
            (0.0, -radius),
            (0.0, radius),
            (radius, -radius * 0.20),
            (-radius, -radius * 0.20),
            (radius, radius * 0.20),
            (-radius, radius * 0.20),
            (radius * 0.20, -radius),
            (-radius * 0.20, -radius),
            (radius * 0.20, radius),
            (-radius * 0.20, radius),
            (radius, -radius * 0.25),
            (-radius, -radius * 0.25),
            (radius, radius * 0.25),
            (-radius, radius * 0.25),
            (radius, -radius * 0.55),
            (-radius, -radius * 0.55),
            (radius, radius * 0.55),
            (-radius, radius * 0.55),
            (radius, -radius * 0.80),
            (-radius, -radius * 0.80),
            (radius, radius * 0.80),
            (-radius, radius * 0.80),
            (radius * 0.25, -radius),
            (-radius * 0.25, -radius),
            (radius * 0.25, radius),
            (-radius * 0.25, radius),
            (radius * 0.55, -radius),
            (-radius * 0.55, -radius),
            (radius * 0.55, radius),
            (-radius * 0.55, radius),
            (radius * 0.80, -radius),
            (-radius * 0.80, -radius),
            (radius * 0.80, radius),
            (-radius * 0.80, radius),
        )
        for offset_x, offset_y in offsets:
            anchor = "start" if offset_x > 1e-6 else "end" if offset_x < -1e-6 else "middle"
            result.append(
                (
                    point.x + offset_x,
                    point.y + offset_y + 4.0,
                    anchor,
                    preference,
                )
            )
            preference += 1
    return tuple(result)


def _place_node_labels(
    nodes: tuple[DiagramNode, ...],
    layout: LayoutResult,
    edge_routes: Mapping[str, tuple[Point, ...]],
    *,
    reserved_boxes: tuple[tuple[float, float, float, float], ...] = (),
    font_size: float = _NODE_LABEL_FONT_SIZE,
    station_node_geometry: Mapping[str, _StationTemplateNodeGeometry] | None = None,
    label_profile: object | None = None,
    glyph_envelopes: Mapping[str, tuple[float, float, float, float]] | None = None,
    glyph_rotations: Mapping[str, float] | None = None,
    room_boxes: Mapping[str, tuple[float, float, float, float]] | None = None,
    obstacle_nodes: tuple[DiagramNode, ...] | None = None,
) -> dict[str, _LabelPlacement]:
    """Place labels by shift, then font reduction, then recorded overlap."""

    segments = tuple(
        segment
        for route in edge_routes.values()
        for segment in _route_segments(route)
    )
    station_geometry = station_node_geometry or {}
    node_boxes: dict[str, tuple[float, float, float, float]] = {}
    for node in obstacle_nodes or nodes:
        point = layout.positions.get(node.node_id)
        if point is None:
            continue
        envelope = (glyph_envelopes or {}).get(node.node_id)
        if envelope is None:
            half_size = 8.0 if node.node_id in station_geometry else 21.0
            envelope = (-half_size, -half_size, half_size, half_size)
        rotated = _rotated_label_envelope(
            envelope,
            (glyph_rotations or {}).get(node.node_id, 0.0),
        )
        node_boxes[node.node_id] = (
            point.x + rotated[0],
            point.y + rotated[1],
            point.x + rotated[2],
            point.y + rotated[3],
        )
    station_equipment_boxes_by_room: dict[
        str, list[tuple[str, tuple[float, float, float, float]]]
    ] = {}
    for obstacle in obstacle_nodes or nodes:
        geometry = station_geometry.get(obstacle.node_id)
        if (
            geometry is None
            or obstacle.kind not in {"equipment", "line_end"}
            or obstacle.node_id not in node_boxes
        ):
            continue
        station_equipment_boxes_by_room.setdefault(geometry.room_id, []).append(
            (obstacle.node_id, node_boxes[obstacle.node_id])
        )
    placements: dict[str, _LabelPlacement] = {}
    occupied = list(reserved_boxes)
    lane_gap = _positive_float(
        _rule_member(label_profile, "station_lane_gap"), 20.0
    )
    inline_offset = _positive_float(
        _rule_member(label_profile, "station_inline_offset"), 18.0
    )
    compact_shift = _positive_float(
        _rule_member(label_profile, "station_compact_shift"), 10.0
    )
    raw_max_lanes = _rule_member(label_profile, "station_max_lanes")
    try:
        max_lanes = max(1, min(2, int(raw_max_lanes)))
    except (TypeError, ValueError):
        max_lanes = 2
    def ordering(node: DiagramNode) -> tuple[object, ...]:
        geometry = station_geometry.get(node.node_id)
        if geometry is not None and geometry.bay_id is not None:
            return (
                0,
                geometry.room_id,
                geometry.bus_id,
                geometry.bay_order if geometry.bay_order is not None else 10**9,
                geometry.member_order if geometry.member_order is not None else 10**9,
                node.node_id,
            )
        return (
            1,
            -_estimated_text_width(
                str(node.attributes.get("display_label") or node.label),
                font_size=font_size,
            ),
            node.node_id,
        )

    ordered_nodes = sorted(
        (node for node in nodes if node.node_id in layout.positions),
        key=ordering,
    )
    for node in ordered_nodes:
        point = layout.positions[node.node_id]
        label_value = str(node.attributes.get("display_label") or node.label)
        display = label_value if len(label_value) <= 32 else f"{label_value[:29]}..."
        ranked: list[tuple[tuple[float, ...], _LabelPlacement]] = []

        def evaluate(
            candidates: tuple[tuple[float, float, str, int], ...],
            *,
            candidate_font_size: float,
            strategy: str,
            destination: list[tuple[tuple[float, ...], _LabelPlacement]],
        ) -> None:
            width = _estimated_text_width(display, font_size=candidate_font_size)
            clearance = max(0.5, candidate_font_size * 0.08)
            for x, y, anchor, preference in candidates:
                box = _text_box(
                    x,
                    y,
                    width,
                    anchor,
                    font_size=candidate_font_size,
                )
                line_hits = sum(
                    _label_box_intersects_segment(
                        box,
                        start,
                        end,
                        padding=clearance,
                    )
                    for start, end in segments
                )
                node_hits = sum(
                    _boxes_overlap(box, other_box, padding=clearance)
                    for other_box in node_boxes.values()
                )
                label_hits = sum(
                    _boxes_overlap(box, other_box, padding=clearance)
                    for other_box in occupied
                )
                room_overflow = 0
                geometry = station_geometry.get(node.node_id)
                room_box = (
                    (room_boxes or {}).get(geometry.room_id)
                    if geometry is not None
                    else None
                )
                if room_box is not None:
                    room_overflow = int(
                        box[0] < room_box[0] + clearance
                        or box[1] < room_box[1] + clearance
                        or box[2] > room_box[2] - clearance
                        or box[3] > room_box[3] - clearance
                    )
                label_center = (
                    (box[0] + box[2]) / 2.0,
                    (box[1] + box[3]) / 2.0,
                )
                owner_box = node_boxes.get(node.node_id)
                owner_distance = hypot(label_center[0] - point.x, label_center[1] - point.y)
                owner_ambiguity = 0
                detached = 0
                if geometry is not None:
                    competitors = tuple(
                        layout.positions[other_id]
                        for other_id, other_box in station_equipment_boxes_by_room.get(
                            geometry.room_id, ()
                        )
                        if other_id != node.node_id
                    )
                    if competitors:
                        nearest_other_distance = min(
                            hypot(label_center[0] - other.x, label_center[1] - other.y)
                            for other in competitors
                        )
                        owner_ambiguity = int(
                            nearest_other_distance + 1.0 < owner_distance
                        )
                    if room_box is not None:
                        room_span = min(
                            room_box[2] - room_box[0],
                            room_box[3] - room_box[1],
                        )
                        detached = int(
                            owner_distance > max(24.0, room_span * 0.35)
                        )
                distance = abs(x - point.x) + abs(y - point.y)
                placement = _LabelPlacement(
                    x=x,
                    y=y,
                    anchor=anchor,
                    box=box,
                    font_size=candidate_font_size,
                    room_overflow_count=room_overflow,
                    line_overlap_count=line_hits,
                    node_overlap_count=node_hits,
                    label_overlap_count=label_hits,
                    owner_ambiguity_count=owner_ambiguity,
                    detached_count=detached,
                    strategy=strategy,
                )
                destination.append(
                    (
                        (
                            float(room_overflow),
                            float(owner_ambiguity),
                            float(detached),
                            float(node_hits),
                            float(label_hits),
                            -candidate_font_size,
                            float(preference),
                            distance,
                        ),
                        placement,
                    )
                )

        geometry = station_geometry.get(node.node_id)

        def candidates_for(
            candidate_font_size: float,
            *,
            extended: bool = False,
        ) -> tuple[tuple[float, float, str, int], ...]:
            width = _estimated_text_width(display, font_size=candidate_font_size)
            if geometry is None or geometry.bay_id is None:
                return (
                    _extended_node_label_candidates(point)
                    if extended
                    else _node_label_candidates(point, width)
                )

            left, top, right, bottom = node_boxes[node.node_id]
            clearance = max(0.5, candidate_font_size * 0.08)
            station_offset = max(clearance, inline_offset)
            above_y = top - station_offset - candidate_font_size * 0.30
            below_y = bottom + station_offset + candidate_font_size
            vertical = (
                (point.x, above_y, "middle"),
                (point.x, below_y, "middle"),
            )
            # Station equipment labels remain on the owning bay axis.  A line
            # crossing the text is acceptable; only glyph/label collisions or
            # room overflow can force another vertical lane.
            alternatives = vertical
            for lane_index in range(1, max_lanes + 1):
                lane_shift = lane_gap * lane_index
                compact_delta = compact_shift * lane_index
                for vertical_shift in (compact_delta, lane_shift):
                    alternatives += (
                        (point.x, above_y - vertical_shift, "middle"),
                        (point.x, below_y + vertical_shift, "middle"),
                    )
            # Compact frames may not have room for the profile offset.  Keep
            # near-glyph vertical positions as bounded fallbacks rather than
            # forcing a room overflow or dropping a label.  These fallbacks
            # remain on the owning bay axis as well.
            near_above_y = top - clearance - candidate_font_size * 0.30
            near_below_y = bottom + clearance + candidate_font_size
            alternatives += (
                (point.x, near_above_y, "middle"),
                (point.x, near_below_y, "middle"),
            )
            return tuple(
                (x, y, anchor, preference)
                for preference, (x, y, anchor) in enumerate(alternatives)
            )

        def conflict_free(candidate: _LabelPlacement) -> bool:
            return (
                candidate.room_overflow_count == 0
                and candidate.owner_ambiguity_count == 0
                and candidate.detached_count == 0
                and candidate.node_overlap_count == 0
                and candidate.label_overlap_count == 0
            )

        full_strategy = (
            "model_compact_shift"
            if geometry is not None and geometry.bay_id is not None
            else "generic_primary"
        )
        evaluate(
            candidates_for(font_size),
            candidate_font_size=font_size,
            strategy=full_strategy,
            destination=ranked,
        )
        if geometry is None or geometry.bay_id is None:
            if not any(conflict_free(placement) for _, placement in ranked):
                evaluate(
                    candidates_for(font_size, extended=True),
                    candidate_font_size=font_size,
                    strategy="generic_escape",
                    destination=ranked,
                )

        clear = [item for item in ranked if conflict_free(item[1])]
        if clear:
            placement = min(clear, key=lambda item: item[0])[1]
        else:
            reduced_sizes = []
            for ratio in (0.90, 0.80):
                reduced = max(8.0, font_size * ratio)
                if reduced < font_size - 1e-6 and all(
                    abs(reduced - existing) > 1e-6 for existing in reduced_sizes
                ):
                    reduced_sizes.append(reduced)
            placement = None
            for reduced_size in reduced_sizes:
                reduced_ranked: list[
                    tuple[tuple[float, ...], _LabelPlacement]
                ] = []
                reduced_strategy = (
                    "model_compact_reduced_font"
                    if geometry is not None and geometry.bay_id is not None
                    else "generic_reduced_font"
                )
                evaluate(
                    candidates_for(reduced_size),
                    candidate_font_size=reduced_size,
                    strategy=reduced_strategy,
                    destination=reduced_ranked,
                )
                if geometry is None or geometry.bay_id is None:
                    if not any(
                        conflict_free(candidate)
                        for _, candidate in reduced_ranked
                    ):
                        evaluate(
                            candidates_for(reduced_size, extended=True),
                            candidate_font_size=reduced_size,
                            strategy=reduced_strategy,
                            destination=reduced_ranked,
                        )
                ranked.extend(reduced_ranked)
                reduced_clear = [
                    item for item in reduced_ranked if conflict_free(item[1])
                ]
                if reduced_clear:
                    placement = min(reduced_clear, key=lambda item: item[0])[1]
                    break
            if placement is None:
                compromise = min(ranked, key=lambda item: item[0])[1]
                placement = _LabelPlacement(
                    x=compromise.x,
                    y=compromise.y,
                    anchor=compromise.anchor,
                    box=compromise.box,
                    font_size=compromise.font_size,
                    room_overflow_count=compromise.room_overflow_count,
                    line_overlap_count=compromise.line_overlap_count,
                    node_overlap_count=compromise.node_overlap_count,
                    label_overlap_count=compromise.label_overlap_count,
                    owner_ambiguity_count=compromise.owner_ambiguity_count,
                    detached_count=compromise.detached_count,
                    strategy="recorded_overlap_fallback",
                )
        placements[node.node_id] = placement
        occupied.append(placement.box)
    return placements


def _segment_hits_point(
    start: Point,
    end: Point,
    point: Point,
    *,
    clearance_x: float = 42.0,
    clearance_y: float = 32.0,
) -> bool:
    if abs(start.y - end.y) < 1e-6:
        return (
            min(start.x, end.x) + 1e-6 < point.x < max(start.x, end.x) - 1e-6
            and abs(point.y - start.y) < clearance_y
        )
    if abs(start.x - end.x) < 1e-6:
        return (
            min(start.y, end.y) + 1e-6 < point.y < max(start.y, end.y) - 1e-6
            and abs(point.x - start.x) < clearance_x
        )
    return False


def _collinear_overlap(first: tuple[Point, Point], second: tuple[Point, Point]) -> float:
    a, b = first
    c, d = second
    if abs(a.y - b.y) < 1e-6 and abs(c.y - d.y) < 1e-6 and abs(a.y - c.y) < 1e-6:
        return max(
            0.0,
            min(max(a.x, b.x), max(c.x, d.x))
            - max(min(a.x, b.x), min(c.x, d.x)),
        )
    if abs(a.x - b.x) < 1e-6 and abs(c.x - d.x) < 1e-6 and abs(a.x - c.x) < 1e-6:
        return max(
            0.0,
            min(max(a.y, b.y), max(c.y, d.y))
            - max(min(a.y, b.y), min(c.y, d.y)),
        )
    return 0.0


def _orthogonal_crosses(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    a, b = first
    c, d = second
    first_horizontal = abs(a.y - b.y) < 1e-6
    second_horizontal = abs(c.y - d.y) < 1e-6
    if first_horizontal == second_horizontal:
        return False
    horizontal = first if first_horizontal else second
    vertical = second if first_horizontal else first
    h1, h2 = horizontal
    v1, v2 = vertical
    return (
        min(h1.x, h2.x) < v1.x < max(h1.x, h2.x)
        and min(v1.y, v2.y) < h1.y < max(v1.y, v2.y)
    )


def _edge_connectivity_keys(edge: DiagramEdge) -> tuple[str, ...]:
    """Return explicit connectivity-node keys carried by a display edge."""

    values = edge.attributes.get("connectivity_node_keys", ())
    if isinstance(values, str):
        values = (values,)
    try:
        return tuple(sorted({str(value) for value in values if str(value)}))
    except TypeError:
        return ()


def _edge_attribute_values(edge: DiagramEdge, key: str) -> tuple[str, ...]:
    """Return one deterministic tuple-valued display-projection attribute."""

    values = edge.attributes.get(key, ())
    if isinstance(values, str):
        values = (values,)
    try:
        return tuple(sorted({str(value) for value in values if str(value)}))
    except TypeError:
        return ()


def _branch_group_edges(
    edges: tuple[DiagramEdge, ...],
) -> dict[str, tuple[str, ...]]:
    """Group display edges by their explicit shared connectivity node."""

    groups: dict[str, set[str]] = {}
    for edge in edges:
        for connectivity_key in _edge_connectivity_keys(edge):
            groups.setdefault(connectivity_key, set()).add(edge.edge_id)
    return {
        connectivity_key: tuple(sorted(edge_ids))
        for connectivity_key, edge_ids in sorted(groups.items())
        if len(edge_ids) >= 3
    }


def _branch_edge_sort_key(
    edge: DiagramEdge,
    positions: Mapping[str, Point],
    edge_group_keys: Mapping[str, tuple[str, ...]],
) -> tuple[object, ...]:
    """Route one shared-PD group in a stable angular order."""

    group_ids = edge_group_keys.get(edge.edge_id, ())
    if not group_ids:
        group_rank = (1, "", 0.0)
    else:
        group_id = group_ids[0]
        center = positions.get(group_id)
        other_id = edge.target if edge.source == group_id else edge.source
        other = positions.get(other_id)
        angle = (
            atan2(other.y - center.y, other.x - center.x)
            if center is not None and other is not None
            else 0.0
        )
        group_rank = (0, group_id, angle)
    distance = abs(positions[edge.source].x - positions[edge.target].x) + abs(
        positions[edge.source].y - positions[edge.target].y
    )
    return (*group_rank, -distance, edge.edge_id)


def _edge_port_points(
    edges: tuple[DiagramEdge, ...],
    positions: Mapping[str, Point],
    terminal_axes: Mapping[str, str] | None = None,
    branch_group_edges: Mapping[str, tuple[str, ...]] | None = None,
    *,
    visual_ports: Mapping[str, Mapping[str, object]] | None = None,
    port_axes: Mapping[str, str] | None = None,
    glyph_envelopes: Mapping[str, tuple[float, float, float, float]] | None = None,
) -> dict[str, dict[str, Point]]:
    """Give each incident edge a distinct orthogonal port around its node.

    ``terminal_axes`` is graphical evidence, not topology: ``horizontal``
    means the symbol exposes left/right terminals, ``vertical`` means it
    exposes up/down terminals, and ``omni`` lets a connectivity point use all
    four sides.  When no evidence is available we retain the historical
    geometry-based fallback.
    """

    axes = {
        str(node_id): str(axis).casefold()
        for node_id, axis in (terminal_axes or {}).items()
        if str(axis).casefold() in {"horizontal", "vertical", "omni"}
    }
    axes.update(
        {
            str(node_id): str(axis).casefold()
            for node_id, axis in (port_axes or {}).items()
            if str(axis).casefold() in {"horizontal", "vertical", "omni"}
        }
    )

    def _visual_offset(node_id: str, direction: str) -> tuple[float, float] | None:
        values = (visual_ports or {}).get(node_id)
        if not isinstance(values, Mapping) or not values:
            return None
        aliases = {
            "left": ("left", "west", "in", "source"),
            "right": ("right", "east", "out", "target"),
            "up": ("up", "top", "north"),
            "down": ("down", "bottom", "south"),
        }
        for key in aliases.get(direction, (direction,)):
            if key in values:
                return _geometry_point(values[key])
        candidates = [
            _geometry_point(point)
            for point in values.values()
        ]
        if not candidates:
            return None
        if direction == "right":
            signed = [point for point in candidates if point[0] >= 0.0]
            return max(signed or candidates, key=lambda point: (point[0], -abs(point[1])))
        if direction == "left":
            signed = [point for point in candidates if point[0] <= 0.0]
            return min(signed or candidates, key=lambda point: (point[0], abs(point[1])))
        if direction == "down":
            signed = [point for point in candidates if point[1] >= 0.0]
            return max(signed or candidates, key=lambda point: (point[1], -abs(point[0])))
        signed = [point for point in candidates if point[1] <= 0.0]
        return min(signed or candidates, key=lambda point: (point[1], abs(point[0])))

    def _port_distance(node_id: str, direction: str, offset: tuple[float, float] | None, base: float) -> float:
        envelope = (glyph_envelopes or {}).get(node_id)
        envelope_extent = 0.0
        if envelope is not None and len(envelope) == 4:
            left, top, right, bottom = envelope
            envelope_extent = max(
                abs(right) if direction == "right" else abs(left) if direction == "left"
                else abs(bottom) if direction == "down" else abs(top),
                0.0,
            )
        if offset is not None:
            envelope_extent = max(
                envelope_extent,
                abs(offset[0]) if direction in {"left", "right"} else abs(offset[1]),
            )
        return max(base, envelope_extent + 6.0)

    def _direction(center: Point, other: Point, axis: str | None) -> str:
        delta_x = other.x - center.x
        delta_y = other.y - center.y
        if axis == "horizontal":
            return "right" if delta_x >= 0.0 else "left"
        if axis == "vertical":
            return "down" if delta_y >= 0.0 else "up"
        if abs(delta_x) >= abs(delta_y):
            return "right" if delta_x >= 0.0 else "left"
        return "down" if delta_y >= 0.0 else "up"

    incident: dict[str, list[tuple[DiagramEdge, str]]] = {}
    for edge in edges:
        source = positions[edge.source]
        target = positions[edge.target]
        source_direction = _direction(source, target, axes.get(edge.source))
        target_direction = _direction(target, source, axes.get(edge.target))
        incident.setdefault(edge.source, []).append((edge, source_direction))
        incident.setdefault(edge.target, []).append((edge, target_direction))

    ports: dict[str, dict[str, Point]] = {}
    branch_groups = branch_group_edges or {}
    for node_id, node_edges in incident.items():
        center = positions[node_id]
        axis = axes.get(node_id)
        is_junction = len(branch_groups.get(node_id, ())) >= 3
        # A shared PD is a branch group, not a collection of unrelated
        # point-to-point edges.  Give its approach lanes more room so the
        # branches remain visually distinct before they terminate at the
        # existing PD symbol.  The glyph itself is unchanged.
        port_distance = 56.0 if is_junction else 42.0
        port_spacing = 42.0 if is_junction else 28.0
        if axis in {"horizontal", "vertical"} and len(node_edges) == 2:
            # A two-terminal symbol must expose both terminals even when both
            # target nodes happen to lie on the same geometric side.  Choose
            # the assignment that preserves the geometry when possible, then
            # deterministically split same-side connections across the two
            # terminal sides.
            side_pair = (
                ("left", "right")
                if axis == "horizontal"
                else ("up", "down")
            )
            ordered = tuple(sorted(node_edges, key=lambda item: item[0].edge_id))
            assignments = (
                (side_pair[0], side_pair[1]),
                (side_pair[1], side_pair[0]),
            )
            selected_assignment = min(
                assignments,
                key=lambda assignment: (
                    sum(
                        assignment[index] != ordered[index][1]
                        for index in range(2)
                    ),
                    assignment,
                ),
            )
            node_edges = tuple(
                (edge, selected_assignment[index])
                for index, (edge, _) in enumerate(ordered)
            )
        elif axis == "omni" and 1 < len(node_edges) <= 4:
            # A low-degree connectivity point can expose one branch on each
            # side.  Keeping two branches on the same side makes their final
            # stubs collapse into a shared trunk, which looks like an
            # unlabelled T-junction on another edge.  Preserve the branch that
            # is best aligned with each naturally selected side, then assign
            # same-side extras to distinct unused sides.
            direction_order = ("right", "down", "left", "up")

            def _components(edge: DiagramEdge, direction: str) -> tuple[float, float]:
                other_id = edge.target if edge.source == node_id else edge.source
                other = positions[other_id]
                delta_x = other.x - center.x
                delta_y = other.y - center.y
                if direction == "right":
                    return delta_x, delta_y
                if direction == "left":
                    return -delta_x, delta_y
                if direction == "down":
                    return delta_y, delta_x
                return -delta_y, delta_x

            natural_groups: dict[str, list[DiagramEdge]] = {}
            for edge, direction in node_edges:
                natural_groups.setdefault(direction, []).append(edge)
            assignments: dict[str, str] = {}
            extras: list[DiagramEdge] = []
            for direction in direction_order:
                direction_edges = natural_groups.get(direction, [])
                if not direction_edges:
                    continue
                keeper = min(
                    direction_edges,
                    key=lambda edge: (
                        abs(_components(edge, direction)[1])
                        / (abs(_components(edge, direction)[0]) + 1e-6),
                        -abs(_components(edge, direction)[0]),
                        edge.edge_id,
                    ),
                )
                assignments[keeper.edge_id] = direction
                extras.extend(edge for edge in direction_edges if edge is not keeper)
            available = [
                direction
                for direction in direction_order
                if direction not in assignments.values()
            ]
            for edge in sorted(extras, key=lambda item: item.edge_id):
                selected = min(
                    available,
                    key=lambda direction: (
                        abs(_components(edge, direction)[1])
                        + max(0.0, -_components(edge, direction)[0]) * 4.0,
                        direction_order.index(direction),
                    ),
                )
                assignments[edge.edge_id] = selected
                available.remove(selected)
            node_edges = tuple(
                (edge, assignments[edge.edge_id])
                for edge, _ in node_edges
            )
        by_direction: dict[str, list[DiagramEdge]] = {}
        for edge, direction in node_edges:
            by_direction.setdefault(direction, []).append(edge)
        for direction, direction_edges in by_direction.items():
            if is_junction:
                def _tangent(edge: DiagramEdge) -> float:
                    other_id = edge.target if edge.source == node_id else edge.source
                    other = positions[other_id]
                    return (
                        other.y - center.y
                        if direction in {"left", "right"}
                        else other.x - center.x
                    )

                # Reserve the centre of each PD side for the branch that is
                # most nearly aligned with that side.  Remaining branches fan
                # out in the direction of their actual device position.
                ordered = sorted(
                    direction_edges,
                    key=lambda edge: (abs(_tangent(edge)), _tangent(edge), edge.edge_id),
                )
                offsets_by_id: dict[str, float] = {ordered[0].edge_id: 0.0}
                negative_slot = 0
                positive_slot = 0
                zero_slot = 0
                for edge in ordered[1:]:
                    tangent = _tangent(edge)
                    if tangent < -1e-6:
                        negative_slot += 1
                        offset = -port_spacing * negative_slot
                    elif tangent > 1e-6:
                        positive_slot += 1
                        offset = port_spacing * positive_slot
                    else:
                        zero_slot += 1
                        magnitude = (zero_slot + 1) // 2
                        offset = port_spacing * magnitude * (
                            -1.0 if zero_slot % 2 else 1.0
                        )
                    offsets_by_id[edge.edge_id] = offset
            else:
                ordered = sorted(direction_edges, key=lambda edge: edge.edge_id)
                offsets_by_id = {
                    edge.edge_id: (
                        index - (len(ordered) - 1) / 2.0
                    ) * port_spacing
                    for index, edge in enumerate(ordered)
                }
            for edge in ordered:
                offset = offsets_by_id[edge.edge_id]
                visual_offset = _visual_offset(node_id, direction)
                distance = _port_distance(
                    node_id,
                    direction,
                    visual_offset,
                    port_distance,
                )
                if visual_offset is None:
                    tangent_offset = 0.0
                elif direction in {"left", "right"}:
                    tangent_offset = visual_offset[1]
                else:
                    tangent_offset = visual_offset[0]
                if direction == "right":
                    point = Point(center.x + distance, center.y + offset + tangent_offset)
                elif direction == "left":
                    point = Point(center.x - distance, center.y + offset + tangent_offset)
                elif direction == "down":
                    point = Point(center.x + offset + tangent_offset, center.y + distance)
                else:
                    point = Point(center.x + offset + tangent_offset, center.y - distance)
                ports.setdefault(edge.edge_id, {})[node_id] = point
    return ports


def _visual_port_anchor_offset(
    visual_ports: Mapping[str, Mapping[str, object]] | None,
    node_id: str,
    center: Point,
    port: Point,
    axis: str | None,
) -> tuple[float, float] | None:
    """Select the glyph-boundary visual port used by one routed edge."""

    values = (visual_ports or {}).get(node_id)
    if not isinstance(values, Mapping) or not values:
        return None
    normalised_axis = str(axis or "").casefold()
    if normalised_axis == "horizontal":
        direction = "right" if port.x >= center.x else "left"
    elif normalised_axis == "vertical":
        direction = "down" if port.y >= center.y else "up"
    elif abs(port.x - center.x) >= abs(port.y - center.y):
        direction = "right" if port.x >= center.x else "left"
    else:
        direction = "down" if port.y >= center.y else "up"
    aliases = {
        "left": ("left", "west", "in", "source"),
        "right": ("right", "east", "out", "target"),
        "up": ("up", "top", "north"),
        "down": ("down", "bottom", "south"),
    }
    for key in aliases[direction]:
        if key in values:
            return _geometry_point(values[key])
    candidates = [_geometry_point(point) for point in values.values()]
    if not candidates:
        return None
    if direction == "right":
        signed = [item for item in candidates if item[0] >= 0.0]
        return max(signed or candidates, key=lambda item: (item[0], -abs(item[1])))
    if direction == "left":
        signed = [item for item in candidates if item[0] <= 0.0]
        return min(signed or candidates, key=lambda item: (item[0], abs(item[1])))
    if direction == "down":
        signed = [item for item in candidates if item[1] >= 0.0]
        return max(signed or candidates, key=lambda item: (item[1], -abs(item[0])))
    signed = [item for item in candidates if item[1] <= 0.0]
    return min(signed or candidates, key=lambda item: (item[1], abs(item[0])))


def _terminal_stub(
    center: Point,
    port: Point,
    axis: str | None,
    *,
    anchor_distance: float = 18.0,
    anchor_offset: tuple[float, float] | None = None,
) -> tuple[Point, ...]:
    """Connect a symbol boundary terminal to an external routing port.

    The old implementation started at the node centre.  For a horizontal
    symbol with a vertically displaced port that necessarily drew a vertical
    segment through the glyph.  The new stub starts at the terminal anchor
    on the symbol boundary, then fans out only after clearing the glyph.
    """

    normalised_axis = str(axis or "").casefold()
    # A terminal stub is deliberately longer than the symbol radius.  The
    # previous implementation used ``(anchor, port)`` on the same axis for a
    # two-terminal symbol.  If the router then selected an inward first
    # segment, route normalisation collapsed the stub and drew straight
    # through the glyph (the exact failure seen at switch 00018).
    clearance = max(24.0, anchor_distance + 6.0)
    if normalised_axis == "horizontal":
        sign = 1.0 if port.x >= center.x else -1.0
        if anchor_offset is None:
            anchor = Point(center.x + sign * anchor_distance, center.y)
        else:
            anchor = Point(
                center.x + float(anchor_offset[0]),
                center.y + float(anchor_offset[1]),
            )
        safe_x = center.x + sign * max(clearance, abs(port.x - center.x))
        # A same-axis port is already outside the glyph.  Forcing a side lane
        # here creates the repeated little rectangles visible in dense
        # vertical/horizontal runs, even though one straight segment is
        # sufficient and is the normative schematic representation.
        if abs(port.y - center.y) <= 1e-6:
            return _normalise_route((anchor, port))
        return _normalise_route(
            (
                anchor,
                Point(safe_x, anchor.y),
                Point(safe_x, port.y),
                port,
            )
        )
    if normalised_axis == "vertical":
        sign = 1.0 if port.y >= center.y else -1.0
        if anchor_offset is None:
            anchor = Point(center.x, center.y + sign * anchor_distance)
        else:
            anchor = Point(
                center.x + float(anchor_offset[0]),
                center.y + float(anchor_offset[1]),
            )
        safe_y = center.y + sign * max(clearance, abs(port.y - center.y))
        if abs(port.x - center.x) <= 1e-6:
            return _normalise_route((anchor, port))
        return _normalise_route(
            (
                anchor,
                Point(anchor.x, safe_y),
                Point(port.x, safe_y),
                port,
            )
        )
    if abs(center.x - port.x) >= abs(center.y - port.y):
        return _terminal_stub(
            center,
            port,
            "horizontal",
            anchor_distance=anchor_distance,
            anchor_offset=anchor_offset,
        )
    return _terminal_stub(
        center,
        port,
        "vertical",
        anchor_distance=anchor_distance,
        anchor_offset=anchor_offset,
    )


def _protect_inward_terminal_exit(
    route: tuple[Point, ...],
    center: Point,
    port: Point,
    axis: str | None,
    *,
    clearance: float,
    route_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[Point, ...]:
    """Keep the first routed segment outside the symbol's terminal side.

    A terminal port can be geometrically aligned with the node centre.  In
    that case a shortest-path candidate may immediately reverse direction and
    cross the symbol.  Insert an outward detour in a side lane before the
    candidate continues.  This is intentionally local to the affected edge;
    it does not change topology or the global channel scoring.
    """

    if len(route) < 2:
        return route
    normalised_axis = str(axis or "").casefold()
    if normalised_axis == "omni":
        normalised_axis = (
            "horizontal"
            if abs(port.x - center.x) >= abs(port.y - center.y)
            else "vertical"
        )
    first, second = route[0], route[1]
    if normalised_axis == "vertical" and abs(first.x - second.x) < 1e-6:
        sign = 1.0 if port.y >= center.y else -1.0
        reverses_towards_symbol = (second.y - first.y) * sign < -1e-6
        enters_clearance = (second.y - center.y) * sign < clearance - 1e-6
        if reverses_towards_symbol and enters_clearance:
            safe_y = center.y + sign * max(
                clearance,
                abs(port.y - center.y) + clearance,
            )
            lane_x = center.x + 24.0
            if abs(second.x - lane_x) < 1e-6:
                lane_x = center.x - 24.0
            if route_bounds is not None:
                lane_x = min(max(lane_x, route_bounds[0]), route_bounds[2])
                safe_y = min(max(safe_y, route_bounds[1]), route_bounds[3])
            return _normalise_route(
                (
                    first,
                    Point(first.x, safe_y),
                    Point(lane_x, safe_y),
                    Point(lane_x, second.y),
                    second,
                    *route[2:],
                )
            )
    elif normalised_axis == "horizontal" and abs(first.y - second.y) < 1e-6:
        sign = 1.0 if port.x >= center.x else -1.0
        reverses_towards_symbol = (second.x - first.x) * sign < -1e-6
        enters_clearance = (second.x - center.x) * sign < clearance - 1e-6
        if reverses_towards_symbol and enters_clearance:
            safe_x = center.x + sign * max(
                clearance,
                abs(port.x - center.x) + clearance,
            )
            lane_y = center.y + 24.0
            if abs(second.y - lane_y) < 1e-6:
                lane_y = center.y - 24.0
            if route_bounds is not None:
                safe_x = min(max(safe_x, route_bounds[0]), route_bounds[2])
                lane_y = min(max(lane_y, route_bounds[1]), route_bounds[3])
            return _normalise_route(
                (
                    first,
                    Point(safe_x, first.y),
                    Point(safe_x, lane_y),
                    Point(second.x, lane_y),
                    second,
                    *route[2:],
                )
            )
    return route


def _station_template_edge_routes(
    edges: tuple[DiagramEdge, ...],
    positions: Mapping[str, Point],
    *,
    avoid_shared_trunks: bool = False,
    terminal_axes: Mapping[str, str] | None = None,
    terminal_anchor_distances: Mapping[str, float] | None = None,
    branch_group_edges: Mapping[str, tuple[str, ...]] | None = None,
    visual_ports: Mapping[str, Mapping[str, object]] | None = None,
    port_axes: Mapping[str, str] | None = None,
    terminal_anchor_offsets: Mapping[str, tuple[float, float]] | None = None,
    glyph_envelopes: Mapping[str, tuple[float, float, float, float]] | None = None,
    glyph_rotations: Mapping[str, float] | None = None,
    station_node_geometry: Mapping[str, _StationTemplateNodeGeometry] | None = None,
    edge_route_bounds: Mapping[str, tuple[float, float, float, float]] | None = None,
    route_inset: float = 0.0,
) -> dict[str, tuple[Point, ...]]:
    """Route only topology-approved station-internal edges by local template.

    This is deliberately not a whole-diagram obstacle router.  The room
    template has already placed buses in horizontal rows and bay members in
    vertical columns.  When BusGroup/BayGroup geometry is present, all real
    bus attachments share the BusGroup row and all real same-bay links share
    the BayGroup column.  Unsupported relations retain the conservative local
    dogleg; no route search and no synthetic electrical edge is introduced.
    """

    del avoid_shared_trunks, glyph_rotations
    # Rotation and trunk policy are already materialised by local placement and
    # port/axis evidence; no cross-room search is performed here.
    axes = {
        str(node_id): str(axis).casefold()
        for node_id, axis in (terminal_axes or {}).items()
        if str(axis).casefold() in {"horizontal", "vertical", "omni"}
    }
    axes.update(
        {
            str(node_id): str(axis).casefold()
            for node_id, axis in (port_axes or {}).items()
            if str(axis).casefold() in {"horizontal", "vertical", "omni"}
        }
    )
    anchor_distances = {
        str(node_id): float(distance)
        for node_id, distance in (terminal_anchor_distances or {}).items()
        if float(distance) > 0.0
    }
    branch_groups = branch_group_edges or _branch_group_edges(edges)
    ports = _edge_port_points(
        edges,
        positions,
        axes,
        branch_group_edges=branch_groups,
        visual_ports=visual_ports,
        port_axes=port_axes,
        glyph_envelopes=glyph_envelopes,
    )
    incident_counts: dict[str, int] = {}
    for edge in edges:
        incident_counts[edge.source] = incident_counts.get(edge.source, 0) + 1
        incident_counts[edge.target] = incident_counts.get(edge.target, 0) + 1

    routes: dict[str, tuple[Point, ...]] = {}
    for edge in sorted(edges, key=lambda item: item.edge_id):
        start_center = positions[edge.source]
        end_center = positions[edge.target]
        start = ports[edge.edge_id][edge.source]
        end = ports[edge.edge_id][edge.target]
        source_visual_offset = _visual_port_anchor_offset(
            visual_ports,
            edge.source,
            start_center,
            start,
            axes.get(edge.source),
        )
        target_visual_offset = _visual_port_anchor_offset(
            visual_ports,
            edge.target,
            end_center,
            end,
            axes.get(edge.target),
        )
        source_visual_anchor = (
            Point(
                start_center.x + source_visual_offset[0],
                start_center.y + source_visual_offset[1],
            )
            if source_visual_offset is not None
            else None
        )
        target_visual_anchor = (
            Point(
                end_center.x + target_visual_offset[0],
                end_center.y + target_visual_offset[1],
            )
            if target_visual_offset is not None
            else None
        )
        source_geometry = (station_node_geometry or {}).get(edge.source)
        target_geometry = (station_node_geometry or {}).get(edge.target)
        template_core: tuple[Point, ...] | None = None
        source_uses_bus_rail = False
        target_uses_bus_rail = False
        def _single_terminal_faces_neighbour(
            node_id: str,
            center: Point,
            other: Point,
            visual_offset: tuple[float, float] | None,
        ) -> bool:
            values = (visual_ports or {}).get(node_id, {})
            if (
                incident_counts.get(node_id) != 1
                or len(values) != 1
                or visual_offset is None
            ):
                return False
            return (
                visual_offset[0] * (other.x - center.x)
                + visual_offset[1] * (other.y - center.y)
            ) > 1e-6

        # The explicit room/bus/bay template is authoritative whenever it is
        # available.  In particular, a direct bus shunt must retain its own
        # visual tap at ``bay_x`` instead of letting the generic one-terminal
        # shortcut converge on the raw shared connectivity-node centre.
        if (
            source_geometry is not None
            and target_geometry is not None
            and source_geometry.room_id == target_geometry.room_id
            and source_geometry.bus_id == target_geometry.bus_id
        ):
            source_is_bus = source_geometry.bay_id is None
            target_is_bus = target_geometry.bay_id is None
            if source_is_bus and target_is_bus:
                template_core = (
                    Point(start_center.x, source_geometry.bus_y),
                    Point(end_center.x, target_geometry.bus_y),
                )
            elif source_is_bus != target_is_bus:
                if source_is_bus:
                    bay_center = end_center
                    bay_geometry = target_geometry
                    bus_first = True
                else:
                    bay_center = start_center
                    bay_geometry = source_geometry
                    bus_first = False
                assert bay_geometry.bay_x is not None
                bay_direction = 1.0 if bay_geometry.bus_y >= bay_center.y else -1.0
                bay_anchor = Point(
                    bay_geometry.bay_x,
                    bay_center.y
                    + bay_direction
                    * anchor_distances.get(
                        edge.target if bus_first else edge.source,
                        18.0,
                    ),
                )
                tap = Point(bay_geometry.bay_x, bay_geometry.bus_y)
                if bus_first:
                    source_uses_bus_rail = True
                    template_core = (tap, bay_anchor)
                else:
                    target_uses_bus_rail = True
                    template_core = (bay_anchor, tap)
            elif (
                source_geometry.bay_id is not None
                and source_geometry.bay_id == target_geometry.bay_id
                and source_geometry.bay_x is not None
                and target_geometry.bay_x is not None
                and abs(start_center.x - end_center.x) <= 1e-6
            ):
                downward = 1.0 if end_center.y >= start_center.y else -1.0
                template_core = (
                    Point(
                        source_geometry.bay_x,
                        start_center.y
                        + downward * anchor_distances.get(edge.source, 18.0),
                    ),
                    Point(
                        source_geometry.bay_x,
                        end_center.y
                        - downward * anchor_distances.get(edge.target, 18.0),
                    ),
                )

        # Outside a recognised station template relation, a terminating
        # one-port glyph still exposes its exact model terminal towards the
        # neighbour.  Join the visual anchors with one compatible elbow;
        # generic clearance ports would reverse direction and create a U-loop.
        if template_core is None:
            source_is_terminating = _single_terminal_faces_neighbour(
                edge.source,
                start_center,
                end_center,
                source_visual_offset,
            )
            target_is_terminating = _single_terminal_faces_neighbour(
                edge.target,
                end_center,
                start_center,
                target_visual_offset,
            )
            if source_is_terminating or target_is_terminating:
                source_anchor = source_visual_anchor or start
                target_anchor = target_visual_anchor or end
                if target_is_terminating and target_visual_offset is not None:
                    target_is_vertical = abs(target_visual_offset[1]) >= abs(
                        target_visual_offset[0]
                    )
                    elbow = (
                        Point(target_anchor.x, source_anchor.y)
                        if target_is_vertical
                        else Point(source_anchor.x, target_anchor.y)
                    )
                elif source_visual_offset is not None:
                    source_is_vertical = abs(source_visual_offset[1]) >= abs(
                        source_visual_offset[0]
                    )
                    elbow = (
                        Point(source_anchor.x, target_anchor.y)
                        if source_is_vertical
                        else Point(target_anchor.x, source_anchor.y)
                    )
                else:
                    elbow = Point(target_anchor.x, source_anchor.y)
                template_core = _normalise_route(
                    (source_anchor, elbow, target_anchor)
                )

        if template_core is not None:
            template_points = list(template_core)
            if source_visual_anchor is not None and not source_uses_bus_rail:
                template_points[0] = source_visual_anchor
                source_neighbour = template_points[1]
                if (
                    abs(source_visual_anchor.x - source_neighbour.x) >= 1e-6
                    and abs(source_visual_anchor.y - source_neighbour.y) >= 1e-6
                ):
                    if abs(source_visual_offset[0]) >= abs(source_visual_offset[1]):
                        source_elbow = Point(
                            source_neighbour.x,
                            source_visual_anchor.y,
                        )
                    else:
                        source_elbow = Point(
                            source_visual_anchor.x,
                            source_neighbour.y,
                        )
                    template_points.insert(1, source_elbow)
            if target_visual_anchor is not None and not target_uses_bus_rail:
                template_points[-1] = target_visual_anchor
                target_neighbour = template_points[-2]
                if (
                    abs(target_visual_anchor.x - target_neighbour.x) >= 1e-6
                    and abs(target_visual_anchor.y - target_neighbour.y) >= 1e-6
                ):
                    if abs(target_visual_offset[0]) >= abs(target_visual_offset[1]):
                        target_elbow = Point(
                            target_neighbour.x,
                            target_visual_anchor.y,
                        )
                    else:
                        target_elbow = Point(
                            target_visual_anchor.x,
                            target_neighbour.y,
                        )
                    template_points.insert(-1, target_elbow)
            route = _normalise_route(tuple(template_points))
        elif abs(start.x - end.x) < 1e-6 or abs(start.y - end.y) < 1e-6:
            core = (start, end)
        else:
            source_axis = axes.get(edge.source)
            target_axis = axes.get(edge.target)
            vertical_rhythm = (
                source_axis == target_axis == "vertical"
                or (
                    source_axis != target_axis
                    and abs(end.y - start.y) >= abs(end.x - start.x)
                )
            )
            if vertical_rhythm:
                middle_y = (start.y + end.y) / 2.0
                core = (
                    start,
                    Point(start.x, middle_y),
                    Point(end.x, middle_y),
                    end,
                )
            else:
                middle_x = (start.x + end.x) / 2.0
                core = (
                    start,
                    Point(middle_x, start.y),
                    Point(middle_x, end.y),
                    end,
                )
        if template_core is None:
            start_stub = _terminal_stub(
                start_center,
                start,
                axes.get(edge.source),
                anchor_distance=anchor_distances.get(edge.source, 18.0),
                anchor_offset=(
                    _visual_port_anchor_offset(
                        visual_ports,
                        edge.source,
                        start_center,
                        start,
                        axes.get(edge.source),
                    )
                    or (terminal_anchor_offsets or {}).get(edge.source)
                ),
            )
            end_stub = tuple(
                reversed(
                    _terminal_stub(
                        end_center,
                        end,
                        axes.get(edge.target),
                        anchor_distance=anchor_distances.get(edge.target, 18.0),
                        anchor_offset=(
                            _visual_port_anchor_offset(
                                visual_ports,
                                edge.target,
                                end_center,
                                end,
                                axes.get(edge.target),
                            )
                            or (terminal_anchor_offsets or {}).get(edge.target)
                        ),
                    )
                )
            )
            route = _normalise_route(
                (*start_stub, *core[1:-1], *end_stub)
            )
        bounds = (edge_route_bounds or {}).get(edge.edge_id)
        if bounds is not None:
            min_x, min_y, max_x, max_y = bounds
            inset = max(0.0, float(route_inset))
            if max_x - min_x > 2.0 * inset and max_y - min_y > 2.0 * inset:
                min_x += inset
                min_y += inset
                max_x -= inset
                max_y -= inset
            last_index = len(route) - 1
            route = _normalise_route(
                tuple(
                    (
                        point
                        if index in {0, last_index}
                        else Point(
                            min(max(point.x, min_x), max_x),
                            min(max(point.y, min_y), max_y),
                        )
                    )
                    for index, point in enumerate(route)
                )
            )
        routes[edge.edge_id] = route
    return routes


def _orthogonal_edge_routes(
    edges: tuple[DiagramEdge, ...],
    positions: Mapping[str, Point],
    *,
    avoid_shared_trunks: bool = True,
    terminal_axes: Mapping[str, str] | None = None,
    terminal_anchor_distances: Mapping[str, float] | None = None,
    branch_group_edges: Mapping[str, tuple[str, ...]] | None = None,
    visual_ports: Mapping[str, Mapping[str, object]] | None = None,
    port_axes: Mapping[str, str] | None = None,
    terminal_anchor_offsets: Mapping[str, tuple[float, float]] | None = None,
    glyph_envelopes: Mapping[str, tuple[float, float, float, float]] | None = None,
    glyph_rotations: Mapping[str, float] | None = None,
) -> dict[str, tuple[Point, ...]]:
    """Choose deterministic orthogonal routes that avoid nodes and shared trunks."""

    routes: dict[str, tuple[Point, ...]] = {}
    routed_segments: list[tuple[tuple[Point, Point], ...]] = []
    axes = {
        str(node_id): str(axis).casefold()
        for node_id, axis in (terminal_axes or {}).items()
        if str(axis).casefold() in {"horizontal", "vertical", "omni"}
    }
    anchor_distances = {
        str(node_id): float(distance)
        for node_id, distance in (terminal_anchor_distances or {}).items()
        if float(distance) > 0.0
    }
    branch_groups = branch_group_edges or _branch_group_edges(edges)
    edge_group_keys: dict[str, tuple[str, ...]] = {
        edge_id: tuple(
            group_id
            for group_id, group_edges in branch_groups.items()
            if edge_id in group_edges
        )
        for edge_id in (edge.edge_id for edge in edges)
    }
    ports = _edge_port_points(
        edges,
        positions,
        axes,
        branch_group_edges=branch_groups,
        visual_ports=visual_ports,
        port_axes=port_axes,
        glyph_envelopes=glyph_envelopes,
    )
    spatial_cell = 160.0
    spatial: dict[tuple[int, int], list[tuple[str, Point]]] = {}
    for node_id, point in positions.items():
        key = (int(point.x // spatial_cell), int(point.y // spatial_cell))
        spatial.setdefault(key, []).append((node_id, point))

    def _nearby_node_hits(
        segments: tuple[tuple[Point, Point], ...],
        endpoints: set[str],
    ) -> int:
        hits = 0
        for start, end in segments:
            min_x = min(start.x, end.x) - 42.0
            max_x = max(start.x, end.x) + 42.0
            min_y = min(start.y, end.y) - 32.0
            max_y = max(start.y, end.y) + 32.0
            for cell_x in range(int(min_x // spatial_cell), int(max_x // spatial_cell) + 1):
                for cell_y in range(int(min_y // spatial_cell), int(max_y // spatial_cell) + 1):
                    for node_id, point in spatial.get((cell_x, cell_y), ()):
                        if node_id in endpoints:
                            continue
                        if _segment_hits_point(start, end, point):
                            hits += 1
        return hits
    ordered_edges = sorted(
        edges,
        key=lambda edge: _branch_edge_sort_key(edge, positions, edge_group_keys),
    )
    for edge in ordered_edges:
        start_center = positions[edge.source]
        end_center = positions[edge.target]
        start = ports[edge.edge_id][edge.source]
        end = ports[edge.edge_id][edge.target]
        # Keep a broad deterministic bank of parallel channels.  The old
        # three-channel bank was too narrow for dense connectivity nodes and
        # forced later fan-in/fan-out edges back onto an existing trunk.
        offsets = tuple(
            dict.fromkeys(
                offset
                for distance in range(0, 13)
                for offset in ((-70.0 * distance), (70.0 * distance))
            )
        )
        candidates: list[tuple[Point, ...]] = []
        if abs(start.x - end.x) < 1e-6:
            candidates.append((start, end))
            for offset in offsets[1:]:
                candidates.append(
                    (
                        start,
                        Point(start.x + offset, start.y),
                        Point(end.x + offset, end.y),
                        end,
                    )
                )
        elif abs(start.y - end.y) < 1e-6:
            candidates.append((start, end))
            for offset in offsets[1:]:
                candidates.append(
                    (
                        start,
                        Point(start.x, start.y + offset),
                        Point(end.x, end.y + offset),
                        end,
                    )
                )
        else:
            candidates.extend(
                (
                    (start, Point(end.x, start.y), end),
                    (start, Point(start.x, end.y), end),
                )
            )
            middle_x = (start.x + end.x) / 2.0
            middle_y = (start.y + end.y) / 2.0
            for offset in offsets:
                candidates.append(
                    (
                        start,
                        Point(middle_x + offset, start.y),
                        Point(middle_x + offset, end.y),
                        end,
                    )
                )
                candidates.append(
                    (
                        start,
                        Point(start.x, middle_y + offset),
                        Point(end.x, middle_y + offset),
                        end,
                    )
                )

        best_route = None
        best_score = None
        for raw_candidate in candidates:
            candidate = _normalise_route(raw_candidate)
            segments = _route_segments(candidate)
            node_hits = _nearby_node_hits(
                segments,
                {edge.source, edge.target},
            )
            shared_length = (
                sum(
                    _collinear_overlap(segment, routed_segment)
                    for routed in routed_segments
                    for routed_segment in routed
                    for segment in segments
                )
                if avoid_shared_trunks
                else 0.0
            )
            crossing_count = (
                sum(
                    _orthogonal_crosses(segment, routed_segment)
                    for routed in routed_segments
                    for routed_segment in routed
                    for segment in segments
                )
                if avoid_shared_trunks
                else 0
            )
            length = sum(
                abs(first.x - second.x) + abs(first.y - second.y)
                for first, second in segments
            )
            score = (
                node_hits,
                shared_length,
                crossing_count,
                length + max(0, len(candidate) - 2) * 35.0,
                tuple((point.x, point.y) for point in candidate),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_route = candidate
        assert best_route is not None
        best_route = _protect_inward_terminal_exit(
            best_route,
            start_center,
            start,
            axes.get(edge.source),
            clearance=max(
                24.0,
                anchor_distances.get(edge.source, 18.0) + 6.0,
            ),
        )
        start_stub = _terminal_stub(
            start_center,
            start,
            axes.get(edge.source),
            anchor_distance=anchor_distances.get(edge.source, 18.0),
            anchor_offset=(
                _visual_port_anchor_offset(
                    visual_ports,
                    edge.source,
                    start_center,
                    start,
                    axes.get(edge.source),
                )
                or (terminal_anchor_offsets or {}).get(edge.source)
            ),
        )
        end_stub = tuple(
            reversed(
                _terminal_stub(
                    end_center,
                    end,
                    axes.get(edge.target),
                    anchor_distance=anchor_distances.get(edge.target, 18.0),
                    anchor_offset=(
                        _visual_port_anchor_offset(
                            visual_ports,
                            edge.target,
                            end_center,
                            end,
                            axes.get(edge.target),
                        )
                        or (terminal_anchor_offsets or {}).get(edge.target)
                    ),
                )
            )
        )
        full_route = _normalise_route(
            (
                *start_stub,
                *best_route[1:-1],
                *end_stub,
            )
        )
        routes[edge.edge_id] = full_route
        routed_segments.append(_route_segments(full_route))
    return routes


class RoomRouteConstraintError(RuntimeError):
    """Raised when no route can satisfy an evidence-backed room contract."""


def _point_in_box(
    point: Point,
    box: tuple[float, float, float, float],
    *,
    strict: bool = False,
) -> bool:
    epsilon = 1e-6
    if strict:
        return (
            box[0] + epsilon < point.x < box[2] - epsilon
            and box[1] + epsilon < point.y < box[3] - epsilon
        )
    return (
        box[0] - epsilon <= point.x <= box[2] + epsilon
        and box[1] - epsilon <= point.y <= box[3] + epsilon
    )


def _segment_enters_box(
    start: Point,
    end: Point,
    box: tuple[float, float, float, float],
) -> bool:
    """Return whether an orthogonal segment enters a rectangle interior."""

    epsilon = 1e-6
    if abs(start.y - end.y) <= epsilon:
        y = start.y
        low, high = sorted((start.x, end.x))
        return (
            box[1] + epsilon < y < box[3] - epsilon
            and max(low, box[0]) < min(high, box[2]) - epsilon
        )
    if abs(start.x - end.x) <= epsilon:
        x = start.x
        low, high = sorted((start.y, end.y))
        return (
            box[0] + epsilon < x < box[2] - epsilon
            and max(low, box[1]) < min(high, box[3]) - epsilon
        )
    return True


def _route_enters_box(
    route: tuple[Point, ...],
    box: tuple[float, float, float, float],
) -> bool:
    return any(
        _segment_enters_box(first, second, box)
        for first, second in _route_segments(route)
    )


def _route_inside_box(
    route: tuple[Point, ...],
    box: tuple[float, float, float, float],
) -> bool:
    return bool(route) and all(_point_in_box(point, box) for point in route)


def _segment_overlaps_box_boundary(
    start: Point,
    end: Point,
    box: tuple[float, float, float, float],
) -> bool:
    epsilon = 1e-6
    if abs(start.y - end.y) <= epsilon and (
        abs(start.y - box[1]) <= epsilon or abs(start.y - box[3]) <= epsilon
    ):
        low, high = sorted((start.x, end.x))
        return max(low, box[0]) < min(high, box[2]) - epsilon
    if abs(start.x - end.x) <= epsilon and (
        abs(start.x - box[0]) <= epsilon or abs(start.x - box[2]) <= epsilon
    ):
        low, high = sorted((start.y, end.y))
        return max(low, box[1]) < min(high, box[3]) - epsilon
    return False


def _point_on_box_boundary(
    point: Point,
    box: tuple[float, float, float, float],
) -> bool:
    epsilon = 1e-6
    return bool(
        _point_in_box(point, box)
        and (
            abs(point.x - box[0]) <= epsilon
            or abs(point.x - box[2]) <= epsilon
            or abs(point.y - box[1]) <= epsilon
            or abs(point.y - box[3]) <= epsilon
        )
    )


def _boundary_crossings(
    route: tuple[Point, ...],
    box: tuple[float, float, float, float],
) -> tuple[Point, ...]:
    """Collect inside/outside transitions, ignoring tangential frame touches."""

    epsilon = 1e-6

    def classification(point: Point) -> str:
        if _point_in_box(point, box, strict=True):
            return "inside"
        if _point_in_box(point, box):
            return "boundary"
        return "outside"

    def segment_intersections(start: Point, end: Point) -> tuple[Point, ...]:
        rows: list[Point] = []
        if abs(start.x - end.x) <= epsilon:
            x = start.x
            low, high = sorted((start.y, end.y))
            if box[0] - epsilon <= x <= box[2] + epsilon:
                rows.extend(
                    Point(x, y)
                    for y in (box[1], box[3])
                    if low - epsilon <= y <= high + epsilon
                )
        elif abs(start.y - end.y) <= epsilon:
            y = start.y
            low, high = sorted((start.x, end.x))
            if box[1] - epsilon <= y <= box[3] + epsilon:
                rows.extend(
                    Point(x, y)
                    for x in (box[0], box[2])
                    if low - epsilon <= x <= high + epsilon
                )
        return tuple(rows)

    crossings: list[Point] = []
    classes = tuple(classification(point) for point in route)
    for index, (start, end) in enumerate(_route_segments(route)):
        first_class, second_class = classes[index], classes[index + 1]
        if "boundary" in {first_class, second_class}:
            continue
        intersections = segment_intersections(start, end)
        if first_class != second_class:
            crossings.extend(intersections[:1])
        elif first_class == "outside" and _segment_enters_box(start, end, box):
            crossings.extend(intersections)

    index = 0
    while index < len(route):
        if classes[index] != "boundary":
            index += 1
            continue
        end_index = index
        while end_index + 1 < len(route) and classes[end_index + 1] == "boundary":
            end_index += 1
        previous_class = classes[index - 1] if index > 0 else None
        next_class = classes[end_index + 1] if end_index + 1 < len(route) else None
        if (
            previous_class in {"inside", "outside"}
            and next_class in {"inside", "outside"}
            and previous_class != next_class
        ):
            crossings.append(
                route[index] if previous_class == "inside" else route[end_index]
            )
        index = end_index + 1
    stable: list[Point] = []
    for point in crossings:
        if not any(
            abs(point.x - other.x) <= epsilon
            and abs(point.y - other.y) <= epsilon
            for other in stable
        ):
            stable.append(point)
    return tuple(stable)


def _room_anchor_index(
    room_frames: Mapping[str, RoomFrame],
) -> dict[str, BoundaryPortAnchor]:
    return {
        anchor.port_id: anchor
        for room_id in sorted(room_frames)
        for anchor in room_frames[room_id].port_anchors
    }


def _route_constraint_violations(
    edge: DiagramEdge,
    route: tuple[Point, ...],
    constraint: object,
    room_frames: Mapping[str, RoomFrame],
) -> tuple[dict[str, object], ...]:
    violations: list[dict[str, object]] = []
    internal_room_id = getattr(constraint, "internal_room_id", None)
    if internal_room_id:
        frame = room_frames.get(str(internal_room_id))
        if frame is None or not _route_inside_box(route, frame.interior):
            violations.append({
                "constraint_id": "internal_room_containment",
                "edge_id": edge.edge_id,
                "room_id": str(internal_room_id),
                "reason": "internal route leaves the authorized room interior",
                "room_box": None if frame is None else list(frame.interior),
                "route": [[point.x, point.y] for point in route],
            })
    anchors = _room_anchor_index(room_frames)
    authorized_room_ids: set[str] = set()
    for port_id in tuple(getattr(constraint, "authorized_port_ids", ())):
        anchor = anchors.get(str(port_id))
        if anchor is None:
            violations.append({
                "constraint_id": "authorized_boundary_port",
                "edge_id": edge.edge_id,
                "room_id": "",
                "boundary_port_id": str(port_id),
                "reason": "authorized boundary port has no layout anchor",
            })
            continue
        authorized_room_ids.add(anchor.room_id)
        frame = room_frames.get(anchor.room_id)
        crossings = () if frame is None else _boundary_crossings(route, frame.box)
        if (
            len(crossings) != 1
            or abs(crossings[0].x - anchor.frame_point.x) > 1e-6
            or abs(crossings[0].y - anchor.frame_point.y) > 1e-6
        ):
            violations.append({
                "constraint_id": "authorized_boundary_port",
                "edge_id": edge.edge_id,
                "room_id": anchor.room_id,
                "boundary_port_id": anchor.port_id,
                "reason": "room boundary is not crossed exactly once at the authorized port",
            })
    for room_id in tuple(getattr(constraint, "forbidden_room_ids", ())):
        frame = room_frames.get(str(room_id))
        enters = frame is not None and _route_enters_box(route, frame.box)
        touches = bool(
            frame is not None
            and (
                any(_point_on_box_boundary(point, frame.box) for point in route)
                or any(
                    _segment_overlaps_box_boundary(first, second, frame.box)
                    for first, second in _route_segments(route)
                )
            )
        )
        if frame is not None and (enters or touches):
            segment = next(
                (
                    (first, second)
                    for first, second in _route_segments(route)
                    if _segment_enters_box(first, second, frame.box)
                ),
                None,
            )
            violations.append({
                "constraint_id": "unrelated_room_exclusion",
                "edge_id": edge.edge_id,
                "room_id": str(room_id),
                "reason": (
                    "route enters an unrelated room"
                    if enters
                    else "route touches an unrelated room boundary"
                ),
                "room_box": list(frame.box),
                "segment": (
                    None
                    if segment is None
                    else [
                        [segment[0].x, segment[0].y],
                        [segment[1].x, segment[1].y],
                    ]
                ),
            })
    involved_room_ids = set(authorized_room_ids)
    if internal_room_id:
        involved_room_ids.add(str(internal_room_id))
    for room_id in sorted(involved_room_ids):
        frame = room_frames.get(room_id)
        if frame is None:
            continue
        if any(
            _segment_overlaps_box_boundary(first, second, frame.box)
            for first, second in _route_segments(route)
        ):
            violations.append({
                "constraint_id": "room_boundary_overlap",
                "edge_id": edge.edge_id,
                "room_id": room_id,
                "reason": "route overlaps a station boundary",
                "room_box": list(frame.box),
            })
    return tuple(violations)


def _station_bus_support_edge(
    edge: DiagramEdge,
    station_node_geometry: Mapping[str, _StationTemplateNodeGeometry],
) -> bool:
    """Return whether an evidence edge is replaced visually by one bus rail.

    A bay spoke has exactly one bus member endpoint and must retain the normal
    crossing mask used by the general renderer.  An edge whose two endpoints
    are members of the same station bus is only the source DisplayGraph's
    construction/evidence link; the station template renders that relationship
    as the continuous ``station-bus-rail`` instead.
    """

    source = station_node_geometry.get(edge.source)
    target = station_node_geometry.get(edge.target)
    return bool(
        source is not None
        and target is not None
        and source.bay_id is None
        and target.bay_id is None
        and source.room_id
        and source.room_id == target.room_id
        and source.bus_id
        and source.bus_id == target.bus_id
    )


def _edge_classes(edge: DiagramEdge) -> tuple[str, ...]:
    classes = [
        "edge",
        "edge-physical" if edge.physical else "edge-derived",
        f"edge-{_css_token(edge.kind)}",
    ]
    if edge.kind == "display_ac_line_segment":
        classes.append("lkv10")
    return tuple(classes)


def _strict_orthogonal_crossing(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
) -> tuple[Point, bool] | None:
    """Return a strict interior crossing and first-segment orientation."""

    epsilon = 1e-6
    first_horizontal = abs(first_start.y - first_end.y) <= epsilon
    second_horizontal = abs(second_start.y - second_end.y) <= epsilon
    first_vertical = abs(first_start.x - first_end.x) <= epsilon
    second_vertical = abs(second_start.x - second_end.x) <= epsilon
    if not (
        (first_horizontal and second_vertical)
        or (first_vertical and second_horizontal)
    ):
        return None
    horizontal = (
        (first_start, first_end)
        if first_horizontal
        else (second_start, second_end)
    )
    vertical = (
        (second_start, second_end)
        if first_horizontal
        else (first_start, first_end)
    )
    left, right = sorted((horizontal[0].x, horizontal[1].x))
    top, bottom = sorted((vertical[0].y, vertical[1].y))
    point = Point(vertical[0].x, horizontal[0].y)
    if not (
        left + epsilon < point.x < right - epsilon
        and top + epsilon < point.y < bottom - epsilon
    ):
        return None
    return point, first_horizontal


def _crossing_overpass_priority(
    edge: DiagramEdge,
    *,
    horizontal: bool,
) -> tuple[int, int, int, int]:
    """Choose the visually continuous route without relying on edge ids."""

    return (
        int(str(edge.attributes.get("route_scope") or "") == "feeder_global"),
        int(
            str(edge.attributes.get("display_edge_role") or "")
            == "feeder_line_segment"
        ),
        int(edge.kind == "display_ac_line_segment"),
        int(horizontal),
    )


def _crossing_analysis_route(route: tuple[Point, ...]) -> tuple[Point, ...]:
    """Remove non-semantic collinear waypoints for intersection analysis only."""

    epsilon = 1e-6
    result: list[Point] = []
    for point in route:
        if result and (
            abs(result[-1].x - point.x) <= epsilon
            and abs(result[-1].y - point.y) <= epsilon
        ):
            continue
        result.append(point)
        while len(result) >= 3:
            before, middle, after = result[-3:]
            vertical = (
                abs(before.x - middle.x) <= epsilon
                and abs(middle.x - after.x) <= epsilon
                and min(before.y, after.y) - epsilon
                <= middle.y
                <= max(before.y, after.y) + epsilon
            )
            horizontal = (
                abs(before.y - middle.y) <= epsilon
                and abs(middle.y - after.y) <= epsilon
                and min(before.x, after.x) - epsilon
                <= middle.x
                <= max(before.x, after.x) + epsilon
            )
            if not (vertical or horizontal):
                break
            result.pop(-2)
    return tuple(result)


def _point_on_segment_interior(
    point: Point,
    start: Point,
    end: Point,
) -> bool:
    epsilon = 1e-6
    horizontal = abs(start.y - end.y) <= epsilon
    vertical = abs(start.x - end.x) <= epsilon
    if horizontal:
        low, high = sorted((start.x, end.x))
        return abs(point.y - start.y) <= epsilon and low + epsilon < point.x < high - epsilon
    if vertical:
        low, high = sorted((start.y, end.y))
        return abs(point.x - start.x) <= epsilon and low + epsilon < point.y < high - epsilon
    return False


def _segments_are_orthogonal(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
) -> bool:
    epsilon = 1e-6
    first_horizontal = abs(first_start.y - first_end.y) <= epsilon
    first_vertical = abs(first_start.x - first_end.x) <= epsilon
    second_horizontal = abs(second_start.y - second_end.y) <= epsilon
    second_vertical = abs(second_start.x - second_end.x) <= epsilon
    return (first_horizontal and second_vertical) or (
        first_vertical and second_horizontal
    )


def _endpoint_contact_overlays(
    edges: tuple[DiagramEdge, ...],
    edge_routes: Mapping[str, tuple[Point, ...]],
    enabled: Mapping[str, bool],
    *,
    half_length: float,
) -> tuple[_LocalCrossingOverlay, ...]:
    overlays: list[_LocalCrossingOverlay] = []
    seen: set[tuple[str, str, float, float]] = set()
    for first_index, first in enumerate(edges):
        first_route = _crossing_analysis_route(edge_routes.get(first.edge_id, ()))
        if len(first_route) < 2:
            continue
        for second in edges[first_index + 1 :]:
            second_route = _crossing_analysis_route(
                edge_routes.get(second.edge_id, ())
            )
            if len(second_route) < 2:
                continue
            directions = (
                (first, first_route, second, second_route),
                (second, second_route, first, first_route),
            )
            for endpoint_edge, endpoint_route, interior_edge, interior_route in directions:
                if not bool(enabled.get(interior_edge.edge_id, True)):
                    continue
                interior_endpoints = (
                    (interior_edge.source, interior_route[0]),
                    (interior_edge.target, interior_route[-1]),
                )
                endpoint_specs = (
                    (endpoint_edge.source, endpoint_route[0], endpoint_route[1]),
                    (endpoint_edge.target, endpoint_route[-1], endpoint_route[-2]),
                )
                for endpoint_node, point, neighbor in endpoint_specs:
                    if any(
                        endpoint_node == other_node
                        and abs(point.x - other_point.x) <= 1e-6
                        and abs(point.y - other_point.y) <= 1e-6
                        for other_node, other_point in interior_endpoints
                    ):
                        continue
                    for segment_start, segment_end in _route_segments(interior_route):
                        if not _point_on_segment_interior(
                            point,
                            segment_start,
                            segment_end,
                        ) or not _segments_are_orthogonal(
                            point,
                            neighbor,
                            segment_start,
                            segment_end,
                        ):
                            continue
                        key = (
                            endpoint_edge.edge_id,
                            interior_edge.edge_id,
                            round(point.x, 6),
                            round(point.y, 6),
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        local_half_length = max(1.0, float(half_length))
                        if abs(segment_start.y - segment_end.y) <= 1e-6:
                            low, high = sorted((segment_start.x, segment_end.x))
                            local_start = Point(
                                max(low, point.x - local_half_length),
                                point.y,
                            )
                            local_end = Point(
                                min(high, point.x + local_half_length),
                                point.y,
                            )
                        else:
                            low, high = sorted((segment_start.y, segment_end.y))
                            local_start = Point(
                                point.x,
                                max(low, point.y - local_half_length),
                            )
                            local_end = Point(
                                point.x,
                                min(high, point.y + local_half_length),
                            )
                        overlays.append(
                            _LocalCrossingOverlay(
                                point=point,
                                start=local_start,
                                end=local_end,
                                overpass_edge=interior_edge,
                                underpass_edge_id=endpoint_edge.edge_id,
                                kind="unconnected-orthogonal-endpoint-contact",
                            )
                        )
    return tuple(overlays)


def _local_crossing_overlays(
    edges: tuple[DiagramEdge, ...],
    edge_routes: Mapping[str, tuple[Point, ...]],
    *,
    crossing_gap_enabled_by_edge: Mapping[str, bool] | None = None,
    half_length: float = 4.0,
) -> tuple[_LocalCrossingOverlay, ...]:
    """Build point-local gaps only for strict interior orthogonal crossings.

    Endpoint contacts and T contacts are excluded because they are the normal
    geometry of a real topology junction.  The overpass is selected from
    semantic route roles and orientation, so renaming an edge cannot change
    the visible connection meaning.
    """

    enabled = crossing_gap_enabled_by_edge or {}
    overlays: list[_LocalCrossingOverlay] = []
    stable_edges = tuple(edges)
    for first_index, first in enumerate(stable_edges):
        first_route = _crossing_analysis_route(
            edge_routes.get(first.edge_id, ())
        )
        if len(first_route) < 2:
            continue
        for second in stable_edges[first_index + 1 :]:
            second_route = _crossing_analysis_route(
                edge_routes.get(second.edge_id, ())
            )
            if len(second_route) < 2:
                continue
            first_enabled = bool(enabled.get(first.edge_id, True))
            second_enabled = bool(enabled.get(second.edge_id, True))
            if not first_enabled and not second_enabled:
                continue
            for first_start, first_end in _route_segments(first_route):
                for second_start, second_end in _route_segments(second_route):
                    crossing = _strict_orthogonal_crossing(
                        first_start,
                        first_end,
                        second_start,
                        second_end,
                    )
                    if crossing is None:
                        continue
                    point, first_horizontal = crossing
                    if first_enabled and not second_enabled:
                        overpass = first
                        overpass_start, overpass_end = first_start, first_end
                        overpass_horizontal = first_horizontal
                        underpass = second
                    elif second_enabled and not first_enabled:
                        overpass = second
                        overpass_start, overpass_end = second_start, second_end
                        overpass_horizontal = not first_horizontal
                        underpass = first
                    else:
                        first_priority = _crossing_overpass_priority(
                            first,
                            horizontal=first_horizontal,
                        )
                        second_priority = _crossing_overpass_priority(
                            second,
                            horizontal=not first_horizontal,
                        )
                        if first_priority >= second_priority:
                            overpass = first
                            overpass_start, overpass_end = first_start, first_end
                            overpass_horizontal = first_horizontal
                            underpass = second
                        else:
                            overpass = second
                            overpass_start, overpass_end = second_start, second_end
                            overpass_horizontal = not first_horizontal
                            underpass = first
                    local_half_length = max(1.0, float(half_length))
                    if overpass_horizontal:
                        low, high = sorted((overpass_start.x, overpass_end.x))
                        local_start = Point(max(low, point.x - local_half_length), point.y)
                        local_end = Point(min(high, point.x + local_half_length), point.y)
                    else:
                        low, high = sorted((overpass_start.y, overpass_end.y))
                        local_start = Point(point.x, max(low, point.y - local_half_length))
                        local_end = Point(point.x, min(high, point.y + local_half_length))
                    overlays.append(
                        _LocalCrossingOverlay(
                            point=point,
                            start=local_start,
                            end=local_end,
                            overpass_edge=overpass,
                            underpass_edge_id=underpass.edge_id,
                        )
                    )
    overlays.extend(
        _endpoint_contact_overlays(
            stable_edges,
            edge_routes,
            enabled,
            half_length=half_length,
        )
    )
    return tuple(
        sorted(
            overlays,
            key=lambda item: (
                round(item.point.y, 6),
                round(item.point.x, 6),
                item.overpass_edge.kind,
                item.underpass_edge_id,
            ),
        )
    )


def _crossing_overlays_svg(
    overlays: tuple[_LocalCrossingOverlay, ...],
) -> str:
    rows: list[str] = []
    for overlay in overlays:
        edge = overlay.overpass_edge
        path_data = (
            f"M{overlay.start.x:.2f} {overlay.start.y:.2f} "
            f"L{overlay.end.x:.2f} {overlay.end.y:.2f}"
        )
        primitive = (
            '<polyline class="edge-crossing-overpass" points="'
            f"{overlay.start.x:.2f},{overlay.start.y:.2f} "
            f'{overlay.end.x:.2f},{overlay.end.y:.2f}"/>'
            if edge.kind == "display_ac_line_segment"
            else f'<path class="edge-crossing-overpass" d="{path_data}"/>'
        )
        rows.append(
            f'<g class="edge-crossing-overlay {" ".join(_edge_classes(edge))}" '
            f'data-crossing-kind="{_attr(overlay.kind)}" '
            f'data-crossing-x="{overlay.point.x:.2f}" '
            f'data-crossing-y="{overlay.point.y:.2f}" '
            f'data-overpass-edge-id="{_attr(edge.edge_id)}" '
            f'data-underpass-edge-id="{_attr(overlay.underpass_edge_id)}">'
            f'<path class="edge-crossing-local-gap" aria-hidden="true" d="{path_data}"/>'
            f"{primitive}</g>"
        )
    return "\n    ".join(rows)


def _edge_svg(
    edge: DiagramEdge,
    route: tuple[Point, ...],
    *,
    hover_title: str | None = None,
    route_constraint: object | None = None,
    crossing_gap_enabled: bool = True,
) -> str:
    is_ac_line_segment = edge.kind == "display_ac_line_segment"
    symbol_rule = parameterized_symbol_rule(
        "ac_line_segment" if is_ac_line_segment else "connection_line"
    )
    classes = _edge_classes(edge)
    title = hover_title or edge.label or edge.kind
    path_data = " ".join(
        (
            f"M{route[0].x:.2f} {route[0].y:.2f}",
            *(f"L{point.x:.2f} {point.y:.2f}" for point in route[1:]),
        )
    )
    connectivity_keys = _edge_connectivity_keys(edge)
    connectivity_raw_ids = _edge_attribute_values(
        edge, "connectivity_node_raw_ids"
    )
    source_terminal_ids = _edge_attribute_values(edge, "source_terminal_ids")
    target_terminal_ids = _edge_attribute_values(edge, "target_terminal_ids")
    source_atomic_port_name = str(
        edge.attributes.get("source_atomic_port_name") or ""
    )
    target_atomic_port_name = str(
        edge.attributes.get("target_atomic_port_name") or ""
    )
    source_line_segment_key = str(
        edge.attributes.get("source_line_segment_key") or ""
    )
    source_line_segment_raw_id = str(
        edge.attributes.get("source_line_segment_raw_id") or ""
    )
    source_line_segment_rows = _edge_attribute_values(
        edge, "source_line_segment_source_row_ids"
    )
    internal_room_id = str(
        getattr(route_constraint, "internal_room_id", "") or ""
    )
    authorized_port_ids = tuple(
        str(value)
        for value in getattr(route_constraint, "authorized_port_ids", ())
    )
    forbidden_room_ids = tuple(
        str(value)
        for value in getattr(route_constraint, "forbidden_room_ids", ())
    )
    crossing_gap_policy = (
        "local-crossing-participant"
        if crossing_gap_enabled
        else "suppressed-bus-support"
    )
    primitive_markup = (
        '<polyline points="'
        + " ".join(f"{point.x:.2f},{point.y:.2f}" for point in route)
        + '"/>'
        if is_ac_line_segment
        else f'<path d="{path_data}"/>'
    )
    source_metadata = (
        "<metadata>"
        f'<iec:PSR_Ref ObjectID="{_attr(source_line_segment_raw_id)}" '
        f'ObjectName="{_attr(edge.label or source_line_segment_raw_id)}" '
        'PSRType="1702" '
        f'data-source-node-key="{_attr(source_line_segment_key)}" '
        f'data-source-row-ids="{_attr("|".join(source_line_segment_rows))}"/>'
        '<iec:Layer_Ref ObjectName="ACLineSegment_Layer"/>'
        "</metadata>"
        if is_ac_line_segment
        else ""
    )
    return (
        f'<g id="{_dom_id("edge", edge.edge_id)}" class="{" ".join(classes)}" '
        f'data-edge-id="{_attr(edge.edge_id)}" data-kind="{_attr(edge.kind)}" '
        f'data-source-node="{_attr(edge.source)}" '
        f'data-target-node="{_attr(edge.target)}" '
        f'data-physical="{str(edge.physical).lower()}" '
        f'data-topology-semantics="{_attr(str(edge.attributes.get("topology_semantics", "")))}" '
        f'data-projection-role="{_attr(str(edge.attributes.get("projection_role", "")))}" '
        f'data-display-edge-role="{_attr(str(edge.attributes.get("display_edge_role", "")))}" '
        f'data-relation-role="{_attr(str(edge.attributes.get("relation_role", "")))}" '
        f'data-route-scope="{_attr(str(edge.attributes.get("route_scope", "")))}" '
        f'data-semantic-render-stage="{_attr(str(edge.attributes.get("semantic_render_stage", "")))}" '
        f'data-connectivity-node-keys="{_attr("|".join(connectivity_keys))}" '
        f'data-connectivity-node-raw-ids="{_attr("|".join(connectivity_raw_ids))}" '
        f'data-source-terminal-ids="{_attr("|".join(source_terminal_ids))}" '
        f'data-target-terminal-ids="{_attr("|".join(target_terminal_ids))}" '
        f'data-source-atomic-port-name="{_attr(source_atomic_port_name)}" '
        f'data-target-atomic-port-name="{_attr(target_atomic_port_name)}" '
        f'data-source-line-segment-key="{_attr(source_line_segment_key)}" '
        f'data-source-line-segment-raw-id="{_attr(source_line_segment_raw_id)}" '
        f'data-source-line-segment-source-row-ids="{_attr("|".join(source_line_segment_rows))}" '
        f'data-internal-room-id="{_attr(internal_room_id)}" '
        f'data-authorized-boundary-port-ids="{_attr("|".join(authorized_port_ids))}" '
        f'data-forbidden-room-ids="{_attr("|".join(forbidden_room_ids))}" '
        f'data-symbol-rule="{symbol_rule.rule_id}" '
        f'data-crossing-gap-policy="{crossing_gap_policy}">'
        f"<title>{_text(title)}</title>"
        f"{source_metadata}"
        f"{primitive_markup}"
        "</g>"
    )


def _node_classes(
    node: DiagramNode,
    *,
    footprint_class: str | None = None,
) -> str:
    classes = ["node", f"node-{_css_token(node.kind)}"]
    if footprint_class:
        classes.append(footprint_class)
    state = node.attributes.get("operating_state")
    if state:
        classes.append(f"state-{_css_token(str(state))}")
    if node.attributes.get("state_assumed"):
        classes.append("state-assumed")
    trace_role = str(node.attributes.get("trace_role") or "")
    if trace_role:
        classes.append(f"node-trace-{_css_token(trace_role)}")
    return " ".join(classes)


def _generated_glink_id(edge_id: str) -> str:
    return _dom_id("GLINK", edge_id)


def _node_metadata_svg(
    node: DiagramNode,
    incident_edge_ids: tuple[str, ...],
    edge_physical_by_id: Mapping[str, bool],
    edge_semantics_by_id: Mapping[str, str],
) -> str:
    rows = "|".join(node.source_row_ids)
    metadata: list[str] = []
    source_label = node.attributes.get("source_label") or node.label
    display_label = node.attributes.get("display_label") or node.label
    if node.kind in {
        "equipment",
        "line_end",
        "tie_switch",
        "feeder",
        "station",
    }:
        metadata.append(
            f'<iec:PSR_Ref ObjectID="{_attr(node.raw_id)}" '
            f'ObjectName="{_attr(source_label)}" PSRType="{_attr(node.symbol_key)}" '
            f'data-display-label="{_attr(display_label)}" '
            f'data-source-row-ids="{_attr(rows)}"/>'
        )
    metadata.extend(
        f'<iec:GLink_Ref ObjectID="{_generated_glink_id(edge_id)}" '
        f'data-evidence-edge-id="{_attr(edge_id)}" '
        f'data-physical="{str(bool(edge_physical_by_id.get(edge_id, False))).lower()}" '
        f'data-topology-semantics="{_attr(edge_semantics_by_id.get(edge_id, "unknown"))}"/>'
        for edge_id in incident_edge_ids
    )
    metadata.append(
        f'<iec:Layer_Ref ObjectName="{_attr(node.kind)}_Layer"/>'
    )
    return "<metadata>" + "".join(metadata) + "</metadata>"


def _edge_hover_title(
    edge: DiagramEdge,
    node_labels: Mapping[str, str],
) -> str:
    """Build a compact, on-hover explanation without adding canvas text."""

    source = node_labels.get(edge.source, edge.source)
    target = node_labels.get(edge.target, edge.target)
    title = f"{source} ↔ {target}"
    source_line_segment_raw_id = str(
        edge.attributes.get("source_line_segment_raw_id") or ""
    )
    if source_line_segment_raw_id:
        title += f"；线路段：{source_line_segment_raw_id}"
    connectivity = tuple(
        node_labels[key]
        for key in _edge_connectivity_keys(edge)
        if key in node_labels
    )
    if not connectivity:
        connectivity = _edge_attribute_values(edge, "connectivity_node_raw_ids")
    if connectivity:
        title += f"；连接节点：{'、'.join(connectivity)}"
    if edge.physical:
        title += "；物理拓扑证据"
    elif edge.kind in {"display_equipment_link", "display_ac_line_segment"}:
        title += "；显示投影（不新增物理边）"
    else:
        title += f"；{edge.label or edge.kind}"
    return title


def _node_hover_title(
    node: DiagramNode,
    incident_edges: tuple[DiagramEdge, ...],
    node_labels: Mapping[str, str],
) -> str:
    """Build a node tooltip that exposes the local connectivity only."""

    title = f"{node.label} [{node.raw_id}]"
    peers: list[str] = []
    for edge in incident_edges:
        other_id = edge.target if edge.source == node.node_id else edge.source
        other = node_labels.get(other_id, other_id)
        connectivity = tuple(
            node_labels[key]
            for key in _edge_connectivity_keys(edge)
            if key in node_labels
        )
        source_line_segment_raw_id = str(
            edge.attributes.get("source_line_segment_raw_id") or ""
        )
        if node.kind == "connectivity_node":
            value = other
        elif source_line_segment_raw_id:
            value = f"{other}（线路段 {source_line_segment_raw_id}）"
        elif connectivity:
            value = f"{other}（{'、'.join(connectivity)}）"
        else:
            value = other
        if value not in peers:
            peers.append(value)
    if peers:
        title += f"；接入/连接：{'、'.join(sorted(peers))}"
    return title


def _state_overlay(node: DiagramNode) -> str:
    resolved = state_overlay_for(node)
    if resolved is None:
        return ""
    symbol_id, css_classes = resolved
    return (
        f'<use class="{_attr(css_classes)}" href="#{_attr(symbol_id)}" '
        'x="-16" y="-16" width="32" height="32"/>'
    )


def _profile_node_keys(node: DiagramNode) -> tuple[str, ...]:
    return tuple(
        key
        for key in (
            node.node_id,
            str(node.raw_id),
            node.symbol_key,
            node.kind,
        )
        if key
    )


def _mapping_profile_value(value: Mapping[object, object], node: DiagramNode) -> object:
    """Resolve a profile mapping by node, symbol, kind, or default."""

    for key in _profile_node_keys(node):
        if key in value:
            return value[key]
    for key in ("by_node", "by_node_id", "by_symbol", "by_symbol_key", "by_kind"):
        nested = value.get(key)
        if isinstance(nested, Mapping):
            for node_key in _profile_node_keys(node):
                if node_key in nested:
                    return nested[node_key]
    for key in ("default", "*"):
        if key in value:
            return value[key]
    return _MISSING


def _call_profile_method(
    profile: object | None,
    names: tuple[str, ...],
    node: DiagramNode,
) -> object:
    if profile is None:
        return _MISSING
    for name in names:
        member = _rule_member(profile, name)
        if not callable(member):
            continue
        for argument in (node, node.node_id, node.symbol_key, node.kind):
            try:
                value = member(argument)
            except (AttributeError, TypeError):
                continue
            if value is not None:
                return value
        try:
            value = member()
        except (AttributeError, TypeError):
            continue
        if value is not None:
            return value
    return _MISSING


def _profile_value(
    profile: object | None,
    node: DiagramNode,
    aliases: tuple[str, ...],
    method_aliases: tuple[str, ...],
    *,
    resolve_mapping: bool = True,
) -> object:
    value = _call_profile_method(profile, method_aliases, node)
    if value is not _MISSING:
        return value
    if profile is None:
        return _MISSING
    value = _rule_lookup(profile, aliases)
    if value is _MISSING:
        for section_name in (
            "overrides",
            "by_node",
            "by_symbol",
            "by_kind",
            "glyphs",
        ):
            section = _rule_section(profile, (section_name,))
            if section is not None:
                value = _rule_lookup(section, aliases)
                if value is not _MISSING:
                    break
    if value is _MISSING:
        return _MISSING
    if callable(value):
        value = _call_profile_method(profile, aliases, node)
    if resolve_mapping and isinstance(value, Mapping):
        return _mapping_profile_value(value, node)
    return value


def _terminal_axis_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> str:
    profile_value = _profile_value(
        device_profile,
        node,
        ("terminal_axis", "terminal_axes", "axis"),
        (
            "terminal_axis_for",
            "resolve_terminal_axis",
            "get_terminal_axis",
            "axis_for",
        ),
    )
    if profile_value is not _MISSING:
        profile_axis = str(profile_value).casefold()
        if profile_axis in {"horizontal", "vertical", "omni"}:
            return profile_axis
    explicit = str(node.attributes.get("terminal_axis", "")).casefold()
    if explicit in {"horizontal", "vertical", "omni"}:
        return explicit
    return resolve_symbol(node).definition.terminal_axis


def _terminal_anchor_distance_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> float:
    standard_ports = _standard_visual_ports_for_node(node, device_profile)
    if standard_ports:
        return max(
            (x * x + y * y) ** 0.5
            for x, y in standard_ports.values()
        )
    profile_value = _profile_value(
        device_profile,
        node,
        (
            "terminal_anchor_distance",
            "terminal_anchor_distances",
            "anchor_distance",
            "anchor_distances",
        ),
        (
            "terminal_anchor_distance_for",
            "resolve_terminal_anchor_distance",
            "get_terminal_anchor_distance",
            "anchor_distance_for",
        ),
    )
    if profile_value is not _MISSING:
        profile_distance = _positive_float(profile_value, 0.0)
        if profile_distance > 0.0:
            return profile_distance
    explicit = node.attributes.get("terminal_anchor_distance")
    try:
        if explicit is not None and float(explicit) > 0.0:
            return float(explicit)
    except (TypeError, ValueError):
        pass
    definition = resolve_symbol(node).definition
    return max(definition.width, definition.height) / 2.0


def _footprint_class_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> str | None:
    profile_value = _profile_value(
        device_profile,
        node,
        ("footprint_class", "footprint_classes", "footprint"),
        (
            "footprint_class_for",
            "resolve_footprint_class",
            "get_footprint_class",
            "footprint_for",
        ),
    )
    if profile_value is _MISSING and device_profile is not None:
        profile_value = node.attributes.get("footprint_class", _MISSING)
    if profile_value is _MISSING or profile_value is None:
        return None
    text = str(profile_value).strip()
    if not text:
        return None
    token = _css_token(text)
    return token if token.startswith("footprint-") else f"footprint-{token}"


def _geometry_point(value: object, default: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    if isinstance(value, Mapping):
        raw_x = value.get("x", value.get("dx", default[0]))
        raw_y = value.get("y", value.get("dy", default[1]))
    elif isinstance(value, (tuple, list)) and len(value) >= 2:
        raw_x, raw_y = value[0], value[1]
    else:
        return default
    try:
        x, y = float(raw_x), float(raw_y)
    except (TypeError, ValueError):
        return default
    if not (isfinite(x) and isfinite(y)):
        return default
    return x, y


def _geometry_envelope(
    value: object,
    *,
    width: float = 36.0,
    height: float = 36.0,
) -> tuple[float, float, float, float]:
    """Normalise a glyph envelope to ``left, top, right, bottom``."""

    if isinstance(value, Mapping):
        raw = (
            value.get("left", value.get("min_x", -width / 2.0)),
            value.get("top", value.get("min_y", -height / 2.0)),
            value.get("right", value.get("max_x", width / 2.0)),
            value.get("bottom", value.get("max_y", height / 2.0)),
        )
    elif isinstance(value, (tuple, list)) and len(value) >= 4:
        raw = tuple(value[:4])
    else:
        raw = (-width / 2.0, -height / 2.0, width / 2.0, height / 2.0)
    try:
        left, top, right, bottom = (float(item) for item in raw)
    except (TypeError, ValueError):
        left, top, right, bottom = (-width / 2.0, -height / 2.0, width / 2.0, height / 2.0)
    if not all(isfinite(item) for item in (left, top, right, bottom)):
        left, top, right, bottom = (-width / 2.0, -height / 2.0, width / 2.0, height / 2.0)
    if right <= left:
        right = left + max(1.0, width)
    if bottom <= top:
        bottom = top + max(1.0, height)
    return left, top, right, bottom


def _glyph_width_for_node(node: DiagramNode, device_profile: object | None = None) -> float:
    value = _profile_value(
        device_profile,
        node,
        ("width", "glyph_width", "node_width"),
        ("width_for", "glyph_width_for", "node_width_for"),
        resolve_mapping=False,
    )
    if value is _MISSING:
        return 36.0
    return _positive_float(value, 36.0)


def _glyph_height_for_node(node: DiagramNode, device_profile: object | None = None) -> float:
    value = _profile_value(
        device_profile,
        node,
        ("height", "glyph_height", "node_height"),
        ("height_for", "glyph_height_for", "node_height_for"),
        resolve_mapping=False,
    )
    if value is _MISSING:
        return 36.0
    return _positive_float(value, 36.0)


def _glyph_envelope_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> tuple[float, float, float, float]:
    width = _glyph_width_for_node(node, device_profile)
    height = _glyph_height_for_node(node, device_profile)
    value = _profile_value(
        device_profile,
        node,
        ("relative_envelope", "envelope", "relative_bounds", "bounds"),
        ("relative_envelope_for", "envelope_for", "relative_bounds_for", "bounds_for"),
        resolve_mapping=False,
    )
    if value is _MISSING:
        value = node.attributes.get("relative_envelope", node.attributes.get("envelope", _MISSING))
    if value is _MISSING:
        value = None
    return _geometry_envelope(value, width=width, height=height)


def _rotated_glyph_envelope_for_node(
    node: DiagramNode,
    device_profile: object | None,
    glyph_rotation: float,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned world envelope after glyph rotation."""

    left, top, right, bottom = _glyph_envelope_for_node(node, device_profile)
    angle = radians(glyph_rotation % 360.0)
    if abs(sin(angle)) <= 1e-9 and cos(angle) >= 0.0:
        return left, top, right, bottom
    cosine, sine = cos(angle), sin(angle)
    rotated = tuple(
        (
            x * cosine - y * sine,
            x * sine + y * cosine,
        )
        for x, y in (
            (left, top),
            (right, top),
            (right, bottom),
            (left, bottom),
        )
    )
    return (
        min(point[0] for point in rotated),
        min(point[1] for point in rotated),
        max(point[0] for point in rotated),
        max(point[1] for point in rotated),
    )


def _glyph_size_level_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> str | None:
    value = _profile_value(
        device_profile,
        node,
        ("size_level", "glyph_size_level", "size"),
        ("size_level_for", "glyph_size_level_for", "size_for"),
        resolve_mapping=False,
    )
    if value is _MISSING:
        value = node.attributes.get("size_level", _MISSING)
    if value is _MISSING or value is None:
        return None
    token = _css_token(str(value).strip().casefold())
    return token or None


def _standard_visual_ports_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
    *,
    glyph_rotation: float | None = None,
) -> Mapping[str, tuple[float, float]]:
    """Map the selected standard definition's terminals into glyph coordinates."""

    definition = resolve_symbol(node).definition
    if not definition.terminals:
        return {}
    # SVG ``<use>`` renders standard glyphs with ``xMidYMid meet``.  Mirror
    # that uniform scale here so routed conductors terminate at the browser's
    # actual symbol terminals without stretching circular device geometry.
    scale = min(
        _glyph_width_for_node(node, device_profile) / definition.view_box_width,
        _glyph_height_for_node(node, device_profile) / definition.view_box_height,
    )
    if (
        definition.terminal_axis == "omni"
        and len(definition.terminals) == 1
        and abs(definition.terminals[0][0]) <= 1e-9
        and abs(definition.terminals[0][1]) <= 1e-9
    ):
        return dict(definition.visual_ports)
    angle = radians(
        _glyph_rotation_for_node(node, device_profile)
        if glyph_rotation is None
        else glyph_rotation
    )
    cosine, sine = cos(angle), sin(angle)
    points = tuple(
        (
            (x * cosine - y * sine) * scale,
            (x * sine + y * cosine) * scale,
        )
        for x, y in definition.terminals
    )
    if not points:
        return {}
    if len(points) == 1:
        x, y = points[0]
        if abs(y) >= abs(x):
            return {"down" if y >= 0.0 else "up": (x, y)}
        return {"right" if x >= 0.0 else "left": (x, y)}
    ports: dict[str, tuple[float, float]] = {}
    for x, y in points:
        if abs(y) >= abs(x):
            direction = "down" if y >= 0.0 else "up"
            distance = abs(y)
        else:
            direction = "right" if x >= 0.0 else "left"
            distance = abs(x)
        current = ports.get(direction)
        if current is None or distance > max(abs(current[0]), abs(current[1])):
            ports[direction] = (x, y)
    return ports


def _glyph_visual_ports_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
    *,
    glyph_rotation: float | None = None,
) -> Mapping[str, tuple[float, float]]:
    standard_ports = _standard_visual_ports_for_node(
        node, device_profile,
        glyph_rotation=glyph_rotation,
    )
    if standard_ports:
        return standard_ports
    value = _profile_value(
        device_profile,
        node,
        ("visual_ports", "ports", "port_points", "port_offsets"),
        ("visual_ports_for", "ports_for", "port_points_for", "port_offsets_for"),
        resolve_mapping=False,
    )
    if value is _MISSING:
        value = node.attributes.get("visual_ports", node.attributes.get("ports", _MISSING))
    if not isinstance(value, Mapping):
        axis = _terminal_axis_for_node(node, device_profile)
        width = _glyph_width_for_node(node, device_profile)
        height = _glyph_height_for_node(node, device_profile)
        distance = max(1.0, min(width, height) / 2.0)
        if axis == "vertical":
            value = {"up": (0.0, -distance), "down": (0.0, distance)}
        elif axis == "omni":
            value = {
                "right": (distance, 0.0),
                "down": (0.0, distance),
                "left": (-distance, 0.0),
                "up": (0.0, -distance),
            }
        else:
            value = {"left": (-distance, 0.0), "right": (distance, 0.0)}
    return {
        str(key).strip().casefold(): _geometry_point(point)
        for key, point in value.items()
        if str(key).strip()
    }


def _glyph_port_axis_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> str:
    value = _profile_value(
        device_profile,
        node,
        ("port_axis", "terminal_axis", "axis"),
        ("port_axis_for", "terminal_axis_for", "axis_for"),
        resolve_mapping=False,
    )
    if value is _MISSING or value is None:
        value = _terminal_axis_for_node(node, device_profile)
    axis = str(value).strip().casefold()
    return axis if axis in {"horizontal", "vertical", "omni"} else "horizontal"


def _glyph_key_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> str:
    value = _profile_value(
        device_profile,
        node,
        ("glyph_key", "key", "symbol_key"),
        ("glyph_key_for", "key_for", "symbol_key_for"),
        resolve_mapping=False,
    )
    if value is _MISSING or value is None:
        return str(node.symbol_key)
    return str(value)


def _glyph_anchor_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> tuple[float, float]:
    value = _profile_value(
        device_profile,
        node,
        ("anchor", "anchor_point", "glyph_anchor"),
        ("anchor_for", "anchor_point_for", "glyph_anchor_for"),
        resolve_mapping=False,
    )
    if value is _MISSING:
        value = node.attributes.get("anchor", node.attributes.get("anchor_point", _MISSING))
    return _geometry_point(value)


def _glyph_rotation_for_node(
    node: DiagramNode,
    device_profile: object | None = None,
) -> float:
    value = _profile_value(
        device_profile,
        node,
        ("rotation", "rotation_degrees", "orientation_angle"),
        ("rotation_for", "rotation_degrees_for", "orientation_angle_for"),
        resolve_mapping=False,
    )
    if value is not _MISSING and value is not None:
        try:
            angle = float(value)
            if isfinite(angle):
                return angle
        except (TypeError, ValueError):
            pass
    return 90.0 if _terminal_axis_for_node(node, device_profile) == "vertical" else 0.0


def _contextual_glyph_rotation_for_node(
    node: DiagramNode,
    positions: Mapping[str, Point],
    neighbours: Mapping[str, tuple[str, ...]],
    device_profile: object | None = None,
    *,
    station_geometry: _StationTemplateNodeGeometry | None = None,
    contextual_feeder_orientation: bool = False,
) -> float:
    """Resolve a deterministic glyph angle from the local drawing context.

    Station members retain the station-template convention.  Roomless feeder
    atoms instead choose the orthogonal standard-symbol orientation that best
    aligns their electrical ports with already placed neighbours.  The rule is
    therefore driven by terminal geometry and layout, never feeder or device
    identifiers.
    """

    base_rotation = _glyph_rotation_for_node(node, device_profile)
    attributes = node.attributes if isinstance(node.attributes, Mapping) else {}
    symbol_keys = {
        str(node.symbol_key),
        str(attributes.get("equipment_type_code") or ""),
    }
    node_neighbours = neighbours.get(node.node_id, ())
    visual_room_id = str(
        attributes.get("visual_room_id") or attributes.get("room_id") or ""
    )
    is_station_member = bool(visual_room_id) or station_geometry is not None
    if (
        contextual_feeder_orientation
        and not is_station_member
        and node.kind == "equipment"
    ):
        center = positions.get(node.node_id)
        terminal_points = resolve_symbol(node).definition.terminals
        neighbour_points = tuple(
            (neighbour_id, positions[neighbour_id])
            for neighbour_id in node_neighbours
            if neighbour_id in positions
            and positions[neighbour_id] != center
        )
        if (
            center is not None
            and terminal_points
            and len(terminal_points) <= 4
            and resolve_symbol(node).definition.terminal_axis != "omni"
            and 1 <= len(neighbour_points) <= len(terminal_points)
        ):
            ranked: list[tuple[tuple[object, ...], float]] = []
            for angle_index, angle in enumerate((0.0, 90.0, 180.0, 270.0)):
                ports = tuple(
                    sorted(
                        _standard_visual_ports_for_node(
                            node,
                            device_profile,
                            glyph_rotation=angle,
                        ).items()
                    )
                )
                if len(ports) < len(neighbour_points):
                    continue
                for assignment in permutations(ports, len(neighbour_points)):
                    direction_mismatches = 0
                    route_length = 0.0
                    for (_, neighbour), (port_name, offset) in zip(
                        neighbour_points,
                        assignment,
                    ):
                        delta_x = neighbour.x - center.x
                        delta_y = neighbour.y - center.y
                        if abs(delta_x) >= abs(delta_y):
                            desired_port = "right" if delta_x >= 0.0 else "left"
                        else:
                            desired_port = "down" if delta_y >= 0.0 else "up"
                        if port_name != desired_port:
                            direction_mismatches += 1
                        route_length += abs(center.x + offset[0] - neighbour.x)
                        route_length += abs(center.y + offset[1] - neighbour.y)
                    ranked.append(
                        (
                            (
                                direction_mismatches,
                                route_length,
                                angle_index,
                                tuple(port_name for port_name, _ in assignment),
                            ),
                            angle,
                        )
                    )
            if ranked:
                return min(ranked, key=lambda item: item[0])[1]

    if (
        not symbol_keys.intersection(_ONE_TERMINAL_GROUNDING_SYMBOL_KEYS)
        or len(node_neighbours) != 1
    ):
        return base_rotation

    terminal_points = resolve_symbol(node).definition.terminals
    if len(terminal_points) != 1:
        return base_rotation
    terminal_x, terminal_y = terminal_points[0]
    if abs(terminal_x) <= 1e-9 and abs(terminal_y) <= 1e-9:
        return base_rotation

    center = positions.get(node.node_id)
    parent = (
        station_geometry.attachment_anchor
        if station_geometry is not None
        and station_geometry.attachment_role
        in {"bay_internal_shunt", "bus_attached_shunt"}
        and station_geometry.attachment_anchor is not None
        else positions.get(node_neighbours[0])
    )
    if center is None or parent is None:
        return base_rotation
    delta_x = parent.x - center.x
    delta_y = parent.y - center.y
    if abs(delta_x) <= 1e-9 and abs(delta_y) <= 1e-9:
        return base_rotation
    if abs(delta_x) >= abs(delta_y):
        desired_x, desired_y = (1.0 if delta_x >= 0.0 else -1.0), 0.0
    else:
        desired_x, desired_y = 0.0, (1.0 if delta_y >= 0.0 else -1.0)
    angle = (
        degrees(atan2(desired_y, desired_x))
        - degrees(atan2(terminal_y, terminal_x))
    ) % 360.0
    return 0.0 if abs(angle - 360.0) <= 1e-9 else angle


def _port_axis_from_visual_ports(
    visual_ports: Mapping[str, object],
    fallback: str,
) -> str:
    """Derive the rendered terminal axis after contextual glyph rotation."""

    horizontal_names = {
        "left", "right", "west", "east", "in", "out", "source", "target"
    }
    vertical_names = {"up", "down", "top", "bottom", "north", "south"}
    directions = {str(direction).casefold() for direction in visual_ports}
    if directions and directions <= horizontal_names:
        return "horizontal"
    if directions and directions <= vertical_names:
        return "vertical"
    if directions & horizontal_names and directions & vertical_names:
        return "omni"
    return fallback


def resolve_glyph_routing_geometry(
    nodes: tuple[DiagramNode, ...],
    edges: tuple[DiagramEdge, ...],
    layout: LayoutResult,
    device_profile: object | None,
    *,
    routing_algorithm: str,
    station_node_geometry: Mapping[
        str, _StationTemplateNodeGeometry
    ] | None = None,
) -> GlyphRoutingGeometry:
    """Resolve one final glyph-orientation contract before route selection.

    Component packing may translate a whole connected component after this
    calculation, but it cannot change relative neighbour directions.  The
    returned local port offsets therefore remain valid for both the reserved
    feeder route plan and final SVG rendering.
    """

    if device_profile is None:
        return GlyphRoutingGeometry({}, {}, {})
    geometry = station_node_geometry
    if geometry is None:
        geometry = (
            _station_template_node_geometry(layout.room_local_layouts)
            if routing_algorithm in {"station_template", "feeder_skeleton"}
            else {}
        )
    neighbours_by_node: dict[str, set[str]] = {
        node.node_id: set() for node in nodes
    }
    for edge in edges:
        neighbours_by_node.setdefault(edge.source, set()).add(edge.target)
        neighbours_by_node.setdefault(edge.target, set()).add(edge.source)
    stable_neighbours = {
        node_id: tuple(sorted(values))
        for node_id, values in neighbours_by_node.items()
    }
    rotations: dict[str, float] = {}
    visual_ports: dict[str, Mapping[str, tuple[float, float]]] = {}
    port_axes: dict[str, str] = {}
    for node in nodes:
        rotation = _contextual_glyph_rotation_for_node(
            node,
            layout.positions,
            stable_neighbours,
            device_profile,
            station_geometry=geometry.get(node.node_id),
            contextual_feeder_orientation=(routing_algorithm == "feeder_skeleton"),
        )
        ports = _glyph_visual_ports_for_node(
            node,
            device_profile,
            glyph_rotation=rotation,
        )
        base_port_axis = _glyph_port_axis_for_node(node, device_profile)
        rotations[node.node_id] = rotation
        visual_ports[node.node_id] = ports
        port_axes[node.node_id] = _port_axis_from_visual_ports(
            ports,
            base_port_axis,
        )
    return GlyphRoutingGeometry(rotations, visual_ports, port_axes)


def _node_svg(
    node: DiagramNode,
    layout: LayoutResult,
    *,
    incident_edge_ids: tuple[str, ...],
    edge_physical_by_id: Mapping[str, bool],
    edge_semantics_by_id: Mapping[str, str],
    device_profile: object | None = None,
    hover_title: str | None = None,
    station_geometry: _StationTemplateNodeGeometry | None = None,
    glyph_rotation_override: float | None = None,
    glyph_ports_override: Mapping[str, tuple[float, float]] | None = None,
    port_axis_override: str | None = None,
    glyph_visible: bool = True,
) -> str:
    point = layout.positions[node.node_id]
    symbol_resolution = resolve_symbol(node)
    definition = symbol_resolution.definition
    symbol_id = definition.symbol_id
    if definition.normative:
        symbol_source = "standard_svg_library"
    elif definition.family in {"FeederPort", "TieSwitch", "TraceStation"}:
        symbol_source = "project_structural_symbol"
    else:
        symbol_source = "symbol_library_diagnostic"
    parameterized_rule_id = ""
    if node.symbol_key == "1702":
        parameterized_rule_id = parameterized_symbol_rule("ac_line_segment").rule_id
    elif node.symbol_key == "1710":
        parameterized_rule_id = parameterized_symbol_rule("busbar").rule_id
    operating_state = str(node.attributes.get("operating_state") or "")
    if node.symbol_key in STATEFUL_SYMBOL_KEYS:
        glyph_variant = definition.state
        terminal_continuity = "connected" if definition.state == "closed" else "disconnected"
    else:
        glyph_variant = definition.variant
        terminal_continuity = "not_applicable"
    port_axis = (
        _glyph_port_axis_for_node(node, device_profile)
        if port_axis_override is None
        else port_axis_override
    )
    # ``data-terminal-axis`` describes the terminals as rendered, not the
    # symbol's unrotated canonical definition.  Keep it in lockstep with the
    # final visual ports selected by contextual feeder orientation.
    terminal_axis = (
        _terminal_axis_for_node(node, device_profile)
        if port_axis_override is None
        else port_axis
    )
    footprint_class = _footprint_class_for_node(node, device_profile)
    glyph_width = _glyph_width_for_node(node, device_profile)
    glyph_height = _glyph_height_for_node(node, device_profile)
    glyph_size_level = _glyph_size_level_for_node(node, device_profile)
    glyph_anchor = _glyph_anchor_for_node(node, device_profile)
    glyph_rotation = (
        _glyph_rotation_for_node(node, device_profile)
        if glyph_rotation_override is None
        else glyph_rotation_override
    )
    glyph_envelope = _rotated_glyph_envelope_for_node(
        node,
        device_profile,
        glyph_rotation,
    )
    glyph_ports = (
        _glyph_visual_ports_for_node(
            node,
            device_profile,
            glyph_rotation=glyph_rotation,
        )
        if glyph_ports_override is None
        else glyph_ports_override
    )
    glyph_key = _glyph_key_for_node(node, device_profile)
    visual_room_id = str(node.attributes.get("visual_room_id") or "")
    visual_room_source = str(node.attributes.get("visual_room_source") or "")
    rotation_attribute = (
        f' transform="rotate({glyph_rotation:g})"'
        if abs(glyph_rotation) > 1e-9
        else ""
    )
    model_voltage_class = ' class="model-voltage-style lkv10"' if station_geometry is not None else ""
    # Raw IDs remain human/audit-readable attributes.  DOM IDs use hashes so
    # negative IDs and punctuation can never produce invalid or colliding IDs.
    node_classes = _node_classes(node, footprint_class=footprint_class)
    trace_role = str(node.attributes.get("trace_role") or "")
    trace_ring_role = (
        "target"
        if trace_role == "target"
        else "source"
        if trace_role == "source_bus"
        else "backup-source"
        if trace_role == "backup_source_bus"
        else ""
    )
    station_role = ""
    station_bus_id = ""
    station_bay_id = ""
    station_bay_x = ""
    attachment_role = ""
    attachment_edge_id = ""
    attachment_anchor = ""
    if station_geometry is not None:
        station_role = "bus-member" if station_geometry.bay_id is None else "bay-member"
        station_bus_id = station_geometry.bus_id
        station_bay_id = station_geometry.bay_id or ""
        station_bay_x = (
            f"{station_geometry.bay_x:.2f}"
            if station_geometry.bay_x is not None
            else ""
        )
        attachment_role = station_geometry.attachment_role
        attachment_edge_id = station_geometry.attachment_edge_id
        attachment_anchor = (
            f"{station_geometry.attachment_anchor.x:.2f},"
            f"{station_geometry.attachment_anchor.y:.2f}"
            if station_geometry.attachment_anchor is not None
            else ""
        )
        node_classes = f"{node_classes} station-role-{station_role}"
    footprint_attribute = (
        f' data-footprint-class="{_attr(footprint_class)}"'
        if footprint_class
        else ""
    )
    # The bus proxy is a horizontal line in a square viewBox. Fitting that
    # square into a short bus envelope would shrink the line to its height.
    use_height = glyph_width if symbol_id == "std-busbar-proxy" else glyph_height
    glyph_markup = (
        f'<use{model_voltage_class} href="#{_attr(symbol_id)}" '
        f'x="{-glyph_width / 2.0:.2f}" y="{-use_height / 2.0:.2f}" '
        f'width="{glyph_width:.2f}" height="{use_height:.2f}" '
        f'preserveAspectRatio="xMidYMid meet"{rotation_attribute}/>'
        if glyph_visible
        else ""
    )
    trace_switch_style = node.attributes.get("trace_switch_style")
    if trace_switch_style and glyph_visible and len(glyph_ports) >= 2:
        from .relation_switch_style import horizontal_relation_switch_markup

        # Preserve the trace router's terminal coordinates when reusing the
        # tie_relation/station_total glyph, including asymmetric ground-switch envelopes.
        port_xs = [port[0] for port in glyph_ports.values()]
        left, right = min(port_xs), max(port_xs)
        if right > left:
            glyph_markup = (
                f'<g class="trace-state-glyph" data-state-label="{_attr(trace_switch_style["label"])}" '
                f'transform="translate({(left + right) / 2:g} 0)">'
                + horizontal_relation_switch_markup(
                    node.symbol_key, trace_switch_style["color"], trace_switch_style["state"], right - left,
                ) + '</g>'
            )
    return (
        f'<g id="{_dom_id("node", node.node_id)}" class="{node_classes}" '
        f'transform="translate({point.x:.2f} {point.y:.2f})" '
        f'data-raw-id="{_attr(node.raw_id)}" '
        f'data-node-key="{_attr(node.node_id)}" '
        f'data-kind="{_attr(node.kind)}" data-scope="{_attr(node.scope)}" '
        f'data-visual-room-id="{_attr(visual_room_id)}" '
        f'data-visual-room-source="{_attr(visual_room_source)}" '
        f'data-station-role="{_attr(station_role)}" '
        f'data-station-bus-id="{_attr(station_bus_id)}" '
        f'data-station-bay-id="{_attr(station_bay_id)}" '
        f'data-station-bay-x="{_attr(station_bay_x)}" '
        f'data-attachment-role="{_attr(attachment_role)}" '
        f'data-attachment-edge-id="{_attr(attachment_edge_id)}" '
        f'data-attachment-anchor="{_attr(attachment_anchor)}" '
        f'data-symbol-source="{symbol_source}" '
        f'data-symbol-rule="{parameterized_rule_id}" '
        f'data-terminal-axis="{terminal_axis}" '
        f'data-port-axis="{_attr(port_axis)}" '
        f'data-glyph-width="{glyph_width:.2f}" '
        f'data-glyph-height="{glyph_height:.2f}" '
        f'data-glyph-key="{_attr(glyph_key)}" '
        f'data-glyph-visible="{str(glyph_visible).lower()}" '
        f'data-glyph-variant="{_attr(glyph_variant)}" '
        f'data-terminal-continuity="{_attr(terminal_continuity)}" '
        f'data-rendered-symbol-id="{_attr(symbol_id)}" '
        f'data-operating-state="{_attr(operating_state)}" '
        f'data-trace-role="{_attr(trace_role)}" '
        f'data-glyph-envelope="{_attr(",".join(f"{item:.2f}" for item in glyph_envelope))}" '
        f'data-glyph-anchor="{_attr(f"{glyph_anchor[0]:.2f},{glyph_anchor[1]:.2f}")}" '
        f'data-glyph-rotation="{glyph_rotation:g}"'
        + (
            f' data-glyph-size-level="{_attr(glyph_size_level)}"'
            if glyph_size_level
            else ""
        )
        + (
            f' data-visual-ports="{_attr(stable_json_dumps({key: list(value) for key, value in sorted(glyph_ports.items())}, indent=0))}"'
            if device_profile is not None
            else ""
        )
        + f'{footprint_attribute}>'
        f"<title>{_text(hover_title or f'{node.label} [{node.raw_id}]')}</title>"
        f"{glyph_markup}"
        + (
            f'<circle class="trace-role-ring trace-role-{trace_ring_role}" '
            f'r="24" fill="none" pointer-events="none"/>'
            if trace_ring_role
            else ""
        )
        + ("" if trace_switch_style else _state_overlay(node))
        + f"{_node_metadata_svg(node, incident_edge_ids, edge_physical_by_id, edge_semantics_by_id)}"
        + "</g>"
    )


def _label_svg(node: DiagramNode, placement: _LabelPlacement) -> str:
    label_value = str(node.attributes.get("display_label") or node.label)
    display = label_value if len(label_value) <= 32 else f"{label_value[:29]}..."
    box = ",".join(f"{value:.2f}" for value in placement.box)
    compact_overlap_accepted = (
        placement.strategy == "recorded_overlap_fallback"
        and bool(
            placement.node_overlap_count
            or placement.label_overlap_count
        )
    )
    return (
        f'<text id="{_dom_id("label", node.node_id)}" class="node-label" '
        f'x="{placement.x:.2f}" y="{placement.y:.2f}" '
        f'text-anchor="{placement.anchor}" style="font-size:{placement.font_size:.2f}px" '
        f'data-label-font-size="{placement.font_size:.2f}" data-label-box="{box}" '
        f'data-room-overflows="{placement.room_overflow_count}" '
        f'data-line-overlaps="{placement.line_overlap_count}" '
        f'data-node-overlaps="{placement.node_overlap_count}" '
        f'data-label-overlaps="{placement.label_overlap_count}" '
        f'data-owner-ambiguities="{placement.owner_ambiguity_count}" '
        f'data-detached="{placement.detached_count}" '
        f'data-label-strategy="{_attr(placement.strategy)}" '
        f'data-label-fallback="{str(placement.strategy == "recorded_overlap_fallback").lower()}" '
        f'data-compact-overlap-accepted="{str(compact_overlap_accepted).lower()}" '
        f'data-raw-id="{_attr(node.raw_id)}">{_text(display)}</text>'
    )


def _uses_persistent_label(node: DiagramNode) -> bool:
    """Keep dense feeder-segment identifiers available on hover, not on canvas."""

    return persistent_device_label(node) is not None


_DERIVED_EDGE_LABELS: Mapping[str, str] = {
    "display_equipment_link": "设备连接",
    "confirmed_open_tie": "常开联络",
    "administrative_membership": "台账归属",
    "same_feeder_side_projection": "同馈线侧投影",
    "tie_candidate_summary": "联络候选汇总",
}


def _legend_svg(edges: tuple[DiagramEdge, ...]) -> str:
    """Render a compact in-diagram legend for non-physical edge kinds."""

    derived_kinds = sorted(
        {edge.kind for edge in edges if not edge.physical}
    )
    has_physical = any(edge.physical for edge in edges)
    entries: list[tuple[str, str]] = []
    if has_physical:
        entries.append(("edge edge-physical", "物理连接"))
    for kind in derived_kinds:
        entries.append(
            (
                f"edge edge-derived edge-{_css_token(kind)}",
                _DERIVED_EDGE_LABELS.get(kind, kind),
            )
        )
    if not entries:
        return ""
    rows = []
    for index, (classes, label) in enumerate(entries):
        y = 28 + index * 20
        rows.append(
            f'<g class="legend-row" transform="translate(24 {y})">'
            f'<g class="{classes}"><path d="M0 0L40 0"/></g>'
            f'<text class="legend-label" x="50" y="4">{_text(label)}</text>'
            f"</g>"
        )
    return (
        f'<g id="legend" data-count="{len(entries)}">\n    '
        + "\n    ".join(rows)
        + "\n  </g>"
    )


def _room_geometries(
    nodes: tuple[DiagramNode, ...],
    layout: LayoutResult,
    room_labels: Mapping[str, object],
) -> tuple[_RoomGeometry, ...]:
    """Collect room rectangles before placing their labels."""

    rooms: dict[str, list[object]] = {}
    for node in nodes:
        room_id = node.attributes.get("visual_room_id") or node.attributes.get("room_id")
        if not room_id:
            continue
        point = layout.positions.get(node.node_id)
        if point is None:
            continue
        rooms.setdefault(str(room_id), []).append(point)

    result: list[_RoomGeometry] = []
    for room_id, points in sorted(rooms.items()):
        # The room frame must contain the complete symbol and its directional
        # terminal stub.  The visibility router may use a 24 px exit after an
        # 18 px symbol anchor, so 72 px leaves a deterministic safety band.
        min_x = min(point.x for point in points) - 72.0
        min_y = min(point.y for point in points) - 72.0
        max_x = max(point.x for point in points) + 72.0
        max_y = max(point.y for point in points) + 72.0
        label = room_labels.get(room_id)
        name = getattr(label, "name", None) if label is not None else None
        if isinstance(label, str):
            name = label
        result.append(
            _RoomGeometry(
                room_id=room_id,
                name=str(name or room_id),
                box=(min_x, min_y, max_x, max_y),
            )
        )
    return tuple(result)


def _place_room_labels(
    rooms: tuple[_RoomGeometry, ...],
    edge_routes: Mapping[str, tuple[Point, ...]],
    *,
    font_size: float = _NODE_LABEL_FONT_SIZE,
) -> dict[str, _LabelPlacement]:
    segments = tuple(
        segment
        for route in edge_routes.values()
        for segment in _route_segments(route)
    )
    placements: dict[str, _LabelPlacement] = {}
    occupied: list[tuple[float, float, float, float]] = []
    for room in sorted(rooms, key=lambda item: (-len(item.name), item.room_id)):
        min_x, min_y, max_x, max_y = room.box
        width = _estimated_text_width(room.name, font_size=font_size)
        horizontal_slots = (
            ((min_x + max_x) / 2.0, "middle"),
            (min_x + (max_x - min_x) * 0.25, "middle"),
            (min_x + (max_x - min_x) * 0.75, "middle"),
            (min_x + 8.0, "start"),
            (max_x - 8.0, "end"),
        )
        gap = 4.0
        lane_step = max(19.0, 1.3 * font_size + gap)
        vertical_slots = tuple(
            y
            for lane in range(9)
            for y in (min_y - max(8.0, 0.3 * font_size + gap) - lane * lane_step,
                      max_y + font_size + gap + lane * lane_step)
        )
        candidates = tuple(
            (x, y, anchor, preference)
            for preference, (y, (x, anchor)) in enumerate(
                (y, slot)
                for y in vertical_slots
                for slot in horizontal_slots
            )
        )
        ranked: list[tuple[tuple[int, ...], _LabelPlacement]] = []
        for x, y, anchor, preference in candidates:
            box = _text_box(x, y, width, anchor, font_size=font_size)
            line_hits = sum(
                _label_box_intersects_segment(box, start, end)
                for start, end in segments
            )
            label_hits = sum(
                _boxes_overlap(box, other, padding=4.0) for other in occupied
            )
            ranked.append(
                (
                    (sum(_boxes_overlap(box, other.box, padding=gap) for other in rooms),
                     line_hits, label_hits, preference),
                    _LabelPlacement(
                        x=x,
                        y=y,
                        anchor=anchor,
                        box=box,
                        line_overlap_count=line_hits,
                        label_overlap_count=label_hits,
                    ),
                )
            )
        placement = min(ranked, key=lambda item: item[0])[1]
        placements[room.room_id] = placement
        occupied.append(placement.box)
    return placements


def _room_containers_svg(
    rooms: tuple[_RoomGeometry, ...],
    label_placements: Mapping[str, _LabelPlacement],
) -> str:
    """Render room borders and labels outside their internal wiring area."""

    rows: list[str] = []
    boundary_rule = parameterized_symbol_rule("room_boundary")
    for room in sorted(rooms, key=lambda item: item.room_id):
        min_x, min_y, max_x, max_y = room.box
        placement = label_placements[room.room_id]
        label_box = ",".join(f"{value:.2f}" for value in placement.box)
        rows.append(
            f'<g class="room-container" data-room-id="{_attr(room.room_id)}" '
            f'data-symbol-rule="{boundary_rule.rule_id}">'
            f'<rect x="{min_x:.2f}" y="{min_y:.2f}" '
            f'width="{max_x - min_x:.2f}" height="{max_y - min_y:.2f}"/>'
            f'<text class="room-label" data-room-id="{_attr(room.room_id)}" x="{placement.x:.2f}" '
            f'y="{placement.y:.2f}" text-anchor="{placement.anchor}" '
            f'data-label-box="{label_box}" '
            f'data-line-overlaps="{placement.line_overlap_count}">'
            f'{_text(room.name)}</text>'
            f"</g>"
        )
    if not rows:
        return ""
    return f'<g id="room-containers" data-count="{len(rows)}">\n    ' + "\n    ".join(rows) + "\n  </g>"


def _station_bus_rails_svg(rails: tuple[_StationBusRail, ...]) -> str:
    rows = []
    busbar_rule = parameterized_symbol_rule("busbar")
    for rail in rails:
        rows.append(
            f'<line class="station-bus-rail" data-symbol-rule="{busbar_rule.rule_id}" '
            f'x1="{rail.start.x:.2f}" y1="{rail.start.y:.2f}" '
            f'x2="{rail.end.x:.2f}" y2="{rail.end.y:.2f}" '
            f'data-room-id="{_attr(rail.room_id)}" '
            f'data-bus-id="{_attr(rail.bus_id)}" '
            f'data-bay-count="{rail.bay_count}" '
            f'data-bay-pitch="{rail.pitch:.2f}"/>'
        )
    if not rows:
        return ""
    return f'<g id="station-bus-rails" data-count="{len(rows)}">\n    ' + "\n    ".join(rows) + "\n  </g>"


def _station_boundary_previews_svg(
    previews: tuple[_StationBoundaryPortPreview, ...],
) -> str:
    rows: list[str] = []
    preview_dasharray = " ".join(
        f"{value:g}" for value in STATION_BOUNDARY_PREVIEW_DASHARRAY
    )
    dash_period = sum(STATION_BOUNDARY_PREVIEW_DASHARRAY)
    visible_frame_phase = STATION_BOUNDARY_PREVIEW_DASHARRAY[0] / 2.0
    marker_definition = resolve_symbol_key("line_end").definition
    marker_symbol_id = marker_definition.symbol_id
    marker_width = marker_definition.width
    marker_height = marker_definition.height
    connection_rule = parameterized_symbol_rule("connection_line")

    def _route_data(candidates: tuple[Point, ...]) -> str:
        route = tuple(
            point
            for index, point in enumerate(candidates)
            if index == 0 or point != candidates[index - 1]
        )
        return " ".join(
            f"{'M' if index == 0 else 'L'} {point.x:.2f} {point.y:.2f}"
            for index, point in enumerate(route)
        )

    for preview in previews:
        marker = preview.marker_point
        if preview.preview_kind == "direct_bus_continuation":
            rows.append(
                f'<g class="station-boundary-preview" '
                f'data-room-id="{_attr(preview.room_id)}" '
                f'data-side="{preview.side}" '
                f'data-preview-kind="direct_bus_continuation" '
                f'data-port-ids-json="{_attr(stable_json_dumps(list(preview.port_ids), indent=0))}">'
                f"</g>"
            )
            continue
        if preview.side in {"top", "bottom"}:
            outgoing_candidates = (
                marker,
                preview.frame_point,
                preview.outer_point,
            )
        else:
            outgoing_candidates = (
                marker,
                preview.frame_point,
                preview.outer_point,
            )

        incoming_rows = []
        for incoming_route in preview.incoming_routes:
            inner = incoming_route.inner_point
            if preview.side in {"top", "bottom"}:
                incoming_candidates = (inner, Point(marker.x, inner.y), marker)
            else:
                incoming_candidates = (inner, Point(inner.x, marker.y), marker)
            incoming_rows.append(
                f'<path class="station-boundary-preview-incoming" '
                f'data-port-ids-json="{_attr(stable_json_dumps(list(incoming_route.port_ids), indent=0))}" '
                f'data-symbol-rule="{connection_rule.rule_id}" '
                f'd="{_route_data(incoming_candidates)}"/>'
            )
        outgoing_route_data = _route_data(outgoing_candidates)
        distance_to_frame = abs(marker.x - preview.frame_point.x) + abs(
            marker.y - preview.frame_point.y
        )
        preview_dashoffset = (
            0.0
            if dash_period <= 0.0
            else (visible_frame_phase - distance_to_frame) % dash_period
        )
        rotation = {"right": 0.0, "bottom": 90.0, "left": 180.0, "top": -90.0}.get(
            preview.side,
            0.0,
        )
        rows.append(
            f'<g class="station-boundary-preview" '
            f'data-room-id="{_attr(preview.room_id)}" '
            f'data-side="{preview.side}" '
            f'data-preview-kind="line_end" '
            f'data-marker-x="{marker.x:.2f}" data-marker-y="{marker.y:.2f}" '
            f'data-port-ids-json="{_attr(stable_json_dumps(list(preview.port_ids), indent=0))}">'
            f'{"".join(incoming_rows)}'
            f'<path class="station-boundary-preview-line station-boundary-preview-outgoing" '
            f'data-symbol-rule="{connection_rule.rule_id}" '
            f'stroke-dasharray="{preview_dasharray}" '
            f'stroke-dashoffset="{preview_dashoffset:g}" '
            f'd="{outgoing_route_data}"/>'
            f'<use class="station-boundary-preview-marker" '
            f'href="#{_attr(marker_symbol_id)}" '
            f'x="{-marker_width / 2.0:g}" y="{-marker_height / 2.0:g}" '
            f'width="{marker_width:g}" height="{marker_height:g}" '
            f'transform="translate({marker.x:.2f} {marker.y:.2f}) rotate({rotation:g})"/>'
            f"</g>"
        )
    if not rows:
        return ""
    return f'<g id="station-boundary-previews" data-count="{len(rows)}">\n    ' + "\n    ".join(rows) + "\n  </g>"


def render_svg(
    spec: DiagramSpec,
    layout: LayoutResult,
    *,
    display_graph: DisplayGraph | None = None,
    display_layout: LayoutResult | None = None,
    routing_algorithm: str = "basic_orthogonal",
    drawing_rules: object | None = None,
    room_route_plan: object | None = None,
    external_route_plan: object | None = None,
    glyph_routing_geometry: GlyphRoutingGeometry | None = None,
    semantic_topology: IncidenceTopology | None = None,
    semantic_snapshot: OperatingSnapshot | None = None,
) -> str:
    """Render a deterministic SVG that opens directly in modern browsers."""

    resolved_rules = _resolve_drawing_rules(drawing_rules)
    render_nodes = spec.nodes if display_graph is None else display_graph.nodes
    source_render_edges = spec.edges if display_graph is None else display_graph.edges
    render_edges = tuple() if routing_algorithm == "disabled" else source_render_edges
    render_layout = layout if display_layout is None else display_layout

    diagnostic_rows = min(8, len(spec.diagnostics))
    diagnostic_height = 46.0 + diagnostic_rows * 21.0
    canvas_height = render_layout.height + diagnostic_height
    # Layout coordinates reserve node spacing, while labels begin 22 px to
    # the right of a node and may be much wider than the final margin.  Keep a
    # fixed gutter so rightmost Chinese names are never clipped by the viewBox.
    canvas_width = max(
        render_layout.width + resolved_rules.right_label_gutter,
        900.0,
    )
    branch_group_edges = {
        connectivity_key: edge_ids
        for connectivity_key, edge_ids in _branch_group_edges(render_edges).items()
        if connectivity_key in render_layout.positions
    }
    metadata_payload = {
            "schema_version": spec.schema_version,
            "kind": spec.kind,
            "id": spec.diagram_id,
            "dataset_fingerprint": spec.dataset_fingerprint,
            "public_api_version": spec.public_api_version,
            "context_version": spec.context_version,
            "schema_contract_version": spec.schema_contract_version,
            "layout_kind": render_layout.kind,
            "coordinate_semantics": "non_geographical",
            "node_count": len(spec.nodes),
            "edge_count": len(spec.edges),
            "display_node_count": len(render_nodes),
            "display_edge_count": len(render_edges),
            "source_display_edge_count": spec.metadata.get(
                "source_display_edge_count", len(source_render_edges)
            ),
            "rendered_edge_count": spec.metadata.get(
                "rendered_edge_count", len(render_edges)
            ),
            "omitted_edge_count": spec.metadata.get(
                "omitted_edge_count",
                len(source_render_edges) - len(render_edges),
            ),
            "omitted_edge_ids": spec.metadata.get(
                "omitted_edge_ids",
                tuple(
                    edge.edge_id
                    for edge in source_render_edges
                    if routing_algorithm == "disabled"
                ),
            ),
            "display_projection": display_graph is not None,
            "display_projection_kind": (
                display_graph.projection_kind if display_graph is not None else None
            ),
            "display_graph_metadata": (
                display_graph.metadata if display_graph is not None else {}
            ),
            "routing_algorithm": routing_algorithm,
            "route_status": spec.metadata.get(
                "route_status",
                (
                    "incomplete"
                    if routing_algorithm == "disabled"
                    else (
                        "partial_station_local"
                        if routing_algorithm == "station_template"
                        else "complete"
                    )
                ),
            ),
            "route_attempted": spec.metadata.get(
                "route_attempted", routing_algorithm != "disabled"
            ),
            "render_completeness": spec.metadata.get(
                "render_completeness",
                (
                    "partial"
                    if routing_algorithm in {"disabled", "station_template"}
                    else "complete"
                ),
            ),
            "branch_group_count": len(branch_group_edges),
            "diagnostic_count": len(spec.diagnostics),
            "metadata": spec.metadata,
            **(
                {
                    "drawing_rules": {
                        "line_routing": resolved_rules.line_routing_profile,
                    }
                }
                if drawing_rules is not None
                else {}
            ),
        }

    station_node_geometry = (
        _station_template_node_geometry(render_layout.room_local_layouts)
        if routing_algorithm in {"station_template", "feeder_skeleton"}
        else {}
    )
    glyph_geometry = glyph_routing_geometry
    if glyph_geometry is None:
        glyph_geometry = resolve_glyph_routing_geometry(
            render_nodes,
            render_edges,
            render_layout,
            resolved_rules.device_glyph_profile,
            routing_algorithm=routing_algorithm,
            station_node_geometry=station_node_geometry,
        )
    glyph_rotations = dict(glyph_geometry.rotations)
    visual_ports = dict(glyph_geometry.visual_ports)
    port_axes = dict(glyph_geometry.port_axes)

    route_kwargs = {
        "avoid_shared_trunks": display_layout is not None,
        "branch_group_edges": branch_group_edges,
        "terminal_axes": {
            node.node_id: port_axes.get(
                node.node_id,
                _terminal_axis_for_node(
                    node,
                    resolved_rules.device_glyph_profile,
                ),
            )
            for node in render_nodes
        },
        "terminal_anchor_distances": {
            node.node_id: _terminal_anchor_distance_for_node(
                node,
                resolved_rules.device_glyph_profile,
            )
            for node in render_nodes
        },
    }
    if resolved_rules.device_glyph_profile is not None:
        route_kwargs.update(
            {
                "visual_ports": visual_ports,
                "port_axes": port_axes,
                "terminal_anchor_offsets": {
                    node.node_id: _glyph_anchor_for_node(
                        node,
                        resolved_rules.device_glyph_profile,
                    )
                    for node in render_nodes
                    if any(
                        abs(value) > 1e-9
                        for value in _glyph_anchor_for_node(
                            node,
                            resolved_rules.device_glyph_profile,
                        )
                    )
                },
                "glyph_envelopes": {
                    node.node_id: _rotated_glyph_envelope_for_node(
                        node,
                        resolved_rules.device_glyph_profile,
                        glyph_rotations.get(node.node_id, 0.0),
                    )
                    for node in render_nodes
                },
                "glyph_rotations": glyph_rotations,
            }
        )
    if render_layout.room_frames:
        room_labels = spec.metadata.get("room_labels", {})
        room_geometries = tuple(
            _RoomGeometry(
                room_id=room_id,
                name=str(room_labels.get(room_id, room_id)),
                box=frame.box,
            )
            for room_id, frame in sorted(render_layout.room_frames.items())
        )
    else:
        room_geometries = _room_geometries(
            render_nodes,
            render_layout,
            spec.metadata.get("room_labels", {}),
        )
    room_boxes = {room.room_id: room.box for room in room_geometries}
    bus_geometry = render_layout.metadata.get("station_bus_geometry", {})
    station_bus_rails = (
        _station_bus_rails(
            render_layout.room_local_layouts,
            overhang_pitch_ratio=float(bus_geometry.get("overhang_pitch_ratio", resolved_rules.bus_overhang_pitch_ratio)),
            single_bay_pitch=float(bus_geometry.get("single_bay_pitch", STATION_SINGLE_BAY_PITCH)),
        )
        if routing_algorithm in {"station_template", "feeder_skeleton"}
        else ()
    )
    station_boundary_previews = (
        _station_boundary_port_previews(
            render_layout.room_frames,
            marker_inset=resolved_rules.boundary_marker_inset,
        )
        if routing_algorithm in {"station_template", "feeder_skeleton"}
        else ()
    )
    visual_rooms = {
        node.node_id: str(
            node.attributes.get("visual_room_id")
            or node.attributes.get("room_id")
            or ""
        )
        for node in render_nodes
    }
    internal_edge_bounds = {
        edge.edge_id: room_boxes[visual_rooms[edge.source]]
        for edge in render_edges
        if visual_rooms.get(edge.source)
        and visual_rooms.get(edge.source) == visual_rooms.get(edge.target)
        and visual_rooms[edge.source] in room_boxes
    }
    room_route_constraints = dict(
        getattr(room_route_plan, "by_edge_id", {})
        if room_route_plan is not None
        else {}
    )
    route_constraint_violations: list[dict[str, object]] = []
    if routing_algorithm == "disabled":
        edge_routes: dict[str, tuple[Point, ...]] = {}
    elif routing_algorithm == "station_template":
        edge_routes = _station_template_edge_routes(
            render_edges,
            render_layout.positions,
            station_node_geometry=station_node_geometry,
            edge_route_bounds=internal_edge_bounds,
            route_inset=resolved_rules.station_route_inset,
            **route_kwargs,
        )
        for edge in render_edges:
            constraint = room_route_constraints.get(edge.edge_id)
            if constraint is None:
                continue
            failures = tuple(getattr(constraint, "constraint_failures", ()))
            if failures:
                raise RoomRouteConstraintError(
                    f"edge {edge.edge_id} has unresolved room-route evidence"
                )
            violations = _route_constraint_violations(
                edge,
                edge_routes[edge.edge_id],
                constraint,
                render_layout.room_frames,
            )
            if violations:
                route_constraint_violations.extend(violations)
                raise RoomRouteConstraintError(
                    f"station template route for edge {edge.edge_id} violates "
                    f"hard room-route constraints: {violations}"
                )
    elif routing_algorithm == "feeder_skeleton":
        if external_route_plan is None or not bool(
            getattr(external_route_plan, "complete", False)
        ):
            raise RoomRouteConstraintError(
                "complete feeder rendering requires a complete reserved corridor plan"
            )
        external_constraint_routes = dict(
            getattr(external_route_plan, "point_routes", {})
        )
        external_routes = dict(
            getattr(external_route_plan, "render_point_routes", {})
        )
        if set(external_routes) != set(external_constraint_routes):
            raise RoomRouteConstraintError(
                "reserved feeder routes require matching constraint and render routes"
            )
        external_ids = set(external_routes)
        station_internal_render_edges = tuple(
            edge for edge in render_edges if edge.edge_id not in external_ids
        )
        edge_routes = _station_template_edge_routes(
            station_internal_render_edges,
            render_layout.positions,
            station_node_geometry=station_node_geometry,
            edge_route_bounds=internal_edge_bounds,
            route_inset=resolved_rules.station_route_inset,
            **route_kwargs,
        )
        edge_routes.update(external_routes)
        expected_ids = {edge.edge_id for edge in render_edges}
        if set(edge_routes) != expected_ids:
            missing = sorted(expected_ids - set(edge_routes))
            unexpected = sorted(set(edge_routes) - expected_ids)
            raise RoomRouteConstraintError(
                "reserved feeder routes do not cover the render graph: "
                f"missing={missing}, unexpected={unexpected}"
            )
        for edge in render_edges:
            constraint = room_route_constraints.get(edge.edge_id)
            if constraint is None:
                continue
            failures = tuple(getattr(constraint, "constraint_failures", ()))
            if failures:
                raise RoomRouteConstraintError(
                    f"edge {edge.edge_id} has unresolved room-route evidence"
                )
            validation_route = external_constraint_routes.get(
                edge.edge_id,
                edge_routes[edge.edge_id],
            )
            violations = _route_constraint_violations(
                edge,
                validation_route,
                constraint,
                render_layout.room_frames,
            )
            if violations:
                route_constraint_violations.extend(violations)
                raise RoomRouteConstraintError(
                    f"reserved feeder route for edge {edge.edge_id} violates "
                    f"hard room-route constraints: {violations}"
                )
    elif routing_algorithm == "basic_orthogonal":
        edge_routes = _orthogonal_edge_routes(
            render_edges,
            render_layout.positions,
            **route_kwargs,
        )
        for edge in render_edges:
            constraint = room_route_constraints.get(edge.edge_id)
            if constraint is None:
                continue
            failures = tuple(getattr(constraint, "constraint_failures", ()))
            if failures:
                raise RoomRouteConstraintError(
                    f"edge {edge.edge_id} has unresolved room-route evidence"
                )
            violations = _route_constraint_violations(
                edge,
                edge_routes[edge.edge_id],
                constraint,
                render_layout.room_frames,
            )
            if violations:
                route_constraint_violations.extend(violations)
                raise RoomRouteConstraintError(
                    f"basic orthogonal route for edge {edge.edge_id} violates hard "
                    "room-route constraints"
                )
    else:
        raise ValueError(f"unsupported routing algorithm: {routing_algorithm}")
    metadata_payload["room_route_enforcement"] = {
        "constraint_id": getattr(room_route_plan, "constraint_id", None),
        "contract_count": len(room_route_constraints),
        "violation_count": len(route_constraint_violations),
        "status": (
            "not_evaluated_routing_disabled"
            if routing_algorithm == "disabled"
            else (
                "station_internal_only_passed"
                if routing_algorithm == "station_template"
                and not route_constraint_violations
                else ("passed" if not route_constraint_violations else "failed")
            )
        ),
    }
    room_label_placements = _place_room_labels(
        room_geometries,
        edge_routes,
        font_size=resolved_rules.station_title_font_size,
    )
    label_nodes = tuple(
        node
        for node in render_nodes
        if _uses_persistent_label(node)
        and (
            node.node_id not in station_node_geometry
            or station_node_geometry[node.node_id].member_order in {None, 0}
        )
    )
    label_placements = _place_node_labels(
        label_nodes,
        render_layout,
        edge_routes,
        font_size=resolved_rules.label_font_size,
        reserved_boxes=tuple(
            placement.box for placement in room_label_placements.values()
        ),
        station_node_geometry=station_node_geometry,
        label_profile=resolved_rules.label_placement_profile,
        glyph_envelopes=route_kwargs.get("glyph_envelopes"),
        glyph_rotations=route_kwargs.get("glyph_rotations"),
        room_boxes=room_boxes,
        obstacle_nodes=render_nodes,
    )
    strategy_counts: dict[str, int] = {}
    for placement in label_placements.values():
        strategy_counts[placement.strategy] = strategy_counts.get(placement.strategy, 0) + 1
    metadata_payload["station_template_style"] = {
        "bus_rail_count": len(station_bus_rails),
        "bus_overhang_pitch_ratio": resolved_rules.bus_overhang_pitch_ratio,
        "boundary_preview_count": len(station_boundary_previews),
        "terminal_marker_grammar": "model_svg_terminal_circle_with_builtin_fallback",
        "boundary_marker_grammar": "model_svg_line_end_symbol_with_builtin_fallback",
        "boundary_marker_inset": resolved_rules.boundary_marker_inset,
    }
    metadata_payload["label_placement"] = {
        "strategy_counts": dict(sorted(strategy_counts.items())),
        "recorded_overlap_fallback_count": strategy_counts.get(
            "recorded_overlap_fallback", 0
        ),
        "controlled_compact_overlap_count": sum(
            1
            for placement in label_placements.values()
            if placement.strategy == "recorded_overlap_fallback"
            and (
                placement.node_overlap_count
                or placement.label_overlap_count
            )
        ),
        "reduced_font_count": sum(
            1
            for placement in label_placements.values()
            if placement.strategy
            in {"model_compact_reduced_font", "generic_reduced_font"}
        ),
        "room_overflow_count": sum(
            placement.room_overflow_count
            for placement in label_placements.values()
        ),
        "overlap_is_hard_rule": False,
    }
    crossing_gap_enabled_by_edge = {
        edge.edge_id: not _station_bus_support_edge(
            edge,
            station_node_geometry,
        )
        for edge in render_edges
    }
    local_crossing_overlays = _local_crossing_overlays(
        render_edges,
        edge_routes,
        crossing_gap_enabled_by_edge=crossing_gap_enabled_by_edge,
    )
    metadata_payload["crossing_rendering"] = {
        "policy": "topology_safe_local_strict_interior_gap",
        "local_gap_count": len(local_crossing_overlays),
        "full_edge_gap_count": 0,
        "edge_id_order_independent": True,
    }
    metadata = stable_json_dumps(metadata_payload, indent=0).strip()
    semantic_contract_markup = ""
    if spec.kind == "single_line":
        semantic_contract = build_svg_semantic_contract(
            spec,
            display_nodes=tuple(render_nodes),
            display_edges=tuple(render_edges),
            semantic_topology=semantic_topology,
            semantic_snapshot=semantic_snapshot,
        )
        contract_text = stable_json_dumps(semantic_contract, indent=0).strip()
        if len(contract_text.encode("utf-8")) >= 1024 * 1024:
            contract_text = base64.b64encode(
                gzip.compress(contract_text.encode("utf-8"), mtime=0)
            ).decode("ascii")
            encoding = ' data-encoding="gzip+base64"'
        else:
            encoding = ""
        semantic_contract_markup = (
            f'  <metadata id="{SVG_SEMANTIC_CONTRACT_ID}"{encoding}>'
            f"{_text(contract_text)}</metadata>\n"
        )
    node_labels = {node.node_id: node.label for node in render_nodes}
    incident_edges: dict[str, list[DiagramEdge]] = {
        node.node_id: [] for node in render_nodes
    }
    for edge in render_edges:
        incident_edges[edge.source].append(edge)
        incident_edges[edge.target].append(edge)
    edge_markup = "\n    ".join(
        _edge_svg(
            edge,
            edge_routes[edge.edge_id],
            hover_title=_edge_hover_title(edge, node_labels),
            route_constraint=room_route_constraints.get(edge.edge_id),
            crossing_gap_enabled=crossing_gap_enabled_by_edge[edge.edge_id],
        )
        for edge in sorted(render_edges, key=lambda item: item.edge_id)
    )
    crossing_overlay_markup = _crossing_overlays_svg(local_crossing_overlays)
    crossing_overlay_block = (
        f"\n    {crossing_overlay_markup}" if crossing_overlay_markup else ""
    )
    legend_markup = _legend_svg(render_edges)
    legend_block = f"  {legend_markup}\n" if legend_markup else ""
    room_containers_markup = _room_containers_svg(
        room_geometries,
        room_label_placements,
    )
    room_containers_block = (
        f"  {room_containers_markup}\n" if room_containers_markup else ""
    )
    station_bus_rails_markup = _station_bus_rails_svg(station_bus_rails)
    station_bus_rails_block = (
        f"  {station_bus_rails_markup}\n" if station_bus_rails_markup else ""
    )
    station_boundary_previews_markup = _station_boundary_previews_svg(station_boundary_previews)
    station_boundary_previews_block = (
        f"  {station_boundary_previews_markup}\n"
        if station_boundary_previews_markup
        else ""
    )
    edge_physical_by_id = {
        edge.edge_id: edge.physical for edge in render_edges
    }
    edge_semantics_by_id = {
        edge.edge_id: str(
            edge.attributes.get("topology_semantics", "physical_incidence")
        )
        for edge in render_edges
    }
    rendered_bus_keys = {(rail.room_id, rail.bus_id) for rail in station_bus_rails}
    rail_represented_nodes = {
        node_id
        for node_id, geometry in station_node_geometry.items()
        if geometry.bay_id is None
        and (geometry.room_id, geometry.bus_id)
        in rendered_bus_keys
    }
    node_markup = "\n    ".join(
        _node_svg(
            node,
            render_layout,
            incident_edge_ids=tuple(
                sorted(edge.edge_id for edge in incident_edges[node.node_id])
            ),
            edge_physical_by_id=edge_physical_by_id,
            edge_semantics_by_id=edge_semantics_by_id,
            device_profile=resolved_rules.device_glyph_profile,
            hover_title=_node_hover_title(
                node,
                tuple(incident_edges[node.node_id]),
                node_labels,
            ),
            station_geometry=station_node_geometry.get(node.node_id),
            glyph_rotation_override=glyph_rotations.get(node.node_id),
            glyph_ports_override=visual_ports.get(node.node_id),
            port_axis_override=port_axes.get(node.node_id),
            glyph_visible=(
                node.node_id not in rail_represented_nodes
                and (node.kind != "connectivity_node"
                     or len(incident_edges[node.node_id]) >= 3)
            ),
        )
        for node in sorted(render_nodes, key=lambda item: item.node_id)
    )
    label_markup = "\n    ".join(
        _label_svg(node, label_placements[node.node_id])
        for node in sorted(label_nodes, key=lambda item: item.node_id)
    )
    diagnostic_y = render_layout.height + 28.0
    diagnostic_markup: list[str] = [
        f'<text class="diagnostic-heading" x="24" y="{diagnostic_y:.2f}">'
        f"诊断（{len(spec.diagnostics)}）</text>"
    ]
    for index, item in enumerate(spec.diagnostics[:8], start=1):
        summary = f"[{item.severity.value}] {item.code} · {item.subject}: {item.message}"
        if len(summary) > 150:
            summary = f"{summary[:147]}..."
        diagnostic_markup.append(
            f'<text class="diagnostic diagnostic-{_css_token(item.severity.value)}" '
            f'x="24" y="{diagnostic_y + index * 21:.2f}">{_text(summary)}</text>'
        )
    if len(spec.diagnostics) > 8:
        diagnostic_markup.append(
            f'<text class="diagnostic" x="24" '
            f'y="{diagnostic_y + 9 * 21:.2f}">其余诊断见同名 JSON 证据文件。</text>'
        )

    style = """
      :root { color-scheme: light; }
      .lkv10 { fill: none; stroke: #b94842; }
      .canvas { fill: #fbfdff; }
      .edge path { fill: none; stroke: #64748b; stroke-width: 1.6; vector-effect: non-scaling-stroke; }
      .edge polyline { fill: none; stroke: #64748b; stroke-width: 1.6; vector-effect: non-scaling-stroke; }
      .edge-derived path { stroke: #8b5cf6; stroke-dasharray: 8 5; }
      .edge-administrative_membership path { stroke: #2563eb; stroke-dasharray: 4 5; }
      .edge-same_feeder_side_projection path { stroke: #0284c7; stroke-width: 1.8; stroke-dasharray: 3 4; }
      .edge-confirmed_open_tie path { stroke: #d97706; stroke-width: 2.2; stroke-dasharray: 10 5; }
      .edge-display_equipment_link path { stroke: #64748b; stroke-width: 1.6; stroke-dasharray: none; }
      .edge-display_ac_line_segment polyline { fill: none; stroke: #b94842; stroke-width: 1; stroke-dasharray: none; }
      svg[data-routing-algorithm="station_template"] .edge-display_equipment_link path:not(.edge-crossing-local-gap), svg[data-routing-algorithm="feeder_skeleton"] .edge-display_equipment_link path:not(.edge-crossing-local-gap) { stroke: #808080; stroke-width: 1; }
      .edge .edge-crossing-local-gap { fill: none; stroke: #fbfdff; stroke-width: 5.2; stroke-dasharray: none; pointer-events: none; }
      .edge-crossing-overlay .edge-crossing-overpass { pointer-events: none; }
      .node { fill: #ffffff; stroke: #0f172a; stroke-width: 1.7; }
      .node-terminal, .node-connectivity_node { fill: #ffffff; stroke: #00c8ff; }
      .terminal-marker { fill: none; stroke: #00c8ff; stroke-width: 1.2; vector-effect: non-scaling-stroke; }
      .line-end-marker { fill: none; stroke: #ff0000; stroke-width: 1; vector-effect: non-scaling-stroke; }
      .station-bus-rail { fill: none; stroke: #111111; stroke-width: 1; vector-effect: non-scaling-stroke; }
      .station-boundary-preview-incoming { fill: none; stroke: #808080; stroke-width: 1; stroke-dasharray: none; }
      .station-boundary-preview-line { fill: none; stroke: #808080; stroke-width: 1; stroke-dasharray: 10 10; }
      .station-boundary-preview-marker { fill: none; stroke: #ff0000; stroke-width: 1; vector-effect: non-scaling-stroke; }
      svg[data-routing-algorithm="station_template"] .node[data-glyph-key="1710"], svg[data-routing-algorithm="feeder_skeleton"] .node[data-glyph-key="1710"] { stroke: #111111; }
      .node-feeder { stroke: #0369a1; }
      .node-tie_side_port { fill: #e0f2fe; stroke: #0284c7; }
      .node-station { fill: #ecfeff; stroke: #0e7490; }
      .node-tie_switch { fill: #fff7ed; stroke: #c2410c; }
      .state-open { stroke: #dc2626; }
      .state-unknown { stroke: #a16207; }
      .state-assumed > use:not(.state-overlay) { stroke-dasharray: none; }
      .state-overlay { fill: none; vector-effect: non-scaling-stroke; }
      .state-overlay-unknown { stroke: #a16207; stroke-width: 2; stroke-dasharray: 3 2; }
      .state-overlay-assumed { stroke: #7c3aed; stroke-width: 1.5; stroke-dasharray: 3 3; }
      svg[data-routing-algorithm="station_template"] .state-overlay-assumed, svg[data-routing-algorithm="feeder_skeleton"] .state-overlay-assumed { display: none; }
      .state-overlay-text { fill: #a16207; stroke: none; text-anchor: middle; font: 700 15px sans-serif; }
      .trace-role-ring { fill: none; vector-effect: non-scaling-stroke; pointer-events: none; }
      .trace-role-target { stroke: #dc2626; stroke-width: 2.8; }
      .trace-role-source { stroke: #16a34a; stroke-width: 2.8; }
      .trace-role-backup-source { stroke: #16a34a; stroke-width: 2.8; stroke-dasharray: 6 4; }
      .standard-open-shape { fill: none; }
      .standard-filled-shape { fill: #b94842; }
      .standard-symbol-text { fill: #111827; stroke: none; text-anchor: middle; font: 700 20px "Microsoft YaHei", sans-serif; }
      .standard-busbar { stroke-width: 4; }
      .node-label { font: 11px "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; fill: #111827; pointer-events: none; }
      .legend-label { font: 11px "Microsoft YaHei", sans-serif; fill: #334155; }
      .room-container rect { fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.2; stroke-dasharray: none; vector-effect: non-scaling-stroke; }
      .room-label { font: 400 28px "Microsoft YaHei", sans-serif; fill: #111827; }
      svg[data-routing-algorithm="station_template"] .node[data-visual-room-id]:not(.station-role-bus-member), svg[data-routing-algorithm="feeder_skeleton"] .node[data-visual-room-id]:not(.station-role-bus-member) { color: #ff0000; stroke: #ff0000; fill: #ffffff; }
      .diagnostic-heading { font: 600 14px "Microsoft YaHei", sans-serif; fill: #0f172a; }
      .diagnostic { font: 11px "Microsoft YaHei", sans-serif; fill: #475569; }
      .diagnostic-error { fill: #b91c1c; }
      .diagnostic-warning { fill: #a16207; }
    """.strip()
    style = (
        style.replace("#fbfdff", resolved_rules.canvas_background)
        .replace("#64748b", resolved_rules.edge_stroke)
        .replace("#ffffff", resolved_rules.node_fill)
        .replace("#0f172a", resolved_rules.node_stroke)
        .replace("#ecfeff", resolved_rules.station_node_fill)
        .replace("#0e7490", resolved_rules.station_node_stroke)
        .replace("#f8fafc", resolved_rules.station_boundary_fill)
        .replace("#94a3b8", resolved_rules.station_boundary_stroke)
        .replace("#808080", resolved_rules.station_internal_conductor_stroke)
        .replace("#00c8ff", resolved_rules.terminal_marker_stroke)
        .replace("#ff0000", resolved_rules.boundary_port_stroke)
        .replace("#111111", resolved_rules.station_bus_stroke)
        .replace("#111827", resolved_rules.label_fill)
        .replace(
            "stroke-width: 1.6",
            f"stroke-width: {_css_number(resolved_rules.edge_stroke_width, '1.6')}",
        )
        .replace(
            "stroke-width: 1.7",
            f"stroke-width: {_css_number(resolved_rules.node_stroke_width, '1.7')}",
        )
        .replace(
            "stroke-width: 1.2",
            f"stroke-width: {_css_number(resolved_rules.station_boundary_width, '1.2')}",
        )
        .replace("11px", f"{_css_number(resolved_rules.label_font_size, '11')}px")
        .replace("28px", f"{_css_number(resolved_rules.station_title_font_size, '28')}px")
        .replace('"Microsoft YaHei", "Noto Sans CJK SC", sans-serif', resolved_rules.label_font_family)
        .replace('"Microsoft YaHei", sans-serif', resolved_rules.label_font_family)
    )

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:iec="http://iec.ch/TC57/2005/SVG-schema#" version="1.1" '
        f'viewBox="0 0 {canvas_width:.2f} {canvas_height:.2f}" '
        f'width="{canvas_width:.2f}" height="{canvas_height:.2f}" '
        f'data-schema="{_attr(spec.schema_version)}" '
        f'data-kind="{_attr(spec.kind)}" data-id="{_attr(spec.diagram_id)}" '
        f'data-fingerprint="{_attr(spec.dataset_fingerprint)}" '
        f'data-layout="{_attr(render_layout.kind)}" '
        f'data-routing-algorithm="{_attr(routing_algorithm)}" '
        'data-coordinate-semantics="non_geographical" '
        'role="img" aria-labelledby="diagram-title diagram-description">\n'
        f'  <title id="diagram-title">{_text(spec.title)}</title>\n'
        f'  <desc id="diagram-description">{_text(spec.description)}</desc>\n'
        f'  <metadata id="diagram-metadata">{_text(metadata)}</metadata>\n'
        f'{semantic_contract_markup}'
        '  <defs id="definitions">\n'
        f'    <style>{style}</style>\n'
        f'    {symbol_library_defs()}\n'
        '  </defs>\n'
        f'  <rect class="canvas" x="0" y="0" width="{canvas_width:.2f}" '
        f'height="{canvas_height:.2f}"/>\n'
        f'{room_containers_block}'
        f'{legend_block}'
        f'  <g id="edges">\n    {edge_markup}{crossing_overlay_block}\n  </g>\n'
        f'{station_bus_rails_block}'
        f'{station_boundary_previews_block}'
        f'  <g id="nodes">\n    {node_markup}\n  </g>\n'
        f'  <g id="labels">\n    {label_markup}\n  </g>\n'
        f'  <g id="diagnostics" data-count="{len(spec.diagnostics)}">\n    '
        + "\n    ".join(diagnostic_markup)
        + "\n  </g>\n</svg>\n"
    )


__all__ = ["RoomRouteConstraintError", "render_svg"]
