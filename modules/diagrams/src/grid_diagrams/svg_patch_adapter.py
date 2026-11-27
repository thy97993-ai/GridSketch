"""Public adapter for small, local patches in existing SVG documents.

The adapter intentionally depends only on the public standard-symbol library.
It does not render a complete business diagram and never reads or writes PSR,
GLink, SVG, or other project files.  Returned elements are ready for callers to
insert into an existing ``xml.etree.ElementTree`` document.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from heapq import heappop, heappush
from math import cos, isfinite, radians, sin
from types import MappingProxyType
from typing import Mapping, Sequence
from xml.etree import ElementTree as ET

from .symbols import (
    STANDARD_SYMBOL_LIBRARY_VERSION,
    STATEFUL_SYMBOL_KEYS,
    SYMBOL_DEFINITIONS,
    parameterized_symbol_rule,
    resolve_symbol_key,
)


Point = tuple[float, float]
ViewBox = tuple[float, float, float, float]
Bounds = tuple[float, float, float, float]
_DEFAULT_NATIVE_SCALE = 0.25
_EPSILON = 1e-9
_STYLE_DEFINITION_ID = "gridsketch-local-svg-patch-style-standard-svg-v8"
_CLASS_RENAMES = {
    "standard-open-shape": "gridsketch-local-open-shape",
    "standard-filled-shape": "gridsketch-local-filled-shape",
    "standard-symbol-text": "gridsketch-local-symbol-text",
    "terminal-marker": "gridsketch-local-terminal-marker",
    "state-overlay-text": "gridsketch-local-state-overlay-text",
    "standard-busbar": "gridsketch-local-busbar",
}


@dataclass(frozen=True)
class SvgDocumentDialect:
    """Namespace and canvas facts needed to create compatible SVG elements."""

    svg_namespace: str | None
    version: str
    view_box: ViewBox | None

    @property
    def namespace(self) -> str | None:
        """Short alias retained for XML-oriented callers."""

        return self.svg_namespace


@dataclass(frozen=True)
class LocalSvgGlyphRequest:
    """One fixed glyph or one parameterized 1702/1710 local fragment.

    ``route_points`` are local offsets around ``anchor`` by default.  Set
    ``route_points_are_relative`` to ``False`` when the supplied points already
    use the target document's absolute coordinate system.  ``state`` is a
    compatibility alias for ``operating_state``; conflicting values are an
    error rather than an implicit state choice.
    """

    instance_id: str
    symbol_key: str
    anchor: Point
    psr_type: str = ""
    variant: str = ""
    operating_state: str | None = None
    state: str | None = None
    rotation_degrees: float = 0.0
    scale: float = 1.0
    viewport_width: float | None = None
    viewport_height: float | None = None
    route_points: tuple[Point, ...] = ()
    route_points_are_relative: bool = True
    show_unknown_state_overlay: bool = True


@dataclass(frozen=True)
class LocalSvgRoute:
    """An optional parameterized route supplied to ``prepare_local_svg_patch``."""

    points: tuple[Point, ...]
    role: str = ""
    route_id: str = ""
    relative_to_anchor: bool = True


@dataclass(frozen=True)
class LocalSvgPatchFragment:
    """XML elements and geometry for one caller-owned local insertion."""

    definition_elements: tuple[ET.Element, ...]
    drawing_elements: tuple[ET.Element, ...]
    absolute_ports: Mapping[str, Point]
    library_version: str
    definition_id: str
    family: str
    rule_ids: tuple[str, ...]
    warnings: tuple[str, ...]
    visual_width: float
    visual_height: float


@dataclass(frozen=True)
class LocalSvgConnectionRequest:
    """Pure geometry for one adjudicated local ``ConnLine`` insertion.

    ``preferred_points`` are ordered interior waypoints in the target SVG
    coordinate system.  When supplied, they must already form an orthogonal,
    obstacle-free route with ``source_port`` and ``target_port``; this adapter
    does not infer or repair business connectivity.  Optional endpoint
    directions are outward cardinal unit vectors.  A directed endpoint first
    uses a short outward stub, and the following route segment may turn or
    continue outward but must not backtrack inward.  ``obstacle_bounds`` use
    ``(xmin, ymin, xmax, ymax)`` coordinates.  ``view_box`` retains normal SVG
    ``(x, y, width, height)`` semantics.
    """

    source_port: Point
    target_port: Point
    preferred_points: tuple[Point, ...] = ()
    obstacle_bounds: tuple[Bounds, ...] = ()
    clearance: float = 1.0
    view_box: ViewBox | None = None
    source_direction: Point | None = None
    target_direction: Point | None = None
    endpoint_stub_length: float = 12.0


@dataclass(frozen=True)
class LocalSvgConnectionFragment:
    """One metadata-free local ``ConnLine`` polyline and its exact route."""

    definition_elements: tuple[ET.Element, ...]
    drawing_elements: tuple[ET.Element, ...]
    route_points: tuple[Point, ...]
    library_version: str
    rule_id: str


@dataclass(frozen=True)
class LocalSvgPlacementRequest:
    """Deterministic local-placement inputs in target SVG coordinates.

    ``occupied_bounds`` and ``containing_bounds`` use
    ``(xmin, ymin, xmax, ymax)`` coordinates.  ``occupied_anchors`` remains a
    compatibility input for same-sized existing glyphs.
    """

    instance_id: str
    view_box: ViewBox
    preferred_anchor: Point
    neighbor_anchors: tuple[Point, ...] = ()
    occupied_anchors: tuple[Point, ...] = ()
    glyph_width: float = 8.0
    glyph_height: float = 8.0
    clearance: float = 2.0
    occupied_bounds: tuple[Bounds, ...] = ()
    containing_bounds: Bounds | None = None


@dataclass(frozen=True)
class LocalSvgPlacement:
    anchor: Point
    method: str
    candidate_index: int


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _namespace(tag: str) -> str | None:
    return tag[1:].split("}", 1)[0] if tag.startswith("{") and "}" in tag else None


def _tag(dialect: SvgDocumentDialect, local_name: str) -> str:
    if dialect.svg_namespace:
        return f"{{{dialect.svg_namespace}}}{local_name}"
    return local_name


def _finite_number(value: object, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _point(value: Sequence[float], *, field: str) -> Point:
    if len(value) != 2:
        raise ValueError(f"{field} must contain exactly two coordinates")
    return (
        _finite_number(value[0], field=f"{field}[0]"),
        _finite_number(value[1], field=f"{field}[1]"),
    )


def _view_box(value: Sequence[float], *, field: str) -> ViewBox:
    if len(value) != 4:
        raise ValueError(f"{field} must contain x, y, width, and height")
    parsed = tuple(
        _finite_number(item, field=f"{field}[{index}]")
        for index, item in enumerate(value)
    )
    if parsed[2] <= 0.0 or parsed[3] <= 0.0:
        raise ValueError(f"{field} width and height must be positive")
    return parsed  # type: ignore[return-value]


def _bounds(value: Sequence[float], *, field: str) -> Bounds:
    if len(value) != 4:
        raise ValueError(f"{field} must contain xmin, ymin, xmax, and ymax")
    parsed = tuple(
        _finite_number(item, field=f"{field}[{index}]")
        for index, item in enumerate(value)
    )
    if parsed[2] < parsed[0] or parsed[3] < parsed[1]:
        raise ValueError(f"{field} maximum coordinates must not be below its minimums")
    return parsed  # type: ignore[return-value]


def detect_svg_document_dialect(root: ET.Element) -> SvgDocumentDialect:
    """Detect only the XML facts needed for compatible local elements."""

    if not isinstance(root, ET.Element):
        raise TypeError("root must be an xml.etree.ElementTree.Element")
    if _local_name(root.tag) != "svg":
        raise ValueError("root element must be svg")
    raw_view_box = str(root.get("viewBox") or "").replace(",", " ").split()
    parsed_view_box = (
        _view_box(raw_view_box, field="root viewBox") if raw_view_box else None
    )
    return SvgDocumentDialect(
        svg_namespace=_namespace(root.tag),
        version=str(root.get("version") or "1.1"),
        view_box=parsed_view_box,
    )


def _format_number(value: float) -> str:
    rounded = 0.0 if abs(value) <= _EPSILON else value
    return f"{rounded:.6f}".rstrip("0").rstrip(".") or "0"


def _local_style_element(dialect: SvgDocumentDialect) -> ET.Element:
    style = ET.Element(_tag(dialect, "style"), {"id": _STYLE_DEFINITION_ID})
    style.text = """
.gridsketch-local-svg-patch { color: #1f2937; }
.gridsketch-local-svg-patch line,
.gridsketch-local-svg-patch path,
.gridsketch-local-svg-patch polyline,
.gridsketch-local-svg-patch polygon,
.gridsketch-local-svg-patch rect,
.gridsketch-local-svg-patch circle,
.gridsketch-local-svg-patch.gridsketch-local-conductive-line,
.gridsketch-local-svg-patch.gridsketch-local-connection-line,
.gridsketch-local-svg-patch.gridsketch-local-busbar { fill: none; stroke: currentColor; stroke-width: 1.5; stroke-linecap: round; stroke-linejoin: round; }
.gridsketch-local-svg-patch .gridsketch-local-filled-shape { fill: currentColor; }
.gridsketch-local-svg-patch .gridsketch-local-open-shape { fill: #ffffff; }
.gridsketch-local-svg-patch .gridsketch-local-terminal-marker { fill: none; stroke: currentColor; stroke-width: 1; }
.gridsketch-local-svg-patch .gridsketch-local-symbol-text,
.gridsketch-local-svg-patch .gridsketch-local-state-overlay-text { fill: currentColor; stroke: none; font-family: "Microsoft YaHei", sans-serif; text-anchor: middle; }
.gridsketch-local-svg-patch .gridsketch-local-symbol-text { font-size: 16px; }
.gridsketch-local-svg-patch .gridsketch-local-state-overlay-text { font-size: 14px; font-weight: 700; }
.gridsketch-local-svg-patch .gridsketch-local-busbar,
.gridsketch-local-svg-patch.gridsketch-local-busbar { stroke-width: 3; }
.gridsketch-local-svg-patch .gridsketch-local-state-unknown circle { fill: #ffffff; stroke: #b45309; stroke-width: 1.5; }
.gridsketch-local-svg-patch .gridsketch-local-state-unknown text { fill: #b45309; }
""".strip()
    return style


def _rename_classes(value: str) -> str:
    return " ".join(_CLASS_RENAMES.get(token, f"gridsketch-local-{token}") for token in value.split())


def _clone_for_dialect(element: ET.Element, dialect: SvgDocumentDialect) -> ET.Element:
    clone = deepcopy(element)
    for item in clone.iter():
        local = _local_name(item.tag)
        if local == "metadata":
            raise ValueError("business metadata is not allowed in a local SVG patch")
        item.tag = _tag(dialect, local)
        item.attrib.pop("id", None)
        if "class" in item.attrib:
            item.set("class", _rename_classes(item.attrib["class"]))
        for name in tuple(item.attrib):
            if name.startswith("data-") or _local_name(name) in {"PSR_Ref", "GLink_Ref"}:
                item.attrib.pop(name, None)
    return clone


def _symbol_body(definition_id: str, dialect: SvgDocumentDialect) -> tuple[ET.Element, ...]:
    definition = SYMBOL_DEFINITIONS[definition_id]
    symbol = ET.fromstring(definition.markup)
    return tuple(_clone_for_dialect(child, dialect) for child in list(symbol))


def _resolved_state(request: LocalSvgGlyphRequest) -> str:
    operating = str(request.operating_state or "").strip().casefold()
    alias = str(request.state or "").strip().casefold()
    if operating and alias and operating != alias:
        raise ValueError("operating_state and state must not conflict")
    return operating or alias


def _directional_ports(
    terminals: Sequence[Point],
    *,
    center: Point,
    anchor: Point,
    uniform_scale: float,
    rotation_degrees: float,
) -> Mapping[str, Point]:
    if (
        len(terminals) == 1
        and abs(terminals[0][0] - center[0]) <= _EPSILON
        and abs(terminals[0][1] - center[1]) <= _EPSILON
    ):
        return MappingProxyType({
            "up": anchor,
            "down": anchor,
            "left": anchor,
            "right": anchor,
        })
    angle = radians(rotation_degrees)
    cosine, sine = cos(angle), sin(angle)
    ports: dict[str, Point] = {}
    offsets: dict[str, float] = {}
    for terminal_x, terminal_y in terminals:
        local_x = (terminal_x - center[0]) * uniform_scale
        local_y = (terminal_y - center[1]) * uniform_scale
        rotated_x = local_x * cosine - local_y * sine
        rotated_y = local_x * sine + local_y * cosine
        absolute = (anchor[0] + rotated_x, anchor[1] + rotated_y)
        if abs(rotated_y) >= abs(rotated_x):
            direction = "down" if rotated_y >= 0.0 else "up"
            distance = abs(rotated_y)
        else:
            direction = "right" if rotated_x >= 0.0 else "left"
            distance = abs(rotated_x)
        if direction not in ports or distance > offsets[direction]:
            ports[direction] = absolute
            offsets[direction] = distance
    return MappingProxyType(ports)


def _fixed_patch(
    request: LocalSvgGlyphRequest,
    *,
    dialect: SvgDocumentDialect,
) -> LocalSvgPatchFragment:
    anchor = _point(request.anchor, field="anchor")
    rotation = _finite_number(request.rotation_degrees, field="rotation_degrees")
    scale = _finite_number(request.scale, field="scale")
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    state = _resolved_state(request)
    resolution = resolve_symbol_key(
        str(request.symbol_key),
        psr_type=str(request.psr_type),
        variant=str(request.variant),
        state=state,
    )
    definition = resolution.definition
    if definition.symbol_id == "std-unresolved":
        reason = resolution.fallback_reason or "no standard definition"
        raise ValueError(f"cannot prepare formal SVG symbol {request.symbol_key!r}: {reason}")

    viewport_width = (
        definition.width * _DEFAULT_NATIVE_SCALE
        if request.viewport_width is None
        else _finite_number(request.viewport_width, field="viewport_width")
    )
    viewport_height = (
        definition.height * _DEFAULT_NATIVE_SCALE
        if request.viewport_height is None
        else _finite_number(request.viewport_height, field="viewport_height")
    )
    if viewport_width <= 0.0 or viewport_height <= 0.0:
        raise ValueError("viewport_width and viewport_height must be positive")
    uniform_scale = min(
        viewport_width / definition.view_box_width,
        viewport_height / definition.view_box_height,
    ) * scale
    symbol_xml = ET.fromstring(definition.markup)
    raw_view_box = str(symbol_xml.get("viewBox") or "").split()
    min_x, min_y, box_width, box_height = _view_box(
        raw_view_box, field=f"{definition.symbol_id} viewBox"
    )
    center = (min_x + box_width / 2.0, min_y + box_height / 2.0)
    transform = (
        f"translate({_format_number(anchor[0])} {_format_number(anchor[1])}) "
        f"rotate({_format_number(rotation)}) "
        f"scale({_format_number(uniform_scale)}) "
        f"translate({_format_number(-center[0])} {_format_number(-center[1])})"
    )
    group = ET.Element(
        _tag(dialect, "g"),
        {"class": "gridsketch-local-svg-patch gridsketch-local-svg-glyph", "transform": transform},
    )
    for child in _symbol_body(definition.symbol_id, dialect):
        group.append(child)

    warnings: list[str] = []
    if resolution.fallback_reason:
        warnings.append(resolution.fallback_reason)
    state_unknown = str(request.symbol_key) in STATEFUL_SYMBOL_KEYS and state not in {
        "open", "closed"
    }
    if state_unknown:
        warnings.append(
            "operating state is absent or unknown; the visible base glyph is only "
            "a source-supported representative and does not establish a known state"
        )
        if request.show_unknown_state_overlay:
            overlay = ET.Element(
                _tag(dialect, "g"), {"class": "gridsketch-local-state-unknown"}
            )
            for child in _symbol_body("std-state-unknown-overlay", dialect):
                overlay.append(child)
            group.append(overlay)

    ports = _directional_ports(
        definition.terminals,
        center=center,
        anchor=anchor,
        uniform_scale=uniform_scale,
        rotation_degrees=rotation,
    )
    angle = radians(rotation)
    unrotated_width = viewport_width * scale
    unrotated_height = viewport_height * scale
    visual_width = abs(cos(angle)) * unrotated_width + abs(sin(angle)) * unrotated_height
    visual_height = abs(sin(angle)) * unrotated_width + abs(cos(angle)) * unrotated_height
    return LocalSvgPatchFragment(
        definition_elements=(_local_style_element(dialect),),
        drawing_elements=(group,),
        absolute_ports=ports,
        library_version=STANDARD_SYMBOL_LIBRARY_VERSION,
        definition_id=definition.symbol_id,
        family=definition.family,
        rule_ids=(),
        warnings=tuple(dict.fromkeys(warnings)),
        visual_width=visual_width,
        visual_height=visual_height,
    )


def _absolute_route_points(
    points: Sequence[Point],
    *,
    anchor: Point,
    relative: bool,
    scale: float,
    quarter_turns: int,
    field: str,
) -> tuple[Point, ...]:
    parsed = tuple(_point(item, field=f"{field}[{index}]") for index, item in enumerate(points))
    if not relative:
        return parsed

    def transform(point: Point) -> Point:
        x, y = point[0] * scale, point[1] * scale
        rotation = quarter_turns % 4
        if rotation == 1:
            x, y = -y, x
        elif rotation == 2:
            x, y = -x, -y
        elif rotation == 3:
            x, y = y, -x
        return (anchor[0] + x, anchor[1] + y)

    return tuple(transform(point) for point in parsed)


def _validate_orthogonal(points: Sequence[Point], *, field: str) -> None:
    if len(points) < 2:
        raise ValueError(f"{field} must contain at least two points")
    for index, (start, end) in enumerate(zip(points, points[1:])):
        delta_x = abs(end[0] - start[0])
        delta_y = abs(end[1] - start[1])
        if delta_x <= _EPSILON and delta_y <= _EPSILON:
            raise ValueError(f"{field} segment {index} has zero length")
        if delta_x > _EPSILON and delta_y > _EPSILON:
            raise ValueError(f"{field} segment {index} is not orthogonal")


def _parameterized_patch(
    request: LocalSvgGlyphRequest,
    *,
    dialect: SvgDocumentDialect,
    routes: Sequence[LocalSvgRoute],
) -> LocalSvgPatchFragment:
    anchor = _point(request.anchor, field="anchor")
    symbol_key = str(request.symbol_key)
    if symbol_key == "1702":
        default_role = "ac_line_segment"
        family = "ACLineSegment"
    elif symbol_key == "1710":
        default_role = "busbar"
        family = "BusbarSection"
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"symbol {symbol_key!r} is not parameterized")

    if request.route_points and routes:
        raise ValueError("use request.route_points or routes, not both")
    active_routes = tuple(routes)
    if request.route_points:
        active_routes = (
            LocalSvgRoute(
                points=request.route_points,
                role=default_role,
                relative_to_anchor=request.route_points_are_relative,
            ),
        )
    if not active_routes:
        raise ValueError(f"parameterized symbol {symbol_key} requires route points")

    scale = _finite_number(request.scale, field="scale")
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    rotation = _finite_number(request.rotation_degrees, field="rotation_degrees")
    quarter_turns = round(rotation / 90.0)
    if any(route.relative_to_anchor for route in active_routes) and abs(
        rotation - quarter_turns * 90.0
    ) > _EPSILON:
        raise ValueError(
            "rotation_degrees must be a multiple of 90 degrees for relative "
            "parameterized routes"
        )

    elements: list[ET.Element] = []
    rule_ids: list[str] = []
    ports: dict[str, Point] = {}
    all_points: list[Point] = []
    for route_index, route in enumerate(active_routes):
        role = str(route.role or default_role)
        if role != default_role:
            raise ValueError(
                f"route role {role!r} does not match parameterized symbol {symbol_key}"
            )
        rule = parameterized_symbol_rule(role)
        points = _absolute_route_points(
            route.points,
            anchor=anchor,
            relative=bool(route.relative_to_anchor),
            scale=scale,
            quarter_turns=quarter_turns,
            field=f"routes[{route_index}].points",
        )
        _validate_orthogonal(points, field=f"routes[{route_index}].points")
        if role == "busbar" and len(points) != 2:
            raise ValueError("BusbarSection requires exactly two route points")
        css_class = (
            "gridsketch-local-svg-patch gridsketch-local-busbar"
            if role == "busbar"
            else "gridsketch-local-svg-patch gridsketch-local-conductive-line"
        )
        if role == "busbar":
            start, end = points
            element = ET.Element(
                _tag(dialect, "line"),
                {
                    "class": css_class,
                    "x1": _format_number(start[0]),
                    "y1": _format_number(start[1]),
                    "x2": _format_number(end[0]),
                    "y2": _format_number(end[1]),
                },
            )
        else:
            element = ET.Element(
                _tag(dialect, "polyline"),
                {
                    "class": css_class,
                    "points": " ".join(
                        f"{_format_number(x)},{_format_number(y)}" for x, y in points
                    ),
                },
            )
        elements.append(element)
        rule_ids.append(rule.rule_id)
        all_points.extend(points)
        prefix = "" if len(active_routes) == 1 else f"route_{route_index}_"
        ports[f"{prefix}start"] = points[0]
        ports[f"{prefix}end"] = points[-1]

    minimum_x = min(point[0] for point in all_points)
    maximum_x = max(point[0] for point in all_points)
    minimum_y = min(point[1] for point in all_points)
    maximum_y = max(point[1] for point in all_points)
    definition_id = rule_ids[0] if len(set(rule_ids)) == 1 else "local-parameterized-routes"
    return LocalSvgPatchFragment(
        definition_elements=(_local_style_element(dialect),),
        drawing_elements=tuple(elements),
        absolute_ports=MappingProxyType(ports),
        library_version=STANDARD_SYMBOL_LIBRARY_VERSION,
        definition_id=definition_id,
        family=family,
        rule_ids=tuple(dict.fromkeys(rule_ids)),
        warnings=(),
        visual_width=maximum_x - minimum_x,
        visual_height=maximum_y - minimum_y,
    )


def prepare_local_svg_patch(
    request: LocalSvgGlyphRequest,
    *,
    dialect: SvgDocumentDialect,
    routes: Sequence[LocalSvgRoute] = (),
) -> LocalSvgPatchFragment:
    """Prepare one local patch without invoking a full-diagram renderer."""

    if not isinstance(request, LocalSvgGlyphRequest):
        raise TypeError("request must be a LocalSvgGlyphRequest")
    if not isinstance(dialect, SvgDocumentDialect):
        raise TypeError("dialect must be a SvgDocumentDialect")
    if not str(request.instance_id).strip():
        raise ValueError("instance_id must not be empty")
    if str(request.symbol_key) in {"1702", "1710"}:
        return _parameterized_patch(request, dialect=dialect, routes=tuple(routes))
    if routes or request.route_points:
        raise ValueError("routes are supported only for 1702 ACLineSegment and 1710 BusbarSection")
    return _fixed_patch(request, dialect=dialect)


def _inflate_bounds(bounds: Bounds, clearance: float) -> Bounds:
    return (
        bounds[0] - clearance,
        bounds[1] - clearance,
        bounds[2] + clearance,
        bounds[3] + clearance,
    )


def _point_in_bounds_interior(point: Point, bounds: Bounds) -> bool:
    return (
        bounds[0] + _EPSILON < point[0] < bounds[2] - _EPSILON
        and bounds[1] + _EPSILON < point[1] < bounds[3] - _EPSILON
    )


def _point_in_bounds(point: Point, bounds: Bounds) -> bool:
    return (
        bounds[0] - _EPSILON <= point[0] <= bounds[2] + _EPSILON
        and bounds[1] - _EPSILON <= point[1] <= bounds[3] + _EPSILON
    )


def _cardinal_direction(value: Sequence[float] | None, *, field: str) -> Point | None:
    if value is None:
        return None
    parsed = _point(value, field=field)
    for candidate in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
        if (
            abs(parsed[0] - candidate[0]) <= _EPSILON
            and abs(parsed[1] - candidate[1]) <= _EPSILON
        ):
            return candidate
    raise ValueError(f"{field} must be a cardinal unit vector")


def _offset_point(point: Point, direction: Point | None, distance: float) -> Point:
    if direction is None:
        return point
    return (
        point[0] + direction[0] * distance,
        point[1] + direction[1] * distance,
    )


def _route_respects_endpoint_directions(
    route: Sequence[Point],
    *,
    source_direction: Point | None,
    target_direction: Point | None,
) -> bool:
    if len(route) < 2:
        return False
    if source_direction is not None:
        first, second = route[0], route[1]
        if (
            source_direction[0] * (second[0] - first[0])
            + source_direction[1] * (second[1] - first[1])
            < -_EPSILON
        ):
            return False
    if target_direction is not None:
        target, predecessor = route[-1], route[-2]
        if (
            target_direction[0] * (predecessor[0] - target[0])
            + target_direction[1] * (predecessor[1] - target[1])
            < -_EPSILON
        ):
            return False
    return True


def _complete_directed_route(
    route: Sequence[Point],
    *,
    source_port: Point,
    target_port: Point,
    source_direction: Point | None,
    target_direction: Point | None,
) -> tuple[Point, ...]:
    completed: list[Point] = []
    if source_direction is not None:
        completed.append(source_port)
    completed.extend(route)
    if target_direction is not None:
        completed.append(target_port)
    return tuple(completed)


def _segment_crosses_bounds_interior(
    start: Point, end: Point, bounds: Bounds
) -> bool:
    if abs(start[1] - end[1]) <= _EPSILON:
        y = start[1]
        if not bounds[1] + _EPSILON < y < bounds[3] - _EPSILON:
            return False
        segment_min, segment_max = sorted((start[0], end[0]))
        return (
            max(segment_min, bounds[0])
            < min(segment_max, bounds[2]) - _EPSILON
        )
    if abs(start[0] - end[0]) <= _EPSILON:
        x = start[0]
        if not bounds[0] + _EPSILON < x < bounds[2] - _EPSILON:
            return False
        segment_min, segment_max = sorted((start[1], end[1]))
        return (
            max(segment_min, bounds[1])
            < min(segment_max, bounds[3]) - _EPSILON
        )
    return True


def _route_is_clear(
    route: Sequence[Point],
    *,
    obstacles: Sequence[Bounds],
    canvas: Bounds | None,
) -> bool:
    if canvas is not None and any(not _point_in_bounds(point, canvas) for point in route):
        return False
    if any(
        _point_in_bounds_interior(point, obstacle)
        for point in route
        for obstacle in obstacles
    ):
        return False
    return not any(
        _segment_crosses_bounds_interior(start, end, obstacle)
        for start, end in zip(route, route[1:])
        for obstacle in obstacles
    )


def _simplify_orthogonal_route(route: Sequence[Point]) -> tuple[Point, ...]:
    simplified: list[Point] = []
    for point in route:
        if simplified and (
            abs(point[0] - simplified[-1][0]) <= _EPSILON
            and abs(point[1] - simplified[-1][1]) <= _EPSILON
        ):
            continue
        if len(simplified) >= 2:
            previous, current = simplified[-2], simplified[-1]
            same_x = (
                abs(previous[0] - current[0]) <= _EPSILON
                and abs(current[0] - point[0]) <= _EPSILON
            )
            same_y = (
                abs(previous[1] - current[1]) <= _EPSILON
                and abs(current[1] - point[1]) <= _EPSILON
            )
            if same_x or same_y:
                simplified[-1] = point
                continue
        simplified.append(point)
    return tuple(simplified)


def _side_detour_candidates(
    source: Point,
    target: Point,
    *,
    obstacles: Sequence[Bounds],
    canvas: Bounds | None,
    extra_x_values: Sequence[float] = (),
    extra_y_values: Sequence[float] = (),
) -> tuple[tuple[Point, ...], ...]:
    x_values = {value for bounds in obstacles for value in (bounds[0], bounds[2])}
    y_values = {value for bounds in obstacles for value in (bounds[1], bounds[3])}
    x_values.update(extra_x_values)
    y_values.update(extra_y_values)
    if canvas is not None:
        x_values.update((canvas[0], canvas[2]))
        y_values.update((canvas[1], canvas[3]))
    ordered_x = sorted(
        x_values,
        key=lambda value: (
            min(abs(value - source[0]), abs(value - target[0])), value
        ),
    )
    ordered_y = sorted(
        y_values,
        key=lambda value: (
            min(abs(value - source[1]), abs(value - target[1])), value
        ),
    )
    candidates = [
        _simplify_orthogonal_route(
            (source, (source[0], y), (target[0], y), target)
        )
        for y in ordered_y
    ]
    candidates.extend(
        _simplify_orthogonal_route(
            (source, (x, source[1]), (x, target[1]), target)
        )
        for x in ordered_x
    )
    return tuple(candidate for candidate in candidates if len(candidate) >= 2)


def _sparse_orthogonal_route(
    source: Point,
    target: Point,
    *,
    obstacles: Sequence[Bounds],
    canvas: Bounds | None,
    source_direction: Point | None = None,
    target_direction: Point | None = None,
) -> tuple[Point, ...] | None:
    """Search near the repair first, expanding only when a detour needs it."""
    left, right = sorted((source[0], target[0]))
    top, bottom = sorted((source[1], target[1]))
    span = max(right - left, bottom - top, 0.01)
    for factor in (0.25, 1.0, 4.0):
        pad = span * factor
        region = (left - pad, top - pad, right + pad, bottom + pad)
        if canvas is not None:
            region = (max(region[0], canvas[0]), max(region[1], canvas[1]),
                      min(region[2], canvas[2]), min(region[3], canvas[3]))
        local = tuple(box for box in obstacles
                      if box[2] >= region[0] and box[0] <= region[2]
                      and box[3] >= region[1] and box[1] <= region[3])
        route = _sparse_orthogonal_route_in_region(
            source,
            target,
            obstacles=local,
            canvas=region,
            source_direction=source_direction,
            target_direction=target_direction,
        )
        if route is not None:
            return route
        if region == canvas:
            return None
    return _sparse_orthogonal_route_in_region(
        source,
        target,
        obstacles=obstacles,
        canvas=canvas,
        source_direction=source_direction,
        target_direction=target_direction,
    )


def _sparse_orthogonal_route_in_region(
    source: Point,
    target: Point,
    *,
    obstacles: Sequence[Bounds],
    canvas: Bounds | None,
    source_direction: Point | None = None,
    target_direction: Point | None = None,
) -> tuple[Point, ...] | None:
    seed_nodes: set[Point] = {source, target}
    for minimum_x, minimum_y, maximum_x, maximum_y in obstacles:
        seed_nodes.update(
            (
                (minimum_x, minimum_y),
                (minimum_x, maximum_y),
                (maximum_x, minimum_y),
                (maximum_x, maximum_y),
            )
        )
    seed_nodes = {
        point
        for point in seed_nodes
        if (canvas is None or _point_in_bounds(point, canvas))
        and not any(
            _point_in_bounds_interior(point, obstacle) for obstacle in obstacles
        )
    }

    nodes_set = set(seed_nodes)
    for point in tuple(seed_nodes):
        horizontal_coordinates: set[float] = set()
        vertical_coordinates: set[float] = set()
        for minimum_x, minimum_y, maximum_x, maximum_y in obstacles:
            if minimum_y - _EPSILON <= point[1] <= maximum_y + _EPSILON:
                horizontal_coordinates.update((minimum_x, maximum_x))
            if minimum_x - _EPSILON <= point[0] <= maximum_x + _EPSILON:
                vertical_coordinates.update((minimum_y, maximum_y))
        if canvas is not None:
            horizontal_coordinates.update((canvas[0], canvas[2]))
            vertical_coordinates.update((canvas[1], canvas[3]))
        for coordinates, horizontal in (
            (horizontal_coordinates, True),
            (vertical_coordinates, False),
        ):
            for increasing in (False, True):
                candidates = sorted(
                    (
                        coordinate
                        for coordinate in coordinates
                        if (
                            coordinate > (point[0] if horizontal else point[1]) + _EPSILON
                            if increasing
                            else coordinate < (point[0] if horizontal else point[1]) - _EPSILON
                        )
                    ),
                    reverse=not increasing,
                )
                for coordinate in candidates:
                    projected = (
                        (coordinate, point[1])
                        if horizontal
                        else (point[0], coordinate)
                    )
                    if _route_is_clear(
                        (point, projected), obstacles=obstacles, canvas=canvas
                    ):
                        nodes_set.add(projected)
                        break

    nodes = tuple(sorted(nodes_set, key=lambda point: (point[0], point[1])))
    node_set = set(nodes)
    if source not in node_set or target not in node_set:
        return None

    adjacency: dict[Point, list[tuple[Point, str, float]]] = {
        point: [] for point in nodes
    }
    by_y: dict[float, list[Point]] = {}
    by_x: dict[float, list[Point]] = {}
    for point in nodes:
        by_y.setdefault(point[1], []).append(point)
        by_x.setdefault(point[0], []).append(point)
    for row in by_y.values():
        row.sort(key=lambda point: point[0])
        for start, end in zip(row, row[1:]):
            if _route_is_clear((start, end), obstacles=obstacles, canvas=canvas):
                distance = abs(end[0] - start[0])
                adjacency[start].append((end, "h", distance))
                adjacency[end].append((start, "h", distance))
    for column in by_x.values():
        column.sort(key=lambda point: point[1])
        for start, end in zip(column, column[1:]):
            if _route_is_clear((start, end), obstacles=obstacles, canvas=canvas):
                distance = abs(end[1] - start[1])
                adjacency[start].append((end, "v", distance))
                adjacency[end].append((start, "v", distance))
    for edges in adjacency.values():
        edges.sort(key=lambda edge: (edge[0][0], edge[0][1], edge[1]))

    start_state = (source, "")
    best: dict[tuple[Point, str], tuple[int, float, int]] = {
        start_state: (0, 0.0, 0)
    }
    queue: list[tuple[int, float, int, tuple[Point, ...], Point, str]] = [
        (0, 0.0, 0, (source,), source, "")
    ]
    while queue:
        bends, distance, hops, path, point, direction = heappop(queue)
        if best.get((point, direction)) != (bends, distance, hops):
            continue
        if point == target:
            return _simplify_orthogonal_route(path)
        for neighbor, next_direction, edge_distance in adjacency[point]:
            if point == source and not _route_respects_endpoint_directions(
                (point, neighbor),
                source_direction=source_direction,
                target_direction=None,
            ):
                continue
            if neighbor == target and not _route_respects_endpoint_directions(
                (point, neighbor),
                source_direction=None,
                target_direction=target_direction,
            ):
                continue
            next_bends = bends + int(bool(direction) and direction != next_direction)
            next_distance = distance + edge_distance
            next_hops = hops + 1
            score = (next_bends, next_distance, next_hops)
            state = (neighbor, next_direction)
            if score < best.get(state, (10**9, float("inf"), 10**9)):
                best[state] = score
                heappush(
                    queue,
                    (
                        next_bends,
                        next_distance,
                        next_hops,
                        (*path, neighbor),
                        neighbor,
                        next_direction,
                    ),
                )
    return None


def prepare_local_svg_connection_patch(
    request: LocalSvgConnectionRequest,
    *,
    dialect: SvgDocumentDialect,
) -> LocalSvgConnectionFragment:
    """Prepare one orthogonal, business-metadata-free ``ConnLine`` polyline."""

    if not isinstance(request, LocalSvgConnectionRequest):
        raise TypeError("request must be a LocalSvgConnectionRequest")
    if not isinstance(dialect, SvgDocumentDialect):
        raise TypeError("dialect must be a SvgDocumentDialect")

    source = _point(request.source_port, field="source_port")
    target = _point(request.target_port, field="target_port")
    source_direction = _cardinal_direction(
        request.source_direction, field="source_direction"
    )
    target_direction = _cardinal_direction(
        request.target_direction, field="target_direction"
    )
    endpoint_stub_length = _finite_number(
        request.endpoint_stub_length, field="endpoint_stub_length"
    )
    if endpoint_stub_length <= 0.0:
        raise ValueError("endpoint_stub_length must be positive")
    if (
        abs(target[0] - source[0]) <= _EPSILON
        and abs(target[1] - source[1]) <= _EPSILON
    ):
        raise ValueError("source_port and target_port define a zero-length connection")

    clearance = _finite_number(request.clearance, field="clearance")
    if clearance < 0.0:
        raise ValueError("clearance must not be negative")
    raw_obstacles = tuple(
        _bounds(value, field=f"obstacle_bounds[{index}]")
        for index, value in enumerate(request.obstacle_bounds)
    )
    obstacles = tuple(
        _inflate_bounds(bounds, clearance) for bounds in raw_obstacles
    )
    canvas: Bounds | None = None
    if request.view_box is not None:
        view_x, view_y, view_width, view_height = _view_box(
            request.view_box, field="view_box"
        )
        canvas = (view_x, view_y, view_x + view_width, view_y + view_height)
    if canvas is not None and (
        not _point_in_bounds(source, canvas) or not _point_in_bounds(target, canvas)
    ):
        raise ValueError("source_port and target_port must be inside view_box")
    if any(
        _point_in_bounds_interior(endpoint, obstacle)
        for endpoint in (source, target)
        for obstacle in obstacles
    ):
        raise ValueError(
            "source_port and target_port must be outside obstacle clearance interiors"
        )

    routing_source = _offset_point(
        source, source_direction, endpoint_stub_length
    )
    routing_target = _offset_point(
        target, target_direction, endpoint_stub_length
    )

    def complete_route(candidate: Sequence[Point]) -> tuple[Point, ...]:
        return _complete_directed_route(
            candidate,
            source_port=source,
            target_port=target,
            source_direction=source_direction,
            target_direction=target_direction,
        )

    def candidate_is_valid(candidate: Sequence[Point]) -> bool:
        try:
            _validate_orthogonal(candidate, field="connection route")
        except ValueError:
            return False
        return _route_respects_endpoint_directions(
            candidate,
            source_direction=source_direction,
            target_direction=target_direction,
        ) and _route_is_clear(
            complete_route(candidate), obstacles=obstacles, canvas=canvas
        )

    preferred = tuple(
        _point(point, field=f"preferred_points[{index}]")
        for index, point in enumerate(request.preferred_points)
    )
    if preferred:
        core_route = (routing_source, *preferred, routing_target)
        route = complete_route(core_route)
        _validate_orthogonal(route, field="connection route")
        if not _route_respects_endpoint_directions(
            core_route,
            source_direction=source_direction,
            target_direction=target_direction,
        ):
            raise ValueError(
                "preferred connection route violates an endpoint outward direction"
            )
        if not _route_is_clear(route, obstacles=obstacles, canvas=canvas):
            raise ValueError(
                "preferred connection route crosses an obstacle clearance interior "
                "or leaves view_box"
            )
    else:
        candidates: list[tuple[Point, ...]] = []
        if (
            abs(routing_target[0] - routing_source[0]) <= _EPSILON
            or abs(routing_target[1] - routing_source[1]) <= _EPSILON
        ):
            candidates.append((routing_source, routing_target))
        else:
            candidates.extend(
                (
                    (
                        routing_source,
                        (routing_target[0], routing_source[1]),
                        routing_target,
                    ),
                    (
                        routing_source,
                        (routing_source[0], routing_target[1]),
                        routing_target,
                    ),
                )
            )
        core_route = next(
            (
                candidate
                for candidate in candidates
                if candidate_is_valid(candidate)
            ),
            (),
        )
        extra_x_values: list[float] = []
        extra_y_values: list[float] = []
        for anchor, direction in (
            (routing_source, source_direction),
            (routing_target, target_direction),
        ):
            if direction is None:
                continue
            if abs(direction[0]) > _EPSILON:
                extra_y_values.extend(
                    (
                        anchor[1] - endpoint_stub_length,
                        anchor[1] + endpoint_stub_length,
                    )
                )
            else:
                extra_x_values.extend(
                    (
                        anchor[0] - endpoint_stub_length,
                        anchor[0] + endpoint_stub_length,
                    )
                )
        if not core_route:
            core_route = next(
                (
                    candidate
                    for candidate in _side_detour_candidates(
                        routing_source,
                        routing_target,
                        obstacles=obstacles,
                        canvas=canvas,
                        extra_x_values=extra_x_values,
                        extra_y_values=extra_y_values,
                    )
                    if candidate_is_valid(candidate)
                ),
                (),
            )
        if not core_route:
            core_route = _sparse_orthogonal_route(
                routing_source,
                routing_target,
                obstacles=obstacles,
                canvas=canvas,
                source_direction=source_direction,
                target_direction=target_direction,
            ) or ()
        if not core_route or not candidate_is_valid(core_route):
            raise ValueError("no obstacle-free orthogonal connection route is available")
        route = complete_route(core_route)
        _validate_orthogonal(route, field="connection route")

    rule = parameterized_symbol_rule("connection_line")
    polyline = ET.Element(
        _tag(dialect, "polyline"),
        {
            "class": "gridsketch-local-svg-patch gridsketch-local-connection-line",
            "points": " ".join(
                f"{_format_number(x)},{_format_number(y)}" for x, y in route
            ),
        },
    )
    return LocalSvgConnectionFragment(
        definition_elements=(_local_style_element(dialect),),
        drawing_elements=(polyline,),
        route_points=route,
        library_version=STANDARD_SYMBOL_LIBRARY_VERSION,
        rule_id=rule.rule_id,
    )


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _placement_candidates(
    preferred: Point,
    *,
    bounds: ViewBox,
    step_x: float,
    step_y: float,
    occupied: Sequence[Point],
    forbidden_bounds: Sequence[Bounds],
) -> tuple[Point, ...]:
    minimum_x, minimum_y, maximum_x, maximum_y = bounds
    clamped = (
        _clamp(preferred[0], minimum_x, maximum_x),
        _clamp(preferred[1], minimum_y, maximum_y),
    )
    values: list[Point] = [clamped]
    for occupied_x, occupied_y in occupied:
        values.extend(
            (
                (_clamp(occupied_x - step_x, minimum_x, maximum_x), clamped[1]),
                (_clamp(occupied_x + step_x, minimum_x, maximum_x), clamped[1]),
                (clamped[0], _clamp(occupied_y - step_y, minimum_y, maximum_y)),
                (clamped[0], _clamp(occupied_y + step_y, minimum_y, maximum_y)),
            )
        )

    critical_x = {minimum_x, maximum_x, clamped[0]}
    critical_y = {minimum_y, maximum_y, clamped[1]}
    for obstacle in forbidden_bounds:
        if minimum_x <= obstacle[0] <= maximum_x:
            critical_x.add(obstacle[0])
        if minimum_x <= obstacle[2] <= maximum_x:
            critical_x.add(obstacle[2])
        if minimum_y <= obstacle[1] <= maximum_y:
            critical_y.add(obstacle[1])
        if minimum_y <= obstacle[3] <= maximum_y:
            critical_y.add(obstacle[3])
    ordered_x = sorted(critical_x)
    ordered_y = sorted(critical_y)
    critical_x.update(
        (left + right) / 2.0 for left, right in zip(ordered_x, ordered_x[1:])
    )
    critical_y.update(
        (lower + upper) / 2.0 for lower, upper in zip(ordered_y, ordered_y[1:])
    )

    def nearest_available(
        preferred_value: float,
        lower: float,
        upper: float,
        intervals: Sequence[tuple[float, float]],
    ) -> float | None:
        options = {_clamp(preferred_value, lower, upper), lower, upper}
        for interval_lower, interval_upper in intervals:
            options.update(
                (
                    _clamp(interval_lower, lower, upper),
                    _clamp(interval_upper, lower, upper),
                )
            )
        for value in sorted(options, key=lambda item: (abs(item - preferred_value), item)):
            if not any(
                interval_lower + _EPSILON < value < interval_upper - _EPSILON
                for interval_lower, interval_upper in intervals
            ):
                return value
        return None

    for x in sorted(critical_x, key=lambda value: (abs(value - preferred[0]), value)):
        blocked_y = tuple(
            (obstacle[1], obstacle[3])
            for obstacle in forbidden_bounds
            if obstacle[0] + _EPSILON < x < obstacle[2] - _EPSILON
        )
        y = nearest_available(
            preferred[1], minimum_y, maximum_y, blocked_y
        )
        if y is not None:
            values.append((x, y))
    for y in sorted(critical_y, key=lambda value: (abs(value - preferred[1]), value)):
        blocked_x = tuple(
            (obstacle[0], obstacle[2])
            for obstacle in forbidden_bounds
            if obstacle[1] + _EPSILON < y < obstacle[3] - _EPSILON
        )
        x = nearest_available(
            preferred[0], minimum_x, maximum_x, blocked_x
        )
        if x is not None:
            values.append((x, y))
    values.extend(
        (
            (minimum_x, minimum_y),
            (maximum_x, minimum_y),
            (minimum_x, maximum_y),
            (maximum_x, maximum_y),
            ((minimum_x + maximum_x) / 2.0, (minimum_y + maximum_y) / 2.0),
        )
    )
    unique: list[Point] = []
    seen: set[Point] = set()
    for candidate in values:
        normalized = (round(candidate[0], 9), round(candidate[1], 9))
        if normalized not in seen:
            seen.add(normalized)
            unique.append(candidate)
    return tuple(unique)


def choose_local_svg_placement(request: LocalSvgPlacementRequest) -> LocalSvgPlacement:
    """Choose an in-bounds anchor whose whole glyph avoids occupied geometry."""

    if not isinstance(request, LocalSvgPlacementRequest):
        raise TypeError("request must be a LocalSvgPlacementRequest")
    if not str(request.instance_id).strip():
        raise ValueError("instance_id must not be empty")
    view_x, view_y, view_width, view_height = _view_box(
        request.view_box, field="view_box"
    )
    preferred = _point(request.preferred_anchor, field="preferred_anchor")
    neighbors = tuple(
        _point(value, field=f"neighbor_anchors[{index}]")
        for index, value in enumerate(request.neighbor_anchors)
    )
    occupied = tuple(
        _point(value, field=f"occupied_anchors[{index}]")
        for index, value in enumerate(request.occupied_anchors)
    )
    occupied_rectangles = tuple(
        _bounds(value, field=f"occupied_bounds[{index}]")
        for index, value in enumerate(request.occupied_bounds)
    )
    glyph_width = _finite_number(request.glyph_width, field="glyph_width")
    glyph_height = _finite_number(request.glyph_height, field="glyph_height")
    clearance = _finite_number(request.clearance, field="clearance")
    if glyph_width <= 0.0 or glyph_height <= 0.0:
        raise ValueError("glyph_width and glyph_height must be positive")
    if clearance < 0.0:
        raise ValueError("clearance must not be negative")
    half_width = glyph_width / 2.0
    half_height = glyph_height / 2.0
    minimum_x = view_x + half_width
    maximum_x = view_x + view_width - half_width
    minimum_y = view_y + half_height
    maximum_y = view_y + view_height - half_height
    if request.containing_bounds is not None:
        containing = _bounds(request.containing_bounds, field="containing_bounds")
        minimum_x = max(minimum_x, containing[0] + half_width)
        maximum_x = min(maximum_x, containing[2] - half_width)
        minimum_y = max(minimum_y, containing[1] + half_height)
        maximum_y = min(maximum_y, containing[3] - half_height)
    if minimum_x > maximum_x or minimum_y > maximum_y:
        raise ValueError("glyph does not fit inside view_box and containing_bounds")

    legacy_rectangles = tuple(
        (
            anchor[0] - half_width,
            anchor[1] - half_height,
            anchor[0] + half_width,
            anchor[1] + half_height,
        )
        for anchor in occupied
    )
    forbidden_bounds = tuple(
        (
            obstacle[0] - half_width - clearance,
            obstacle[1] - half_height - clearance,
            obstacle[2] + half_width + clearance,
            obstacle[3] + half_height + clearance,
        )
        for obstacle in (*legacy_rectangles, *occupied_rectangles)
    )

    step_x = max(glyph_width + clearance, 1.0)
    step_y = max(glyph_height + clearance, 1.0)
    clamped = (min(max(preferred[0], minimum_x), maximum_x),
               min(max(preferred[1], minimum_y), maximum_y))
    if not any(_point_in_bounds_interior(clamped, obstacle) for obstacle in forbidden_bounds):
        return LocalSvgPlacement(clamped, "preferred" if clamped == preferred else "boundary_clamp", 0)
    # Most repairs need only step outside the object covering their seed.
    # Do not enumerate the whole drawing's two-dimensional free-space cells
    # before trying these nearby one-axis moves.
    nearby = set()
    for left, top, right, bottom in forbidden_bounds:
        if top <= clamped[1] <= bottom:
            nearby.update(((max(minimum_x, min(maximum_x, left)), clamped[1]),
                           (max(minimum_x, min(maximum_x, right)), clamped[1])))
        if left <= clamped[0] <= right:
            nearby.update(((clamped[0], max(minimum_y, min(maximum_y, top))),
                           (clamped[0], max(minimum_y, min(maximum_y, bottom)))))
    for index, candidate in enumerate(sorted(nearby, key=lambda p: (
            abs(p[0] - clamped[0]) + abs(p[1] - clamped[1]), p)), start=1):
        if not any(_point_in_bounds_interior(candidate, obstacle) for obstacle in forbidden_bounds):
            return LocalSvgPlacement(candidate, "collision_avoidance", index)
    candidates = _placement_candidates(
        preferred,
        bounds=(minimum_x, minimum_y, maximum_x, maximum_y),
        step_x=step_x,
        step_y=step_y,
        occupied=occupied,
        forbidden_bounds=forbidden_bounds,
    )

    def collides(candidate: Point) -> bool:
        return any(
            _point_in_bounds_interior(candidate, obstacle)
            for obstacle in forbidden_bounds
        )

    available = [
        (index, candidate)
        for index, candidate in enumerate(candidates)
        if not collides(candidate)
    ]
    if not available:
        raise ValueError(
            f"no collision-free local placement is available for {request.instance_id!r}"
        )

    def rank(item: tuple[int, Point]) -> tuple[float, float, int]:
        index, candidate = item
        preferred_distance = abs(candidate[0] - preferred[0]) + abs(
            candidate[1] - preferred[1]
        )
        neighbor_distance = sum(
            abs(candidate[0] - neighbor[0]) + abs(candidate[1] - neighbor[1])
            for neighbor in neighbors
        )
        return preferred_distance, neighbor_distance, index

    candidate_index, anchor = min(available, key=rank)
    preferred_inside = (
        minimum_x <= preferred[0] <= maximum_x
        and minimum_y <= preferred[1] <= maximum_y
    )
    if candidate_index == 0 and preferred_inside:
        method = "preferred"
    elif candidate_index == 0:
        method = "boundary_clamp"
    else:
        method = "collision_avoidance"
    return LocalSvgPlacement(anchor=anchor, method=method, candidate_index=candidate_index)


__all__ = [
    "LocalSvgConnectionFragment",
    "LocalSvgConnectionRequest",
    "LocalSvgGlyphRequest",
    "LocalSvgPatchFragment",
    "LocalSvgPlacement",
    "LocalSvgPlacementRequest",
    "LocalSvgRoute",
    "SvgDocumentDialect",
    "choose_local_svg_placement",
    "detect_svg_document_dialect",
    "prepare_local_svg_connection_patch",
    "prepare_local_svg_patch",
]
