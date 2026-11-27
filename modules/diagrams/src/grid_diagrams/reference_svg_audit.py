"""Audit-only inventory of one domain reference SVG.

The reference SVG is observational evidence.  This module deliberately has no
dependency on DiagramSpec, DisplayGraph, layout, or rendering code, so its
output cannot flow back into diagram generation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping
import xml.etree.ElementTree as ET


REFERENCE_SVG_INVENTORY_SCHEMA_VERSION = 1
PARSE_OK = "ok"
PARSE_MISSING = "missing"
PARSE_INVALID = "invalid"
PARSE_UNSAFE = "unsafe"
CONTAINMENT_NONE = "none"
CONTAINMENT_UNIQUE = "unique"
CONTAINMENT_AMBIGUOUS = "ambiguous"
CONTAINMENT_OUTSIDE = "outside"
ORIENTATION_HORIZONTAL = "horizontal"
ORIENTATION_VERTICAL = "vertical"
ORIENTATION_DIAGONAL = "diagonal"
ORIENTATION_AMBIGUOUS = "ambiguous"
ORIENTATION_UNSUPPORTED = "unsupported"
ORIENTATION_UNKNOWN = "unknown"
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
_UNSAFE_XML = re.compile(
    rb"<!\s*(?:DOCTYPE|ENTITY)|<\s*(?:script|foreignObject|iframe|object|embed)\b",
    re.IGNORECASE,
)
_EXTERNAL_SCHEME_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")


def _local_name(value: str) -> str:
    return value.rsplit("}", 1)[-1].rsplit(":", 1)[-1]


def _attrs(element: ET.Element) -> dict[str, str]:
    return {_local_name(str(key)): str(value) for key, value in element.attrib.items()}


def _attr(attrs: Mapping[str, str], name: str, default: str = "") -> str:
    wanted = name.casefold()
    for key, value in attrs.items():
        if key.casefold() == wanted:
            return str(value)
    return default


def _element_attr(element: ET.Element, name: str, default: str = "") -> str:
    return _attr(_attrs(element), name, default)


def _unsafe_tree_reason(root: ET.Element) -> str | None:
    """Reject active or external content before treating XML as evidence."""

    for element in root.iter():
        name = _local_name(str(element.tag)).casefold()
        if name in {"script", "foreignobject", "iframe", "object", "embed"}:
            return f"unsafe_element:{name}"
        for raw_name, raw_value in element.attrib.items():
            attr_name = _local_name(str(raw_name)).casefold()
            value = str(raw_value).strip()
            if attr_name.startswith("on"):
                return f"unsafe_event_attribute:{attr_name}"
            if attr_name in {"href", "src"} and value and not value.startswith("#"):
                if _EXTERNAL_SCHEME_RE.match(value) or not value.startswith("/"):
                    return f"unsafe_external_reference:{attr_name}"
            if "javascript:" in value.casefold():
                return "unsafe_javascript_reference"
    return None


def _frozen_map(values: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(values))


def _json_value(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class ReferenceSvgObject:
    object_id: str
    object_name: str | None
    psr_type: str | None
    group_id: str | None
    layer_id: str | None
    layer_refs: tuple[str, ...]
    use_hrefs: tuple[str, ...]
    transform_texts: tuple[str, ...]
    bbox: tuple[float, float, float, float] | None
    center: tuple[float, float] | None
    glink_refs: tuple[str, ...]
    containment_status: str
    containing_room_ids: tuple[str, ...]
    orientation: str = ORIENTATION_UNKNOWN
    labels: tuple[str, ...] = ()

    @property
    def glyph_family(self) -> str | None:
        if not self.use_hrefs:
            return None
        return self.use_hrefs[0].lstrip("#").split("_", 1)[0] or None

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "object_name": self.object_name,
            "psr_type": self.psr_type,
            "group_id": self.group_id,
            "layer_id": self.layer_id,
            "layer_refs": list(self.layer_refs),
            "use_hrefs": list(self.use_hrefs),
            "glyph_family": self.glyph_family,
            "transform_texts": list(self.transform_texts),
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "center": list(self.center) if self.center is not None else None,
            "glink_refs": list(self.glink_refs),
            "containment_status": self.containment_status,
            "containing_room_ids": list(self.containing_room_ids),
            "orientation": self.orientation,
            "labels": list(self.labels),
        }

    @property
    def object_id_value(self) -> str:
        """Compatibility spelling for callers that avoid bare ``id`` names."""

        return self.object_id

    @property
    def parent_g_id(self) -> str | None:
        return self.group_id

    @property
    def use_href(self) -> str:
        return self.use_hrefs[0] if self.use_hrefs else ""

    @property
    def transform(self) -> str:
        return self.transform_texts[0] if self.transform_texts else ""

    @property
    def station_containment(self) -> str:
        return self.containment_status

    @property
    def containing_station_ids(self) -> tuple[str, ...]:
        return self.containing_room_ids


ReferenceSvgObjectOccurrence = ReferenceSvgObject


@dataclass(frozen=True)
class ReferenceSvgLabel:
    """A visible text label observed in a reference drawing."""

    text: str
    object_id: str | None = None
    group_id: str | None = None
    transform: str = ""
    bbox: tuple[float, float, float, float] | None = None
    center: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "object_id": self.object_id,
            "group_id": self.group_id,
            "transform": self.transform,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "center": list(self.center) if self.center is not None else None,
        }


@dataclass(frozen=True)
class ReferenceSvgRoom:
    object_id: str
    object_name: str | None
    psr_type: str | None
    layer_id: str | None
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    group_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "object_name": self.object_name,
            "psr_type": self.psr_type,
            "layer_id": self.layer_id,
            "group_id": self.group_id,
            "bbox": list(self.bbox),
            "center": list(self.center),
        }

    @property
    def station_id(self) -> str:
        return self.object_id

    @property
    def container_id(self) -> str:
        return self.object_id

    @property
    def parent_g_id(self) -> str | None:
        return self.group_id

    @property
    def layer(self) -> str | None:
        return self.layer_id


ReferenceSvgStationContainer = ReferenceSvgRoom


@dataclass(frozen=True)
class ReferenceSvgInventory:
    schema_version: int
    parse_status: str
    source_name: str
    objects: tuple[ReferenceSvgObject, ...]
    objects_by_id: Mapping[str, tuple[ReferenceSvgObject, ...]]
    rooms: Mapping[str, ReferenceSvgRoom]
    duplicate_object_ids: tuple[str, ...]
    glink_records: tuple[tuple[str, str], ...]
    diagnostics: tuple[str, ...]
    feeder_name: str = ""
    labels: tuple[ReferenceSvgLabel, ...] = ()

    @property
    def source_file(self) -> str:
        """The source path/name retained by the caller-facing inventory."""

        return self.source_name

    @property
    def object_occurrences(self) -> tuple[ReferenceSvgObject, ...]:
        return self.objects

    @property
    def station_containers(self) -> Mapping[str, ReferenceSvgRoom]:
        return self.rooms

    @property
    def stations(self) -> tuple[ReferenceSvgRoom, ...]:
        return tuple(self.rooms.values())

    @property
    def station_records(self) -> tuple[ReferenceSvgRoom, ...]:
        return self.stations

    @property
    def label_records(self) -> tuple[ReferenceSvgLabel, ...]:
        return self.labels

    def occurrences(self, object_id: str) -> tuple[ReferenceSvgObject, ...]:
        return self.objects_by_id.get(str(object_id), ())

    def unique_object(self, object_id: str) -> ReferenceSvgObject | None:
        occurrences = self.occurrences(object_id)
        return occurrences[0] if len(occurrences) == 1 else None

    def containment(self, object_id: str) -> tuple[str, tuple[str, ...]]:
        occurrences = self.occurrences(object_id)
        if not occurrences:
            return ("none", ())
        if str(object_id) in self.rooms:
            return (CONTAINMENT_NONE, ())
        if len(occurrences) == 1 and occurrences[0].containment_status == CONTAINMENT_NONE:
            return (CONTAINMENT_NONE, ())
        room_ids = tuple(
            sorted(
                {
                    room_id
                    for occurrence in occurrences
                    for room_id in occurrence.containing_room_ids
                }
            )
        )
        if len(occurrences) != 1 or len(room_ids) > 1:
            return (CONTAINMENT_AMBIGUOUS, room_ids)
        if len(room_ids) == 1:
            return (CONTAINMENT_UNIQUE, room_ids)
        return (CONTAINMENT_OUTSIDE if self.rooms else CONTAINMENT_NONE, ())

    @property
    def glink_references(self) -> Mapping[str, tuple[str, ...]]:
        by_owner: dict[str, set[str]] = {}
        for owner, target in self.glink_records:
            by_owner.setdefault(owner, set()).add(target)
        return MappingProxyType(
            {owner: tuple(sorted(targets)) for owner, targets in sorted(by_owner.items())}
        )

    @property
    def object_stats(self) -> Mapping[str, int]:
        counts: dict[str, int] = {}
        occurrences = {item.object_id: 0 for item in self.objects}
        for item in self.objects:
            occurrences[item.object_id] += 1
        counts["occurrence_count"] = len(self.objects)
        counts["unique_object_count"] = len(occurrences)
        counts["duplicate_object_count"] = sum(value > 1 for value in occurrences.values())
        counts["duplicate_occurrence_count"] = sum(max(value - 1, 0) for value in occurrences.values())
        counts["objects_with_bbox"] = sum(item.bbox is not None for item in self.objects)
        counts["objects_with_center"] = sum(item.center is not None for item in self.objects)
        counts["label_count"] = sum(bool(item.labels) for item in self.objects)
        for status in (CONTAINMENT_NONE, CONTAINMENT_UNIQUE, CONTAINMENT_AMBIGUOUS, CONTAINMENT_OUTSIDE):
            counts[f"station_{status}_count"] = sum(
                item.containment_status == status for item in self.objects
            )
        return MappingProxyType(counts)

    @property
    def station_stats(self) -> Mapping[str, int]:
        return MappingProxyType(
            {
                "container_count": len(self.rooms),
                "containers_with_bbox": sum(item.bbox is not None for item in self.rooms.values()),
                "containers_with_center": sum(item.center is not None for item in self.rooms.values()),
                "contained_object_occurrence_count": sum(
                    item.containment_status in {CONTAINMENT_UNIQUE, CONTAINMENT_AMBIGUOUS}
                    for item in self.objects
                ),
            }
        )

    @property
    def statistics(self) -> Mapping[str, Mapping[str, int]]:
        return MappingProxyType({"objects": self.object_stats, "stations": self.station_stats})

    @property
    def stats(self) -> Mapping[str, Mapping[str, int]]:
        return self.statistics

    def to_dict(self) -> dict[str, Any]:
        containment_counts = {key: 0 for key in ("unique", "ambiguous", "outside")}
        for item in self.objects:
            containment_counts[item.containment_status] = (
                containment_counts.get(item.containment_status, 0) + 1
            )
        return {
            "schema_version": self.schema_version,
            "parse_status": self.parse_status,
            "source_name": self.source_name,
            "source_file": self.source_file,
            "feeder_name": self.feeder_name,
            "object_occurrence_count": len(self.objects),
            "unique_object_id_count": len(self.objects_by_id),
            "room_count": len(self.rooms),
            "duplicate_object_ids": list(self.duplicate_object_ids),
            "containment_status_counts": containment_counts,
            "glink_record_count": len(self.glink_records),
            "objects": [item.to_dict() for item in self.objects],
            "rooms": {key: value.to_dict() for key, value in self.rooms.items()},
            "glink_records": [list(item) for item in self.glink_records],
            "glink_references": {
                key: list(value) for key, value in self.glink_references.items()
            },
            "object_stats": dict(self.object_stats),
            "station_stats": dict(self.station_stats),
            "labels": [item.to_dict() for item in self.labels],
            "diagnostics": list(self.diagnostics),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            _json_value(self.to_dict()),
            ensure_ascii=False,
            indent=indent,
            sort_keys=True,
            allow_nan=False,
        )


_Matrix = tuple[float, float, float, float, float, float]
_IDENTITY: _Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mul(left: _Matrix, right: _Matrix) -> _Matrix:
    a, b, c, d, e, f = left
    g, h, i, j, k, l = right
    return (
        a * g + c * h,
        b * g + d * h,
        a * i + c * j,
        b * i + d * j,
        a * k + c * l + e,
        b * k + d * l + f,
    )


def _transform_matrix(text: str | None) -> tuple[_Matrix, bool]:
    if not text:
        return (_IDENTITY, True)
    matrix = _IDENTITY
    try:
        for match in _TRANSFORM.finditer(text):
            name = match.group(1).casefold()
            values = [float(value) for value in _NUMBER.findall(match.group(2))]
            if name == "matrix" and len(values) == 6:
                part = tuple(values)  # type: ignore[assignment]
            elif name == "translate" and len(values) in {1, 2}:
                part = (1.0, 0.0, 0.0, 1.0, values[0], values[1] if len(values) == 2 else 0.0)
            elif name == "scale" and len(values) in {1, 2}:
                part = (values[0], 0.0, 0.0, values[-1], 0.0, 0.0)
            elif name == "rotate" and len(values) in {1, 3}:
                radians = math.radians(values[0])
                rotate = (math.cos(radians), math.sin(radians), -math.sin(radians), math.cos(radians), 0.0, 0.0)
                if len(values) == 3:
                    cx, cy = values[1], values[2]
                    part = _mul(_mul((1.0, 0.0, 0.0, 1.0, cx, cy), rotate), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
                else:
                    part = rotate
            elif name == "skewx" and len(values) == 1:
                part = (1.0, 0.0, math.tan(math.radians(values[0])), 1.0, 0.0, 0.0)
            elif name == "skewy" and len(values) == 1:
                part = (1.0, math.tan(math.radians(values[0])), 0.0, 1.0, 0.0, 0.0)
            else:
                return (_IDENTITY, False)
            if not all(math.isfinite(value) for value in part):
                return (_IDENTITY, False)
            matrix = _mul(matrix, part)
    except (OverflowError, ValueError):
        return (_IDENTITY, False)
    if not _TRANSFORM.search(text) or re.sub(r"[\s,]", "", _TRANSFORM.sub("", text)):
        return (_IDENTITY, False)
    return (matrix, True)


def _point(matrix: _Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = matrix
    return (a * x + c * y + e, b * x + d * y + f)


def _geometry_points(element: ET.Element) -> tuple[tuple[float, float], ...]:
    name = _local_name(str(element.tag)).casefold()
    attrs = {key.casefold(): value for key, value in _attrs(element).items()}
    try:
        if name in {"use", "text"} and "x" in attrs and "y" in attrs:
            return ((float(attrs["x"]), float(attrs["y"])),)
        if name == "circle" and "cx" in attrs and "cy" in attrs:
            cx, cy = float(attrs["cx"]), float(attrs["cy"])
            radius = float(attrs.get("r", "0"))
            return ((cx - radius, cy - radius), (cx + radius, cy + radius))
        if name == "ellipse" and "cx" in attrs and "cy" in attrs:
            cx, cy = float(attrs["cx"]), float(attrs["cy"])
            rx, ry = float(attrs.get("rx", "0")), float(attrs.get("ry", "0"))
            return ((cx - rx, cy - ry), (cx + rx, cy + ry))
        if name == "rect" and all(key in attrs for key in ("x", "y", "width", "height")):
            x, y = float(attrs["x"]), float(attrs["y"])
            width, height = float(attrs["width"]), float(attrs["height"])
            return ((x, y), (x + width, y), (x + width, y + height), (x, y + height))
        if name == "line" and all(key in attrs for key in ("x1", "y1", "x2", "y2")):
            return ((float(attrs["x1"]), float(attrs["y1"])), (float(attrs["x2"]), float(attrs["y2"])))
        if name in {"polyline", "polygon"}:
            values = [float(value) for value in _NUMBER.findall(attrs.get("points", ""))]
            return tuple(zip(values[0::2], values[1::2]))
    except (KeyError, ValueError):
        return ()
    return ()


def _element_text(element: ET.Element) -> str:
    return "".join(element.itertext()).strip()


def _orientation(
    transforms: Iterable[str],
    bbox: tuple[float, float, float, float] | None,
) -> str:
    """Return a coarse visual orientation without making topology claims."""

    matrices: list[_Matrix] = []
    for text in transforms:
        matrix, ok = _transform_matrix(text)
        if not ok:
            return ORIENTATION_UNSUPPORTED
        matrices.append(matrix)
    matrix = _IDENTITY
    for part in matrices:
        matrix = _mul(matrix, part)
    a, b, c, d, _e, _f = matrix
    determinant = a * d - b * c
    if not all(math.isfinite(value) for value in matrix) or abs(determinant) < 1e-12:
        return ORIENTATION_AMBIGUOUS
    angle = math.degrees(math.atan2(b, a)) % 180.0
    if abs(angle) < 1e-7 or abs(angle - 180.0) < 1e-7:
        if bbox is None:
            return ORIENTATION_UNKNOWN
        width = abs(bbox[2] - bbox[0])
        height = abs(bbox[3] - bbox[1])
        if width < 1e-9 and height < 1e-9:
            return ORIENTATION_UNKNOWN
        if width > height * 1.000001:
            return ORIENTATION_HORIZONTAL
        if height > width * 1.000001:
            return ORIENTATION_VERTICAL
        return ORIENTATION_AMBIGUOUS
    if abs(angle - 90.0) < 1e-7:
        return ORIENTATION_VERTICAL
    return ORIENTATION_DIAGONAL


def _group_labels(
    group: ET.Element,
    group_matrix: _Matrix,
) -> tuple[ReferenceSvgLabel, ...]:
    labels: list[ReferenceSvgLabel] = []
    group_id = _element_attr(group, "id") or None
    group_transform = _element_attr(group, "transform")
    for child in group:
        if _local_name(str(child.tag)).casefold() != "text":
            continue
        text = _element_text(child)
        if not text:
            continue
        local_transform, ok = _transform_matrix(_element_attr(child, "transform"))
        if not ok:
            local_transform = _IDENTITY
        matrix = _mul(group_matrix, local_transform)
        points = _geometry_points(child)
        transformed = tuple(_point(matrix, x, y) for x, y in points)
        bbox = None
        if transformed:
            xs = [item[0] for item in transformed]
            ys = [item[1] for item in transformed]
            bbox = (min(xs), min(ys), max(xs), max(ys))
        center = None if bbox is None else ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        object_id = _element_attr(child, "data-object-id") or _element_attr(child, "for") or None
        labels.append(
            ReferenceSvgLabel(
                text=text,
                object_id=object_id,
                group_id=group_id,
                transform=_element_attr(child, "transform") or group_transform,
                bbox=bbox,
                center=center,
            )
        )
    return tuple(labels)


def _group_observation(group: ET.Element) -> tuple[
    list[dict[str, str]], tuple[str, ...], tuple[str, ...], tuple[str, ...],
    tuple[float, float, float, float] | None, bool, tuple[ReferenceSvgLabel, ...]
]:
    psrs: list[dict[str, str]] = []
    layer_refs: set[str] = set()
    glinks: set[str] = set()
    hrefs: list[str] = []
    transforms: list[str] = []
    points: list[tuple[float, float]] = []
    transform_ok = True
    group_matrix, ok = _transform_matrix(_element_attr(group, "transform"))
    transform_ok = transform_ok and ok
    if _element_attr(group, "transform"):
        transforms.append(_element_attr(group, "transform"))
    for child in list(group):
        name = _local_name(str(child.tag)).casefold()
        if name == "metadata":
            for item in child.iter():
                item_name = _local_name(str(item.tag)).casefold()
                attrs = _attrs(item)
                if item_name == "psr_ref" and _attr(attrs, "ObjectID"):
                    psrs.append(attrs)
                elif item_name == "layer_ref" and _attr(attrs, "ObjectName"):
                    layer_refs.add(_attr(attrs, "ObjectName"))
                elif item_name == "glink_ref" and _attr(attrs, "ObjectID"):
                    glinks.add(_attr(attrs, "ObjectID"))
            continue
        attrs = _attrs(child)
        if name == "use":
            href = _attr(attrs, "href")
            if href:
                hrefs.append(href)
        local_transform = _element_attr(child, "transform")
        local_matrix, ok = _transform_matrix(local_transform)
        transform_ok = transform_ok and ok
        if local_transform:
            transforms.append(local_transform)
        matrix = _mul(group_matrix, local_matrix)
        points.extend(_point(matrix, x, y) for x, y in _geometry_points(child))
    bbox = None
    if points:
        xs = [item[0] for item in points]
        ys = [item[1] for item in points]
        bbox = (min(xs), min(ys), max(xs), max(ys))
    labels = _group_labels(group, group_matrix)
    return (
        psrs,
        tuple(sorted(layer_refs)),
        tuple(sorted(glinks)),
        tuple(hrefs),
        bbox,
        transform_ok,
        labels,
    )


def _is_room(
    psr: Mapping[str, str],
    group: ET.Element | None = None,
    layer_refs: Iterable[str] = (),
) -> bool:
    """Recognise station containers conservatively from explicit SVG hints."""

    psr_type = _attr(psr, "PSRType").strip().casefold()
    object_name = _attr(psr, "ObjectName").strip().casefold()
    group_attrs = _attrs(group) if group is not None else {}
    classes = set(_attr(group_attrs, "class").casefold().split())
    group_hint = " ".join(
        (
            _attr(group_attrs, "id"),
            _attr(group_attrs, "data-station"),
            _attr(group_attrs, "data-station-id"),
            *tuple(str(item) for item in layer_refs),
        )
    ).casefold()
    return bool(
        psr_type.startswith("zf")
        or object_name.startswith(("站房", "变电站"))
        or "station" in classes
        or _attr(group_attrs, "data-station").casefold() in {"true", "1", "yes"}
        or "station" in group_hint
        or "substation" in group_hint
    )


def _groups_with_layer(
    root: ET.Element,
) -> Iterable[tuple[ET.Element, str | None]]:
    """Yield groups with their nearest enclosing model ``*_Layer`` id."""

    def walk(element: ET.Element, layer_id: str | None) -> Iterable[tuple[ET.Element, str | None]]:
        local = _local_name(str(element.tag)).casefold()
        next_layer = layer_id
        if local == "g":
            group_id = str(element.attrib.get("id", ""))
            if group_id.casefold().endswith("_layer"):
                next_layer = group_id
            yield (element, layer_id)
        for child in list(element):
            yield from walk(child, next_layer)

    yield from walk(root, None)


def build_reference_svg_inventory(
    source: str | Path,
    *,
    source_name: str | None = None,
    feeder_name: str = "",
) -> ReferenceSvgInventory:
    """Parse one SVG into immutable, JSON-safe, audit-only observations."""

    diagnostics: list[str] = []
    if isinstance(source, Path) or (isinstance(source, str) and "<" not in source):
        path = Path(source).expanduser().resolve()
        text = path.read_text(encoding="utf-8-sig")
        resolved_name = source_name or str(path)
    else:
        text = str(source)
        resolved_name = source_name or "inline.svg"
    if _UNSAFE_XML.search(text.encode("utf-8", errors="replace")):
        return ReferenceSvgInventory(
            schema_version=REFERENCE_SVG_INVENTORY_SCHEMA_VERSION,
            parse_status=PARSE_UNSAFE,
            source_name=resolved_name,
            objects=(),
            objects_by_id=_frozen_map({}),
            rooms=_frozen_map({}),
            duplicate_object_ids=(),
            glink_records=(),
            diagnostics=("unsafe_xml_content",),
            feeder_name=feeder_name,
        )
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, UnicodeError, ValueError) as exc:
        return ReferenceSvgInventory(
            schema_version=REFERENCE_SVG_INVENTORY_SCHEMA_VERSION,
            parse_status=PARSE_INVALID,
            source_name=resolved_name,
            objects=(),
            objects_by_id=_frozen_map({}),
            rooms=_frozen_map({}),
            duplicate_object_ids=(),
            glink_records=(),
            diagnostics=(f"xml_parse_error:{exc}",),
            feeder_name=feeder_name,
        )
    if _local_name(str(root.tag)).casefold() != "svg":
        return ReferenceSvgInventory(
            schema_version=REFERENCE_SVG_INVENTORY_SCHEMA_VERSION,
            parse_status=PARSE_INVALID,
            source_name=resolved_name,
            objects=(),
            objects_by_id=_frozen_map({}),
            rooms=_frozen_map({}),
            duplicate_object_ids=(),
            glink_records=(),
            diagnostics=("root_is_not_svg",),
            feeder_name=feeder_name,
        )
    unsafe_reason = _unsafe_tree_reason(root)
    if unsafe_reason is not None:
        return ReferenceSvgInventory(
            schema_version=REFERENCE_SVG_INVENTORY_SCHEMA_VERSION,
            parse_status=PARSE_UNSAFE,
            source_name=resolved_name,
            objects=(),
            objects_by_id=_frozen_map({}),
            rooms=_frozen_map({}),
            duplicate_object_ids=(),
            glink_records=(),
            diagnostics=(unsafe_reason,),
            feeder_name=feeder_name,
        )

    pending: list[dict[str, Any]] = []
    observed_labels: list[ReferenceSvgLabel] = []
    for group, layer_id in _groups_with_layer(root):
        (
            psrs,
            layer_refs,
            glinks,
            hrefs,
            bbox,
            transform_ok,
            labels,
        ) = _group_observation(group)
        observed_labels.extend(labels)
        if not transform_ok:
            diagnostics.append(f"unsupported_transform:{_element_attr(group, 'id')}")
        transforms = tuple(
            _element_attr(item, "transform")
            for item in list(group)
            if _element_attr(item, "transform")
        )
        if _element_attr(group, "transform"):
            transforms = (_element_attr(group, "transform"),) + transforms
        for psr in psrs:
            pending.append(
                {
                    "psr": psr,
                    "group": group,
                    "group_id": _element_attr(group, "id") or None,
                    "layer_id": layer_id,
                    "layer_refs": layer_refs,
                    "glinks": glinks,
                    "hrefs": hrefs,
                    "transforms": transforms,
                    "bbox": bbox,
                    "labels": labels,
                }
            )

    # Official Text_Layer groups identify their label by a ``TXT_`` PSR ID.
    # Keep the label occurrence in the audit inventory and associate it with
    # the corresponding physical PSR ID without treating the label as a
    # topology object.
    label_by_object: dict[str, list[str]] = {}
    for item in pending:
        object_id = _attr(item["psr"], "ObjectID")
        if not object_id.casefold().startswith("txt_"):
            continue
        target = object_id[4:]
        for label in item.get("labels", ()):
            if label.text:
                label_by_object.setdefault(target, []).append(label.text)
    if label_by_object:
        observed_labels = [
            replace(
                label,
                object_id=(
                    label.object_id
                    or next(
                        (
                            target
                            for target, values in label_by_object.items()
                            if label.text in values
                        ),
                        None,
                    )
                ),
            )
            for label in observed_labels
        ]

    room_candidates: dict[str, list[dict[str, Any]]] = {}
    for item in pending:
        psr = item["psr"]
        if (
            item["layer_id"] == "Substation_Layer"
            or _is_room(psr, item.get("group"), item["layer_refs"])
        ) and item["bbox"] is not None:
            room_candidates.setdefault(_attr(psr, "ObjectID"), []).append(item)
    rooms: dict[str, ReferenceSvgRoom] = {}
    for room_id, items in sorted(room_candidates.items()):
        boxes = [item["bbox"] for item in items]
        bbox = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
        psr = items[0]["psr"]
        rooms[room_id] = ReferenceSvgRoom(
            object_id=room_id,
            object_name=_attr(psr, "ObjectName") or None,
            psr_type=_attr(psr, "PSRType") or None,
            layer_id=items[0]["layer_id"],
            bbox=bbox,
            center=((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0),
            group_id=items[0]["group_id"],
        )

    objects: list[ReferenceSvgObject] = []
    for item in pending:
        psr = item["psr"]
        bbox = item["bbox"]
        center = None if bbox is None else ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
        object_id = _attr(psr, "ObjectID")
        is_room = _is_room(psr, item.get("group"), item["layer_refs"])
        containing: tuple[str, ...] = ()
        if not is_room and center is not None and rooms:
            containing = tuple(
                room_id
                for room_id, room in sorted(rooms.items())
                if room.bbox[0] <= center[0] <= room.bbox[2]
                and room.bbox[1] <= center[1] <= room.bbox[3]
            )
        if is_room or center is None or not rooms:
            status = CONTAINMENT_NONE
        else:
            status = CONTAINMENT_AMBIGUOUS if len(containing) > 1 else CONTAINMENT_UNIQUE if containing else CONTAINMENT_OUTSIDE
        objects.append(
            ReferenceSvgObject(
                object_id=object_id,
                object_name=_attr(psr, "ObjectName") or None,
                psr_type=_attr(psr, "PSRType") or None,
                group_id=item["group_id"],
                layer_id=item["layer_id"],
                layer_refs=item["layer_refs"],
                use_hrefs=item["hrefs"],
                transform_texts=item["transforms"],
                bbox=bbox,
                center=center,
                glink_refs=item["glinks"],
                containment_status=status,
                containing_room_ids=containing,
                orientation=_orientation(item["transforms"], bbox),
                labels=tuple(
                    dict.fromkeys(
                        [label.text for label in item["labels"]]
                        + label_by_object.get(object_id, [])
                    )
                ),
            )
        )
    by_id: dict[str, list[ReferenceSvgObject]] = {}
    for item in objects:
        by_id.setdefault(item.object_id, []).append(item)
    frozen_by_id = _frozen_map(
        {key: tuple(values) for key, values in sorted(by_id.items())}
    )
    duplicates = tuple(sorted(key for key, values in by_id.items() if len(values) > 1))
    glink_records = tuple(
        sorted(
            (item.object_id, target)
            for item in objects
            for target in item.glink_refs
        )
    )
    return ReferenceSvgInventory(
        schema_version=REFERENCE_SVG_INVENTORY_SCHEMA_VERSION,
        parse_status="ok",
        source_name=resolved_name,
        objects=tuple(objects),
        objects_by_id=frozen_by_id,
        rooms=_frozen_map(rooms),
        duplicate_object_ids=duplicates,
        glink_records=glink_records,
        diagnostics=tuple(sorted(set(diagnostics))),
        feeder_name=feeder_name or Path(resolved_name).stem,
        labels=tuple(observed_labels),
    )


def load_reference_svg(
    path: str | Path,
    *,
    feeder_name: str = "",
) -> ReferenceSvgInventory:
    """Load one model SVG path into the audit-only inventory.

    This convenience API always returns an inventory.  Missing/unreadable
    files are represented by a non-``ok`` status, which keeps an audit caller
    from accidentally turning a source-read failure into a generated diagram.
    """

    source_file = str(path)
    try:
        return build_reference_svg_inventory(
            Path(path),
            source_name=source_file,
            feeder_name=feeder_name,
        )
    except (OSError, ValueError, TypeError) as exc:
        return ReferenceSvgInventory(
            schema_version=REFERENCE_SVG_INVENTORY_SCHEMA_VERSION,
            parse_status=PARSE_MISSING,
            source_name=source_file,
            objects=(),
            objects_by_id=_frozen_map({}),
            rooms=_frozen_map({}),
            duplicate_object_ids=(),
            glink_records=(),
            diagnostics=(f"source_read_error:{exc}",),
            feeder_name=feeder_name,
        )


__all__ = [
    "REFERENCE_SVG_INVENTORY_SCHEMA_VERSION",
    "PARSE_OK",
    "PARSE_MISSING",
    "PARSE_INVALID",
    "PARSE_UNSAFE",
    "CONTAINMENT_NONE",
    "CONTAINMENT_UNIQUE",
    "CONTAINMENT_AMBIGUOUS",
    "CONTAINMENT_OUTSIDE",
    "ORIENTATION_HORIZONTAL",
    "ORIENTATION_VERTICAL",
    "ORIENTATION_DIAGONAL",
    "ORIENTATION_AMBIGUOUS",
    "ORIENTATION_UNSUPPORTED",
    "ORIENTATION_UNKNOWN",
    "ReferenceSvgInventory",
    "ReferenceSvgObject",
    "ReferenceSvgObjectOccurrence",
    "ReferenceSvgLabel",
    "ReferenceSvgRoom",
    "ReferenceSvgStationContainer",
    "build_reference_svg_inventory",
    "load_reference_svg",
]
