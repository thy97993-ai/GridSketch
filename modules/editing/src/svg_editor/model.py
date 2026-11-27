from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET

from .object_contract import describe_objects
from .entity_resolution import EntityResolver
from . import branch_layout, station_layout, station_style, local_insertion
from .label_application import apply_label_formats


XLINK = "http://www.w3.org/1999/xlink"
LINE_LAYERS = frozenset(
    {"connline_layer", "aclinesegment_layer", "busbarsection_layer"}
)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _numbers(value: str) -> list[float]:
    return [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", value)]


@dataclass
class Bounds:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)

    def contains(self, point: tuple[float, float], margin: float = 0.0) -> bool:
        x, y = point
        return self.left - margin <= x <= self.right + margin and self.top - margin <= y <= self.bottom + margin


@dataclass
class SvgRecord:
    uid: str
    element: ET.Element
    parent: ET.Element
    layer: str
    metadata: dict[str, str] = field(default_factory=dict)
    refs: list[str] = field(default_factory=list)
    aliases: set[str] = field(default_factory=set)
    bounds: Bounds | None = None
    instance_id: str = ""
    kind: str = "object"
    members: list[str] = field(default_factory=list)
    generated: bool = False
    aggregate: bool = False
    editable: bool = True
    edit_reason: str = ""
    properties: dict[str, object] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.metadata.get("ObjectName") or self.metadata.get("ObjectID") or self.uid

    @property
    def is_station(self) -> bool:
        return self.kind == "station" or "substation" in self.layer.lower() or self.metadata.get("PSRType", "").lower() == "zf01"

    @property
    def is_line(self) -> bool:
        return self.kind in {"line", "busbar", "connection"} or self.layer.lower() in LINE_LAYERS


@dataclass
class DeleteResult:
    """Transaction result: warnings may block; coded notices are informational."""
    deleted: list[str]
    rewired: list[tuple[str, str]]
    geometry_updates: int
    warnings: list[str]
    powered_components: int = 0
    orphan_components: int = 0
    notices: list[dict[str, str]] = field(default_factory=list)

    @property
    def messages(self) -> list[str]:
        """Display text; only ``warnings`` participate in failure decisions."""
        return [*self.warnings, *(notice["message"] for notice in self.notices)]


@dataclass
class StationDeletePlan:
    station_uid: str
    delete_uids: set[str]
    trimmed_uids: set[str]
    orphan_uids: set[str]
    powered_components: int
    orphan_components: int
    source_line_uids: set[str]
    protected_function_uids: set[str]


@dataclass
class TwoPortStationReconnectPlan:
    station_uid: str
    boundary_line_uids: tuple[str, str]
    outer_line_uids: tuple[str, str]
    helper_uids: set[str]


@dataclass
class AddResult:
    created: list[str]
    replaced_uid: str
    topology_checks: int
    warnings: list[str] = field(default_factory=list)


class CorridorSpaceError(ValueError):
    """A station can be created, but its feeder-side corridors are crowded.

    This is deliberately distinct from a topology error.  The UI can ask the
    user whether to accept a crossing explicitly; no global layout pass is
    invoked. All other validation errors remain fatal.
    """

    message = "所选直线段空间不足，无法在站房两侧保留不穿越容器的引出走廊"

    def __init__(self, message: str | None = None):
        super().__init__(message or self.message)


class SvgDocument:
    """Namespace-agnostic SVG XML model with transactional topology edits."""

    def __init__(self, tree: ET.ElementTree, source: Path | None = None):
        self.tree = tree
        self.source = source
        self.records: dict[str, SvgRecord] = {}
        self.alias_index: dict[str, str] = {}
        self._undo: list[bytes] = []
        self.rebuild_index()

    @classmethod
    def load(cls, path: str | Path) -> "SvgDocument":
        path = Path(path)
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            raise ValueError(f"SVG XML 解析失败：{exc}") from exc
        if local_name(tree.getroot().tag) != "svg":
            raise ValueError("文件根节点不是 SVG")
        return cls(tree, path)

    @classmethod
    def from_text(cls, text: str) -> "SvgDocument":
        return cls(ET.ElementTree(ET.fromstring(text)))

    def to_bytes(self) -> bytes:
        return ET.tostring(self.tree.getroot(), encoding="utf-8", xml_declaration=True)

    def to_display_bytes(self, minimum_stroke: float = 0.18) -> bytes:
        """Return a display-only SVG with hairlines/font fallbacks improved.

        The editable XML tree is not touched, so saving preserves source styles.
        """
        root = deepcopy(self.tree.getroot())
        self._expand_display_uses(root)
        for node in root.iter():
            if local_name(node.tag) == "style" and node.text:
                node.text = self._normalize_display_style_selectors(node.text)
            stroke_width = node.get("stroke-width")
            if stroke_width:
                try:
                    if float(stroke_width) < minimum_stroke:
                        node.set("stroke-width", f"{minimum_stroke:g}")
                except ValueError:
                    pass
            if local_name(node.tag) == "text" and node.get("font-family") in {"败转", "", None}:
                node.set("font-family", "Microsoft YaHei, SimSun, sans-serif")
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    @staticmethod
    def _normalize_display_style_selectors(css: str) -> str:
        """Escape decimal dots inside CSS class selectors for QtSvg.

        This operates on selector text immediately before a rule's opening
        brace, leaving declarations, element ``class`` attributes, and the
        editable source tree unchanged.
        """
        class_selector = re.compile(r"\.[A-Za-z_][\w-]*(?:\.\d+)+")
        selector_text = re.compile(r"[^{}]+(?=\{)")

        def normalize_selector(match: re.Match[str]) -> str:
            return class_selector.sub(
                lambda class_match: re.sub(
                    r"(?<=\d)\.(?=\d)", lambda _: r"\.", class_match.group(0)
                ),
                match.group(0),
            )

        return selector_text.sub(normalize_selector, css)

    def _expand_display_uses(self, root: ET.Element) -> None:
        """Inline symbol instances for QtSvg, which clips this dataset's symbols.

        The exporter uses centered negative symbol coordinates together with a
        positive-only viewBox. Browsers are lenient, while QtSvg clips many such
        ``use`` instances. Expansion removes that symbol viewport without
        changing the editable document.
        """
        symbols = {
            node.get("id", ""): node
            for node in root.iter()
            if local_name(node.tag) == "symbol" and node.get("id")
        }

        def expand_children(parent: ET.Element, in_defs: bool = False) -> None:
            for index, child in enumerate(list(parent)):
                tag = local_name(child.tag)
                if tag == "defs":
                    continue
                if tag != "use" or in_defs:
                    expand_children(child, in_defs)
                    continue
                href = child.get(f"{{{XLINK}}}href") or child.get("href") or next(
                    (value for key, value in child.attrib.items() if local_name(key) == "href"), ""
                )
                symbol = symbols.get(href.removeprefix("#"))
                if symbol is None:
                    continue
                namespace = child.tag.rsplit("}", 1)[0] + "}" if "}" in child.tag else ""
                replacement = ET.Element(f"{namespace}g")
                excluded = {"href", "x", "y", "width", "height", "transform"}
                for key, value in child.attrib.items():
                    if local_name(key) not in excluded:
                        replacement.set(key, value)
                x, y = child.get("x", "0"), child.get("y", "0")
                transforms = [child.get("transform", "").strip(), f"translate({x} {y})"]
                replacement.set("transform", " ".join(value for value in transforms if value))
                for symbol_child in symbol:
                    replacement.append(deepcopy(symbol_child))
                parent.remove(child)
                parent.insert(index, replacement)
                expand_children(replacement)

        expand_children(root)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(self.to_bytes())

    def rebuild_index(self) -> None:
        # Edits can add children without replacing the SVG root. Cached parent
        # links must follow the new tree for inherited styles and transforms.
        self._station_style_context = None
        self.records.clear()
        self.alias_index.clear()
        root = self.tree.getroot()
        parent_map = {child: parent for parent in root.iter() for child in parent}
        symbols = {
            node.get("id", ""): node
            for node in root.iter()
            if local_name(node.tag) == "symbol" and node.get("id")
        }
        element_by_id = {
            element.get("id", ""): element
            for element in root.iter()
            if element.get("id")
        }
        room_elements = {
            element.get("data-room-id", ""): element
            for element in root.iter()
            if "room-container" in element.get("class", "").split()
            and element.get("data-room-id")
        }
        bus_elements = {
            element.get("data-bus-id", ""): element
            for element in root.iter()
            if "station-bus-rail" in element.get("class", "").split()
            and element.get("data-bus-id")
        }
        descriptions = describe_objects(root)["objects"]
        alias_candidates: dict[str, list[tuple[str, bool]]] = {}
        for uid, description in descriptions.items():
            properties = dict(description.get("properties", {}))
            element = element_by_id.get(uid)
            if element is None and description.get("layer") == "room-containers":
                element = room_elements.get(str(properties.get("room_id", "")))
            if element is None and description.get("layer") == "station-bus-rails":
                element = bus_elements.get(str(properties.get("bus_id", "")))
            if element is None or element not in parent_map:
                continue
            business_id = description.get("business_id")
            name = str(description.get("name") or business_id or uid)
            metadata, legacy_refs = self._metadata(element)
            if business_id and not metadata.get("ObjectID"):
                metadata["ObjectID"] = str(business_id)
            if name and not metadata.get("ObjectName"):
                metadata["ObjectName"] = name
            members = [str(item) for item in description.get("members", [])]
            refs = legacy_refs or (members if description.get("generated") else [])
            aliases = {
                uid,
                str(description.get("instance_id") or uid),
            }
            if business_id:
                aliases.add(str(business_id))
            record = SvgRecord(
                uid=uid,
                element=element,
                parent=parent_map[element],
                layer=str(description.get("layer", "")),
                metadata=metadata,
                refs=refs,
                aliases=aliases,
                bounds=self._bounds(element, symbols),
                instance_id=str(description.get("instance_id") or uid),
                kind=str(description.get("kind", "object")),
                members=members,
                generated=bool(description.get("generated")),
                aggregate=bool(description.get("aggregate")),
                editable=bool(description.get("editable")),
                edit_reason=str(description.get("edit_reason", "")),
                properties=properties,
            )
            self.records[uid] = record
            for alias in aliases:
                alias_candidates.setdefault(alias, []).append((uid, record.generated))
        # A duplicate business id is intentionally not resolvable as an alias;
        # callers must use the exact DOM id or generated instance id.
        for alias, candidates in alias_candidates.items():
            if len(candidates) == 1:
                self.alias_index[alias] = candidates[0][0]
            elif all(not generated for _, generated in candidates):
                # Preserve the original layer-order overwrite behavior for
                # legacy SVGs, whose callers may rely on it.
                self.alias_index[alias] = candidates[-1][0]

    def _require_editable_record(self, uid: str) -> SvgRecord:
        record = self.records.get(uid) or self.record_for_alias(uid)
        if record is None:
            raise KeyError(uid)
        if not record.editable:
            raise ValueError(record.edit_reason or "所选图元当前仅支持查看")
        return record

    def _require_editable_document(self) -> None:
        if any(record.generated for record in self.records.values()):
            raise ValueError("生成图未携带编辑事务所需的双向 GLink 拓扑，当前仅支持查看")

    def _metadata(self, element: ET.Element) -> tuple[dict[str, str], list[str]]:
        values: dict[str, str] = {}
        refs: list[str] = []
        meta = next((node for node in element if local_name(node.tag) == "metadata"), None)
        if meta is None:
            return values, refs
        for node in meta.iter():
            name = local_name(node.tag)
            if name == "PSR_Ref":
                values.update(node.attrib)
            elif name == "Layer_Ref":
                values["Layer"] = node.get("ObjectName", "")
            elif name == "GLink_Ref" and node.get("ObjectID"):
                refs.append(node.get("ObjectID", ""))
        return values, refs

    def _bounds(
        self,
        group: ET.Element,
        symbols: dict[str, ET.Element],
    ) -> Bounds | None:
        return self._element_bounds(group, symbols, (1, 0, 0, 1, 0, 0))

    def _element_bounds(
        self,
        element: ET.Element,
        symbols: dict[str, ET.Element],
        inherited: tuple[float, float, float, float, float, float],
    ) -> Bounds | None:
        own = self._parse_transform(element.get("transform", ""))
        matrix = self._matrix_multiply(inherited, own)
        points: list[tuple[float, float]] = []
        tag = local_name(element.tag)
        if tag == "use":
            href = element.get(f"{{{XLINK}}}href") or element.get("href") or next(
                (value for key, value in element.attrib.items() if local_name(key) == "href"), ""
            )
            symbol = symbols.get(href.removeprefix("#"))
            if symbol is not None:
                x, y = float(element.get("x", 0)), float(element.get("y", 0))
                use_matrix = self._matrix_multiply(matrix, (1, 0, 0, 1, x, y))
                bounds = self._element_bounds(symbol, symbols, use_matrix)
                return bounds
        for node in [element]:
            tag = local_name(node.tag)
            if tag in {"polyline", "polygon"}:
                nums = _numbers(node.get("points", ""))
                points.extend(zip(nums[::2], nums[1::2]))
            elif tag == "line":
                points.extend([(float(node.get("x1", 0)), float(node.get("y1", 0))), (float(node.get("x2", 0)), float(node.get("y2", 0)))])
            elif tag in {"rect", "image"}:
                x, y = float(node.get("x", 0)), float(node.get("y", 0))
                w, h = float(node.get("width", 0)), float(node.get("height", 0))
                points.extend([(x, y), (x + w, y + h)])
            elif tag in {"circle", "ellipse"}:
                cx, cy = float(node.get("cx", 0)), float(node.get("cy", 0))
                rx = float(node.get("r", node.get("rx", 0)))
                ry = float(node.get("r", node.get("ry", 0)))
                points.extend([(cx - rx, cy - ry), (cx + rx, cy + ry)])
            elif tag in {"use", "text"}:
                x, y = float(node.get("x", 0)), float(node.get("y", 0))
                if tag == "text":
                    size = float(node.get("font-size", 2) or 2)
                    width = max(size * 0.55, len(node.text or "") * size * 0.58)
                    points.extend([(x - width / 2, y - size), (x + width / 2, y + size * 0.25)])
                else:
                    w, h = float(node.get("width", 2) or 2), float(node.get("height", 2) or 2)
                    points.extend([(x - w / 2, y - h / 2), (x + w / 2, y + h / 2)])
        transformed = [self._transform_point(matrix, point) for point in points]
        child_bounds = [
            self._element_bounds(child, symbols, matrix)
            for child in element
            if local_name(child.tag) != "metadata"
        ]
        for bounds in child_bounds:
            if bounds:
                transformed.extend([(bounds.left, bounds.top), (bounds.right, bounds.bottom)])
        if not transformed:
            return None
        xs, ys = zip(*transformed)
        return Bounds(min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def _matrix_multiply(
        left: tuple[float, float, float, float, float, float],
        right: tuple[float, float, float, float, float, float],
    ) -> tuple[float, float, float, float, float, float]:
        a1, b1, c1, d1, e1, f1 = left
        a2, b2, c2, d2, e2, f2 = right
        return (
            a1 * a2 + c1 * b2,
            b1 * a2 + d1 * b2,
            a1 * c2 + c1 * d2,
            b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1,
            b1 * e2 + d1 * f2 + f1,
        )

    @staticmethod
    def _transform_point(
        matrix: tuple[float, float, float, float, float, float], point: tuple[float, float]
    ) -> tuple[float, float]:
        a, b, c, d, e, f = matrix
        x, y = point
        return (a * x + c * y + e, b * x + d * y + f)

    @classmethod
    def _parse_transform(cls, value: str) -> tuple[float, float, float, float, float, float]:
        matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        for name, raw in re.findall(r"([A-Za-z]+)\s*\(([^)]*)\)", value):
            values = _numbers(raw)
            operation = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            if name == "matrix" and len(values) == 6:
                operation = tuple(values)  # type: ignore[assignment]
            elif name == "translate" and values:
                operation = (1, 0, 0, 1, values[0], values[1] if len(values) > 1 else 0)
            elif name == "scale" and values:
                operation = (values[0], 0, 0, values[1] if len(values) > 1 else values[0], 0, 0)
            elif name == "rotate" and values:
                radians = math.radians(values[0])
                cosine, sine = math.cos(radians), math.sin(radians)
                rotation = (cosine, sine, -sine, cosine, 0, 0)
                if len(values) >= 3:
                    cx, cy = values[1], values[2]
                    operation = cls._matrix_multiply(
                        cls._matrix_multiply((1, 0, 0, 1, cx, cy), rotation),
                        (1, 0, 0, 1, -cx, -cy),
                    )
                else:
                    operation = rotation
            elif name == "skewX" and values:
                operation = (1, 0, math.tan(math.radians(values[0])), 1, 0, 0)
            elif name == "skewY" and values:
                operation = (1, math.tan(math.radians(values[0])), 0, 1, 0, 0)
            matrix = cls._matrix_multiply(matrix, operation)
        return matrix

    def record_for_alias(self, alias: str) -> SvgRecord | None:
        uid = self.alias_index.get(alias)
        return self.records.get(uid) if uid else None

    def entity_records(self) -> list[dict]:
        """Expose identities, linked labels and explicit containment for lookup."""
        parents = {child: parent for parent in self.tree.getroot().iter() for child in parent}
        element_uids = {r.element: uid for uid, r in self.records.items()}
        labels: dict[str, list[str]] = {}
        for text_uid, target_uid in self._text_targets().items():
            text = "".join((node.text or "") for node in self.records[text_uid].element.iter() if local_name(node.tag) == "text")
            if text.strip():
                labels.setdefault(target_uid, []).append(text.strip())
        result = []
        for uid, record in self.records.items():
            owner_uids = []
            parent = parents.get(record.element)
            while parent is not None:
                if parent in element_uids:
                    owner_uids.append(element_uids[parent])
                parent = parents.get(parent)
            result.append({"uid": uid, "display_name": record.display_name,
                           "metadata": dict(record.metadata), "kind": record.kind,
                           "layer": record.layer, "aliases": list(record.aliases),
                           "labels": labels.get(uid, []), "owner_uids": owner_uids,
                           "members": list(record.members), "refs": list(record.refs), "properties": dict(record.properties)})
        return result

    def lookup_entity(self, query: str | dict, selected_uid: str | None = None) -> dict:
        return EntityResolver(self.entity_records()).resolve(query, selected_uid=selected_uid)

    def resolve_edit_target(self, query: str, selected_uid: str | None = None) -> SvgRecord:
        """Use the same evidence-based entity resolver as the workbench."""
        result = self.lookup_entity(query, selected_uid)
        if result["status"] == "unique":
            return self.records[result["matches"][0]["uid"]]
        if result["status"] == "ambiguous":
            choices = "、".join(f'{r["name"]} ({r["uid"]})' for r in result["matches"][:6])
            raise ValueError(f"“{query}”匹配到多个图元：{choices}；请补充所属对象或使用 SVG ID")
        raise ValueError(f"尚未解析图元“{query}”；请补充名称、所属对象、设备类型或选择图元，不代表对象不存在")

    def line_point(self, line_uid: str, position: object = "middle") -> tuple[float, float]:
        """Return a deterministic point along a single line/polyline."""
        paths = self.geometry_paths(line_uid)
        if len(paths) != 1 or len(paths[0]) < 2:
            raise ValueError("目标线路没有可定位的单条折线路径")
        if isinstance(position, (int, float)):
            fraction = float(position)
        else:
            text = str(position).strip().lower()
            fraction = {
                "start": 0.25,
                "首段": 0.25,
                "left": 0.25,
                "左侧": 0.25,
                "middle": 0.5,
                "center": 0.5,
                "中部": 0.5,
                "中点": 0.5,
                "end": 0.75,
                "尾段": 0.75,
                "right": 0.75,
                "右侧": 0.75,
            }.get(text, 0.5)
        fraction = max(0.05, min(0.95, fraction))
        points = paths[0]
        lengths = [math.dist(first, second) for first, second in zip(points, points[1:])]
        target = sum(lengths) * fraction
        traversed = 0.0
        for (first, second), length in zip(zip(points, points[1:]), lengths):
            if traversed + length >= target and length:
                ratio = (target - traversed) / length
                return (
                    first[0] + (second[0] - first[0]) * ratio,
                    first[1] + (second[1] - first[1]) * ratio,
                )
            traversed += length
        return points[-1]

    def infer_insertion_line(self, endpoint_names: list[str]) -> SvgRecord:
        """Infer a unique feeder lying on the shortest path between two endpoints.

        Explicit endpoint names are stronger evidence than the current canvas
        selection.  A result is returned only when the path contains exactly
        one eligible feeder; parallel or multi-segment alternatives are never
        guessed.
        """
        names = list(dict.fromkeys(str(name).strip() for name in endpoint_names if str(name).strip()))
        if len(names) != 2:
            raise ValueError("自动推断串入线路需要两个不同的既有端点名称")
        first = self.resolve_edit_target(names[0])
        second = self.resolve_edit_target(names[1])
        if first.uid == second.uid:
            raise ValueError("自动推断串入线路的两个端点不能指向同一图元")
        adjacency = self.topology_adjacency(include_virtual=False)

        def distances(start: str) -> dict[str, int]:
            result = {start: 0}
            queue = deque([start])
            while queue:
                uid = queue.popleft()
                for neighbor in adjacency.get(uid, set()):
                    if neighbor in result:
                        continue
                    result[neighbor] = result[uid] + 1
                    queue.append(neighbor)
            return result

        from_first = distances(first.uid)
        if second.uid not in from_first:
            raise ValueError(f"“{names[0]}”与“{names[1]}”在当前 SVG 拓扑中不连通")
        from_second = distances(second.uid)
        shortest = from_first[second.uid]
        on_shortest_path = {
            uid
            for uid in self.records
            if uid in from_first
            and uid in from_second
            and from_first[uid] + from_second[uid] == shortest
        }
        def candidates(psr_types: set[str]) -> list[SvgRecord]:
            return sorted(
                (
                    self.records[uid]
                    for uid in on_shortest_path
                    if self.records[uid].layer.lower() in LINE_LAYERS
                    and self.records[uid].metadata.get("PSRType") in psr_types
                    and self.geometry_paths(uid)
                ),
                key=lambda record: self._object_id(record),
            )

        preferred = candidates({"0201"})
        eligible = preferred if preferred else candidates({"140000"})
        if len(eligible) == 1:
            return eligible[0]
        if not eligible:
            raise ValueError(
                f"“{names[0]}”与“{names[1]}”之间没有可拆分的 0201/140000 馈线段"
            )
        choices = "、".join(
            f"{record.display_name}({self._object_id(record)})" for record in eligible[:8]
        )
        raise ValueError(
            f"“{names[0]}”与“{names[1]}”之间存在多个可串入馈线段：{choices}；"
            "请补充具体馈线 ObjectID 或先在画布上选中目标线路"
        )

    def station_members(self, station_uid: str) -> set[str]:
        station = self.records[station_uid]
        if station.generated:
            resolved = {
                record.uid
                for member in station.members
                if (record := self.record_for_alias(member)) is not None
            }
            return {station_uid, *resolved}
        if not station.bounds:
            return {station_uid}
        members = {station_uid}
        for uid, record in self.records.items():
            if uid == station_uid or not record.bounds:
                continue
            paths = self.geometry_paths(uid)
            if paths:
                # A long inter-station polyline can have its bounding-box
                # centre inside a station even though most of the conductor is
                # outside.  Such a corridor is not an internal station member.
                inside = all(
                    station.bounds.contains(point, margin=0.05)
                    for path in paths
                    for point in path
                )
            else:
                inside = station.bounds.contains(record.bounds.center, margin=0.05)
            if inside:
                members.add(uid)
        station_id = station.metadata.get("ObjectID", "")
        for uid, record in self.records.items():
            if uid.startswith("TXT-") and (station_uid.removeprefix("TMP_") in uid or station_id and station_id in record.metadata.get("ObjectID", "")):
                members.add(uid)
        return members

    def station_two_port_lines(self, station_uid: str) -> tuple[str, str] | tuple[()]:
        """Return station-intersecting lines when their outer feeders are reconnectable."""
        plan = self.two_port_station_reconnect_plan(station_uid)
        return plan.boundary_line_uids if plan is not None else ()

    def two_port_station_reconnect_plan(
        self, station_uid: str
    ) -> TwoPortStationReconnectPlan | None:
        """Resolve boundary segments, removable helpers and outer feeder lines.

        The station-intersecting segments are never the merge survivors.  Each
        one must lead to exactly one external feeder record; those two external
        records are what remain and are merged after the boundary segments are
        removed.
        """
        station = self.records.get(station_uid)
        if station is None or not station.is_station or not station.bounds:
            return None
        members = self.station_members(station_uid)
        adjacency = self.topology_adjacency(include_virtual=False)
        boundary_lines = {
            neighbor
            for member_uid in members
            for neighbor in adjacency.get(member_uid, set())
            if neighbor not in members
            and self.records[neighbor].layer.lower() in LINE_LAYERS
            and self._line_endpoints(self.records[neighbor]) is not None
        }
        if len(boundary_lines) != 2:
            return None
        ordered_boundaries = tuple(sorted(boundary_lines))
        outer_lines: list[str] = []
        helper_uids: set[str] = set()
        for boundary_uid in ordered_boundaries:
            paths = self.geometry_paths(boundary_uid)
            points = [point for path in paths for point in path]
            if not points or not any(station.bounds.contains(point, margin=0.05) for point in points):
                return None
            if not any(not station.bounds.contains(point, margin=0.05) for point in points):
                return None
            candidates = [
                neighbor
                for neighbor in adjacency.get(boundary_uid, set())
                if neighbor not in members
                and neighbor not in boundary_lines
                and self.records[neighbor].layer.lower() in LINE_LAYERS
                and self._line_endpoints(self.records[neighbor]) is not None
            ]
            if len(candidates) != 1:
                return None
            outer_uid = candidates[0]
            outer_lines.append(outer_uid)
            for neighbor in adjacency.get(boundary_uid, set()) - members - {outer_uid}:
                helper = self.records[neighbor]
                if helper.layer.lower() != "junction_layer":
                    continue
                if helper.metadata.get("PSRType") not in {"0202", "0203"}:
                    continue
                if adjacency.get(neighbor, set()) <= {boundary_uid, outer_uid}:
                    helper_uids.add(neighbor)
        if len(set(outer_lines)) != 2:
            return None
        first_outer, second_outer = (self.records[uid] for uid in outer_lines)
        if not self._can_merge_line_records(first_outer, second_outer):
            return None
        return TwoPortStationReconnectPlan(
            station_uid=station_uid,
            boundary_line_uids=ordered_boundaries,
            outer_line_uids=(outer_lines[0], outer_lines[1]),
            helper_uids=helper_uids,
        )

    def topology_adjacency(self, include_virtual: bool = True) -> dict[str, set[str]]:
        adjacency = {uid: set() for uid in self.records}
        for record in self.records.values():
            for ref in record.refs:
                other = self.record_for_alias(ref)
                if other and other.uid != record.uid:
                    adjacency[record.uid].add(other.uid)
                    adjacency[other.uid].add(record.uid)
        if not include_virtual:
            return adjacency
        membership = self._station_membership()
        for member_uid, station_uid in membership.items():
            if member_uid != station_uid:
                adjacency[station_uid].add(member_uid)
                adjacency[member_uid].add(station_uid)
        for text_uid, target_uid in self._text_targets().items():
            if target_uid in adjacency:
                adjacency[text_uid].add(target_uid)
                adjacency[target_uid].add(text_uid)
        return adjacency

    def _station_membership(self) -> dict[str, str]:
        stations = [record for record in self.records.values() if record.is_station and record.bounds]
        stations.sort(key=lambda record: record.bounds.width * record.bounds.height if record.bounds else math.inf)
        membership: dict[str, str] = {}
        for station in stations:
            membership[station.uid] = station.uid
            for uid in self.station_members(station.uid):
                if uid not in membership and not self.records[uid].is_station:
                    membership[uid] = station.uid
        return membership

    def _text_targets(self) -> dict[str, str]:
        targets: dict[str, str] = {}
        for record in self.records.values():
            if record.layer.lower() != "text_layer":
                continue
            candidate = record.uid.removeprefix("TXT-")
            if candidate in self.records:
                targets[record.uid] = candidate
                continue
            alias = record.metadata.get("ObjectID", "").removeprefix("TXT_")
            target = self.record_for_alias(alias)
            if target:
                targets[record.uid] = target.uid
        feeder_paths = {
            record.uid: paths
            for record in self.records.values()
            if record.metadata.get("PSRType") == "140000"
            and (paths := self.geometry_paths(record.uid))
        }
        for record in self.records.values():
            if record.layer.lower() != "text_layer" or not record.bounds:
                continue
            text = " ".join(
                (node.text or "").strip()
                for node in record.element.iter()
                if local_name(node.tag) == "text"
            ).strip()
            if not re.fullmatch(r"LINE\d+", text, re.IGNORECASE):
                continue
            explicit_uid = targets.get(record.uid)
            if explicit_uid and self.records[explicit_uid].metadata.get("PSRType") == "140000":
                continue
            point = record.bounds.center
            nearest: tuple[float, str] | None = None
            for feeder_uid, paths in feeder_paths.items():
                distance = min(
                    self._point_to_polyline_distance(point, path)
                    for path in paths
                )
                if nearest is None or distance < nearest[0]:
                    nearest = (distance, feeder_uid)
            if nearest and nearest[0] <= 4.0:
                targets[record.uid] = nearest[1]
        return targets

    def geometry_paths(self, uid: str) -> list[list[tuple[float, float]]]:
        """Return transformed line/polyline/polygon paths for interaction."""
        record = self.records[uid]
        paths: list[list[tuple[float, float]]] = []

        def visit(
            element: ET.Element,
            inherited: tuple[float, float, float, float, float, float],
        ) -> None:
            if element.get("data-editor-decoration") == "crossing":
                return
            matrix = self._matrix_multiply(inherited, self._parse_transform(element.get("transform", "")))
            tag = local_name(element.tag)
            points: list[tuple[float, float]] = []
            if tag == "line":
                points = [
                    (float(element.get("x1", 0)), float(element.get("y1", 0))),
                    (float(element.get("x2", 0)), float(element.get("y2", 0))),
                ]
            elif tag in {"polyline", "polygon"}:
                numbers = _numbers(element.get("points", ""))
                points = list(zip(numbers[::2], numbers[1::2]))
                if tag == "polygon" and points and points[0] != points[-1]:
                    points.append(points[0])
            if len(points) >= 2:
                paths.append([self._transform_point(matrix, point) for point in points])
            for child in element:
                if local_name(child.tag) != "metadata":
                    visit(child, matrix)

        visit(record.element, (1, 0, 0, 1, 0, 0))
        return paths

    @staticmethod
    def _point_to_polyline_distance(
        point: tuple[float, float], path: list[tuple[float, float]]
    ) -> float:
        px, py = point
        distances: list[float] = []
        for (x1, y1), (x2, y2) in zip(path, path[1:]):
            dx, dy = x2 - x1, y2 - y1
            length_squared = dx * dx + dy * dy
            if length_squared == 0:
                distances.append(math.hypot(px - x1, py - y1))
                continue
            ratio = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_squared))
            nearest_x, nearest_y = x1 + ratio * dx, y1 + ratio * dy
            distances.append(math.hypot(px - nearest_x, py - nearest_y))
        return min(distances) if distances else math.inf

    def source_line_uids(
        self,
        text_targets: dict[str, str] | None = None,
    ) -> set[str]:
        sources: set[str] = set()
        targets = self._text_targets() if text_targets is None else text_targets
        for text_uid, target_uid in targets.items():
            text = " ".join(
                (node.text or "").strip()
                for node in self.records[text_uid].element.iter()
                if local_name(node.tag) == "text"
            ).strip()
            target = self.records[target_uid]
            if re.fullmatch(r"LINE\d+", text, re.IGNORECASE) and target.metadata.get("PSRType") == "140000":
                sources.add(target_uid)
        return sources

    def protected_function_uids(self) -> set[str]:
        """SUBxxx records are functional/source boundaries regardless of type."""
        return {
            record.uid
            for record in self.records.values()
            if re.match(r"^SUB\d+", record.metadata.get("ObjectName", "").strip(), re.IGNORECASE)
        }

    def plan_station_delete(self, station_uid: str) -> StationDeletePlan:
        station = self.records.get(station_uid)
        if station is None or not station.is_station:
            raise ValueError("所选图元不是站房/容器")
        adjacency = self.topology_adjacency(include_virtual=True)
        physical_adjacency = self.topology_adjacency(include_virtual=False)
        membership = self._station_membership()
        initial = self.station_members(station_uid)
        text_targets = self._text_targets()
        initial.update(text_uid for text_uid, target_uid in text_targets.items() if target_uid in initial)
        all_source_lines = self.source_line_uids(text_targets)
        local_source_lines = {
            source_uid
            for source_uid in all_source_lines
            if source_uid in initial or physical_adjacency.get(source_uid, set()) & initial
        }
        # LINExxx attached to the station being removed is its local feeder
        # port, not an independent external supply.  Delete both that feeder
        # and its label; only sources reached farther out protect a network.
        initial.update(local_source_lines)
        initial.update(
            text_uid
            for text_uid, target_uid in text_targets.items()
            if target_uid in local_source_lines
        )
        roots = {
            neighbor
            for uid in initial
            for neighbor in adjacency.get(uid, set())
            if neighbor not in initial
        }
        source_lines = all_source_lines - local_source_lines
        protected_functions = self.protected_function_uids()
        seen: set[str] = set(initial)
        components: list[set[str]] = []
        for root in sorted(roots):
            if root in seen:
                continue
            component: set[str] = set()
            queue = deque([root])
            seen.add(root)
            while queue:
                uid = queue.popleft()
                component.add(uid)
                for neighbor in adjacency.get(uid, set()):
                    if neighbor not in seen and neighbor not in initial:
                        seen.add(neighbor)
                        queue.append(neighbor)
            components.append(component)

        delete_uids = set(initial)
        trimmed_uids: set[str] = set()
        orphan_uids: set[str] = set()
        reached_sources: set[str] = set()
        reached_protected: set[str] = set()
        powered_components = orphan_components = 0
        for component in components:
            component_sources = component & source_lines
            component_protected = component & protected_functions
            if component_sources or component_protected:
                powered_components += 1
                reached_sources.update(component_sources)
                reached_protected.update(component_protected)
                component_roots = roots & component
                corridor = self._trim_corridor(
                    component_roots,
                    component,
                    station_uid,
                    membership,
                    source_lines,
                    protected_functions,
                    adjacency,
                )
                trimmed_uids.update(corridor)
                delete_uids.update(corridor)
            else:
                orphan_components += 1
                orphan_uids.update(component)
                delete_uids.update(component)

        # A powered branch may retain its remote network while leaving an
        # external series switch with a lost terminal.  Include that cascade
        # in the plan so the preview and committed transaction are identical.
        cascaded = self._cascade_dangling_series_devices(delete_uids)
        delete_uids.update(cascaded)
        trimmed_uids.update(cascaded)

        # Labels have no electrical GLink in many exports; remove every label
        # associated with an electrically deleted target.
        delete_uids.update(text_uid for text_uid, target_uid in text_targets.items() if target_uid in delete_uids)
        return StationDeletePlan(
            station_uid=station_uid,
            delete_uids=delete_uids,
            trimmed_uids=trimmed_uids,
            orphan_uids=orphan_uids,
            powered_components=powered_components,
            orphan_components=orphan_components,
            source_line_uids=reached_sources,
            protected_function_uids=reached_protected,
        )

    def _trim_corridor(
        self,
        roots: set[str],
        component: set[str],
        starting_station: str,
        membership: dict[str, str],
        source_lines: set[str],
        protected_functions: set[str],
        adjacency: dict[str, set[str]],
    ) -> set[str]:
        trimmable_types = {"140000", "0201", "0202", "0203"}
        trimmed: set[str] = set()
        visited: set[str] = set()
        queue = deque(sorted(roots))
        while queue:
            uid = queue.popleft()
            if uid in visited or uid not in component:
                continue
            visited.add(uid)
            if uid in source_lines or uid in protected_functions:
                continue
            owner_station = membership.get(uid)
            if owner_station and owner_station != starting_station:
                continue
            record = self.records[uid]
            if record.metadata.get("PSRType") not in trimmable_types:
                continue
            trimmed.add(uid)
            queue.extend(sorted(adjacency.get(uid, set()) - visited))
        return trimmed

    def insert_serial_device(
        self,
        line_uid: str,
        point: tuple[float, float],
        device_kind: str,
        object_name: str,
    ) -> AddResult:
        return self.insert_device_chain(
            line_uid,
            point,
            [{"device_type": device_kind, "object_name": object_name}],
        )

    def insert_device_chain(
        self,
        line_uid: str,
        point: tuple[float, float],
        devices: list[dict[str, str]],
    ) -> AddResult:
        """Insert an ordered device chain using real terminal coordinates."""
        self._require_editable_record(line_uid)
        if not devices:
            raise ValueError("设备链不能为空")
        snapshot = self.to_bytes()
        try:
            line, paths, left, right = self._prepare_line_insertion(line_uid, point)
            split_point = paths[0][-1]
            tangent = self._unit_vector(paths[0][-2], paths[1][1])
            normalized = self._normalize_chain_devices(devices)
            segment_ids = self._segment_object_id_list(
                line.metadata.get("ObjectID", line.uid), len(normalized) + 1
            )

            half_lengths = [self._device_half_length(item["device_type"], split_point) for item in normalized]
            gap = 0.8
            total_length = sum(length * 2 for length in half_lengths) + gap * (len(normalized) - 1)
            if self._polyline_length(paths[0]) <= total_length / 2 + 0.05 or self._polyline_length(paths[1]) <= total_length / 2 + 0.05:
                raise ValueError("所选线路在串入点两侧空间不足，无法避免连接线穿过设备")

            device_oids: list[str] = []
            device_uids: list[str] = []
            reserved_oids: set[str] = set()
            reserved_uids: set[str] = set()
            for item in normalized:
                oid = self._unique_object_id(
                    self._added_object_id(item["device_type"], item["object_name"]), reserved_oids
                )
                reserved_oids.add(oid)
                uid = self._unique_uid(
                    f"ADD_{item['device_type']}_{self._safe_id(item['object_name'])}", reserved_uids
                )
                reserved_uids.add(uid)
                device_oids.append(oid)
                device_uids.append(uid)

            cursor = -total_length / 2
            device_groups: list[tuple[str, ET.Element]] = []
            terminals: list[tuple[tuple[float, float], tuple[float, float]]] = []
            for index, (item, half_length) in enumerate(zip(normalized, half_lengths)):
                center_offset = cursor + half_length
                center = (
                    split_point[0] + tangent[0] * center_offset,
                    split_point[1] + tangent[1] * center_offset,
                )
                layer, psr_type = self._device_spec(item["device_type"])
                group, terminal_pair = self._new_oriented_device_group(
                    layer,
                    device_uids[index],
                    device_oids[index],
                    item["object_name"],
                    psr_type,
                    [segment_ids[index], segment_ids[index + 1]],
                    center,
                    tangent,
                )
                device_groups.append((layer, group))
                terminals.append(terminal_pair)
                cursor += half_length * 2 + gap

            paths[0][-1] = terminals[0][0]
            paths[1][0] = terminals[-1][1]
            segment_paths = [paths[0]]
            segment_paths.extend([[terminals[index][1], terminals[index + 1][0]] for index in range(len(terminals) - 1)])
            segment_paths.append(paths[1])
            segment_refs: list[list[str]] = []
            segment_refs.append([self._object_id(record) for record in left] + [device_oids[0]])
            segment_refs.extend([[device_oids[index], device_oids[index + 1]] for index in range(len(device_oids) - 1)])
            segment_refs.append([device_oids[-1]] + [self._object_id(record) for record in right])

            reserved_segment_uids: set[str] = set()
            segment_groups: list[ET.Element] = []
            for index, (segment_id, refs, segment_path) in enumerate(zip(segment_ids, segment_refs, segment_paths), 1):
                uid = self._unique_uid(f"{line.uid}-{index}", reserved_segment_uids)
                reserved_segment_uids.add(uid)
                segment_groups.append(self._clone_line_group(line, uid, segment_id, refs, segment_path))

            self._replace_original_line_chain(line, segment_groups, segment_ids, left, right)
            for layer, group in device_groups:
                self._layer_element(layer).append(group)
            self._retarget_texts(line_uid, segment_ids[0])
            created = [group.get("id", "") for group in segment_groups] + device_uids
            return self._finish_add(snapshot, line_uid, created)
        except Exception:
            self._restore(snapshot)
            raise

    def insert_station(
        self,
        line_uid: str,
        point: tuple[float, float],
        station_name: str,
        switch_names: list[str],
        endpoint_names: list[str] | None = None,
        bay_devices: list[dict[str, object]] | None = None,
        busbar_position: str = "top",
        *,
        allow_corridor_crossing: bool = False,
    ) -> AddResult:
        """Plan and atomically insert a station; legacy crossing flag cannot bypass checks."""
        self._require_editable_record(line_uid)
        raw_bays = bay_devices or [
            {"device_type": "load_switch", "object_name": name, "role": ""}
            for name in switch_names
        ]
        if not raw_bays:
            raise ValueError("站房至少需要 1 个间隔")
        station_name, bays = self._normalize_station_bays(station_name, raw_bays)
        busbar_position = busbar_position.strip().lower()
        if busbar_position not in {"top", "bottom"}:
            raise ValueError("母线位置仅支持 top 或 bottom")
        snapshot = self.to_bytes()
        try:
            line, paths, left, right = self._prepare_line_insertion(line_uid, point)

            segment_ids = self._segment_object_ids(line.metadata.get("ObjectID", line.uid))
            split = paths[0][-1]
            tangent = self._unit_vector(paths[0][-2], paths[1][1])
            from . import station_profile
            device_templates = [station_profile.device_template(self,bay['device_type'],split) for bay in bays]
            half_lengths = [math.dist(*self._principal_terminal_pair(template))/2
                            if template is not None and self._principal_terminal_pair(template)
                            else self._device_half_length(bay['device_type'],split)
                            for bay,template in zip(bays,device_templates)]
            half_length = max(half_lengths)
            layout_config = station_profile.resolve(self, split)
            display_names = [bay['object_name'] for bay in bays]
            local_plan = station_layout.plan_bays(half_lengths, display_names, busbar_position, layout_config)
            local_plan,station_visual = station_profile.presentation(self,split,local_plan,layout_config,busbar_position,half_lengths)
            if 'title_gap' in station_visual:
                layout_config['title_gap']=station_visual['title_gap']
            station_width, station_height = local_plan.width, local_plan.height
            insertion = local_insertion.plan(
                self, line_uid, paths, split, tangent, local_plan, bays,
                busbar_position, station_name, layout_config,
            )
            station_bounds = insertion.bounds
            bus_y = station_bounds.top + local_plan.bus_y
            device_y = station_bounds.top + local_plan.device_y
            cable_y = station_bounds.top + local_plan.cable_y
            device_axis = local_plan.device_axis

            bay_xs = insertion.bay_xs
            bay_centers = [(x, device_y) for x in bay_xs]
            cable_points = [(x, cable_y) for x in bay_xs]
            entry_index = next(index for index, bay in enumerate(bays) if bay["role"] in {"entry", "through"})
            exit_index = next(index for index, bay in enumerate(bays) if bay["role"] in {"exit", "through"})

            station_oid = self._unique_object_id(self._added_object_id("station", station_name))
            station_uid = self._unique_uid(f"ADD_Station_{self._safe_id(station_name)}")
            reserved_oids: set[str] = {station_oid, *segment_ids}
            reserved_uids: set[str] = {station_uid}
            device_oids: list[str] = []
            device_uids: list[str] = []
            for bay in bays:
                oid = self._unique_object_id(
                    self._added_object_id(bay["device_type"], bay["object_name"]), reserved_oids
                )
                reserved_oids.add(oid)
                device_oids.append(oid)
                layer, _ = self._device_spec(bay["device_type"])
                uid = self._unique_uid(
                    f"ADD_{layer.removesuffix('_Layer')}_{self._safe_id(bay['object_name'])}",
                    reserved_uids,
                )
                reserved_uids.add(uid)
                device_uids.append(uid)
            if len(set(device_oids)) != len(bays):
                raise ValueError("站内设备编号必须互不相同")
            bus_oid = self._unique_object_id(f"{station_oid}-BUS", reserved_oids)
            reserved_oids.add(bus_oid)
            bus_uid = self._unique_uid(f"{station_uid}-BUS", reserved_uids)
            reserved_uids.add(bus_uid)

            upper_oids: list[str] = []
            lower_oids: list[str] = []
            cable_oids: list[str] = []
            upper_uids: list[str] = []
            lower_uids: list[str] = []
            cable_uids: list[str] = []
            cable_names: list[str] = []
            for index, bay in enumerate(bays, 1):
                number = "".join(re.findall(r"\d+", bay["object_name"])) or str(index)
                cable_names.append(f"电缆头{number}")
                for target, base in (
                    (upper_oids, f"{station_oid}-BUS-{index}"),
                    (lower_oids, f"{station_oid}-CABLE-{index}"),
                    (cable_oids, f"ADD-CH-{number}"),
                ):
                    oid = self._unique_object_id(base, reserved_oids)
                    reserved_oids.add(oid)
                    target.append(oid)
                for target, base in (
                    (upper_uids, f"{station_uid}-BUS-{index}"),
                    (lower_uids, f"{station_uid}-CABLE-{index}"),
                    (cable_uids, f"{station_uid}-HEAD-{index}"),
                ):
                    uid = self._unique_uid(base, reserved_uids)
                    reserved_uids.add(uid)
                    target.append(uid)

            attachment_ids: dict[int, tuple[str, str, str, str, str]] = {}
            for index, bay in enumerate(bays):
                attachment = bay.get("attachment")
                if not isinstance(attachment, dict):
                    continue
                consumer_name = str(attachment["object_name"])
                consumer_oid = self._unique_object_id(
                    self._added_object_id("consumer", consumer_name), reserved_oids
                )
                reserved_oids.add(consumer_oid)
                consumer_uid = self._unique_uid(
                    f"ADD_EnergyConsumer_{self._safe_id(consumer_name)}", reserved_uids
                )
                reserved_uids.add(consumer_uid)
                lead_oid = self._unique_object_id(
                    f"{station_oid}-LOAD-{index + 1}", reserved_oids
                )
                reserved_oids.add(lead_oid)
                lead_uid = self._unique_uid(
                    f"{station_uid}-LOAD-{index + 1}", reserved_uids
                )
                reserved_uids.add(lead_uid)
                attachment_ids[index] = (
                    consumer_name,
                    consumer_oid,
                    consumer_uid,
                    lead_oid,
                    lead_uid,
                )

            device_groups, device_terminals = self._station_device_groups(
                bays, device_uids, device_oids, upper_oids, lower_oids,
                bay_centers, device_axis, templates=device_templates,
            )

            internal_groups: list[ET.Element] = []
            cable_groups: list[ET.Element] = []
            for index in range(len(bays)):
                internal_groups.append(
                    self._new_connection_group(
                        upper_uids[index],
                        upper_oids[index],
                        [bus_oid, device_oids[index]],
                        [(bay_xs[index], bus_y), device_terminals[index][0]],
                    )
                )
                internal_groups.append(
                    self._new_connection_group(
                        lower_uids[index],
                        lower_oids[index],
                        [device_oids[index], cable_oids[index]],
                        [device_terminals[index][1], cable_points[index]],
                    )
                )
                cable_refs = [lower_oids[index]]
                if index == entry_index and entry_index != exit_index:
                    cable_refs.append(segment_ids[0])
                if index == exit_index:
                    cable_refs.append(segment_ids[1])
                if index in attachment_ids:
                    cable_refs.append(attachment_ids[index][3])
                cable_groups.append(
                    self._new_cable_head_group(
                        cable_uids[index],
                        cable_oids[index],
                        cable_names[index],
                        cable_refs,
                        cable_points[index],
                        {"BayIndex": str(index + 1), "BayRole": bays[index]["role"]},
                        direction=device_axis,
                    )
                )

            attachment_line_groups: list[ET.Element] = []
            consumer_groups: list[ET.Element] = []
            consumer_texts: list[ET.Element] = []
            outward_y = station_bounds.bottom + 3.2 if busbar_position == "top" else station_bounds.top - 3.2
            for index, (consumer_name, consumer_oid, consumer_uid, lead_oid, lead_uid) in attachment_ids.items():
                consumer_point = (cable_points[index][0], outward_y)
                attachment_line_groups.append(
                    self._new_connection_group(
                        lead_uid,
                        lead_oid,
                        [cable_oids[index], consumer_oid],
                        [cable_points[index], consumer_point],
                        psr_type="140000",
                        extra={"BayIndex": str(index + 1), "BayRole": str(bays[index]["role"])},
                    )
                )
                consumer_groups.append(
                    self._new_energy_consumer_group(
                        consumer_uid,
                        consumer_oid,
                        consumer_name,
                        [lead_oid],
                        consumer_point,
                        {"SourceStationID": station_oid, "SourceBayIndex": str(index + 1)},
                    )
                )
                consumer_texts.append(
                    self._new_text_group(
                        consumer_uid,
                        consumer_oid,
                        consumer_name,
                        consumer_point,
                        baseline_offset=-2.4,
                    )
                )

            left_path = list(insertion.left_path)
            right_path = list(insertion.right_path)

            left_group = self._clone_line_group(
                line,
                self._unique_uid(f"{line.uid}-1"),
                segment_ids[0],
                [self._object_id(record) for record in left] + [bus_oid if entry_index == exit_index else cable_oids[entry_index]],
                left_path,
            )
            right_group = self._clone_line_group(
                line,
                self._unique_uid(f"{line.uid}-2"),
                segment_ids[1],
                [cable_oids[exit_index]] + [self._object_id(record) for record in right],
                right_path,
            )
            self._replace_original_line(line, left_group, right_group, segment_ids, left, right)
            self._retarget_texts(line_uid, segment_ids[0])
            apply_label_formats(self, insertion.label_formats)
            if insertion.label_moves:
                from .local_labels import apply_moves
                apply_moves(self, insertion.label_moves)

            station_group = self._new_station_group(
                station_uid,
                station_oid,
                station_name,
                station_bounds,
                {"BayCount": str(len(bays)), "BusbarPosition": busbar_position},
            )
            if station_visual:
                station_style.apply(station_group[0],station_visual['frame'])
            self._layer_element("Substation_Layer").append(station_group)
            bus_group = self._new_busbar_group(
                bus_uid,
                bus_oid,
                upper_oids + ([segment_ids[0]] if entry_index == exit_index else []),
                [
                    (station_bounds.left+local_plan.bus_xs[0] if local_plan.bus_xs else max(station_bounds.left + 0.25, min(bay_xs) - 1.2), bus_y),
                    (station_bounds.left+local_plan.bus_xs[1] if local_plan.bus_xs else min(station_bounds.right - 0.25, max(bay_xs) + 1.2), bus_y),
                ],
            )
            if station_visual:
                station_style.apply(bus_group[0],station_visual['busbar'])
                for connection in internal_groups:
                    station_style.apply(connection[0],station_visual['wire'])
            self._layer_element("BusbarSection_Layer").append(bus_group)
            for group in internal_groups:
                self._layer_element("ConnLine_Layer").append(group)
            for group in cable_groups:
                self._layer_element("Junction_Layer").append(group)
            for group in attachment_line_groups:
                self._layer_element("ConnLine_Layer").append(group)
            for group in consumer_groups:
                self._layer_element("EnergyConsumer_Layer").append(group)
            for label_index, (uid, oid, bay, location, (layer, group)) in enumerate(zip(
                device_uids, device_oids, bays, bay_centers, device_groups
            )):
                self._layer_element(layer).append(group)
                self._layer_element("Text_Layer").append(
                    self._new_station_equipment_text_group(
                        uid, oid, display_names[label_index], (location[0] + local_plan.label_positions[0][0] - local_plan.bay_xs[0], station_bounds.top + local_plan.label_positions[label_index][1]), config=layout_config, anchor=local_plan.label_anchor
                    )
                )
            self._layer_element("Text_Layer").append(
                self._new_text_group(
                    station_uid,
                    station_oid,
                    station_name,
                    insertion.title_point,
                    font_size=layout_config['title_font_size'],
                    baseline_offset=-layout_config['title_gap'],
                )
            )
            for group in consumer_texts:
                self._layer_element("Text_Layer").append(group)

            created = [
                left_group.get("id", ""),
                right_group.get("id", ""),
                station_uid,
                bus_uid,
                *device_uids,
                *upper_uids,
                *lower_uids,
                *cable_uids,
                *[values[4] for values in attachment_ids.values()],
                *[values[2] for values in attachment_ids.values()],
            ]
            result = self._finish_add(snapshot, line_uid, created)
            spare_count = sum(bay["role"] == "spare" for bay in bays)
            if spare_count:
                result.warnings.append(
                    f"{spare_count} 个备用间隔已连接站内母线、设备和电缆头，并用 OperationalStatus=Spare 标记；电缆头之后不建立虚假外部连接。"
                )
            unattached_branch_count = sum(
                bay["role"] == "branch" and not isinstance(bay.get("attachment"), dict)
                for bay in bays
            )
            if unattached_branch_count:
                result.warnings.append(
                    f"{unattached_branch_count} 个计划分支间隔止于站内电缆头；未提供外部目标线路，因此未虚构站外连接。"
                )
            attached_count = len(attachment_ids)
            if attached_count:
                result.warnings.append(
                    f"已为 {attached_count} 个分支间隔创建站外用户、140000 连接线及双向 GLink 引用。"
                )
            return result
        except Exception:
            self._restore(snapshot)
            raise

    def add_station_network(
        self,
        station_name: str,
        bay_devices: list[dict[str, object]],
        placement: dict[str, object] | None = None,
        busbar_position: str = "top",
    ) -> AddResult:
        """Create a free-standing multi-terminal station without splitting a feeder.

        Every bay independently connects to an existing topology target, a new
        consumer, or an intentional spare cable head.  The caller supplies only
        semantic targets; this method owns coordinates, IDs and reciprocal refs.
        """
        self._require_editable_document()
        station_name, bays = self._normalize_network_station_bays(station_name, bay_devices)
        busbar_position = {
            "上": "top", "上方": "top", "顶部": "top",
            "下": "bottom", "下方": "bottom", "底部": "bottom",
        }.get(busbar_position.strip().lower(), busbar_position.strip().lower())
        if busbar_position not in {"top", "bottom"}:
            raise ValueError("母线位置仅支持 top/上方 或 bottom/下方")
        placement = placement or {}
        references = placement.get("references", [])
        if not isinstance(references, list):
            references = [references]
        reference_queries = [str(item).strip() for item in references if str(item).strip()]
        side = str(placement.get("side", "auto")).strip().lower() or "auto"
        canvas_region = str(placement.get("canvas_region", "")).strip().lower()

        raw_existing_targets = {
            index: str(bay["attachment"]["target"])
            for index, bay in enumerate(bays)
            if isinstance(bay.get("attachment"), dict)
            and bay["attachment"].get("kind") == "existing"
        }
        placement_records: dict[str, SvgRecord] = {}
        for query in [*reference_queries, *raw_existing_targets.values()]:
            placement_records.setdefault(query, self.resolve_edit_target(query))
        if not placement_records and not canvas_region:
            raise ValueError("新增站房需要相对既有图元的位置，或明确的画布区域")

        reference_points = [
            record.bounds.center for record in placement_records.values() if record.bounds
        ]
        base = self._placement_base(reference_points, canvas_region)
        half_lengths = [self._device_half_length(str(bay["device_type"]), base) for bay in bays]
        half_length = max(half_lengths)
        local_plan = station_layout.plan_bays(half_lengths, [bay["object_name"] for bay in bays], busbar_position)
        station_width, station_height = local_plan.width, local_plan.height
        station_bounds = self._free_placement_bounds(base, station_width, station_height, side)

        bus_y = station_bounds.top + local_plan.bus_y
        device_y = station_bounds.top + local_plan.device_y
        cable_y = station_bounds.top + local_plan.cable_y
        device_axis = local_plan.device_axis
        outward_y = (station_bounds.bottom + 3.2 if busbar_position == "top" else station_bounds.top - 3.2)
        bay_xs = [station_bounds.left + x for x in local_plan.bay_xs]
        bay_centers = [(x, device_y) for x in bay_xs]
        cable_points = [(x, cable_y) for x in bay_xs]

        snapshot = self.to_bytes()
        try:
            station_oid = self._unique_object_id(self._added_object_id("station", station_name))
            station_uid = self._unique_uid(f"ADD_Station_{self._safe_id(station_name)}")
            reserved_oids = {station_oid}
            reserved_uids = {station_uid}
            bus_oid = self._unique_object_id(f"{station_oid}-BUS", reserved_oids)
            reserved_oids.add(bus_oid)
            bus_uid = self._unique_uid(f"{station_uid}-BUS", reserved_uids)
            reserved_uids.add(bus_uid)

            device_oids: list[str] = []
            device_uids: list[str] = []
            upper_oids: list[str] = []
            lower_oids: list[str] = []
            cable_oids: list[str] = []
            upper_uids: list[str] = []
            lower_uids: list[str] = []
            cable_uids: list[str] = []
            for index, bay in enumerate(bays, 1):
                kind = str(bay["device_type"])
                name = str(bay["object_name"])
                device_oid = self._unique_object_id(
                    self._added_object_id(kind, name), reserved_oids
                )
                reserved_oids.add(device_oid)
                device_oids.append(device_oid)
                layer, _ = self._device_spec(kind)
                device_uid = self._unique_uid(
                    f"ADD_{layer.removesuffix('_Layer')}_{self._safe_id(name)}", reserved_uids
                )
                reserved_uids.add(device_uid)
                device_uids.append(device_uid)
                for oids, base_oid in (
                    (upper_oids, f"{station_oid}-BUS-{index}"),
                    (lower_oids, f"{station_oid}-CABLE-{index}"),
                    (cable_oids, f"{station_oid}-HEAD-{index}"),
                ):
                    oid = self._unique_object_id(base_oid, reserved_oids)
                    reserved_oids.add(oid)
                    oids.append(oid)
                for uids, base_uid in (
                    (upper_uids, f"{station_uid}-BUS-{index}"),
                    (lower_uids, f"{station_uid}-CABLE-{index}"),
                    (cable_uids, f"{station_uid}-HEAD-{index}"),
                ):
                    uid = self._unique_uid(base_uid, reserved_uids)
                    reserved_uids.add(uid)
                    uids.append(uid)

            external_specs: dict[int, dict[str, object]] = {}
            for index, bay in enumerate(bays):
                attachment = bay.get("attachment")
                if not isinstance(attachment, dict):
                    continue
                kind = str(attachment.get("kind", ""))
                line_oid = self._unique_object_id(
                    f"{station_oid}-OUT-{index + 1}", reserved_oids
                )
                reserved_oids.add(line_oid)
                line_uid = self._unique_uid(
                    f"{station_uid}-OUT-{index + 1}", reserved_uids
                )
                reserved_uids.add(line_uid)
                if kind == "existing":
                    query = str(attachment["target"])
                    target = self._connection_target_record(
                        placement_records[query], station_bounds.center
                    )
                    self._assert_connection_capacity(target)
                    external_specs[index] = {
                        "kind": kind,
                        "target": target,
                        "line_oid": line_oid,
                        "line_uid": line_uid,
                    }
                elif kind == "new_consumer":
                    consumer_name = str(attachment["object_name"])
                    consumer_oid = self._unique_object_id(
                        self._added_object_id("consumer", consumer_name), reserved_oids
                    )
                    reserved_oids.add(consumer_oid)
                    consumer_uid = self._unique_uid(
                        f"ADD_EnergyConsumer_{self._safe_id(consumer_name)}", reserved_uids
                    )
                    reserved_uids.add(consumer_uid)
                    external_specs[index] = {
                        "kind": kind,
                        "consumer_name": consumer_name,
                        "consumer_oid": consumer_oid,
                        "consumer_uid": consumer_uid,
                        "line_oid": line_oid,
                        "line_uid": line_uid,
                    }

            device_groups, terminals = self._station_device_groups(
                bays, device_uids, device_oids, upper_oids, lower_oids,
                bay_centers, device_axis,
            )

            internal_groups: list[ET.Element] = []
            cable_groups: list[ET.Element] = []
            for index, bay in enumerate(bays):
                internal_groups.extend(
                    [
                        self._new_connection_group(
                            upper_uids[index], upper_oids[index],
                            [bus_oid, device_oids[index]],
                            [(bay_xs[index], bus_y), terminals[index][0]],
                        ),
                        self._new_connection_group(
                            lower_uids[index], lower_oids[index],
                            [device_oids[index], cable_oids[index]],
                            [terminals[index][1], cable_points[index]],
                        ),
                    ]
                )
                cable_refs = [lower_oids[index]]
                if index in external_specs:
                    cable_refs.append(str(external_specs[index]["line_oid"]))
                cable_groups.append(
                    self._new_cable_head_group(
                        cable_uids[index], cable_oids[index],
                        f"电缆头{index + 1:04d}", cable_refs, cable_points[index],
                        {"BayIndex": str(index + 1), "BayRole": str(bay["role"])},
                        direction=device_axis,
                    )
                )

            external_lines: list[ET.Element] = []
            consumers: list[ET.Element] = []
            consumer_texts: list[ET.Element] = []
            for index, spec in external_specs.items():
                start = cable_points[index]
                if spec["kind"] == "existing":
                    target = spec["target"]
                    end = self._record_connection_point(target, start)
                    target_oid = self._object_id(target)
                    self._ensure_ref(target.element, str(spec["line_oid"]))
                else:
                    end = (start[0], outward_y)
                    target_oid = str(spec["consumer_oid"])
                    consumer = self._new_energy_consumer_group(
                        str(spec["consumer_uid"]), target_oid,
                        str(spec["consumer_name"]), [str(spec["line_oid"])], end,
                        {"SourceStationID": station_oid, "SourceBayIndex": str(index + 1)},
                    )
                    consumers.append(consumer)
                    consumer_texts.append(
                        self._new_text_group(
                            str(spec["consumer_uid"]), target_oid,
                            str(spec["consumer_name"]), end, baseline_offset=-2.4,
                        )
                    )
                external_lines.append(
                    self._new_connection_group(
                        str(spec["line_uid"]), str(spec["line_oid"]),
                        [cable_oids[index], target_oid],
                        self._orthogonal_route(start, end, vertical_first=True),
                        psr_type="140000",
                        extra={"BayIndex": str(index + 1), "BayRole": str(bays[index]["role"])},
                    )
                )

            self._layer_element("Substation_Layer").append(
                self._new_station_group(
                    station_uid, station_oid, station_name, station_bounds,
                    {"BayCount": str(len(bays)), "BusbarPosition": busbar_position},
                )
            )
            self._layer_element("BusbarSection_Layer").append(
                self._new_busbar_group(
                    bus_uid, bus_oid, upper_oids,
                    [(max(station_bounds.left + 0.25, min(bay_xs) - 1.2), bus_y), (min(station_bounds.right - 0.25, max(bay_xs) + 1.2), bus_y)],
                )
            )
            for group in internal_groups:
                self._layer_element("ConnLine_Layer").append(group)
            for group in external_lines:
                self._layer_element("ConnLine_Layer").append(group)
            for group in cable_groups:
                self._layer_element("Junction_Layer").append(group)
            for layer, group in device_groups:
                self._layer_element(layer).append(group)
            for group in consumers:
                self._layer_element("EnergyConsumer_Layer").append(group)
            for label_index, (uid, oid, bay, center) in enumerate(zip(device_uids, device_oids, bays, bay_centers)):
                self._layer_element("Text_Layer").append(
                    self._new_station_equipment_text_group(
                        uid, oid, str(bay["object_name"]), (center[0] + local_plan.label_positions[0][0] - local_plan.bay_xs[0], station_bounds.top + local_plan.label_positions[label_index][1])
                    )
                )
            self._layer_element("Text_Layer").append(
                self._new_text_group(
                    station_uid, station_oid, station_name,
                    (station_bounds.center[0], station_bounds.top),
                )
            )
            for group in consumer_texts:
                self._layer_element("Text_Layer").append(group)

            created = [
                station_uid, bus_uid, *device_uids, *upper_uids, *lower_uids,
                *cable_uids,
                *[str(spec["line_uid"]) for spec in external_specs.values()],
                *[str(spec["consumer_uid"]) for spec in external_specs.values() if spec["kind"] == "new_consumer"],
            ]
            result = self._finish_add(snapshot, "", created)
            result.warnings.append(
                f"已创建 {len(bays)} 个独立间隔，其中 {len(external_specs)} 个具有站外连接；未拆分任何既有馈线。"
            )
            return result
        except Exception:
            self._restore(snapshot)
            raise

    def add_branch_network(
        self,
        origin_query: str,
        devices: list[dict[str, str]],
        termination: dict[str, object] | None = None,
        direction: str = "auto",
        station_device_count: int | None = None,
    ) -> AddResult:
        """Grow an ordered terminal-to-terminal device branch from a busbar."""
        self._require_editable_document()
        normalized = self._normalize_chain_devices(devices)
        if station_device_count is not None and (
            type(station_device_count) is not int or not 0 <= station_device_count <= len(normalized)
        ):
            raise ValueError('station_device_count 必须是 0 到设备数量之间的整数')
        origin = self._connection_target_record(
            self.resolve_edit_target(origin_query), (0.0, 0.0)
        )
        if origin.layer.lower() != "busbarsection_layer":
            raise ValueError("通用分支的起点必须是母线或包含母线的站房")
        termination = termination or {"kind": "open_cable_head", "object_name": ""}
        kind = str(termination.get("kind", "open_cable_head")).strip()
        if kind not in {"existing", "new_consumer", "open_cable_head"}:
            raise ValueError(f"不支持的分支末端类型：{kind}")
        direction = {
            "上": "top", "下": "bottom", "左": "left", "右": "right", "自动": "auto",
        }.get(direction.strip().lower(), direction.strip().lower())
        if direction not in {"auto", "top", "bottom", "left", "right"}:
            raise ValueError("分支方向仅支持 auto/top/bottom/left/right")

        origin_center = origin.bounds.center if origin.bounds else (0.0, 0.0)
        tangent = self._branch_tangent(origin, direction)
        origin_point = self._record_connection_point(
            origin,
            (origin_center[0] + tangent[0] * 20, origin_center[1] + tangent[1] * 20),
        )
        half_lengths = [self._device_half_length(item["device_type"], origin_point) for item in normalized]
        layout_config = branch_layout.settings()
        gap = layout_config['device_gap']
        lead = layout_config['lead_length']
        centers: list[tuple[float, float]] = []
        cursor = lead
        for half_length in half_lengths:
            cursor += half_length
            centers.append(
                (origin_point[0] + tangent[0] * cursor, origin_point[1] + tangent[1] * cursor)
            )
            cursor += half_length + gap

        station = branch_layout.owner_station(self, origin)
        station_bounds = None
        branch_plan = None
        internal_count = 0
        if station is None and station_device_count not in (None, 0):
            raise ValueError('起点没有所属站房，不能指定站内设备')
        if station:
            from . import station_profile
            label_cfg = station_profile.resolve(self, origin_point)
            layout_config['device_templates'] = {
                item['device_type']: station_profile.device_template(self,item['device_type'],origin_point)
                for item in normalized}
            half_lengths = [
                math.dist(*pair) / 2 if (template is not None and
                    (pair := self._principal_terminal_pair(template)))
                else self._device_half_length(item['device_type'], origin_point)
                for item in normalized
                for template in [layout_config['device_templates'][item['device_type']]]]
            for key in ('device_gap', 'lead_length', 'border_margin'):
                layout_config[key] = label_cfg[key]
            gap, lead = layout_config['device_gap'], layout_config['lead_length']
            layout_config['label_config'] = label_cfg
            label_depth = max(len(station_layout.wrap_label(item["object_name"], label_cfg["label_max_units"])) for item in normalized) * label_cfg["label_font_size"] * label_cfg["line_height_ratio"]
            layout_config["label_clearance"] = (label_cfg["device_gap"] + label_cfg["label_max_units"] * label_cfg["label_font_size"] if tangent[1] else label_cfg["device_gap"] + label_depth)
            # Labels are placed beside the column and checked independently;
            # their height must not inflate every electrical symbol's length.
            planned_lengths = list(half_lengths)
            if kind == 'new_consumer':
                probe = self._new_energy_consumer_group('__plan__', '__plan__', '', [], origin_point)
                symbols = {n.get('id'): n for n in self.tree.getroot().iter() if n.get('id')}
                footprint = self._bounds(probe, symbols)
                if footprint:
                    layout_config['terminal_clearance'] = max(
                        abs(footprint.left-origin_point[0]), abs(footprint.right-origin_point[0]),
                        abs(footprint.top-origin_point[1]), abs(footprint.bottom-origin_point[1]))
            layout_config["termination"] = termination
            branch_plan = branch_layout.plan(
                self, origin, station, tangent, normalized, planned_lengths, layout_config, station_device_count)
            origin_point, centers, station_bounds, internal_count = branch_plan
            tangent = branch_plan.tangent or tangent
            layout_config['device_scale'] = branch_plan.device_scale
            layout_config['label_config'] = branch_plan.label_config

        original_uids = set(self.records)
        snapshot = self.to_bytes()
        try:
            if branch_plan is not None and branch_plan.label_moves:
                from .local_labels import apply_moves
                apply_moves(self, branch_plan.label_moves)
            if station_bounds:
                for uid, path in (branch_plan.line_updates or {}).items():
                    branch_layout.replace_outline(self, self.records[uid], path)
                box = station_bounds
                branch_layout.replace_outline(self, station, [
                    (box.left, box.top), (box.right, box.top),
                    (box.right, box.bottom), (box.left, box.bottom)], closed=True)
                paths = self.geometry_paths(origin.uid)
                if len(paths) != 1 or len(paths[0]) != 2:
                    raise ValueError('当前母线不是直线，无法安全扩展新增间隔')
                points = branch_layout.expanded_bus_points(
                    origin.bounds, station.bounds, box, origin_point, bool(tangent[1]))
                branch_layout.replace_outline(self, origin, points)
            reserved_oids: set[str] = set()
            reserved_uids: set[str] = set()
            device_oids: list[str] = []
            device_uids: list[str] = []
            for item in normalized:
                oid = self._unique_object_id(
                    self._added_object_id(item["device_type"], item["object_name"]), reserved_oids
                )
                reserved_oids.add(oid)
                uid = self._unique_uid(
                    f"ADD_{item['device_type']}_{self._safe_id(item['object_name'])}", reserved_uids
                )
                reserved_uids.add(uid)
                device_oids.append(oid)
                device_uids.append(uid)
            origin_oid = self._object_id(origin)
            segment_oids = [
                self._unique_object_id(
                    f"ADD-BR-{self._safe_id(origin_oid)}-{index + 1}", reserved_oids
                )
                for index in range(len(normalized) + 1)
            ]
            reserved_oids.update(segment_oids)
            segment_uids: list[str] = []
            for index in range(len(segment_oids)):
                uid = self._unique_uid(
                    f"ADD_Branch_{self._safe_id(origin_oid)}-{index + 1}", reserved_uids
                )
                reserved_uids.add(uid)
                segment_uids.append(uid)

            device_groups: list[tuple[str, ET.Element]] = []
            device_terminals: list[tuple[tuple[float, float], tuple[float, float]]] = []
            for index, (item, center) in enumerate(zip(normalized, centers)):
                layer, psr_type = self._device_spec(item["device_type"])
                group, terminals = self._new_oriented_device_group(
                    layer, device_uids[index], device_oids[index], item["object_name"],
                    psr_type, [segment_oids[index], segment_oids[index + 1]],
                    center, tangent,
                    {"BranchOrigin": origin_oid, "BranchIndex": str(index + 1),
                     **({"OwnerStation": self._object_id(station)} if station and index < internal_count else {})},
                    template=layout_config.get('device_templates', {}).get(item['device_type']),
                    scale=layout_config.get('device_scale',1.),
                )
                device_groups.append((layer, group))
                device_terminals.append(terminals)

            end_point = (
                device_terminals[-1][1][0] + tangent[0] * lead,
                device_terminals[-1][1][1] + tangent[1] * lead,
            )
            if station_bounds and kind != 'existing':
                clearance = layout_config['external_clearance']
                x, y = end_point
                if tangent[1] > 0:
                    y = max(y, station_bounds.bottom + clearance)
                elif tangent[1] < 0:
                    y = min(y, station_bounds.top - clearance)
                elif tangent[0] > 0:
                    x = max(x, station_bounds.right + clearance)
                else:
                    x = min(x, station_bounds.left - clearance)
                end_point = (x, y)
            if branch_plan is not None and branch_plan.endpoint is not None:
                end_point = branch_plan.endpoint
            terminal_oid: str
            terminal_uid = ""
            terminal_group: ET.Element | None = None
            terminal_text: ET.Element | None = None
            if kind == "existing":
                target_query = str(termination.get("target", "")).strip()
                if not target_query:
                    raise ValueError("分支末端缺少既有连接目标")
                target = self._connection_target_record(
                    self.resolve_edit_target(target_query), device_terminals[-1][1]
                )
                if target.uid == origin.uid:
                    raise ValueError("分支起点和末端不能是同一个图元")
                self._assert_connection_capacity(target)
                terminal_oid = self._object_id(target)
                end_point = self._record_connection_point(target, device_terminals[-1][1])
                self._ensure_ref(target.element, segment_oids[-1])
            elif kind == "new_consumer":
                reserved_names = {
                    record.metadata.get("ObjectName", "") for record in self.records.values()
                } | {item["object_name"] for item in normalized}
                name = str(termination.get("object_name", "")).strip()
                name = name or self._next_added_name("consumer", reserved_names)
                if name in reserved_names:
                    raise ValueError(f"设备名称已存在或重复：{name}")
                terminal_oid = self._unique_object_id(
                    self._added_object_id("consumer", name), reserved_oids
                )
                terminal_uid = self._unique_uid(
                    f"ADD_EnergyConsumer_{self._safe_id(name)}", reserved_uids
                )
                terminal_group = self._new_energy_consumer_group(
                    terminal_uid, terminal_oid, name, [segment_oids[-1]], end_point,
                    {"BranchOrigin": origin_oid},
                )
                terminal_text = (self._new_station_equipment_text_group(
                    terminal_uid, terminal_oid, name,
                    branch_plan.terminal_label_position or (end_point[0]+gap,end_point[1]),
                    config=layout_config['label_config']) if station else self._new_text_group(
                    terminal_uid, terminal_oid, name, end_point, baseline_offset=-2.4))
            else:
                reserved_names = {
                    record.metadata.get("ObjectName", "") for record in self.records.values()
                } | {item["object_name"] for item in normalized}
                name = str(termination.get("object_name", "")).strip()
                name = name or self._next_added_name("cable_head", reserved_names)
                if name in reserved_names:
                    raise ValueError(f"设备名称已存在或重复：{name}")
                terminal_oid = self._unique_object_id(
                    self._added_object_id("cable_head", name), reserved_oids
                )
                terminal_uid = self._unique_uid(
                    f"ADD_Junction_{self._safe_id(name)}", reserved_uids
                )
                terminal_group = self._new_cable_head_group(
                    terminal_uid, terminal_oid, name, [segment_oids[-1]], end_point,
                    {"BranchOrigin": origin_oid, "BranchRole": "OpenEnd"},
                    direction=(self._unit_vector(branch_plan.tail[-2], branch_plan.tail[-1])
                               if branch_plan is not None and branch_plan.tail and len(branch_plan.tail)>1 else tangent),
                )

            segment_refs = [[origin_oid, device_oids[0]]]
            segment_refs.extend(
                [device_oids[index], device_oids[index + 1]]
                for index in range(len(device_oids) - 1)
            )
            segment_refs.append([device_oids[-1], terminal_oid])
            segment_paths: list[list[tuple[float, float]]] = [
                [origin_point, device_terminals[0][0]]
            ]
            segment_paths.extend(
                [device_terminals[index][1], device_terminals[index + 1][0]]
                for index in range(len(device_terminals) - 1)
            )
            segment_paths.append(
                self._orthogonal_route(
                    device_terminals[-1][1], end_point,
                    vertical_first=abs(tangent[1]) >= abs(tangent[0]),
                )
            )
            if branch_plan is not None and branch_plan.connections is not None:
                segment_paths[:-1] = branch_plan.connections
            if branch_plan is not None and branch_plan.tail is not None:
                segment_paths[-1] = branch_plan.tail
            if station_bounds and kind == 'existing' and (branch_plan is None or branch_plan.tail is None):
                # The final connection may leave the reserved straight lane.
                # Plan it against the same local obstacles, retaining the
                # explicitly resolved endpoint and the first outward lead.
                routing_config = local_insertion.settings()
                last_port = device_terminals[-1][1]
                escape = (last_port[0]+tangent[0]*lead, last_port[1]+tangent[1]*lead)
                ignored = {origin.uid, station.uid, target.uid}
                obstacles = [box for uid, record in self.records.items() if uid not in ignored
                             for box in branch_layout.contact_obstacles(record,
                                 local_insertion.record_obstacles(self, record, routing_config['obstacle_margin']),
                                 target, end_point)]
                if any(local_insertion.blocked(last_port, escape, box) for box in obstacles):
                    raise ValueError('新增间隔的引出口被现有图元阻挡，本次编辑已回滚')
                symbols = {n.get('id'): n for n in self.tree.getroot().iter() if n.get('id')}
                for _, group in device_groups:
                    bounds = self._bounds(group, symbols)
                    if bounds:
                        obstacles.append((bounds.left, bounds.top, bounds.right, bounds.bottom))
                pad = routing_config['station_clearance']
                region = (min(escape[0],end_point[0])-pad,min(escape[1],end_point[1])-pad,
                          max(escape[0],end_point[0])+pad,max(escape[1],end_point[1])+pad)
                diagnostic = {}
                tail = local_insertion.route(escape,end_point,obstacles,region,routing_config['max_grid_nodes'],
                                             bend_penalty=routing_config['bend_penalty'],diagnostics=diagnostic)
                if tail is None:
                    if diagnostic.get('budget_exhausted'):
                        raise local_insertion.SearchBudgetError('新增间隔接线达到局部寻路预算，尚不能确定可行路径，本次编辑已回滚')
                    raise ValueError('新增间隔到既有目标之间没有找到无碰撞的局部路径，本次编辑已回滚')
                segment_paths[-1] = self._clean_polyline([last_port,*tail])
            segment_groups = [
                self._new_connection_group(uid, oid, refs, points, psr_type="140000")
                for uid, oid, refs, points in zip(
                    segment_uids, segment_oids, segment_refs, segment_paths
                )
            ]
            if branch_plan is not None:
                from .crossings import decorate
                decorate(self, segment_groups[-1], segment_paths[-1], branch_plan.crossings or [])
            self._ensure_ref(origin.element, segment_oids[0])
            for group in segment_groups:
                self._layer_element("ConnLine_Layer").append(group)
            for layer, group in device_groups:
                self._layer_element(layer).append(group)
            if terminal_group is not None:
                layer = "EnergyConsumer_Layer" if kind == "new_consumer" else "Junction_Layer"
                self._layer_element(layer).append(terminal_group)
            for label_index, (uid, oid, item, center) in enumerate(zip(device_uids, device_oids, normalized, centers)):
                self._layer_element("Text_Layer").append(
                    self._new_station_equipment_text_group(
                        uid, oid, item["object_name"],
                        (branch_plan.label_positions[label_index] if branch_plan is not None and branch_plan.label_positions else
                         (center[0] + station_layout.settings()["device_gap"], center[1]) if tangent[1]
                        else (center[0], center[1] + station_layout.settings()["device_gap"])),
                        config=layout_config.get('label_config'),
                    )
                )
            if terminal_text is not None:
                self._layer_element("Text_Layer").append(terminal_text)
            created = [*segment_uids, *device_uids]
            if terminal_uid:
                created.append(terminal_uid)
            if station_bounds:
                self.rebuild_index()
                for uid in device_uids[:internal_count]:
                    bounds = self.records[uid].bounds
                    if not bounds or not all(station_bounds.contains(point, margin=0.001) for point in (
                        (bounds.left, bounds.top), (bounds.right, bounds.bottom))):
                        raise ValueError('新增站内设备超出站房边框，本次编辑已回滚')
                for uid in device_uids[internal_count:]:
                    bounds = self.records[uid].bounds
                    if not bounds or local_insertion.overlaps(
                        (bounds.left, bounds.top, bounds.right, bounds.bottom),
                        (station_bounds.left, station_bounds.top, station_bounds.right, station_bounds.bottom),
                    ):
                        raise ValueError('新增站外设备进入站房边框，本次编辑已回滚')
            if station_bounds:
                ignored = {origin.uid, station.uid}
                if kind == 'existing':
                    ignored.add(target.uid)
                contacts = {segment_uids[-1]: (target, end_point)} if kind == 'existing' else None
                branch_layout.verify_materialized(self, set(self.records)-original_uids, ignored, contacts)
            result = self._finish_add(snapshot, "", created)
            if station_bounds:
                crossing_count = len(branch_plan.crossings or [])
                if branch_plan.device_scale < 1.:
                    result.warnings.append(
                        f'新增站内设备及标签按 {branch_plan.device_scale:.0%} 统一缩放，保持符号比例、串联顺序和端子连接。')
                if crossing_count:
                    result.warnings.append(f"已绘制 {crossing_count} 处非电气跨线桥，交叉处不连接，原线路连接关系保持不变。")
                if branch_plan.line_updates:
                    result.warnings.append(f"已局部重排同母线下 {len(branch_plan.line_updates)} 条新增支路接线，原有设备及末端位置保持不变。")
                if branch_plan.label_moves:
                    result.warnings.append(f"已局部避让 {len(branch_plan.label_moves)} 处标签，设备及端子位置保持不变。")
                result.warnings.append(
                    f"已在“{station.display_name}”内安排 {internal_count} 台设备，"
                    "并按需扩展母线及边框；其余设备和新增末端布置在站外出线侧。")
            result.warnings.append(
                f"已从“{origin.display_name}”生成 {len(normalized)} 台设备的有序分支，所有连接均落在设备端子上。"
            )
            return result
        except Exception:
            self._restore(snapshot)
            raise

    def _placement_base(
        self, points: list[tuple[float, float]], canvas_region: str
    ) -> tuple[float, float]:
        if points:
            return (
                sum(point[0] for point in points) / len(points),
                sum(point[1] for point in points) / len(points),
            )
        bounds = self._canvas_bounds()
        regions = {
            "center": (0.5, 0.5), "中心": (0.5, 0.5),
            "top_left": (0.2, 0.2), "左上": (0.2, 0.2),
            "top_right": (0.8, 0.2), "右上": (0.8, 0.2),
            "bottom_left": (0.2, 0.8), "左下": (0.2, 0.8),
            "bottom_right": (0.8, 0.8), "右下": (0.8, 0.8),
        }
        if canvas_region not in regions:
            raise ValueError("无法识别画布区域；支持中心、左上、右上、左下、右下")
        rx, ry = regions[canvas_region]
        return (bounds.left + bounds.width * rx, bounds.top + bounds.height * ry)

    def _canvas_bounds(self) -> Bounds:
        root = self.tree.getroot()
        values = _numbers(root.get("viewBox", ""))
        if len(values) >= 4:
            return Bounds(values[0], values[1], values[0] + values[2], values[1] + values[3])
        records = [record.bounds for record in self.records.values() if record.bounds]
        if records:
            return Bounds(
                min(bounds.left for bounds in records), min(bounds.top for bounds in records),
                max(bounds.right for bounds in records), max(bounds.bottom for bounds in records),
            )
        return Bounds(0.0, 0.0, 100.0, 100.0)

    def _free_placement_bounds(
        self, base: tuple[float, float], width: float, height: float, side: str
    ) -> Bounds:
        clearance = 5.0
        candidates = {
            "top": Bounds(base[0] - width / 2, base[1] - clearance - height, base[0] + width / 2, base[1] - clearance),
            "bottom": Bounds(base[0] - width / 2, base[1] + clearance, base[0] + width / 2, base[1] + clearance + height),
            "left": Bounds(base[0] - clearance - width, base[1] - height / 2, base[0] - clearance, base[1] + height / 2),
            "right": Bounds(base[0] + clearance, base[1] - height / 2, base[0] + clearance + width, base[1] + height / 2),
        }
        if side not in {*candidates, "auto"}:
            raise ValueError("站房相对位置仅支持 auto/top/bottom/left/right")
        canvas = self._canvas_bounds()

        def score(candidate: Bounds) -> float:
            overlap_score = 0.0
            for record in self.records.values():
                if not record.bounds or record.layer.lower() in {"text_layer", "background_layer"}:
                    continue
                overlap_x = min(candidate.right, record.bounds.right) - max(candidate.left, record.bounds.left)
                overlap_y = min(candidate.bottom, record.bounds.bottom) - max(candidate.top, record.bounds.top)
                if overlap_x > 0 and overlap_y > 0:
                    overlap_score += overlap_x * overlap_y * (8 if record.is_station else 1)
            outside = (
                max(0.0, canvas.left - candidate.left)
                + max(0.0, candidate.right - canvas.right)
                + max(0.0, canvas.top - candidate.top)
                + max(0.0, candidate.bottom - canvas.bottom)
            )
            return overlap_score + outside * max(width, height) * 20

        allowed = [candidates[side]] if side != "auto" else list(candidates.values())
        return min(enumerate(allowed), key=lambda item: (score(item[1]), item[0]))[1]

    def _connection_target_record(
        self, record: SvgRecord, toward: tuple[float, float]
    ) -> SvgRecord:
        if not record.is_station:
            return record
        members = [self.records[uid] for uid in self.station_members(record.uid) if uid != record.uid]
        for layer in ("busbarsection_layer", "junction_layer"):
            candidates = [member for member in members if member.layer.lower() == layer and member.bounds]
            if candidates:
                return min(candidates, key=lambda item: math.dist(item.bounds.center, toward))
        raise ValueError(f"站房“{record.display_name}”内部没有可安全连接的母线或电缆端头")

    def _assert_connection_capacity(self, record: SvgRecord) -> None:
        if record.layer.lower() not in {
            "breaker_layer", "compositeswitch_layer", "disconnector_layer", "powertransformer_layer"
        }:
            return
        resolved = {
            other.uid for ref in record.refs if (other := self.record_for_alias(ref)) is not None
        }
        if len(resolved) >= 2:
            raise ValueError(
                f"“{record.display_name}”的两个端子均已占用，不能再建立第三条虚假连接；请指定母线、线路或空闲端口"
            )

    def _record_connection_point(
        self, record: SvgRecord, toward: tuple[float, float]
    ) -> tuple[float, float]:
        terminals = self._record_terminal_points(record)
        if terminals:
            return min(terminals, key=lambda point: math.dist(point, toward))
        paths = self.geometry_paths(record.uid)
        if paths:
            candidates = [self._nearest_point_on_polyline(toward, path) for path in paths]
            return min(candidates, key=lambda point: math.dist(point, toward))
        if record.bounds:
            return record.bounds.center
        raise ValueError(f"图元“{record.display_name}”没有可用连接坐标")

    @staticmethod
    def _nearest_point_on_polyline(
        point: tuple[float, float], path: list[tuple[float, float]]
    ) -> tuple[float, float]:
        if len(path) == 1:
            return path[0]
        nearest: tuple[float, tuple[float, float]] | None = None
        for first, second in zip(path, path[1:]):
            dx, dy = second[0] - first[0], second[1] - first[1]
            length_squared = dx * dx + dy * dy
            if not length_squared:
                projected = first
            else:
                ratio = max(
                    0.0,
                    min(
                        1.0,
                        ((point[0] - first[0]) * dx + (point[1] - first[1]) * dy)
                        / length_squared,
                    ),
                )
                projected = (first[0] + ratio * dx, first[1] + ratio * dy)
            candidate = (math.dist(point, projected), projected)
            if nearest is None or candidate[0] < nearest[0]:
                nearest = candidate
        return nearest[1] if nearest else path[0]

    @staticmethod
    def _orthogonal_route(
        start: tuple[float, float], end: tuple[float, float], vertical_first: bool
    ) -> list[tuple[float, float]]:
        if math.dist(start, end) < 1e-7:
            raise ValueError("新增连接线的两个端点重合")
        bend = (start[0], end[1]) if vertical_first else (end[0], start[1])
        return SvgDocument._clean_polyline([start, bend, end])

    def _branch_tangent(self, origin: SvgRecord, direction: str) -> tuple[float, float]:
        explicit = {
            "top": (0.0, -1.0), "bottom": (0.0, 1.0),
            "left": (-1.0, 0.0), "right": (1.0, 0.0),
        }
        if direction in explicit:
            return explicit[direction]
        station = branch_layout.owner_station(self, origin)
        if station:
            return branch_layout.inward_direction(origin, station, self)
        paths = self.geometry_paths(origin.uid)
        if paths and len(paths[0]) >= 2:
            first, last = paths[0][0], paths[0][-1]
            axis = self._unit_vector(first, last)
            candidates = [(-axis[1], axis[0]), (axis[1], -axis[0])]
        else:
            candidates = [(0.0, 1.0), (0.0, -1.0)]
        canvas = self._canvas_bounds()
        center = origin.bounds.center if origin.bounds else canvas.center
        return max(
            candidates,
            key=lambda tangent: min(
                (canvas.right - center[0]) if tangent[0] > 0 else (center[0] - canvas.left) if tangent[0] < 0 else math.inf,
                (canvas.bottom - center[1]) if tangent[1] > 0 else (center[1] - canvas.top) if tangent[1] < 0 else math.inf,
            ),
        )

    @staticmethod
    def _clean_polyline(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        cleaned: list[tuple[float, float]] = []
        for point in points:
            if cleaned and math.dist(cleaned[-1], point) < 1e-7:
                continue
            cleaned.append(point)
            while len(cleaned) >= 3:
                first, middle, last = cleaned[-3:]
                cross = (middle[0] - first[0]) * (last[1] - middle[1]) - (middle[1] - first[1]) * (last[0] - middle[0])
                forward = (middle[0] - first[0]) * (last[0] - middle[0]) + (middle[1] - first[1]) * (last[1] - middle[1])
                if abs(cross) > 1e-7 or forward < -1e-7:
                    break
                cleaned.pop(-2)
        return cleaned

    def _prepare_line_insertion(
        self, line_uid: str, point: tuple[float, float]
    ) -> tuple[SvgRecord, list[list[tuple[float, float]]], list[SvgRecord], list[SvgRecord]]:
        line = self.records.get(line_uid)
        if line is None:
            raise KeyError(line_uid)
        if line.layer.lower() not in LINE_LAYERS:
            raise ValueError("只能在线路、连接线或母线上选择串入位置")
        geometry = self.geometry_paths(line_uid)
        if len(geometry) != 1 or len(geometry[0]) < 2:
            raise ValueError("当前仅支持具有单条明确折线路径的线路图元")
        paths = self._split_polyline(geometry[0], point)
        adjacency = self.topology_adjacency(include_virtual=False)
        neighbors = [self.records[uid] for uid in sorted(adjacency.get(line_uid, set()))]
        if len(neighbors) < 2:
            raise ValueError("线路两端连接图元不足，拒绝新增以免形成悬空拓扑")
        start, end = geometry[0][0], geometry[0][-1]
        left: list[SvgRecord] = []
        right: list[SvgRecord] = []
        unresolved: list[SvgRecord] = []
        conflicting: list[str] = []
        tolerance = max(1e-6, math.dist(start, end) * 1e-6)
        for record in neighbors:
            contacts = self._record_terminal_points(record)
            if not contacts:
                contacts = [p for path in self.geometry_paths(record.uid)
                            if len(path) >= 2 for p in (path[0], path[-1])]
            if not contacts:
                unresolved.append(record)
                continue
            distances = [min(math.dist(p, endpoint) for p in contacts)
                         for endpoint in (start, end)]
            if abs(distances[0] - distances[1]) <= tolerance:
                if max(distances) <= tolerance:
                    conflicting.append(record.metadata.get("ObjectName") or record.uid)
                else:
                    unresolved.append(record)
            else:
                (left if distances[0] < distances[1] else right).append(record)

        # Only propagate a side through connectivity after removing the split
        # line. Rings that reach both sides remain ambiguous.
        def reachable(seeds: list[SvgRecord]) -> set[str]:
            seen = {line_uid}
            queue = deque(record.uid for record in seeds)
            while queue:
                uid = queue.popleft()
                if uid in seen:
                    continue
                seen.add(uid)
                queue.extend(adjacency.get(uid, set()) - seen)
            return seen - {line_uid}

        left_reachable, right_reachable = reachable(left), reachable(right)
        ambiguous: list[str] = list(conflicting)
        for record in unresolved:
            on_left = record.uid in left_reachable
            on_right = record.uid in right_reachable
            if on_left != on_right:
                (left if on_left else right).append(record)
            else:
                ambiguous.append(record.metadata.get("ObjectName") or record.uid)
        if ambiguous or not left or not right:
            details = "、".join(ambiguous or [r.metadata.get("ObjectName") or r.uid for r in neighbors])
            raise ValueError(f"无法把原线路连接关系可靠地区分为首端与尾端；请核对连接端子：{details}")
        return line, paths, left, right

    @staticmethod
    def _split_polyline(
        points: list[tuple[float, float]], point: tuple[float, float]
    ) -> list[list[tuple[float, float]]]:
        nearest: tuple[float, int, tuple[float, float]] | None = None
        for index, (first, second) in enumerate(zip(points, points[1:])):
            dx, dy = second[0] - first[0], second[1] - first[1]
            length_squared = dx * dx + dy * dy
            if not length_squared:
                continue
            ratio = max(0.0, min(1.0, ((point[0] - first[0]) * dx + (point[1] - first[1]) * dy) / length_squared))
            projected = (first[0] + ratio * dx, first[1] + ratio * dy)
            candidate = (math.dist(point, projected), index, projected)
            if nearest is None or candidate[0] < nearest[0]:
                nearest = candidate
        if nearest is None:
            raise ValueError("线路没有可用于串入的有效线段")
        _, index, projected = nearest
        if math.dist(projected, points[0]) < 0.05 or math.dist(projected, points[-1]) < 0.05:
            raise ValueError("串入位置不能位于线路端点，请向线路中部移动")
        left = points[: index + 1]
        if not left or math.dist(left[-1], projected) >= 1e-7:
            left.append(projected)
        right = points[index + 1 :]
        if not right or math.dist(projected, right[0]) >= 1e-7:
            right.insert(0, projected)
        return [left, right]

    def _replace_original_line(
        self,
        line: SvgRecord,
        left_group: ET.Element,
        right_group: ET.Element,
        segment_ids: tuple[str, str],
        left: list[SvgRecord],
        right: list[SvgRecord],
    ) -> None:
        self._replace_original_line_chain(
            line,
            [left_group, right_group],
            list(segment_ids),
            left,
            right,
        )

    def _replace_original_line_chain(
        self,
        line: SvgRecord,
        groups: list[ET.Element],
        segment_ids: list[str],
        left: list[SvgRecord],
        right: list[SvgRecord],
    ) -> None:
        old_aliases = set(line.aliases)
        for record in left:
            self._replace_refs(record.element, old_aliases, segment_ids[0])
            self._ensure_ref(record.element, segment_ids[0])
        for record in right:
            self._replace_refs(record.element, old_aliases, segment_ids[-1])
            self._ensure_ref(record.element, segment_ids[-1])
        index = list(line.parent).index(line.element)
        line.parent.remove(line.element)
        for offset, group in enumerate(groups):
            line.parent.insert(index + offset, group)

    def _clone_line_group(
        self,
        line: SvgRecord,
        uid: str,
        object_id: str,
        refs: list[str],
        points: list[tuple[float, float]],
    ) -> ET.Element:
        group = deepcopy(line.element)
        group.set("id", uid)
        geometry = next(
            (node for node in group.iter() if local_name(node.tag) in {"line", "polyline"}),
            None,
        )
        if geometry is None:
            raise ValueError("找不到可拆分的 line/polyline 几何节点")
        if geometry.get("transform"):
            raise ValueError("带局部 transform 的线路暂不允许直接拆分")
        namespace = geometry.tag.rsplit("}", 1)[0] + "}" if "}" in geometry.tag else ""
        geometry.tag = f"{namespace}polyline"
        for attribute in ("x1", "y1", "x2", "y2"):
            geometry.attrib.pop(attribute, None)
        geometry.set("points", " ".join(f"{x:.6f},{y:.6f}" for x, y in points))
        name = line.metadata.get("ObjectName", "")
        self._set_metadata(group, object_id, f"{name}-{object_id.rsplit('-', 1)[-1]}" if name else "", line.metadata.get("PSRType", "0201"), refs, line.layer)
        return group

    def _station_device_groups(
        self, bays, device_uids, device_oids, upper_oids, lower_oids,
        centers, device_axis, *, templates=None,
    ):
        """Materialize planned bay devices; placement and ID allocation stay upstream."""
        groups: list[tuple[str, ET.Element]] = []
        terminals: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for index, (uid, oid, bay, center) in enumerate(
            zip(device_uids, device_oids, bays, centers)
        ):
            layer, psr_type = self._device_spec(str(bay["device_type"]))
            metadata = {"BayIndex": str(index + 1), "BayRole": str(bay["role"])}
            if bay["role"] == "spare":
                metadata["OperationalStatus"] = "Spare"
            group, terminal_pair = self._new_oriented_device_group(
                layer, uid, oid, str(bay["object_name"]), psr_type,
                [upper_oids[index], lower_oids[index]], center, device_axis,
                extra=metadata,
                template=templates[index] if templates is not None else None,
            )
            groups.append((layer, group))
            terminals.append(terminal_pair)
        return groups, terminals

    def _new_oriented_device_group(
        self,
        layer: str,
        uid: str,
        object_id: str,
        object_name: str,
        psr_type: str,
        refs: list[str],
        center: tuple[float, float],
        tangent: tuple[float, float],
        extra: dict[str, str] | None = None,
        template=None,
        scale: float = 1.,
    ) -> tuple[ET.Element, tuple[tuple[float, float], tuple[float, float]]]:
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        template = template if template is not None else self._nearest_template(layer, center)
        terminal_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
        if template and template.bounds:
            template_terminals = self._principal_terminal_pair(template)
            if template_terminals:
                first, second = template_terminals
                axis = self._unit_vector(first, second)
                half_length = math.dist(first, second) / 2
                source_center = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
            else:
                axis = (1.0, 0.0) if template.bounds.width >= template.bounds.height else (0.0, 1.0)
                half_length = max(template.bounds.width, template.bounds.height, 2.0) / 2
                source_center = template.bounds.center
            angle = math.degrees(math.atan2(tangent[1], tangent[0]) - math.atan2(axis[1], axis[0]))
            radians = math.radians(angle)
            rotation = (math.cos(radians), math.sin(radians), -math.sin(radians), math.cos(radians), 0, 0)
            transform = self._matrix_multiply(
                self._matrix_multiply((1, 0, 0, 1, center[0], center[1]), rotation),
                (1, 0, 0, 1, -source_center[0], -source_center[1]),
            )
            wrapper = ET.SubElement(
                group,
                self._svg_tag("g"),
                {
                    "transform": (
                        f"translate({center[0]:.6f},{center[1]:.6f}) "
                        f"rotate({angle:.6f}) "
                        f"translate({-source_center[0]:.6f},{-source_center[1]:.6f})"
                    )
                },
            )
            for child in template.element:
                if local_name(child.tag) != "metadata":
                    wrapper.append(deepcopy(child))
            if template_terminals:
                transformed = [self._transform_point(transform, point) for point in template_terminals]
                transformed.sort(key=lambda point: point[0] * tangent[0] + point[1] * tangent[1])
                terminal_pair = transformed[0], transformed[1]
        else:
            half_length = 1.5
            angle = math.degrees(math.atan2(tangent[1], tangent[0]))
            wrapper = ET.SubElement(
                group,
                self._svg_tag("g"),
                {"transform": f"translate({center[0]:.6f},{center[1]:.6f}) rotate({angle:.6f})"},
            )
            ET.SubElement(wrapper, self._svg_tag("rect"), {
                "x": f"{-half_length:.6f}", "y": "-0.8", "width": f"{half_length * 2:.6f}", "height": "1.6",
                "fill": "none", "stroke": "rgb(255,0,0)", "stroke-width": "0.1",
            })
        if terminal_pair is None:
            terminal_pair = (
                (center[0] - tangent[0] * half_length, center[1] - tangent[1] * half_length),
                (center[0] + tangent[0] * half_length, center[1] + tangent[1] * half_length),
            )
            terminal_symbol = self._ensure_terminal_symbol()
            for index, terminal in enumerate(terminal_pair, 1):
                ET.SubElement(group, self._svg_tag("use"), {
                    f"{{{XLINK}}}href": f"#{terminal_symbol}",
                    "terminal-index": str(index),
                    "type": "0",
                    "x": f"{terminal[0]:.6f}",
                    "y": f"{terminal[1]:.6f}",
                })
        if scale != 1.:
            scaled = ET.Element(self._svg_tag('g'), {'transform':
                f'translate({center[0]:.9f},{center[1]:.9f}) scale({scale:.9f}) translate({-center[0]:.9f},{-center[1]:.9f})'})
            for child in list(group):
                group.remove(child)
                scaled.append(child)
            group.append(scaled)
            terminal_pair = tuple((center[0]+(p[0]-center[0])*scale,
                                   center[1]+(p[1]-center[1])*scale) for p in terminal_pair)
        from .station_style import normalize_device_strokes
        normalize_device_strokes(self,group,center)
        self._set_metadata(group, object_id, object_name, psr_type, refs, layer, extra)
        return group, terminal_pair

    def _ensure_terminal_symbol(self) -> str:
        root = self.tree.getroot()
        existing = next(
            (
                node.get("id", "")
                for node in root.iter()
                if local_name(node.tag) == "symbol" and node.get("id") == "terminal"
            ),
            "",
        )
        if existing:
            return existing
        defs = next((node for node in root if local_name(node.tag) == "defs"), None)
        if defs is None:
            defs = ET.Element(self._svg_tag("defs"))
            root.insert(0, defs)
        symbol_id = self._unique_uid("terminal")
        symbol = ET.SubElement(defs, self._svg_tag("symbol"), {"id": symbol_id})
        ET.SubElement(symbol, self._svg_tag("circle"), {
            "cx": "0", "cy": "0", "r": "0.2", "fill": "none",
            "stroke": "rgb(0,200,255)", "stroke-width": "0.1",
        })
        return symbol_id

    def _principal_terminal_pair(
        self, record: SvgRecord
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        terminals = self._record_terminal_points(record)
        if len(terminals) < 2:
            return None
        return max(
            ((first, second) for index, first in enumerate(terminals) for second in terminals[index + 1 :]),
            key=lambda pair: math.dist(*pair),
        )

    def _record_terminal_points(self, record: SvgRecord) -> list[tuple[float, float]]:
        symbols = {
            node.get("id", ""): node
            for node in self.tree.getroot().iter()
            if local_name(node.tag) == "symbol" and node.get("id")
        }
        points: list[tuple[float, float]] = []

        def visit(
            element: ET.Element,
            inherited: tuple[float, float, float, float, float, float],
            active_symbols: set[str],
        ) -> None:
            matrix = self._matrix_multiply(inherited, self._parse_transform(element.get("transform", "")))
            if local_name(element.tag) == "use":
                x, y = float(element.get("x", 0)), float(element.get("y", 0))
                if element.get("terminal-index") is not None:
                    points.append(self._transform_point(matrix, (x, y)))
                    return
                href = element.get(f"{{{XLINK}}}href") or element.get("href") or next(
                    (value for key, value in element.attrib.items() if local_name(key) == "href"), ""
                )
                symbol_id = href.removeprefix("#")
                symbol = symbols.get(symbol_id)
                if symbol is not None and symbol_id not in active_symbols:
                    use_matrix = self._matrix_multiply(matrix, (1, 0, 0, 1, x, y))
                    for child in symbol:
                        visit(child, use_matrix, active_symbols | {symbol_id})
                return
            for child in element:
                if local_name(child.tag) != "metadata":
                    visit(child, matrix, active_symbols)

        visit(record.element, (1, 0, 0, 1, 0, 0), set())
        unique: list[tuple[float, float]] = []
        for point in points:
            if not any(math.dist(point, existing) < 1e-6 for existing in unique):
                unique.append(point)
        return unique

    def _new_connection_group(
        self,
        uid: str,
        object_id: str,
        refs: list[str],
        points: list[tuple[float, float]],
        psr_type: str = "360000",
        extra: dict[str, str] | None = None,
    ) -> ET.Element:
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        ET.SubElement(group, self._svg_tag("polyline"), {
            "points": " ".join(f"{x:.6f},{y:.6f}" for x, y in self._clean_polyline(points)),
            "fill": "none",
            "stroke": "rgb(0,128,0)",
            "stroke-width": "0.1",
            "class": "lkv10",
        })
        station_style.apply(group[0], station_style.resolve(self, "wire", points[0]))
        self._set_metadata(group, object_id, "", psr_type, refs, "ConnLine_Layer", extra)
        return group

    def _new_energy_consumer_group(
        self,
        uid: str,
        object_id: str,
        name: str,
        refs: list[str],
        point: tuple[float, float],
        extra: dict[str, str] | None = None,
    ) -> ET.Element:
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        template = self._nearest_template("EnergyConsumer_Layer", point)
        if template is not None and template.bounds:
            terminals = self._record_terminal_points(template)
            anchor = terminals[0] if terminals else template.bounds.center
            wrapper = ET.SubElement(
                group,
                self._svg_tag("g"),
                {"transform": f"translate({point[0] - anchor[0]:.6f},{point[1] - anchor[1]:.6f})"},
            )
            for child in template.element:
                if local_name(child.tag) != "metadata":
                    wrapper.append(deepcopy(child))
        else:
            ET.SubElement(
                group,
                self._svg_tag("circle"),
                {
                    "cx": f"{point[0]:.6f}",
                    "cy": f"{point[1]:.6f}",
                    "r": "1.750000",
                    "fill": "none",
                    "stroke": "rgb(255,0,0)",
                    "stroke-width": "0.1",
                },
            )
            label = ET.SubElement(
                group,
                self._svg_tag("text"),
                {
                    "x": f"{point[0]:.6f}",
                    "y": f"{point[1]:.6f}",
                    "dy": ".3em",
                    "font-size": "2.2",
                    "fill": "rgb(0,0,0)",
                    "stroke": "none",
                    "style": "text-anchor:middle",
                },
            )
            label.text = "J"
            terminal_symbol = self._ensure_terminal_symbol()
            ET.SubElement(
                group,
                self._svg_tag("use"),
                {
                    f"{{{XLINK}}}href": f"#{terminal_symbol}",
                    "terminal-index": "1",
                    "type": "0",
                    "x": f"{point[0]:.6f}",
                    "y": f"{point[1]:.6f}",
                },
            )
        self._set_metadata(group, object_id, name, "370000", refs, "EnergyConsumer_Layer", extra)
        return group

    def _cable_head_axis(self, record: SvgRecord) -> tuple[float, float] | None:
        """Read a triangular arrow's axis in the same coordinates as its port.

        Follow symbol instances and transforms; never infer direction from an
        axis-aligned bounding box or a nearby wire (both can be ambiguous).
        """
        symbols = {n.get("id"): n for n in self.tree.getroot().iter()
                   if local_name(n.tag) == "symbol"}
        axes = []
        def visit(node, inherited, active):
            matrix = self._matrix_multiply(inherited, self._parse_transform(node.get("transform", "")))
            tag = local_name(node.tag)
            if tag == "use":
                if node.get("terminal-index"):
                    return
                href = node.get(f"{{{XLINK}}}href") or node.get("href", "")
                key = href.removeprefix("#")
                if key in symbols and key not in active:
                    matrix = self._matrix_multiply(matrix, (1,0,0,1,float(node.get("x",0)),float(node.get("y",0))))
                    visit(symbols[key], matrix, active | {key})
                return
            if tag in {"polygon", "polyline"}:
                values = _numbers(node.get("points", ""))
                points = list(zip(values[::2], values[1::2]))
                if len(points) == 4 and points[0] == points[-1]:
                    points.pop()
                if len(points) == 3:
                    matches = []
                    for i, tip in enumerate(points):
                        a, b = points[(i+1)%3], points[(i+2)%3]
                        first, second = math.dist(tip,a), math.dist(tip,b)
                        if first > 0 and abs(first-second) <= max(first,second)*1e-5:
                            matches.append((tip, ((a[0]+b[0])/2,(a[1]+b[1])/2)))
                    if len(matches) == 1:
                        tip, base = (self._transform_point(matrix,p) for p in matches[0])
                        axis = (tip[0]-base[0],tip[1]-base[1])
                        if math.hypot(*axis) > 1e-10:
                            axes.append(axis)
            for child in node:
                if local_name(child.tag) != "metadata":
                    visit(child,matrix,active)
        visit(record.element,(1,0,0,1,0,0),set())
        return axes[0] if len(axes) == 1 else None

    def _new_cable_head_group(
        self,
        uid: str,
        object_id: str,
        name: str,
        refs: list[str],
        point: tuple[float, float],
        extra: dict[str, str] | None = None,
        *, direction: tuple[float, float] = (0.0, 1.0),
    ) -> ET.Element:
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        candidates = [
            record
            for record in self.records.values()
            if record.layer == "Junction_Layer"
            and record.metadata.get("PSRType") == "0202"
            and record.bounds
        ]
        if len(direction) != 2 or not all(math.isfinite(v) for v in direction) or math.hypot(*direction) == 0:
            raise ValueError("电缆头出线方向必须是非零有限向量")
        template, source_axis = None, None
        for candidate in sorted(candidates, key=lambda record: math.dist(record.bounds.center, point)):
            axis = self._cable_head_axis(candidate)
            if axis is not None and len(self._record_terminal_points(candidate)) == 1:
                template, source_axis = candidate, axis
                break
        if template is not None:
            anchor = self._record_terminal_points(template)[0]
            angle = math.degrees(math.atan2(direction[1], direction[0]) - math.atan2(source_axis[1], source_axis[0]))
            wrapper = ET.SubElement(group, self._svg_tag("g"), {
                "transform": f"translate({point[0]:.9f},{point[1]:.9f}) rotate({angle:.9f}) translate({-anchor[0]:.9f},{-anchor[1]:.9f})",
            })
            copied = deepcopy(template.element)
            copied.attrib.pop("id", None)
            for child in list(copied):
                if local_name(child.tag) == "metadata":
                    copied.remove(child)
            wrapper.append(copied)
        else:
            ET.SubElement(group, self._svg_tag("polygon"), {
                "points": (
                    f"{point[0] - 0.45:.6f},{point[1] - 0.35:.6f} "
                    f"{point[0] + 0.45:.6f},{point[1] - 0.35:.6f} "
                    f"{point[0]:.6f},{point[1] + 0.4:.6f}"
                ),
                "fill": "none",
                "stroke": "rgb(255,0,0)",
                "stroke-width": "0.1",
            })
            terminal_symbol = self._ensure_terminal_symbol()
            ET.SubElement(group, self._svg_tag("use"), {
                f"{{{XLINK}}}href": f"#{terminal_symbol}",
                "terminal-index": "1",
                "type": "0",
                "x": f"{point[0]:.6f}",
                "y": f"{point[1]:.6f}",
            })
            angle = math.degrees(math.atan2(direction[1], direction[0])) - 90.0
            wrapper = ET.Element(self._svg_tag("g"), {"transform": f"rotate({angle:.9f} {point[0]:.9f} {point[1]:.9f})"})
            for child in list(group):
                group.remove(child)
                wrapper.append(child)
            group.append(wrapper)
        self._set_metadata(group, object_id, name, "0202", refs, "Junction_Layer", extra)
        return group

    def _new_station_group(
        self,
        uid: str,
        object_id: str,
        name: str,
        bounds: Bounds,
        extra: dict[str, str] | None = None,
    ) -> ET.Element:
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        ET.SubElement(group, self._svg_tag("rect"), {
            "x": f"{bounds.left:.6f}", "y": f"{bounds.top:.6f}",
            "width": f"{bounds.width:.6f}", "height": f"{bounds.height:.6f}",
            "fill": "none", "stroke": "rgb(240,65,85)", "stroke-width": "0.1",
        })
        template = self._nearest_template("Substation_Layer", bounds.center)
        psr_type = template.metadata.get("PSRType", "zf07") if template else "zf07"
        station_style.apply(group[0], station_style.resolve(self, "frame", bounds.center))
        self._set_metadata(group, object_id, name, psr_type, [], "Substation_Layer", extra)
        return group

    def _new_busbar_group(
        self, uid: str, object_id: str, refs: list[str], points: list[tuple[float, float]]
    ) -> ET.Element:
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        ET.SubElement(group, self._svg_tag("polyline"), {
            "points": " ".join(f"{x:.6f},{y:.6f}" for x, y in points),
            "fill": "none", "stroke": "rgb(0,0,0)", "stroke-width": "0.1", "class": "lkv10",
        })
        station_style.apply(group[0], station_style.resolve(self, "busbar", points[0]))
        self._set_metadata(group, object_id, "母线", "0311", refs, "BusbarSection_Layer")
        return group

    def _new_text_group(
        self, target_uid, target_oid, text, point,
        font_size=None, baseline_offset=None,
    ) -> ET.Element:
        cfg = station_layout.settings()
        font_size = cfg["title_font_size"] if font_size is None else font_size
        baseline_offset = -cfg["title_gap"] if baseline_offset is None else baseline_offset
        uid = self._unique_uid(f"TXT-{target_uid}")
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        node = ET.SubElement(group, self._svg_tag("text"), {
            "x": f"{point[0]:.6f}", "y": f"{point[1] + baseline_offset:.6f}",
            "font-size": f"{font_size:.6f}", "stroke": "none",
            "style": "text-anchor:middle",
        })
        node.text = text
        station_style.apply(node, station_style.resolve(self, "text", point))
        self._set_metadata(group, f"TXT_{target_oid}", "", "", [], "Text_Layer")
        return group

    def _new_station_equipment_text_group(
        self, target_uid, target_oid, text, point, config=None, anchor='start',
    ) -> ET.Element:
        cfg = station_layout.settings(config)
        uid = self._unique_uid(f"TXT-{target_uid}")
        group = ET.Element(self._svg_tag("g"), {"id": uid})
        lines = station_layout.wrap_label(text, cfg["label_max_units"])
        spacing = cfg["label_font_size"] * cfg["line_height_ratio"]
        colors = station_style.resolve(self, "text", point)
        for index, content in enumerate(lines):
            node = ET.SubElement(group, self._svg_tag("text"), {
                "x": f"{point[0]:.6f}", "y": f"{point[1] + index * spacing:.6f}",
                "font-size": str(cfg["label_font_size"]), "style": f"text-anchor:{anchor}",
            })
            node.text = content
            station_style.apply(node, colors)
        self._set_metadata(group, f"TXT_{target_oid}", "", "", [], "Text_Layer")
        return group

    def _finish_add(self, snapshot: bytes, replaced_uid: str, created: list[str]) -> AddResult:
        old_aliases = set(self.records[replaced_uid].aliases) if replaced_uid in self.records else {replaced_uid}
        self.rebuild_index()
        dangling = [(record.uid, ref) for record in self.records.values() for ref in record.refs if ref in old_aliases]
        if dangling:
            raise RuntimeError(f"新增事务未通过：仍有 {len(dangling)} 条引用指向被替换线路")
        issues = self.topology_issues(set(created))
        if issues:
            raise RuntimeError("新增事务拓扑校验失败：" + "；".join(issues[:6]))
        self._undo.append(snapshot)
        self._undo = self._undo[-20:]
        return AddResult(created, replaced_uid, len(created))

    def topology_issues(self, uids: set[str] | None = None) -> list[str]:
        issues: list[str] = []
        targets = self.records.values() if uids is None else (self.records[uid] for uid in uids if uid in self.records)
        for record in targets:
            resolved: set[str] = set()
            for ref in record.refs:
                other = self.record_for_alias(ref)
                if other is None:
                    issues.append(f"{record.uid} 引用了不存在的 {ref}")
                    continue
                resolved.add(other.uid)
                if not any(alias in other.refs for alias in record.aliases):
                    issues.append(f"{record.uid} 与 {other.uid} 不是双向连接")
            if record.layer.lower() in {
                "breaker_layer",
                "compositeswitch_layer",
                "disconnector_layer",
                "powertransformer_layer",
            }:
                expected = 2
                if len(resolved) != expected:
                    issues.append(f"{record.uid} 应有 {expected} 个有效端子连接，实际为 {len(resolved)}")
            if record.layer.lower() in {"connline_layer", "aclinesegment_layer"} and len(resolved) < 2:
                issues.append(f"{record.uid} 拆分后少于两个有效连接端")
        return issues

    def _retarget_texts(self, old_uid: str, new_object_id: str) -> None:
        for text_uid, target_uid in self._text_targets().items():
            if target_uid != old_uid:
                continue
            record = self.records[text_uid]
            meta = self._metadata_node(record.element)
            psr = next((node for node in meta or [] if local_name(node.tag) == "PSR_Ref"), None)
            if psr is not None:
                psr.set("ObjectID", f"TXT_{new_object_id}")

    def _set_metadata(
        self,
        element: ET.Element,
        object_id: str,
        object_name: str,
        psr_type: str,
        refs: list[str],
        layer: str,
        extra: dict[str, str] | None = None,
    ) -> None:
        meta = self._metadata_node(element)
        if meta is None:
            meta = ET.SubElement(element, self._svg_tag("metadata"))
        psr = next((node for node in meta if local_name(node.tag) == "PSR_Ref"), None)
        meta_namespace = self._metadata_namespace()
        if psr is None:
            psr = ET.Element(f"{meta_namespace}PSR_Ref")
            meta.insert(0, psr)
        psr.set("ObjectID", object_id)
        if object_name:
            psr.set("ObjectName", object_name)
        elif "ObjectName" in psr.attrib:
            psr.set("ObjectName", "")
        if psr_type:
            psr.set("PSRType", psr_type)
        if extra:
            psr.attrib.update(extra)
        for node in list(meta):
            if local_name(node.tag) in {"GLink_Ref", "Layer_Ref"}:
                meta.remove(node)
        for ref in dict.fromkeys(refs):
            ET.SubElement(meta, f"{meta_namespace}GLink_Ref", {"ObjectID": ref})
        ET.SubElement(meta, f"{meta_namespace}Layer_Ref", {"ObjectName": layer})

    def _layer_element(self, layer: str) -> ET.Element:
        root = self.tree.getroot()
        existing = next((node for node in root if local_name(node.tag) == "g" and node.get("id") == layer), None)
        if existing is not None:
            return existing
        element = ET.Element(self._svg_tag("g"), {"id": layer})
        root.append(element)
        return element

    def _svg_tag(self, name: str) -> str:
        root_tag = self.tree.getroot().tag
        namespace = root_tag.rsplit("}", 1)[0] + "}" if "}" in root_tag else ""
        return f"{namespace}{name}"

    def _metadata_namespace(self) -> str:
        for node in self.tree.getroot().iter():
            if local_name(node.tag) == "PSR_Ref" and "}" in node.tag:
                return node.tag.rsplit("}", 1)[0] + "}"
        return ""

    def _nearest_template(self, layer: str, point: tuple[float, float]) -> SvgRecord | None:
        candidates = [record for record in self.records.values() if record.layer == layer and record.bounds]
        return min(candidates, key=lambda record: math.dist(record.bounds.center, point)) if candidates else None

    def _reserved_object_names(self) -> set[str]:
        return {
            name
            for record in self.records.values()
            if (name := record.metadata.get("ObjectName", "").strip())
        }

    def _normalize_new_name(
        self,
        kind: str,
        requested: object,
        reserved: set[str],
    ) -> str:
        name = str(requested).strip() or self._next_added_name(kind, reserved)
        if name in reserved:
            raise ValueError(f"设备名称已存在或重复：{name}")
        reserved.add(name)
        return name

    def _normalize_chain_devices(self, devices: list[dict[str, str]]) -> list[dict[str, str]]:
        normalized: list[dict[str, str]] = []
        reserved_names = self._reserved_object_names()
        for raw in devices:
            kind = str(raw.get("device_type", "")).strip()
            self._device_spec(kind)
            name = self._normalize_new_name(kind, raw.get("object_name", ""), reserved_names)
            normalized.append({"device_type": kind, "object_name": name})
        return normalized

    def _normalize_station_bays(
        self, station_name: str, raw_bays: list[dict[str, object]]
    ) -> tuple[str, list[dict[str, object]]]:
        reserved_names = self._reserved_object_names()
        normalized_station = self._normalize_new_name(
            "station", station_name, reserved_names
        )

        normalized_bays: list[dict[str, object]] = []
        allowed_roles = {"", "entry", "exit", "spare", "branch", "through"}
        for index, raw_bay in enumerate(raw_bays, 1):
            kind = str(raw_bay.get("device_type", "")).strip()
            self._device_spec(kind)
            name = self._normalize_new_name(
                kind, raw_bay.get("object_name", ""), reserved_names
            )
            role = str(raw_bay.get("role", "")).strip().lower()
            if role not in allowed_roles:
                raise ValueError(f"站房第 {index} 个间隔角色无效：{role}")
            normalized_bay: dict[str, object] = {
                "device_type": kind,
                "object_name": name,
                "role": role,
            }
            raw_attachment = raw_bay.get("attachment")
            if raw_attachment is not None:
                if not isinstance(raw_attachment, dict):
                    raise ValueError(f"站房第 {index} 个间隔的挂接目标必须是对象")
                attachment_kind = str(raw_attachment.get("kind", "")).strip()
                if attachment_kind != "new_consumer":
                    raise ValueError(
                        f"站房第 {index} 个间隔包含不支持的挂接目标：{attachment_kind}"
                    )
                consumer_name = self._normalize_new_name(
                    "consumer",
                    raw_attachment.get("object_name", ""),
                    reserved_names,
                )
                normalized_bay["attachment"] = {
                    "kind": attachment_kind,
                    "object_name": consumer_name,
                }
            normalized_bays.append(normalized_bay)

        if len(normalized_bays) == 1:
            normalized_bays[0]["role"] = "through"
            return normalized_station, normalized_bays
        entry_indexes = [index for index, bay in enumerate(normalized_bays) if bay["role"] == "entry"]
        exit_indexes = [index for index, bay in enumerate(normalized_bays) if bay["role"] == "exit"]
        if len(entry_indexes) > 1 or len(exit_indexes) > 1 or any(
            bay["role"] == "through" for bay in normalized_bays
        ):
            raise ValueError("多间隔站房只能指定一个进线间隔和一个出线间隔")
        entry_index = entry_indexes[0] if entry_indexes else 0
        exit_index = exit_indexes[0] if exit_indexes else len(normalized_bays) - 1
        if entry_index == exit_index:
            exit_index = 0 if entry_index != 0 else len(normalized_bays) - 1
        for index, bay in enumerate(normalized_bays):
            if index == entry_index:
                bay["role"] = "entry"
            elif index == exit_index:
                bay["role"] = "exit"
            elif not bay["role"]:
                bay["role"] = "spare"
        for bay in normalized_bays:
            if isinstance(bay.get("attachment"), dict) and bay["role"] == "spare":
                bay["role"] = "branch"
        return normalized_station, normalized_bays

    def _normalize_network_station_bays(
        self, station_name: str, raw_bays: list[dict[str, object]]
    ) -> tuple[str, list[dict[str, object]]]:
        """Allocate names for a station whose bays may have many external targets."""
        if not raw_bays:
            raise ValueError("站房至少需要 1 个间隔")
        reserved_names = self._reserved_object_names()
        normalized_station = self._normalize_new_name(
            "station", station_name, reserved_names
        )
        normalized: list[dict[str, object]] = []
        for index, raw in enumerate(raw_bays, 1):
            kind = str(raw.get("device_type", "")).strip()
            self._device_spec(kind)
            name = self._normalize_new_name(
                kind, raw.get("object_name", ""), reserved_names
            )
            role = str(raw.get("role", "")).strip().lower()
            if role not in {"", "spare", "branch", "external"}:
                raise ValueError(f"站房第 {index} 个间隔角色无效：{role}")
            bay: dict[str, object] = {
                "device_type": kind,
                "object_name": name,
                "role": role or "spare",
            }
            attachment = raw.get("attachment")
            if attachment is not None:
                if not isinstance(attachment, dict):
                    raise ValueError(f"站房第 {index} 个间隔的连接目标必须是对象")
                attachment_kind = str(attachment.get("kind", "")).strip()
                if attachment_kind == "existing":
                    target = str(attachment.get("target", "")).strip()
                    if not target:
                        raise ValueError(f"站房第 {index} 个间隔缺少既有连接目标")
                    bay["attachment"] = {"kind": attachment_kind, "target": target}
                    bay["role"] = "branch"
                elif attachment_kind == "new_consumer":
                    consumer_name = self._normalize_new_name(
                        "consumer",
                        attachment.get("object_name", ""),
                        reserved_names,
                    )
                    bay["attachment"] = {
                        "kind": attachment_kind,
                        "object_name": consumer_name,
                    }
                    bay["role"] = "branch"
                elif attachment_kind in {"open_cable_head", "spare"}:
                    bay["role"] = "spare"
                else:
                    raise ValueError(
                        f"站房第 {index} 个间隔包含不支持的连接目标：{attachment_kind}"
                    )
            normalized.append(bay)
        return normalized_station, normalized

    def _next_added_name(self, kind: str, reserved: set[str]) -> str:
        prefix = {
            "switch": "开关",
            "load_switch": "开关",
            "breaker": "断路器",
            "disconnector": "刀闸",
            "transformer": "配变",
            "station": "站房",
            "consumer": "用户",
            "cable_head": "电缆头",
        }[kind]
        number_strings = [
            match.group(1)
            for name in reserved
            if (match := re.fullmatch(re.escape(prefix) + r"(\d+)", name))
        ]
        candidate_number = max((int(value) for value in number_strings), default=0) + 1
        minimum_width = 6 if kind == "station" else 4 if kind in {"consumer", "cable_head"} else 5
        width_counts: dict[int, int] = {}
        for value in number_strings:
            width_counts[len(value)] = width_counts.get(len(value), 0) + 1
        inferred_width = max(width_counts, key=lambda width: (width_counts[width], width)) if width_counts else 0
        width = max(minimum_width, inferred_width)
        candidate = f"{prefix}{candidate_number:0{width}d}"
        while candidate in reserved:
            candidate_number += 1
            candidate = f"{prefix}{candidate_number:0{width}d}"
        return candidate

    def _device_half_length(self, kind: str, point: tuple[float, float]) -> float:
        layer, _ = self._device_spec(kind)
        template = self._nearest_template(layer, point)
        if template and (pair := self._principal_terminal_pair(template)):
            return max(0.3, math.dist(*pair) / 2)
        if template and template.bounds:
            return max(0.5, max(template.bounds.width, template.bounds.height) / 2)
        return 1.5

    @staticmethod
    def _polyline_length(points: list[tuple[float, float]]) -> float:
        return sum(math.dist(first, second) for first, second in zip(points, points[1:]))

    def _segment_object_ids(self, base: str) -> tuple[str, str]:
        return self._unique_object_id(f"{base}-1"), self._unique_object_id(f"{base}-2")

    def _segment_object_id_list(self, base: str, count: int) -> list[str]:
        reserved: set[str] = set()
        result: list[str] = []
        for index in range(1, count + 1):
            object_id = self._unique_object_id(f"{base}-{index}", reserved)
            reserved.add(object_id)
            result.append(object_id)
        return result

    def _unique_uid(self, base: str, reserved: set[str] | None = None) -> str:
        reserved = set(reserved or ()) | getattr(self, "_reserved_object_ids", set())
        candidate, counter = base, 2
        while candidate in self.records or candidate in reserved:
            candidate, counter = f"{base}-{counter}", counter + 1
        return candidate

    def _unique_object_id(self, base: str, reserved: set[str] | None = None) -> str:
        reserved = set(reserved or ()) | getattr(self, "_reserved_object_ids", set())
        candidate, counter = base, 2
        while candidate in self.alias_index or candidate in reserved:
            candidate, counter = f"{base}-{counter}", counter + 1
        return candidate

    @staticmethod
    def _safe_id(value: str) -> str:
        cleaned = re.sub(r"[^0-9A-Za-z_-]+", "_", value).strip("_")
        return cleaned or "device"

    @staticmethod
    def _added_object_id(kind: str, object_name: str) -> str:
        number = "".join(re.findall(r"\d+", object_name)) or SvgDocument._safe_id(object_name)
        prefix = {
            "switch": "SW",
            "load_switch": "LS",
            "breaker": "BR",
            "disconnector": "DS",
            "transformer": "TR",
            "station": "ST",
            "consumer": "EC",
            "cable_head": "CH",
        }.get(kind, "EQ")
        return f"ADD-{prefix}-{number}"

    @staticmethod
    def _device_spec(kind: str) -> tuple[str, str]:
        specs = {
            "switch": ("CompositeSwitch_Layer", "0307"),
            "load_switch": ("CompositeSwitch_Layer", "0307"),
            "breaker": ("Breaker_Layer", "0305"),
            "disconnector": ("Disconnector_Layer", "0306"),
            "transformer": ("PowerTransformer_Layer", "0110"),
        }
        if kind not in specs:
            raise ValueError(f"不支持的新增设备类型：{kind}")
        return specs[kind]

    @staticmethod
    def _object_id(record: SvgRecord) -> str:
        return record.metadata.get("ObjectID", record.uid)

    @staticmethod
    def _unit_vector(first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
        dx, dy = second[0] - first[0], second[1] - first[1]
        length = math.hypot(dx, dy) or 1.0
        return dx / length, dy / length

    def delete(self, uid: str) -> DeleteResult:
        if uid not in self.records:
            raise KeyError(uid)
        self._require_editable_record(uid)
        snapshot = self.to_bytes()
        selected = self.records[uid]
        if selected.is_station:
            return self._delete_station_network(uid, snapshot)
        delete_uids = {uid}
        delete_uids.update(self._direct_dangling_connectors(uid))
        delete_uids.update(self._cascade_dangling_series_devices(delete_uids))
        delete_uids.update(
            text_uid
            for text_uid, target_uid in self._text_targets().items()
            if target_uid in delete_uids
        )
        delete_aliases = {alias for item in delete_uids for alias in self.records[item].aliases}
        surviving_neighbors: list[SvgRecord] = []
        for ref in selected.refs:
            record = self.record_for_alias(ref)
            if record and record.uid not in delete_uids and record not in surviving_neighbors:
                surviving_neighbors.append(record)
        for record in self.records.values():
            if record.uid not in delete_uids and any(ref in selected.aliases for ref in record.refs) and record not in surviving_neighbors:
                surviving_neighbors.append(record)

        rewired: list[tuple[str, str]] = []
        geometry_updates = 0
        if not selected.is_station and len(surviving_neighbors) == 2:
            a, b = surviving_neighbors
            rewired.append((a.uid, b.uid))
            if self._merge_line_records(a, b, delete_uids, delete_aliases):
                self._retarget_texts(b.uid, self._object_id(a))
                delete_uids.add(b.uid)
                delete_aliases.update(b.aliases)
                geometry_updates = 1
            else:
                self._replace_refs(a.element, delete_aliases, b.metadata.get("ObjectID", b.uid))
                self._replace_refs(b.element, delete_aliases, a.metadata.get("ObjectID", a.uid))
                self._ensure_ref(a.element, b.metadata.get("ObjectID", b.uid))
                self._ensure_ref(b.element, a.metadata.get("ObjectID", a.uid))
                geometry_updates = self._bridge_geometry(a, b)
        else:
            for record in self.records.values():
                if record.uid not in delete_uids:
                    self._replace_refs(record.element, delete_aliases, None)

        for doomed_uid in delete_uids:
            doomed = self.records[doomed_uid]
            doomed.parent.remove(doomed.element)
        self._undo.append(snapshot)
        self._undo = self._undo[-20:]
        self.rebuild_index()
        dangling_deleted = [ref for record in self.records.values() for ref in record.refs if ref in delete_aliases]
        if dangling_deleted:
            self._restore(snapshot)
            raise RuntimeError("拓扑事务未通过：仍存在指向已删除对象的连接")
        warnings = []
        if not selected.is_station and len(surviving_neighbors) not in {0, 2}:
            warnings.append(f"设备关联了 {len(surviving_neighbors)} 个可解析邻居；已清理引用，但未猜测新的连接关系。")
        return DeleteResult(sorted(delete_uids), rewired, geometry_updates, warnings)

    def delete_station_as_two_port(self, station_uid: str) -> DeleteResult:
        """Delete station-crossing segments and merge their two outer feeders."""
        station = self.records.get(station_uid)
        if station is None or not station.is_station:
            raise ValueError("所选图元不是站房/容器")
        self._require_editable_record(station_uid)
        reconnect_plan = self.two_port_station_reconnect_plan(station_uid)
        if reconnect_plan is None:
            raise ValueError("该站房不是可直接连通的双出线站房，已取消删除")

        snapshot = self.to_bytes()
        try:
            delete_uids = (
                self.station_members(station_uid)
                | set(reconnect_plan.boundary_line_uids)
                | reconnect_plan.helper_uids
            )
            text_targets = self._text_targets()
            delete_uids.update(
                text_uid for text_uid, target_uid in text_targets.items() if target_uid in delete_uids
            )
            survivor = self.records[reconnect_plan.outer_line_uids[0]]
            merged = self.records[reconnect_plan.outer_line_uids[1]]
            delete_aliases = {
                alias
                for delete_uid in delete_uids
                for alias in self.records[delete_uid].aliases
            }
            if not self._merge_line_records(survivor, merged, delete_uids, delete_aliases):
                raise RuntimeError("双出线站房删除事务无法安全合并两侧馈线")
            self._retarget_texts(merged.uid, self._object_id(survivor))
            delete_uids.add(merged.uid)
            delete_aliases.update(merged.aliases)

            for delete_uid in sorted(delete_uids):
                doomed = self.records[delete_uid]
                doomed.parent.remove(doomed.element)
            self.rebuild_index()
            dangling = [
                (record.uid, ref)
                for record in self.records.values()
                for ref in record.refs
                if ref in delete_aliases
            ]
            if dangling:
                raise RuntimeError(f"双出线站房删除事务未通过：仍有 {len(dangling)} 条连接指向已删除对象")
            self._undo.append(snapshot)
            self._undo = self._undo[-20:]
            return DeleteResult(
                deleted=sorted(delete_uids),
                rewired=[(survivor.uid, merged.uid)],
                geometry_updates=1,
                warnings=[],
                notices=[{
                    "code": "station_feeders_merged",
                    "message": "已删除两条站房相交馈线段及其端头，并将相交段外侧的剩余馈线断点相接、整合为一个 SVG 线路图元。",
                }],
            )
        except Exception:
            self._restore(snapshot)
            raise

    def _direct_dangling_connectors(self, uid: str) -> set[str]:
        """Return terminal connector graphics dedicated to an external leaf.

        Exported leaf loads/transformers often attach to a 130000/140000
        ConnLine that also references helper junction nodes, so connector
        degree itself is not a safe leaf test. The equipment must be a resolved
        degree-one endpoint; only its directly adjacent connector is pruned.
        """
        adjacency = self.topology_adjacency(include_virtual=False)
        neighbors = adjacency.get(uid, set())
        if len(neighbors) != 1:
            return set()
        connector_uid = next(iter(neighbors))
        connector = self.records[connector_uid]
        if connector.layer.lower() != "connline_layer":
            return set()
        if connector.metadata.get("PSRType") not in {"130000", "140000"}:
            return set()
        if connector_uid in self.source_line_uids() or connector_uid in self.protected_function_uids():
            return set()
        return {connector_uid}

    def _cascade_dangling_series_devices(self, initial_delete: set[str]) -> set[str]:
        """Prune external series devices after one of their terminals is lost.

        Breakers, disconnectors and equivalent series devices are valid only
        while every originally resolved terminal remains connected.  Removing
        one adjacent connector therefore removes the now-dangling device and
        continues through its other terminal.  Devices geometrically owned by
        a station are handled by station membership rules instead.
        """
        adjacency = self.topology_adjacency(include_virtual=False)
        membership = self._station_membership()
        source_lines = self.source_line_uids()
        protected = self.protected_function_uids()
        series_layers = {
            "breaker_layer",
            "disconnector_layer",
            "compositeswitch_layer",
            "fuse_layer",
        }
        connector_types = {"130000", "140000", "0201", "0202", "0203"}
        deleted = set(initial_delete)
        changed = True
        while changed:
            changed = False
            # 130000 graphics are terminal leads, not shared feeder trunks.
            # If either endpoint disappears, the lead itself is unusable and
            # its removal may expose the next series device terminal.
            for record in self.records.values():
                if record.uid in deleted or record.uid in membership:
                    continue
                if record.metadata.get("PSRType") != "130000":
                    continue
                if record.uid in source_lines or record.uid in protected:
                    continue
                if adjacency.get(record.uid, set()) & deleted:
                    deleted.add(record.uid)
                    changed = True
            for record in self.records.values():
                if record.uid in deleted or record.uid in membership:
                    continue
                if record.layer.lower() not in series_layers:
                    continue
                terminals = {
                    neighbor
                    for neighbor in adjacency.get(record.uid, set())
                    if self.records[neighbor].metadata.get("PSRType") in connector_types
                }
                if len(terminals) < 2 or not (terminals & deleted):
                    continue
                deleted.add(record.uid)
                for terminal_uid in terminals:
                    if terminal_uid not in source_lines and terminal_uid not in protected:
                        deleted.add(terminal_uid)
                changed = True
        return deleted - initial_delete

    def _delete_station_network(self, uid: str, snapshot: bytes) -> DeleteResult:
        plan = self.plan_station_delete(uid)
        delete_aliases = {
            alias
            for delete_uid in plan.delete_uids
            if delete_uid in self.records
            for alias in self.records[delete_uid].aliases
        }
        for record in self.records.values():
            if record.uid not in plan.delete_uids:
                self._replace_refs(record.element, delete_aliases, None)
        for delete_uid in sorted(plan.delete_uids):
            doomed = self.records.get(delete_uid)
            if doomed is not None:
                doomed.parent.remove(doomed.element)
        self._undo.append(snapshot)
        self._undo = self._undo[-20:]
        self.rebuild_index()
        dangling = [
            (record.uid, ref)
            for record in self.records.values()
            for ref in record.refs
            if ref in delete_aliases
        ]
        if dangling:
            self._restore(snapshot)
            raise RuntimeError(f"站房删除事务未通过：仍有 {len(dangling)} 条连接指向已删除对象")
        warnings = []
        if plan.powered_components:
            warnings.append(
                f"保留 {plan.powered_components} 个有源网络分支，仅裁剪 {len(plan.trimmed_uids)} 个站间走廊图元。"
            )
        if plan.orphan_components:
            warnings.append(
                f"删除 {plan.orphan_components} 个无 LINExxx 外部电源标记的悬空网络分支，共 {len(plan.orphan_uids)} 个图元。"
            )
        return DeleteResult(
            deleted=sorted(plan.delete_uids),
            rewired=[],
            geometry_updates=0,
            warnings=warnings,
            powered_components=plan.powered_components,
            orphan_components=plan.orphan_components,
        )

    def undo_delete(self) -> bool:
        if not self._undo:
            return False
        self._restore(self._undo.pop())
        return True

    def _restore(self, data: bytes) -> None:
        self.tree = ET.ElementTree(ET.fromstring(data))
        self.rebuild_index()

    def _metadata_node(self, element: ET.Element) -> ET.Element | None:
        return next((node for node in element if local_name(node.tag) == "metadata"), None)

    def _replace_refs(self, element: ET.Element, removed: set[str], replacement: str | None) -> None:
        meta = self._metadata_node(element)
        if meta is None:
            return
        replaced = False
        for node in list(meta):
            if local_name(node.tag) == "GLink_Ref" and node.get("ObjectID") in removed:
                meta.remove(node)
                replaced = True
        if replaced and replacement:
            self._ensure_ref(element, replacement)

    def _ensure_ref(self, element: ET.Element, object_id: str) -> None:
        meta = self._metadata_node(element)
        if meta is None or any(local_name(node.tag) == "GLink_Ref" and node.get("ObjectID") == object_id for node in meta):
            return
        psr = next((node for node in meta if local_name(node.tag) == "PSR_Ref"), None)
        namespace = psr.tag.rsplit("}", 1)[0] + "}" if psr is not None and "}" in psr.tag else ""
        node = ET.Element(f"{namespace}GLink_Ref", {"ObjectID": object_id})
        layer_index = next((i for i, child in enumerate(meta) if local_name(child.tag) == "Layer_Ref"), len(meta))
        meta.insert(layer_index, node)

    def _line_endpoints(self, record: SvgRecord) -> tuple[ET.Element, list[tuple[float, float]]] | None:
        for node in record.element.iter():
            tag = local_name(node.tag)
            if tag in {"polyline", "polygon"}:
                nums = _numbers(node.get("points", ""))
                pts = list(zip(nums[::2], nums[1::2]))
                if len(pts) >= 2:
                    return node, pts
            if tag == "line":
                return node, [(float(node.get("x1", 0)), float(node.get("y1", 0))), (float(node.get("x2", 0)), float(node.get("y2", 0)))]
        return None

    def _merge_line_records(
        self,
        survivor: SvgRecord,
        merged: SvgRecord,
        delete_uids: set[str],
        delete_aliases: set[str],
    ) -> bool:
        if not self._can_merge_line_records(survivor, merged):
            return False
        left = self._line_endpoints(survivor)
        right = self._line_endpoints(merged)
        assert left is not None and right is not None
        node_a, points_a = left
        _, points_b = right

        candidates = [
            (math.dist(point_a, point_b), index_a, index_b)
            for index_a, point_a in enumerate((points_a[0], points_a[-1]))
            for index_b, point_b in enumerate((points_b[0], points_b[-1]))
        ]
        _, index_a, index_b = min(candidates)
        oriented_a = points_a if index_a == 1 else list(reversed(points_a))
        oriented_b = points_b if index_b == 0 else list(reversed(points_b))
        self._write_points(node_a, self._clean_polyline([*oriented_a, *oriented_b]))

        survivor_oid = self._object_id(survivor)
        forbidden = delete_aliases | survivor.aliases | merged.aliases
        outer_refs: list[str] = []
        for ref in [*survivor.refs, *merged.refs]:
            if ref not in forbidden and ref not in outer_refs:
                outer_refs.append(ref)
        meta = self._metadata_node(survivor.element)
        if meta is not None:
            for node in list(meta):
                if local_name(node.tag) == "GLink_Ref":
                    meta.remove(node)
            for ref in outer_refs:
                self._ensure_ref(survivor.element, ref)

        for record in self.records.values():
            if record.uid in delete_uids or record.uid in {survivor.uid, merged.uid}:
                continue
            self._replace_refs(record.element, delete_aliases, None)
            self._replace_refs(record.element, merged.aliases, survivor_oid)
        return True

    def _can_merge_line_records(self, first: SvgRecord, second: SvgRecord) -> bool:
        if first.uid == second.uid:
            return False
        if first.layer.lower() not in LINE_LAYERS or second.layer.lower() not in LINE_LAYERS:
            return False
        if any(node.get("transform") for node in first.element.iter()) or any(
            node.get("transform") for node in second.element.iter()
        ):
            return False
        first_geometry = self._line_endpoints(first)
        second_geometry = self._line_endpoints(second)
        if not first_geometry or not second_geometry:
            return False
        return local_name(first_geometry[0].tag) in {"line", "polyline"} and local_name(
            second_geometry[0].tag
        ) in {"line", "polyline"}

    def _bridge_geometry(self, a: SvgRecord, b: SvgRecord) -> int:
        left, right = self._line_endpoints(a), self._line_endpoints(b)
        if not left or not right:
            return 0
        node_a, pts_a = left
        node_b, pts_b = right
        candidates = [(math.dist(pa, pb), ia, ib) for ia, pa in enumerate((pts_a[0], pts_a[-1])) for ib, pb in enumerate((pts_b[0], pts_b[-1]))]
        _, ia, ib = min(candidates)
        index_a = 0 if ia == 0 else -1
        index_b = 0 if ib == 0 else -1
        midpoint = ((pts_a[index_a][0] + pts_b[index_b][0]) / 2, (pts_a[index_a][1] + pts_b[index_b][1]) / 2)
        pts_a[index_a] = midpoint
        pts_b[index_b] = midpoint
        self._write_points(node_a, pts_a)
        self._write_points(node_b, pts_b)
        return 2

    def _write_points(self, node: ET.Element, points: list[tuple[float, float]]) -> None:
        points = self._clean_polyline(points)
        if local_name(node.tag) == "line" and len(points) == 2:
            node.set("x1", f"{points[0][0]:.6f}")
            node.set("y1", f"{points[0][1]:.6f}")
            node.set("x2", f"{points[-1][0]:.6f}")
            node.set("y2", f"{points[-1][1]:.6f}")
        else:
            if local_name(node.tag) == "line":
                namespace = node.tag.rsplit("}", 1)[0] + "}" if "}" in node.tag else ""
                node.tag = f"{namespace}polyline"
                for attribute in ("x1", "y1", "x2", "y2"):
                    node.attrib.pop(attribute, None)
            node.set("points", " ".join(f"{x:.6f},{y:.6f}" for x, y in points))
