from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace

from lxml import etree

from .model import (
    GlobalGraphicsInput,
    MacroLayoutConfig,
    MacroNodeKind,
    SourceChain,
    SourceLine,
    SourceStation,
    SourceTopologyNode,
    WorldBox,
    WorldPoint,
    XmlPath,
)

_SUPPORTED_SCHEMA = "1.0.0"
_REQUIRED_GROUPS = (
    "room-containers",
    "edges",
    "nodes",
    "station-bus-rails",
    "station-boundary-previews",
    "labels",
)
_NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUMBER_RE = re.compile(_NUMBER_PATTERN)
_ML_TOKEN_RE = re.compile(rf"[ML]|{_NUMBER_PATTERN}")
_TRANSLATE_RE = re.compile(
    rf"^\s*translate\(\s*({_NUMBER_PATTERN})(?:[\s,]+({_NUMBER_PATTERN}))?\s*\)\s*$"
)
_MATRIX_RE = re.compile(
    rf"^\s*matrix\(\s*({_NUMBER_PATTERN})[\s,]+({_NUMBER_PATTERN})[\s,]+"
    rf"({_NUMBER_PATTERN})[\s,]+({_NUMBER_PATTERN})[\s,]+({_NUMBER_PATTERN})[\s,]+"
    rf"({_NUMBER_PATTERN})\s*\)\s*$"
)
_EPSILON = 1e-6
_PORT_ROUNDING_TOLERANCE = 0.01


class SingleLineFormatError(ValueError):
    """Raised when a declared single_line document violates its schema."""


@dataclass(frozen=True, slots=True)
class SingleLineRoomRecord:
    room_id: str
    bounds: WorldBox
    frame_path: XmlPath
    owner_paths: tuple[XmlPath, ...]


@dataclass(frozen=True, slots=True)
class SingleLineNodeRecord:
    node_key: str
    raw_id: str
    kind: str
    visually_hidden: bool
    room_id: str | None
    center: WorldPoint
    bounds: WorldBox
    ports: tuple[tuple[str, WorldPoint], ...]
    owner_paths: tuple[XmlPath, ...]


@dataclass(frozen=True, slots=True)
class SingleLineEdgeRecord:
    edge_id: str
    svg_id: str
    kind: str
    source_node: str
    target_node: str
    source_port_name: str | None
    target_port_name: str | None
    room_id: str | None
    relation_role: str
    primitive_path: XmlPath
    owner_path: XmlPath
    points: tuple[WorldPoint, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]


@dataclass(frozen=True, slots=True)
class SingleLineDocument:
    rooms: tuple[SingleLineRoomRecord, ...]
    nodes: tuple[SingleLineNodeRecord, ...]
    edges: tuple[SingleLineEdgeRecord, ...]
    auxiliary_edge_paths: tuple[XmlPath, ...]


def _fail(detail: str) -> SingleLineFormatError:
    return SingleLineFormatError(f"single_line 格式预检失败：{detail}")


def _local_name(tag: str) -> str:
    return etree.QName(tag).localname


def _is_pruned_placeholder(element: etree._Element) -> bool:
    return element.get("data-thy5-pruned") == "global-layout-output"


def is_single_line_svg(root: etree._Element) -> bool:
    return _local_name(root.tag) == "svg" and root.get("data-kind") == "single_line"


def _paths(root: etree._Element) -> dict[etree._Element, XmlPath]:
    result: dict[etree._Element, XmlPath] = {}

    def visit(element: etree._Element, path: XmlPath) -> None:
        result[element] = path
        for index, child in enumerate(element):
            visit(child, path + (index,))

    visit(root, ())
    return result


def _finite_numbers(value: str | None, *, expected: int, label: str) -> tuple[float, ...]:
    if value is None:
        raise _fail(f"{label} 缺少坐标")
    values = tuple(float(item) for item in _NUMBER_RE.findall(value))
    remainder = _NUMBER_RE.sub("", value)
    if len(values) != expected or remainder.strip(" \t\r\n,"):
        raise _fail(f"{label} 坐标格式无效")
    if not all(math.isfinite(item) for item in values):
        raise _fail(f"{label} 包含非有限坐标")
    return values


def _normalize_points(points: tuple[WorldPoint, ...], *, label: str) -> tuple[WorldPoint, ...]:
    compact: list[WorldPoint] = []
    for point in points:
        if not compact or math.dist(compact[-1], point) > 1e-12:
            compact.append(point)
    if len(compact) < 2:
        raise _fail(f"{label} 的有效点少于两个")
    return tuple(compact)


def parse_absolute_ml_path(value: str) -> tuple[WorldPoint, ...]:
    tokens = _ML_TOKEN_RE.findall(value or "")
    remainder = _ML_TOKEN_RE.sub("", value or "")
    if remainder.strip(" \t\r\n,") or len(tokens) < 6:
        raise _fail("path 仅支持绝对 M/L 命令")
    points: list[WorldPoint] = []
    index = 0
    expected_command = "M"
    while index < len(tokens):
        command = tokens[index]
        if command != expected_command or index + 2 >= len(tokens):
            raise _fail("path 仅支持绝对 M/L 命令")
        try:
            x = float(tokens[index + 1])
            y = float(tokens[index + 2])
        except ValueError as error:
            raise _fail("path 仅支持绝对 M/L 命令") from error
        if not all(math.isfinite(item) for item in (x, y)):
            raise _fail("path 包含非有限坐标")
        points.append((x, y))
        expected_command = "L"
        index += 3
    return _normalize_points(tuple(points), label="path")


def _parse_polyline(value: str | None) -> tuple[WorldPoint, ...]:
    if value is None:
        raise _fail("polyline 缺少 points")
    tokens = _NUMBER_RE.findall(value)
    remainder = _NUMBER_RE.sub("", value)
    if len(tokens) < 4 or len(tokens) % 2 or remainder.strip(" \t\r\n,"):
        raise _fail("polyline points 格式无效")
    numbers = tuple(float(item) for item in tokens)
    if not all(math.isfinite(item) for item in numbers):
        raise _fail("polyline 包含非有限坐标")
    return _normalize_points(tuple(zip(numbers[::2], numbers[1::2])), label="polyline")


def _translation(value: str | None, *, label: str, allow_empty: bool = False) -> WorldPoint:
    if allow_empty and not (value or "").strip():
        return 0.0, 0.0
    match = _TRANSLATE_RE.fullmatch(value or "")
    if match is not None:
        x = float(match.group(1))
        y = float(match.group(2) or 0.0)
    else:
        matrix = _MATRIX_RE.fullmatch(value or "")
        if matrix is None:
            raise _fail(f"{label} 只支持平移 transform")
        a, b, c, d, x, y = (float(matrix.group(index)) for index in range(1, 7))
        if any(abs(actual - expected) > _EPSILON for actual, expected in ((a, 1.0), (b, 0.0), (c, 0.0), (d, 1.0))):
            raise _fail(f"{label} 只支持平移 transform")
    if not all(math.isfinite(item) for item in (x, y)):
        raise _fail(f"{label} transform 包含非有限坐标")
    return x, y


def _reference_ids(owner: etree._Element) -> tuple[frozenset[str], frozenset[str]]:
    psr_ids: set[str] = set()
    glink_ids: set[str] = set()
    for child in owner.iter():
        name = _local_name(child.tag)
        object_id = next(
            (
                value.strip()
                for attribute, value in child.attrib.items()
                if _local_name(attribute) == "ObjectID" and value.strip()
            ),
            "",
        )
        if name == "PSR_Ref" and object_id:
            psr_ids.add(object_id)
        elif name == "GLink_Ref" and object_id:
            glink_ids.add(object_id)
    return frozenset(psr_ids), frozenset(glink_ids)


def _unique_top_groups(root: etree._Element) -> dict[str, etree._Element]:
    groups: dict[str, etree._Element] = {}
    for identifier in _REQUIRED_GROUPS:
        matches = [
            child
            for child in root
            if _local_name(child.tag) == "g" and child.get("id") == identifier
        ]
        if not matches and identifier in {"room-containers", "station-bus-rails", "station-boundary-previews"}:
            # A model without stations legitimately omits these empty layers.
            group = etree.SubElement(root, "{http://www.w3.org/2000/svg}g", id=identifier)
            matches = [group]
        if len(matches) != 1:
            raise _fail(f"顶层组 {identifier} 数量应为 1，实际为 {len(matches)}")
        groups[identifier] = matches[0]
    return groups


def _unique_identity(
    values: list[tuple[str, etree._Element]],
    *,
    label: str,
) -> dict[str, etree._Element]:
    result: dict[str, etree._Element] = {}
    for key, element in values:
        if not key:
            raise _fail(f"{label} 缺少身份")
        if key in result:
            raise _fail(f"{label} 身份重复：{key}")
        result[key] = element
    return result


def parse_single_line_document(root: etree._Element) -> SingleLineDocument:
    if not is_single_line_svg(root):
        raise _fail("根元素没有声明 data-kind=single_line")
    schema = root.get("data-schema", "")
    if schema != _SUPPORTED_SCHEMA:
        raise _fail(f"不支持的 schema：{schema or '<missing>'}")
    groups = _unique_top_groups(root)
    paths = _paths(root)

    room_elements = _unique_identity(
        [
            (child.get("data-room-id", "").strip(), child)
            for child in groups["room-containers"]
            if _local_name(child.tag) == "g" and not _is_pruned_placeholder(child)
        ],
        label="房间",
    )
    rooms: dict[str, SingleLineRoomRecord] = {}
    for room_id, owner in room_elements.items():
        rectangles = [child for child in owner if _local_name(child.tag) == "rect"]
        if len(rectangles) != 1:
            raise _fail(f"房间 {room_id} 的矩形房框数量应为 1")
        frame = rectangles[0]
        x, y, width, height = (
            _finite_numbers(frame.get(name), expected=1, label=f"房间 {room_id} {name}")[0]
            for name in ("x", "y", "width", "height")
        )
        if width <= 0.0 or height <= 0.0:
            raise _fail(f"房间 {room_id} 的宽高必须为正数")
        offset_x, offset_y = _translation(
            owner.get("transform"),
            label=f"房间 {room_id}",
            allow_empty=True,
        )
        rooms[room_id] = SingleLineRoomRecord(
            room_id,
            (
                x + offset_x,
                y + offset_y,
                x + width + offset_x,
                y + height + offset_y,
            ),
            paths[frame],
            (paths[owner],),
        )

    node_elements = _unique_identity(
        [
            (child.get("data-node-key", "").strip(), child)
            for child in groups["nodes"]
            if _local_name(child.tag) == "g" and not _is_pruned_placeholder(child)
        ],
        label="节点",
    )
    label_paths_by_raw: dict[str, list[XmlPath]] = {}
    for label in groups["labels"]:
        raw_id = label.get("data-raw-id", "").strip()
        if raw_id:
            label_paths_by_raw.setdefault(raw_id, []).append(paths[label])
    nodes: dict[str, SingleLineNodeRecord] = {}
    for node_key, owner in node_elements.items():
        raw_id = owner.get("data-raw-id", "").strip()
        if not raw_id:
            raise _fail(f"节点 {node_key} 缺少 data-raw-id")
        kind = owner.get("data-kind", "").strip()
        if kind not in {"equipment", "connectivity_node", "line_end"}:
            raise _fail(f"节点 {node_key} 类型不支持：{kind or '<missing>'}")
        room_id = owner.get("data-visual-room-id", "").strip() or None
        if room_id is not None and room_id not in rooms:
            raise _fail(f"节点 {node_key} 引用了未知房间 {room_id}")
        center = _translation(owner.get("transform"), label=f"节点 {node_key}")
        min_x, min_y, max_x, max_y = _finite_numbers(
            owner.get("data-glyph-envelope"),
            expected=4,
            label=f"节点 {node_key} glyph envelope",
        )
        if max_x <= min_x or max_y <= min_y:
            raise _fail(f"节点 {node_key} glyph envelope 无有效面积")
        raw_ports = owner.get("data-visual-ports", "")
        try:
            decoded_ports = json.loads(raw_ports)
        except (TypeError, ValueError) as error:
            raise _fail(f"节点 {node_key} data-visual-ports 不是有效 JSON") from error
        if not isinstance(decoded_ports, dict) or not decoded_ports:
            raise _fail(f"节点 {node_key} data-visual-ports 必须是非空对象")
        ports: list[tuple[str, WorldPoint]] = []
        for port_name, coordinate in sorted(decoded_ports.items()):
            if not isinstance(port_name, str) or not port_name:
                raise _fail(f"节点 {node_key} 包含无效端口名")
            if not isinstance(coordinate, list) or len(coordinate) != 2:
                raise _fail(f"节点 {node_key} 端口 {port_name} 坐标无效")
            try:
                local_x, local_y = float(coordinate[0]), float(coordinate[1])
            except (TypeError, ValueError) as error:
                raise _fail(f"节点 {node_key} 端口 {port_name} 坐标无效") from error
            if not all(math.isfinite(item) for item in (local_x, local_y)):
                raise _fail(f"节点 {node_key} 端口 {port_name} 包含非有限坐标")
            ports.append((port_name, (center[0] + local_x, center[1] + local_y)))
        owner_paths = tuple(
            sorted({paths[owner], *label_paths_by_raw.get(raw_id, ())})
        )
        nodes[node_key] = SingleLineNodeRecord(
            node_key,
            raw_id,
            kind,
            owner.get("data-glyph-visible", "").strip().casefold() == "false",
            room_id,
            center,
            (center[0] + min_x, center[1] + min_y, center[0] + max_x, center[1] + max_y),
            tuple(ports),
            owner_paths,
        )

    edge_values = [
        (child.get("data-edge-id", "").strip(), child)
        for child in groups["edges"]
        if (
            _local_name(child.tag) == "g"
            and child.get("data-edge-id")
            and not _is_pruned_placeholder(child)
        )
    ]
    edge_elements = _unique_identity(edge_values, label="主边")
    auxiliary = tuple(
        sorted(
            paths[child]
            for child in groups["edges"]
            if (
                _local_name(child.tag) == "g"
                and not child.get("data-edge-id")
                and not _is_pruned_placeholder(child)
            )
        )
    )
    edges: list[SingleLineEdgeRecord] = []
    for edge_id, owner in edge_elements.items():
        source_node = owner.get("data-source-node", "").strip()
        target_node = owner.get("data-target-node", "").strip()
        if source_node not in nodes:
            raise _fail(f"主边 {edge_id} 引用了 unknown source 节点 {source_node or '<missing>'}")
        if target_node not in nodes:
            raise _fail(f"主边 {edge_id} 引用了 unknown target 节点 {target_node or '<missing>'}")
        geometry = [
            child
            for child in owner
            if _local_name(child.tag) in {"path", "polyline"}
        ]
        if len(geometry) != 1:
            raise _fail(f"主边 {edge_id} 的主几何数量应为 1")
        primitive = geometry[0]
        if _local_name(primitive.tag) == "path":
            points = parse_absolute_ml_path(primitive.get("d", ""))
        else:
            points = _parse_polyline(primitive.get("points"))
        relation_role = owner.get("data-relation-role", "").strip()
        room_id = owner.get("data-internal-room-id", "").strip() or None
        if relation_role == "room_internal" and room_id is None:
            endpoint_rooms = {nodes[source_node].room_id, nodes[target_node].room_id} - {None}
            if len(endpoint_rooms) != 1:
                raise _fail(f"房内主边 {edge_id} 无法确定唯一房间")
            room_id = next(iter(endpoint_rooms))
        if room_id is not None and room_id not in rooms:
            raise _fail(f"主边 {edge_id} 引用了未知房间 {room_id}")
        psr_ids, glink_ids = _reference_ids(owner)
        edges.append(
            SingleLineEdgeRecord(
                edge_id,
                owner.get("id", "") or edge_id,
                owner.get("data-kind", "").strip(),
                source_node,
                target_node,
                owner.get("data-source-atomic-port-name", "").strip() or None,
                owner.get("data-target-atomic-port-name", "").strip() or None,
                room_id,
                relation_role,
                paths[primitive],
                paths[owner],
                points,
                psr_ids or frozenset({edge_id}),
                glink_ids,
            )
        )

    members_by_room: dict[str, set[XmlPath]] = {
        key: set(room.owner_paths) for key, room in rooms.items()
    }
    for group_name in ("station-bus-rails", "station-boundary-previews"):
        for element in groups[group_name]:
            if _is_pruned_placeholder(element):
                continue
            room_id = element.get("data-room-id", "").strip()
            if not room_id or room_id not in rooms:
                raise _fail(f"{group_name} 元素引用了未知房间 {room_id or '<missing>'}")
            members_by_room[room_id].add(paths[element])
    for node in nodes.values():
        if node.room_id is not None:
            members_by_room[node.room_id].update(node.owner_paths)
    for edge in edges:
        if edge.room_id is not None:
            members_by_room[edge.room_id].add(edge.owner_path)
    owner_to_room: dict[XmlPath, str] = {}
    for room_id, member_paths in members_by_room.items():
        for path in member_paths:
            previous = owner_to_room.setdefault(path, room_id)
            if previous != room_id:
                raise _fail(f"DOM 成员 {path} 同时归属房间 {previous} 和 {room_id}")
        rooms[room_id] = replace(
            rooms[room_id], owner_paths=tuple(sorted(member_paths))
        )

    if not rooms:
        raise _fail("没有可用房间")
    if not nodes:
        raise _fail("没有可用节点")
    if not edges:
        raise _fail("没有可用主边")
    return SingleLineDocument(
        tuple(sorted(rooms.values(), key=lambda item: item.room_id)),
        tuple(sorted(nodes.values(), key=lambda item: item.node_key)),
        tuple(sorted(edges, key=lambda item: item.edge_id)),
        auxiliary,
    )


def _snap_rounding_only_equipment_endpoints(
    parsed: SingleLineDocument,
) -> SingleLineDocument:
    """Snap serialization-scale endpoint drift without relaxing validation."""

    node_by_key = {item.node_key: item for item in parsed.nodes}
    normalized_edges: list[SingleLineEdgeRecord] = []
    for edge in parsed.edges:
        if edge.room_id is not None:
            normalized_edges.append(edge)
            continue
        points = list(edge.points)
        endpoint_specs = (
            (edge.source_node, edge.source_port_name, 0, 1),
            (edge.target_node, edge.target_port_name, -1, -2),
        )
        for node_key, port_name, endpoint_index, adjacent_index in endpoint_specs:
            node = node_by_key[node_key]
            if node.room_id is not None or node.kind != "equipment" or not port_name:
                continue
            port = dict(node.ports).get(port_name)
            if port is None:
                continue
            distance = math.dist(points[endpoint_index], port)
            if not (_EPSILON < distance <= _PORT_ROUNDING_TOLERANCE):
                continue
            if math.dist(points[adjacent_index], port) <= _EPSILON:
                continue
            points[endpoint_index] = port
        normalized_edges.append(replace(edge, points=tuple(points)))
    return replace(parsed, edges=tuple(normalized_edges))


def _align_hidden_degree_two_nodes(
    parsed: SingleLineDocument,
) -> SingleLineDocument:
    """Align an unambiguous hidden chain node to its two shared endpoints."""

    external_edges = tuple(edge for edge in parsed.edges if edge.room_id is None)
    incidence: dict[str, list[tuple[int, WorldPoint]]] = {}
    for index, edge in enumerate(external_edges):
        incidence.setdefault(edge.source_node, []).append((index, edge.points[0]))
        incidence.setdefault(edge.target_node, []).append((index, edge.points[-1]))

    normalized_nodes: list[SingleLineNodeRecord] = []
    for node in parsed.nodes:
        incident = incidence.get(node.node_key, ())
        distinct_edges = {index for index, _point in incident}
        if (
            node.room_id is not None
            or node.kind != "connectivity_node"
            or not node.visually_hidden
            or len(incident) != 2
            or len(distinct_edges) != 2
        ):
            normalized_nodes.append(node)
            continue
        first_point, second_point = incident[0][1], incident[1][1]
        if math.dist(first_point, second_point) > _EPSILON:
            normalized_nodes.append(node)
            continue
        dx = first_point[0] - node.center[0]
        dy = first_point[1] - node.center[1]
        normalized_nodes.append(
            replace(
                node,
                center=first_point,
                bounds=(
                    node.bounds[0] + dx,
                    node.bounds[1] + dy,
                    node.bounds[2] + dx,
                    node.bounds[3] + dy,
                ),
                ports=tuple(
                    (name, (point[0] + dx, point[1] + dy))
                    for name, point in node.ports
                ),
            )
        )
    return replace(parsed, nodes=tuple(normalized_nodes))


def _normalize_compatible_single_line_input(
    parsed: SingleLineDocument,
) -> SingleLineDocument:
    parsed = _snap_rounding_only_equipment_endpoints(parsed)
    return _align_hidden_degree_two_nodes(parsed)


def _node_kind(value: str) -> MacroNodeKind:
    if value == "equipment":
        return MacroNodeKind.EXTERNAL_DEVICE
    if value == "connectivity_node":
        return MacroNodeKind.EXTERNAL_JUNCTION
    return MacroNodeKind.EXTERNAL_ENDPOINT


def _edge_outward_direction(
    edge: SingleLineEdgeRecord,
    node_key: str,
) -> WorldPoint:
    points = edge.points if edge.source_node == node_key else tuple(reversed(edge.points))
    origin = points[0]
    adjacent = next(
        (point for point in points[1:] if math.dist(origin, point) > _EPSILON),
        None,
    )
    if adjacent is None:
        raise _fail(f"主边 {edge.edge_id} 在节点 {node_key} 处没有有效出线段")
    dx = adjacent[0] - origin[0]
    dy = adjacent[1] - origin[1]
    length = math.hypot(dx, dy)
    return dx / length, dy / length


def _degree_two_node_is_chainable(
    node_key: str,
    edges: tuple[SingleLineEdgeRecord, SingleLineEdgeRecord],
) -> bool:
    # A declared degree-two connectivity node is topologically an intermediate
    # point even when both source polylines initially leave it in the same
    # direction.  The latter is a drawing artefact (a folded/common segment),
    # not a branch.  Validate both incidences, then contract the node so it does
    # not become an unnecessary routing obstacle.
    _edge_outward_direction(edges[0], node_key)
    _edge_outward_direction(edges[1], node_key)
    return True


def build_single_line_input(
    root: etree._Element,
) -> GlobalGraphicsInput:
    parsed = _normalize_compatible_single_line_input(
        parse_single_line_document(root)
    )
    stations = tuple(
        SourceStation(
            f"station:{room.room_id}",
            room.room_id,
            room.bounds,
            room.owner_paths,
            frozenset({room.room_id}),
            frozenset(),
        )
        for room in parsed.rooms
    )
    node_by_key = {item.node_key: item for item in parsed.nodes}
    topology_nodes: dict[str, SourceTopologyNode] = {}
    lines: list[SourceLine] = []
    chains: list[SourceChain] = []

    def endpoint_key(
        edge: SingleLineEdgeRecord,
        node: SingleLineNodeRecord,
        port_name: str | None,
        terminal_point: WorldPoint,
    ) -> str:
        if node.room_id is not None:
            key = node.node_key
            point = node.center
        elif node.kind == "equipment":
            port_points = dict(node.ports)
            if not port_name or port_name not in port_points:
                raise _fail(f"主边 {edge.edge_id} 的外部设备 {node.node_key} 缺少显式端口")
            point = port_points[port_name]
            if math.dist(point, terminal_point) > _EPSILON:
                raise _fail(f"主边 {edge.edge_id} 的端点与设备端口 {port_name} 不一致")
            key = f"single-line-terminal:{node.node_key}:{port_name}"
        else:
            point = node.center
            if math.dist(point, terminal_point) > _EPSILON:
                raise _fail(f"主边 {edge.edge_id} 的端点与节点 {node.node_key} 中心不一致")
            key = node.node_key
        candidate = SourceTopologyNode(
            key,
            _node_kind(node.kind),
            point,
            frozenset({node.raw_id, node.node_key}),
            frozenset({edge.edge_id}),
            node.room_id,
            node.bounds,
            node.owner_paths,
        )
        existing = topology_nodes.get(key)
        if existing is not None and (
            math.dist(existing.point, candidate.point) > _EPSILON
            or existing.station_id != candidate.station_id
            or existing.member_paths != candidate.member_paths
        ):
            raise _fail(f"节点端点身份 {key} 的几何或归属不一致")
        topology_nodes[key] = candidate if existing is None else replace(
            existing,
            object_ids=existing.object_ids | candidate.object_ids,
            glink_refs=existing.glink_refs | candidate.glink_refs,
        )
        return key

    external_edges = tuple(edge for edge in parsed.edges if edge.room_id is None)
    adjacency: dict[str, list[int]] = {}
    for index, edge in enumerate(external_edges):
        adjacency.setdefault(edge.source_node, []).append(index)
        adjacency.setdefault(edge.target_node, []).append(index)
    for values in adjacency.values():
        values.sort(key=lambda index: external_edges[index].edge_id)

    terminal_nodes: set[str] = set()
    for node_key, incident in adjacency.items():
        node = node_by_key[node_key]
        incident_edges = tuple(external_edges[index] for index in incident)
        if (
            node.room_id is not None
            or node.kind != "connectivity_node"
            or len(incident_edges) != 2
            or not _degree_two_node_is_chainable(node_key, incident_edges)
        ):
            terminal_nodes.add(node_key)
    remaining_nodes = set(adjacency)
    while remaining_nodes:
        seed = min(remaining_nodes)
        component: set[str] = set()
        pending = [seed]
        while pending:
            node_key = pending.pop()
            if node_key in component:
                continue
            component.add(node_key)
            for edge_index in adjacency[node_key]:
                edge = external_edges[edge_index]
                other = (
                    edge.target_node
                    if edge.source_node == node_key
                    else edge.source_node
                )
                if other not in component:
                    pending.append(other)
        remaining_nodes.difference_update(component)
        if not component & terminal_nodes:
            if len(component) < 2:
                raise _fail(f"外部线路分量 {seed} 不能形成两个不同结构端点")
            terminal_nodes.update(sorted(component)[:2])

    visited_edges: set[int] = set()
    path_to_chain: dict[XmlPath, str] = {}
    for start_node_key in sorted(terminal_nodes):
        for first_edge_index in adjacency.get(start_node_key, ()):
            if first_edge_index in visited_edges:
                continue
            oriented_edges: list[tuple[SingleLineEdgeRecord, bool]] = []
            ordered_points: list[WorldPoint] = []
            current_node_key = start_node_key
            edge_index = first_edge_index
            while True:
                if edge_index in visited_edges:
                    raise _fail(
                        f"从节点 {start_node_key} 出发的逻辑链重复经过主边"
                    )
                visited_edges.add(edge_index)
                edge = external_edges[edge_index]
                if edge.source_node == current_node_key:
                    forward = True
                    next_node_key = edge.target_node
                    edge_points = edge.points
                elif edge.target_node == current_node_key:
                    forward = False
                    next_node_key = edge.source_node
                    edge_points = tuple(reversed(edge.points))
                else:
                    raise _fail(f"主边 {edge.edge_id} 与逻辑链节点不连续")
                if ordered_points and math.dist(ordered_points[-1], edge_points[0]) > _EPSILON:
                    raise _fail(
                        f"主边 {edge.edge_id} 在显式连接节点 {current_node_key} 处几何不连续"
                    )
                ordered_points.extend(edge_points[1:] if ordered_points else edge_points)
                oriented_edges.append((edge, forward))
                if next_node_key in terminal_nodes:
                    end_node_key = next_node_key
                    break
                if math.dist(node_by_key[next_node_key].center, ordered_points[-1]) > _EPSILON:
                    raise _fail(
                        f"二度连接节点 {next_node_key} 的中心与主边端点不一致"
                    )
                candidates = [
                    candidate
                    for candidate in adjacency[next_node_key]
                    if candidate not in visited_edges
                ]
                if len(candidates) != 1:
                    raise _fail(
                        f"二度连接节点 {next_node_key} 无法确定唯一后继主边"
                    )
                current_node_key = next_node_key
                edge_index = candidates[0]

            first_edge, first_forward = oriented_edges[0]
            last_edge, last_forward = oriented_edges[-1]
            start_node = node_by_key[start_node_key]
            end_node = node_by_key[end_node_key]
            start_key = endpoint_key(
                first_edge,
                start_node,
                first_edge.source_port_name
                if first_forward
                else first_edge.target_port_name,
                ordered_points[0],
            )
            end_key = endpoint_key(
                last_edge,
                end_node,
                last_edge.target_port_name
                if last_forward
                else last_edge.source_port_name,
                ordered_points[-1],
            )
            if start_key == end_key:
                raise _fail(
                    f"从主边 {first_edge.edge_id} 开始的逻辑链两端相同"
                )
            chain_key = f"single-line-chain:{first_edge.edge_id}"
            member_paths = tuple(edge.primitive_path for edge, _ in oriented_edges)
            object_ids = frozenset().union(
                *(edge.object_ids for edge, _ in oriented_edges)
            )
            glink_refs = frozenset().union(
                *(edge.glink_refs for edge, _ in oriented_edges)
            )
            chains.append(
                SourceChain(
                    chain_key,
                    member_paths,
                    (start_key, end_key),
                    object_ids,
                    glink_refs,
                    False,
                    tuple(ordered_points),
                )
            )
            for path in member_paths:
                path_to_chain[path] = chain_key

    if len(visited_edges) != len(external_edges):
        raise _fail("外部主边没有被逻辑链完整覆盖")
    lines.extend(
        SourceLine(
            edge.primitive_path,
            edge.svg_id,
            edge.points,
            edge.object_ids,
            edge.glink_refs,
            (path_to_chain[edge.primitive_path],),
            document_order,
            False,
        )
        for document_order, edge in enumerate(external_edges)
    )
    if not lines:
        raise _fail("没有可参与全局布局的站外主边")
    config = replace(
        MacroLayoutConfig.from_station_boxes(stations),
        # All abstract modes are proxy-ranked before this flag is read;
        # compare both hard-valid candidates using their actual routed quality.
        first_feasible_candidate=False,
        physical_candidate_limit=2,
        target_canvas_aspect=1.25,
        max_astar_states=3_000,
        max_ripup_passes=7,
        astar_heuristic_weight=4.0,
        routing_success_limit=2,
        refinement_enabled=True,
        refinement_problem_node_limit=4,
        refinement_proxy_candidate_limit=8,
        refinement_route_candidate_limit=1,
        refinement_move_rounds=1,
        refinement_slide_limit=4,
        refinement_time_limit_seconds=30.0,
    )
    return GlobalGraphicsInput(
        stations,
        tuple(lines),
        tuple(sorted(topology_nodes.values(), key=lambda item: item.key)),
        tuple(chains),
        config,
    )
