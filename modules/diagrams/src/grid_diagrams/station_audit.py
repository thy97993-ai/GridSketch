"""Deterministic, read-only audits for station-room drawing results.

The auditor deliberately reports evidence without repairing room membership or
layout.  SQL/DisplayGraph metadata remains authoritative for semantics; SVG
geometry is used only to audit the final visible result.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import html
import json
from math import cos, hypot, radians, sin
from pathlib import Path
import re
from typing import Iterable, Mapping
from xml.etree import ElementTree

from .diagrams import (
    DiagramEdge,
    DiagramNode,
    DiagramSpec,
    DisplayGraph,
    resolve_room_memberships,
)
from .drawing_rules import (
    OFFICIAL_CONNECTION_DASH_RATIO,
    STATION_BOUNDARY_PREVIEW_DASHARRAY,
)
from .outputs import stable_json_dumps, write_text_artifact
from .reference_svg_audit import ReferenceSvgInventory
from .symbols import STATEFUL_SYMBOL_KEYS, SVG_FAMILY_BY_KEY


STATION_AUDIT_SCHEMA_VERSION = 2
STATION_AUDIT_SCOPE = "station_internal_only"
STATION_AUDIT_EXCLUDED_DOMAINS = (
    "global_feeder_layout",
    "inter_station_layout",
    "external_edge_routing",
    "roomless_device_membership_candidates",
    "reference_glink_global_relations",
)


@dataclass(frozen=True)
class StationAuditContext:
    """Complete, read-only evidence supplied to the station auditor."""

    spec: DiagramSpec | Mapping[str, object]
    display_graph: DisplayGraph
    display_layout: object
    room_plans: Mapping[str, object]
    rendered_edge_ids: frozenset[str]
    svg_text: str
    reference_inventory: ReferenceSvgInventory | None = None
_SWITCH_LIKE_SYMBOL_KEYS = frozenset({"1321", "1322", "1705", "1706", "1708", "1709"})
# Every stateful contact family must report whether its selected standard
# definition is internally connected or disconnected.
_STATEFUL_CONTACT_SWITCH_GLYPH_KEYS = STATEFUL_SYMBOL_KEYS
_REFERENCE_MEMBERSHIP_RULES = frozenset(
    {
        "SQL_ROOM_ASSIGNED_BUT_DISPLAY_MISSING",
        "STATION_MEMBER_ROOM_MISMATCH",
        "STATION_VISUAL_ROOM_NODE_NOT_IN_LOCAL_PLAN",
        "STATION_MEMBER_UNASSIGNED_TO_BAY",
        "ROOMLESS_SWITCHLIKE_CANDIDATE",
    }
)
_TRANSLATE_RE = re.compile(
    r"translate\(\s*(-?(?:\d+(?:\.\d*)?|\.\d+))(?:[ ,]+(-?(?:\d+(?:\.\d*)?|\.\d+)))?\s*\)"
)


def _classes(element: ElementTree.Element) -> frozenset[str]:
    return frozenset(element.attrib.get("class", "").split())


def _as_string_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(sorted({str(item) for item in value if str(item)}))
    return ()


def _as_mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _box(value: str | None) -> tuple[float, float, float, float] | None:
    if not value:
        return None
    try:
        values = tuple(float(item.strip()) for item in value.split(","))
    except ValueError:
        return None
    if len(values) != 4:
        return None
    return values


def _point(value: str | None) -> tuple[float, float] | None:
    if not value:
        return None
    try:
        values = tuple(float(item.strip()) for item in value.split(","))
    except ValueError:
        return None
    return values if len(values) == 2 else None


def _translation(value: str | None) -> tuple[float, float] | None:
    if not value:
        return None
    match = _TRANSLATE_RE.search(value)
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2) or 0.0)


def _interval_gap(first: tuple[float, float], second: tuple[float, float]) -> float:
    if first[1] < second[0]:
        return second[0] - first[1]
    if second[1] < first[0]:
        return first[0] - second[1]
    return 0.0


def _node_mapping(node: DiagramNode | Mapping[str, object]) -> Mapping[str, object]:
    if isinstance(node, DiagramNode):
        return {
            "node_id": node.node_id,
            "raw_id": node.raw_id,
            "kind": node.kind,
            "label": node.label,
            "symbol_key": node.symbol_key,
            "attributes": node.attributes,
        }
    return node


def _edge_mapping(edge: DiagramEdge | Mapping[str, object]) -> Mapping[str, object]:
    if isinstance(edge, DiagramEdge):
        return {
            "edge_id": edge.edge_id,
            "source": edge.source,
            "target": edge.target,
            "kind": edge.kind,
            "physical": edge.physical,
            "attributes": edge.attributes,
        }
    return edge


def _issue(
    rule_id: str,
    severity: str,
    category: str,
    message: str,
    *,
    room_id: str | None = None,
    node_id: str | None = None,
    raw_id: str | None = None,
    label: str | None = None,
    evidence: Mapping[str, object] | None = None,
    evidence_level: str = "model",
    confirmation_status: str = "confirmed",
    blocking_scope: str = "station_drawing",
) -> dict[str, object]:
    return {
        "issue_id": "",
        "rule_id": rule_id,
        "severity": severity,
        "category": category,
        "message": message,
        "room_id": room_id,
        "node_id": node_id,
        "raw_id": raw_id,
        "label": label,
        "evidence_level": evidence_level,
        "confirmation_status": confirmation_status,
        "blocking_scope": blocking_scope,
        "evidence": dict(evidence or {}),
    }


_ISSUE_CLASSIFICATION: Mapping[str, tuple[str, str, str]] = {
    "STATION_MEMBER_UNASSIGNED_TO_BAY": (
        "P3",
        "topology",
        "STATION_UNASSIGNED_TOPOLOGY_EVIDENCE_GAP",
    ),
    "STATION_VISUAL_ROOM_NODE_NOT_IN_LOCAL_PLAN": (
        "P0",
        "inventory",
        "STATION_LOCAL_PLAN_MEMBERSHIP_GAP",
    ),
    "STATION_VISUAL_ROOM_PLAN_MISMATCH": (
        "P0",
        "inventory",
        "STATION_LOCAL_PLAN_MEMBERSHIP_GAP",
    ),
    "STATION_PLAN_MEMBER_MULTIPLE_ROOMS": (
        "P0",
        "inventory",
        "STATION_LOCAL_PLAN_MEMBERSHIP_GAP",
    ),
    "SQL_ROOM_ASSIGNED_BUT_DISPLAY_MISSING": (
        "P0",
        "inventory",
        "STATION_INTERNAL_MEMBER_RENDER_GAP",
    ),
    "STATION_MEMBER_ROOM_MISMATCH": (
        "P0",
        "inventory",
        "STATION_INTERNAL_MEMBER_RENDER_GAP",
    ),
    "STATION_GLYPH_DUPLICATED": (
        "P0",
        "inventory",
        "STATION_INTERNAL_MEMBER_RENDER_GAP",
    ),
    "STATION_ROOM_MEMBER_COVERAGE": (
        "P0",
        "inventory",
        "STATION_ROOM_HIERARCHY_COVERAGE_GAP",
    ),
    "STATION_BAY_MEMBER_COVERAGE": (
        "P0",
        "topology",
        "STATION_ROOM_HIERARCHY_COVERAGE_GAP",
    ),
    "STATION_BOUNDARY_PORT_COVERAGE": (
        "P1",
        "topology",
        "STATION_BOUNDARY_PORT_COVERAGE_GAP",
    ),
    "STATION_BUS_BAY_RECIPROCITY": (
        "P1",
        "topology",
        "STATION_BUS_BAY_SKELETON_GAP",
    ),
    "STATION_BAY_DISCONNECTED": (
        "P1",
        "topology",
        "STATION_BAY_TOPOLOGY_GAP",
    ),
    "STATION_DISPLAY_EDGE_EVIDENCE_MISSING": (
        "P1",
        "topology",
        "STATION_DISPLAY_EDGE_EVIDENCE_GAP",
    ),
    "STATION_BARE_CN_LINE_EDGE": (
        "P1",
        "topology",
        "STATION_DISPLAY_EDGE_EVIDENCE_GAP",
    ),
    "STATION_BRANCH_LINEARIZED": (
        "P1",
        "topology",
        "STATION_BAY_TOPOLOGY_GAP",
    ),
    "STATION_RENDER_EDGE_CLOSURE": (
        "P1",
        "render",
        "STATION_RENDER_TOPOLOGY_CLOSURE_GAP",
    ),
    "STATION_RENDER_EDGE_ENDPOINT_MISMATCH": (
        "P1",
        "render",
        "STATION_RENDER_TOPOLOGY_CLOSURE_GAP",
    ),
    "STATION_RENDER_PORT_CLOSURE": (
        "P1",
        "render",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_RENDER_PORT_ANCHOR_MISMATCH": (
        "P2",
        "geometry",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_RENDER_PORT_NOT_ON_FRAME": (
        "P2",
        "geometry",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_RENDER_PORT_STYLE_MISMATCH": (
        "P2",
        "style",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_RENDER_PORT_EXTENT_MISMATCH": (
        "P2",
        "geometry",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_DIRECT_BUS_PORT_EXIT_MISMATCH": (
        "P2",
        "geometry",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_DIRECT_BUS_PORT_PREVIEW_MISMATCH": (
        "P2",
        "geometry",
        "STATION_RENDER_PORT_CLOSURE_GAP",
    ),
    "STATION_GLYPH_FAMILY_MISMATCH": (
        "P2",
        "glyph_semantics",
        "STATION_DEVICE_SEMANTICS_GAP",
    ),
    "STATION_DEVICE_PORT_COUNT_MISMATCH": (
        "P2",
        "glyph_semantics",
        "STATION_DEVICE_SEMANTICS_GAP",
    ),
    "STATION_CLOSED_SWITCH_GLYPH_DISCONTINUITY": (
        "P1",
        "glyph_semantics",
        "STATION_DEVICE_SEMANTICS_GAP",
    ),
    "STATION_GROUND_BRANCH_SEMANTIC_ERROR": (
        "P1",
        "glyph_semantics",
        "STATION_DEVICE_SEMANTICS_GAP",
    ),
    "STATION_SHUNT_ATTACHMENT_RENDER_MISMATCH": (
        "P1",
        "geometry",
        "STATION_BUS_SHUNT_RENDER_GAP",
    ),
    "STATION_EDGE_ENDPOINT_GAP": (
        "P2",
        "geometry",
        "STATION_INTERNAL_GEOMETRY_GAP",
    ),
    "STATION_BUS_JUNCTION_MASKED": (
        "P1",
        "render",
        "STATION_BUS_JUNCTION_RENDER_GAP",
    ),
    "STATION_LABEL_OWNER_AMBIGUOUS": (
        "P3",
        "legibility",
        "STATION_INTERNAL_LABEL_PLACEMENT_GAP",
    ),
    "STATION_LABEL_DETACHED": (
        "P3",
        "legibility",
        "STATION_INTERNAL_LABEL_PLACEMENT_GAP",
    ),
    "REFERENCE_STATION_MEMBER_RENDERED_OUTSIDE": (
        "P1",
        "reference_membership",
        "REFERENCE_STATION_LOCAL_MEMBERSHIP_GAP",
    ),
    "REFERENCE_STATION_MEMBER_ROOM_CONFLICT": (
        "P1",
        "reference_membership",
        "REFERENCE_STATION_LOCAL_MEMBERSHIP_GAP",
    ),
    "REFERENCE_STATION_MEMBER_ROOM_UNRESOLVED": (
        "P2",
        "reference_membership",
        "REFERENCE_STATION_LOCAL_MEMBERSHIP_GAP",
    ),
    "REFERENCE_STATION_TERMINALLESS_MEMBER_CANDIDATE": (
        "P2",
        "reference_membership",
        "REFERENCE_STATION_LOCAL_MEMBERSHIP_GAP",
    ),
    "REFERENCE_STATION_OBJECT_SQL_NODE_MISSING": (
        "P4",
        "reference_observation",
        "STATION_REFERENCE_OBSERVATION_DIFFERENCE",
    ),
    "REFERENCE_OBJECT_NOT_UNIQUE": (
        "P4",
        "reference_observation",
        "STATION_REFERENCE_OBSERVATION_DIFFERENCE",
    ),
    "STATION_BOUNDARY_PORT_UNASSIGNED_TO_BAY": (
        "P1",
        "topology",
        "STATION_BUS_BAY_SKELETON_GAP",
    ),
    "STATION_BUS_RAIL_COUNT_MISMATCH": (
        "P1",
        "topology",
        "STATION_BUS_BAY_SKELETON_GAP",
    ),
    "STATION_GLYPH_OUTSIDE_ROOM": (
        "P2",
        "geometry",
        "STATION_INTERNAL_GEOMETRY_GAP",
    ),
    "STATION_BUS_RAIL_NOT_EXTENDED": (
        "P2",
        "geometry",
        "STATION_INTERNAL_GEOMETRY_GAP",
    ),
    "STATION_LABEL_GEOMETRY_CONFLICT": (
        "P3",
        "legibility",
        "STATION_INTERNAL_LABEL_PLACEMENT_GAP",
    ),
    "STATION_LABEL_FALLBACK_RECORDED": (
        "P3",
        "legibility",
        "STATION_INTERNAL_LABEL_PLACEMENT_GAP",
    ),
    "STATION_SYMBOL_LIBRARY_DIAGNOSTIC": (
        "P4",
        "style",
        "STATION_INTERNAL_GLYPH_FIDELITY_GAP",
    ),
}

_ROOT_MESSAGES: Mapping[str, str] = {
    "STATION_UNASSIGNED_TOPOLOGY_EVIDENCE_GAP": (
        "成员已完整保留，但现有模型证据不能证明其与母线骨架之间的间隔归属。"
    ),
    "STATION_LOCAL_PLAN_MEMBERSHIP_GAP": (
        "站房可视对象清单与局部母线间隔计划不守恒。"
    ),
    "STATION_INTERNAL_MEMBER_RENDER_GAP": (
        "站房权威成员清单与最终渲染对象不守恒。"
    ),
    "STATION_ROOM_HIERARCHY_COVERAGE_GAP": (
        "站房成员没有在母线骨架、间隔和未分配集合之间完整守恒。"
    ),
    "STATION_BOUNDARY_PORT_COVERAGE_GAP": (
        "站房边界端口没有在母线、间隔和未分配集合之间完整守恒。"
    ),
    "STATION_BAY_TOPOLOGY_GAP": "站房间隔拓扑未保持母线可达性或分支结构。",
    "STATION_DISPLAY_EDGE_EVIDENCE_GAP": (
        "站房显示边缺少可追溯的模型证据或错误表达连接点链。"
    ),
    "STATION_RENDER_TOPOLOGY_CLOSURE_GAP": (
        "最终SVG中的站房显示边与应渲染显示边集合不闭合。"
    ),
    "STATION_RENDER_PORT_CLOSURE_GAP": (
        "最终SVG中的站房边界端口标记不完整，或其线路样式、边框交点和受控外伸终点不规范。"
    ),
    "STATION_DEVICE_SEMANTICS_GAP": (
        "站房设备图元、接地语义或可连接端口与模型不一致。"
    ),
    "STATION_BUS_SHUNT_RENDER_GAP": (
        "单端接地设备的计划附件证据没有在最终 SVG 中形成独立、可追溯的母线抽头。"
    ),
    "REFERENCE_STATION_LOCAL_MEMBERSHIP_GAP": (
        "参考图形与模型证据共同显示站房局部成员投影存在缺口。"
    ),
    "STATION_BUS_BAY_SKELETON_GAP": "站房母线—间隔—边界端口骨架不完整。",
    "STATION_INTERNAL_GEOMETRY_GAP": "站房内部图元或母线几何不符合局部边界约束。",
    "STATION_INTERNAL_LABEL_PLACEMENT_GAP": "站房内部标签布局仍存在可读性冲突。",
    "STATION_INTERNAL_GLYPH_FIDELITY_GAP": "站房内部图元未完全采用规范图元表达。",
    "STATION_REFERENCE_OBSERVATION_DIFFERENCE": (
        "生成站房与只读参考 SVG 的局部观察值存在差异。"
    ),
}


def _classify_issue(item: Mapping[str, object]) -> dict[str, object]:
    rule_id = str(item.get("rule_id", ""))
    category = str(item.get("category", ""))
    if rule_id in _ISSUE_CLASSIFICATION:
        priority, stage, root_rule_id = _ISSUE_CLASSIFICATION[rule_id]
    elif category.startswith("reference_"):
        priority, stage, root_rule_id = (
            "P4",
            "reference_observation",
            "STATION_REFERENCE_OBSERVATION_DIFFERENCE",
        )
    else:
        priority, stage, root_rule_id = (
            "P4",
            "style",
            f"STATION_INTERNAL_{category.upper() or 'OTHER'}_GAP",
        )
    classified = {
        **item,
        "priority": priority,
        "stage": stage,
        "root_rule_id": root_rule_id,
    }
    if category.startswith("reference_") and item.get("evidence_level") == "model":
        classified.update(
            evidence_level="E1",
            confirmation_status="reference_observation",
            blocking_scope="reference_conformance",
        )
    return classified


def _field(value: object, name: str, default: object = ()) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _node_ids(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return ()
    result: list[str] = []
    for value in values:
        node_id = _field(value, "node_id", value if isinstance(value, str) else "")
        if node_id:
            result.append(str(node_id))
    return tuple(result)


def _port_ids(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return ()
    result: list[str] = []
    for value in values:
        port_id = _field(value, "port_id", value if isinstance(value, str) else "")
        if port_id:
            result.append(str(port_id))
    return tuple(result)


def _station_partition_issues(context: StationAuditContext) -> list[dict[str, object]]:
    """Compare room groups with the exact topology objects consumed by layout."""

    issues: list[dict[str, object]] = []
    groups = {group.room_id: group for group in context.display_graph.room_groups}
    plan_room_ids = {str(room_id) for room_id in context.room_plans}
    for room_id in sorted(set(groups) | plan_room_ids):
        room = groups.get(room_id)
        plan = context.room_plans.get(room_id)
        if room is None or plan is None:
            issues.append(
                _issue(
                    "STATION_ROOM_MEMBER_COVERAGE",
                    "error",
                    "topology_inventory",
                    "站房分组与局部布局计划没有一一对应。",
                    room_id=room_id,
                    evidence={
                        "room_group_present": room is not None,
                        "room_plan_present": plan is not None,
                    },
                )
            )
            continue

        expected_members = {node.node_id for node in room.members}
        bus_groups = tuple(_field(plan, "bus_groups", ()))
        bay_groups = tuple(_field(plan, "bay_groups", ()))
        bus_members = [
            node_id
            for bus in bus_groups
            for node_id in (
                *_node_ids(_field(bus, "busbar_nodes", ())),
                *_node_ids(_field(bus, "backbone_junction_nodes", ())),
            )
        ]
        bay_members = [
            node_id
            for bay in bay_groups
            for node_id in _node_ids(_field(bay, "members", ()))
        ]
        unassigned_members = list(
            _as_string_tuple(_field(plan, "unassigned_member_node_ids", ()))
        )
        partitioned_members = bus_members + bay_members + unassigned_members
        missing_members = sorted(expected_members - set(partitioned_members))
        extra_members = sorted(set(partitioned_members) - expected_members)
        duplicate_members = sorted(
            node_id
            for node_id, count in Counter(partitioned_members).items()
            if count > 1
        )
        if missing_members or extra_members or duplicate_members:
            issues.append(
                _issue(
                    "STATION_ROOM_MEMBER_COVERAGE",
                    "error",
                    "topology_inventory",
                    "站房成员在母线骨架、间隔和未分配集合之间不守恒。",
                    room_id=room_id,
                    evidence={
                        "expected_member_count": len(expected_members),
                        "partitioned_member_count": len(partitioned_members),
                        "missing_member_ids": missing_members,
                        "extra_member_ids": extra_members,
                        "duplicate_member_ids": duplicate_members,
                    },
                )
            )

        member_order_by_bay = _as_mapping(_field(plan, "member_order_by_bay", {}))
        for bay in sorted(
            bay_groups,
            key=lambda item: str(_field(item, "bay_id", "")),
        ):
            bay_id = str(_field(bay, "bay_id", ""))
            expected_bay_members = set(_node_ids(_field(bay, "members", ())))
            raw_order = member_order_by_bay.get(bay_id, ())
            ordered_members = [
                str(value)
                for value in raw_order
            ] if isinstance(raw_order, (list, tuple)) else []
            missing = sorted(expected_bay_members - set(ordered_members))
            extra = sorted(set(ordered_members) - expected_bay_members)
            duplicates = sorted(
                node_id
                for node_id, count in Counter(ordered_members).items()
                if count > 1
            )
            if missing or extra or duplicates:
                issues.append(
                    _issue(
                        "STATION_BAY_MEMBER_COVERAGE",
                        "error",
                        "topology",
                        "间隔成员顺序不是该间隔成员集合的完整排列。",
                        room_id=room_id,
                        node_id=bay_id or None,
                        evidence={
                            "bay_id": bay_id,
                            "missing_member_ids": missing,
                            "extra_member_ids": extra,
                            "duplicate_member_ids": duplicates,
                        },
                    )
                )

        expected_ports = {port.port_id for port in room.boundary_ports}
        assigned_ports = [
            port_id
            for bus in bus_groups
            for port_id in _port_ids(_field(bus, "direct_boundary_ports", ()))
        ] + [
            port_id
            for bay in bay_groups
            for port_id in _port_ids(_field(bay, "boundary_ports", ()))
        ] + list(
            _as_string_tuple(_field(plan, "unassigned_boundary_port_ids", ()))
        )
        missing_ports = sorted(expected_ports - set(assigned_ports))
        extra_ports = sorted(set(assigned_ports) - expected_ports)
        duplicate_ports = sorted(
            port_id
            for port_id, count in Counter(assigned_ports).items()
            if count > 1
        )
        if missing_ports or extra_ports or duplicate_ports:
            issues.append(
                _issue(
                    "STATION_BOUNDARY_PORT_COVERAGE",
                    "error",
                    "topology",
                    "站房边界端口没有恰好分配一次。",
                    room_id=room_id,
                    evidence={
                        "missing_port_ids": missing_ports,
                        "extra_port_ids": extra_ports,
                        "duplicate_port_ids": duplicate_ports,
                    },
                )
            )

        bus_bays = {
            str(_field(bus, "bus_group_id", "")): set(
                _as_string_tuple(_field(bus, "bay_ids", ()))
            )
            for bus in bus_groups
        }
        bay_buses = {
            str(_field(bay, "bay_id", "")): set(
                _as_string_tuple(_field(bay, "bus_group_ids", ()))
            )
            for bay in bay_groups
        }
        mismatches: list[list[str]] = []
        for bus_id, bay_ids in sorted(bus_bays.items()):
            for bay_id in sorted(bay_ids):
                if bus_id not in bay_buses.get(bay_id, set()):
                    mismatches.append([bus_id, bay_id, "bus_only"])
        for bay_id, bus_ids in sorted(bay_buses.items()):
            for bus_id in sorted(bus_ids):
                if bay_id not in bus_bays.get(bus_id, set()):
                    mismatches.append([bus_id, bay_id, "bay_only"])
        if mismatches:
            issues.append(
                _issue(
                    "STATION_BUS_BAY_RECIPROCITY",
                    "error",
                    "topology",
                    "母线与间隔的双向引用不一致。",
                    room_id=room_id,
                    evidence={"mismatches": mismatches},
                )
            )
    return issues


def _station_topology_issues(context: StationAuditContext) -> list[dict[str, object]]:
    """Audit station reachability and evidence-backed display-edge semantics."""

    issues: list[dict[str, object]] = []
    display_edges = {edge.edge_id: edge for edge in context.display_graph.edges}
    display_nodes = {node.node_id: node for node in context.display_graph.nodes}
    if isinstance(context.spec, DiagramSpec):
        spec_edge_ids = {edge.edge_id for edge in context.spec.edges}
        spec_nodes = {node.node_id: node for node in context.spec.nodes}
    else:
        spec_edge_ids = {
            str(_edge_mapping(edge).get("edge_id", ""))
            for edge in context.spec.get("edges", ())
        }
        spec_nodes = {
            str(_node_mapping(node).get("node_id", "")): _node_mapping(node)
            for node in context.spec.get("nodes", ())
        }
    positions = _as_mapping(_field(context.display_layout, "positions", {}))

    for room in context.display_graph.room_groups:
        for bay in room.bay_groups:
            member_ids = {node.node_id for node in bay.members}
            attachment_ids = set(bay.bus_attachment_node_ids)
            adjacency: dict[str, set[str]] = defaultdict(set)
            for edge in (*bay.internal_edges, *bay.bus_connection_edges):
                adjacency[edge.source].add(edge.target)
                adjacency[edge.target].add(edge.source)
            reachable = set(attachment_ids)
            frontier = list(sorted(attachment_ids))
            while frontier:
                current = frontier.pop()
                for neighbor in sorted(adjacency.get(current, ())):
                    if neighbor not in reachable:
                        reachable.add(neighbor)
                        frontier.append(neighbor)
            unreachable = sorted(member_ids - reachable)
            if unreachable:
                issues.append(
                    _issue(
                        "STATION_BAY_DISCONNECTED",
                        "error",
                        "topology",
                        "间隔成员不能从母线挂接点到达。",
                        room_id=room.room_id,
                        node_id=bay.bay_id,
                        evidence={
                            "bay_id": bay.bay_id,
                            "bus_attachment_node_ids": sorted(attachment_ids),
                            "unreachable_member_ids": unreachable,
                        },
                    )
                )

            branch_nodes = sorted(
                node_id
                for node_id in member_ids
                if len(adjacency.get(node_id, ())) >= 3
            )
            bay_points = []
            for node_id in sorted(member_ids):
                point = positions.get(node_id)
                if point is None:
                    continue
                x = _field(point, "x", None)
                y = _field(point, "y", None)
                if x is not None and y is not None:
                    bay_points.append((float(x), float(y)))
            if branch_nodes and len(bay_points) >= 3:
                same_x = max(x for x, _ in bay_points) - min(x for x, _ in bay_points) <= 0.5
                same_y = max(y for _, y in bay_points) - min(y for _, y in bay_points) <= 0.5
                if same_x or same_y:
                    issues.append(
                        _issue(
                            "STATION_BRANCH_LINEARIZED",
                            "warning",
                            "topology_geometry",
                            "分支间隔的全部成员被压到单一直线上，存在视觉串联歧义。",
                            room_id=room.room_id,
                            node_id=bay.bay_id,
                            evidence={
                                "bay_id": bay.bay_id,
                                "branch_node_ids": branch_nodes,
                                "member_positions": bay_points,
                                "layout_axis": "vertical" if same_x else "horizontal",
                            },
                        )
                    )

        station_edge_ids = {edge.edge_id for edge in room.internal_edges} | {
            port.display_edge_id for port in room.boundary_ports
        }
        for edge_id in sorted(station_edge_ids):
            edge = display_edges.get(edge_id)
            if edge is None:
                continue
            attributes = _as_mapping(edge.attributes)
            evidence_ids = tuple(edge.evidence_edge_ids) or _as_string_tuple(
                attributes.get("evidence_edge_ids")
            )
            unknown_evidence = sorted(set(evidence_ids) - spec_edge_ids)
            if not evidence_ids or unknown_evidence:
                issues.append(
                    _issue(
                        "STATION_DISPLAY_EDGE_EVIDENCE_MISSING",
                        "error",
                        "topology_evidence",
                        "站房显示边缺少有效的 DiagramSpec 边证据。",
                        room_id=room.room_id,
                        node_id=edge_id,
                        evidence={
                            "display_edge_id": edge_id,
                            "evidence_edge_ids": list(evidence_ids),
                            "unknown_evidence_edge_ids": unknown_evidence,
                        },
                    )
                )

            source = display_nodes.get(edge.source)
            target = display_nodes.get(edge.target)
            if not source or not target:
                continue
            if source.kind == "connectivity_node" and target.kind == "connectivity_node":
                source_line_segment_key = str(
                    attributes.get("source_line_segment_key") or ""
                )
                raw_line_segment = spec_nodes.get(source_line_segment_key)
                line_segment = (
                    _node_mapping(raw_line_segment)
                    if raw_line_segment is not None
                    else {}
                )
                valid_line_edge = bool(
                    edge.kind == "display_ac_line_segment"
                    and attributes.get("display_edge_role") == "feeder_line_segment"
                    and evidence_ids
                    and source_line_segment_key
                    and str(line_segment.get("symbol_key", "")) == "1702"
                )
                if not valid_line_edge:
                    issues.append(
                        _issue(
                            "STATION_BARE_CN_LINE_EDGE",
                            "error",
                            "topology_evidence",
                            "连接点之间的显示边没有合法的独立馈线段证据。",
                            room_id=room.room_id,
                            node_id=edge_id,
                            evidence={
                                "display_edge_id": edge_id,
                                "display_edge_role": attributes.get("display_edge_role"),
                                "source_line_segment_key": source_line_segment_key,
                                "source_line_segment_symbol_key": line_segment.get(
                                    "symbol_key", ""
                                ),
                            },
                        )
                    )
    return issues


def _route_reaches_frame(
    points: object,
    frame: object,
    *,
    tolerance: float = 0.75,
) -> bool | None:
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        return None
    if not isinstance(frame, (list, tuple)) or len(frame) != 4:
        return None
    left, top, right, bottom = (float(value) for value in frame)
    route = [(float(point[0]), float(point[1])) for point in points]
    for x, y in route:
        if (
            left - tolerance <= x <= right + tolerance
            and (abs(y - top) <= tolerance or abs(y - bottom) <= tolerance)
        ) or (
            top - tolerance <= y <= bottom + tolerance
            and (abs(x - left) <= tolerance or abs(x - right) <= tolerance)
        ):
            return True
    for first, second in zip(route, route[1:]):
        for x_value in (left, right):
            if (first[0] - x_value) * (second[0] - x_value) <= 0 and first[0] != second[0]:
                ratio = (x_value - first[0]) / (second[0] - first[0])
                y_value = first[1] + ratio * (second[1] - first[1])
                if top - tolerance <= y_value <= bottom + tolerance:
                    return True
        for y_value in (top, bottom):
            if (first[1] - y_value) * (second[1] - y_value) <= 0 and first[1] != second[1]:
                ratio = (y_value - first[1]) / (second[1] - first[1])
                x_value = first[0] + ratio * (second[0] - first[0])
                if left - tolerance <= x_value <= right + tolerance:
                    return True
    return False


def _station_render_closure_issues(
    context: StationAuditContext,
    inventory: Mapping[str, object],
    *,
    audit_boundary_previews: bool = True,
) -> list[dict[str, object]]:
    issues: list[dict[str, object]] = []
    display_edges = {edge.edge_id: edge for edge in context.display_graph.edges}
    edges_by_id = _as_mapping(inventory.get("edges_by_id"))
    expected_edge_ids = set(context.rendered_edge_ids)
    actual_edge_ids = set(str(edge_id) for edge_id in edges_by_id)
    duplicate_edge_ids = sorted(
        str(edge_id)
        for edge_id, records in edges_by_id.items()
        if isinstance(records, (list, tuple)) and len(records) > 1
    )
    missing_edge_ids = sorted(expected_edge_ids - actual_edge_ids)
    extra_edge_ids = sorted(actual_edge_ids - expected_edge_ids)
    if missing_edge_ids or extra_edge_ids or duplicate_edge_ids:
        issues.append(
            _issue(
                "STATION_RENDER_EDGE_CLOSURE",
                "error",
                "render_topology",
                "最终SVG显示边集合与本次应渲染边集合不一致。",
                evidence={
                    "expected_rendered_edge_count": len(expected_edge_ids),
                    "actual_rendered_edge_count": len(actual_edge_ids),
                    "missing_edge_ids": missing_edge_ids,
                    "extra_edge_ids": extra_edge_ids,
                    "duplicate_edge_ids": duplicate_edge_ids,
                    "partial_render_respected": True,
                },
            )
        )
    for edge_id in sorted(expected_edge_ids & actual_edge_ids):
        edge = display_edges.get(edge_id)
        records = edges_by_id.get(edge_id, ())
        if edge is None or not isinstance(records, (list, tuple)) or not records:
            continue
        record = _as_mapping(records[0])
        rendered_pair = {str(record.get("source", "")), str(record.get("target", ""))}
        expected_pair = {edge.source, edge.target}
        if rendered_pair != expected_pair:
            issues.append(
                _issue(
                    "STATION_RENDER_EDGE_ENDPOINT_MISMATCH",
                    "error",
                    "render_topology",
                    "最终SVG显示边端点与DisplayGraph不一致。",
                    node_id=edge_id,
                    evidence={
                        "display_edge_id": edge_id,
                        "expected_endpoints": sorted(expected_pair),
                        "rendered_endpoints": sorted(rendered_pair),
                    },
                )
            )

    if not audit_boundary_previews:
        return issues

    expected_ports = {
        port.port_id: port
        for room in context.display_graph.room_groups
        for port in room.boundary_ports
    }
    direct_port_buses = {
        str(_field(port, "port_id", "")): (
            str(_field(room, "room_id", "")),
            str(_field(bus, "bus_group_id", "")),
        )
        for room in context.display_graph.room_groups
        for bus in _field(room, "bus_groups", ())
        for port in _field(bus, "direct_boundary_ports", ())
        if str(_field(port, "port_id", ""))
    }
    preview_records = tuple(inventory.get("boundary_previews", ()))

    def _incoming_route_records(
        record: Mapping[str, object],
    ) -> tuple[Mapping[str, object], ...]:
        raw_routes = record.get("incoming_routes")
        if isinstance(raw_routes, (list, tuple)) and raw_routes:
            return tuple(_as_mapping(route) for route in raw_routes)
        legacy_points = record.get("incoming_points")
        if isinstance(legacy_points, (list, tuple)) and legacy_points:
            return (
                {
                    "port_ids": (),
                    "points": legacy_points,
                    "stroke_dasharray": record.get(
                        "incoming_stroke_dasharray", ""
                    ),
                },
            )
        return ()

    rendered_port_records: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for raw_record in preview_records:
        record = _as_mapping(raw_record)
        for port_id in _as_string_tuple(record.get("port_ids")):
            rendered_port_records[port_id].append(record)
    expected_port_ids = set(expected_ports)
    actual_port_ids = set(rendered_port_records)
    missing_port_ids = sorted(expected_port_ids - actual_port_ids)
    extra_port_ids = sorted(actual_port_ids - expected_port_ids)
    duplicate_port_ids = sorted(
        port_id for port_id, records in rendered_port_records.items() if len(records) > 1
    )
    wrong_room_port_ids = sorted(
        port_id
        for port_id in expected_port_ids & actual_port_ids
        if any(
            str(record.get("room_id", "")) != expected_ports[port_id].room_id
            for record in rendered_port_records[port_id]
        )
    )
    if missing_port_ids or extra_port_ids or duplicate_port_ids or wrong_room_port_ids:
        issues.append(
            _issue(
                "STATION_RENDER_PORT_CLOSURE",
                "error",
                "render_topology",
                "最终SVG边界端口预览与DisplayGraph边界端口不一致。",
                evidence={
                    "missing_port_ids": missing_port_ids,
                    "extra_port_ids": extra_port_ids,
                    "duplicate_port_ids": duplicate_port_ids,
                    "wrong_room_port_ids": wrong_room_port_ids,
                },
            )
        )
    rooms = _as_mapping(inventory.get("rooms"))
    rails_by_room = _as_mapping(inventory.get("rails_by_room"))
    for raw_record in preview_records:
        record = _as_mapping(raw_record)
        record_port_ids = _as_string_tuple(record.get("port_ids"))
        direct_port_ids = tuple(
            port_id for port_id in record_port_ids if port_id in direct_port_buses
        )
        if direct_port_ids:
            expected_sides: dict[str, str] = {}
            for port_id in direct_port_ids:
                room_id, bus_id = direct_port_buses[port_id]
                frame = rooms.get(room_id)
                rail = next(
                    (
                        _as_mapping(item)
                        for item in rails_by_room.get(room_id, ())
                        if str(_field(item, "bus_id", "")) == bus_id
                    ),
                    None,
                )
                if (
                    isinstance(frame, (list, tuple))
                    and len(frame) == 4
                    and rail is not None
                ):
                    rail_y = (
                        float(rail.get("y1", 0.0))
                        + float(rail.get("y2", 0.0))
                    ) / 2.0
                    expected_sides[port_id] = (
                        "top"
                        if abs(rail_y - float(frame[1]))
                        <= abs(float(frame[3]) - rail_y)
                        else "bottom"
                    )
            actual_side = str(record.get("side") or "")
            expected_side_values = set(expected_sides.values())
            mixed_port_ids = tuple(
                port_id
                for port_id in record_port_ids
                if port_id not in direct_port_buses
            )
            if (
                expected_side_values
                and (
                    len(expected_side_values) != 1
                    or actual_side not in expected_side_values
                    or mixed_port_ids
                )
            ):
                issues.append(
                    _issue(
                        "STATION_DIRECT_BUS_PORT_EXIT_MISMATCH",
                        "error",
                        "render_geometry",
                        "公共母线直属边界端口被绘制成间隔侧出口。",
                        room_id=str(record.get("room_id") or "") or None,
                        evidence={
                            "direct_bus_port_ids": list(direct_port_ids),
                            "mixed_non_bus_port_ids": list(mixed_port_ids),
                            "bus_ids_by_port": {
                                port_id: direct_port_buses[port_id][1]
                                for port_id in direct_port_ids
                            },
                            "expected_sides_by_port": expected_sides,
                            "actual_side": actual_side,
                            "invariant": (
                                "direct bus ports exit through the room side "
                                "nearest their bus rail and never share a bay exit"
                            ),
                        },
                    )
                )
            direct_preview_mismatches: dict[str, object] = {}
            preview_kind = str(record.get("preview_kind") or "line_end")
            if preview_kind != "direct_bus_continuation":
                direct_preview_mismatches["preview_kind"] = preview_kind
            if bool(record.get("has_marker")):
                direct_preview_mismatches["has_marker"] = True
            if record.get("points"):
                direct_preview_mismatches["outgoing_points"] = record.get("points")
            incoming_routes = _incoming_route_records(record)
            if incoming_routes:
                direct_preview_mismatches["visible_incoming_routes"] = (
                    incoming_routes
                )
            if direct_preview_mismatches:
                issues.append(
                    _issue(
                        "STATION_DIRECT_BUS_PORT_PREVIEW_MISMATCH",
                        "error",
                        "render_geometry",
                        "公共母线直属端口在站内局部图中不得绘制额外短续接、图元或外伸线。",
                        room_id=str(record.get("room_id") or "") or None,
                        evidence={
                            "direct_bus_port_ids": list(direct_port_ids),
                            "expected_preview_kind": "direct_bus_continuation",
                            **direct_preview_mismatches,
                        },
                    )
                )
            continue
        raw_dasharray = str(record.get("stroke_dasharray") or "")
        raw_dashoffset = str(record.get("stroke_dashoffset") or "0")
        incoming_routes = _incoming_route_records(record)
        try:
            dash_pattern = tuple(
                float(value)
                for value in re.split(r"[\s,]+", raw_dasharray.strip())
                if value
            )
        except ValueError:
            dash_pattern = ()
        if dash_pattern != STATION_BOUNDARY_PREVIEW_DASHARRAY:
            issues.append(
                _issue(
                    "STATION_RENDER_PORT_STYLE_MISMATCH",
                    "error",
                    "render_style",
                    "边界端口预览线路没有使用标准连接线的 1:1 虚线比例及布局坐标尺度。",
                    room_id=str(record.get("room_id") or "") or None,
                    evidence={
                        "port_ids": list(_as_string_tuple(record.get("port_ids"))),
                        "model_dash_ratio": " ".join(
                            f"{value:g}" for value in OFFICIAL_CONNECTION_DASH_RATIO
                        ),
                        "expected_stroke_dasharray": " ".join(
                            f"{value:g}"
                            for value in STATION_BOUNDARY_PREVIEW_DASHARRAY
                        ),
                        "actual_stroke_dasharray": raw_dasharray,
                    },
                )
            )
        invalid_incoming_dasharrays = tuple(
            str(route.get("stroke_dasharray") or "")
            for route in incoming_routes
            if str(route.get("stroke_dasharray") or "").strip().casefold()
            not in {"", "none"}
        )
        if invalid_incoming_dasharrays:
            issues.append(
                _issue(
                    "STATION_RENDER_PORT_STYLE_MISMATCH",
                    "error",
                    "render_style",
                    "边界箭头前连接段必须使用实线。",
                    room_id=str(record.get("room_id") or "") or None,
                    evidence={
                        "port_ids": list(_as_string_tuple(record.get("port_ids"))),
                        "actual_incoming_stroke_dasharrays": list(
                            invalid_incoming_dasharrays
                        ),
                    },
                )
            )
        outgoing_points = record.get("points")
        marker_point = record.get("marker_point")
        anchor_mismatches: dict[str, object] = {}
        if not isinstance(marker_point, (list, tuple)) or len(marker_point) != 2:
            anchor_mismatches["marker_point"] = marker_point
        else:
            resolved_marker = (float(marker_point[0]), float(marker_point[1]))
            mismatched_incoming_endpoints = []
            if not incoming_routes:
                anchor_mismatches["incoming_endpoints"] = []
            for route in incoming_routes:
                route_points = route.get("points")
                if not isinstance(route_points, (list, tuple)) or not route_points:
                    mismatched_incoming_endpoints.append(None)
                    continue
                incoming_endpoint = (
                    float(route_points[-1][0]),
                    float(route_points[-1][1]),
                )
                if _distance(incoming_endpoint, resolved_marker) > 0.05:
                    mismatched_incoming_endpoints.append(incoming_endpoint)
            if mismatched_incoming_endpoints:
                anchor_mismatches["incoming_endpoints"] = (
                    mismatched_incoming_endpoints
                )
            if not isinstance(outgoing_points, (list, tuple)) or not outgoing_points:
                anchor_mismatches["outgoing_startpoint"] = None
            else:
                outgoing_startpoint = (
                    float(outgoing_points[0][0]),
                    float(outgoing_points[0][1]),
                )
                if _distance(outgoing_startpoint, resolved_marker) > 0.05:
                    anchor_mismatches["outgoing_startpoint"] = outgoing_startpoint
        if anchor_mismatches:
            issues.append(
                _issue(
                    "STATION_RENDER_PORT_ANCHOR_MISMATCH",
                    "error",
                    "render_geometry",
                    "边界箭头前实线终点、箭头端子锚点与箭头后虚线起点没有重合。",
                    room_id=str(record.get("room_id") or "") or None,
                    evidence={
                        "port_ids": list(_as_string_tuple(record.get("port_ids"))),
                        "expected_marker_point": marker_point,
                        **anchor_mismatches,
                        "tolerance": 0.05,
                    },
                )
            )
    room_frames = _as_mapping(_field(context.display_layout, "room_frames", {}))
    anchors_by_port_id = {
        str(_field(anchor, "port_id", "")): anchor
        for frame in room_frames.values()
        for anchor in _field(frame, "port_anchors", ())
        if str(_field(anchor, "port_id", ""))
    }
    for port_id in sorted(expected_port_ids & actual_port_ids):
        port = expected_ports[port_id]
        frame = rooms.get(port.room_id)
        for record in rendered_port_records[port_id]:
            is_direct_bus_port = port_id in direct_port_buses
            raw_dasharray = str(record.get("stroke_dasharray") or "")
            raw_dashoffset = str(record.get("stroke_dashoffset") or "0")
            try:
                dash_pattern = tuple(
                    float(value)
                    for value in re.split(r"[\s,]+", raw_dasharray.strip())
                    if value
                )
            except ValueError:
                dash_pattern = ()
            incoming_routes = _incoming_route_records(record)
            port_incoming_routes = tuple(
                route
                for route in incoming_routes
                if not _as_string_tuple(route.get("port_ids"))
                or port_id in _as_string_tuple(route.get("port_ids"))
            )
            reaches = _route_reaches_frame(
                (
                    port_incoming_routes[0].get("points")
                    if port_incoming_routes
                    else None
                )
                if is_direct_bus_port
                else record.get("points"),
                frame,
            )
            if reaches is False:
                issues.append(
                    _issue(
                        "STATION_RENDER_PORT_NOT_ON_FRAME",
                        "error",
                        "render_geometry",
                        "边界端口预览线路没有到达站房边框。",
                        room_id=port.room_id,
                        node_id=port_id,
                        evidence={
                            "port_id": port_id,
                            "room_bbox": frame,
                            "preview_points": record.get("points"),
                        },
                    )
                )
            anchor = anchors_by_port_id.get(port_id)
            points = record.get("points")
            inner_point = _field(anchor, "inner_point", None)
            expected_inner_x = _field(inner_point, "x", None)
            expected_inner_y = _field(inner_point, "y", None)
            frame_point = _field(anchor, "frame_point", None)
            marker_point = record.get("marker_point")
            if (
                not is_direct_bus_port
                and dash_pattern == STATION_BOUNDARY_PREVIEW_DASHARRAY
                and anchor is not None
                and isinstance(marker_point, (list, tuple))
                and len(marker_point) == 2
                and frame_point is not None
            ):
                try:
                    dashoffset = float(raw_dashoffset)
                except ValueError:
                    dashoffset = 0.0
                frame_x = float(_field(frame_point, "x", 0.0))
                frame_y = float(_field(frame_point, "y", 0.0))
                marker_x = float(marker_point[0])
                marker_y = float(marker_point[1])
                dash_period = sum(STATION_BOUNDARY_PREVIEW_DASHARRAY)
                frame_phase = (
                    abs(marker_x - frame_x)
                    + abs(marker_y - frame_y)
                    + dashoffset
                ) % dash_period
                if frame_phase >= STATION_BOUNDARY_PREVIEW_DASHARRAY[0]:
                    issues.append(
                        _issue(
                            "STATION_RENDER_PORT_STYLE_MISMATCH",
                            "error",
                            "render_style",
                            "边界端口虚线相位使站房边框交点落在空白段。",
                            room_id=port.room_id,
                            node_id=port_id,
                            evidence={
                                "port_id": port_id,
                                "frame_point": (frame_x, frame_y),
                                "stroke_dashoffset": raw_dashoffset,
                                "frame_dash_phase": frame_phase,
                                "visible_dash_length": (
                                    STATION_BOUNDARY_PREVIEW_DASHARRAY[0]
                                ),
                            },
                        )
                    )
            if (
                anchor is not None
                and not is_direct_bus_port
                and expected_inner_x is not None
                and expected_inner_y is not None
            ):
                expected_inner = (float(expected_inner_x), float(expected_inner_y))
                incoming_route_points = tuple(
                    tuple(
                        (float(point[0]), float(point[1]))
                        for point in route.get("points", ())
                    )
                    for route in port_incoming_routes
                )
                route_distances = tuple(
                    (
                        min(
                            _distance_to_segment(expected_inner, start, end)
                            for start, end in zip(route_points, route_points[1:])
                        )
                        if len(route_points) > 1
                        else _distance(expected_inner, route_points[0])
                    )
                    for route_points in incoming_route_points
                    if route_points
                )
                distance_to_incoming = (
                    min(route_distances) if route_distances else float("inf")
                )
                if distance_to_incoming > 0.75:
                    issues.append(
                        _issue(
                            "STATION_RENDER_PORT_ANCHOR_MISMATCH",
                            "error",
                            "render_geometry",
                            "边界箭头前实线没有经过布局规定的站内视觉端口。",
                            room_id=port.room_id,
                            node_id=port_id,
                            evidence={
                                "port_id": port_id,
                                "expected_inner_point": expected_inner,
                                "actual_incoming_routes": incoming_route_points,
                                "distance_to_incoming_route": distance_to_incoming,
                                "tolerance": 0.75,
                            },
                        )
                    )
            outer_point = _field(anchor, "outer_point", None)
            expected_x = _field(outer_point, "x", None)
            expected_y = _field(outer_point, "y", None)
            if (
                not is_direct_bus_port
                and anchor is not None
                and isinstance(points, (list, tuple))
                and points
                and expected_x is not None
                and expected_y is not None
            ):
                actual_outer = (
                    float(points[-1][0]),
                    float(points[-1][1]),
                )
                expected_outer = (float(expected_x), float(expected_y))
                if _distance(actual_outer, expected_outer) > 0.75:
                    issues.append(
                        _issue(
                            "STATION_RENDER_PORT_EXTENT_MISMATCH",
                            "error",
                            "render_geometry",
                            "边界端口预览线路没有终止在布局规定的受控外伸锚点。",
                            room_id=port.room_id,
                            node_id=port_id,
                            evidence={
                                "port_id": port_id,
                                "expected_outer_point": expected_outer,
                                "actual_outer_point": actual_outer,
                                "tolerance": 0.75,
                            },
                        )
                    )
    return issues


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5


def _distance_to_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    delta_x = end[0] - start[0]
    delta_y = end[1] - start[1]
    length_squared = delta_x * delta_x + delta_y * delta_y
    if length_squared <= 1e-12:
        return _distance(point, start)
    projection = (
        (point[0] - start[0]) * delta_x
        + (point[1] - start[1]) * delta_y
    ) / length_squared
    projection = min(max(projection, 0.0), 1.0)
    return _distance(
        point,
        (start[0] + projection * delta_x, start[1] + projection * delta_y),
    )


def _absolute_visual_ports(node: Mapping[str, object]) -> tuple[tuple[float, float], ...]:
    position = node.get("position")
    ports = _as_mapping(node.get("visual_ports"))
    if not isinstance(position, (list, tuple)) or len(position) != 2:
        return ()
    result = []
    for raw_point in ports.values():
        if isinstance(raw_point, (list, tuple)) and len(raw_point) >= 2:
            result.append(
                (
                    float(position[0]) + float(raw_point[0]),
                    float(position[1]) + float(raw_point[1]),
                )
            )
    return tuple(result)


def _station_endpoint_gap(
    point: tuple[float, float],
    node: Mapping[str, object],
    inventory: Mapping[str, object],
) -> float | None:
    if str(node.get("station_role") or "") == "bus-member":
        room_id = str(node.get("visual_room_id") or "")
        bus_id = str(node.get("station_bus_id") or "")
        rails_by_room = _as_mapping(inventory.get("rails_by_room"))
        rails = rails_by_room.get(room_id, ())
        if room_id and bus_id and isinstance(rails, (list, tuple)):
            matching_rails = [
                _as_mapping(rail)
                for rail in rails
                if str(_as_mapping(rail).get("bus_id") or "") == bus_id
            ]
            if matching_rails:
                return min(
                    _distance_to_segment(
                        point,
                        (float(rail["x1"]), float(rail["y1"])),
                        (float(rail["x2"]), float(rail["y2"])),
                    )
                    for rail in matching_rails
                )
    ports = _absolute_visual_ports(node)
    if not ports:
        return None
    return min(_distance(point, port) for port in ports)


def _station_device_label_issues(
    context: StationAuditContext,
    inventory: Mapping[str, object],
) -> list[dict[str, object]]:
    issues: list[dict[str, object]] = []
    svg_nodes = _as_mapping(inventory.get("nodes"))
    svg_nodes_by_raw_id = _as_mapping(inventory.get("nodes_by_raw_id"))
    rooms = _as_mapping(inventory.get("rooms"))
    display_nodes = {node.node_id: node for node in context.display_graph.nodes}
    display_edges = {edge.edge_id: edge for edge in context.display_graph.edges}
    internal_station_edge_ids = {
        edge.edge_id
        for room in context.display_graph.room_groups
        for edge in room.internal_edges
    }
    station_edge_ids = internal_station_edge_ids | {
        port.display_edge_id
        for room in context.display_graph.room_groups
        for port in room.boundary_ports
    }
    degree = Counter()
    for edge_id in station_edge_ids:
        edge = display_edges.get(edge_id)
        if edge is not None:
            degree[edge.source] += 1
            degree[edge.target] += 1

    for node_id, node in sorted(display_nodes.items()):
        if node.kind not in {"equipment", "line_end"}:
            continue
        svg_node = _as_mapping(svg_nodes.get(node_id))
        room_id = str(svg_node.get("visual_room_id") or "")
        if not room_id:
            continue
        glyph_key = str(svg_node.get("glyph_key") or "")
        expected_key = str(node.symbol_key or "")
        if glyph_key and expected_key and glyph_key != expected_key:
            issues.append(
                _issue(
                    "STATION_GLYPH_FAMILY_MISMATCH",
                    "error",
                    "glyph_semantics",
                    "站内设备使用的图元类型与模型设备类型不一致。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=node.raw_id,
                    label=node.label,
                    evidence={
                        "expected_symbol_key": expected_key,
                        "rendered_glyph_key": glyph_key,
                    },
                )
            )
        expected_grounding = expected_key == "1709"
        rendered_grounding = glyph_key == "1709"
        if glyph_key and expected_grounding != rendered_grounding:
            issues.append(
                _issue(
                    "STATION_GROUND_BRANCH_SEMANTIC_ERROR",
                    "error",
                    "glyph_semantics",
                    "接地刀闸符号与独立1709设备语义不一致。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=node.raw_id,
                    label=node.label,
                    evidence={
                        "model_is_ground_disconnector": expected_grounding,
                        "rendered_as_ground_disconnector": rendered_grounding,
                        "grounding_is_independent_device": True,
                    },
                )
            )
        port_count = len(_as_mapping(svg_node.get("visual_ports")))
        incident_count = int(degree.get(node_id, 0))
        if expected_key != "1710" and port_count and incident_count > port_count:
            issues.append(
                _issue(
                    "STATION_DEVICE_PORT_COUNT_MISMATCH",
                    "error",
                    "glyph_semantics",
                    "设备的站内连接数超过图元可视连接端口数。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=node.raw_id,
                    label=node.label,
                    evidence={
                        "incident_station_edge_count": incident_count,
                        "visual_port_count": port_count,
                    },
                )
            )
        model_operating_state = str(node.attributes.get("operating_state") or "")
        rendered_operating_state = str(svg_node.get("operating_state") or "")
        operating_state = model_operating_state or rendered_operating_state
        state_assumed = bool(
            node.attributes.get("state_assumed") or svg_node.get("state_assumed")
        )
        terminal_continuity = str(svg_node.get("terminal_continuity") or "")
        if (
            glyph_key in _STATEFUL_CONTACT_SWITCH_GLYPH_KEYS
            and operating_state == "closed"
            and terminal_continuity != "connected"
        ):
            issues.append(
                _issue(
                    "STATION_CLOSED_SWITCH_GLYPH_DISCONTINUITY",
                    "warning" if state_assumed else "error",
                    "glyph_semantics",
                    "开关运行状态为合位，但所选标准图元仍显示分位触点，造成图元内部视觉中断。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=node.raw_id,
                    label=node.label,
                    evidence={
                        "model_symbol_key": expected_key,
                        "rendered_glyph_key": glyph_key,
                        "operating_state": operating_state,
                        "model_operating_state": model_operating_state,
                        "rendered_operating_state": rendered_operating_state,
                        "state_assumed": state_assumed,
                        "rendered_glyph_variant": svg_node.get("glyph_variant"),
                        "rendered_symbol_id": svg_node.get("rendered_symbol_id"),
                        "terminal_continuity": terminal_continuity or "unrecorded",
                        "expected_terminal_continuity": "connected",
                        "gap_scope": "inside_switch_glyph",
                        "external_edge_endpoints_checked_separately": True,
                    },
                    confirmation_status="candidate" if state_assumed else "confirmed",
                )
            )

    edges_by_id = _as_mapping(inventory.get("edges_by_id"))
    for edge_id in sorted(
        set(context.rendered_edge_ids)
        & set(edges_by_id)
        & internal_station_edge_ids
    ):
        edge = display_edges.get(edge_id)
        records = edges_by_id.get(edge_id, ())
        if edge is None or not isinstance(records, (list, tuple)) or not records:
            continue
        route = _as_mapping(records[0]).get("points")
        if not isinstance(route, (list, tuple)) or len(route) < 2:
            continue
        source_node = _as_mapping(svg_nodes.get(edge.source))
        target_node = _as_mapping(svg_nodes.get(edge.target))
        first = (float(route[0][0]), float(route[0][1]))
        last = (float(route[-1][0]), float(route[-1][1]))
        forward_gaps = (
            _station_endpoint_gap(first, source_node, inventory),
            _station_endpoint_gap(last, target_node, inventory),
        )
        reverse_gaps = (
            _station_endpoint_gap(last, source_node, inventory),
            _station_endpoint_gap(first, target_node, inventory),
        )
        if any(gap is None for gap in (*forward_gaps, *reverse_gaps)):
            continue
        forward = max(float(gap) for gap in forward_gaps)
        reverse = max(float(gap) for gap in reverse_gaps)
        gap = min(forward, reverse)
        if gap > 1.5:
            issues.append(
                _issue(
                    "STATION_EDGE_ENDPOINT_GAP",
                    "error",
                    "render_geometry",
                    "显示线路端点没有接触设备图元的可视端口。",
                    node_id=edge_id,
                    evidence={"display_edge_id": edge_id, "max_endpoint_gap": gap},
                )
            )

    equipment_svg_nodes = [
        (node_id, node, _as_mapping(svg_nodes.get(node_id)))
        for node_id, node in display_nodes.items()
        if node.kind in {"equipment", "line_end"}
        and _as_mapping(svg_nodes.get(node_id)).get("visual_room_id")
    ]
    for label_record in inventory.get("labels", ()):
        label = _as_mapping(label_record)
        bbox = label.get("bbox")
        raw_id = str(label.get("raw_id") or "")
        matches = svg_nodes_by_raw_id.get(raw_id, ())
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        if not isinstance(matches, (list, tuple)) or len(matches) != 1:
            continue
        owner_svg = _as_mapping(matches[0])
        owner_id = str(owner_svg.get("node_id") or "")
        owner_position = owner_svg.get("position")
        room_id = str(owner_svg.get("visual_room_id") or "")
        if not isinstance(owner_position, (list, tuple)) or len(owner_position) != 2 or not room_id:
            continue
        center = ((float(bbox[0]) + float(bbox[2])) / 2, (float(bbox[1]) + float(bbox[3])) / 2)
        owner_point = (float(owner_position[0]), float(owner_position[1]))
        owner_distance = _distance(center, owner_point)
        competitors = []
        for other_id, _other_node, other_svg in equipment_svg_nodes:
            position = other_svg.get("position")
            if other_id == owner_id or str(other_svg.get("visual_room_id") or "") != room_id:
                continue
            if isinstance(position, (list, tuple)) and len(position) == 2:
                competitors.append(
                    (other_id, _distance(center, (float(position[0]), float(position[1]))))
                )
        if competitors:
            nearest_id, nearest_distance = min(competitors, key=lambda item: (item[1], item[0]))
            if nearest_distance + 1.0 < owner_distance:
                issues.append(
                    _issue(
                        "STATION_LABEL_OWNER_AMBIGUOUS",
                        "warning",
                        "label",
                        "标签在视觉上更接近同站房内的另一设备。",
                        room_id=room_id,
                        node_id=owner_id or None,
                        raw_id=raw_id or None,
                        label=str(label.get("label") or "") or None,
                        evidence={
                            "owner_distance": owner_distance,
                            "nearest_other_node_id": nearest_id,
                            "nearest_other_distance": nearest_distance,
                            "bbox": bbox,
                        },
                    )
                )
        room_box = rooms.get(room_id)
        if isinstance(room_box, (list, tuple)) and len(room_box) == 4:
            room_span = min(
                float(room_box[2]) - float(room_box[0]),
                float(room_box[3]) - float(room_box[1]),
            )
            detach_limit = max(24.0, room_span * 0.35)
            if owner_distance > detach_limit:
                issues.append(
                    _issue(
                        "STATION_LABEL_DETACHED",
                        "warning",
                        "label",
                        "标签与所属设备距离过大，且没有可审计引线。",
                        room_id=room_id,
                        node_id=owner_id or None,
                        raw_id=raw_id or None,
                        label=str(label.get("label") or "") or None,
                        evidence={
                            "owner_distance": owner_distance,
                            "detach_limit": detach_limit,
                            "leader_present": False,
                            "bbox": bbox,
                        },
                    )
                )
    return issues


def _outside_box(
    bbox: object,
    container: object,
    *,
    tolerance: float = 0.5,
) -> bool | None:
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return None
    if not isinstance(container, (tuple, list)) or len(container) != 4:
        return None
    left, top, right, bottom = (float(value) for value in bbox)
    room_left, room_top, room_right, room_bottom = (
        float(value) for value in container
    )
    return bool(
        left < room_left - tolerance
        or top < room_top - tolerance
        or right > room_right + tolerance
        or bottom > room_bottom + tolerance
    )


def _root_subject_key(item: Mapping[str, object]) -> str:
    """Return the smallest stable subject that still denotes one root defect.

    A root is not the same thing as a rule/room bucket.  Bay, edge, port and
    device failures remain independent, while the individual objects missing
    from one reference station are symptoms of one station-membership gap.
    """

    root_rule_id = str(item.get("root_rule_id") or "")
    if root_rule_id == "REFERENCE_STATION_LOCAL_MEMBERSHIP_GAP":
        return "station-membership"
    if root_rule_id in {
        "STATION_LOCAL_PLAN_MEMBERSHIP_GAP",
        "STATION_INTERNAL_MEMBER_RENDER_GAP",
        "STATION_ROOM_HIERARCHY_COVERAGE_GAP",
    }:
        return "room-inventory"
    evidence = _as_mapping(item.get("evidence"))
    for key in ("bay_id", "display_edge_id", "port_id"):
        value = evidence.get(key)
        if value:
            return f"{key}:{value}"
    node_id = str(item.get("node_id") or "")
    if node_id:
        return f"node:{node_id}"
    raw_id = str(item.get("raw_id") or "")
    if raw_id:
        return f"raw:{raw_id}"
    # Aggregate manifest/coverage checks intentionally stay one root per room.
    return "room-aggregate"


def _evidence_identifiers(
    members: Iterable[Mapping[str, object]],
    *,
    singular_key: str,
    plural_keys: tuple[str, ...],
) -> list[str]:
    values: set[str] = set()
    for item in members:
        evidence = _as_mapping(item.get("evidence"))
        singular = evidence.get(singular_key)
        if singular:
            values.add(str(singular))
        for key in plural_keys:
            raw_values = evidence.get(key, ())
            if isinstance(raw_values, (list, tuple, set, frozenset)):
                values.update(str(value) for value in raw_values if value)
    return sorted(values)


def _root_cause_groups(
    issues: Iterable[Mapping[str, object]],
) -> tuple[tuple[dict[str, object], ...], Mapping[tuple[str, str, str], str]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for item in issues:
        key = (
            str(item.get("root_rule_id", "")),
            str(item.get("room_id") or "UNSCOPED"),
            _root_subject_key(item),
        )
        grouped[key].append(item)

    roots: list[dict[str, object]] = []
    id_by_key: dict[tuple[str, str, str], str] = {}
    severity_rank = {"error": 0, "warning": 1, "info": 2}
    for index, (key, members) in enumerate(
        sorted(
            grouped.items(),
            key=lambda pair: (
                min(str(item.get("priority", "P9")) for item in pair[1]),
                min(
                    severity_rank.get(str(item.get("severity", "")), 9)
                    for item in pair[1]
                ),
                pair[0],
            ),
        ),
        start=1,
    ):
        root_rule_id, room_key, subject_key = key
        root_id = f"STATION-ROOT-{index:06d}"
        id_by_key[key] = root_id
        severities = Counter(str(item.get("severity", "")) for item in members)
        rule_counts = Counter(str(item.get("rule_id", "")) for item in members)
        node_ids = sorted(
            {str(item.get("node_id")) for item in members if item.get("node_id")}
        )
        raw_ids = sorted(
            {str(item.get("raw_id")) for item in members if item.get("raw_id")}
        )
        issue_ids = sorted(
            str(item.get("issue_id")) for item in members if item.get("issue_id")
        )
        edge_ids = _evidence_identifiers(
            members,
            singular_key="display_edge_id",
            plural_keys=("missing_edge_ids", "extra_edge_ids", "duplicate_edge_ids"),
        )
        port_ids = _evidence_identifiers(
            members,
            singular_key="port_id",
            plural_keys=(
                "missing_port_ids",
                "extra_port_ids",
                "duplicate_port_ids",
                "wrong_room_port_ids",
            ),
        )
        outside_count = sum(
            _as_mapping(item.get("evidence")).get("outside_room_frame") is True
            for item in members
        )
        roots.append(
            {
                "root_cause_id": root_id,
                "root_rule_id": root_rule_id,
                "root_subject_key": subject_key,
                "priority": min(str(item.get("priority", "P9")) for item in members),
                "stage": min(str(item.get("stage", "")) for item in members),
                "severity": min(
                    severities,
                    key=lambda value: severity_rank.get(value, 9),
                ),
                "room_id": None if room_key == "UNSCOPED" else room_key,
                "message": _ROOT_MESSAGES.get(
                    root_rule_id, "站房内部同一阶段出现一组相关审计问题。"
                ),
                "affected_node_count": len(node_ids),
                "affected_node_ids": node_ids,
                "affected_raw_ids": raw_ids,
                "affected_display_edge_ids": edge_ids,
                "affected_boundary_port_ids": port_ids,
                "outside_room_frame_count": outside_count,
                "derived_issue_count": len(members),
                "derived_issue_ids": issue_ids,
                "derived_rule_counts": dict(sorted(rule_counts.items())),
                "severity_counts": dict(sorted(severities.items())),
                "evidence_levels": sorted(
                    {str(item.get("evidence_level", "")) for item in members}
                ),
                "confirmation_statuses": sorted(
                    {str(item.get("confirmation_status", "")) for item in members}
                ),
                "blocking_scopes": sorted(
                    {str(item.get("blocking_scope", "")) for item in members}
                ),
            }
        )
    return tuple(roots), id_by_key


def _reference_membership_evidence(
    issue: Mapping[str, object],
    reference: ReferenceSvgInventory,
) -> Mapping[str, object]:
    """Return passive source-SVG evidence for one model/generated issue."""

    rule_id = str(issue.get("rule_id") or "")
    raw_id = str(issue.get("raw_id") or "")
    if rule_id not in _REFERENCE_MEMBERSHIP_RULES or not raw_id:
        return {}
    occurrences = reference.occurrences(raw_id)
    room_status, room_ids = reference.containment(raw_id)
    issue_room_id = str(issue.get("room_id") or "")
    if rule_id == "ROOMLESS_SWITCHLIKE_CANDIDATE":
        if not occurrences:
            candidate_status = "none"
            object_status = "none"
        elif len(occurrences) != 1 or room_status == "ambiguous":
            candidate_status = "ambiguous"
            object_status = "duplicate" if len(occurrences) != 1 else "unique"
        elif room_status == "unique":
            candidate_status = "unique"
            object_status = "unique"
        else:
            candidate_status = "outside"
            object_status = "unique"
        return {
            "reference_scope": "audit_only",
            "reference_source_name": reference.source_name,
            "reference_object_status": object_status,
            "reference_occurrence_count": len(occurrences),
            "reference_station_status": candidate_status,
            "reference_station_ids": list(room_ids),
            "reference_evidence_state": "unresolved_candidate",
        }
    if not occurrences:
        evidence_state = "reference_unmappable"
        object_status = "none"
    elif len(occurrences) != 1:
        evidence_state = "reference_ambiguous"
        object_status = "duplicate"
    elif room_status == "unique" and issue_room_id in room_ids:
        evidence_state = (
            "svg_corroborated_room_only"
            if rule_id == "STATION_MEMBER_UNASSIGNED_TO_BAY"
            else "svg_corroborated"
        )
        object_status = "unique"
    elif room_status == "unique":
        evidence_state = "svg_model_conflict"
        object_status = "unique"
    elif room_status == "ambiguous":
        evidence_state = "reference_ambiguous"
        object_status = "unique"
    else:
        evidence_state = "svg_outside_station"
        object_status = "unique"
    return {
        "reference_scope": "audit_only",
        "reference_source_name": reference.source_name,
        "reference_object_status": object_status,
        "reference_occurrence_count": len(occurrences),
        "reference_room_status": room_status,
        "reference_room_ids": list(room_ids),
        "reference_issue_room_id": issue_room_id or None,
        "reference_evidence_state": evidence_state,
        "reference_can_resolve_bay": False,
    }


def _canonical_glyph_family(value: object) -> str | None:
    text = str(value or "").lstrip("#").split("_", 1)[0].strip()
    if not text:
        return None
    aliases = {
        "breaker": "Breaker",
        "loadbreakswitch": "LoadBreakSwitch",
        "disconnector": "Disconnector",
        "grounddisconnector": "GroundDisconnector",
        "powertransformer": "PowerTransformer",
        "currenttransformer": "CurrentTransformer",
        "potentialtransformer": "PotentialTransformer",
        "fuse": "Fuse",
        "surgearrester": "SurgeArrester",
        "energyconsumer": "EnergyConsumer",
        "compositeswitch": "CompositeSwitch",
    }
    return aliases.get(text.casefold(), text)


def _reference_visual_issues(
    reference: ReferenceSvgInventory,
    svg_nodes_by_raw_id: Mapping[str, list[dict[str, object]]],
    node_by_id: Mapping[str, Mapping[str, object]],
) -> tuple[list[dict[str, object]], Mapping[str, int]]:
    issues: list[dict[str, object]] = []
    compared = 0
    skipped_ambiguous = 0
    for raw_id, generated_matches in sorted(svg_nodes_by_raw_id.items()):
        station_matches = tuple(
            item for item in generated_matches if item.get("visual_room_id")
        )
        if not station_matches:
            continue
        reference_matches = reference.occurrences(raw_id)
        if len(station_matches) != 1 or len(reference_matches) != 1:
            if reference_matches:
                skipped_ambiguous += 1
            continue
        generated = station_matches[0]
        observed = reference_matches[0]
        compared += 1
        node_id = str(generated.get("node_id") or "")
        node = node_by_id.get(node_id, {})
        common = {
            "room_id": str(generated.get("visual_room_id") or "") or None,
            "node_id": node_id or None,
            "raw_id": raw_id,
            "label": str(node.get("label") or observed.object_name or "") or None,
        }
        reference_family = _canonical_glyph_family(observed.glyph_family)
        generated_family = _canonical_glyph_family(
            SVG_FAMILY_BY_KEY.get(str(generated.get("glyph_key") or ""))
        )
        if (
            reference_family is not None
            and generated_family is not None
            and reference_family != generated_family
        ):
            issues.append(
                _issue(
                    "REFERENCE_GLYPH_FAMILY_DIFFERENCE",
                    "warning",
                    "reference_style",
                    "生成图元族与同一对象在参考 SVG 中实际使用的图元族不同。",
                    **common,
                    evidence={
                        "reference_scope": "audit_only",
                        "reference_source_name": reference.source_name,
                        "comparison_basis": "exact_unique_object_id",
                        "reference_glyph_family": reference_family,
                        "reference_use_hrefs": list(observed.use_hrefs),
                        "reference_layer_id": observed.layer_id,
                        "generated_glyph_key": generated.get("glyph_key"),
                        "generated_glyph_family": generated_family,
                    },
                )
            )

        reference_axis = observed.orientation
        generated_axis = str(generated.get("terminal_axis") or "")
        if (
            reference_axis in {"horizontal", "vertical"}
            and generated_axis in {"horizontal", "vertical"}
            and reference_axis != generated_axis
        ):
            issues.append(
                _issue(
                    "REFERENCE_TERMINAL_AXIS_DIFFERENCE",
                    "warning",
                    "reference_style",
                    "生成端子轴向与参考 SVG 的对象朝向不同。",
                    **common,
                    evidence={
                        "reference_scope": "audit_only",
                        "reference_source_name": reference.source_name,
                        "comparison_basis": "exact_unique_object_id",
                        "reference_terminal_axis": reference_axis,
                        "reference_transform_texts": list(observed.transform_texts),
                        "generated_terminal_axis": generated_axis,
                    },
                )
            )

        reference_grounded = (
            reference_family == "GroundDisconnector"
            or observed.layer_id == "GroundDisconnector_Layer"
        )
        generated_grounded = generated_family == "GroundDisconnector"
        grounding_comparable = reference_family is not None and generated_family is not None
        if grounding_comparable and reference_grounded != generated_grounded:
            issues.append(
                _issue(
                    "REFERENCE_GROUNDING_SYMBOL_DIFFERENCE",
                    "warning",
                    "reference_style",
                    "生成接地符号状态与参考 SVG 的实际图元/图层证据不同。",
                    **common,
                    evidence={
                        "reference_scope": "audit_only",
                        "reference_source_name": reference.source_name,
                        "comparison_basis": "exact_unique_object_id_glyph_and_layer",
                        "reference_grounded": reference_grounded,
                        "reference_glyph_family": reference_family,
                        "reference_layer_id": observed.layer_id,
                        "generated_grounded": generated_grounded,
                        "generated_glyph_family": generated_family,
                        "psr_type_not_used_as_grounding_authority": True,
                    },
                )
            )
    return issues, {
        "compared_object_count": compared,
        "skipped_ambiguous_object_count": skipped_ambiguous,
    }


_STRUCTURAL_GLYPH_FAMILIES = frozenset(
    {
        "Breaker",
        "LoadBreakSwitch",
        "Disconnector",
        "GroundDisconnector",
        "PowerTransformer",
        "CurrentTransformer",
        "PotentialTransformer",
        "Fuse",
        "SurgeArrester",
        "CompositeSwitch",
    }
)
_TRANSFORMER_FAMILIES = frozenset(
    {"PowerTransformer", "CurrentTransformer", "PotentialTransformer"}
)


def _reference_object_membership_issues(
    context: StationAuditContext,
    reference: ReferenceSvgInventory,
    svg_nodes_by_raw_id: Mapping[str, list[dict[str, object]]],
) -> tuple[list[dict[str, object]], Mapping[str, object]]:
    """Join exact reference ObjectIDs to model/render evidence after rendering."""

    if isinstance(context.spec, DiagramSpec):
        spec_nodes = tuple(context.spec.nodes)
        spec_edges = tuple(context.spec.edges)
    else:
        spec_nodes = tuple(context.spec.get("nodes", ()))
        spec_edges = tuple(context.spec.get("edges", ()))
    spec_by_raw_id: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for raw_node in spec_nodes:
        node = _node_mapping(raw_node)
        raw_id = str(node.get("raw_id") or "")
        if raw_id:
            spec_by_raw_id[raw_id].append(node)
    incident_spec_nodes: set[str] = set()
    for raw_edge in spec_edges:
        edge = _edge_mapping(raw_edge)
        if bool(edge.get("physical", False)):
            incident_spec_nodes.update(
                (str(edge.get("source") or ""), str(edge.get("target") or ""))
            )
    display_by_raw_id: dict[str, list[DiagramNode]] = defaultdict(list)
    for node in context.display_graph.nodes:
        display_by_raw_id[node.raw_id].append(node)
    room_resolution = resolve_room_memberships(
        context.display_graph.nodes, context.display_graph.edges
    )
    display_incident_nodes = {
        endpoint
        for edge in context.display_graph.edges
        for endpoint in (edge.source, edge.target)
    }

    issues: list[dict[str, object]] = []
    correction_candidates: list[dict[str, object]] = []
    per_room: dict[str, dict[str, object]] = {}
    visited_ids: set[str] = set()
    for observed in sorted(reference.objects, key=lambda item: (item.object_id, item.group_id or "")):
        raw_id = observed.object_id
        family = _canonical_glyph_family(observed.glyph_family)
        if raw_id in visited_ids or family not in _STRUCTURAL_GLYPH_FAMILIES:
            continue
        visited_ids.add(raw_id)
        occurrences = reference.occurrences(raw_id)
        rooms = tuple(
            sorted(
                {
                    room_id
                    for occurrence in occurrences
                    for room_id in occurrence.containing_room_ids
                }
            )
        )
        if len(occurrences) != 1 or len(rooms) != 1 or observed.containment_status != "unique":
            if occurrences and rooms:
                issues.append(
                    _issue(
                        "REFERENCE_OBJECT_NOT_UNIQUE",
                        "info",
                        "reference_membership",
                        "参考SVG对象ID或站房包含关系不唯一，不能形成对象级成员结论。",
                        raw_id=raw_id,
                        label=observed.object_name,
                        evidence_level="E1",
                        confirmation_status="reference_ambiguous",
                        blocking_scope="none",
                        evidence={
                            "reference_scope": "audit_only",
                            "reference_occurrence_count": len(occurrences),
                            "reference_room_ids": list(rooms),
                            "reference_source_name": reference.source_name,
                        },
                    )
                )
            continue
        room_id = rooms[0]
        room_stats = per_room.setdefault(
            room_id,
            {
                "reference_unique_device_ids": [],
                "generated_local_device_ids": [],
                "gap_object_ids": [],
                "terminal_backed_gap_object_ids": [],
                "terminalless_gap_object_ids": [],
                "model_supported_gap_object_ids": [],
                "model_conflict_object_ids": [],
                "model_unresolved_with_topology_object_ids": [],
                "model_unresolved_without_topology_object_ids": [],
                "gap_family_counts": Counter(),
            },
        )
        room_stats["reference_unique_device_ids"].append(raw_id)  # type: ignore[union-attr]
        generated = tuple(svg_nodes_by_raw_id.get(raw_id, ()))
        generated_rooms = sorted(
            {str(item.get("visual_room_id") or "") for item in generated}
        )
        if room_id in generated_rooms:
            room_stats["generated_local_device_ids"].append(raw_id)  # type: ignore[union-attr]
            continue
        model_matches = spec_by_raw_id.get(raw_id, ())
        if len(model_matches) != 1:
            issues.append(
                _issue(
                    "REFERENCE_STATION_OBJECT_SQL_NODE_MISSING",
                    "info",
                    "reference_membership",
                    "参考SVG站房对象无法唯一映射到DiagramSpec节点。",
                    room_id=room_id,
                    raw_id=raw_id,
                    label=observed.object_name,
                    evidence_level="E2",
                    confirmation_status="reference_only",
                    blocking_scope="none",
                    evidence={
                        "reference_scope": "audit_only",
                        "model_match_count": len(model_matches),
                        "reference_glyph_family": family,
                        "reference_source_name": reference.source_name,
                    },
                )
            )
            continue
        model_node = model_matches[0]
        node_id = str(model_node.get("node_id") or "")
        display_nodes = display_by_raw_id.get(raw_id, ())
        topology_present = bool(
            node_id in incident_spec_nodes
            or any(node.node_id in display_incident_nodes for node in display_nodes)
        )
        model_attributes = _as_mapping(model_node.get("attributes"))
        raw_sql_room_id = model_attributes.get("room_id")
        sql_room_id = (
            str(raw_sql_room_id)
            if raw_sql_room_id not in (None, "")
            else None
        )
        resolved_room_ids = tuple(
            sorted(
                {
                    room_resolution.room_by_node[node.node_id]
                    for node in display_nodes
                    if node.node_id in room_resolution.room_by_node
                    and room_resolution.evidence_by_node[node.node_id].source
                    != "boundary_context"
                }
            )
        )
        resolved_room_id = resolved_room_ids[0] if len(resolved_room_ids) == 1 else None
        resolution_sources = tuple(
            sorted(
                {
                    room_resolution.evidence_by_node[node.node_id].source
                    for node in display_nodes
                    if node.node_id in room_resolution.evidence_by_node
                }
            )
        )
        resolution_reason_codes = tuple(
            sorted(
                {
                    room_resolution.evidence_by_node[node.node_id].reason_code
                    for node in display_nodes
                    if node.node_id in room_resolution.evidence_by_node
                }
            )
        )
        model_room_ids = tuple(
            sorted(
                {
                    value
                    for value in (sql_room_id, *resolved_room_ids)
                    if value is not None
                }
            )
        )
        model_supports_reference_room = room_id in model_room_ids
        model_room_conflict = bool(model_room_ids) and not model_supports_reference_room
        room_stats["gap_object_ids"].append(raw_id)  # type: ignore[union-attr]
        room_stats["gap_family_counts"][family] += 1  # type: ignore[index]
        legacy_target_list = (
            "terminal_backed_gap_object_ids"
            if topology_present
            else "terminalless_gap_object_ids"
        )
        room_stats[legacy_target_list].append(raw_id)  # type: ignore[union-attr]
        if model_supports_reference_room:
            rule_id = "REFERENCE_STATION_MEMBER_RENDERED_OUTSIDE"
            message = "模型站房归属与参考对象一致，但最终生成结果将该成员留在站房外。"
            evidence_level = "E4"
            confirmation_status = "reference_corroborated"
            repairability = "render_only"
            disposition = "generated_code_defect"
            room_stats["model_supported_gap_object_ids"].append(raw_id)  # type: ignore[union-attr]
        elif model_room_conflict:
            rule_id = "REFERENCE_STATION_MEMBER_ROOM_CONFLICT"
            message = "模型站房归属与参考SVG中的唯一站房包含关系冲突，不能自动选择任一侧。"
            evidence_level = "E3"
            confirmation_status = "svg_model_conflict"
            repairability = "input_conflict"
            disposition = "input_conflict"
            room_stats["model_conflict_object_ids"].append(raw_id)  # type: ignore[union-attr]
        elif topology_present:
            rule_id = "REFERENCE_STATION_MEMBER_ROOM_UNRESOLVED"
            message = "模型存在拓扑关联，但没有支持该参考站房的房间归属；端子或显示边不能替代站房归属证据。"
            evidence_level = "E3"
            confirmation_status = "svg_only_candidate"
            repairability = "insufficient_evidence"
            disposition = "blocked_missing_model_room_ownership"
            room_stats["model_unresolved_with_topology_object_ids"].append(raw_id)  # type: ignore[union-attr]
        else:
            rule_id = "REFERENCE_STATION_TERMINALLESS_MEMBER_CANDIDATE"
            message = "参考SVG中存在该设备，但当前模型投影未观察到房间归属或拓扑链，需核实上游端子与站房字段。"
            evidence_level = "E3"
            confirmation_status = "svg_only_candidate"
            repairability = "insufficient_evidence"
            disposition = "blocked_missing_room_and_topology_evidence"
            room_stats["model_unresolved_without_topology_object_ids"].append(raw_id)  # type: ignore[union-attr]
        issues.append(
            _issue(
                rule_id,
                "warning",
                "reference_membership",
                message,
                room_id=room_id,
                node_id=node_id or None,
                raw_id=raw_id,
                label=str(model_node.get("label") or observed.object_name or "") or None,
                evidence_level=evidence_level,
                confirmation_status=confirmation_status,
                blocking_scope="reference_conformance",
                evidence={
                    "reference_scope": "audit_only",
                    "reference_source_name": reference.source_name,
                    "reference_room_id": room_id,
                    "reference_glyph_family": family,
                    "generated_visual_room_ids": generated_rooms,
                    "render_state": "outside" if generated else "missing",
                    "sql_room_id": sql_room_id,
                    "resolved_model_room_id": resolved_room_id,
                    "resolved_model_room_ids": list(resolved_room_ids),
                    "room_resolution_sources": list(resolution_sources),
                    "room_resolution_reason_codes": list(resolution_reason_codes),
                    "model_station_ownership_status": (
                        "confirmed"
                        if model_supports_reference_room
                        else "conflict" if model_room_conflict else "missing"
                    ),
                    "terminal_or_display_edge_evidence": topology_present,
                    "topology_evidence_scope": (
                        "presence_only_not_station_ownership"
                    ),
                    "display_graph_node_ids": [node.node_id for node in display_nodes],
                    "repairability": repairability,
                    "correction_disposition": disposition,
                    "reference_does_not_define_electrical_edges": True,
                    "never_feedback_generation": True,
                },
            )
        )
        if not model_supports_reference_room:
            correction_candidates.append(
                {
                    "candidate_id": (
                        f"station-membership:{context.display_graph.source_diagram_id}:"
                        f"{raw_id}:{room_id}"
                    ),
                    "raw_id": raw_id,
                    "node_id": node_id or None,
                    "reference_room_id": room_id,
                    "model_sql_room_id": sql_room_id,
                    "resolved_model_room_ids": list(resolved_room_ids),
                    "reference_source_name": reference.source_name,
                    "evidence_state": confirmation_status,
                    "repairability": repairability,
                    "disposition": disposition,
                    "reason_codes": sorted(
                        {
                            *resolution_reason_codes,
                            "MODEL_ROOM_OWNERSHIP_MISSING",
                            (
                                "TERMINAL_SUPPORT_IS_NOT_STATION_SUPPORT"
                                if topology_present
                                else "MODEL_TOPOLOGY_NOT_OBSERVED"
                            ),
                        }
                    ),
                    "candidate_values": (
                        {"DSUBSTATION_ID": [room_id]}
                        if not model_room_conflict
                        else {}
                    ),
                    "upstream_action": (
                        "resolve_model_reference_conflict"
                        if model_room_conflict
                        else (
                            "model_room_update_candidate"
                            if topology_present
                            else "verify_terminal_and_room_source_data"
                        )
                    ),
                    "materialization": "audit_only_no_model_mutation",
                    "never_feedback_generation": True,
                }
            )

    normalized_stats: dict[str, object] = {}
    for room_id, raw_stats in sorted(per_room.items()):
        stats = dict(raw_stats)
        for key in (
            "reference_unique_device_ids",
            "generated_local_device_ids",
            "gap_object_ids",
            "terminal_backed_gap_object_ids",
            "terminalless_gap_object_ids",
            "model_supported_gap_object_ids",
            "model_conflict_object_ids",
            "model_unresolved_with_topology_object_ids",
            "model_unresolved_without_topology_object_ids",
        ):
            stats[key] = sorted(stats[key])
        stats["reference_unique_device_count"] = len(stats["reference_unique_device_ids"])
        stats["generated_local_device_count"] = len(stats["generated_local_device_ids"])
        stats["gap_count"] = len(stats["gap_object_ids"])
        stats["terminal_backed_gap_count"] = len(stats["terminal_backed_gap_object_ids"])
        stats["terminalless_gap_count"] = len(stats["terminalless_gap_object_ids"])
        stats["model_supported_gap_count"] = len(stats["model_supported_gap_object_ids"])
        stats["model_conflict_count"] = len(stats["model_conflict_object_ids"])
        stats["model_unresolved_with_topology_count"] = len(
            stats["model_unresolved_with_topology_object_ids"]
        )
        stats["model_unresolved_without_topology_count"] = len(
            stats["model_unresolved_without_topology_object_ids"]
        )
        stats["gap_family_counts"] = dict(sorted(stats["gap_family_counts"].items()))
        normalized_stats[room_id] = stats
    return issues, {
        "comparison_basis": "exact_unique_object_id_and_unique_reference_room",
        "semantic_boundary": "audit_only_never_generation_input",
        "rooms": normalized_stats,
        "correction_candidates": sorted(
            correction_candidates,
            key=lambda item: (
                str(item["reference_room_id"]),
                str(item["raw_id"]),
            ),
        ),
    }


def _reference_station_structure_issues(
    reference: ReferenceSvgInventory,
    svg_nodes: Mapping[str, Mapping[str, object]],
    rails_by_room: Mapping[str, list[dict[str, object]]],
) -> tuple[list[dict[str, object]], Mapping[str, int]]:
    reference_families: dict[str, Counter[str]] = defaultdict(Counter)
    reference_busbars: Counter[str] = Counter()
    for observed in reference.objects:
        if (
            observed.containment_status != "unique"
            or len(observed.containing_room_ids) != 1
            or len(reference.occurrences(observed.object_id)) != 1
        ):
            continue
        room_id = observed.containing_room_ids[0]
        family = _canonical_glyph_family(observed.glyph_family)
        if family == "BusbarSection" or observed.layer_id == "BusbarSection_Layer":
            reference_busbars[room_id] += 1
        elif family in _STRUCTURAL_GLYPH_FAMILIES:
            reference_families[room_id][family] += 1

    generated_families: dict[str, Counter[str]] = defaultdict(Counter)
    for generated in svg_nodes.values():
        room_id = str(generated.get("visual_room_id") or "")
        family = _canonical_glyph_family(
            SVG_FAMILY_BY_KEY.get(str(generated.get("glyph_key") or ""))
        )
        if room_id and family in _STRUCTURAL_GLYPH_FAMILIES:
            generated_families[room_id][family] += 1

    reference_room_ids = set(reference.rooms)
    generated_room_ids = set(rails_by_room) | set(generated_families)
    compared_room_ids = sorted(reference_room_ids & generated_room_ids)
    issues: list[dict[str, object]] = []
    for room_id in compared_room_ids:
        ref_counts = reference_families.get(room_id, Counter())
        gen_counts = generated_families.get(room_id, Counter())
        ref_bus_count = int(reference_busbars.get(room_id, 0))
        gen_bus_count = len(rails_by_room.get(room_id, ()))
        ref_grounded = int(ref_counts.get("GroundDisconnector", 0))
        gen_grounded = int(gen_counts.get("GroundDisconnector", 0))
        ref_transformers = sum(ref_counts.get(key, 0) for key in _TRANSFORMER_FAMILIES)
        gen_transformers = sum(gen_counts.get(key, 0) for key in _TRANSFORMER_FAMILIES)
        differences: dict[str, object] = {}
        if dict(sorted(ref_counts.items())) != dict(sorted(gen_counts.items())):
            differences["device_family_counts"] = {
                "reference": dict(sorted(ref_counts.items())),
                "generated": dict(sorted(gen_counts.items())),
            }
        if ref_bus_count != gen_bus_count:
            differences["busbar_count"] = {
                "reference": ref_bus_count,
                "generated": gen_bus_count,
            }
        if ref_grounded != gen_grounded:
            differences["grounded_switch_count"] = {
                "reference": ref_grounded,
                "generated": gen_grounded,
            }
        if ref_transformers != gen_transformers:
            differences["transformer_count"] = {
                "reference": ref_transformers,
                "generated": gen_transformers,
            }
        if differences:
            issues.append(
                _issue(
                    "REFERENCE_STATION_STRUCTURE_SIGNATURE_DIFFERENCE",
                    "warning",
                    "reference_structure",
                    "生成站房的局部结构签名与参考 SVG 观察值不同。",
                    room_id=room_id,
                    evidence={
                        "reference_scope": "audit_only",
                        "reference_source_name": reference.source_name,
                        "comparison_basis": "exact_room_id_and_unique_object_ids",
                        "differences": differences,
                        "reference_mapped_device_count": sum(ref_counts.values()),
                        "generated_mapped_device_count": sum(gen_counts.values()),
                        "generated_bay_count": sum(
                            int(item.get("bay_count") or 0)
                            for item in rails_by_room.get(room_id, ())
                        ),
                        "reference_does_not_define_bay_membership": True,
                    },
                )
            )
    return issues, {
        "compared_room_count": len(compared_room_ids),
        "difference_room_count": len(issues),
        "reference_only_room_count": len(reference_room_ids - generated_room_ids),
        "generated_only_room_count": len(generated_room_ids - reference_room_ids),
    }


def _pair(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))  # type: ignore[return-value]


def _reference_glink_comparison(
    reference: ReferenceSvgInventory,
    node_records: Iterable[Mapping[str, object]],
    edge_records: Iterable[Mapping[str, object]],
) -> tuple[list[dict[str, object]], Mapping[str, object]]:
    raw_to_node_ids: dict[str, list[str]] = defaultdict(list)
    node_raw_ids: dict[str, str] = {}
    for node in node_records:
        node_id = str(node.get("node_id") or "")
        raw_id = str(node.get("raw_id") or "")
        if node_id and raw_id:
            raw_to_node_ids[raw_id].append(node_id)
            node_raw_ids[node_id] = raw_id

    model_pairs: set[tuple[str, str]] = set()
    for edge in edge_records:
        if edge.get("physical") is not True:
            continue
        source_raw = node_raw_ids.get(str(edge.get("source") or ""), "")
        target_raw = node_raw_ids.get(str(edge.get("target") or ""), "")
        if source_raw and target_raw and source_raw != target_raw:
            model_pairs.add(_pair(source_raw, target_raw))

    reference_pairs = {
        _pair(owner, target)
        for owner, target in reference.glink_records
        if owner and target and owner != target
    }

    def comparable(raw_id: str) -> bool:
        return (
            len(reference.occurrences(raw_id)) == 1
            and len(raw_to_node_ids.get(raw_id, ())) == 1
        )

    comparable_reference = {
        pair for pair in reference_pairs if comparable(pair[0]) and comparable(pair[1])
    }
    ambiguous_reference = reference_pairs - comparable_reference
    comparable_model = {
        pair
        for pair in model_pairs
        if len(reference.occurrences(pair[0])) == 1
        and len(reference.occurrences(pair[1])) == 1
        and len(raw_to_node_ids.get(pair[0], ())) == 1
        and len(raw_to_node_ids.get(pair[1], ())) == 1
    }
    agree = comparable_reference & comparable_model
    svg_only = comparable_reference - comparable_model
    model_only = comparable_model - comparable_reference

    def sample(values: set[tuple[str, str]]) -> list[list[str]]:
        return [list(item) for item in sorted(values)[:20]]

    result: dict[str, object] = {
        "comparison_basis": "exact_unique_raw_ids_and_physical_model_edges",
        "semantic_boundary": "reference_glink_is_graphical_not_electrical_authority",
        "model_and_svg_agree": len(agree),
        "model_only_relation": len(model_only),
        "svg_only_relation": len(svg_only),
        "svg_relation_ambiguous": len(ambiguous_reference),
        "samples": {
            "model_and_svg_agree": sample(agree),
            "model_only_relation": sample(model_only),
            "svg_only_relation": sample(svg_only),
            "svg_relation_ambiguous": sample(ambiguous_reference),
        },
    }
    issues: list[dict[str, object]] = []
    if model_only or svg_only or ambiguous_reference:
        issues.append(
            _issue(
                "REFERENCE_GLINK_GRAPHICAL_RELATION_DIFFERENCE",
                "info",
                "reference_graphical_relation",
                "参考 SVG 图形关系与 SQL 物理边的可比较子集存在差异或不可映射项。",
                evidence={
                    "reference_scope": "audit_only",
                    "reference_source_name": reference.source_name,
                    **result,
                    "never_supplement_generation_edges": True,
                },
            )
        )
    return issues, result


def _svg_inventory(svg_text: str) -> dict[str, object]:
    root = ElementTree.fromstring(svg_text)
    # Recognize the legacy blanket rule that hid even buses without a rail.
    bus_members_hidden = bool(re.search(
        r'\.station-role-bus-member\s*\{\s*display\s*:\s*none\s*;',
        svg_text,
    )) and root.attrib.get("data-routing-algorithm") in {"station_template", "feeder_skeleton"}
    rooms: dict[str, tuple[float, float, float, float]] = {}
    nodes: dict[str, dict[str, object]] = {}
    nodes_by_raw_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    node_key_counts: Counter[str] = Counter()
    labels: list[dict[str, object]] = []
    rails_by_room: dict[str, list[dict[str, object]]] = defaultdict(list)
    room_labels: list[dict[str, object]] = []
    edges_by_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    boundary_previews: list[dict[str, object]] = []

    edge_render_order = 0
    for element in root.iter():
        classes = _classes(element)
        if "room-container" in classes:
            room_id = element.attrib.get("data-room-id", "")
            rect = next(
                (child for child in element if child.tag.rsplit("}", 1)[-1] == "rect"),
                None,
            )
            if room_id and rect is not None:
                x = float(rect.attrib.get("x", "0"))
                y = float(rect.attrib.get("y", "0"))
                width = float(rect.attrib.get("width", "0"))
                height = float(rect.attrib.get("height", "0"))
                rooms[room_id] = (x, y, x + width, y + height)
        elif "edge" in classes and element.attrib.get("data-edge-id"):
            edge_render_order += 1
            edge_id = element.attrib.get("data-edge-id", "")
            crossing_gap_path = next(
                (
                    child
                    for child in element
                    if child.tag.rsplit("}", 1)[-1] == "path"
                    and "edge-crossing-gap" in _classes(child)
                ),
                None,
            )
            route_element = next(
                (
                    child
                    for child in element
                    if child.tag.rsplit("}", 1)[-1] in {"path", "polyline"}
                    and "edge-crossing-gap" not in _classes(child)
                ),
                None,
            )
            route_attribute = (
                "points"
                if route_element is not None
                and route_element.tag.rsplit("}", 1)[-1] == "polyline"
                else "d"
            )
            route_values = re.findall(
                r"-?(?:\d+(?:\.\d*)?|\.\d+)",
                route_element.attrib.get(route_attribute, "")
                if route_element is not None
                else "",
            )
            edges_by_id[edge_id].append(
                {
                    "edge_id": edge_id,
                    "source_line_segment_key": element.attrib.get("data-source-line-segment-key", ""),
                    "source": element.attrib.get("data-source-node", ""),
                    "target": element.attrib.get("data-target-node", ""),
                    "internal_room_id": element.attrib.get("data-internal-room-id", ""),
                    "authorized_port_ids": _as_string_tuple(
                        element.attrib.get("data-authorized-boundary-port-ids", "").split("|")
                    ),
                    "has_crossing_gap": crossing_gap_path is not None,
                    "crossing_gap_policy": element.attrib.get(
                        "data-crossing-gap-policy", ""
                    ),
                    "render_order": edge_render_order,
                    "points": [
                        (float(route_values[index]), float(route_values[index + 1]))
                        for index in range(0, len(route_values) - 1, 2)
                    ],
                }
            )
        elif "station-boundary-preview" in classes:
            outgoing_path = next(
                (
                    child
                    for child in element.iter()
                    if "station-boundary-preview-outgoing" in _classes(child)
                    or "station-boundary-preview-line" in _classes(child)
                ),
                None,
            )
            incoming_paths = tuple(
                child
                for child in element.iter()
                if "station-boundary-preview-incoming" in _classes(child)
            )
            marker_element = next(
                (
                    child
                    for child in element.iter()
                    if "station-boundary-preview-marker" in _classes(child)
                ),
                None,
            )

            def _preview_path_points(path: ElementTree.Element | None) -> list[tuple[float, float]]:
                if path is None:
                    return []
                values = re.findall(
                    r"-?(?:\d+(?:\.\d*)?|\.\d+)",
                    path.attrib.get("d", ""),
                )
                return [
                    (float(values[index]), float(values[index + 1]))
                    for index in range(0, len(values) - 1, 2)
                ]

            points = _preview_path_points(outgoing_path)
            incoming_routes = []
            for incoming_path in incoming_paths:
                route_port_ids_json = incoming_path.attrib.get("data-port-ids-json")
                if route_port_ids_json is not None:
                    try:
                        parsed_route_port_ids = json.loads(route_port_ids_json)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        parsed_route_port_ids = ()
                    route_port_ids = _as_string_tuple(parsed_route_port_ids)
                else:
                    route_port_ids = _as_string_tuple(
                        incoming_path.attrib.get("data-port-ids", "").split("|")
                    )
                incoming_routes.append(
                    {
                        "port_ids": route_port_ids,
                        "points": _preview_path_points(incoming_path),
                        "stroke_dasharray": incoming_path.attrib.get(
                            "stroke-dasharray", ""
                        ),
                    }
                )
            incoming_points = (
                incoming_routes[0]["points"] if incoming_routes else []
            )
            try:
                marker_point: tuple[float, float] | None = (
                    float(element.attrib["data-marker-x"]),
                    float(element.attrib["data-marker-y"]),
                )
            except (KeyError, TypeError, ValueError):
                marker_point = None
            port_ids_json = element.attrib.get("data-port-ids-json")
            if port_ids_json is not None:
                try:
                    parsed_port_ids = json.loads(port_ids_json)
                except (TypeError, ValueError, json.JSONDecodeError):
                    parsed_port_ids = ()
                port_ids = _as_string_tuple(parsed_port_ids)
            else:
                port_ids = _as_string_tuple(
                    element.attrib.get("data-port-ids", "").split("|")
                )
            boundary_previews.append(
                {
                    "room_id": element.attrib.get("data-room-id", ""),
                    "side": element.attrib.get("data-side", ""),
                    "preview_kind": element.attrib.get("data-preview-kind", "line_end"),
                    "has_marker": marker_element is not None,
                    "port_ids": port_ids,
                    "points": points,
                    "incoming_points": incoming_points,
                    "incoming_routes": tuple(incoming_routes),
                    "marker_point": marker_point,
                    "stroke_dasharray": (
                        outgoing_path.attrib.get("stroke-dasharray", "")
                        if outgoing_path is not None
                        else ""
                    ),
                    "stroke_dashoffset": (
                        outgoing_path.attrib.get("stroke-dashoffset", "0")
                        if outgoing_path is not None
                        else "0"
                    ),
                    "incoming_stroke_dasharray": (
                        incoming_paths[0].attrib.get("stroke-dasharray", "")
                        if incoming_paths
                        else ""
                    ),
                }
            )
        elif "node" in classes:
            node_id = element.attrib.get("data-node-key", "")
            raw_id = element.attrib.get("data-raw-id", "")
            position = _translation(element.attrib.get("transform"))
            envelope = _box(element.attrib.get("data-glyph-envelope"))
            bbox = None
            if position is not None and envelope is not None:
                try:
                    rotation = float(
                        element.attrib.get("data-glyph-rotation", "0") or 0.0
                    )
                except (TypeError, ValueError):
                    rotation = 0.0
                angle = radians(rotation)
                cosine = cos(angle)
                sine = sin(angle)
                rotated_corners = tuple(
                    (
                        x * cosine - y * sine,
                        x * sine + y * cosine,
                    )
                    for x in (envelope[0], envelope[2])
                    for y in (envelope[1], envelope[3])
                )
                rotated_envelope = (
                    min(item[0] for item in rotated_corners),
                    min(item[1] for item in rotated_corners),
                    max(item[0] for item in rotated_corners),
                    max(item[1] for item in rotated_corners),
                )
                bbox = (
                    position[0] + rotated_envelope[0],
                    position[1] + rotated_envelope[1],
                    position[0] + rotated_envelope[2],
                    position[1] + rotated_envelope[3],
                )
            try:
                visual_ports = json.loads(element.attrib.get("data-visual-ports", "{}"))
            except (TypeError, ValueError, json.JSONDecodeError):
                visual_ports = {}
            if not isinstance(visual_ports, Mapping):
                visual_ports = {}
            operating_state = element.attrib.get("data-operating-state", "") or next(
                (
                    state
                    for state in ("open", "closed", "unknown")
                    if f"state-{state}" in classes
                ),
                "",
            )
            record = {
                "node_id": node_id,
                "raw_id": raw_id,
                "visual_room_id": element.attrib.get("data-visual-room-id", ""),
                "visual_room_source": element.attrib.get(
                    "data-visual-room-source", ""
                ),
                "station_role": element.attrib.get("data-station-role", ""),
                "bus_glyph_visible": (
                    element.attrib.get("data-glyph-visible") != "false"
                    and not bus_members_hidden
                    and "display:none" not in element.attrib.get("style", "").replace(" ", "")
                    and element.attrib.get("display") != "none"
                    and any(child.tag.rsplit("}", 1)[-1] == "use" for child in element)
                ),
                "station_bus_id": element.attrib.get("data-station-bus-id", ""),
                "station_bay_id": element.attrib.get("data-station-bay-id", ""),
                "station_bay_x": (
                    float(element.attrib["data-station-bay-x"])
                    if element.attrib.get("data-station-bay-x")
                    else None
                ),
                "attachment_role": element.attrib.get("data-attachment-role", ""),
                "attachment_edge_id": element.attrib.get(
                    "data-attachment-edge-id", ""
                ),
                "attachment_anchor": _point(
                    element.attrib.get("data-attachment-anchor")
                ),
                "symbol_source": element.attrib.get("data-symbol-source", ""),
                "glyph_key": element.attrib.get("data-glyph-key", ""),
                "glyph_variant": element.attrib.get("data-glyph-variant", ""),
                "terminal_continuity": element.attrib.get(
                    "data-terminal-continuity", ""
                ),
                "rendered_symbol_id": element.attrib.get(
                    "data-rendered-symbol-id", ""
                ),
                "terminal_axis": element.attrib.get("data-terminal-axis", ""),
                "glyph_rotation": element.attrib.get("data-glyph-rotation", ""),
                "glyph_width": float(element.attrib.get("data-glyph-width", "0") or 0),
                "glyph_height": float(element.attrib.get("data-glyph-height", "0") or 0),
                "operating_state": operating_state,
                "state_assumed": "state-assumed" in classes,
                "visual_ports": dict(visual_ports),
                "position": position,
                "bbox": bbox,
            }
            if node_id:
                node_key_counts[node_id] += 1
                nodes[node_id] = record
            if raw_id:
                nodes_by_raw_id[raw_id].append(record)
        elif "node-label" in classes:
            labels.append(
                {
                    "raw_id": element.attrib.get("data-raw-id", ""),
                    "label": "".join(element.itertext()).strip(),
                    "bbox": _box(element.attrib.get("data-label-box")),
                    "fallback": element.attrib.get("data-label-fallback") == "true",
                    "line_overlaps": int(element.attrib.get("data-line-overlaps", "0")),
                    "node_overlaps": int(element.attrib.get("data-node-overlaps", "0")),
                    "label_overlaps": int(element.attrib.get("data-label-overlaps", "0")),
                    "room_overflows": int(element.attrib.get("data-room-overflows", "0")),
                    "owner_ambiguities": int(
                        element.attrib.get("data-owner-ambiguities", "0")
                    ),
                    "detached": int(element.attrib.get("data-detached", "0")),
                    "strategy": element.attrib.get("data-label-strategy", ""),
                }
            )
        elif "room-label" in classes:
            room_labels.append(
                {
                    "room_id": element.attrib.get("data-room-id", ""),
                    "label": "".join(element.itertext()).strip(),
                    "bbox": _box(element.attrib.get("data-label-box")),
                    "line_overlaps": int(element.attrib.get("data-line-overlaps", "0")),
                }
            )
        elif "station-bus-rail" in classes:
            room_id = element.attrib.get("data-room-id", "")
            if room_id:
                rails_by_room[room_id].append(
                    {
                        "bus_id": element.attrib.get("data-bus-id", ""),
                        "x1": float(element.attrib.get("x1", "0")),
                        "x2": float(element.attrib.get("x2", "0")),
                        "y1": float(element.attrib.get("y1", "0")),
                        "y2": float(element.attrib.get("y2", "0")),
                        "bay_count": int(element.attrib.get("data-bay-count", "0")),
                    }
                )
    return {
        "rooms": rooms,
        "nodes": nodes,
        "nodes_by_raw_id": nodes_by_raw_id,
        "node_key_counts": node_key_counts,
        "labels": labels,
        "room_labels": room_labels,
        "rails_by_room": rails_by_room,
        "edges_by_id": edges_by_id,
        "boundary_previews": boundary_previews,
    }


def _axis_aligned_intersections(
    horizontal_route: Iterable[tuple[float, float]],
    vertical_route: Iterable[tuple[float, float]],
    *,
    tolerance: float = 0.5,
) -> tuple[tuple[float, float], ...]:
    horizontal_points = tuple(horizontal_route)
    vertical_points = tuple(vertical_route)
    intersections: set[tuple[float, float]] = set()
    for first, second in zip(horizontal_points, horizontal_points[1:]):
        if abs(first[1] - second[1]) > tolerance:
            continue
        left, right = sorted((first[0], second[0]))
        rail_y = (first[1] + second[1]) / 2.0
        for upper, lower in zip(vertical_points, vertical_points[1:]):
            if abs(upper[0] - lower[0]) > tolerance:
                continue
            spoke_x = (upper[0] + lower[0]) / 2.0
            top, bottom = sorted((upper[1], lower[1]))
            if (
                left + tolerance < spoke_x < right - tolerance
                and top - tolerance <= rail_y <= bottom + tolerance
            ):
                intersections.add((round(spoke_x, 6), round(rail_y, 6)))
    return tuple(sorted(intersections))


def _station_bus_junction_mask_issues(
    inventory: Mapping[str, object],
) -> list[dict[str, object]]:
    """Detect paint-order masks that erase a real station bus T-junction."""

    nodes = _as_mapping(inventory.get("nodes"))
    edge_groups = _as_mapping(inventory.get("edges_by_id"))
    edge_records = tuple(
        record
        for records in edge_groups.values()
        for record in records
        if isinstance(record, Mapping)
    )
    issues: list[dict[str, object]] = []
    for masking_edge in edge_records:
        if not masking_edge.get("has_crossing_gap"):
            continue
        source = _as_mapping(nodes.get(str(masking_edge.get("source") or "")))
        target = _as_mapping(nodes.get(str(masking_edge.get("target") or "")))
        room_id = str(source.get("visual_room_id") or "")
        bus_id = str(source.get("station_bus_id") or "")
        if not (
            source.get("station_role") == "bus-member"
            and target.get("station_role") == "bus-member"
            and room_id
            and room_id == str(target.get("visual_room_id") or "")
            and bus_id
            and bus_id == str(target.get("station_bus_id") or "")
        ):
            continue

        occluded_edge_ids: list[str] = []
        intersection_points: set[tuple[float, float]] = set()
        for candidate in edge_records:
            if int(candidate.get("render_order") or 0) >= int(
                masking_edge.get("render_order") or 0
            ):
                continue
            candidate_source = _as_mapping(
                nodes.get(str(candidate.get("source") or ""))
            )
            candidate_target = _as_mapping(
                nodes.get(str(candidate.get("target") or ""))
            )
            endpoint_roles = {
                str(candidate_source.get("station_role") or ""),
                str(candidate_target.get("station_role") or ""),
            }
            endpoint_rooms = {
                str(candidate_source.get("visual_room_id") or ""),
                str(candidate_target.get("visual_room_id") or ""),
            }
            endpoint_buses = {
                str(candidate_source.get("station_bus_id") or ""),
                str(candidate_target.get("station_bus_id") or ""),
            }
            if not (
                endpoint_roles == {"bus-member", "bay-member"}
                and endpoint_rooms == {room_id}
                and endpoint_buses == {bus_id}
            ):
                continue
            points = _axis_aligned_intersections(
                masking_edge.get("points") or (),
                candidate.get("points") or (),
            )
            if not points:
                continue
            occluded_edge_ids.append(str(candidate.get("edge_id") or ""))
            intersection_points.update(points)
        if occluded_edge_ids:
            issues.append(
                _issue(
                    "STATION_BUS_JUNCTION_MASKED",
                    "error",
                    "geometry",
                    "后绘制的母线构造边白色遮罩擦除了母线支路的可见连接。",
                    room_id=room_id,
                    evidence={
                        "bus_id": bus_id,
                        "masking_edge_id": str(masking_edge.get("edge_id") or ""),
                        "masking_edge_render_order": masking_edge.get("render_order"),
                        "occluded_edge_ids": sorted(set(occluded_edge_ids)),
                        "intersection_points": [
                            [x, y] for x, y in sorted(intersection_points)
                        ],
                        "crossing_gap_policy": masking_edge.get(
                            "crossing_gap_policy"
                        ),
                    },
                )
            )
    return issues


def audit_station_drawing(
    context_or_spec: StationAuditContext | DiagramSpec | Mapping[str, object],
    svg_text: str | None = None,
    *,
    reference_inventory: ReferenceSvgInventory | None = None,
) -> dict[str, object]:
    """Audit station membership, bay structure, glyphs, labels, and bus rails.

    The returned report is deterministic and JSON-safe.  ``passed`` means no
    confirmed ``error`` issue; warnings and candidate inventories remain
    visible but are not promoted into an electrical-semantic hard gate.
    """

    complete_context = isinstance(context_or_spec, StationAuditContext)
    if complete_context:
        context = context_or_spec
        spec = context.spec
        svg_text = context.svg_text
        if reference_inventory is None:
            reference_inventory = context.reference_inventory
        audit_coverage = {
            "diagram_spec": "audited",
            "display_graph": "audited",
            "station_partitions": "audited",
            "room_plans": "audited",
            "display_layout": "audited",
            "rendered_edge_manifest": "audited",
            "svg_render": "audited",
        }
    else:
        spec = context_or_spec
        audit_coverage = {
            "diagram_spec": "audited",
            "display_graph": "missing",
            "station_partitions": "missing",
            "room_plans": "metadata_only",
            "display_layout": "missing",
            "rendered_edge_manifest": "missing",
            "svg_render": "audited",
        }
    if svg_text is None:
        raise TypeError("svg_text is required when StationAuditContext is not supplied")

    if isinstance(spec, DiagramSpec):
        metadata = spec.metadata
        raw_nodes: Iterable[DiagramNode | Mapping[str, object]] = spec.nodes
        raw_edges: Iterable[DiagramEdge | Mapping[str, object]] = spec.edges
        diagram_id = spec.diagram_id
    else:
        metadata = _as_mapping(spec.get("metadata"))
        raw_nodes = spec.get("nodes", ())  # type: ignore[assignment]
        raw_edges = spec.get("edges", ())  # type: ignore[assignment]
        diagram_id = str(spec.get("id", ""))

    node_records = tuple(_node_mapping(node) for node in raw_nodes)
    edge_records = tuple(_edge_mapping(edge) for edge in raw_edges)
    node_by_id = {
        str(node.get("node_id", "")): node
        for node in node_records
        if str(node.get("node_id", ""))
    }
    node_by_raw_id = {
        str(node.get("raw_id", "")): node
        for node in node_records
        if str(node.get("raw_id", ""))
    }
    room_names = {
        str(key): str(value)
        for key, value in _as_mapping(metadata.get("room_labels")).items()
    }
    inventory = _svg_inventory(svg_text)
    svg_rooms = inventory["rooms"]
    svg_nodes = inventory["nodes"]
    svg_nodes_by_raw_id = inventory["nodes_by_raw_id"]
    node_key_counts = inventory["node_key_counts"]
    rails_by_room = inventory["rails_by_room"]
    svg_edges_by_id = inventory["edges_by_id"]
    routing_algorithm = str(metadata.get("routing_algorithm") or "")
    station_template_render = routing_algorithm in {
        "",
        "station_template",
        "feeder_skeleton",
    }
    boundary_preview_render = routing_algorithm in {
        "",
        "station_template",
        "feeder_skeleton",
    }
    audit_coverage["station_bus_rails"] = (
        "audited" if station_template_render else "not_applicable_partial_render"
    )
    audit_coverage["station_boundary_previews"] = (
        "audited" if boundary_preview_render else "not_applicable_partial_render"
    )
    issues: list[dict[str, object]] = []
    issues.extend(_station_bus_junction_mask_issues(inventory))
    for room_id, rails in rails_by_room.items():
        frame = svg_rooms.get(room_id)
        if frame is None:
            continue
        for rail in rails:
            if not (frame[0] - 1e-6 <= min(rail['x1'], rail['x2'])
                    and max(rail['x1'], rail['x2']) <= frame[2] + 1e-6
                    and frame[1] - 1e-6 <= min(rail['y1'], rail['y2'])
                    and max(rail['y1'], rail['y2']) <= frame[3] + 1e-6):
                issues.append(_issue(
                    "STATION_BUS_RAIL_OUTSIDE_FRAME", "error", "geometry",
                    "母线横线超出所属站房边框。", room_id=room_id,
                    evidence={"rail": rail, "frame": frame},
                ))
    for label in inventory.get("room_labels", ()):
        box = label.get("bbox")
        if box is None:
            continue
        for room_id, frame in svg_rooms.items():
            if (min(box[2], frame[2]) - max(box[0], frame[0]) > 1e-6
                    and min(box[3], frame[3]) - max(box[1], frame[1]) > 1e-6):
                issues.append(_issue(
                    "STATION_TITLE_OVERLAPS_FRAME", "error", "label",
                    "站房名称侵入站房边框内部。", room_id=room_id,
                    evidence={"label": label.get("label"), "bbox": box, "frame": frame},
                ))
    if complete_context:
        issues.extend(_station_partition_issues(context))
        issues.extend(_station_topology_issues(context))
        issues.extend(
            _station_render_closure_issues(
                context,
                inventory,
                audit_boundary_previews=boundary_preview_render,
            )
        )
        issues.extend(_station_device_label_issues(context, inventory))

    plans = _as_mapping(metadata.get("bus_bay_layout_plans"))
    audited_member_ids: set[str] = set()
    planned_room_ids_by_node: dict[str, set[str]] = defaultdict(set)
    direct_shunts_by_attachment: dict[
        tuple[str, str, str], list[tuple[str, tuple[float, float] | None]]
    ] = defaultdict(list)
    for plan_key, raw_plan in sorted(plans.items(), key=lambda item: str(item[0])):
        plan = _as_mapping(raw_plan)
        room_id = str(plan.get("room_id") or plan_key)
        room_name = room_names.get(room_id, room_id)
        member_order = _as_mapping(plan.get("member_order_by_bay"))
        raw_shunt_attachments = plan.get("shunt_attachments") or ()
        if not isinstance(raw_shunt_attachments, (tuple, list)):
            raw_shunt_attachments = ()
        for raw_attachment in raw_shunt_attachments:
            attachment = _as_mapping(raw_attachment)
            member_id = str(attachment.get("member_node_id") or "")
            role = str(attachment.get("attachment_role") or "")
            edge_id = str(attachment.get("evidence_edge_id") or "")
            rendered = svg_nodes.get(member_id, {})
            rendered_anchor = rendered.get("attachment_anchor")
            route_records = tuple(svg_edges_by_id.get(edge_id, ()))
            route_points = (
                tuple(route_records[0].get("points") or ())
                if len(route_records) == 1
                else ()
            )
            anchor_is_endpoint = bool(
                rendered_anchor is not None
                and route_points
                and any(
                    hypot(
                        point[0] - rendered_anchor[0],
                        point[1] - rendered_anchor[1],
                    )
                    <= 0.75
                    for point in (route_points[0], route_points[-1])
                )
            )
            vertical_anchor_exit = False
            if anchor_is_endpoint and len(route_points) >= 2:
                if hypot(
                    route_points[0][0] - rendered_anchor[0],
                    route_points[0][1] - rendered_anchor[1],
                ) <= 0.75:
                    neighbour = route_points[1]
                else:
                    neighbour = route_points[-2]
                vertical_anchor_exit = (
                    abs(neighbour[0] - rendered_anchor[0]) <= 0.75
                    and abs(neighbour[1] - rendered_anchor[1]) > 0.75
                )
            mismatches: list[str] = []
            if not member_id or not rendered:
                mismatches.append("rendered_member_missing")
            if rendered.get("attachment_role") != role:
                mismatches.append("attachment_role_mismatch")
            if rendered.get("attachment_edge_id") != edge_id:
                mismatches.append("attachment_edge_mismatch")
            if rendered_anchor is None:
                mismatches.append("attachment_anchor_missing")
            if len(route_records) != 1:
                mismatches.append("attachment_route_not_unique")
            elif role == "bus_attached_shunt":
                if not anchor_is_endpoint:
                    mismatches.append("route_does_not_touch_attachment_anchor")
                elif not vertical_anchor_exit:
                    mismatches.append("bus_attachment_exit_not_vertical")
            if mismatches:
                node = node_by_id.get(member_id, {})
                issues.append(
                    _issue(
                        "STATION_SHUNT_ATTACHMENT_RENDER_MISMATCH",
                        "error",
                        "geometry",
                        "单端接地设备的计划附件没有按独立抽头证据渲染。",
                        room_id=room_id,
                        node_id=member_id or None,
                        raw_id=str(node.get("raw_id") or "") or None,
                        label=str(node.get("label") or "") or None,
                        evidence={
                            "attachment_role": role,
                            "attachment_edge_id": edge_id,
                            "rendered_anchor": rendered_anchor,
                            "mismatches": mismatches,
                        },
                    )
                )
            if role == "bus_attached_shunt":
                direct_shunts_by_attachment[
                    (
                        room_id,
                        str(attachment.get("bus_group_id") or ""),
                        str(attachment.get("bus_attachment_node_id") or ""),
                    )
                ].append((member_id, rendered_anchor))
        assigned_members = {
            member_id
            for value in member_order.values()
            for member_id in _as_string_tuple(value)
        }
        unassigned_members = _as_string_tuple(
            plan.get("unassigned_member_node_ids")
            or _as_mapping(plan.get("unassigned")).get("member_node_ids")
        )
        structural_plan = context.room_plans.get(room_id) if complete_context else None
        bus_members = {
            node_id
            for bus in tuple(_field(structural_plan, "bus_groups", ()))
            for node_id in (
                *_node_ids(_field(bus, "busbar_nodes", ())),
                *_node_ids(_field(bus, "backbone_junction_nodes", ())),
            )
        }
        audited_member_ids.update(assigned_members)
        audited_member_ids.update(unassigned_members)
        audited_member_ids.update(bus_members)
        for node_id in assigned_members | set(unassigned_members) | bus_members:
            planned_room_ids_by_node[node_id].add(room_id)
        for node_id in unassigned_members:
            node = node_by_id.get(node_id, {})
            kind = str(node.get("kind", ""))
            raw_id = str(node.get("raw_id", "")) or None
            label = str(node.get("label", "")) or None
            svg_node = svg_nodes.get(node_id, {})
            issues.append(
                _issue(
                    "STATION_MEMBER_UNASSIGNED_TO_BAY",
                    "warning",
                    "structure",
                    f"{room_name} 的成员已保留，但缺少可证明其母线间隔归属的模型证据。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=raw_id,
                    label=label,
                    evidence={
                        "kind": kind,
                        "symbol_key": node.get("symbol_key"),
                        "bbox": svg_node.get("bbox"),
                        "preserved_unassigned": True,
                        "assignment_requires_model_evidence": True,
                    },
                )
            )

        unassigned_ports = _as_string_tuple(
            plan.get("unassigned_boundary_port_ids")
            or _as_mapping(plan.get("unassigned")).get("boundary_port_ids")
        )
        for port_id in unassigned_ports:
            rendered_port = any(
                port_id in _as_string_tuple(preview.get("port_ids"))
                for preview in inventory.get("boundary_previews", ())
            )
            issues.append(
                _issue(
                    "STATION_BOUNDARY_PORT_UNASSIGNED_TO_BAY",
                    "warning" if rendered_port else "error",
                    "structure",
                    (f"{room_name} 的边界端口已绘制，但模型未能确定间隔归属。"
                     if rendered_port else f"{room_name} 的边界端口未归入任何间隔且未绘制。"),
                    room_id=room_id,
                    node_id=port_id,
                )
            )

        local_record = _as_mapping(_as_mapping(metadata.get("room_local_layouts")).get(room_id))
        # A bus without bays is drawn by its equipment glyph, not an extended
        # rail.  Audit the same bus-to-bay grouping used by the renderer.
        if local_record:
            expected_bus_count = sum(
                any(bay_id in _as_mapping(local_record.get("bay_positions")) for bay_id in bay_ids)
                for bus_id, bay_ids in _as_mapping(local_record.get("bay_order_by_bus")).items()
                if bus_id in _as_mapping(local_record.get("bus_positions"))
            )
        else:
            expected_bus_count = len(_as_string_tuple(plan.get("bus_group_ids")))
        actual_rails = tuple(rails_by_room.get(room_id, ()))
        for node_id, svg_node in svg_nodes.items():
            if (station_template_render
                    and svg_node.get("visual_room_id") == room_id
                    and svg_node.get("station_role") == "bus-member"
                    and not svg_node.get("bus_glyph_visible")
                    and not any(rail.get("bus_id") == svg_node.get("station_bus_id")
                                for rail in actual_rails)):
                issues.append(_issue(
                    "STATION_BUS_VISIBLE_REPRESENTATION_MISSING", "error", "render",
                    f"{room_name} 的母线符号不可见，且没有替代母线横线。",
                    room_id=room_id, node_id=node_id,
                ))
        if station_template_render and expected_bus_count != len(actual_rails):
            issues.append(
                _issue(
                    "STATION_BUS_RAIL_COUNT_MISMATCH",
                    "error",
                    "render",
                    f"{room_name} 的母线骨架数与最终 SVG 母线数不一致。",
                    room_id=room_id,
                    evidence={
                        "expected_bus_count": expected_bus_count,
                        "rendered_bus_rail_count": len(actual_rails),
                        "bbox": svg_rooms.get(room_id),
                    },
                )
            )

    for (room_id, bus_group_id, attachment_node_id), members in sorted(
        direct_shunts_by_attachment.items()
    ):
        anchors = [anchor for _, anchor in members if anchor is not None]
        distinct_x = {round(anchor[0], 2) for anchor in anchors}
        if len(members) > 1 and len(distinct_x) != len(members):
            issues.append(
                _issue(
                    "STATION_SHUNT_ATTACHMENT_RENDER_MISMATCH",
                    "error",
                    "geometry",
                    "共享电气连接点的单端接地设备没有获得各自独立的可视母线抽头。",
                    room_id=room_id,
                    evidence={
                        "bus_group_id": bus_group_id,
                        "bus_attachment_node_id": attachment_node_id,
                        "member_node_ids": sorted(member_id for member_id, _ in members),
                        "attachment_anchors": anchors,
                        "distinct_anchor_x_count": len(distinct_x),
                    },
                )
            )

    for node_id, planned_room_ids in sorted(planned_room_ids_by_node.items()):
        if len(planned_room_ids) <= 1:
            continue
        node = node_by_id.get(node_id, {})
        issues.append(
            _issue(
                "STATION_PLAN_MEMBER_MULTIPLE_ROOMS",
                "error",
                "membership",
                "同一节点同时进入多个站房的局部布局计划。",
                node_id=node_id,
                raw_id=str(node.get("raw_id", "")) or None,
                label=str(node.get("label", "")) or None,
                evidence={"planned_room_ids": sorted(planned_room_ids)},
            )
        )

    for node_id in sorted(audited_member_ids):
        node = node_by_id.get(node_id, {})
        attributes = _as_mapping(node.get("attributes"))
        planned_room_ids = planned_room_ids_by_node.get(node_id, set())
        expected_room_id = (
            next(iter(planned_room_ids))
            if len(planned_room_ids) == 1
            else str(
                attributes.get("visual_room_id")
                or attributes.get("room_id")
                or ""
            )
        )
        svg_node = svg_nodes.get(node_id)
        if svg_node is None:
            issues.append(
                _issue(
                    "SQL_ROOM_ASSIGNED_BUT_DISPLAY_MISSING",
                    "error",
                    "render",
                    "站房结构成员未出现在最终 SVG 中。",
                    room_id=expected_room_id or None,
                    node_id=node_id,
                    raw_id=str(node.get("raw_id", "")) or None,
                    label=str(node.get("label", "")) or None,
                )
            )
            continue
        actual_room_id = str(svg_node.get("visual_room_id") or "")
        if expected_room_id and actual_room_id != expected_room_id:
            issues.append(
                _issue(
                    "STATION_MEMBER_ROOM_MISMATCH",
                    "error",
                    "membership",
                    "站房成员的权威归属与最终 SVG 可视归属不一致。",
                    room_id=expected_room_id,
                    node_id=node_id,
                    raw_id=str(node.get("raw_id", "")) or None,
                    label=str(node.get("label", "")) or None,
                    evidence={
                        "expected_room_id": expected_room_id,
                        "rendered_room_id": actual_room_id or None,
                        "bbox": svg_node.get("bbox"),
                    },
                )
            )

    represented_nodes: dict[str, tuple[str, ...]] = {}
    projection = _as_mapping(metadata.get("drawing_projection"))
    for decision in projection.get("node_decisions", ()):
        decision = _as_mapping(decision)
        node_id = str(decision.get("node_id") or "")
        members = _as_string_tuple(decision.get("semantic_neighbor_node_ids"))
        declared = _as_string_tuple(_as_mapping(node_by_id.get(node_id, {}).get("attributes")).get("composite_member_ids"))
        if (decision.get("reason_code") == "COMPOSITE_PARENT_REPRESENTED_BY_MEMBERS"
                and decision.get("model_terminal_count") == 0
                and members and set(members) == set(declared)
                and all(member in svg_nodes for member in members)):
            represented_nodes[node_id] = members
    for records in svg_edges_by_id.values():
        for record in records:
            node_id = str(record.get("source_line_segment_key") or "")
            if node_id and len(record.get("points", ())) >= 2:
                represented_nodes[node_id] = (str(record["edge_id"]),)

    # Audit every equipment row with explicit SQL room ownership, including a
    # malformed node that never reached BusBayLayoutPlan.
    for node in sorted(node_records, key=lambda item: str(item.get("node_id", ""))):
        if str(node.get("kind", "")) not in {"equipment", "line_end"}:
            continue
        attributes = _as_mapping(node.get("attributes"))
        if attributes.get("view_role") == "boundary_stub":
            # Its SQL room is context, not an interior-membership declaration.
            continue
        if str(node.get("node_id", "")) in represented_nodes:
            continue
        expected_room_id = str(attributes.get("room_id") or "")
        if not expected_room_id:
            continue
        raw_id = str(node.get("raw_id", ""))
        svg_matches = tuple(svg_nodes_by_raw_id.get(raw_id, ()))
        if not svg_matches:
            issues.append(
                _issue(
                    "SQL_ROOM_ASSIGNED_BUT_DISPLAY_MISSING",
                    "error",
                    "membership",
                    "SQL 已明确站房归属的设备没有出现在最终 SVG。",
                    room_id=expected_room_id,
                    node_id=str(node.get("node_id", "")) or None,
                    raw_id=raw_id or None,
                    label=str(node.get("label", "")) or None,
                    evidence={"sql_room_id": expected_room_id},
                )
            )
            continue
        rendered_rooms = sorted(
            {str(item.get("visual_room_id") or "") for item in svg_matches}
        )
        if expected_room_id not in rendered_rooms:
            issues.append(
                _issue(
                    "STATION_MEMBER_ROOM_MISMATCH",
                    "error",
                    "membership",
                    "SQL 站房归属与最终 SVG 可视归属不一致。",
                    room_id=expected_room_id,
                    node_id=str(node.get("node_id", "")) or None,
                    raw_id=raw_id or None,
                    label=str(node.get("label", "")) or None,
                    evidence={
                        "sql_room_id": expected_room_id,
                        "rendered_room_ids": rendered_rooms,
                        "bbox": svg_matches[0].get("bbox"),
                    },
                )
            )

    for node_id, count in sorted(node_key_counts.items()):
        if count <= 1:
            continue
        node = node_by_id.get(node_id, {})
        svg_node = svg_nodes.get(node_id, {})
        issues.append(
            _issue(
                "STATION_GLYPH_DUPLICATED",
                "error",
                "render",
                "同一站房图元节点在最终 SVG 中出现多次。",
                room_id=str(svg_node.get("visual_room_id") or "") or None,
                node_id=node_id,
                raw_id=str(node.get("raw_id", "")) or None,
                label=str(node.get("label", "")) or None,
                evidence={"rendered_instance_count": count, "bbox": svg_node.get("bbox")},
            )
        )

    for node_id, svg_node in sorted(svg_nodes.items()):
        room_id = str(svg_node.get("visual_room_id") or "")
        if not room_id:
            continue
        node = node_by_id.get(node_id, {})
        raw_id = str(svg_node.get("raw_id") or node.get("raw_id") or "")
        label = str(node.get("label", "")) or None
        bbox = svg_node.get("bbox")
        room_box = svg_rooms.get(room_id)
        station_role = str(svg_node.get("station_role") or "")
        planned_room_ids = planned_room_ids_by_node.get(node_id, set())
        # Bus members are represented by the separately audited station rail
        # and therefore are not required to appear in one bay member list.
        bus_role_without_structural_context = (
            not complete_context and station_role == "bus-member"
        )
        if not bus_role_without_structural_context and not planned_room_ids:
            outside_room_frame = _outside_box(bbox, room_box)
            issues.append(
                _issue(
                    "STATION_VISUAL_ROOM_NODE_NOT_IN_LOCAL_PLAN",
                    "error",
                    "membership",
                    "节点带有站房可视归属，但没有进入该站房的局部布局计划；站内对象清单与局部计划不守恒。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=raw_id or None,
                    label=label,
                    evidence={
                        "bbox": bbox,
                        "room_bbox": room_box,
                        "outside_room_frame": outside_room_frame,
                        "station_role": station_role,
                        "visual_room_source": svg_node.get("visual_room_source"),
                        "kind": node.get("kind"),
                        "symbol_key": node.get("symbol_key"),
                    },
                )
            )
            # Its geometry is a consequence of the missing local-plan
            # membership; avoid duplicating the same root cause as an overflow.
            continue
        if not bus_role_without_structural_context and room_id not in planned_room_ids:
            outside_room_frame = _outside_box(bbox, room_box)
            issues.append(
                _issue(
                    "STATION_VISUAL_ROOM_PLAN_MISMATCH",
                    "error",
                    "membership",
                    "节点进入了其他站房的局部布局计划，与最终可视站房不一致。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=raw_id or None,
                    label=label,
                    evidence={
                        "rendered_room_id": room_id,
                        "planned_room_ids": sorted(planned_room_ids),
                        "bbox": bbox,
                        "room_bbox": room_box,
                        "outside_room_frame": outside_room_frame,
                        "station_role": station_role,
                        "visual_room_source": svg_node.get("visual_room_source"),
                    },
                )
            )
            continue
        if bbox is not None and room_box is not None:
            left, top, right, bottom = bbox
            room_left, room_top, room_right, room_bottom = room_box
            if (
                left < room_left - 0.5
                or top < room_top - 0.5
                or right > room_right + 0.5
                or bottom > room_bottom + 0.5
            ):
                issues.append(
                    _issue(
                        "STATION_GLYPH_OUTSIDE_ROOM",
                        "error",
                        "geometry",
                        "站内图元包络越出站房边界。",
                        room_id=room_id,
                        node_id=node_id,
                        raw_id=raw_id or None,
                        label=label,
                        evidence={"bbox": bbox, "room_bbox": room_box},
                    )
                )
        if station_role == "bus-member":
            continue
        if (
            str(node.get("kind", "")) in {"equipment", "line_end"}
            and str(svg_node.get("symbol_source") or "")
            == "symbol_library_diagnostic"
        ):
            issues.append(
                _issue(
                    "STATION_SYMBOL_LIBRARY_DIAGNOSTIC",
                    "warning",
                    "style",
                    "站内设备没有已固化的标准 SVG 符号，当前显示诊断标记。",
                    room_id=room_id,
                    node_id=node_id,
                    raw_id=raw_id or None,
                    label=label,
                    evidence={
                        "symbol_source": svg_node.get("symbol_source"),
                        "bbox": bbox,
                    },
                )
            )

    label_records_with_rooms: list[tuple[Mapping[str, object], str]] = []
    for record in inventory["labels"]:
        raw_id = str(record.get("raw_id") or "")
        svg_matches = tuple(svg_nodes_by_raw_id.get(raw_id, ()))
        label_room_id = next(
            (
                str(item.get("visual_room_id"))
                for item in svg_matches
                if item.get("visual_room_id")
            ),
            "",
        )
        label_records_with_rooms.append((record, label_room_id))
    for label_record, room_id in label_records_with_rooms:
        raw_id = str(label_record.get("raw_id") or "")
        if not room_id:
            continue
        node = node_by_raw_id.get(raw_id, {})
        overlap_counts = {
            "line": int(label_record.get("line_overlaps", 0)),
            "node": int(label_record.get("node_overlaps", 0)),
            "label": int(label_record.get("label_overlaps", 0)),
            "room_overflow": int(label_record.get("room_overflows", 0)),
        }
        geometry_conflict = any(
            overlap_counts[key]
            for key in ("node", "label", "room_overflow")
        )
        fallback_conflict = bool(label_record.get("fallback")) and bool(
            geometry_conflict
            or int(label_record.get("owner_ambiguities", 0))
            or int(label_record.get("detached", 0))
            or not overlap_counts["line"]
        )
        if geometry_conflict:
            issues.append(
                _issue(
                    "STATION_LABEL_GEOMETRY_CONFLICT",
                    "warning",
                    "label",
                    "站内标签仍与图元、其他标签或站房边界冲突。",
                    room_id=room_id,
                    node_id=str(node.get("node_id", "")) or None,
                    raw_id=raw_id or None,
                    label=str(label_record.get("label", "")) or None,
                    evidence={
                        "overlap_counts": overlap_counts,
                        "strategy": label_record.get("strategy"),
                        "bbox": label_record.get("bbox"),
                    },
                )
            )
        elif fallback_conflict:
            issues.append(
                _issue(
                    "STATION_LABEL_FALLBACK_RECORDED",
                    "warning",
                    "label",
                    "站内标签进入了最终妥协回退位置。",
                    room_id=room_id,
                    node_id=str(node.get("node_id", "")) or None,
                    raw_id=raw_id or None,
                    label=str(label_record.get("label", "")) or None,
                    evidence={
                        "strategy": label_record.get("strategy"),
                        "bbox": label_record.get("bbox"),
                        "owner_ambiguities": label_record.get(
                            "owner_ambiguities", 0
                        ),
                        "detached": label_record.get("detached", 0),
                    },
                )
            )

    # A rail must visibly extend beyond both outer bay axes.  This is a style
    # warning, not a numeric hard gate; the exact model margin is learned by
    # the drawing profile rather than duplicated in the auditor.
    bay_x_by_room: dict[str, list[float]] = defaultdict(list)
    bay_x_by_bay: dict[tuple[str, str], list[float]] = defaultdict(list)
    for node_id, svg_node in svg_nodes.items():
        room_id = str(svg_node.get("visual_room_id") or "")
        position = svg_node.get("position")
        if (
            room_id
            and node_id in audited_member_ids
            and svg_node.get("station_role") == "bay-member"
            and position
        ):
            bay_axis_x = svg_node.get("station_bay_x")
            bay_x_by_room[room_id].append(
                float(position[0]) if bay_axis_x is None else float(bay_axis_x)
            )
            bay_id = str(svg_node.get("station_bay_id") or "")
            if bay_id:
                bay_x_by_bay[(room_id, bay_id)].append(
                    float(position[0]) if bay_axis_x is None else float(bay_axis_x)
                )
    for room_id, rails in sorted(rails_by_room.items()):
        for rail in rails:
            bus_orders = _as_mapping(_as_mapping(plans.get(room_id)).get("bay_order_by_bus"))
            if str(rail.get("bus_id")) in bus_orders:
                bay_xs = [x for bay_id in bus_orders[str(rail.get("bus_id"))]
                          for x in bay_x_by_bay.get((room_id, str(bay_id)), ())]
            else:
                bay_xs = bay_x_by_room.get(room_id, [])
            if len(set(round(value, 6) for value in bay_xs)) < 2:
                continue
            outer_left, outer_right = min(bay_xs), max(bay_xs)
            rail_left, rail_right = sorted((float(rail["x1"]), float(rail["x2"])))
            left_margin = outer_left - rail_left
            right_margin = rail_right - outer_right
            if left_margin <= 0.5 or right_margin <= 0.5:
                issues.append(
                    _issue(
                        "STATION_BUS_RAIL_NOT_EXTENDED",
                        "warning",
                        "style",
                        "母线未在最外侧间隔轴线之外同时保留可见外延。",
                        room_id=room_id,
                        node_id=str(rail.get("bus_id") or "") or None,
                        evidence={
                            "left_margin": left_margin,
                            "right_margin": right_margin,
                            "rail_x": [rail_left, rail_right],
                            "outer_bay_x": [outer_left, outer_right],
                            "bbox": [rail_left, float(rail["y1"]) - 1.0, rail_right, float(rail["y1"]) + 1.0],
                        },
                    )
                )

    reference_visual_stats: Mapping[str, int] = {}
    reference_structure_stats: Mapping[str, int] = {}
    reference_glink_stats: Mapping[str, object] = {}
    reference_object_stats: Mapping[str, object] = {}
    if reference_inventory is not None and reference_inventory.parse_status == "ok":
        if complete_context:
            object_issues, reference_object_stats = _reference_object_membership_issues(
                context,
                reference_inventory,
                svg_nodes_by_raw_id,
            )
            issues.extend(object_issues)
        else:
            reference_object_stats = {
                "status": "inconclusive_missing_station_audit_context"
            }
        visual_issues, reference_visual_stats = _reference_visual_issues(
            reference_inventory,
            svg_nodes_by_raw_id,
            node_by_id,
        )
        issues.extend(visual_issues)
        structure_issues, reference_structure_stats = _reference_station_structure_issues(
            reference_inventory,
            svg_nodes,
            rails_by_room,
        )
        object_room_stats = _as_mapping(reference_object_stats.get("rooms"))
        object_gap_rooms = {
            str(room_id)
            for room_id, raw_stats in object_room_stats.items()
            if int(_as_mapping(raw_stats).get("gap_count", 0) or 0) > 0
        }
        # A station-level structure-signature difference is only a summary when
        # exact object membership has already exposed the underlying gap.  Do
        # not count the same defect as a second independent root cause.
        issues.extend(
            item
            for item in structure_issues
            if str(item.get("room_id") or "") not in object_gap_rooms
        )
        if object_gap_rooms:
            reference_structure_stats = {
                **dict(reference_structure_stats),
                "summary_only_room_ids": sorted(object_gap_rooms),
                "summary_only_room_count": len(object_gap_rooms),
            }
        # GLink is a whole-diagram graphical relation.  It is intentionally
        # excluded while this report is scoped to station interiors.
        reference_glink_stats = {
            "status": "excluded_from_station_internal_scope",
        }
        for item in issues:
            reference_evidence = _reference_membership_evidence(
                item, reference_inventory
            )
            if reference_evidence:
                item["evidence"] = {
                    **_as_mapping(item.get("evidence")),
                    **reference_evidence,
                }

    unique: dict[tuple[str, str, str, str], dict[str, object]] = {}
    for item in issues:
        key = (
            str(item["rule_id"]),
            str(item.get("room_id") or ""),
            str(item.get("node_id") or ""),
            str(item.get("raw_id") or item.get("label") or ""),
        )
        unique.setdefault(key, _classify_issue(item))

    sorted_issues = tuple(
        sorted(
            unique.values(),
            key=lambda item: (
                str(item.get("priority", "P9")),
                {"error": 0, "warning": 1, "info": 2}.get(str(item["severity"]), 9),
                str(item["rule_id"]),
                str(item.get("room_id") or ""),
                str(item.get("raw_id") or ""),
                str(item.get("node_id") or ""),
            ),
        )
    )
    stable_issues = tuple(
        {**item, "issue_id": f"STATION-AUDIT-{index:06d}"}
        for index, item in enumerate(sorted_issues, start=1)
    )
    root_causes, root_id_by_key = _root_cause_groups(stable_issues)
    stable_issues = tuple(
        {
            **item,
            "root_cause_id": root_id_by_key[
                (
                    str(item.get("root_rule_id", "")),
                    str(item.get("room_id") or "UNSCOPED"),
                    _root_subject_key(item),
                )
            ],
        }
        for item in stable_issues
    )
    severity_counts = Counter(str(item["severity"]) for item in stable_issues)
    rule_counts = Counter(str(item["rule_id"]) for item in stable_issues)
    category_counts = Counter(str(item["category"]) for item in stable_issues)
    priority_counts = Counter(str(item["priority"]) for item in stable_issues)
    stage_counts = Counter(str(item["stage"]) for item in stable_issues)
    evidence_level_counts = Counter(
        str(item.get("evidence_level", "unknown")) for item in stable_issues
    )
    confirmation_status_counts = Counter(
        str(item.get("confirmation_status", "unknown")) for item in stable_issues
    )
    blocking_scope_counts = Counter(
        str(item.get("blocking_scope", "unknown")) for item in stable_issues
    )
    root_rule_counts = Counter(str(item["root_rule_id"]) for item in root_causes)
    root_priority_counts = Counter(str(item["priority"]) for item in root_causes)
    critical_root_causes = tuple(
        item
        for item in root_causes
        if item.get("severity") == "error"
        and str(item.get("priority")) in {"P0", "P1", "P2"}
    )
    affected_rooms = sorted(
        {str(item["room_id"]) for item in stable_issues if item.get("room_id")}
    )
    missing_critical_context = tuple(
        name
        for name, state in audit_coverage.items()
        if state in {"missing", "metadata_only"}
    )
    if severity_counts.get("error", 0):
        model_contract_status = "failed"
    elif missing_critical_context:
        model_contract_status = "inconclusive"
    else:
        model_contract_status = "passed"
    reference_corroborated = any(
        item.get("blocking_scope") == "reference_conformance"
        and item.get("confirmation_status") == "reference_corroborated"
        and str(item.get("priority")) in {"P0", "P1", "P2"}
        for item in stable_issues
    )
    reference_candidates = any(
        item.get("blocking_scope") == "reference_conformance"
        and item.get("confirmation_status")
        in {"candidate", "svg_only_candidate", "svg_model_conflict"}
        for item in stable_issues
    )
    if reference_inventory is None:
        reference_conformance_status = "not_requested"
    elif reference_inventory.parse_status != "ok":
        reference_conformance_status = "inconclusive"
    elif reference_corroborated:
        reference_conformance_status = "failed"
    elif reference_candidates:
        reference_conformance_status = "inconclusive"
    else:
        reference_conformance_status = "passed"
    if model_contract_status == "failed" or reference_conformance_status == "failed":
        audit_status = "failed"
    elif model_contract_status == "inconclusive" or reference_conformance_status == "inconclusive":
        audit_status = "inconclusive"
    else:
        audit_status = "passed"
    return {
        "schema_version": STATION_AUDIT_SCHEMA_VERSION,
        "kind": "station_drawing_audit",
        "represented_equipment": represented_nodes,
        "audit_scope": STATION_AUDIT_SCOPE,
        "excluded_audit_domains": STATION_AUDIT_EXCLUDED_DOMAINS,
        "diagram_id": diagram_id,
        "audit_status": audit_status,
        "model_contract_status": model_contract_status,
        "reference_conformance_status": reference_conformance_status,
        "passed": audit_status == "passed",
        "coverage_complete": not missing_critical_context,
        "audit_coverage": audit_coverage,
        "missing_critical_context": missing_critical_context,
        "enforced": False,
        "audited_station_count": len(svg_rooms),
        "audited_structural_plan_count": len(plans),
        "issue_count": len(stable_issues),
        "error_count": severity_counts.get("error", 0),
        "warning_count": severity_counts.get("warning", 0),
        "info_count": severity_counts.get("info", 0),
        "affected_room_count": len(affected_rooms),
        "affected_room_ids": affected_rooms,
        "counts_by_rule": dict(sorted(rule_counts.items())),
        "counts_by_category": dict(sorted(category_counts.items())),
        "counts_by_priority": dict(sorted(priority_counts.items())),
        "counts_by_stage": dict(sorted(stage_counts.items())),
        "counts_by_evidence_level": dict(sorted(evidence_level_counts.items())),
        "counts_by_confirmation_status": dict(
            sorted(confirmation_status_counts.items())
        ),
        "counts_by_blocking_scope": dict(sorted(blocking_scope_counts.items())),
        "root_cause_count": len(root_causes),
        "critical_root_cause_count": len(critical_root_causes),
        "counts_by_root_priority": dict(sorted(root_priority_counts.items())),
        "counts_by_root_rule": dict(sorted(root_rule_counts.items())),
        "root_causes": root_causes,
        "reference_visual_comparison": dict(reference_visual_stats),
        "reference_object_membership_comparison": dict(reference_object_stats),
        "station_membership_correction_candidates": list(
            reference_object_stats.get("correction_candidates", ())
        ),
        "reference_structure_comparison": dict(reference_structure_stats),
        "reference_glink_comparison": dict(reference_glink_stats),
        "reference_status": (
            reference_inventory.parse_status
            if reference_inventory is not None
            else "not_requested"
        ),
        "reference_source_name": (
            reference_inventory.source_name
            if reference_inventory is not None
            else None
        ),
        "issues": stable_issues,
    }


def station_audit_markdown(report: Mapping[str, object]) -> str:
    counts = _as_mapping(report.get("counts_by_rule"))
    issues = tuple(report.get("issues", ()))
    root_causes = tuple(report.get("root_causes", ()))
    status_text = {
        "passed": "审计通过",
        "failed": "发现确认错误",
        "inconclusive": "审计上下文不完整，不能判定通过",
    }.get(str(report.get("audit_status", "")), "审计状态未知")
    lines = [
        "# 配电站房绘图审计",
        "",
        f"- 结论：{status_text}（当前仅诊断，不自动修复、不作为生成硬门槛）",
        "- 范围：仅审计各站房内部；不审计站房间布局、全局馈线排布和外部寻路完整性",
        f"- 审计站房：{report.get('audited_station_count', 0)}",
        f"- 问题：{report.get('issue_count', 0)}（错误 {report.get('error_count', 0)}，警告 {report.get('warning_count', 0)}，待核定 {report.get('info_count', 0)}）",
        f"- 根因组：{report.get('root_cause_count', 0)}",
        f"- P0–P2 确认根因组：{report.get('critical_root_cause_count', 0)}",
        f"- 模型契约：{report.get('model_contract_status', 'unknown')}；参考符合性：{report.get('reference_conformance_status', 'unknown')}",
        "",
        "## 根因优先级",
        "",
        "| 优先级 | 阶段 | 站房 | 根因 | 根因对象 | 影响对象 | 派生问题 |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for root in root_causes:
        if not isinstance(root, Mapping):
            continue
        lines.append(
            f"| {root.get('priority', '-')} | {root.get('stage', '-')} | "
            f"{root.get('room_id') or '未定'} | `{root.get('root_rule_id')}` | "
            f"`{root.get('root_subject_key') or '-'}` | "
            f"{root.get('affected_node_count', 0)} | {root.get('derived_issue_count', 0)} |"
        )
    lines.extend([
        "",
        "## 规则汇总",
        "",
        "| 规则 | 数量 |",
        "|---|---:|",
    ])
    lines.extend(f"| `{rule_id}` | {count} |" for rule_id, count in sorted(counts.items()))
    lines.extend(["", "## 优先问题", ""])
    for item in issues[:100]:
        if not isinstance(item, Mapping):
            continue
        subject = item.get("label") or item.get("raw_id") or item.get("node_id") or "-"
        room = item.get("room_id") or "站外/未定"
        lines.append(
            f"- [{str(item.get('severity', '')).upper()}] `{item.get('rule_id')}`："
            f"{room} / {subject} — {item.get('message')}"
        )
    if len(issues) > 100:
        lines.append(f"- 其余 {len(issues) - 100} 项见 `station_drawing_issues.jsonl`。")
    return "\n".join(lines) + "\n"


def station_audit_overlay_svg(
    svg_text: str,
    report: Mapping[str, object],
) -> str:
    rows: list[str] = []
    seen: set[tuple[str, tuple[float, float, float, float]]] = set()
    color_by_severity = {"error": "#d40000", "warning": "#ff8c00", "info": "#0077cc"}
    for item in report.get("issues", ()):
        if not isinstance(item, Mapping):
            continue
        evidence = _as_mapping(item.get("evidence"))
        raw_bbox = evidence.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            continue
        bbox = tuple(float(value) for value in raw_bbox)
        key = (str(item.get("rule_id", "")), bbox)
        if key in seen:
            continue
        seen.add(key)
        x1, y1, x2, y2 = bbox
        width = max(4.0, x2 - x1)
        height = max(4.0, y2 - y1)
        color = color_by_severity.get(str(item.get("severity", "")), "#7a00cc")
        title = html.escape(
            f"{item.get('rule_id')}: {item.get('message')}", quote=False
        )
        rows.append(
            f'<g class="station-audit-mark" data-rule-id="{html.escape(str(item.get("rule_id", "")), quote=True)}">'
            f'<title>{title}</title><rect x="{x1:.2f}" y="{y1:.2f}" '
            f'width="{width:.2f}" height="{height:.2f}" stroke="{color}"/>'
            "</g>"
        )
    if not rows:
        return svg_text
    overlay = (
        '\n  <g id="station-audit-overlay" pointer-events="none" '
        'style="fill:none;stroke-width:2;stroke-dasharray:6 3;vector-effect:non-scaling-stroke">\n    '
        + "\n    ".join(rows)
        + "\n  </g>\n"
    )
    return svg_text.rsplit("</svg>", 1)[0] + overlay + "</svg>\n"


def write_station_audit_artifacts(
    output_dir: str | Path,
    *,
    svg_text: str,
    report: Mapping[str, object],
) -> Mapping[str, Path]:
    destination = Path(output_dir)
    json_path = write_text_artifact(
        destination / "station_drawing_audit.json", stable_json_dumps(report)
    )
    issues = report.get("issues", ())
    jsonl_text = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for item in issues
    )
    jsonl_path = write_text_artifact(
        destination / "station_drawing_issues.jsonl", jsonl_text
    )
    membership_candidates = report.get(
        "station_membership_correction_candidates", ()
    )
    membership_candidates_text = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for item in membership_candidates
    )
    membership_candidates_path = write_text_artifact(
        destination / "station_membership_candidates.jsonl",
        membership_candidates_text,
    )
    markdown_path = write_text_artifact(
        destination / "station_drawing_audit.md", station_audit_markdown(report)
    )
    overlay_path = write_text_artifact(
        destination / "station_drawing_audit_overlay.svg",
        station_audit_overlay_svg(svg_text, report),
    )
    return {
        "json": json_path,
        "jsonl": jsonl_path,
        "membership_candidates_jsonl": membership_candidates_path,
        "markdown": markdown_path,
        "overlay_svg": overlay_path,
    }


__all__ = [
    "STATION_AUDIT_SCHEMA_VERSION",
    "audit_station_drawing",
    "station_audit_markdown",
    "station_audit_overlay_svg",
    "write_station_audit_artifacts",
]
