"""Formal parallel-feeder ladder renderer for focused tie_relation diagrams.

The renderer is display-only: it accepts a completed ``DiagramSpec`` and
changes neither tie identity nor operating-state evidence. Each relation stays
one switch node, two feeder-port nodes, and two non-physical relation edges.
The horizontal feeder rails are drawing projections, not electrical buses.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from html import escape
from types import MappingProxyType
from typing import Mapping
import xml.etree.ElementTree as ET

from .diagrams import DiagramEdge, DiagramNode, DiagramSpec
from .layout import LayoutResult, Point, deterministic_topological
from .render_svg import render_svg
from .relation_switch_style import STATE_LEGEND, relation_state_style, relation_switch_markup


SVG_NS = "http://www.w3.org/2000/svg"
IEC_NS = "http://iec.ch/TC57/2005/SVG-schema#"
ET.register_namespace("", SVG_NS)
ET.register_namespace("iec", IEC_NS)

LAYOUT_KIND = "tie_relation_parallel_feeder_ladder"
WIDTH = 1920.0
HEADER_HEIGHT = 150.0
PANEL_HEIGHT = 302.0
FOOTER_HEIGHT = 56.0
MAX_SWITCHES_PER_PANEL = 8
RAIL_X1 = 230.0
RAIL_X2 = WIDTH - 70.0
SWITCH_HALF_SPAN = 20.25


@dataclass(frozen=True)
class LadderOccurrence:
    node_id: str
    x: float
    y: float
    role: str


@dataclass(frozen=True)
class LadderRow:
    switch: DiagramNode
    top: DiagramNode
    top_edge: DiagramEdge
    bottom: DiagramNode
    bottom_edge: DiagramEdge
    x: float
    rail_top: float
    switch_y: float
    rail_bottom: float


@dataclass(frozen=True)
class LadderPanel:
    feeder_a_id: str
    feeder_a_name: str
    feeder_b_id: str
    feeder_b_name: str
    top: float
    part_index: int
    part_count: int
    rows: tuple[LadderRow, ...]


@dataclass(frozen=True)
class LadderLayout:
    width: float
    height: float
    content_height: float
    occurrences: Mapping[str, tuple[LadderOccurrence, ...]]
    edge_routes: Mapping[str, tuple[tuple[float, float], ...]]
    panels: tuple[LadderPanel, ...]
    layers: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "occurrences",
            MappingProxyType(
                {key: tuple(value) for key, value in self.occurrences.items()}
            ),
        )
        object.__setattr__(
            self,
            "edge_routes",
            MappingProxyType(dict(self.edge_routes)),
        )


def _text(value: object) -> str:
    return escape(str(value), quote=False)


def _attr(value: object) -> str:
    return escape(str(value), quote=True)


def _local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _serialize(element: ET.Element) -> str:
    return ET.tostring(element, encoding="unicode", short_empty_elements=True)


def _copied_attributes(
    element: ET.Element,
    *,
    omitted: frozenset[str] = frozenset(),
) -> str:
    return " ".join(
        f'{key}="{_attr(value)}"'
        for key, value in element.attrib.items()
        if key not in omitted
    )


def _source_layout(spec: DiagramSpec) -> LayoutResult:
    return deterministic_topological(
        (node.node_id for node in spec.nodes),
        ((edge.source, edge.target) for edge in spec.edges),
        roots=spec.roots,
    )


def _metadata_templates(
    spec: DiagramSpec,
) -> tuple[ET.Element, dict[str, ET.Element], dict[str, ET.Element]]:
    original = ET.fromstring(render_svg(spec, _source_layout(spec)))
    node_templates = {
        group.attrib["data-node-key"]: group
        for group in original.findall(f".//{{{SVG_NS}}}g[@data-node-key]")
    }
    edge_templates = {
        group.attrib["data-edge-id"]: group
        for group in original.findall(f".//{{{SVG_NS}}}g[@data-edge-id]")
    }
    return original, node_templates, edge_templates


def _endpoint_order(node: DiagramNode, focus_station_id: object) -> tuple[object, ...]:
    role = node.attributes.get("side_role")
    return (
        role == "partner",
        role != "focus",
        bool(focus_station_id) and node.station_id != focus_station_id,
        str(node.feeder_id or ""),
        node.node_id,
    )


def _direct_switch_groups(
    spec: DiagramSpec,
) -> tuple[dict[tuple[str, str], list[tuple]], set[str], set[str]]:
    nodes = {node.node_id: node for node in spec.nodes}
    incident: dict[str, list[DiagramEdge]] = defaultdict(list)
    for edge in spec.edges:
        incident[edge.source].append(edge)
        incident[edge.target].append(edge)

    groups: dict[tuple[str, str], list[tuple]] = defaultdict(list)
    used_edges: set[str] = set()
    used_nodes: set[str] = set()
    focus_station_id = spec.metadata.get("focus_station_id")
    for switch in sorted(spec.nodes, key=lambda item: item.node_id):
        if switch.kind != "tie_switch":
            continue
        edges = sorted(incident[switch.node_id], key=lambda item: item.edge_id)
        endpoints: list[tuple[DiagramNode, DiagramEdge]] = []
        for edge in edges:
            other_id = edge.target if edge.source == switch.node_id else edge.source
            endpoint = nodes[other_id]
            if endpoint.kind not in {"feeder", "tie_feeder_port", "tie_side_port"}:
                endpoints = []
                break
            endpoints.append((endpoint, edge))
        if len(edges) != 2 or len(endpoints) != 2:
            continue
        top, bottom = sorted(
            endpoints,
            key=lambda item: _endpoint_order(item[0], focus_station_id),
        )
        key = (
            str(top[0].feeder_id or top[0].raw_id),
            str(bottom[0].feeder_id or bottom[0].raw_id),
        )
        groups[key].append((switch, top, bottom))
        used_nodes.update((switch.node_id, top[0].node_id, bottom[0].node_id))
        used_edges.update((top[1].edge_id, bottom[1].edge_id))
    return groups, used_nodes, used_edges


def _route_for_edge(
    edge: DiagramEdge,
    endpoint: DiagramNode,
    endpoint_point: tuple[float, float],
    switch: DiagramNode,
    switch_point: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    if edge.source == endpoint.node_id and edge.target == switch.node_id:
        return endpoint_point, switch_point
    if edge.source == switch.node_id and edge.target == endpoint.node_id:
        return switch_point, endpoint_point
    raise ValueError(f"relation edge does not join expected nodes: {edge.edge_id}")


def build_ladder_layout(
    spec: DiagramSpec,
    *,
    max_switches_per_panel: int | None = None,
) -> LadderLayout:
    """Build the single formal tie_relation layout without deriving relations."""

    if spec.kind != "tie_relation":
        raise ValueError("parallel-feeder ladder layout only supports tie_relation")
    if max_switches_per_panel is None:
        from .generation_options import load_generation_defaults

        configured = load_generation_defaults("tie_relation")
        max_switches_per_panel = int(configured["layout"]["max_switches_per_panel"])
    if type(max_switches_per_panel) is not int or max_switches_per_panel < 1:
        raise ValueError("max_switches_per_panel must be a positive integer")
    groups, used_nodes, used_edges = _direct_switch_groups(spec)
    switch_ids = {node.node_id for node in spec.nodes if node.kind == "tie_switch"}
    if switch_ids:
        missing_nodes = {node.node_id for node in spec.nodes} - used_nodes
        missing_edges = {edge.edge_id for edge in spec.edges} - used_edges
        missing_switches = switch_ids - used_nodes
        if missing_nodes or missing_edges or missing_switches:
            raise ValueError(
                "formal tie_relation ladder requires one switch with two feeder ports per "
                "relation: "
                f"missing_nodes={sorted(missing_nodes)}, "
                f"missing_edges={sorted(missing_edges)}, "
                f"missing_switches={sorted(missing_switches)}"
            )
    elif spec.edges:
        raise ValueError("zero-switch tie_relation diagram cannot contain relation edges")

    panel_inputs: list[tuple[tuple[str, str], list[tuple], int, int]] = []
    for pair, items in sorted(groups.items()):
        items.sort(key=lambda item: (item[0].raw_id, item[0].node_id))
        chunks = [
            items[index : index + max_switches_per_panel]
            for index in range(0, len(items), max_switches_per_panel)
        ]
        for index, chunk in enumerate(chunks, start=1):
            panel_inputs.append((pair, chunk, index, len(chunks)))

    diagnostic_height = min(2, len(spec.diagnostics)) * 17.0
    content_height = (
        420.0
        if not switch_ids
        else HEADER_HEIGHT + len(panel_inputs) * PANEL_HEIGHT + FOOTER_HEIGHT
    )
    occurrences: dict[str, list[LadderOccurrence]] = defaultdict(list)
    routes: dict[str, tuple[tuple[float, float], ...]] = {}
    panels: list[LadderPanel] = []
    top_layer: list[str] = []
    switch_layer: list[str] = []
    bottom_layer: list[str] = []
    bay_width = (RAIL_X2 - RAIL_X1) / max_switches_per_panel

    for panel_index, (pair, items, part_index, part_count) in enumerate(panel_inputs):
        panel_top = HEADER_HEIGHT + panel_index * PANEL_HEIGHT
        rail_top = panel_top + 75.0
        switch_y = panel_top + 157.0
        rail_bottom = panel_top + 247.0
        rows: list[LadderRow] = []
        first_top = items[0][1][0]
        first_bottom = items[0][2][0]
        for index, (switch, top, bottom) in enumerate(items):
            x = RAIL_X1 + bay_width * (index + 0.5)
            top_node, top_edge = top
            bottom_node, bottom_edge = bottom
            occurrences[top_node.node_id].append(
                LadderOccurrence(top_node.node_id, x, rail_top, "feeder_port")
            )
            occurrences[switch.node_id].append(
                LadderOccurrence(switch.node_id, x, switch_y, "switch")
            )
            occurrences[bottom_node.node_id].append(
                LadderOccurrence(bottom_node.node_id, x, rail_bottom, "feeder_port")
            )
            routes[top_edge.edge_id] = _route_for_edge(
                top_edge, top_node, (x, rail_top), switch,
                (x, switch_y - SWITCH_HALF_SPAN),
            )
            routes[bottom_edge.edge_id] = _route_for_edge(
                bottom_edge, bottom_node, (x, rail_bottom), switch,
                (x, switch_y + SWITCH_HALF_SPAN),
            )
            rows.append(
                LadderRow(
                    switch, top_node, top_edge, bottom_node, bottom_edge,
                    x, rail_top, switch_y, rail_bottom,
                )
            )
            top_layer.append(top_node.node_id)
            switch_layer.append(switch.node_id)
            bottom_layer.append(bottom_node.node_id)
        panels.append(
            LadderPanel(
                pair[0],
                str(first_top.attributes.get("display_label") or first_top.label),
                pair[1],
                str(first_bottom.attributes.get("display_label") or first_bottom.label),
                panel_top, part_index, part_count, tuple(rows),
            )
        )

    if not switch_ids:
        empty_nodes = sorted(spec.nodes, key=lambda item: item.node_id)
        spacing = 100.0
        start_x = WIDTH / 2.0 - spacing * (len(empty_nodes) - 1) / 2.0
        for index, node in enumerate(empty_nodes):
            occurrences[node.node_id].append(
                LadderOccurrence(node.node_id, start_x + index * spacing, 196.0, "empty")
            )
        layers = (tuple(node.node_id for node in empty_nodes),)
    else:
        layers = (tuple(top_layer), tuple(switch_layer), tuple(bottom_layer))

    return LadderLayout(
        WIDTH, content_height + diagnostic_height, content_height,
        occurrences, routes, tuple(panels), layers,
    )


def _state_label(node: DiagramNode) -> str:
    return str(
        node.attributes.get("operating_state_label")
        or node.attributes.get("classification_label")
        or node.attributes.get("operating_state")
        or "状态未说明"
    )


def _node_markup(
    node: DiagramNode,
    occurrence: LadderOccurrence,
    template: ET.Element,
) -> str:
    template = deepcopy(template)
    if node.kind == "tie_switch":
        template.set("data-terminal-axis", "vertical")
        template.set("data-port-axis", "vertical")
        template.set("data-glyph-rotation", "90")
        state_attributes = {
            "data-state-label": _state_label(node),
            "data-state-source": node.attributes.get("state_source", ""),
            "data-state-observation-time": node.attributes.get("observation_time", "") or "",
            "data-state-conflict": str(bool(node.attributes.get("state_conflict", False))).lower(),
            "data-state-defaulted": str(bool(node.attributes.get("state_defaulted", False))).lower(),
            "data-state-evidence-complete": str(bool(node.attributes.get("state_evidence_complete", False))).lower(),
        }
        for name, value in state_attributes.items():
            template.set(name, str(value))
    metadata = template.find(f"{{{SVG_NS}}}metadata")
    if metadata is None:
        raise ValueError(f"source SVG node metadata is missing: {node.node_id}")
    attrs = _copied_attributes(template, omitted=frozenset({"transform"}))
    if node.kind == "tie_switch":
        color, state = relation_state_style(node.attributes)
        visible_state = ("分位（派生开断）" if node.attributes.get("state_source")
                         == "applied_operational_rectification" else _state_label(node))
        content = (
            f'<text class="switch-name halo" x="0" y="-38">{_text(node.label)}</text>'
            f'<text class="switch-id halo" x="0" y="41">{_text(node.raw_id)}</text>'
            f'<text class="switch-state halo" x="0" y="63" fill="{color}">'
            f'{_text(visible_state)}</text>'
            f'{relation_switch_markup(node.symbol_key, color, state)}'
        )
    else:
        content = ""
    occurrence_markup = (
        f'<g class="relation-occurrence relation-role-{_attr(occurrence.role)}" '
        f'transform="translate({occurrence.x:.2f} {occurrence.y:.2f})">'
        f"{content}</g>"
    )
    return (
        f'<g {attrs} data-relation-occurrence-count="1">'
        f'<title>{_text(node.label)} [{_text(node.raw_id)}] {_text(_state_label(node)) if node.kind == "tie_switch" else ""}</title>'
        f"{_serialize(metadata)}{occurrence_markup}</g>"
    )


def _edge_markup(
    edge: DiagramEdge,
    route: tuple[tuple[float, float], ...],
    template: ET.Element,
) -> str:
    group = deepcopy(template)
    path_data = " ".join(
        f"{'M' if index == 0 else 'L'}{x:.2f} {y:.2f}"
        for index, (x, y) in enumerate(route)
    )
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in route)
    replaced = False
    for child in group.iter():
        name = _local_name(child)
        if name == "path" and not replaced:
            child.set("d", path_data)
            replaced = True
        elif name == "polyline" and not replaced:
            child.set("points", points)
            replaced = True
    if not replaced:
        ET.SubElement(group, f"{{{SVG_NS}}}path", {"d": path_data})
    return _serialize(group)


def _panels_markup(layout: LadderLayout) -> str:
    rows: list[str] = []
    for panel in layout.panels:
        rail_top = panel.top + 75.0
        rail_bottom = panel.top + 247.0
        rows.extend(
            (
                f'<g class="ladder-panel" data-feeder-a="{_attr(panel.feeder_a_id)}" '
                f'data-feeder-b="{_attr(panel.feeder_b_id)}">',
                f'<text class="panel-title" x="44" y="{panel.top + 28:.2f}">'
                f'{_text(panel.feeder_a_name)} ↔ {_text(panel.feeder_b_name)}</text>',
                f'<text class="panel-count" x="{WIDTH - 70:.2f}" y="{panel.top + 28:.2f}">'
                f'第 {panel.part_index}/{panel.part_count} 组 · {len(panel.rows)} 个联络开关</text>',
                f'<text class="feeder-name" x="44" y="{rail_top - 5:.2f}">{_text(panel.feeder_a_name)}</text>',
                f'<text class="feeder-id" x="44" y="{rail_top + 15:.2f}">{_text(panel.feeder_a_id)}</text>',
                f'<text class="feeder-name" x="44" y="{rail_bottom - 5:.2f}">{_text(panel.feeder_b_name)}</text>',
                f'<text class="feeder-id" x="44" y="{rail_bottom + 15:.2f}">{_text(panel.feeder_b_id)}</text>',
                f'<line class="feeder-rail feeder-a" x1="{RAIL_X1:.2f}" y1="{rail_top:.2f}" x2="{RAIL_X2:.2f}" y2="{rail_top:.2f}"/>',
                f'<line class="feeder-rail feeder-b" x1="{RAIL_X1:.2f}" y1="{rail_bottom:.2f}" x2="{RAIL_X2:.2f}" y2="{rail_bottom:.2f}"/>',
            )
        )
        for row in panel.rows:
            rows.extend(
                (
                    f'<circle class="junction" cx="{row.x:.2f}" cy="{row.rail_top:.2f}" r="4"/>',
                    f'<circle class="junction" cx="{row.x:.2f}" cy="{row.rail_bottom:.2f}" r="4"/>',
                )
            )
        rows.append("</g>")
    return '<g id="ladder-panels">' + "".join(rows) + "</g>"


def _legend_markup(layout: LadderLayout) -> str:
    if not layout.panels:
        return ""
    entries = []
    for x, (_, _, color, caption) in zip((0, 126, 282), STATE_LEGEND):
        entries.append(f'<line class="legend-line" x1="{x}" y1="0" x2="{x+34}" y2="0" stroke="{color}"/>'
                       f'<text class="legend-label" x="{x+42}" y="4">{caption}</text>')
    return '<g id="relation-legend" transform="translate(1320 54)">' + ''.join(entries) + '</g>'



def _empty_markup(spec: DiagramSpec, layout: LadderLayout) -> str:
    if layout.panels:
        return ""
    focus_label = spec.title.removesuffix(" 馈线联络关系图")
    return f"""
      <g id="empty-state" data-switch-count="0">
        <line class="empty-rule" x1="510" y1="196" x2="1410" y2="196"/>
        <circle class="empty-marker" cx="960" cy="196" r="7"/>
        <text class="empty-title" x="960" y="253">未识别到与{_text(focus_label)}关联的联络开关</text>
        <text class="empty-count" x="960" y="286">联络开关数：0</text>
      </g>
    """


def render_color_relation_svg(
    spec: DiagramSpec,
    *,
    title_suffix: str = " · 双馈线梯形联络图",
    max_switches_per_panel: int | None = None,
) -> tuple[str, LadderLayout]:
    """Render the formal tie_relation parallel-feeder ladder view."""

    layout = build_ladder_layout(
        spec,
        max_switches_per_panel=max_switches_per_panel,
    )
    original, node_templates, edge_templates = _metadata_templates(spec)
    metadata = original.find(f"{{{SVG_NS}}}metadata")
    definitions = original.find(f"{{{SVG_NS}}}defs")
    if metadata is None or definitions is None:
        raise ValueError("source SVG root metadata or definitions are missing")
    root_attrs = {
        key: value for key, value in original.attrib.items()
        if key not in {"viewBox", "width", "height", "data-layout"}
    }
    root_attrs["data-layout"] = LAYOUT_KIND
    root_attrs["data-topology-semantics"] = "display_only_relation_projection"
    attrs = " ".join(f'{key}="{_attr(value)}"' for key, value in root_attrs.items())
    edge_markup = "".join(
        _edge_markup(edge, layout.edge_routes[edge.edge_id], edge_templates[edge.edge_id])
        for edge in sorted(spec.edges, key=lambda item: item.edge_id)
    )
    node_markup = "".join(
        _node_markup(node, layout.occurrences[node.node_id][0], node_templates[node.node_id])
        for node in sorted(spec.nodes, key=lambda item: item.node_id)
    )
    switch_count = sum(node.kind == "tie_switch" for node in spec.nodes)
    subtitle = (
        "联络开关数：0。当前输入中没有可绘制的馈线联络关系。"
        if switch_count == 0 else
        f"{switch_count}个联络开关按馈线配对分组；名称、ID和状态直接围绕图元，不设置铭牌表格。"
    )
    second_note = "双轨与端口仅表示绘图汇聚关系，不表示新增母线、连接节点或实际供电路径。"
    if spec.metadata.get("state_view_label"):
        second_note = str(spec.metadata["state_view_label"]) + "；" + second_note
    diagnostics = "".join(
        f'<text class="relation-diagnostic" x="44" y="{layout.content_height + 12 + index * 17:.2f}">'
        f'{_text(item.code)} · {_text(item.subject)}：{_text(item.message)}</text>'
        for index, item in enumerate(spec.diagnostics[:2])
    )
    style = """
      .canvas { fill:#f8fafc; }
      text { font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif; fill:#0f172a; }
      .title { font-size:28px; font-weight:700; }
      .subtitle { font-size:14px; fill:#475569; }
      .panel-title { font-size:17px; font-weight:700; }
      .panel-count { font-size:13px; fill:#64748b; text-anchor:end; }
      .feeder-name { font-size:15px; font-weight:700; }
      .feeder-id { font-size:11px; fill:#64748b; }
      .feeder-rail { stroke-width:4; vector-effect:non-scaling-stroke; }
      .feeder-a { stroke:#0b6ea8; }
      .feeder-b { stroke:#334155; }
      .junction { fill:#f8fafc; stroke:#334155; stroke-width:1.7; }
      .switch-name { font-size:14px; font-weight:700; text-anchor:middle; }
      .switch-id { font-size:11px; fill:#475569; text-anchor:middle; }
      .switch-state { font-size:11px; font-weight:600; text-anchor:middle; }
      .halo { paint-order:stroke; stroke:#f8fafc; stroke-width:7px; stroke-linejoin:round; }
      .legend-label { font-size:12px; fill:#475569; }
      .legend-line { stroke-width:4; }
      .empty-rule { stroke:#cbd5e1; stroke-width:2; }
      .empty-marker { fill:#f8fafc; stroke:#64748b; stroke-width:2; }
      .empty-title { font-size:24px; font-weight:700; text-anchor:middle; fill:#334155; }
      .empty-count { font-size:15px; text-anchor:middle; fill:#64748b; }
      .footer, .relation-diagnostic { font-size:11px; fill:#64748b; }
    """.strip()
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="{SVG_NS}" xmlns:iec="{IEC_NS}" {attrs} '
        f'viewBox="0 0 {layout.width:.2f} {layout.height:.2f}" '
        f'width="{layout.width:.2f}" height="{layout.height:.2f}">\n'
        f'<title id="diagram-title">{_text(spec.title)}{_text(title_suffix)}</title>'
        f'<desc id="diagram-description">{_text(spec.description)}</desc>'
        f'{_serialize(metadata)}{_serialize(definitions)}<style>{style}</style>'
        f'<rect class="canvas" width="{layout.width:.2f}" height="{layout.height:.2f}"/>'
        f'<text class="title" x="44" y="45">{_text(spec.title)}{_text(title_suffix)}</text>'
        f'<text class="subtitle" x="44" y="78">{_text(subtitle)}</text>'
        f'<text class="subtitle" x="44" y="103">{_text(second_note)}</text>'
        f'{_legend_markup(layout)}{_empty_markup(spec, layout)}{_panels_markup(layout)}'
        f'<g id="edges">{edge_markup}</g><g id="nodes">{node_markup}</g>'
        f'<text class="footer" x="44" y="{layout.content_height - 22:.2f}">'
        "本图仅改变tie_relation绘图投影，不改变联络关系、设备身份、运行状态及其来源。</text>"
        f'<g id="diagnostics" data-count="{len(spec.diagnostics)}">{diagnostics}</g>'
        "</svg>\n",
        layout,
    )


def render_color_relation_output(
    spec: DiagramSpec,
    *,
    max_switches_per_panel: int | None = None,
) -> tuple[str, LayoutResult]:
    """Render formal SVG and expose exactly the same node positions to JSON."""

    if max_switches_per_panel is None:
        from .generation_options import load_generation_defaults

        configured = load_generation_defaults("tie_relation")
        max_switches_per_panel = int(configured["layout"]["max_switches_per_panel"])
    svg_text, ladder_layout = render_color_relation_svg(
        spec,
        title_suffix="",
        max_switches_per_panel=max_switches_per_panel,
    )
    repeated = {
        node_id: len(items) for node_id, items in ladder_layout.occurrences.items()
        if len(items) != 1
    }
    if repeated:
        raise ValueError(
            "formal relation output requires one occurrence per node: " f"{repeated}"
        )
    positions = {
        node_id: Point(items[0].x, items[0].y)
        for node_id, items in ladder_layout.occurrences.items()
    }
    return svg_text, LayoutResult(
        kind=LAYOUT_KIND,
        positions=positions,
        layers=ladder_layout.layers,
        width=ladder_layout.width,
        height=ladder_layout.height,
        metadata={
            "panel_count": len(ladder_layout.panels),
            "edge_route_count": len(ladder_layout.edge_routes),
            "max_switches_per_panel": max_switches_per_panel,
            "rail_semantics": "display_only_relation_projection",
        },
    )


__all__ = [
    "LAYOUT_KIND",
    "LadderLayout",
    "build_ladder_layout",
    "render_color_relation_output",
    "render_color_relation_svg",
]
