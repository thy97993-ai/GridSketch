from __future__ import annotations

from lxml import etree

from .model import MacroLayoutSession

_SVG_NS = "http://www.w3.org/2000/svg"
_NSMAP = {None: _SVG_NS}
_EPSILON = 1e-8


def _svg(tag: str) -> str:
    return f"{{{_SVG_NS}}}{tag}"


def _number(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".") or "0"


def _layer(root: etree._Element, layer_id: str) -> etree._Element:
    return etree.SubElement(root, _svg("g"), id=layer_id)


def _semantic_colors(keys: set[str]) -> dict[str, str]:
    return {
        key: f"hsl({(index * 137.50776405) % 360:.3f},68%,42%)"
        for index, key in enumerate(sorted(keys))
    }


def _proper_crossing_point(first_start, first_end, second_start, second_end):
    first_vertical = abs(first_start[0] - first_end[0]) <= _EPSILON
    first_horizontal = abs(first_start[1] - first_end[1]) <= _EPSILON
    second_vertical = abs(second_start[0] - second_end[0]) <= _EPSILON
    second_horizontal = abs(second_start[1] - second_end[1]) <= _EPSILON
    if first_horizontal and second_vertical:
        horizontal = (first_start, first_end)
        vertical = (second_start, second_end)
    elif first_vertical and second_horizontal:
        horizontal = (second_start, second_end)
        vertical = (first_start, first_end)
    else:
        return None
    x = vertical[0][0]
    y = horizontal[0][1]
    if (
        min(horizontal[0][0], horizontal[1][0]) + _EPSILON
        < x
        < max(horizontal[0][0], horizontal[1][0]) - _EPSILON
        and min(vertical[0][1], vertical[1][1]) + _EPSILON
        < y
        < max(vertical[0][1], vertical[1][1]) - _EPSILON
    ):
        return x, y
    return None


def _crossing_points(session: MacroLayoutSession):
    routes = tuple(sorted(session.routing.routes, key=lambda item: item.edge_key))
    points = []
    for first_index, first in enumerate(routes):
        for second in routes[first_index + 1 :]:
            for first_start, first_end in zip(first.points, first.points[1:]):
                for second_start, second_end in zip(second.points, second.points[1:]):
                    crossing = _proper_crossing_point(
                        first_start, first_end, second_start, second_end
                    )
                    if crossing is not None:
                        points.append(crossing)
    return tuple(points)


def render_macro_preview(session: MacroLayoutSession) -> str:
    placement_by_key = {item.node_key: item for item in session.physical.placements}
    base_min_x, base_min_y, base_max_x, base_max_y = session.physical.canvas_bounds
    xs = [base_min_x, base_max_x]
    ys = [base_min_y, base_max_y]
    for route in session.routing.routes:
        xs.extend(point[0] for point in route.points)
        ys.extend(point[1] for point in route.points)
    base_width = max(base_max_x - base_min_x, 1.0)
    base_height = max(base_max_y - base_min_y, 1.0)
    padding = max(min(base_width, base_height) * 0.01, 1.0)
    min_x = min(xs) - padding
    min_y = min(ys) - padding
    max_x = max(xs) + padding
    max_y = max(ys) + padding
    width = max_x - min_x
    height = max_y - min_y
    refinement = session.refinement
    root_attributes = {
        "viewBox": " ".join(_number(value) for value in (min_x, min_y, width, height)),
        "width": _number(width),
        "height": _number(height),
        "version": "1.1",
        "data-preview-kind": "macro-layout",
        "data-exportable": "false",
    }
    if refinement is not None:
        root_attributes.update(
            {
                "data-refinement-stop-reason": refinement.stop_reason.value,
                "data-refinement-baseline-cost": _number(refinement.baseline_metrics.aesthetic_cost),
                "data-refinement-final-cost": _number(refinement.final_metrics.aesthetic_cost),
                "data-refinement-baseline-line-spacing": _number(refinement.baseline_metrics.line_spacing_penalty),
                "data-refinement-final-line-spacing": _number(refinement.final_metrics.line_spacing_penalty),
                "data-refinement-baseline-node-spacing": _number(refinement.baseline_metrics.node_spacing_penalty),
                "data-refinement-final-node-spacing": _number(refinement.final_metrics.node_spacing_penalty),
                "data-refinement-node-moves": str(refinement.accepted_node_moves),
                "data-refinement-track-moves": str(refinement.accepted_track_moves),
            }
        )
    root = etree.Element(
        _svg("svg"),
        nsmap=_NSMAP,
        **root_attributes,
    )
    style = etree.SubElement(root, _svg("style"))
    style.text = (
        ".macro-station{fill:#fff;stroke:#111827;stroke-width:.8}"
        ".macro-atomic{fill:#e5e7eb;stroke:#374151;stroke-width:.6}"
        ".macro-port{fill:#ef4444;stroke:#fff;stroke-width:.35}"
        ".macro-port-stem{fill:none;stroke:#64748b;stroke-width:.65;stroke-dasharray:2 1}"
        ".macro-label{font-family:sans-serif;font-size:4px;fill:#111827}"
        ".macro-route{fill:none;stroke-width:.8;stroke-linecap:round;stroke-linejoin:round}"
        ".macro-component{fill:none;stroke-width:.45;stroke-dasharray:3 2;opacity:.7}"
        ".macro-crossing{fill:#fff7ed;stroke:#f97316;stroke-width:.7}"
        ".macro-legend{font-family:sans-serif;font-size:3.5px;fill:#374151}"
    )

    component_layer = _layer(root, "MacroComponent_Layer")
    route_layer = _layer(root, "MacroRoute_Layer")
    chord_layer = _layer(root, "MacroChord_Layer")
    station_layer = _layer(root, "MacroStation_Layer")
    atomic_layer = _layer(root, "MacroAtomicNode_Layer")
    port_layer = _layer(root, "MacroPort_Layer")
    label_layer = _layer(root, "MacroLabel_Layer")
    crossing_layer = _layer(root, "MacroCrossing_Layer")

    edge_by_key = {item.key: item for item in session.graph.edges}
    chord_keys = {
        key for component in session.forest.components for key in component.chord_edge_keys
    }
    feeder_by_edge = {
        edge_key: feeder.key
        for component in session.forest.components
        for feeder in component.feeders
        for edge_key in feeder.tree_edge_keys
    }
    component_by_edge = {
        edge_key: component.key
        for component in session.forest.components
        for edge_key in component.tree_edge_keys + component.chord_edge_keys
    }
    route_group_by_edge = {
        edge.key: feeder_by_edge.get(
            edge.key,
            f"{component_by_edge.get(edge.key, 'component:unknown')}:non-tree",
        )
        for edge in session.graph.edges
    }
    feeder_color = _semantic_colors(set(route_group_by_edge.values()))
    component_color = _semantic_colors(
        {component.key for component in session.forest.components}
    )
    hub_keys = {component.hub_key for component in session.forest.components}

    component_margin = max(min(base_width, base_height) * 0.005, 1.0)
    for index, component in enumerate(
        sorted(session.forest.components, key=lambda item: item.key), 1
    ):
        placements = [
            placement_by_key[key]
            for key in component.node_keys
            if key in placement_by_key
        ]
        if not placements:
            continue
        x1 = min(item.bounds[0] for item in placements) - component_margin
        y1 = min(item.bounds[1] for item in placements) - component_margin
        x2 = max(item.bounds[2] for item in placements) + component_margin
        y2 = max(item.bounds[3] for item in placements) + component_margin
        etree.SubElement(
            component_layer,
            _svg("rect"),
            id=f"preview-component-{index:04d}",
            x=_number(x1),
            y=_number(y1),
            width=_number(x2 - x1),
            height=_number(y2 - y1),
            stroke=component_color[component.key],
            **{
                "class": "macro-component",
                "data-component-box-key": component.key,
            },
        )
        component_label = etree.SubElement(
            component_layer,
            _svg("text"),
            x=_number(x1 + component_margin),
            y=_number(y1 + component_margin * 0.8),
            fill=component_color[component.key],
            **{
                "class": "macro-label",
                "data-component-label-key": component.key,
            },
        )
        component_label.text = f"布局分量 {index}"

    for index, route in enumerate(sorted(session.routing.routes, key=lambda item: item.edge_key), 1):
        edge = edge_by_key[route.edge_key]
        parent = chord_layer if route.edge_key in chord_keys else route_layer
        route_group = route_group_by_edge[route.edge_key]
        attributes = {
            "id": f"preview-route-{index:04d}",
            "class": "macro-route",
            "points": " ".join(f"{_number(x)},{_number(y)}" for x, y in route.points),
            "stroke": feeder_color[route_group],
            "data-edge-key": edge.key,
            "data-chain-key": edge.chain_key,
            "data-global-feeder-key": route_group,
        }
        if route.edge_key in chord_keys:
            attributes["stroke-dasharray"] = "4 2"
        etree.SubElement(parent, _svg("polyline"), **attributes)

    for index, station in enumerate(sorted(session.graph.station_nodes, key=lambda item: item.key), 1):
        placement = placement_by_key[station.key]
        x1, y1, x2, y2 = placement.bounds
        etree.SubElement(
            station_layer,
            _svg("rect"),
            id=f"preview-station-{index:04d}",
            x=_number(x1),
            y=_number(y1),
            width=_number(x2 - x1),
            height=_number(y2 - y1),
            rx="1",
            **{"class": "macro-station", "data-node-key": station.key},
        )
        if station.key in hub_keys:
            etree.SubElement(
                station_layer,
                _svg("rect"),
                x=_number(x1 + 1.2),
                y=_number(y1 + 1.2),
                width=_number(max(0.0, x2 - x1 - 2.4)),
                height=_number(max(0.0, y2 - y1 - 2.4)),
                rx=".5",
                fill="none",
                stroke="#111827",
                **{"stroke-width": ".35"},
            )
        label = etree.SubElement(
            label_layer,
            _svg("text"),
            x=_number((x1 + x2) / 2.0),
            y=_number((y1 + y2) / 2.0),
            **{
                "class": "macro-label",
                "text-anchor": "middle",
                "data-node-key": station.key,
            },
        )
        label.text = station.station_id
        port_points = dict(placement.port_points)
        for port_index, port in enumerate(station.ports, 1):
            point = port_points[port.key]
            if port.side.value == "left":
                frame_point = (x1, point[1])
            elif port.side.value == "right":
                frame_point = (x2, point[1])
            elif port.side.value == "top":
                frame_point = (point[0], y1)
            else:
                frame_point = (point[0], y2)
            if (
                abs(frame_point[0] - point[0]) > _EPSILON
                or abs(frame_point[1] - point[1]) > _EPSILON
            ):
                etree.SubElement(
                    port_layer,
                    _svg("line"),
                    x1=_number(frame_point[0]),
                    y1=_number(frame_point[1]),
                    x2=_number(point[0]),
                    y2=_number(point[1]),
                    **{
                        "class": "macro-port-stem",
                        "data-port-key": port.key,
                    },
                )
            etree.SubElement(
                port_layer,
                _svg("circle"),
                id=f"preview-port-{index:04d}-{port_index:03d}",
                cx=_number(point[0]),
                cy=_number(point[1]),
                r="1.1",
                **{"class": "macro-port", "data-port-key": port.key},
            )

    crossings = _crossing_points(session)
    for index, (x, y) in enumerate(crossings, 1):
        etree.SubElement(
            crossing_layer,
            _svg("circle"),
            id=f"preview-crossing-{index:04d}",
            cx=_number(x),
            cy=_number(y),
            r="1.5",
            **{
                "class": "macro-crossing",
                "data-crossing-key": f"crossing:{index:04d}",
            },
        )

    for index, atomic in enumerate(sorted(session.graph.atomic_nodes, key=lambda item: item.key), 1):
        placement = placement_by_key[atomic.key]
        x1, y1, x2, y2 = placement.bounds
        etree.SubElement(
            atomic_layer,
            _svg("rect"),
            id=f"preview-atomic-{index:04d}",
            x=_number(x1),
            y=_number(y1),
            width=_number(x2 - x1),
            height=_number(y2 - y1),
            rx=".5",
            **{"class": "macro-atomic", "data-node-key": atomic.key},
        )
        port_points = dict(placement.port_points)
        for port_index, port in enumerate(atomic.ports, 1):
            point = port_points[port.key]
            etree.SubElement(
                port_layer,
                _svg("circle"),
                id=f"preview-atomic-port-{index:04d}-{port_index:03d}",
                cx=_number(point[0]),
                cy=_number(point[1]),
                r=".8",
                **{"class": "macro-port", "data-port-key": port.key},
            )

    notice = etree.SubElement(
        label_layer,
        _svg("text"),
        x=_number(min_x + width * 0.01),
        y=_number(min_y + height * 0.03),
        fill="#b91c1c",
        **{"font-size": "3.5"},
    )
    notice.text = "宏节点布局预览（尚未恢复真实站房，不可导出）"
    legend = etree.SubElement(
        label_layer,
        _svg("text"),
        x=_number(min_x + width * 0.01),
        y=_number(min_y + height * 0.055),
        **{"class": "macro-legend", "data-preview-legend": "true"},
    )
    legend.text = "红点=端口；橙圈=线路交叉；虚线框=图形连通分量；颜色=布局馈线"
    if refinement is not None:
        summary = etree.SubElement(
            label_layer,
            _svg("text"),
            x=_number(min_x + width * 0.01),
            y=_number(min_y + height * 0.078),
            **{"class": "macro-legend", "data-refinement-summary": "true"},
        )
        summary.text = (
            f"精修：长度 {_number(refinement.final_metrics.total_length)} / {_number(refinement.baseline_metrics.total_length)}；"
            f"拐点 {refinement.final_metrics.bends} / {refinement.baseline_metrics.bends}；"
            f"交叉 {refinement.final_metrics.crossings} / {refinement.baseline_metrics.crossings}"
        )
    return etree.tostring(root, encoding="unicode", pretty_print=False)
