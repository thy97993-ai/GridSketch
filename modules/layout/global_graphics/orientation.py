"""Optional external-device quarter turns, accepted after complete restoration."""
from __future__ import annotations

from dataclasses import replace
import json

from lxml import etree

from .model import BoundarySide, MacroNodeKind, MacroLayoutCancelled, GlobalRestorationCancelled
from .physicalize import _overlap
from .routing import route_macro_layout, finalize_macro_routes
from .single_line_adapter import parse_single_line_document


def quarter_turn(point, turns):
    turns %= 4
    x, y = point
    return ((x, y), (-y, x), (-x, -y), (y, -x))[turns]


_SIDES = {(1, 0): BoundarySide.RIGHT, (-1, 0): BoundarySide.LEFT,
          (0, 1): BoundarySide.BOTTOM, (0, -1): BoundarySide.TOP}


def rotate_atomic_node(node, turns):
    if turns not in (0, 1, 3):
        raise ValueError("only the original direction and quarter turns are supported")
    if not turns:
        return node
    width, height = node.height, node.width
    def local(point):
        x, y = quarter_turn((point[0] - node.width / 2, point[1] - node.height / 2), turns)
        return x + width / 2, y + height / 2
    ports = tuple(replace(port, local_point=local(port.local_point),
                          local_stub_end=local(port.local_stub_end),
                          outward_direction=quarter_turn(port.outward_direction, turns),
                          side=_SIDES[quarter_turn(port.outward_direction, turns)]) for port in node.ports)
    cx, cy = node.source_point
    left, top, right, bottom = node.source_bounds
    corners = [quarter_turn((x - cx, y - cy), turns) for x in (left, right) for y in (top, bottom)]
    bounds = (cx + min(p[0] for p in corners), cy + min(p[1] for p in corners),
              cx + max(p[0] for p in corners), cy + max(p[1] for p in corners))
    return replace(node, width=width, height=height, ports=ports, source_bounds=bounds)


def orientation_candidate(session, prescribed=None):
    """Keep node centers and port identities; choose only device orientations."""
    placements = {p.node_key: p for p in session.physical.placements}
    centers = {k: ((p.bounds[0] + p.bounds[2]) / 2, (p.bounds[1] + p.bounds[3]) / 2)
               for k, p in placements.items()}
    links = {}
    for edge in session.graph.edges:
        if edge.start_port:
            links[edge.start_port] = edge.end_node, edge.end_port
        if edge.end_port:
            links[edge.end_port] = edge.start_node, edge.start_port
    rotations, nodes = {}, []
    for node in session.graph.atomic_nodes:
        if node.kind is not MacroNodeKind.EXTERNAL_DEVICE or not node.ports or not node.source_bounds:
            nodes.append(node)
            continue
        choices = []
        turns_to_try = (prescribed.get(node.key, 0),) if prescribed is not None else (0, 1, 3)
        for turns in turns_to_try:
            candidate = rotate_atomic_node(node, turns)
            cx, cy = centers[node.key]
            cost = 0.0
            for port in candidate.ports:
                other, port_key = links[port.key]
                end = dict(placements[other].port_points).get(port_key, centers[other])
                dx = end[0] - (cx - candidate.width / 2 + port.local_point[0])
                dy = end[1] - (cy - candidate.height / 2 + port.local_point[1])
                ox, oy = port.outward_direction
                along, across = dx * ox + dy * oy, abs(dx * oy - dy * ox)
                cost += max(0.0, -along) * 2 + max(0.0, across - max(0.0, along))
            choices.append((cost, turns, candidate))
        _, turns, candidate = min(choices, key=lambda item: item[:2])
        nodes.append(candidate)
        if turns:
            rotations[node.key] = turns
    graph = replace(session.graph, atomic_nodes=tuple(nodes))
    node_by_key = {n.key: n for n in nodes}
    physical = []
    for placement in session.physical.placements:
        if placement.node_key not in rotations:
            physical.append(placement)
            continue
        node = node_by_key[placement.node_key]
        x, y = centers[node.key]
        bounds = (x - node.width / 2, y - node.height / 2, x + node.width / 2, y + node.height / 2)
        ports = tuple((p.key, (bounds[0] + p.local_point[0], bounds[1] + p.local_point[1])) for p in node.ports)
        physical.append(replace(placement, bounds=bounds, port_points=ports))
    return graph, replace(session.physical, placements=tuple(physical)), rotations


def _at(root, path):
    for index in path:
        root = root[index]
    return root


def rotated_source_bytes(source_bytes, session, rotations):
    """Rotate graphics inside the owner, leaving labels and XML paths stable."""
    root = etree.fromstring(source_bytes)
    document = parse_single_line_document(root)
    record_by_path = {p: node for node in document.nodes for p in node.owner_paths}
    changed = {}
    for node in session.graph.atomic_nodes:
        turns = rotations.get(node.key, 0)
        if not turns:
            continue
        owners = [(_at(root, p), record_by_path[p]) for p in node.member_paths
                  if p in record_by_path and _at(root, p).get('data-node-key')]
        if len(owners) != 1:
            raise ValueError(f"device has no unique SVG owner: {node.key}")
        owner, record = owners[0]
        if record.kind != 'equipment' or record.room_id or node.kind is not MacroNodeKind.EXTERNAL_DEVICE:
            raise ValueError("only external equipment may rotate")
        px, py = node.source_point[0] - record.center[0], node.source_point[1] - record.center[1]
        def local(point):
            x, y = quarter_turn((point[0] - px, point[1] - py), turns)
            return x + px, y + py
        for child in owner:
            if isinstance(child.tag, str) and etree.QName(child).localname not in {'title', 'desc', 'metadata', 'text'}:
                child.set('transform', f'rotate({turns * 90} {px:.12g} {py:.12g}) ' + child.get('transform', ''))
        left, top, right, bottom = map(float, owner.get('data-glyph-envelope').split(','))
        corners = [local((x, y)) for x in (left, right) for y in (top, bottom)]
        bounds = (min(p[0] for p in corners), min(p[1] for p in corners), max(p[0] for p in corners), max(p[1] for p in corners))
        owner.set('data-glyph-envelope', ','.join(f'{v:.12g}' for v in bounds))
        ports = {name: local(point) for name, point in json.loads(owner.get('data-visual-ports')).items()}
        owner.set('data-visual-ports', json.dumps(ports, separators=(',', ':')))
        owner.set('data-glyph-rotation', str((float(owner.get('data-glyph-rotation', '0')) + turns * 90) % 360))
        for attr in ('data-terminal-axis', 'data-port-axis'):
            if owner.get(attr) in ('horizontal', 'vertical'):
                owner.set(attr, 'vertical' if owner.get(attr) == 'horizontal' else 'horizontal')
        for attr, value in (('data-glyph-width', bounds[2] - bounds[0]), ('data-glyph-height', bounds[3] - bounds[1])):
            if attr in owner.attrib:
                owner.set(attr, f'{value:.12g}')
        changed[record.node_key] = record, ports
    for edge in document.edges:
        points = list(edge.points)
        for node_key, port_name, endpoint in ((edge.source_node, edge.source_port_name, 0),
                                              (edge.target_node, edge.target_port_name, -1)):
            if node_key not in changed:
                continue
            record, new_ports = changed[node_key]
            old_ports = dict(record.ports)
            if port_name is None:
                port_name = min(old_ports, key=lambda name: sum((a-b)**2 for a,b in zip(old_ports[name], edge.points[endpoint])))
            if port_name not in old_ports or max(abs(a-b) for a,b in zip(old_ports[port_name], edge.points[endpoint])) > .011:
                raise ValueError(f"edge has no matching original port: {edge.edge_id}")
            local = new_ports[port_name]
            target = (record.center[0] + local[0], record.center[1] + local[1])
            points[endpoint] = target
            # Preserve member identity; these source-only elbows are rewritten
            # from the accepted macro route during restoration.
            adjacent = points[1] if endpoint == 0 else points[-2]
            if abs(target[0] - adjacent[0]) > 1e-8 and abs(target[1] - adjacent[1]) > 1e-8:
                elbow = (target[0], adjacent[1])
                points.insert(1 if endpoint == 0 else len(points)-1, elbow)
        if edge.source_node not in changed and edge.target_node not in changed:
            continue
        compact = [points[0]]
        for point in points[1:]:
            if point != compact[-1]:
                compact.append(point)
        primitive = _at(root, edge.primitive_path)
        if etree.QName(primitive).localname == 'path':
            primitive.set('d', ' '.join(f'{"M" if i==0 else "L"} {x:.12g} {y:.12g}' for i,(x,y) in enumerate(compact)))
        else:
            primitive.set('points', ' '.join(f'{x:.12g},{y:.12g}' for x,y in compact))
    return etree.tostring(root, encoding='utf-8')


def improves(before, after):
    old = (before.route_crossings, before.route_bends, before.route_total_length)
    new = (after.route_crossings, after.route_bends, after.route_total_length)
    return all(b <= a + 1e-7 for a,b in zip(old,new)) and any(b < a - 1e-7 for a,b in zip(old,new))


def restore_orientation_candidate(source_bytes, source_path, baseline_session, config,
                                  *, cancel_check, progress, prescribed=None):
    """Return a fully validated candidate, without mutating the caller's document."""
    from svg_core import SvgDocument
    from .preview import render_macro_preview
    if cancel_check():
        raise MacroLayoutCancelled()
    graph, physical, rotations = orientation_candidate(baseline_session, prescribed)
    if not rotations:
        return None
    for i, first in enumerate(physical.placements):
        if any(_overlap(first.bounds, second.bounds, config.clearance) for second in physical.placements[i+1:]):
            return None
    routing = route_macro_layout(graph, baseline_session.forest, physical, config, cancel_check)
    if routing.issues:
        return None
    routing = finalize_macro_routes(graph, physical, routing.routes, config)
    if routing.issues:
        return None
    metrics = replace(baseline_session.metrics, crossings=routing.crossings, bends=routing.bends, total_length=routing.total_length)
    session = replace(baseline_session, graph=graph, physical=physical, routing=routing, metrics=metrics, refinement=None)
    session = replace(session, preview_svg=render_macro_preview(session))
    document = SvgDocument.from_bytes(source_path, rotated_source_bytes(source_bytes, baseline_session, rotations))
    document.attach_macro_layout_session(session)
    restoration = document.restore_station_shapes(cancel_check=cancel_check, progress=progress, allow_route_repair=False)
    validation = document.validate()
    if not validation.ok:
        return None
    return document, session, restoration, rotations


def optimize_device_orientations(source_bytes, source_path, document, session, restoration, config,
                                 *, cancel_check, progress):
    """An optional candidate never replaces a successful result on regression."""
    info = {'orientation_accepted': False, 'rotated_equipment_count': 0,
            'orientation_reason': 'no_improvement',
            'baseline_final_route_crossings': restoration.metrics.route_crossings,
            'baseline_final_route_bends': restoration.metrics.route_bends,
            'baseline_final_route_total_length': restoration.metrics.route_total_length}
    if cancel_check():
        raise MacroLayoutCancelled()
    progress('比较站外元件朝向并重新布线', 0)
    try:
        candidate = restore_orientation_candidate(source_bytes, source_path, session, config,
            cancel_check=cancel_check, progress=progress)
        if candidate is not None:
            next_document, next_session, next_restoration, rotations = candidate
            if improves(restoration.metrics, next_restoration.metrics):
                info.update(orientation_accepted=True, rotated_equipment_count=len(rotations), orientation_reason='improved')
                return next_document, next_session, next_restoration, info
        return document, session, restoration, info
    except (MacroLayoutCancelled, GlobalRestorationCancelled):
        raise
    except Exception as error:
        # The candidate is a detached document, so the baseline requires no undo.
        info.update(orientation_reason='candidate_failed', orientation_error=str(error))
        return document, session, restoration, info
