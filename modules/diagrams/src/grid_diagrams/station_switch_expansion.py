"""Step 5: expand every pair guide into its original switch relations.

Each switch retains its two source relations. Same-pair, same-feeder paths may
share a display trunk; the trunk is not a physical cable or busbar. Feeder body
sizes remain text-driven while external routing space expands independently.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Mapping

from .diagrams import DiagramSpec
from .layout import Point
from .station_geometry import Rect, PortAnchor
from .station_region_routing import _route_batch
from .station_region_options import _validate, option, option_schema
from .station_skeleton import _cross, _segment_hits, _simplify
from .symbols import resolve_symbol


class SwitchExpansionError(ValueError):
    def __init__(self, checks):
        self.checks = checks
        counts = {key: len(value) for key, value in checks.items() if isinstance(value, list) and value}
        super().__init__(f"switch expansion geometry failed: {counts}")


@dataclass(frozen=True)
class SwitchExpansionOptions:
    """Geometry preferences; ``None`` values are resolved from source symbols."""

    glyph_scale: float = option(0.75, "开关图元缩放", "number", 0.1)
    switch_gap: float = option(4.0, "开关图元与标签间距", "number", 0, unit="px")
    lane_pitch: float | None = option(None, "同组独立开关线道间距", "number", 1, unit="px")
    feeder_lead_gap: float | None = option(None, "馈线图元外接线留白", "number", 8, unit="px")
    bank_half_span: float = option(80.0, "开关组单侧分支长度", "number", 1, unit="px")
    route_clearance: float = option(4.0, "展开线带净距", "number", 0.1, unit="px")
    bank_margin: float = option(8.0, "开关组轴向端部留白", "number", 0, unit="px")
    canvas_padding: float = option(24.0, "画布外边距", "number", 0, unit="px")
    stroke_width: float = option(1.5, "源边线宽", "number", 0.1, unit="px")

    def __post_init__(self):
        _validate(self)


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _rect_dict(rect):
    return {"x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height}


def _bounds(points, padding=0.0):
    if not points:
        return {"x": -padding, "y": -padding, "width": 2 * padding, "height": 2 * padding}
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return {"x": min(xs)-padding, "y": min(ys)-padding,
            "width": max(xs)-min(xs)+2*padding, "height": max(ys)-min(ys)+2*padding}


def _side_rect(bounds):
    return Rect(float(bounds["x"]), float(bounds["y"]),
                float(bounds["width"]), float(bounds["height"]))


def _segments(points):
    return tuple(zip(points, points[1:]))


def _choose_bank_segments(routes):
    """Prefer an endpoint stub that no other pair guide crosses."""
    all_segments = [(r["edge_id"], i, Point(*a), Point(*b))
                    for r in routes for i, (a, b) in enumerate(zip(r["points"], r["points"][1:]))]
    chosen = {}
    for route in routes:
        points = [Point(*p) for p in route["points"]]
        candidates = []
        for index, (a, b) in enumerate(_segments(points)):
            crossings = sum(_cross(a, b, c, d) for eid, _, c, d in all_segments
                            if eid != route["edge_id"])
            length = abs(a.x-b.x)+abs(a.y-b.y)
            endpoint_rank = 0 if index == 0 else 1 if index == len(points)-2 else 2
            candidates.append((crossings, endpoint_rank, -length, index))
        if not candidates:
            raise ValueError(f"{route['edge_id']}: pair guide has no segment")
        chosen[route["edge_id"]] = min(candidates)[-1]
    return chosen


def _axis_map(coords, constraints):
    values = sorted(set(float(v) for v in coords))
    if not values:
        return {}
    index = {value: i for i, value in enumerate(values)}
    incoming = defaultdict(list)
    for j in range(1, len(values)):
        a, b = values[j-1], values[j]
        incoming[j].append((j-1, b-a))
    for a, b, span in constraints:
        i, j = sorted((index[float(a)], index[float(b)]))
        if i != j:
            incoming[j].append((i, float(span)))
    positions = [values[0]]
    for j in range(1, len(values)):
        positions.append(max(positions[i]+gap for i, gap in incoming[j]))
    return dict(zip(values, positions))


def _split_at_switch(base, segment_index, center, half_axis, rail_distance):
    """One common trunk and distribution rail on each feeder side."""
    a, b = base[segment_index], base[segment_index+1]
    if a.y == b.y:
        direction = 1 if b.x > a.x else -1
        before, after = Point(center.x-direction*half_axis,center.y), Point(center.x+direction*half_axis,center.y)
        entry, exit = Point(center.x-direction*rail_distance,a.y), Point(center.x+direction*rail_distance,b.y)
        entry_branch, exit_branch = Point(entry.x,center.y), Point(exit.x,center.y)
    else:
        direction = 1 if b.y > a.y else -1
        before, after = Point(center.x,center.y-direction*half_axis), Point(center.x,center.y+direction*half_axis)
        entry, exit = Point(a.x,center.y-direction*rail_distance), Point(b.x,center.y+direction*rail_distance)
        entry_branch, exit_branch = Point(center.x,entry.y), Point(center.x,exit.y)
    left = _simplify((*base[:segment_index+1],entry,entry_branch,before))
    right = _simplify((after,exit_branch,exit,*base[segment_index+1:]))
    return left,right,before,after


def _transform_rect(box, xmap, ymap):
    x, y = float(box["x"]), float(box["y"])
    right, bottom = x+float(box["width"]), y+float(box["height"])
    return {"x": xmap[x], "y": ymap[y],
            "width": xmap[right]-xmap[x], "height": ymap[bottom]-ymap[y]}


def _check_expansion(result):
    """Direct construction checks used by step 5 and its targeted tests."""
    eps = 1e-8
    switches = result["switches"]
    edges = result["source_edges"]
    expected_switches = set(result["source_identity"]["switch_node_ids"])
    expected_edges = set(result["source_identity"]["edge_ids"])
    actual_switches = [s["node_id"] for s in switches]
    actual_edges = [e["edge_id"] for e in edges]
    identity_errors = []
    if len(actual_switches) != len(set(actual_switches)) or set(actual_switches) != expected_switches:
        identity_errors.append("switch_node_ids")
    if len(actual_edges) != len(set(actual_edges)) or set(actual_edges) != expected_edges:
        identity_errors.append("source_edge_ids")
    by_switch = defaultdict(list)
    switch_rects = {s["node_id"]: _side_rect(s["glyph_bounds"]) for s in switches}
    node_rects = {fid: _side_rect(box) for r in result["regions"] for fid, box in r["nodes"].items()}
    region_rects = {r["station_id"]: _side_rect(r["bounds"]) for r in result["regions"]}
    invalid_routes = []
    obstacle_collisions = []
    glyph_collisions = []
    total_length = 0.0
    used_ports = {}
    for edge in edges:
        points = [Point(*p) for p in edge["points"]]
        by_switch[edge["switch_node_id"]].append(edge["edge_id"])
        if len(points) < 2 or edge["physical"] is not False:
            invalid_routes.append(edge["edge_id"])
            continue
        expected_start = edge["endpoint_points"][edge["source"]]
        expected_end = edge["endpoint_points"][edge["target"]]
        if points[0] != Point(**expected_start) or points[-1] != Point(**expected_end):
            invalid_routes.append(edge["edge_id"])
        feeder = node_rects.get(edge["feeder_node_id"])
        feeder_point = Point(**edge["endpoint_points"][edge["feeder_node_id"]])
        switch_point = Point(**edge["endpoint_points"][edge["switch_node_id"]])
        switch_box = switch_rects[edge["switch_node_id"]]
        on_feeder = feeder is not None and ((feeder_point.x in (feeder.x,feeder.right) and feeder.y-eps <= feeder_point.y <= feeder.bottom+eps) or
                     (feeder_point.y in (feeder.y,feeder.bottom) and feeder.x-eps <= feeder_point.x <= feeder.right+eps))
        on_switch = ((switch_point.x in (switch_box.x,switch_box.right) and switch_box.y-eps <= switch_point.y <= switch_box.bottom+eps) or
                     (switch_point.y in (switch_box.y,switch_box.bottom) and switch_box.x-eps <= switch_point.x <= switch_box.right+eps))
        if not on_feeder or not on_switch:
            invalid_routes.append(edge["edge_id"])
        for node_id, point in ((edge["feeder_node_id"], feeder_point),
                               (edge["switch_node_id"], switch_point)):
            key = (node_id, point.x, point.y)
            owner = (edge["pair_edge_id"],edge["feeder_node_id"])
            if key in used_ports and (node_id == edge["switch_node_id"] or used_ports[key] != owner):
                invalid_routes.append(edge["edge_id"])
            used_ports[key] = owner
        for a, b in _segments(points):
            if a == b or (a.x != b.x and a.y != b.y):
                invalid_routes.append(edge["edge_id"])
                continue
            total_length += abs(a.x-b.x)+abs(a.y-b.y)
            for fid, rect in node_rects.items():
                if fid not in (edge["source"], edge["target"]) and _segment_hits(a, b, rect):
                    obstacle_collisions.append((edge["edge_id"], fid))
            for sid, rect in region_rects.items():
                if sid not in edge["station_ids"] and _segment_hits(a, b, rect):
                    obstacle_collisions.append((edge["edge_id"], "region:"+sid))
            for switch_id, rect in switch_rects.items():
                if switch_id != edge["switch_node_id"] and _segment_hits(a, b, rect):
                    obstacle_collisions.append((edge["edge_id"], switch_id))
    if any(len(by_switch[sid]) != 2 for sid in expected_switches):
        identity_errors.append("two_edges_per_switch")
    for i, left in enumerate(switches):
        a = switch_rects[left["node_id"]]
        for fid,b in node_rects.items():
            if a.intersects(b):
                glyph_collisions.append((left["node_id"],fid))
        for right in switches[i+1:]:
            b = switch_rects[right["node_id"]]
            if a.intersects(b):
                glyph_collisions.append((left["node_id"], right["node_id"]))
    segment_checks = result["relation_segment_checks"]
    overlapping = segment_checks.get("overlapping_segments", [])
    touches = segment_checks.get("ambiguous_touches", [])
    crossings = segment_checks["proper_crossings"]
    passed = not any((identity_errors, invalid_routes, obstacle_collisions,
                      glyph_collisions, overlapping, touches))
    return {"passed": passed, "identity_errors": sorted(set(identity_errors)),
            "invalid_routes": sorted(set(invalid_routes)),
            "obstacle_collisions": sorted(set(obstacle_collisions)),
            "glyph_collisions": sorted(set(glyph_collisions)),
            "overlapping_segments": sorted(set(overlapping)),
            "ambiguous_touches": sorted(set(touches)),
            "proper_crossings": crossings, "bend_count": segment_checks["bend_count"],
            "total_length": segment_checks["total_length"], "source_path_length": total_length}


def expand_station_switches(source_spec: DiagramSpec, routed_geometry, *, options=None):
    """Expand pair guides into source-faithful switches and two-sided edges."""
    if source_spec.kind != "station_total":
        raise ValueError("switch expansion requires the complete station_total source")
    if not routed_geometry.get("step4_passed"):
        raise ValueError("step 5 requires verified pair routes")
    if options is None:
        options = SwitchExpansionOptions()
    elif isinstance(options, Mapping):
        options = SwitchExpansionOptions(**options)
    elif not isinstance(options, SwitchExpansionOptions):
        raise TypeError("options must be SwitchExpansionOptions, a mapping, or None")

    source_nodes = {node.node_id: node for node in source_spec.nodes}
    source_edges = {edge.edge_id: edge for edge in source_spec.edges}
    pairs = {p["edge_id"]: deepcopy(p) for p in routed_geometry["pairs"]}
    routes = {r["edge_id"]: deepcopy(r) for r in routed_geometry["routes"]}
    if set(pairs) != set(routes):
        raise ValueError("pair routes do not match pair identities")

    expected_switches = []
    expected_edges = []
    complete_source_switches = {node.node_id for node in source_spec.nodes if node.kind == "tie_switch"}
    complete_source_edges = {edge.edge_id for edge in source_spec.edges
                             if edge.kind != "administrative_membership"}
    pair_symbols = {}
    max_normal = 0.0
    for pair in pairs.values():
        switch_ids = list(pair["source_switch_node_ids"])
        edge_ids = list(pair["source_edge_ids"])
        if len(edge_ids) != 2*len(switch_ids) or len(switch_ids) != pair["switch_count"]:
            raise ValueError(f"{pair['edge_id']}: source identity cardinality mismatch")
        pair_symbols[pair["edge_id"]] = {}
        for switch_id in switch_ids:
            node = source_nodes.get(switch_id)
            if node is None or node.kind != "tie_switch":
                raise ValueError(f"{pair['edge_id']}: missing source switch {switch_id}")
            resolution = resolve_symbol(node)
            pair_symbols[pair["edge_id"]][switch_id] = resolution
            max_normal = max(max_normal, resolution.definition.width*options.glyph_scale,
                             resolution.definition.height*options.glyph_scale)
        expected_switches.extend(switch_ids)
        expected_edges.extend(edge_ids)
    if len(expected_switches) != len(set(expected_switches)) or len(expected_edges) != len(set(expected_edges)):
        raise ValueError("source switch or edge appears in more than one pair")
    if set(expected_switches) != complete_source_switches or set(expected_edges) != complete_source_edges:
        raise ValueError("pair geometry does not cover the complete source switch/edge identity set")

    lane_pitch = options.lane_pitch or (max_normal+2*options.switch_gap)
    if lane_pitch+1e-8 < max_normal+2*options.switch_gap:
        raise ValueError("lane_pitch cannot fit the glyph and its clearance")
    lead_gap = options.feeder_lead_gap or max(16.0,4*options.route_clearance)
    chosen = _choose_bank_segments(list(routes.values()))

    xcoords, ycoords = set(), set()
    xconstraints, yconstraints = [], []
    vertical_bands, horizontal_bands = [], []
    def add_rect(box):
        x=float(box["x"]); y=float(box["y"])
        xcoords.update((x,x+float(box["width"])))
        ycoords.update((y,y+float(box["height"])))
    for region in routed_geometry["regions"]:
        add_rect(region["bounds"])
        for box in region["nodes"].values():
            add_rect(box)
            # Preserve the feeder axes under the same map as pair guides.
            # Centering inside the expanded allocation instead would shift a
            # compact body away from its ports whenever expansion is asymmetric.
            cx,cy = box["x"]+box["width"]/2,box["y"]+box["height"]/2
            xcoords.add(cx); ycoords.add(cy)
            xconstraints.extend(((box["x"],cx,box["width"]/2+lead_gap),
                                 (cx,box["x"]+box["width"],box["width"]/2+lead_gap)))
            yconstraints.extend(((box["y"],cy,box["height"]/2+lead_gap),
                                 (cy,box["y"]+box["height"],box["height"]/2+lead_gap)))
        for component in region.get("components",[]): add_rect(component["bounds"])
    node_box_by_id={fid:_side_rect(box) for region in routed_geometry["regions"]
                    for fid,box in region["nodes"].items()}
    bank_info = {}
    for eid, route in routes.items():
        pair = pairs[eid]
        count = len(pair["source_switch_node_ids"])
        route_radius = options.stroke_width/2
        bank_radius = (count-1)*lane_pitch/2+max_normal/2+options.switch_gap
        points = [Point(*p) for p in route["points"]]
        for p in points:
            xcoords.add(p.x); ycoords.add(p.y)
        for a,b in _segments(points):
            # Keep a visible straight span between successive trunk bends.
            minimum_span = 2*route_radius+options.route_clearance
            if a.y == b.y:
                xconstraints.append((a.x,b.x,minimum_span))
                horizontal_bands.append((a.y,min(a.x,b.x),max(a.x,b.x),route_radius,
                                         tuple(route["station_ids"]),eid))
            else:
                yconstraints.append((a.y,b.y,minimum_span))
                vertical_bands.append((a.x,min(a.y,b.y),max(a.y,b.y),route_radius,
                                       tuple(route["station_ids"]),eid))
        # Reserve the shared trunk port's tangent clearance at the allocation.
        for endpoint,neighbor,fid in ((points[0],points[1],route["feeder_node_ids"][0]),
                                      (points[-1],points[-2],route["feeder_node_ids"][1])):
            box=node_box_by_id[fid]
            reserve=route_radius+options.route_clearance
            if endpoint.y == neighbor.y:
                yconstraints.extend(((box.y,endpoint.y,reserve),(endpoint.y,box.bottom,reserve)))
            else:
                xconstraints.extend(((box.x,endpoint.x,reserve),(endpoint.x,box.right,reserve)))
        index = chosen[eid]
        a,b = points[index],points[index+1]
        horizontal = a.y == b.y
        if horizontal:
            horizontal_bands.append((a.y,min(a.x,b.x),max(a.x,b.x),bank_radius,
                                     tuple(route["station_ids"]),eid))
        else:
            vertical_bands.append((a.x,min(a.y,b.y),max(a.y,b.y),bank_radius,
                                   tuple(route["station_ids"]),eid))
        resolutions = pair_symbols[eid].values()
        axis_size = max((r.definition.width if horizontal else r.definition.height)*options.glyph_scale
                        for r in resolutions)
        rail_distance = max(options.bank_half_span,axis_size/2+options.bank_margin)
        required = 2*(rail_distance+options.bank_margin+route_radius)
        (xconstraints if horizontal else yconstraints).append(
            (a.x if horizontal else a.y, b.x if horizontal else b.y, required))
        bank_info[eid] = {"segment_index":index,"horizontal":horizontal,
                          "route_radius":route_radius,"bank_radius":bank_radius,
                          "required_axis_span":required,"rail_distance":rail_distance}

    def overlaps(a,b,c,d):
        # Touching projections still need clearance around their corners.
        return max(a,c) <= min(b,d)+1e-8
    # Trunk/bank separation is local: coordinates need extra distance only
    # where their occupied projections overlap on the other axis.
    for bands,constraints in ((vertical_bands,xconstraints),(horizontal_bands,yconstraints)):
        for i,(coord,lo,hi,radius,_,_) in enumerate(bands):
            for other,lo2,hi2,radius2,_,_ in bands[i+1:]:
                if coord != other and overlaps(lo,hi,lo2,hi2):
                    constraints.append((coord,other,radius+radius2+options.route_clearance))
    node_boxes=[_side_rect(box) for region in routed_geometry["regions"] for box in region["nodes"].values()]
    region_boxes=[(region["station_id"],_side_rect(region["bounds"])) for region in routed_geometry["regions"]]
    for coord,lo,hi,radius,stations,_ in vertical_bands:
        for box in node_boxes:
            if overlaps(lo,hi,box.y,box.bottom):
                if coord < box.x: xconstraints.append((coord,box.x,radius+options.route_clearance))
                elif coord > box.right: xconstraints.append((box.right,coord,radius+options.route_clearance))
        for sid,box in region_boxes:
            if sid not in stations and overlaps(lo,hi,box.y,box.bottom):
                if coord < box.x: xconstraints.append((coord,box.x,radius+options.route_clearance))
                elif coord > box.right: xconstraints.append((box.right,coord,radius+options.route_clearance))
    for coord,lo,hi,radius,stations,_ in horizontal_bands:
        for box in node_boxes:
            if overlaps(lo,hi,box.x,box.right):
                if coord < box.y: yconstraints.append((coord,box.y,radius+options.route_clearance))
                elif coord > box.bottom: yconstraints.append((box.bottom,coord,radius+options.route_clearance))
        for sid,box in region_boxes:
            if sid not in stations and overlaps(lo,hi,box.x,box.right):
                if coord < box.y: yconstraints.append((coord,box.y,radius+options.route_clearance))
                elif coord > box.bottom: yconstraints.append((box.bottom,coord,radius+options.route_clearance))
    xmap = _axis_map(xcoords, xconstraints)
    ymap = _axis_map(ycoords, yconstraints)
    focus_id = routed_geometry.get("focus_station_id")
    focus_region = next((r for r in routed_geometry["regions"] if r["station_id"] == focus_id),None)
    if focus_region is None:
        raise ValueError("expanded geometry has no focus region")
    focus_box = _transform_rect(focus_region["bounds"],xmap,ymap)
    dx = focus_box["x"]+focus_box["width"]/2
    dy = focus_box["y"]+focus_box["height"]/2
    xmap = {key:value-dx for key,value in xmap.items()}
    ymap = {key:value-dy for key,value in ymap.items()}

    regions = []
    for region in routed_geometry["regions"]:
        row = deepcopy(region)
        row["bounds"] = _transform_rect(region["bounds"], xmap, ymap)
        row["node_allocation_bounds"] = {fid:_transform_rect(box,xmap,ymap) for fid,box in region["nodes"].items()}
        row["nodes"] = {}
        for fid,box in region["nodes"].items():
            row["nodes"][fid] = {"x":xmap[box["x"]+box["width"]/2]-box["width"]/2,
                                 "y":ymap[box["y"]+box["height"]/2]-box["height"]/2,
                                 "width":box["width"],"height":box["height"]}
        if "components" in row:
            for component in row["components"]:
                component["bounds"] = _transform_rect(component["bounds"],xmap,ymap)
        regions.append(row)

    # The invisible allocation contains only this feeder's short leads. Its
    # actual symbol keeps the text-driven dimensions from the local layout.
    leads = {}
    # Short leads use the same configurable routing preferences as pair
    # trunks. Keep only expansion clearance local to this stage.
    lead_values = {**routed_geometry["resolved_routing_options"],
                   "clearance":options.route_clearance,"batch_results":[]}
    for region in regions:
        for fid,body_dict in region["nodes"].items():
            body = _side_rect(body_dict)
            old = node_box_by_id[fid]
            requests = {}
            for eid,route in routes.items():
                if fid not in route["feeder_node_ids"]:continue
                side_index = route["feeder_node_ids"].index(fid)
                anchor = route["ports"][side_index]
                original = Point(**anchor["point"])
                outer = Point(xmap[original.x],ymap[original.y])
                side = anchor["side"]
                if side in ("E","W"):
                    start = Point(body.right if side=="E" else body.x, body.y+(original.y-old.y))
                    vx,vy=(1,0) if side=="E" else (-1,0)
                else:
                    start = Point(body.x+(original.x-old.x),body.bottom if side=="S" else body.y)
                    vx,vy=(0,1) if side=="S" else (0,-1)
                distance = options.route_clearance*1.5
                requests[eid] = (PortAnchor(fid,eid,side,start,Point(start.x+vx*distance,start.y+vy*distance)),
                    PortAnchor("allocation:"+fid,eid,side,outer,Point(outer.x-vx*distance,outer.y-vy*distance)))
            paths = _route_batch({fid:body},requests,_side_rect(region["node_allocation_bounds"][fid]),lead_values)
            for eid,path in paths.items():leads[fid,eid] = path

    switches = []
    expanded_edges = []
    pair_expansions = []
    for eid in sorted(routes):
        pair, route = pairs[eid], routes[eid]
        base = [Point(xmap[float(x)],ymap[float(y)]) for x,y in route["points"]]
        index = chosen[eid]
        horizontal = bank_info[eid]["horizontal"]
        switch_rows = []
        edge_rows = []
        for ordinal, switch_id in enumerate(pair["source_switch_node_ids"]):
            node = source_nodes[switch_id]
            resolution = pair_symbols[eid][switch_id]
            count = len(pair["source_switch_node_ids"])
            u,v = base[index],base[index+1]
            bank_offset = (ordinal-(count-1)/2)*lane_pitch
            center = (Point((u.x+v.x)/2,u.y+(1 if v.x>u.x else -1)*bank_offset)
                      if horizontal else Point(u.x-(1 if v.y>u.y else -1)*bank_offset,(u.y+v.y)/2))
            glyph_axis = (resolution.definition.width if horizontal else resolution.definition.height)*options.glyph_scale
            glyph_normal = (resolution.definition.height if horizontal else resolution.definition.width)*options.glyph_scale
            left,right,before,after = _split_at_switch(base,index,center,glyph_axis/2,bank_info[eid]["rail_distance"])
            left = _simplify((*leads[pair["feeder_node_ids"][0],eid],*left))
            right = _simplify((*right,*reversed(leads[pair["feeder_node_ids"][1],eid])))
            glyph = Rect(center.x-(glyph_axis if horizontal else glyph_normal)/2,
                         center.y-(glyph_normal if horizontal else glyph_axis)/2,
                         glyph_axis if horizontal else glyph_normal,
                         glyph_normal if horizontal else glyph_axis)
            attrs = _jsonable(node.attributes)
            switch_row = {"node_id":node.node_id,"raw_id":node.raw_id,"kind":node.kind,
                          "scope":node.scope,"label":node.label,"symbol_key":node.symbol_key,
                          "feeder_id":node.feeder_id,"station_id":node.station_id,
                          "source_row_ids":list(node.source_row_ids),"attributes":attrs,
                          "operating_state":attrs.get("operating_state"),
                          "operating_basis":attrs.get("operating_basis"),
                          "state_assumed":bool(attrs.get("state_defaulted")),
                          "room_id":attrs.get("room_id"),"room_name":attrs.get("room_name"),
                          "pair_edge_id":eid,"ordinal":ordinal,"center":{"x":center.x,"y":center.y},
                          "glyph_bounds":_rect_dict(glyph),"glyph_rotation":0 if horizontal else 90,
                          "symbol":{"symbol_id":resolution.symbol_id,
                                    "definition":resolution.definition.to_metadata(),
                            "fallback_reason":resolution.fallback_reason}}
            incident = [source_edges[x] for x in pair["source_edge_ids"]
                        if x in source_edges and switch_id in (source_edges[x].source,source_edges[x].target)]
            if len(incident) != 2:
                raise ValueError(f"{switch_id}: expected two source edges")
            for edge in incident:
                feeder = edge.target if edge.source == switch_id else edge.source
                if feeder not in pair["feeder_node_ids"]:
                    raise ValueError(f"{edge.edge_id}: endpoint is outside pair")
                side_index = pair["feeder_node_ids"].index(feeder)
                path = left if side_index == 0 else tuple(reversed(right))
                terminal = before if side_index == 0 else after
                feeder_point = path[0]
                if edge.source == switch_id:
                    path = tuple(reversed(path))
                endpoint_points = {
                    feeder:{"x":feeder_point.x,"y":feeder_point.y},
                    switch_id:{"x":terminal.x,"y":terminal.y}}
                edge_row = {"edge_id":edge.edge_id,"source":edge.source,"target":edge.target,
                            "kind":edge.kind,"physical":False,"label":edge.label,
                            "source_row_ids":list(edge.source_row_ids),
                            "evidence_edge_ids":list(edge.evidence_edge_ids),
                            "attributes":_jsonable(edge.attributes),"pair_edge_id":eid,
                            "switch_node_id":switch_id,"feeder_node_id":feeder,
                            "station_ids":list(route["station_ids"]),
                            "points":[[p.x,p.y] for p in path],
                            "endpoint_points":endpoint_points}
                expanded_edges.append(edge_row); edge_rows.append(edge.edge_id)
            switches.append(switch_row); switch_rows.append(switch_id)
        pair_expansions.append({**deepcopy(pair),"guide_physical":False,
                                "guide_drawn_as_electrical_edge":False,
                                "bank":bank_info[eid],"switch_node_ids":switch_rows,
                                "expanded_source_edge_ids":edge_rows})

    all_points = []
    for region in regions:
        b=region["bounds"]; all_points.extend(((b["x"],b["y"]),(b["x"]+b["width"],b["y"]+b["height"])))
    for switch in switches:
        for key in ("glyph_bounds",):
            b=switch[key]; all_points.extend(((b["x"],b["y"]),(b["x"]+b["width"],b["y"]+b["height"])))
    for edge in expanded_edges: all_points.extend(edge["points"])
    occupied = _bounds(all_points)
    extent_x=max((abs(x) for x,y in all_points),default=0)+options.canvas_padding
    extent_y=max((abs(y) for x,y in all_points),default=0)+options.canvas_padding
    bounds = {"x":-extent_x,"y":-extent_y,"width":2*extent_x,"height":2*extent_y}
    result = {"schema_name":"gridsketch.station-switch-expansion","schema_version":"1.0",
              "stage":"expanded_switches","source":deepcopy(routed_geometry.get("source",{})),
              "focus_station_id":routed_geometry.get("focus_station_id"),
              "options":asdict(options),"resolved_options":{**asdict(options),"lane_pitch":lane_pitch,"feeder_lead_gap":lead_gap},
              "feeder_lead_routing":lead_values["batch_results"],
              "region_layout_options":deepcopy(routed_geometry["resolved_options"]),
              "option_schema":option_schema(SwitchExpansionOptions),
              "coordinate_expansion":{"kind":"monotone_axis_constraints",
                                      "x_coordinate_count":len(xmap),"y_coordinate_count":len(ymap)},
              "regions":regions,"feeders":deepcopy(routed_geometry["feeders"]),
              "memberships":deepcopy(routed_geometry.get("memberships",[])),
              "pairs":pair_expansions,"switches":switches,"source_edges":expanded_edges,
              "source_identity":{"switch_node_ids":expected_switches,"edge_ids":expected_edges},
              "bounds":bounds,"occupied_bounds":occupied,
              "totals":{**deepcopy(routed_geometry.get("totals",{})),
                        "expanded_switch_count":len(switches),
                        "expanded_source_edge_count":len(expanded_edges),
                        "drawn_pair_electrical_edge_count":0,
                        "drawn_membership_edge_count":0}}
    from .station_relation_segments import compile_relation_segments
    compiled = compile_relation_segments(expanded_edges)
    result["relation_segments"] = compiled["segments"]
    result["source_edge_segment_ids"] = compiled["source_edge_segment_ids"]
    result["relation_segment_checks"] = compiled["checks"]
    result["totals"]["drawn_relation_segment_count"] = len(compiled["segments"])
    checks = _check_expansion(result)
    result["expansion_checks"] = checks
    width,height=bounds["width"],bounds["height"]
    result["metrics"]={"crossings":checks["proper_crossings"],"length":checks["total_length"],
                       "bends":checks["bend_count"],"area":width*height,
                       "aspect":width/height if height else 1.0,
                       "occupied_area":occupied["width"]*occupied["height"]}
    if not checks["passed"]:
        raise SwitchExpansionError(checks)
    result.update(step5_passed=True,geometric_layout_verified=False,
                  pending=["route_feedback_optimization","formal_labels","formal_renderer_integration"])
    return result
