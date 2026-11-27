"""Step 2: local feeder geometry and measured ownership regions.

Every region has its own coordinate system. Global placement, physical drawing
ports and relationship routes belong to later stages. No electrical edge is
created from containment. All original pair identities remain in the result.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict
from html import escape
from math import ceil, log, sqrt
from statistics import median

import networkx as nx

from .station_region_options import RegionLayoutOptions, option_schema


def _text_width(text, size):
    # Conservative em bounds for the preview's CJK/Latin font stack. The browser
    # check remains necessary; these are estimates, not font shaping metrics.
    return sum(size * (0.5 if c.isspace() else 1.0) for c in text)


def _resolved_geometry(analysis, options):
    fs = max(options.font_size, options.id_font_size)
    values = asdict(options)
    defaults = {"node_padding": fs, "port_pitch": fs, "node_gap": fs * 2,
                "region_padding": fs * 2}
    for name, value in defaults.items():
        if values[name] is None:
            values[name] = value
    degrees = defaultdict(int)
    for pair in analysis["pairs"]:
        for fid in pair["feeder_node_ids"]:
            degrees[fid] += 1
    sizes = {}
    for feeder in analysis["feeders"]:
        fid = feeder["node_id"]
        p = values["node_padding"]
        label_width = _text_width(feeder["name"], options.font_size)
        id_width = _text_width(feeder["raw_id"], options.id_font_size)
        # Reserve capacity around the four sides without assigning a side yet.
        port_span = ceil(degrees[fid] / 4) * values["port_pitch"]
        width = max(label_width + 2*p, id_width + 2*p, port_span + 2*p,
                    options.node_min_width or 0)
        height = max(options.font_size + options.id_font_size + 3*p,
                     port_span + 2*p, options.node_min_height or 0)
        sizes[fid] = {"width": width, "height": height, "label_width": label_width,
                      "id_width": id_width, "port_demand": degrees[fid]}
    if values["component_gap"] is None:
        values["component_gap"] = max(values["node_gap"], median([s["height"] for s in sizes.values()] or [fs]))
    return values, sizes


def _spine(graph):
    if graph.number_of_edges() >= len(graph):
        cycles = nx.cycle_basis(graph, root=min(graph))
        cycle = min(cycles, key=lambda c: (-len(c), tuple(sorted(c))))
        start = cycle.index(min(cycle))
        cycle = cycle[start:] + cycle[:start]
        reverse = [cycle[0], *reversed(cycle[1:])]
        return tuple(min(cycle, reverse)), True
    # Exact longest shortest path on these station-scale connected components.
    paths = nx.all_pairs_shortest_path(graph)
    longest = ()
    for _, targets in paths:
        for path in targets.values():
            canonical = min(tuple(path), tuple(reversed(path)))
            if (-len(canonical), canonical) < (-len(longest), longest):
                longest = canonical
    return longest, False


def _component_template(component, pair_lookup, sizes, gap):
    graph = nx.Graph()
    graph.add_nodes_from(sorted(component["feeder_node_ids"]))
    for pid in component["internal_pair_edge_ids"]:
        graph.add_edge(*pair_lookup[pid]["feeder_node_ids"])
    spine, is_cycle = _spine(graph)
    children = defaultdict(list)
    seen = set(spine)
    queue = deque(spine)
    # This forest determines coordinates only. All non-tree edges are retained
    # in internal_pair_edge_ids, including chords of multicycle components.
    while queue:
        node = queue.popleft()
        for other in sorted(graph[node]):
            if other not in seen:
                seen.add(other)
                children[node].append(other)
                queue.append(other)
    leaves = {}
    order = list(spine)
    for node in order:
        order.extend(children[node])
    for node in reversed(order):
        leaves[node] = max(1, sum(leaves[v] for v in children[node]))
    pitch_x = max(sizes[f]["width"] for f in graph) + gap
    pitch_y = max(sizes[f]["height"] for f in graph) + gap
    positions = {}

    def forest(root, left, y, direction):
        work = [(root, left, y)]
        while work:
            node, begin, level = work.pop()
            positions[node] = (begin + (leaves[node]-1)/2, level)
            cursor = begin
            for child in children[node]:
                work.append((child, cursor, level + direction))
                cursor += leaves[child]

    if is_cycle:
        split = ceil(len(spine)/2)
        rows = (spine[:split], tuple(reversed(spine[split:])))
        row_width = max(sum(leaves[v] for v in row) for row in rows)
        for row_index, row in enumerate(rows):
            cursor = (row_width-sum(leaves[v] for v in row))/2
            for node in row:
                forest(node, cursor, row_index*2, -1 if row_index == 0 else 1)
                cursor += leaves[node]
    else:
        cursor = 0
        for node in spine:
            forest(node, cursor, 0, 1)
            cursor += leaves[node]
    return {"component_id": component["component_id"], "shape_kind": component["shape_kind"],
            "cycle_rank": component["cycle_rank"], "spine_node_ids": spine,
            "spine_is_cycle": is_cycle,
            "internal_pair_edge_ids": list(component["internal_pair_edge_ids"]),
            "grid_positions": positions, "pitch_x": pitch_x, "pitch_y": pitch_y}


def _orient(template, sizes, orientation):
    points = {}
    for fid, (x, y) in template["grid_positions"].items():
        if orientation == "vertical":
            x, y = y, x
        # Text and symbols stay upright when the structure changes direction.
        points[fid] = (x*template["pitch_x"], y*template["pitch_y"])
    min_x = min(x-sizes[f]["width"]/2 for f, (x, _) in points.items())
    min_y = min(y-sizes[f]["height"]/2 for f, (_, y) in points.items())
    boxes = {f: {"x": x-sizes[f]["width"]/2-min_x,
                 "y": y-sizes[f]["height"]/2-min_y,
                 "width": sizes[f]["width"], "height": sizes[f]["height"]}
             for f, (x, y) in points.items()}
    return {"template": template, "orientation": orientation, "nodes": boxes,
            "width": max(b["x"]+b["width"] for b in boxes.values()),
            "height": max(b["y"]+b["height"] for b in boxes.values())}


def _packing_score(width, height, occupied_area, options):
    area_cost = width*height/max(1, occupied_area)
    if options.preferred_aspect_ratio is None:
        # Within the configurable compact range, use area rather than imposing
        # one invented ideal aspect ratio on every station.
        aspect_cost = max(0, abs(log(width/height))-log(options.compact_aspect_limit))
    else:
        aspect_cost = abs(log((width/height)/options.preferred_aspect_ratio))
    return options.area_weight*area_cost + options.aspect_weight*aspect_cost


def _pack(variants, options, gap, title_width, title_height, padding):
    if not variants:
        return {"placements": [], "width": title_width+2*padding, "height": title_height+2*padding,
                "evaluated_count": 1, "score": 0.0}
    occupied = sum(min(v["width"]*v["height"] for v in group) for group in variants)
    max_width = max(min(v["width"] for v in group) for group in variants)
    max_total = sum(max(v["width"] for v in group)+gap for group in variants)-gap
    # Deterministic width sweep with a strictly configurable evaluation budget.
    targets = [sqrt(occupied*(options.preferred_aspect_ratio or 1.0)), max_width, max_total]
    count = options.packing_search_budget
    if count > 1:
        targets.extend(max_width+(max_total-max_width)*i/(count-1) for i in range(count))
    targets = list(dict.fromkeys(max(max_width, w) for w in targets))[:count]
    best = None
    for target in targets:
        x = y = row_height = used_width = 0.0
        placements = []
        for group in variants:
            candidates = []
            for variant in group:
                nx_, ny_, rh = x, y, row_height
                if nx_ and nx_+variant["width"] > target:
                    nx_, ny_, rh = 0.0, y+row_height+gap, 0.0
                w = max(used_width, nx_+variant["width"], title_width)
                h = ny_+max(rh, variant["height"])
                score = _packing_score(w+2*padding, h+title_height+2*padding, occupied, options)
                candidates.append((score, variant["orientation"], nx_, ny_, rh, variant))
            _, _, px, py, row_height, chosen = min(candidates, key=lambda v: v[:2])
            placements.append((chosen, px+padding, py+padding+title_height))
            used_width = max(used_width, px+chosen["width"])
            x, y = px+chosen["width"]+gap, py
            row_height = max(row_height, chosen["height"])
        width = max(used_width, title_width)+2*padding
        height = y+row_height+title_height+2*padding
        score = _packing_score(width, height, occupied, options)
        candidate = {"placements": placements, "width": width, "height": height,
                     "score": score, "evaluated_count": len(targets)}
        if best is None or (score, width*height, width) < (best["score"], best["width"]*best["height"], best["width"]):
            best = candidate
    return best


def _intersects(a, b):
    return (a["x"] < b["x"]+b["width"] and b["x"] < a["x"]+a["width"]
            and a["y"] < b["y"]+b["height"] and b["y"] < a["y"]+a["height"])


def layout_station_regions(analysis, *, options=None):
    """Return local region geometry; never select global station directions."""
    if analysis.get("schema_version") != "2.0":
        raise ValueError("step 2 requires current region analysis schema 2.0")
    options = options or RegionLayoutOptions()
    resolved, sizes = _resolved_geometry(analysis, options)
    pair_lookup = {p["edge_id"]: p for p in analysis["pairs"]}
    templates = {c["component_id"]: _component_template(c, pair_lookup, sizes, resolved["node_gap"])
                 for c in analysis["components"]}
    orientations = ("horizontal", "vertical") if options.component_orientation == "auto" else (options.component_orientation,)
    regions = []
    checks = []
    for region in analysis["regions"]:
        variants = [[_orient(templates[cid], sizes, direction) for direction in orientations] for cid in region["component_ids"]]
        variants.sort(key=lambda g: (-min(v["width"]*v["height"] for v in g), g[0]["template"]["component_id"]))
        title_width = max(_text_width(region["station_name"], options.font_size), _text_width(region["station_id"], options.id_font_size))
        title_height = options.font_size+options.id_font_size+resolved["node_padding"]*2
        packed = _pack(variants, options, resolved["component_gap"], title_width, title_height, resolved["region_padding"])
        nodes, components = {}, []
        for variant, dx, dy in packed["placements"]:
            boxes = {f: {**b, "x": b["x"]+dx, "y": b["y"]+dy} for f, b in variant["nodes"].items()}
            nodes.update(boxes)
            t = variant["template"]
            components.append({"component_id": t["component_id"], "shape_kind": t["shape_kind"],
                "cycle_rank": t["cycle_rank"], "orientation": variant["orientation"],
                "spine_node_ids": t["spine_node_ids"], "spine_is_cycle": t["spine_is_cycle"],
                "internal_pair_edge_ids": t["internal_pair_edge_ids"],
                "bounds": {"x": dx, "y": dy, "width": variant["width"], "height": variant["height"]}})
        ids = sorted(nodes)
        overlaps = [(a, b) for i, a in enumerate(ids) for b in ids[i+1:] if _intersects(nodes[a], nodes[b])]
        padding = resolved["region_padding"]
        outside = [f for f, b in nodes.items() if b["x"] < padding or b["y"] < padding+title_height
                   or b["x"]+b["width"] > packed["width"]-padding+1e-8
                   or b["y"]+b["height"] > packed["height"]-padding+1e-8]
        expected_pairs = {p for c in components for p in c["internal_pair_edge_ids"]}
        actual_pairs = {p["edge_id"] for p in analysis["pairs"] if p["station_ids"] == [region["station_id"]]*2}
        passed = not overlaps and not outside and set(ids) == set(region["feeder_node_ids"]) and expected_pairs == actual_pairs
        checks.append({"station_id": region["station_id"], "node_overlaps": overlaps,
                       "outside_region": outside, "step2_passed": passed})
        regions.append({"station_id": region["station_id"], "station_name": region["station_name"],
                        "is_focus": region["is_focus"], "coordinate_system": "region_local",
                        "bounds": {"x": 0.0, "y": 0.0, "width": packed["width"], "height": packed["height"]},
                        "title_height": title_height, "nodes": nodes, "components": components,
                        "packing_evaluated_count": packed["evaluated_count"], "packing_score": packed["score"]})
    result = {"schema_name": "gridsketch.station-region-geometry", "schema_version": "1.0", "stage": "local_regions",
              "source": analysis["source"], "focus_station_id": analysis["focus_station_id"],
              "totals": analysis["totals"], "requested_options": asdict(options), "resolved_options": resolved,
              "option_schema": option_schema(RegionLayoutOptions), "text_measurement": "conservative_em_estimate",
              "automatic_option_basis": "font sizes, label bounds, incident pair counts and evaluated packing candidates",
              "regions": regions, "pairs": analysis["pairs"], "route_demands": analysis["route_demands"],
              "memberships": analysis["memberships"], "feeders": analysis["feeders"], "node_sizes": sizes,
              "checks": checks, "step2_passed": all(c["step2_passed"] for c in checks),
              "global_placement_verified": False, "geometric_layout_verified": False,
              "pending": ["global_region_placement", "port_coordinates", "orthogonal_routes", "switch_expansion"]}
    if not result["step2_passed"]:
        raise ValueError(f"local region geometry failed: {checks}")
    return result


def render_region_preview(geometry, station_id):
    """A single local region inspection sheet, not the complete station diagram."""
    region = next(r for r in geometry["regions"] if r["station_id"] == station_id)
    names = {f["node_id"]: f for f in geometry["feeders"]}
    options = geometry["resolved_options"]
    fs, ids, padding = options["font_size"], options["id_font_size"], options["region_padding"]
    width, height = region["bounds"]["width"], region["bounds"]["height"]
    note = "步骤② · 区域内部排布预览（站间位置与联络路线待布局）"
    chars = max(1, int(width/fs))
    note_lines = [note[i:i+chars] for i in range(0, len(note), chars)]
    note_height = fs*1.5*(len(note_lines)+1)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height+note_height:g}" viewBox="0 0 {width:g} {height+note_height:g}">',
        '<rect width="100%" height="100%" fill="white"/>',
        *[f'<text x="0" y="{fs*1.5*(i+1):g}" font-size="{fs:g}" fill="#52616b">{escape(line)}</text>' for i, line in enumerate(note_lines)],
        f'<g transform="translate(0,{note_height:g})" font-family="Microsoft YaHei,Arial,sans-serif">',
        f'<rect x="1" y="1" width="{width-2:g}" height="{height-2:g}" rx="8" fill="#edf4f8" stroke="#9bb4c4"/>',
        f'<text x="{padding:g}" y="{padding+fs:g}" font-size="{fs:g}" font-weight="bold">{escape(region["station_name"])}</text>',
        f'<text x="{padding:g}" y="{padding+fs+ids+options["node_padding"]:g}" font-size="{ids:g}" fill="#52616b">{escape(station_id)}</text>']
    for fid, box in sorted(region["nodes"].items()):
        f = names[fid]
        x, y, w, h = (box[k] for k in ("x", "y", "width", "height"))
        p = options["node_padding"]
        parts.extend((f'<g data-feeder-id="{escape(fid, quote=True)}">',
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="4" fill="white" stroke="#455a64"/>',
            f'<text x="{x+w/2:g}" y="{y+p+fs:g}" text-anchor="middle" font-size="{fs:g}">{escape(f["name"])}</text>',
            f'<text x="{x+w/2:g}" y="{y+p*2+fs+ids:g}" text-anchor="middle" font-size="{ids:g}" fill="#52616b">{escape(f["raw_id"])}</text>', '</g>'))
    parts.append('</g></svg>')
    return '\n'.join(parts)
