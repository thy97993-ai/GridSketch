"""Step 3: measured ownership regions on one canvas, with bounded search.

Direction seeds are hypotheses; their coarse planarity never gates geometry.
All coordinates are drawing coordinates, not geography or electrical vertices.
"""
from copy import deepcopy
from dataclasses import asdict, replace
from html import escape
import json
from math import log, sqrt

from .station_region_layout import layout_station_regions, _intersects
from .station_region_options import RegionLayoutOptions, RegionPlacementOptions, option_schema


def center(box):
    return box["x"] + box["width"]/2, box["y"] + box["height"]/2


def envelope(boxes):
    x = min(b["x"] for b in boxes)
    y = min(b["y"] for b in boxes)
    return {"x": x, "y": y,
            "width": max(b["x"]+b["width"] for b in boxes)-x,
            "height": max(b["y"]+b["height"] for b in boxes)-y}


def centered_canvas(occupied):
    rx=max(abs(occupied["x"]),abs(occupied["x"]+occupied["width"]))
    ry=max(abs(occupied["y"]),abs(occupied["y"]+occupied["height"]))
    return {"x":-rx,"y":-ry,"width":2*rx,"height":2*ry}


def _translate(region, x, y):
    r = deepcopy(region)
    dx, dy = x-r["bounds"]["x"], y-r["bounds"]["y"]
    for b in [r["bounds"], *r["nodes"].values(), *(c["bounds"] for c in r["components"])]:
        b["x"] += dx
        b["y"] += dy
    r["coordinate_system"] = "global"
    return r


def _place(local, sides, orders, gaps, vertical_first):
    by_id = {r["station_id"]: r for r in local["regions"]}
    focus = by_id[local["focus_station_id"]]
    b = focus["bounds"]
    result = [_translate(focus, -b["width"]/2, -b["height"]/2)]
    # First opposite strips may extend beyond the center. The second pair is
    # placed beyond their envelope, so corner regions cannot collide.
    for side in (("E", "W", "N", "S") if vertical_first else ("N", "S", "E", "W")):
        ids = orders[side]
        if not ids:
            continue
        horizontal = side in ("N", "S")
        axis = "width" if horizontal else "height"
        total = sum(by_id[s]["bounds"][axis] for s in ids) + gaps[side]*(len(ids)-1)
        cursor = -total/2
        bound = envelope([r["bounds"] for r in result])
        for sid in ids:
            region = by_id[sid]
            w, h = region["bounds"]["width"], region["bounds"]["height"]
            if side == "N": x, y = cursor, bound["y"]-gaps[side]-h
            elif side == "S": x, y = cursor, bound["y"]+bound["height"]+gaps[side]
            elif side == "W": x, y = bound["x"]-gaps[side]-w, cursor
            else: x, y = bound["x"]+bound["width"]+gaps[side], cursor
            result.append(_translate(region, x, y))
            cursor += region["bounds"][axis]+gaps[side]
    return result


def place_station_regions(analysis, *, layout_options=None, options=None):
    options = options or RegionPlacementOptions()
    layout_options = layout_options or RegionLayoutOptions()
    base = layout_station_regions(analysis, options=layout_options)
    variants = [base]
    if layout_options.preferred_aspect_ratio is None:
        for ratio in (layout_options.compact_aspect_limit, 1/layout_options.compact_aspect_limit, 1.0):
            if len(variants) >= options.geometry_variant_limit: break
            variants.append(layout_station_regions(analysis, options=replace(layout_options, preferred_aspect_ratio=ratio)))
    pitch = options.lane_pitch or base["resolved_options"]["port_pitch"]
    minimum_gap = options.region_gap or base["resolved_options"]["component_gap"]
    owner = {f["node_id"]: f["station_id"] for f in analysis["feeders"]}
    focus_id = analysis["focus_station_id"]
    directions = analysis["direction_search"]["candidates"]
    best = None
    evaluated = 0
    # Interleave dimensions with directions, so a small budget still considers
    # several directions rather than exhausting one arbitrary geometric seed.
    for flip in (False, True):
      for vertical_first in (False, True):
       for direction in directions:
        for vi, local in enumerate(variants):
            if evaluated >= options.candidate_budget: break
            sides = direction["primary_sides"]
            focus = next(r for r in local["regions"] if r["is_focus"])
            contacts = {s: [] for s in sides}
            loads = dict.fromkeys("NESW", 0)
            for pair in analysis["pairs"]:
                a, b = pair["feeder_node_ids"]
                for u, v in ((a,b),(b,a)):
                    if owner[u] in sides and owner[u] != owner[v]:
                        loads[sides[owner[u]]] += 1
                        if owner[v] == focus_id:
                            contacts[owner[u]].append(center(focus["nodes"][v]))
            orders = {}
            for side in "NESW":
                axis = 0 if side in "NS" else 1
                def key(sid):
                    values = contacts[sid]
                    return (sum(p[axis] for p in values)/max(1,len(values)), sid)
                orders[side] = sorted((s for s in sides if sides[s] == side), key=key, reverse=flip)
            gaps = {s: max(minimum_gap, (loads[s]+1)*pitch+2*base["resolved_options"]["region_padding"]) for s in "NESW"}
            regions = _place(local, sides, orders, gaps, vertical_first)
            bounds = centered_canvas(envelope([r["bounds"] for r in regions]))
            nodes = {f: b for r in regions for f,b in r["nodes"].items()}
            distance = sum(sum(abs(x-y) for x,y in zip(center(nodes[p["feeder_node_ids"][0]]), center(nodes[p["feeder_node_ids"][1]]))) for p in analysis["pairs"])
            occupied = sum(r["bounds"]["width"]*r["bounds"]["height"] for r in regions)
            area = bounds["width"]*bounds["height"]/max(1,occupied)
            length = distance/max(1,len(analysis["pairs"]))/sqrt(max(1,occupied))
            ratio = bounds["width"]/bounds["height"]
            aspect = (abs(log(ratio/options.preferred_aspect_ratio)) if options.preferred_aspect_ratio else
                      max(0,abs(log(ratio))-log(layout_options.compact_aspect_limit)))
            score = options.area_weight*area+options.length_weight*length+options.aspect_weight*aspect
            evaluated += 1
            if best is None or score < best[0]:
                best = score, local, regions, bounds, {"primary_sides": sides, "side_orders": orders,
                    "channel_widths": gaps, "side_pair_loads": loads, "geometry_variant": vi,
                    "first_strips": "EW" if vertical_first else "NS", "area_cost": area,
                    "length_cost": length, "aspect_cost": aspect, "manhattan_length_estimate": distance}
    score, local, regions, bounds, selected = best
    collisions = [(a["station_id"],b["station_id"]) for i,a in enumerate(regions) for b in regions[i+1:] if _intersects(a["bounds"],b["bounds"])]
    if collisions: raise ValueError(f"region overlap: {collisions}")
    return {**local, "stage": "global_regions", "regions": regions, "bounds": bounds,
            "occupied_bounds":envelope([r["bounds"] for r in regions]),
            "placement": {**selected, "score": score, "evaluated_count": evaluated,
                          "score_semantics": "geometry_and_manhattan_proxy_not_actual_routes"},
            "placement_options": asdict(options), "placement_option_schema": option_schema(RegionPlacementOptions),
            "resolved_placement_options": {**asdict(options), "lane_pitch": pitch, "region_gap": minimum_gap},
            "step3_passed": True, "global_placement_verified": True, "geometric_layout_verified": False,
            "pending": ["port_coordinates", "orthogonal_routes", "route_feedback_optimization", "switch_expansion", "formal_renderer_integration"]}


def render_station_region_preview(geometry):
    """One continuous canvas for all regions; contains no membership wires."""
    b = geometry["bounds"]
    opt = geometry["resolved_options"]
    fs, ids, p = opt["font_size"], opt["id_font_size"], opt["node_padding"]
    margin = 2*fs
    names = {f["node_id"]: f for f in geometry["feeders"]}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{b["width"]+2*margin:g}" height="{b["height"]+2*margin:g}" viewBox="{b["x"]-margin:g} {b["y"]-margin:g} {b["width"]+2*margin:g} {b["height"]+2*margin:g}">',
             '<metadata>'+escape(json.dumps({k:geometry[k] for k in ("stage","source","totals","pairs","memberships","route_demands")},ensure_ascii=False))+'</metadata>',
             '<rect x="-100000" y="-100000" width="200000" height="200000" fill="white"/>',
             '<g font-family="Microsoft YaHei,Arial,sans-serif">']
    for r in geometry["regions"]:
        x,y,w,h = (r["bounds"][k] for k in ("x","y","width","height"))
        color = "#edf4f8" if r["is_focus"] else "#f4f6ee"
        parts.extend([f'<g data-station-id="{escape(r["station_id"],quote=True)}">',
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="8" fill="{color}" stroke="#9bb4c4"/>',
            f'<text x="{x+opt["region_padding"]:g}" y="{y+opt["region_padding"]+fs:g}" font-size="{fs:g}" font-weight="bold">{escape(r["station_name"])}</text>',
            f'<text x="{x+opt["region_padding"]:g}" y="{y+opt["region_padding"]+fs+ids+p:g}" font-size="{ids:g}" fill="#52616b">{escape(r["station_id"])}</text>', '</g>'])
    segments=[]
    overlays=[]
    pairs={p["edge_id"]:p for p in geometry["pairs"]}
    for route in geometry.get("routes",[]):
        points = " ".join(f"{x:g},{y:g}" for x,y in route["points"])
        count=pairs[route["edge_id"]]["switch_count"]
        title=' — '.join(names[f]["name"] for f in route["feeder_node_ids"])+f'；{count} 个开关来源'
        parts.append(f'<polyline data-pair-id="{escape(route["edge_id"],quote=True)}" data-switch-count="{count}" points="{points}" fill="none" stroke="#344f65" stroke-width="1.5"><title>{escape(title)}</title></polyline>')
        for (x1,y1),(x2,y2) in zip(route["points"],route["points"][1:]):
            for a,b,c,d in segments:
                if y1==y2 and a==c and min(x1,x2)<a<max(x1,x2) and min(b,d)<y1<max(b,d):
                    radius=min(3.0,abs(a-x1)/2,abs(a-x2)/2)
                    overlays.append((a-radius,y1,a+radius,y1))
                elif x1==x2 and b==d and min(y1,y2)<b<max(y1,y2) and min(a,c)<x1<max(a,c):
                    radius=min(3.0,abs(b-y1)/2,abs(b-y2)/2)
                    overlays.append((x1,b-radius,x1,b+radius))
            segments.append((x1,y1,x2,y2))
    for x1,y1,x2,y2 in overlays:
        parts.append(f'<g data-crossing="no-electrical-junction"><path d="M {x1:g} {y1:g} L {x2:g} {y2:g}" stroke="white" stroke-width="4"/><path d="M {x1:g} {y1:g} L {x2:g} {y2:g}" stroke="#344f65" stroke-width="1.5"/></g>')
    for r in geometry["regions"]:
      for fid, box in sorted(r["nodes"].items()):
        f=names[fid]
        x,y,w,h=(box[k] for k in ("x","y","width","height"))
        parts.extend([f'<g data-feeder-id="{escape(fid,quote=True)}">',
          f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="4" fill="white" stroke="#455a64"/>',
          f'<text x="{x+w/2:g}" y="{y+p+fs:g}" text-anchor="middle" font-size="{fs:g}">{escape(f["name"])}</text>',
          f'<text x="{x+w/2:g}" y="{y+2*p+fs+ids:g}" text-anchor="middle" font-size="{ids:g}" fill="#52616b">{escape(f["raw_id"])}</text>', '</g>'])
    parts.append('</g></svg>')
    return '\n'.join(parts)
