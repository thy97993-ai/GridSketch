"""Formal station SVG renderer; supplied geometry is never rerouted."""
from html import escape
import json
from collections import defaultdict

from .drawing_rules import estimated_label_text_width
from .relation_switch_style import STATE_LEGEND, relation_state_style, horizontal_relation_switch_markup


def _wrapped_text(text, width, font):
    lines, current = [], ''
    for char in text:
        if current and estimated_label_text_width(current + char, font_size=font) > width:
            lines.append(current)
            current = ''
        current += char
    return lines + ([current] if current else [])


def _crossings(edges):
    # Rejoin collinear atomic pieces for crossing detection. A branch endpoint
    # may split a through-line but must not hide its crossing with another owner.
    intervals = defaultdict(list)
    for edge in edges:
        (x1,y1),(x2,y2) = edge["points"]
        owner = (edge["pair_edge_id"],edge["feeder_node_id"])
        if y1 == y2:
            intervals[(owner,"h",y1)].append((min(x1,x2),max(x1,x2)))
        else:
            intervals[(owner,"v",x1)].append((min(y1,y2),max(y1,y2)))
    horizontal, vertical = [], []
    for (owner,axis,fixed), pieces in sorted(intervals.items()):
        merged = []
        for lo,hi in sorted(pieces):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0],max(hi,merged[-1][1]))
            else:
                merged.append((lo,hi))
        for lo,hi in merged:
            if axis == "h":
                horizontal.append((lo,hi,fixed,owner))
            else:
                vertical.append((fixed,lo,hi,owner))
    for x, lo, hi, eid in vertical:
        for left, right, y, other in horizontal:
            if eid != other and lo < y < hi and left < x < right:
                # Different owners cross without a relationship junction.
                radius = min(2.5, (x-left)/2, (right-x)/2)
                yield x-radius, y, x+radius, y


def render_station_svg(geometry):
    if not geometry.get("step5_passed") or "visible_labels" not in geometry:
        raise ValueError("station SVG requires finalized presentation")
    style=geometry['presentation_options']
    box = geometry["bounds"]
    opt = geometry.get("region_layout_options", {})
    fs, ids = opt.get("font_size", 14), opt.get("id_font_size", 11)
    padding, region_padding = opt.get("node_padding", 7), opt.get("region_padding", 14)
    width, height = max(1, box["width"]), max(1, box["height"])
    stroke = geometry["resolved_options"]["stroke_width"]
    focus=next(r['station_name'] for r in geometry['regions'] if r['is_focus'])
    title=focus+' 全站间馈线联络总图'
    header,footer=72,72
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" data-complete-diagram="{str(geometry.get("step6_passed",False)).lower()}" width="{width:g}" height="{height+header+footer:g}" viewBox="{box["x"]:g} {box["y"]-header:g} {width:g} {height+header+footer:g}">',
        '<title>'+escape(title)+'</title>',
        '<metadata>'+escape(json.dumps({k: geometry[k] for k in ("stage", "source", "totals", "memberships", "switches", "source_edges", "relation_segments", "source_edge_segment_ids", "metrics", "visible_labels", "presentation_checks", "presentation_options")}, ensure_ascii=False))+'</metadata>',
        f'<rect x="{box["x"]:g}" y="{box["y"]-header:g}" width="{width:g}" height="{height+header+footer:g}" fill="white"/>',
        '<g font-family="Microsoft YaHei,Arial,sans-serif">']
    title_font = min(24, 24 * (width-24) / max(1, estimated_label_text_width(title, font_size=24)))
    parts.append(f'<text x="{box["x"]+12:g}" y="{box["y"]-42:g}" font-size="{title_font:g}" font-weight="bold">{escape(title)}</text>')
    subtitle = '站区底纹表示馈线归属；线路表示联络关系，坐标不表示地理位置。'
    views = {s['attributes'].get('state_view', 'catalog') for s in geometry['switches']}
    state_view_label = ('修后计算状态（非现场遥信）' if views == {'effective'}
                        else '目录依据状态（未叠加派生开断）')
    if not views:
        state_view_label = '无可展示联络开关'
    subtitle = state_view_label + '；' + subtitle
    for i, line in enumerate(_wrapped_text(subtitle, width-24, 11)):
        parts.append(f'<text x="{box["x"]+12:g}" y="{box["y"]-25+i*12:g}" font-size="11" fill="#52616b">{escape(line)}</text>')
    for region in geometry["regions"]:
        b = region["bounds"]
        color = style['focus_fill'] if region["is_focus"] else style['external_fill']
        parts.append(f'<rect data-station-id="{escape(region["station_id"],quote=True)}" x="{b["x"]:g}" y="{b["y"]:g}" width="{b["width"]:g}" height="{b["height"]:g}" rx="8" fill="{escape(color,quote=True)}" stroke="{escape(style["region_border"],quote=True)}"/>')
    for edge in geometry["relation_segments"]:
        points = ' '.join(f'{x:g},{y:g}' for x,y in edge["points"])
        owners = escape(json.dumps(edge["source_edge_ids"],ensure_ascii=False),quote=True)
        parts.append(f'<polyline data-segment-id="{escape(edge["segment_id"],quote=True)}" data-source-edge-ids="{owners}" data-pair-id="{escape(edge["pair_edge_id"],quote=True)}" data-feeder-side="{escape(edge["feeder_node_id"],quote=True)}" points="{points}" fill="none" stroke="{escape(style["wire_color"],quote=True)}" stroke-width="{stroke:g}"/>')
    for x1,y1,x2,y2 in _crossings(geometry["relation_segments"]):
        parts.append(f'<g data-crossing="no-electrical-junction"><path d="M{x1:g} {y1:g}H{x2:g}" stroke="white" stroke-width="{stroke+2:g}"/><path d="M{x1:g} {y1:g}H{x2:g}" stroke="{escape(style["wire_color"],quote=True)}" stroke-width="{stroke:g}"/></g>')
    names = {f["node_id"]: f for f in geometry["feeders"]}
    for region in geometry["regions"]:
        b = region["bounds"]
        parts.extend([f'<text x="{b["x"]+region_padding:g}" y="{b["y"]+region_padding+fs:g}" font-size="{fs:g}" font-weight="bold">{escape(region["station_name"])}</text>',
            f'<text x="{b["x"]+region_padding:g}" y="{b["y"]+region_padding+fs+ids+padding:g}" font-size="{ids:g}" fill="#52616b">{escape(region["station_id"])}</text>'])
        for fid, node in sorted(region["nodes"].items()):
            f = names[fid]
            x,y,w,h = (node[k] for k in ("x","y","width","height"))
            parts.extend([f'<g data-feeder-id="{escape(fid,quote=True)}">',
                f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="4" fill="white" stroke="#455a64"/>',
                f'<text x="{x+w/2:g}" y="{y+padding+fs:g}" font-size="{fs:g}" text-anchor="middle">{escape(f["name"])}</text>',
                f'<text x="{x+w/2:g}" y="{y+2*padding+fs+ids:g}" font-size="{ids:g}" text-anchor="middle" fill="#52616b">{escape(f["raw_id"])}</text>', '</g>'])
    scale = geometry["resolved_options"]["glyph_scale"]
    state_names = {"assumed_closed": "默认合位", "closed": "合位", "open": "分位"}
    for switch in geometry["switches"]:
        c, definition = switch["center"], switch["symbol"]["definition"]
        x,y = c["x"], c["y"]
        w = definition["width"]*scale
        state = switch["operating_state"]
        color, glyph_state = relation_state_style(switch['attributes'])
        state_label = switch['attributes'].get('operating_state_label') or (
            "默认合位" if switch["state_assumed"] else state_names.get(state,state))
        title = f'{switch["label"]} / {switch["raw_id"]}；{state_label}；{switch.get("room_name") or "站房未解析"}；依据：{switch.get("operating_basis")}'
        parts.append(f'<g data-switch-id="{escape(switch["node_id"],quote=True)}" data-operating-state="{escape(str(state),quote=True)}" data-state-defaulted="{str(switch["state_assumed"]).lower()}" data-state-color="{color}" data-glyph-style="shared-relation-switch" transform="translate({x:g} {y:g}) rotate({switch["glyph_rotation"]:g})" color="{color}" fill="none" stroke="currentColor"><title>{escape(title)}</title>')
        parts.append(horizontal_relation_switch_markup(switch['symbol_key'],color,glyph_state,w))
        parts.append('</g>')
    for label in geometry['visible_labels']:
        o=label['origin']; font=label['font_size']
        parts.append(f'<g data-label-for="{escape(label["node_id"],quote=True)}" transform="translate({o["x"]:g} {o["y"]:g}) rotate({label["rotation"]})" font-size="{font:g}" fill="{escape(style["text_color"],quote=True)}" stroke="white" stroke-width="{style["text_halo"]:g}" stroke-linejoin="round" paint-order="stroke">')
        for i,line in enumerate(label['lines']):
            parts.append(f'<text x="1" y="{font+i*(font+label["line_gap"]):g}">{escape(line)}</text>')
        parts.append('</g>')
    lx,ly=box['x']+14,box['y']+height+20
    natural_width=sum(38+estimated_label_text_width(row[3],font_size=12) for row in STATE_LEGEND)
    compact=natural_width>width-28
    for i,(state,defaulted,color,caption) in enumerate(STATE_LEGEND):
        x=lx if compact else lx+sum(38+estimated_label_text_width(row[3],font_size=12) for row in STATE_LEGEND[:i])
        y=ly-12+i*15 if compact else ly
        parts.append(f'<g data-state-legend="{state}-{str(defaulted).lower()}" transform="translate({x+12:g} {y:g})">'+horizontal_relation_switch_markup('1705',color,state,24)+'</g>')
        parts.append(f'<text x="{x+30:g}" y="{y+4:g}" fill="{color}" font-size="12">{caption}</text>')
    legend = '交叉处跨线不连接；汇线表示共有联络关系，不代表实体母线或电缆。'
    for i, line in enumerate(_wrapped_text(legend, width-28, 9 if compact else 11)):
        parts.append(f'<text x="{lx:g}" y="{ly+(34 if compact else 26)+i*10:g}" font-size="{9 if compact else 11}" fill="#52616b">{escape(line)}</text>')
    parts.append('</g></svg>')
    return '\n'.join(parts)
