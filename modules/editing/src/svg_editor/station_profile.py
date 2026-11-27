"""Read-only local typography/geometry profile for station insertion.

The returned mapping is accepted directly by :func:`station_layout.plan_bays`.
Only labels with an explicit ``TXT_<owner ObjectID>`` relationship are sampled;
line labels and unowned text never influence the station profile.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from statistics import median
from typing import Mapping

from . import station_layout, station_style, svg_measurement


Point = tuple[float, float]
_CONFIG_PATH = resource_path("modules/editing/src/svg_editor/station_profile.json")


def _config() -> dict[str, object]:
    try:
        value = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"站房局部排版配置无法读取：{exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("站房局部排版配置根节点必须是对象")
    return value


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"站房局部排版参数 {name} 必须是正数")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"站房局部排版参数 {name} 必须是正数")
    return number


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"站房局部排版参数 {name} 必须是正整数")
    return value


def _pair(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"站房局部排版参数 {name} 必须包含两个正数")
    low = _positive_number(value[0], name)
    high = _positive_number(value[1], name)
    if low > high:
        raise ValueError(f"站房局部排版参数 {name} 下限不得大于上限")
    return low, high


def _sample_median(
    samples: list[tuple[float, float, str]],
    radius: float,
    limit: int,
    minimum_samples: int,
) -> float | None:
    nearby = sorted(
        (sample for sample in samples if sample[0] <= radius),
        key=lambda item: (item[0], item[2]),
    )[:limit]
    if len(nearby) < minimum_samples:
        return None
    return float(median(item[1] for item in nearby))


def resolve(doc, point: Point) -> dict[str, float | int]:
    """Return a complete station-layout mapping adapted to nearby typography.

    ``doc`` is only inspected. If either role has too few eligible samples, its
    font and associated geometry retain :func:`station_layout.settings` values.
    """
    if (
        not isinstance(point, tuple)
        or len(point) != 2
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in point)
        or not all(math.isfinite(float(value)) for value in point)
    ):
        raise ValueError("站房局部排版采样点必须是两个有限数")
    target = (float(point[0]), float(point[1]))
    cfg = _config()
    radius = _positive_number(cfg.get("search_radius"), "search_radius")
    limit = _positive_integer(cfg.get("nearest_candidate_limit"), "nearest_candidate_limit")
    minimum_samples = _positive_integer(cfg.get("minimum_samples"), "minimum_samples")
    initial_font_size = _positive_number(cfg.get("initial_font_size"), "initial_font_size")
    scale_bounds = _pair(cfg.get("geometry_scale_bounds"), "geometry_scale_bounds")
    scale_exponent = _positive_number(cfg.get("geometry_scale_exponent"), "geometry_scale_exponent")

    raw_font_bounds = cfg.get("font_size_bounds")
    if not isinstance(raw_font_bounds, Mapping):
        raise ValueError("站房局部排版参数 font_size_bounds 必须是对象")
    font_bounds = {
        role: _pair(raw_font_bounds.get(role), f"font_size_bounds.{role}")
        for role in ("equipment_label", "station_title")
    }
    raw_scaled_keys = cfg.get("scaled_layout_keys")
    if not isinstance(raw_scaled_keys, Mapping):
        raise ValueError("站房局部排版参数 scaled_layout_keys 必须是对象")
    scaled_keys: dict[str, tuple[str, ...]] = {}
    base = station_layout.settings()
    protected = {"label_font_size", "title_font_size", "label_max_units", "line_height_ratio"}
    for role in ("equipment_label", "station_title"):
        values = raw_scaled_keys.get(role)
        if not isinstance(values, list) or any(not isinstance(key, str) for key in values):
            raise ValueError(f"站房局部排版参数 scaled_layout_keys.{role} 必须是字符串数组")
        unknown = sorted(set(values) - set(base))
        if unknown or set(values) & protected:
            raise ValueError(f"站房局部排版缩放键无效：{', '.join(unknown or sorted(set(values) & protected))}")
        scaled_keys[role] = tuple(values)

    excluded = cfg.get("excluded_equipment_owner_layers")
    if not isinstance(excluded, list) or any(not isinstance(layer, str) for layer in excluded):
        raise ValueError("站房局部排版参数 excluded_equipment_owner_layers 必须是字符串数组")
    excluded_layers = {layer.casefold() for layer in excluded}

    by_oid: dict[str, object] = {}
    for record in doc.records.values():
        object_id = record.metadata.get("ObjectID", "")
        if object_id and object_id not in by_oid:
            by_oid[object_id] = record

    parents, rules = station_style._context(doc)
    samples: dict[str, list[tuple[float, float, str]]] = {
        "equipment_label": [],
        "station_title": [],
    }
    for record in doc.records.values():
        label_id = record.metadata.get("ObjectID", "")
        if record.layer.casefold() != "text_layer" or not label_id.startswith("TXT_"):
            continue
        owner = by_oid.get(label_id[4:])
        if owner is None:
            continue
        if owner.is_station:
            role = "station_title"
        elif owner.layer.casefold() in excluded_layers or owner.layer.casefold() == "text_layer":
            continue
        else:
            role = "equipment_label"
        measurement = svg_measurement.label_measurement(
            doc, record, parents, rules, initial_font_size
        )
        if measurement is None:
            continue
        label_point, font_size = measurement
        low, high = font_bounds[role]
        if not low <= font_size <= high:
            continue
        samples[role].append((math.dist(label_point, target), font_size, record.uid))

    resolved_sizes = {
        role: _sample_median(samples[role], radius, limit, minimum_samples)
        for role in samples
    }
    font_keys = {"equipment_label": "label_font_size", "station_title": "title_font_size"}
    result = dict(base)
    for role, font_key in font_keys.items():
        size = resolved_sizes[role]
        if size is None:
            continue
        original = float(base[font_key])
        result[font_key] = size
        scale = min(
            scale_bounds[1],
            max(scale_bounds[0], (size / original) ** scale_exponent),
        )
        for key in scaled_keys[role]:
            result[key] = float(base[key]) * scale
    if resolved_sizes['equipment_label'] is not None:
        minimum_units = _positive_integer(cfg.get('minimum_label_wrap_units'), 'minimum_label_wrap_units')
        # Larger local type should wrap, not widen every bay in proportion.
        result['label_max_units'] = min(base['label_max_units'], max(minimum_units,
            round(base['label_max_units'] * base['label_font_size'] / result['label_font_size'])))
    return result


def device_template(doc, kind, point):
    """Use the nearest equivalent symbol, including simple load-break switches."""
    layer, psr_type=doc._device_spec(kind)
    layers={layer}
    if kind in {'switch','load_switch'}:
        layers.add('LoadBreakSwitch_Layer')
    candidates=[r for r in doc.records.values() if r.bounds and r.layer in layers
                and r.metadata.get('PSRType')==psr_type]
    return min(candidates,key=lambda r:math.dist(r.bounds.center,point)) if candidates else doc._nearest_template(layer,point)


def presentation(doc, point, layout, config, side, half_lengths=None):
    """Reuse the nearby boundary-bus station convention when present.

    Measurements are taken from the source; arbitrary rooms or unmatched
    symbols do not activate this convention. Existing topology is not copied.
    """
    from dataclasses import replace
    from .local_insertion import stroke_radius, text_boxes
    cfg=_config()
    tolerance=_positive_number(cfg.get('boundary_bus_tolerance'),'boundary_bus_tolerance')
    rooms=sorted((r for r in doc.records.values() if r.is_station and r.bounds
                  and math.dist(r.bounds.center,point)<=float(cfg['search_radius'])),
                 key=lambda r:math.dist(r.bounds.center,point))
    for room in rooms:
        b=room.bounds
        if not any(n.tag.rsplit('}',1)[-1] in {'polygon','polyline','rect','line','path'} for n in room.element.iter()):
            continue
        buses=[r for r in doc.records.values() if r.layer=='BusbarSection_Layer' and r.bounds
               and b.contains(r.bounds.center) and r.bounds.width>b.width*.5
               and min(abs(r.bounds.center[1]-b.top),abs(r.bounds.center[1]-b.bottom))<=b.height*tolerance]
        switches=[r for r in doc.records.values() if r.layer in {'LoadBreakSwitch_Layer','CompositeSwitch_Layer'}
                  and r.bounds and b.contains(r.bounds.center) and doc._principal_terminal_pair(r)]
        if not buses or len(switches)<2:
            continue
        bus=min(buses,key=lambda r:min(abs(r.bounds.center[1]-b.top),abs(r.bounds.center[1]-b.bottom)))
        source_top=abs(bus.bounds.center[1]-b.top)<=abs(bus.bounds.center[1]-b.bottom)
        sign=1 if source_top else -1
        centers={r.uid:tuple(sum(p[i] for p in doc._principal_terminal_pair(r))/2 for i in (0,1)) for r in switches}
        xs=sorted(p[0] for p in centers.values())
        spacings=[v-u for u,v in zip(xs,xs[1:]) if v-u>1e-5]
        if not spacings:continue
        pitch=median(spacings)
        offsets=[]
        targets=doc._text_targets()
        parents,rules=station_style._context(doc)
        for uid,target in targets.items():
            if target not in centers:continue
            rec=doc.records[uid]
            boxes=text_boxes(doc,rec,0)
            if not boxes:continue
            left,top,right,bottom=boxes[0]
            # Match the visible caption's baseline and middle anchor.
            size=(bottom-top)/1.3
            center=centers[target]
            offsets.append(((left+right)/2-center[0],(top+size-center[1])*sign))
        label_dx=median(v[0] for v in offsets) if offsets else config['device_gap']
        label_dy=median(v[1] for v in offsets) if offsets else 0.
        widths=[max(station_layout._estimated_text_width(s,config['label_font_size']) for s in lines)
                for lines in layout.label_lines]
        pitch=max(pitch,max(widths)+config['label_font_size']*.2)
        gutter=max(xs[0]-b.left,b.right-xs[-1],max(widths)/2+abs(label_dx))
        bay_xs=tuple(gutter+i*pitch for i in range(len(layout.bay_xs)))
        width=2*gutter+(len(bay_xs)-1)*pitch
        depth=median((v[1]-bus.bounds.center[1])*sign for v in centers.values())
        body_half=max(half_lengths) if half_lengths else 0.
        depth=max(depth,body_half+config['lead_length'])
        bus_inset=abs(bus.bounds.center[1]-(b.top if source_top else b.bottom))
        height=max(b.height,bus_inset+depth+body_half+config['lead_length']+config['border_margin'])
        heads=[r for r in doc.records.values() if r.layer=='Junction_Layer' and r.bounds
               and b.left<=r.bounds.center[0]<=b.right
               and 0<(r.bounds.center[1]-(b.bottom if source_top else b.top))*sign<height*.5]
        exit_gap=median((r.bounds.center[1]-(b.bottom if source_top else b.top))*sign for r in heads) if heads else config['lead_length']
        top=side=='top'
        bus_y=bus_inset if top else height-bus_inset
        device_y=bus_y+depth*(1 if top else -1)
        cable_y=height+exit_gap if top else -exit_gap
        labels=tuple((x+label_dx,device_y+label_dy*(1 if top else -1)) for x in bay_xs)
        result=replace(layout,width=width,height=height,bay_pitch=pitch,bay_xs=bay_xs,
                       bus_y=bus_y,device_y=device_y,cable_y=cable_y,label_positions=labels,
                       label_anchor='middle',bus_xs=(0.,width))
        def style(record):
            node=next(n for n in record.element.iter() if n.tag.rsplit('}',1)[-1] in {'polygon','polyline','rect','line','path'})
            values=station_style._effective(node,parents,rules)
            return {'stroke':values.get('stroke','#FF0000'),'stroke-width':str(stroke_radius(doc,record)*2),'fill':'none'}
        frame_style=style(room)
        bus_style=style(bus)
        # A boundary bus is visually part of the station outline. Do not
        # revive the source class's generic conductor colour over that outline.
        bus_style['stroke']=frame_style['stroke']
        visual={'frame':frame_style,'busbar':bus_style,'wire':dict(bus_style)}
        for uid,target in targets.items():
            if target!=room.uid:continue
            boxes=text_boxes(doc,doc.records[uid],0)
            if boxes:
                _,text_top,_,text_bottom=boxes[0]
                baseline=text_top+(text_bottom-text_top)/1.3
                if baseline<b.top:
                    visual['title_gap']=b.top-baseline
                    break
        return result,visual
    return layout,{}


__all__ = ["device_template", "presentation", "resolve"]
