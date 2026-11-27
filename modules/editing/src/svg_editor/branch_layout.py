"""Station-aware branch planning. No SVG mutations until a plan is accepted."""
import json
import math
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled


class BranchLayoutUnavailable(ValueError):
    """All geometrically valid candidates in this bounded pass were rejected."""


def settings():
    values = json.loads(resource_path("modules/editing/src/svg_editor/branch_layout.json").read_text(encoding='utf-8'))
    if not isinstance(values.get('external_clearance'), (int, float)) or isinstance(values['external_clearance'], bool) or not math.isfinite(values['external_clearance']) or values['external_clearance'] <= 0:
        raise ValueError('external_clearance 必须是正数')
    if type(values.get('max_expansion_bays')) is not int or values['max_expansion_bays'] < 1:
        raise ValueError('max_expansion_bays 必须是正整数')
    if type(values.get('max_candidates',160)) is not int or not 8<=values.get('max_candidates',160)<=1000:
        raise ValueError('max_candidates 必须为 8 至 1000 的整数')
    if type(values.get('allow_non_electrical_crossings', False)) is not bool:
        raise ValueError('allow_non_electrical_crossings 必须是布尔值')
    scales=values.get('internal_device_scales',[1.,.85,.7,.55])
    if (not isinstance(scales,list) or not scales or scales[0]!=1.
        or any(type(v) not in (int,float) or not math.isfinite(v) or not .4<=v<=1 for v in scales)
        or any(a<=b for a,b in zip(scales,scales[1:]))):
        raise ValueError('internal_device_scales 必须从 1 开始递减，范围为 0.4 至 1')
    values['internal_device_scales']=scales
    for key in ('external_depth_spacing','external_side_spacing','internal_depth_spacing','bridge_radius'):
        value=values.get(key,1.5)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError(f'{key} 必须是有限正数')
        values[key]=value
    for key,default in (('terminal_depth_steps',[0,1,2,-1,-2]),('terminal_side_steps',[0,-1,1,-2,2]), ('external_depth_steps',[0,-1,-2,1,2]), ('external_side_steps',[0,-1,1,-2,2]), ('internal_depth_steps',[0,1,2])):
        steps=values.get(key,default)
        if not isinstance(steps,list) or not 1<=len(steps)<=9 or any(type(v) is not int or not -4<=v<=4 for v in steps):
            raise ValueError(f'{key} 必须包含 1 至 9 个 [-4,4] 范围内的整数')
        values[key]=steps
    from .station_layout import settings as station_settings
    shared = station_settings()
    for key in ('device_gap', 'lead_length', 'bay_pitch', 'border_margin'):
        values[key] = shared[key]
    # A bay reserves width for its label as well as the electrical symbol.
    values['bay_pitch'] = max(values['bay_pitch'], 2 * (shared['device_gap'] + shared['label_max_units'] * shared['label_font_size'] + shared['border_margin']))
    return values


def owner_station(doc, origin):
    explicit = origin.metadata.get('OwnerStation', '')
    if explicit:
        owner = doc.record_for_alias(explicit)
        if owner and owner.is_station:
            return owner
        raise ValueError('母线的站房归属引用无效')
    owners = [r for r in doc.records.values() if r.is_station and r.bounds
              and origin.uid in doc.station_members(r.uid)]
    if len(owners) > 1:
        raise ValueError('母线位于多个站房中，请先明确所属站房：' + '、'.join(r.display_name for r in owners))
    return owners[0] if owners else None


def inward_direction(origin, station, doc=None):
    horizontal = origin.bounds.width >= origin.bounds.height
    a, b = origin.bounds.center, station.bounds.center
    if doc is not None:
        # Follow this bus's leads only, stopping at the first equipment. Room
        # centre can move after expansion and is not evidence of bay direction.
        members = doc.station_members(station.uid)
        adjacency = doc.topology_adjacency(include_virtual=False)
        pending = list(adjacency.get(origin.uid, ()))
        seen = {origin.uid}
        sides = []
        equipment_layers = {'compositeswitch_layer', 'loadbreakswitch_layer',
                            'breaker_layer', 'disconnector_layer', 'powertransformer_layer'}
        while pending:
            uid = pending.pop()
            if uid in seen:
                continue
            seen.add(uid)
            record = doc.records.get(uid)
            if record is None:
                continue
            layer = record.layer.lower()
            if layer in equipment_layers:
                if uid in members and record.bounds:
                    delta = record.bounds.center[1 if horizontal else 0] - a[1 if horizontal else 0]
                    if abs(delta) > 1e-6:
                        sides.append(1 if delta > 0 else -1)
            elif layer in {'connline_layer', 'junction_layer'}:
                pending.extend(adjacency.get(uid, ()))
        if sides and sum(sides):
            sign = 1.0 if sum(sides) > 0 else -1.0
            return (0.0, sign) if horizontal else (sign, 0.0)
    if horizontal:
        return (0.0, 1.0 if a[1] <= b[1] else -1.0)
    return (1.0 if a[0] <= b[0] else -1.0, 0.0)


@dataclass
class BranchPlan:
    point: tuple
    centers: list
    bounds: object
    internal: int
    endpoint: tuple | None = None
    tail: list | None = None
    connections: list | None = None
    line_updates: dict | None = None
    label_positions: list | None = None
    crossings: list | None = None
    device_scale: float = 1.
    label_config: dict | None = None
    terminal_label_position: tuple | None = None
    label_moves: tuple = ()
    tangent: tuple | None = None

    def __iter__(self):
        return iter((self.point,self.centers,self.bounds,self.internal))


def _planned_label_shapes(text, point, label_cfg):
    """Mirror the station-label renderer's per-line text footprints."""
    from .station_layout import wrap_label
    size=label_cfg['label_font_size'];spacing=size*label_cfg['line_height_ratio']
    result=[]
    for index,line in enumerate(wrap_label(text,label_cfg['label_max_units'])):
        width=max(.65,sum(1. if unicodedata.east_asian_width(char) in 'WF' else .65 for char in line))*size
        x,y=point[0],point[1]+index*spacing
        result.append((x,y-size,x+width,y+size*.3))
    return result


def _is_station_boundary_port(doc, record, station, members):
    """Recognize a station's own local port beyond its rectangular frame.

    Local junction/marker/connection references may lead back to an in-station
    device.  Feeder lines are a hard traversal boundary: they must not make a
    remote station look locally owned.
    """
    local_layers={'connline_layer','junction_layer','other_layer'}
    ignored_layers={'text_layer','background_layer'}
    if record.layer.lower() not in {'junction_layer','other_layer'}:
        return False
    station_aliases=set(station.aliases)
    station_aliases.add(doc._object_id(station))
    found_local_device=False
    found_foreign_device=False
    stack=[record];seen=set()
    while stack:
        current=stack.pop()
        if current.uid in seen:
            continue
        seen.add(current.uid)
        owner=str(current.metadata.get('OwnerStation','')).strip()
        if owner and owner not in station_aliases:
            resolved=doc.record_for_alias(owner)
            if resolved is None or resolved.uid!=station.uid:
                return False
        for ref in current.refs:
            peer=doc.record_for_alias(ref)
            if peer is None:
                return False
            if peer.uid in seen:
                continue
            layer=peer.layer.lower()
            if layer=='aclinesegment_layer':
                continue
            if layer in local_layers:
                stack.append(peer)
                continue
            if layer in ignored_layers:
                continue
            peer_owner=str(peer.metadata.get('OwnerStation','')).strip()
            if peer_owner and peer_owner not in station_aliases:
                resolved=doc.record_for_alias(peer_owner)
                if resolved is None or resolved.uid!=station.uid:
                    return False
            if peer.uid in members or peer.uid==station.uid:
                found_local_device=True
            else:
                found_foreign_device=True
    return found_local_device and not found_foreign_device


def _crossing_envelopes_clear(markers, obstacles_by_record, extra_boxes, margin):
    """Reserve the visible arch, rather than only its straight logical wire."""
    from .crossings import envelopes
    from .local_geometry import overlaps
    for marker in markers:
        shapes=envelopes([marker],margin)
        if any(overlaps(a,b) for a in shapes for b in extra_boxes):
            return False
        for record,boxes in obstacles_by_record:
            if record.uid in marker['other']:
                authorized=SimpleNamespace(aliases=record.aliases,refs=list(record.aliases),
                    contact_distance=marker['r']*math.sqrt(2)+.06)
                boxes=contact_obstacles(record,boxes,authorized,(marker['x'],marker['y']))
            if any(overlaps(a,b) for a in shapes for b in boxes):
                return False
    return True


def plan(doc, origin, station, tangent, devices, lengths, cfg, station_device_count=None):
    from .model import Bounds
    from .local_insertion import record_obstacles, text_boxes, route, settings as route_settings, SearchBudgetError
    from .local_geometry import overlaps, blocked, wire_boxes
    from . import local_labels
    expected=inward_direction(origin,station,doc)
    if tangent != expected:
        raise ValueError('指定方向朝向站房外部；请使用自动方向或朝向站房内部')
    vertical=bool(tangent[1]);axis_index=0 if vertical else 1
    bus,old=origin.bounds,station.bounds
    lower,upper=(bus.left,bus.right) if vertical else (bus.top,bus.bottom)
    cross=bus.center[1] if vertical else bus.center[0]
    internal=len(devices) if station_device_count is None else station_device_count
    cfg=dict(cfg)
    if internal==len(devices):
        cfg['_allow_crossings']=False
        cfg['allow_non_electrical_crossings']=False
        if '_base_layout' not in cfg:
            cfg['_base_layout']={key:cfg.get(key) for key in
                ('device_gap','lead_length','label_clearance','label_config')}
            cfg['_base_lengths']=list(lengths)
        scale=cfg.get('internal_device_scales',[1.,.85,.7,.55])[cfg.get('_scale_index',0)]
        cfg['device_scale']=scale
        lengths=[value*scale for value in cfg['_base_lengths']]
        for key in ('device_gap','lead_length','label_clearance'):
            if cfg['_base_layout'].get(key) is not None:cfg[key]=cfg['_base_layout'][key]*scale
        cfg['label_config']=dict(cfg['_base_layout'].get('label_config') or {})
        if 'label_font_size' in cfg['label_config']:
            cfg['label_config']['label_font_size']*=scale
    margin,lead=cfg['border_margin'],cfg['lead_length']
    rcfg=route_settings();clearance=rcfg['obstacle_margin']
    members=doc.station_members(station.uid)
    protected_labels={uid for uid,target in doc._text_targets().items() if target in members}
    title_oid='TXT_'+doc._object_id(station)
    title_uids={r.uid for r in doc.records.values()
                if r.layer.lower()=='text_layer' and r.metadata.get('ObjectID')==title_oid}
    boundary_port_cache={}
    def is_boundary_port(record):
        if record.uid not in boundary_port_cache:
            boundary_port_cache[record.uid]=_is_station_boundary_port(
                doc,record,station,members)
        return boundary_port_cache[record.uid]
    obstacles_by_record=[(r,record_obstacles(doc,r,clearance)) for r in doc.records.values()
                         if r.uid not in {origin.uid,station.uid}]
    movable=[]
    if cfg.get('_reflow_existing'):
        for record,boxes in obstacles_by_record:
            peers=[doc.record_for_alias(ref) for ref in record.refs]
            if (record.layer=='ConnLine_Layer' and len(peers)==2 and all(peers)
                and all(p.metadata.get('BranchOrigin')==doc._object_id(origin) for p in peers)
                and any(p.metadata.get('BranchRole')=='OpenEnd' for p in peers)):
                movable.append(record)
        obstacles_by_record=[(r,bs) for r,bs in obstacles_by_record if r not in movable]
    obstacles=[b for _,boxes in obstacles_by_record for b in boxes]
    solid_obstacles=[b for record,boxes in obstacles_by_record
                     if record.layer.lower()!='text_layer' for b in boxes]
    def spatial_index(boxes):
        ordered=sorted(boxes,key=lambda box:box[0])
        return ordered,[box[0] for box in ordered]
    obstacle_index=spatial_index(obstacles)
    solid_index=spatial_index(solid_obstacles)
    def intersects_any(shapes,index):
        ordered,lefts=index
        for shape in shapes:
            for obstacle in ordered[:bisect_right(lefts,shape[2])]:
                if obstacle[2]<=shape[0] or obstacle[3]<=shape[1] or obstacle[1]>=shape[3]:
                    continue
                if overlaps(shape,obstacle):
                    return True
        return False
    symbols={n.get('id'):n for n in doc.tree.getroot().iter() if n.get('id')}
    from . import station_layout
    label_cfg=station_layout.settings(cfg.get('label_config'))
    device_probe_cache={}
    def rect(b):return (b.left,b.top,b.right,b.bottom)
    def device_probe(item,center):
        key=item['device_type'],center
        if key not in device_probe_cache:
            layer,psr=doc._device_spec(item['device_type'])
            group,terminal=doc._new_oriented_device_group(
                layer,'__probe__','__probe__',item['object_name'],psr,[],center,tangent,
                template=cfg.get('device_templates',{}).get(item['device_type']),scale=cfg.get('device_scale',1.))
            device_probe_cache[key]=(rect(doc._bounds(group,symbols)),terminal)
        return device_probe_cache[key]
    def text_shapes(group):
        return text_boxes(doc,SimpleNamespace(element=group,bounds=doc._bounds(group,symbols)),0.)
    cursor=lead;distances=[]
    edge=(old.bottom if tangent[1]>0 else old.top) if vertical else (old.right if tangent[0]>0 else old.left)
    for i,half in enumerate(lengths):
        if i==internal:
            cursor=max(cursor,abs(edge-cross)+cfg['external_clearance'])
        cursor+=half;distances.append(cursor);cursor+=half+cfg['device_gap']
    span=cfg['bay_pitch']*cfg['max_expansion_bays']
    candidates={lower+margin,upper-margin,(lower+upper)/2}
    # Sample empty intervals and obstacle boundaries instead of only a pitch.
    boundaries={lower,upper}
    for _,boxes in obstacles_by_record:
        for b in boxes:
            if b[axis_index+2]<lower-span or b[axis_index]>upper+span:
                continue
            other=1-axis_index
            if b[other+2]<cross-span or b[other]>cross+span:
                continue
            boundaries.update((b[axis_index],b[axis_index+2]))
    ordered=sorted(boundaries)
    # Reserve the whole column, including its labels, at each obstacle edge.
    # An axis at an obstacle edge is insufficient when a transformer or label
    # extends sideways beyond that axis.
    column_shapes=[]
    for item,distance in zip(devices,distances):
        center=(0.,cross+tangent[1]*distance) if vertical else (cross+tangent[0]*distance,0.)
        body,_=device_probe(item,center)
        label_point=(center[0]+cfg['device_gap'],center[1]) if vertical else (center[0],center[1]+cfg['device_gap'])
        column_shapes.extend([body,*_planned_label_shapes(item['object_name'],label_point,label_cfg)])
    column_low=min(b[axis_index] for b in column_shapes)
    column_high=max(b[axis_index+2] for b in column_shapes)
    for boundary in ordered:
        candidates.update((boundary-column_high-clearance, boundary-column_low+clearance))
    for a,b in zip(ordered,ordered[1:]):
        candidates.add((a+b)/2)
    for v in ordered:
        candidates.update((v+margin,v-margin,v+cfg['device_gap']+cfg.get('label_clearance',margin),
                           v-cfg['device_gap']-cfg.get('label_clearance',margin)))
    for step in range(1,cfg['max_expansion_bays']+1):
        candidates.update((lower-step*cfg['bay_pitch'],upper+step*cfg['bay_pitch']))
    # Deduplicate near-identical coordinates and preserve coverage of both
    # expansion sides; a dense cluster at the bus centre must not consume the
    # entire candidate budget.
    ordered_candidates=sorted(a for a in candidates if lower-span<=a<=upper+span)
    spaced=[]
    for axis in ordered_candidates:
        if not spaced or axis-spaced[-1]>=max(clearance,.05):spaced.append(axis)
    limit=cfg.get('max_candidates',160)
    if len(spaced)>limit:
        spaced=[spaced[round(i*(len(spaced)-1)/(limit-1))] for i in range(limit)]
    candidates=sorted(spaced,key=lambda a:(max(lower-a,0,a-upper),abs(a-bus.center[axis_index]),a))
    if (internal==len(devices) and not cfg.get('_allow_height_growth')
        and distances[-1]+lengths[-1]+margin>abs(edge-cross)+1e-6):
        candidates=[]
    termination=cfg.get('termination',{'kind':'open_end'})
    kind=termination.get('kind','open_end');best=None;diagnostics={}
    for axis in candidates:
        variants = [(depth,side) for depth in cfg.get("external_depth_steps",[0,-1,-2,1,2]) for side in cfg.get("external_side_steps",[0,-1,1,-2,2])] if internal<len(devices) else [(depth,0) for depth in cfg.get('internal_depth_steps',[0,1,2])]
        for external_depth,external_side in variants:
            point=(axis,cross) if vertical else (cross,axis)
            centers=[(point[0]+tangent[0]*d,point[1]+tangent[1]*d) for d in distances]
            if internal==len(devices):
                centers=[(x+tangent[0]*external_depth*cfg.get('internal_depth_spacing',1.5),y+tangent[1]*external_depth*cfg.get('internal_depth_spacing',1.5)) for x,y in centers]
            for i in range(internal,len(centers)):
                x,y=centers[i]
                centers[i]=(x+tangent[0]*external_depth*cfg.get('external_depth_spacing',1.5)+(external_side*cfg.get('external_side_spacing',1.5) if vertical else 0),
                            y+tangent[1]*external_depth*cfg.get('external_depth_spacing',1.5)+(0 if vertical else external_side*cfg.get('external_side_spacing',1.5)))
            bodies=[];labels=[];ports=[];internal_shapes=[];label_positions=[]
            for item,center in zip(devices,centers):
                body,terminal=device_probe(item,center);bodies.append(body);ports.append(terminal)
            label_failed=False
            for i,(item,center,body) in enumerate(zip(devices,centers,bodies)):
                default=(center[0]+cfg['device_gap'],center[1]) if vertical else (center[0],center[1]+cfg['device_gap'])
                initial=_planned_label_shapes(item['object_name'],default,label_cfg)
                width=max(box[2] for box in initial)-min(box[0] for box in initial)
                height=max(box[3] for box in initial)-min(box[1] for box in initial)
                points=[
                    default,
                    (body[2]+margin,center[1]),
                    (body[0]-margin-width,center[1]),
                    (center[0]-width/2,body[3]+margin+.35),
                    (center[0]-width/2,body[1]-margin-.35),
                ]
                selected=None;fallback=None
                for label_point in points:
                    probe=_planned_label_shapes(item['object_name'],label_point,label_cfg)
                    if intersects_any(probe,solid_index):continue
                    if any(overlaps(a,b) for a in probe for b in [*bodies,*labels]):continue
                    if fallback is None:fallback=label_point,probe
                    if not intersects_any(probe,obstacle_index):
                        selected=label_point,probe
                        break
                if selected is None:selected=fallback
                if selected is None:
                    label_failed=True
                    break
                label_point,probe=selected
                label_positions.append(label_point)
                labels.extend(probe)
                if i<internal:internal_shapes.extend([body,*probe])
            if label_failed:continue
            shapes=[*bodies,*labels]
            # Prefer an untouched drawing. A second bounded pass may relocate
            # only obstructing labels after the candidate clears all non-text
            # geometry.
            if cfg.get('_allow_label_moves'):
                if internal==len(devices) and any(
                    overlaps(a,b) for r,boxes in obstacles_by_record if r.uid in protected_labels
                    for a in shapes for b in boxes):continue
                if intersects_any(shapes,solid_index):continue
            elif intersects_any(shapes,obstacle_index):
                continue
            # New symbols and labels must not hide one another either.
            if any(overlaps(a,b) for a in labels for b in bodies):continue
            if any(overlaps(a,b) for i,a in enumerate(labels) for b in labels[i+1:]):continue
            if cfg.get('_allow_label_moves'):
                try:
                    candidate_obstacles_by_record,label_moves=local_labels.avoid_shapes(
                        doc,shapes,obstacles_by_record,clearance)
                except ValueError:
                    continue
            else:
                candidate_obstacles_by_record,label_moves=obstacles_by_record,()
            candidate_obstacles=[b for _,boxes in candidate_obstacles_by_record for b in boxes]
            expansion=[rect(old),*( (b[0]-margin,b[1]-margin,b[2]+margin,b[3]+margin) for b in internal_shapes)]
            expanded=Bounds(min(b[0] for b in expansion),min(b[1] for b in expansion),
                            max(b[2] for b in expansion),max(b[3] for b in expansion))
            # The bus-side border stays against the bus, as in existing rooms.
            # Only actual geometry crossing that border requires growth there.
            if internal==len(devices):
                tight=[rect(old),*internal_shapes]
                if tangent[1]>0:expanded=Bounds(expanded.left,min(b[1] for b in tight),expanded.right,expanded.bottom)
                elif tangent[1]<0:expanded=Bounds(expanded.left,expanded.top,expanded.right,max(b[3] for b in tight))
                elif tangent[0]>0:expanded=Bounds(min(b[0] for b in tight),expanded.top,expanded.right,expanded.bottom)
                else:expanded=Bounds(expanded.left,expanded.top,max(b[2] for b in tight),expanded.bottom)
            if internal==len(devices) and not cfg.get('_allow_height_growth'):
                if vertical and (expanded.top<old.top-1e-6 or expanded.bottom>old.bottom+1e-6):continue
                if not vertical and (expanded.left<old.left-1e-6 or expanded.right>old.right+1e-6):continue
            if expanded.top<old.top-1e-6 and title_uids:
                try:
                    candidate_obstacles_by_record,title_moves=local_labels.titles_above_frame(
                        title_uids,rect(expanded),candidate_obstacles_by_record,shapes,clearance)
                except ValueError:continue
                label_moves=(*label_moves,*title_moves)
                candidate_obstacles=[b for _,boxes in candidate_obstacles_by_record for b in boxes]
            if any(overlaps(rect(expanded),b) for b in bodies[internal:]):continue
            if any(overlaps(rect(expanded),b) and not overlaps(rect(old),b)
                   and not is_boundary_port(r)
                   for r,bs in candidate_obstacles_by_record if r.uid not in members and r.layer.lower() not in {'connline_layer','aclinesegment_layer'} for b in bs):continue
            score=(expanded.width*expanded.height-old.width*old.height,abs(axis-bus.center[axis_index]))
            if best is not None and score>=best[0]:break
            line_updates={};reflow_obstacles=[]
            bus_ends = expanded_bus_points(origin.bounds, old, expanded, point, vertical)
            bus_obstacles = wire_boxes(bus_ends, max(clearance,cfg.get('bridge_radius',.18)+.06))
            connections=[(point,ports[0][0]),*((ports[i][1],ports[i+1][0]) for i in range(len(ports)-1))]
            if any(blocked(a,b,o) for a,b in connections[:internal] for o in labels):continue
            connection_paths=[]
            for index,(a,b) in enumerate(connections):
                # Station-internal segments stay aligned. External segments use
                # endpoint leads and obstacle-aware orthogonal routing.
                if index<internal:
                    if any(blocked(a,b,o) for o in candidate_obstacles):break
                    connection_paths.append([a,b]);continue
                base_obstacles=[*candidate_obstacles,*bus_obstacles,*reflow_obstacles,*labels,*(w for path in connection_paths for w in wire_boxes(path,clearance)),*(body for j,body in enumerate(bodies) if j not in {index-1,index})]
                path=None
                for fraction in (1.,.5,.25,.125):
                    leave=(a[0]+tangent[0]*lead*fraction,a[1]+tangent[1]*lead*fraction)
                    arrive=(b[0]-tangent[0]*lead*fraction,b[1]-tangent[1]*lead*fraction)
                    if any(blocked(p,q,o) for p,q in [(a,leave),(arrive,b)] for o in base_obstacles):continue
                    route_obstacles=[*base_obstacles,*(bodies[j] for j in {index-1,index} if 0<=j<len(bodies))]
                    pad=cfg['external_clearance']
                    region=(min(leave[0],arrive[0])-pad,min(leave[1],arrive[1])-pad,
                            max(leave[0],arrive[0])+pad,max(leave[1],arrive[1])+pad)
                    if index<internal:
                        region=(max(region[0],expanded.left+clearance),max(region[1],expanded.top+clearance),
                                min(region[2],expanded.right-clearance),min(region[3],expanded.bottom-clearance))
                    path=route(leave,arrive,route_obstacles,region,rcfg['max_grid_nodes'],bend_penalty=rcfg['bend_penalty'],diagnostics=diagnostics)
                    if path is not None:break
                if path is None:break
                connection_paths.append(doc._clean_polyline([a,*path,b]))
            if len(connection_paths)!=len(connections):continue
            # Check only the newly extended part of the bus, preserving its joins.
            bus_ends = expanded_bus_points(origin.bounds, old, expanded, point, vertical)
            bus_blocked = False
            for old_end, new_end, sign in ((lower,bus_ends[0][axis_index],-1),(upper,bus_ends[1][axis_index],1)):
                if abs(new_end-old_end)<1e-9:continue
                start_axis=old_end+sign*min(clearance*2,abs(new_end-old_end)/2)
                bus_start=(start_axis,cross) if vertical else (cross,start_axis)
                bus_end=(new_end,cross) if vertical else (cross,new_end)
                if any(blocked(bus_start,bus_end,o) for o in candidate_obstacles):
                    bus_blocked=True
                    break
            if bus_blocked:continue
            score=(expanded.width*expanded.height-old.width*old.height,abs(axis-bus.center[axis_index]))
            if best is not None and score>=best[0]:continue
            if kind=='existing':
                query=str(termination.get('target','')).strip()
                if not query:raise ValueError('分支末端缺少既有连接目标')
                last=ports[-1][1]
                target=doc._connection_target_record(doc.resolve_edit_target(query),last)
                if target.uid==origin.uid:raise ValueError('分支起点和末端不能是同一个图元')
                end=doc._record_connection_point(target,last)
                if cfg.get('_allow_label_moves'):
                    planned_contact=SimpleNamespace(
                        uid='__planned_branch__',layer='__planned__',display_name='新增支路')
                    protected=[*shapes,*(wire for path in connection_paths
                                         for wire in wire_boxes(path,clearance))]
                    try:
                        adjusted,contact_moves=local_labels.clear_contact(
                            doc,end,[*candidate_obstacles_by_record,(planned_contact,protected)],clearance)
                    except ValueError:
                        continue
                    contact_obstacles_by_record=adjusted[:-1]
                else:
                    contact_obstacles_by_record,contact_moves=candidate_obstacles_by_record,()
                label_moves=(*label_moves,*contact_moves)
                contact=connection_contact_target(doc,target,end)
                linked=[o for r,bs in contact_obstacles_by_record if r.uid!=target.uid
                        for o in contact_obstacles(r,bs,contact,end)]
                from . import crossings
                crossing_records=[(r,contact_obstacles(r,bs,contact,end)) for r,bs in contact_obstacles_by_record if r.uid!=target.uid]
                if cfg.get('_allow_crossings'):linked=crossings.traversable(linked,cfg.get('bridge_radius',.18))
                linked.extend([*bus_obstacles,*shapes,*(w for p in connection_paths for w in wire_boxes(p,clearance))])
                routed=None;markers=[]
                for fraction in (1.,.5,.25,.125):
                    escape=(last[0]+tangent[0]*lead*fraction,last[1]+tangent[1]*lead*fraction)
                    if any(blocked(last,escape,o) for o in linked if o not in bodies):continue
                    pad=rcfg['station_clearance']
                    region=(min(escape[0],end[0])-pad,min(escape[1],end[1])-pad,
                            max(escape[0],end[0])+pad,max(escape[1],end[1])+pad)
                    tail=route(escape,end,linked,region,rcfg['max_grid_nodes'],bend_penalty=rcfg['bend_penalty'],diagnostics=diagnostics)
                    if tail:
                        proposed=doc._clean_polyline([last,*tail])
                        markers=crossings.detect(proposed,crossing_records,cfg.get('bridge_radius',.18)) if cfg.get('_allow_crossings') else []
                        if markers is None:continue
                        if not _crossing_envelopes_clear(markers,crossing_records,shapes,clearance):continue
                        routed=proposed;break
                if routed is None:continue
                candidate=BranchPlan(point,centers,expanded,internal,end,routed)
                candidate.crossings=markers
                active_obstacles=linked
                active_obstacles_by_record=contact_obstacles_by_record
            else:
                from . import crossings
                last=ports[-1][1]
                escapes=[(last[0]+tangent[0]*lead*f,last[1]+tangent[1]*lead*f) for f in (1.,.5,.25,.125)]
                escape=next((p for p in escapes if not any(blocked(last,p,o) for o in [*candidate_obstacles,*labels])
                             and not any(blocked(p,p,o) for o in shapes)),None)
                if escape is None:continue
                connection_obstacles=[*reflow_obstacles,*(w for path in connection_paths for w in wire_boxes(path,clearance))]
                bound_edge=(expanded.bottom if tangent[1]>0 else expanded.top) if vertical else (expanded.right if tangent[0]>0 else expanded.left)
                depth=max(abs(bound_edge-cross)+cfg['external_clearance'],distances[-1]+lengths[-1]+lead)
                routed=None;markers=[]
                near_exit=(abs(bound_edge-cross)+max(cfg.get('terminal_clearance',.1)+clearance,lead*.5)-depth)/cfg['external_clearance']
                for depth_step in [near_exit,*cfg.get('terminal_depth_steps',[0,1,2,-1,-2])]:
                    extra_depth=depth_step*cfg['external_clearance']
                    for side_step in cfg.get('terminal_side_steps',[0,-1,1,-2,2]):
                        offset=side_step*cfg['bay_pitch']
                        end=(point[0]+tangent[0]*(depth+extra_depth)+(offset if vertical else 0),
                             point[1]+tangent[1]*(depth+extra_depth)+(0 if vertical else offset))
                        if internal<len(devices):
                            end=(escape[0]+tangent[0]*(cfg['external_clearance']+extra_depth)+(offset if vertical else 0),
                                 escape[1]+tangent[1]*(cfg['external_clearance']+extra_depth)+(0 if vertical else offset))
                        if kind=='new_consumer':
                            group=doc._new_energy_consumer_group('__probe__','__probe__',termination.get('object_name',''),[],end)
                            terminal_shapes=[rect(doc._bounds(group,symbols))]
                            label_point=None
                            name=termination.get('object_name','')
                            sample=_planned_label_shapes(name,end,label_cfg)
                            width=max(box[2] for box in sample)-min(box[0] for box in sample)
                            for position in ((end[0]+cfg['device_gap'],end[1]),
                                             (end[0]-cfg['device_gap']-width,end[1]),
                                             (end[0]-width/2,end[1]-cfg['device_gap'])):
                                probe=_planned_label_shapes(name,position,label_cfg)
                                if not any(overlaps(a,b) for a in probe for b in [*candidate_obstacles,*shapes,*connection_obstacles,*terminal_shapes,rect(expanded)]):
                                    label_point=position;terminal_shapes.extend(probe);break
                            if label_point is None:continue
                        else:
                            group=doc._new_cable_head_group('__probe__','__probe__','',[],end,direction=tangent)
                            terminal_shapes=[rect(doc._bounds(group,symbols))]
                        if any(overlaps(a,b) for a in terminal_shapes for b in [*candidate_obstacles,*shapes,*connection_obstacles,rect(expanded)]):continue
                        region=(min(escape[0],end[0])-cfg['external_clearance'],min(escape[1],end[1])-cfg['external_clearance'],
                                max(escape[0],end[0])+cfg['external_clearance'],max(escape[1],end[1])+cfg['external_clearance'])
                        tail_obstacles=(crossings.traversable([*candidate_obstacles,*bus_obstacles],cfg.get('bridge_radius',.18))
                                        if cfg.get('_allow_crossings') else [*candidate_obstacles,*bus_obstacles])
                        tail=route(escape,end,[*tail_obstacles,*shapes,*connection_obstacles,*terminal_shapes[1:]],region,rcfg['max_grid_nodes'],bend_penalty=rcfg['bend_penalty'],diagnostics=diagnostics)
                        if tail:
                            # The endpoint is an intentional contact, but its label
                            # must not be crossed by the new lead.
                            if any(blocked(a,b,o) for a,b in zip(tail,tail[1:]) for o in terminal_shapes[1:]):continue
                            proposed=doc._clean_polyline([last,*tail])
                            markers=(crossings.detect(proposed,[*candidate_obstacles_by_record,(origin,bus_obstacles)],cfg.get('bridge_radius',.18))
                                     if cfg.get('_allow_crossings') else [])
                            if markers is None:continue
                            if not _crossing_envelopes_clear(markers,candidate_obstacles_by_record,
                                                            [*shapes,*terminal_shapes,*connection_obstacles],clearance):continue
                            routed=(end,proposed);break
                    if routed:break
                if routed is None:continue
                candidate=BranchPlan(point,centers,expanded,internal,*routed)
                if kind=='new_consumer':candidate.terminal_label_position=label_point
                candidate.crossings=markers
                active_obstacles=candidate_obstacles
                active_obstacles_by_record=candidate_obstacles_by_record
            candidate.label_moves=label_moves
            candidate.tangent=tangent
            for record in movable:
                paths=doc.geometry_paths(record.uid)
                if len(paths)!=1 or len(paths[0])<2:break
                old_path=paths[0];a,b=old_path[0],old_path[-1]
                start_dir=doc._unit_vector(a,old_path[1]);end_dir=doc._unit_vector(old_path[-2],b)
                new_wires=[w for path in [*connection_paths,candidate.tail or []] for w in wire_boxes(path,clearance)]
                obstacles_for_line=[*active_obstacles,*shapes,*new_wires,*reflow_obstacles]
                rerouted=None
                for fraction in (1.,.5,.25,.125):
                    leave=(a[0]+start_dir[0]*lead*fraction,a[1]+start_dir[1]*lead*fraction)
                    arrive=(b[0]-end_dir[0]*lead,b[1]-end_dir[1]*lead)
                    # Keep terminal stubs and final arrow orientation unchanged.
                    endpoint_uids={p.uid for ref in record.refs if (p:=doc.record_for_alias(ref))}
                    stub_obstacles=[o for r,bs in active_obstacles_by_record if r.uid not in endpoint_uids for o in bs]+shapes+new_wires+reflow_obstacles
                    if any(blocked(p,q,o) for p,q in [(a,leave),(arrive,b)] for o in stub_obstacles):continue
                    pad=rcfg['station_clearance']
                    region=(min(a[0],b[0])-pad,min(a[1],b[1])-pad,max(a[0],b[0])+pad,max(a[1],b[1])+pad)
                    path=route(leave,arrive,obstacles_for_line,region,rcfg['max_grid_nodes'],bend_penalty=rcfg['bend_penalty'],diagnostics=diagnostics)
                    if path:
                        rerouted=doc._clean_polyline([a,*path,b]);break
                if rerouted is None:break
                line_updates[record.uid]=rerouted
                reflow_obstacles.extend(wire_boxes(rerouted,clearance))
            if len(line_updates)!=len(movable):continue
            candidate.connections=connection_paths
            candidate.device_scale=cfg.get('device_scale',1.)
            candidate.label_config=label_cfg
            candidate.line_updates=line_updates
            candidate.label_positions=label_positions
            if internal==len(devices):return candidate
            if best is None or score<best[0]:best=(score,candidate)
            break
        if best and best[0][0]<1e-8:break
    if best:return best[1]
    if not cfg.get('_allow_label_moves'):
        return plan(doc,origin,station,tangent,devices,lengths,{**cfg,'_allow_label_moves':True},station_device_count)
    if cfg.get('allow_non_electrical_crossings',False) and not cfg.get('_allow_crossings'):
        return plan(doc,origin,station,tangent,devices,lengths,{**cfg,'_allow_crossings':True},station_device_count)
    if not cfg.get('_reflow_existing') and (any(r.metadata.get('BranchOrigin')==doc._object_id(origin)
                                             and r.metadata.get('BranchRole')=='OpenEnd' for r in doc.records.values())):
        return plan(doc,origin,station,tangent,devices,lengths,{**cfg,'_reflow_existing':True},station_device_count)
    if internal==len(devices):
        scale_index=cfg.get('_scale_index',0)
        if scale_index+1<len(cfg.get('internal_device_scales',[1.,.85,.7,.55])):
            return plan(doc,origin,station,tangent,devices,lengths,{**cfg,'_scale_index':scale_index+1},station_device_count)
        if not cfg.get('_allow_height_growth'):
            return plan(doc,origin,station,tangent,devices,lengths,{**cfg,'_scale_index':0,'_allow_height_growth':True},station_device_count)
    if diagnostics.get('budget_exhausted'):raise SearchBudgetError('新增间隔局部寻路达到搜索预算，仍有方案未检查，本次未修改图纸')
    raise BranchLayoutUnavailable('沿既有间隔方向未找到可行的间隔及出线布局；已检查站内空隙和同向有限扩容候选，未向母线另一侧翻转，本次未修改图纸')


def connection_contact_target(doc, target, point):
    """Include the target's short terminal leads, without traversing devices."""
    from .local_insertion import stroke_radius
    aliases=set(target.aliases)
    reach=1.0
    distance=0.
    radius=stroke_radius(doc,target)
    for ref in target.refs:
        peer=doc.record_for_alias(ref)
        if peer is None or peer.layer!='ConnLine_Layer':continue
        paths=doc.geometry_paths(peer.uid)
        if not any(math.dist(p,point)<.05 for path in paths for p in (path[0],path[-1])):continue
        aliases.update(peer.aliases)
        radius=max(radius,stroke_radius(doc,peer))
        distance=max(distance,*(math.dist(p,point) for path in paths for p in path if math.dist(p,point)<=reach))
    return SimpleNamespace(aliases=aliases,refs=target.refs,contact_distance=distance,
                           contact_radius=distance+2*radius+.05)


def contact_obstacles(record, boxes, target, point):
    """Open only a small contact area on wires explicitly linked to the target."""
    from .local_geometry import WireObstacle
    if not record.is_line or not (set(record.refs)&target.aliases or set(target.refs)&record.aliases):
        return boxes
    result=[]
    for box in boxes:
        if not isinstance(box,WireObstacle):
            result.append(box);continue
        a,b=box.start,box.end
        dx,dy=b[0]-a[0],b[1]-a[1]
        length2=dx*dx+dy*dy
        radius=getattr(target,'contact_radius',None)
        if radius is None:
            radius=getattr(target,'contact_distance',0.)+2*box.radius+.05
        if not length2:
            if math.dist(a,point)>radius:result.append(box)
            continue
        ox,oy=a[0]-point[0],a[1]-point[1]
        proj=ox*dx+oy*dy
        discriminant=proj*proj-length2*(ox*ox+oy*oy-radius*radius)
        if discriminant<=0:
            result.append(box);continue
        lo=max(0.,(-proj-math.sqrt(discriminant))/length2)
        hi=min(1.,(-proj+math.sqrt(discriminant))/length2)
        if lo>=hi:
            result.append(box);continue
        at=lambda t:(a[0]+t*dx,a[1]+t*dy)
        if lo>0:result.append(WireObstacle(a,at(lo),box.radius))
        if hi<1:result.append(WireObstacle(at(hi),b,box.radius))
    return result


def verify_materialized(doc, new_uids, ignored, contacts=None):
    """Check the rendered glyph footprints before the transaction is accepted.

    Candidate planning uses templates; this catches a different nearest symbol
    or terminal footprint selected during materialization. Electrical contacts
    with the origin/explicit destination and containment in the owner station
    are exempt, but unrelated obstacles never are.
    """
    from .local_insertion import record_obstacles
    from .local_geometry import overlaps
    new_uids=set(new_uids)
    old=[(record,record_obstacles(doc,record,0.)) for uid,record in doc.records.items()
         if uid not in new_uids and uid not in ignored]
    for uid in new_uids:
        record=doc.records[uid]
        shapes=record_obstacles(doc,record,0.)
        for other,obstacles in old:
            if contacts and uid in contacts:
                target,point=contacts[uid]
                target=connection_contact_target(doc,target,point)
                obstacles=contact_obstacles(other,obstacles,target,point)
            for marker in json.loads(record.element.get('data-editor-crossings','[]')):
                if other.uid in marker['other']:
                    authorized=SimpleNamespace(aliases=other.aliases,refs=list(other.aliases),contact_distance=marker['r']*math.sqrt(2)+.06)
                    obstacles=contact_obstacles(other,obstacles,authorized,(marker['x'],marker['y']))
            if any(overlaps(a,b) for a in shapes for b in obstacles):
                raise ValueError(f'新增图元“{record.display_name}”与“{other.display_name}”的实际绘制范围冲突，本次编辑已回滚')


def expanded_bus_points(bus, old, expanded, point, vertical):
    """Keep the original end insets as the owning station grows along its bus."""
    if vertical:
        return [(min(bus.left + expanded.left-old.left,point[0]),bus.center[1]),
                (max(bus.right + expanded.right-old.right,point[0]),bus.center[1])]
    return [(bus.center[0],min(bus.top + expanded.top-old.top,point[1])),
            (bus.center[0],max(bus.bottom + expanded.bottom-old.bottom,point[1]))]


def replace_outline(doc, record, points, closed=False):
    """Rewrite a simple outline in document coordinates, preserving its metadata/style."""
    from .model import local_name
    shapes = [n for n in record.element.iter() if local_name(n.tag) in {'rect', 'polygon', 'polyline', 'line', 'path'}]
    if len(shapes) != 1:
        raise ValueError(f'“{record.display_name}”不是单一边框/母线，无法安全扩展')
    shape = shapes[0]
    parents = {child: parent for parent in record.element.iter() for child in parent}
    chain, node = [], shape
    while node is not None:
        chain.append(node)
        node = parents.get(node)
    matrix = (1, 0, 0, 1, 0, 0)
    for node in reversed(chain):
        matrix = doc._matrix_multiply(matrix, doc._parse_transform(node.get('transform', '')))
    a, b, c, d, e, f = matrix
    determinant = a * d - b * c
    if abs(determinant) < 1e-12:
        raise ValueError('边框变换不可逆，无法扩展')
    local = [((d * (x-e) - c * (y-f)) / determinant,
              (-b * (x-e) + a * (y-f)) / determinant) for x, y in points]
    for key in ('x', 'y', 'width', 'height', 'rx', 'ry', 'x1', 'x2', 'y1', 'y2', 'd'):
        shape.attrib.pop(key, None)
    shape.tag = doc._svg_tag('polygon' if closed else 'polyline')
    shape.set('points', ' '.join(f'{x:.9f},{y:.9f}' for x, y in local))
