"""Bounded, read-only planning for inserting a station into an existing line.

Only the selected line, new station, and obstructing local captions may change.
No global layout backend is used. The caller applies the complete plan in its
existing undo transaction.
"""
from dataclasses import dataclass
import heapq
import json
import math
import re
import unicodedata
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled

from . import station_layout, svg_measurement
from .local_geometry import overlaps, blocked, wire_boxes


class LocalLayoutError(ValueError):
    """No admissible local candidate; the document must remain unchanged."""


class SearchBudgetError(LocalLayoutError):
    """The bounded search did not establish feasibility or infeasibility."""


class AnchorClearanceError(LocalLayoutError):
    """This cut inset is too short; other placement failures remain relevant."""


@dataclass(frozen=True)
class InsertionPlan:
    bounds: object
    title_point: tuple
    bay_xs: tuple
    left_path: tuple
    right_path: tuple
    label_moves: tuple = ()
    score: tuple = ()
    label_formats: tuple = ()


def settings():
    values = json.loads(resource_path("modules/editing/src/svg_editor/local_insertion.json").read_text(encoding='utf-8'))
    for key in ('station_clearance', 'obstacle_margin', 'route_clearance', 'bend_penalty', 'placement_penalty', 'parallel_spacing', 'label_move_penalty', 'short_segment_penalty', 'label_width_penalty', 'placement_step'):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'局部布局参数 {key} 必须为正数')
    for key, limit in (('search_steps', 8), ('max_grid_nodes', 100000), ('route_alternatives',4)):
        if type(values[key]) is not int or not 1 <= values[key] <= limit:
            raise ValueError(f'局部布局参数 {key} 超出有效范围')
    insets=values.get('anchor_insets',[1.,.5,.25,.125])
    if not isinstance(insets,list) or not 1<=len(insets)<=8 or any(
        isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<=1 for v in insets):
        raise ValueError('anchor_insets 必须包含 1 至 8 个 (0,1] 范围内的切口比例')
    values['anchor_insets']=insets
    if type(values.get('optimize_selected_line')) is not bool:
        raise ValueError('optimize_selected_line 必须为布尔值')
    if type(values.get('line_label_wrap_units')) is not int or not 8 <= values['line_label_wrap_units'] <= 100:
        raise ValueError('line_label_wrap_units 必须为 8 至 100 的整数')
    return values


def route(start, end, boxes, region, max_nodes, *, bend_penalty=0., diagnostics=None):
    """Lazy A* over coordinate lines; budget counts visited spatial nodes."""
    boxes = [b for b in boxes if overlaps(b, region)]
    if any(blocked(start, start, b) or blocked(end, end, b) for b in boxes):
        return None
    xs = sorted({region[0], region[2], start[0], end[0], *[v for b in boxes for v in (b[0], b[2]) if region[0] <= v <= region[2]]})
    ys = sorted({region[1], region[3], start[1], end[1], *[v for b in boxes for v in (b[1], b[3]) if region[1] <= v <= region[3]]})
    first = (xs.index(start[0]), ys.index(start[1]), -1)
    goal = (xs.index(end[0]), ys.index(end[1]))
    def heuristic(x,y):
        return abs(xs[x]-end[0])+abs(ys[y]-end[1])
    queue, costs, parents, edges = [(heuristic(*first[:2]),0.,0,first)], {first: (0., 0)}, {}, {}
    visited=set()
    if diagnostics is not None:
        diagnostics['largest_theoretical_grid']=max(diagnostics.get('largest_theoretical_grid',0),len(xs)*len(ys))
    while queue:
        _, distance, bends, state = heapq.heappop(queue)
        if costs.get(state) != (distance, bends):
            continue
        x, y, direction = state
        visited.add((x,y))
        if diagnostics is not None:
            diagnostics['largest_visited_grid']=max(diagnostics.get('largest_visited_grid',0),len(visited))
        if len(visited)>max_nodes:
            if diagnostics is not None:
                diagnostics['budget_exhausted']=diagnostics.get('budget_exhausted',0)+1
            return None
        if (x, y) == goal:
            points = []
            while True:
                points.append((xs[state[0]], ys[state[1]]))
                if state == first:
                    return list(reversed(points))
                state = parents[state]
        for dx, dy, axis in ((-1,0,0),(1,0,0),(0,-1,1),(0,1,1)):
            nx, ny = x+dx, y+dy
            if not (0 <= nx < len(xs) and 0 <= ny < len(ys)):
                continue
            a, b = (xs[x],ys[y]), (xs[nx],ys[ny])
            edge = tuple(sorted((a,b)))
            if edge not in edges:
                edges[edge] = not any(blocked(a,b,box) for box in boxes
                                      if min(a[0],b[0]) <= box[2] and max(a[0],b[0]) >= box[0]
                                      and min(a[1],b[1]) <= box[3] and max(a[1],b[1]) >= box[1])
            if not edges[edge]:
                continue
            turn = int(direction not in (-1,axis))
            candidate = (distance+math.dist(a,b)+turn*bend_penalty, bends+turn)
            target = nx, ny, axis
            if candidate < costs.get(target, (math.inf, math.inf)):
                costs[target], parents[target] = candidate, state
                heapq.heappush(queue, (candidate[0]+heuristic(nx,ny),*candidate,target))
    return None


def route_options(doc,start,end,boxes,region,cfg,diagnostics):
    """Try a shortest simple route and bounded alternatives around its interior.

    Both entry-first and exit-first combinations are evaluated by the caller.
    Artificial blockers generate alternatives only; real obstacles are never
    removed or weakened to obtain them.
    """
    first=route(start,end,boxes,region,cfg['max_grid_nodes'],
                bend_penalty=cfg['bend_penalty'],diagnostics=diagnostics)
    if first is None:
        return []
    first=doc._clean_polyline(first)
    options=[first]
    segments=sorted(zip(first,first[1:]),key=lambda s:-math.dist(*s))
    for a,b in segments[:cfg['route_alternatives']-1]:
        x,y=(a[0]+b[0])/2,(a[1]+b[1])/2
        pad=min(cfg['route_clearance'],math.dist(a,b)/4)
        alternative=route(start,end,[*boxes,(x-pad,y-pad,x+pad,y+pad)],region,
                          cfg['max_grid_nodes'],bend_penalty=cfg['bend_penalty'],diagnostics=diagnostics)
        if alternative:
            alternative=doc._clean_polyline(alternative)
            if alternative not in options:
                options.append(alternative)
    return options


def text_boxes(doc, record, margin):
    """Estimate each text run in world coordinates, respecting its anchor.

    A separate box per line avoids treating empty space between labels as ink.
    A conservative character width keeps this backend independent of GUI fonts.
    """
    from . import station_style
    parents, rules = station_style._context(doc)
    result, positions = [], {}
    for node in record.element.iter():
        if node.tag.rsplit('}',1)[-1] not in {'text','tspan'}:
            continue
        presentation = svg_measurement.text_presentation(doc,node,parents,rules,2.)
        if presentation is None:
            continue
        matrix, values, size = presentation.matrix, presentation.values, presentation.font_size
        text = ''.join(node.itertext())
        width = max(.65,sum(1. if unicodedata.east_asian_width(c) in 'WF' else .65 for c in text))*size
        try:
            inherited = positions.get(parents.get(node),(0.,0.))
            x,y = float(node.get('x',inherited[0])),float(node.get('y',inherited[1]))
            def offset(key):
                value = node.get(key,'0')
                return float(value[:-2])*size if value.endswith('em') else float(value)
            x,y = x+offset('dx'),y+offset('dy')
            positions[node] = x,y
            if node.get('textLength'):
                width = max(width,float(node.get('textLength')))
        except ValueError:
            b=record.bounds
            return [(b.left-margin,b.top-margin,b.right+margin,b.bottom+margin)]
        anchor = values.get('text-anchor','start')
        x -= width/2 if anchor=='middle' else width if anchor=='end' else 0
        points = [doc._transform_point(matrix,p) for p in ((x,y-size),(x+width,y-size),(x,y+size*.3),(x+width,y+size*.3))]
        result.append((min(p[0] for p in points)-margin,min(p[1] for p in points)-margin,
                       max(p[0] for p in points)+margin,max(p[1] for p in points)+margin))
    return result


def text_painted(values):
    """Transparent export-helper text has no visible obstacle footprint."""
    return svg_measurement.text_is_painted(values)


def stroke_radius(doc, record):
    from . import station_style
    parents,rules = station_style._context(doc)
    radius = 0.
    for node in record.element.iter():
        if node.tag.rsplit('}',1)[-1] not in {'path','line','polyline','polygon','rect'}:
            continue
        raw = station_style._effective(node,parents,rules).get('stroke-width','1')
        match = re.fullmatch(r'([\d.]+)(?:px)?',raw)
        if not match:
            continue
        matrix,current = (1,0,0,1,0,0),node
        while current is not None:
            matrix = doc._matrix_multiply(doc._parse_transform(current.get('transform','')),matrix)
            current = parents.get(current)
        scale = max(math.hypot(matrix[0],matrix[1]),math.hypot(matrix[2],matrix[3]))
        radius = max(radius,float(match[1])*scale/2)
    return radius


def record_obstacles(doc, record, margin):
    """The same obstacle representation is used by insertion and bay growth."""
    from .model import LINE_LAYERS
    if record.bounds is None or record.layer.lower()=='background_layer':
        return []
    if record.layer.lower() in LINE_LAYERS:
        paths=doc.geometry_paths(record.uid)
        if paths:
            boxes=[box for path in paths for box in wire_boxes(path,margin+stroke_radius(doc,record))]
            if record.element.get('data-editor-crossings'):
                import json
                from .crossings import envelopes
                boxes.extend(envelopes(json.loads(record.element.get('data-editor-crossings')),margin+stroke_radius(doc,record)))
            return boxes
        # Unsupported path geometry is not silently treated as empty space.
    if record.layer.lower()=='text_layer':
        return text_boxes(doc,record,margin)
    b=record.bounds
    return [(b.left-margin,b.top-margin,b.right+margin,b.bottom+margin)]


def line_label(doc, line_uid):
    targets = doc._text_targets() if hasattr(doc,'_text_targets') else {}
    uid = next((uid for uid,target in targets.items() if target==line_uid),'TXT-'+line_uid)
    return doc.records.get(uid)


def format_label(doc, record, boxes, geometry, cfg, margin):
    """Reflow only simple single-run line captions; preserve every character."""
    from . import station_style
    parents,rules=station_style._context(doc)
    nodes=[n for n in record.element.iter() if n.tag.rsplit('}',1)[-1]=='text'
           and text_painted({**n.attrib,**station_style._effective(n,parents,rules)})]
    if len(nodes)!=1 or len(nodes[0]) or len(boxes)!=1:
        return (), boxes
    text=nodes[0].text or ''
    lines=station_layout.wrap_label(text,cfg['line_label_wrap_units'])
    if len(lines)<2 or ''.join(lines)!=''.join(text.split()):
        return (), boxes
    left,top,right,bottom=boxes[0]
    size=min((bottom-top-2*margin)/1.3,geometry['title_font_size'])
    x=(left+right)/2
    widths=[sum(1. if unicodedata.east_asian_width(c) in 'WF' else .65 for c in s)*size for s in lines]
    formatted=[(x-w/2-margin,top+i*size*1.3,x+w/2+margin,top+i*size*1.3+size*1.3+2*margin)
               for i,w in enumerate(widths)]
    parents,rules=station_style._context(doc)
    styles=station_style._effective(nodes[0],parents,rules)
    styles={k:v for k,v in styles.items() if k in {'fill','stroke','font-family','font-weight','font-style'}}
    return ((record.uid,lines,size,x,top+margin+size,styles),), formatted


def _plan(doc, line_uid, paths, split, tangent, layout, bays, side, name, anchor_fraction=1., move_label=False, geometry=None, terminal_anchors=False):
    from .model import Bounds, LINE_LAYERS
    cfg, geometry = settings(), station_layout.settings(geometry)
    margin, lead = cfg['obstacle_margin'], cfg['route_clearance']
    if line_uid in doc.records:
        margin += stroke_radius(doc,doc.records[line_uid])
    horizontal = abs(tangent[0]) >= abs(tangent[1])
    # Keep cut anchors strictly on the selected segment, even near a bend.
    reach = min((layout.width if horizontal else layout.height)/2+lead,
                math.dist(paths[0][-2],split)*.8, math.dist(split,paths[1][1])*.8)
    reach *= anchor_fraction
    if reach <= margin:
        raise AnchorClearanceError('插入位置过于接近线路折点，请在线段中部选择位置。原图未更改。')
    # At a bend the incoming and outgoing directions differ. An averaged
    # tangent would move both cut points off the original conductor.
    def unit(a,b):
        length=math.dist(a,b)
        return ((b[0]-a[0])/length,(b[1]-a[1])/length)
    directions=(unit(paths[0][-2],split),unit(split,paths[1][1]))
    anchors = tuple((split[0]+sign*directions[i][0]*reach,split[1]+sign*directions[i][1]*reach) for i,sign in enumerate((-1,1)))
    if terminal_anchors:
        # Retain a real terminal stub, but allow the selected edge's old
        # intermediate bends to be replaced. No other edge is moved.
        start, end = paths[0][0], paths[1][-1]
        directions = (unit(start, paths[0][1]), unit(paths[1][-2], end))
        lengths = (math.dist(start, paths[0][1]), math.dist(paths[1][-2], end))
        stubs = [min(length*.8, max(lead*2, margin*3)) for length in lengths]
        if min(stubs) <= margin*2:
            raise AnchorClearanceError('端点引出段不足，保留原切口方案。')
        anchors = tuple((p[0]+sign*d[0]*s,p[1]+sign*d[1]*s)
                        for p,sign,d,s in zip((start,end),(1,-1),directions,stubs))
        paths = ([start, anchors[0]], [anchors[1], end])
    obstacles = []; obstacles_by_record=[]
    label = line_label(doc,line_uid) if move_label else None
    label_boxes = text_boxes(doc,label,margin) if label is not None else []
    label_formats=()
    if label_boxes:
        label_formats,label_boxes=format_label(doc,label,label_boxes,geometry,cfg,margin)
    scored_label_boxes=label_boxes
    if not scored_label_boxes and (caption:=line_label(doc,line_uid)) is not None:
        scored_label_boxes=text_boxes(doc,caption,margin)
    label_overflow=max(0.,max((b[2]-b[0] for b in scored_label_boxes),default=0.)-layout.width)
    for record in doc.records.values():
        if record.uid == line_uid or record is label or record.bounds is None or record.layer.lower() == 'background_layer':
            continue
        boxes=record_obstacles(doc,record,margin)
        obstacles.extend(boxes)
        obstacles_by_record.append((record,boxes))
    base_obstacles=obstacles
    entry = next(i for i,b in enumerate(bays) if b['role'] in {'entry','through'})
    exit_ = next(i for i,b in enumerate(bays) if b['role'] in {'exit','through'})
    best, diagnostics = None, {}
    for step in range(cfg['search_steps']):
        offset = cfg['station_clearance'] + step*cfg['placement_step']
        for sign in (1,-1):
            for shift in (0,-1,1):
                obstacles=base_obstacles
                nearby_moves=()
                along = shift*(layout.width/2+lead)
                x = split[0]-layout.width/2+along if horizontal else split[0]+offset if sign>0 else split[0]-offset-layout.width
                y = (split[1]+offset if sign>0 else split[1]-offset-layout.height) if horizontal else split[1]-layout.height/2+along
                bounds = Bounds(x,y,x+layout.width,y+layout.height)
                title_width = len(name)*geometry['title_font_size']
                # A single upward port sits below the centered title. Move
                # only that new title aside rather than route through its ink.
                title_x = x-title_width/2-lead-margin if side=='bottom' and entry==exit_ else x+layout.width/2
                envelope = (min(x,title_x-title_width/2)-margin,
                            min(y-geometry['title_gap']-geometry['title_font_size'],y+layout.cable_y)-margin,
                            max(bounds.right,title_x+title_width/2)+margin,max(bounds.bottom,y+layout.cable_y)+margin)
                if any(overlaps(envelope,b) for b in obstacles):
                    if not move_label:
                        continue
                    if any(overlaps(envelope,b) for record,boxes in obstacles_by_record
                           if record.layer.lower()!='text_layer' for b in boxes):
                        continue
                    from .local_labels import avoid_shapes
                    try:
                        adjusted,nearby_moves=avoid_shapes(doc,[envelope],obstacles_by_record,margin)
                    except ValueError:
                        continue
                    obstacles=[b for _,boxes in adjusted for b in boxes]
                    if any(overlaps(envelope,b) for b in obstacles):
                        continue
                order = tangent[0]>=0 if horizontal else bounds.center[0]>=split[0]
                xs = tuple(x+v for v in layout.bay_xs)
                if not order:
                    xs = tuple(reversed(xs))
                ports = [(xs[i],y+layout.cable_y) for i in (entry,exit_)]
                if entry == exit_:
                    # A single through bay has two electrical sides. Feed
                    # its bus end; the other route leaves the cable head.
                    ports[0] = (bounds.left+layout.bus_xs[0] if layout.bus_xs else max(bounds.left+.25, min(xs)-1.2), y+layout.bus_y)
                attachments = []
                for i,bay in enumerate(bays):
                    attachment = bay.get('attachment')
                    if not isinstance(attachment,dict):
                        continue
                    point = (xs[i],bounds.bottom+3.2 if side=='top' else y-3.2)
                    # Measure the same detached glyph that will be committed.
                    group = doc._new_energy_consumer_group('__plan__','__plan__',str(attachment['object_name']),[],point)
                    symbols = {n.get('id'):n for n in doc.tree.getroot().iter() if n.get('id')}
                    cb = doc._bounds(group,symbols)
                    tw = len(str(attachment['object_name']))*geometry['title_font_size']
                    attachments.append((min(cb.left,point[0]-tw/2)-margin,
                                        min(cb.top,point[1]-2.4-geometry['title_font_size'])-margin,
                                        max(cb.right,point[0]+tw/2)+margin,cb.bottom+margin))
                    attachments.extend(wire_boxes([(xs[i],y+layout.cable_y),point],margin))
                if any(overlaps(a,b) for a in attachments for b in obstacles):
                    continue
                outer_y = envelope[3]+lead if side=='top' else envelope[1]-lead
                escapes = [(p[0],outer_y) for p in ports]
                if entry == exit_:
                    escapes[0] = (envelope[0]-lead, ports[0][1])
                title_box = (title_x-title_width/2-margin,envelope[1],
                             title_x+title_width/2+margin,y-geometry['title_gap']+margin)
                if any(blocked(p,e,b) for p,e in zip(ports,escapes) for b in [*obstacles,*attachments,title_box]):
                    continue
                region = (min(x,anchors[0][0],anchors[1][0])-offset,
                          min(y,anchors[0][1],anchors[1][1])-offset,
                          max(bounds.right,anchors[0][0],anchors[1][0])+offset,
                          max(bounds.bottom,anchors[0][1],anchors[1][1])+offset)
                routing_boxes = [*obstacles,*attachments,envelope]
                # Keep the unchanged part of the selected wire out of routes.
                ends = [(anchors[i][0]+sign*directions[i][0]*margin*2,
                         anchors[i][1]+sign*directions[i][1]*margin*2) for i,sign in enumerate((-1,1))]
                fixed = wire_boxes([*paths[0][:-1],ends[0]],margin)+wire_boxes([ends[1],*paths[1][1:]],margin)
                if any(overlaps(envelope,b) for b in fixed):
                    continue
                routing_boxes.extend(fixed)
                for first in (0,1):
                    second = 1-first
                    # Do not let the greedy first route occupy the other
                    # route's terminal or mandatory frame exit corridor.
                    radius = max(margin,cfg['parallel_spacing'])
                    ax,ay = anchors[second]
                    reserved = [(ax-radius,ay-radius,ax+radius,ay+radius)]
                    reserved.extend(wire_boxes([ports[second],escapes[second]],radius))
                    for a in route_options(doc,anchors[first],escapes[first],routing_boxes+reserved,region,cfg,diagnostics):
                        paired = routing_boxes+wire_boxes([*a,ports[first]],max(margin,cfg['parallel_spacing']))
                        b = route(anchors[second],escapes[second],paired,region,cfg['max_grid_nodes'],
                                  bend_penalty=cfg['bend_penalty'],diagnostics=diagnostics)
                        if b is None:
                            continue
                        routes = [None,None]
                        routes[first],routes[second] = a,b
                        if any(blocked(u,v,box) for r in routes for u,v in zip(r[1:],r[2:]) for box in fixed):
                            continue
                        lp = compact_path([*paths[0][:-1],*routes[0],ports[0]])
                        rp = compact_path([ports[1],*reversed(routes[1]),*paths[1][1:]])
                        label_moves=nearby_moves
                        if label_boxes:
                            old_x=(min(b[0] for b in label_boxes)+max(b[2] for b in label_boxes))/2
                            old_y=min(b[1] for b in label_boxes)
                            label_height=max(b[3] for b in label_boxes)-old_y
                            occupied=[*obstacles,*attachments,envelope,*wire_boxes(lp,margin),*wire_boxes(rp,margin)]
                            top=min(envelope[1],*(v[1] for v in lp+rp))
                            bottom=max(envelope[3],*(v[1] for v in lp+rp))
                            own_move=()
                            for cy in (old_y,bottom+lead,top-lead-label_height,bottom+lead*3):
                                for cx in (bounds.center[0],bounds.left,bounds.right):
                                    dx,dy=cx-old_x,cy-old_y
                                    moved=[(b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy) for b in label_boxes]
                                    if not any(overlaps(a,b) for a in moved for b in occupied):
                                        own_move=((label.uid,dx,dy),)
                                        break
                                if own_move:
                                    break
                            if not own_move:
                                continue
                            label_moves+=own_move
                        length=sum(math.dist(a,b) for r in (lp,rp) for a,b in zip(r,r[1:]))
                        bends=len(lp)+len(rp)-4
                        displacement=math.dist(bounds.center,split)
                        label_distance=sum(math.hypot(dx,dy) for _,dx,dy in label_moves)
                        short=sum(max(0,lead-math.dist(a,b)) for r in (lp,rp) for a,b in zip(r,r[1:]))
                        score=(length+cfg['bend_penalty']*bends+cfg['placement_penalty']*displacement
                               +cfg.get('label_move_penalty',.2)*label_distance
                               +cfg.get('short_segment_penalty',1.)*short
                               +cfg['label_width_penalty']*label_overflow,bends,displacement)
                        if best is None or score < best[0]:
                            best = score, InsertionPlan(bounds,(title_x,y),xs,tuple(lp),tuple(rp),label_moves,score,label_formats)
    if best is not None:
        return best[1]
    if diagnostics.get('budget_exhausted'):
        raise SearchBudgetError('局部寻路达到实际搜索节点上限，仍有候选尚未完成检查，不能据此判断空间不足。请缩小处理范围或调整搜索预算后重试。原图未更改。')
    raise LocalLayoutError('当前位置附近没有可用的站房及引出线布局：设备、文字或线路阻挡了有限搜索范围。请换一个插入位置。原图未更改。')


def compact_path(points):
    """Remove duplicate vertices and collinear retraces without moving endpoints."""
    result=[]
    for point in points:
        if result and math.dist(result[-1],point)<1e-8:
            continue
        while len(result)>1:
            a,b=result[-2:]
            if abs((b[0]-a[0])*(point[1]-b[1])-(b[1]-a[1])*(point[0]-b[0]))>1e-8:
                break
            result.pop()
        result.append(point)
    return result


def plan(doc, line_uid, paths, split, tangent, layout, bays, side, name, geometry=None):
    """Compare bounded cut/stub and caption policies before choosing a plan."""
    failures=[]; candidates=[]
    if paths:
        # Exported lines can contain duplicate vertices and an overshoot
        # immediately before the terminal. Those are not real port stubs.
        paths=tuple(compact_path(path) for path in paths)
    for move_label in (False,True):
        if move_label and line_label(doc,line_uid) is None:
            continue
        for fraction in settings()['anchor_insets']:
            try:
                candidate = _plan(doc,line_uid,paths,split,tangent,layout,bays,side,name,fraction,move_label,geometry)
                candidates.append(candidate)
                break
            except LocalLayoutError as error:
                failures.append(error)
        if paths is not None and settings().get('optimize_selected_line',True):
            try:
                candidates.append(_plan(doc,line_uid,paths,split,tangent,layout,bays,side,name,1.,move_label,geometry,True))
            except LocalLayoutError as error:
                failures.append(error)
    if candidates:
        return min(candidates,key=lambda p:p.score)
    budget=next((e for e in failures if isinstance(e,SearchBudgetError)),None)
    if budget:
        raise budget
    # A final tiny inset must not hide the reason full-size candidates failed.
    raise next((e for e in failures if not isinstance(e,AnchorClearanceError)),failures[-1])
