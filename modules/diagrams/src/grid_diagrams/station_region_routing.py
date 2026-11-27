"""Step 4: continuous pair routes through unique feeder ports and portals.

Region boundaries are containment, never equipment. Inner and outer routers
share portal coordinates, not electrical identities. Crossings have no junction.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from math import ceil
from types import SimpleNamespace

from .layout import Point
from .station_geometry import Rect, PortAnchor
from .station_skeleton import OrthogonalRouter, _segment_hits, _overlap, _cross, _simplify
from .station_region_options import RegionRoutingOptions, option_schema
from .station_region_placement import center, envelope, centered_canvas

VECTORS = {"N":(0,-1), "E":(1,0), "S":(0,1), "W":(-1,0)}


def _facing(a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    return ("E" if dx>=0 else "W") if abs(dx)>=abs(dy) else ("S" if dy>=0 else "N")


def _anchor(node_id, edge_id, side, box, offset, distance):
    x,y=center(box)
    if side in "NS": x,y=x+offset,box["y"]+(box["height"] if side=="S" else 0)
    else: x,y=box["x"]+(box["width"] if side=="E" else 0),y+offset
    dx,dy=VECTORS[side]
    return PortAnchor(node_id,edge_id,side,Point(x,y),Point(x+dx*distance,y+dy*distance))


def _allocate(items, boxes, distance, pitch, *, inward=False):
    result={}
    for (fid,side), entries in sorted(items.items()):
        b=boxes[fid]
        span=b["width"] if side in "NS" else b["height"]
        entries=sorted(entries)
        # Port pitch is for the small feeder symbol. Region windows instead use
        # the available whole boundary; clustering every entry at its midpoint
        # creates artificial bottlenecks in front of the middle feeder rows.
        spacing=span/(len(entries)+1) if inward else min(pitch,span/(len(entries)+1))
        for i,(_,eid) in enumerate(entries):
            result[fid,eid]=_anchor(fid,eid,side,b,(i-(len(entries)-1)/2)*spacing,-distance if inward else distance)
    return result


def _ports_and_windows(geometry,distance,pitch):
    regions={r["station_id"]:r for r in geometry["regions"]}
    boxes={f:b for r in regions.values() for f,b in r["nodes"].items()}
    owners={f["node_id"]:f["station_id"] for f in geometry["feeders"]}
    opt=geometry["resolved_options"]
    degree=defaultdict(int)
    for pair in geometry["pairs"]:
        for fid in pair["feeder_node_ids"]:degree[fid]+=1
    obstacles={sid:[Rect(**b) for b in r["nodes"].values()] + [Rect(
        r["bounds"]["x"]+opt["region_padding"],r["bounds"]["y"]+opt["region_padding"],
        max(len(r["station_name"])*opt["font_size"],len(sid)*opt["id_font_size"]),
        r["title_height"]-opt["node_padding"])] for sid,r in regions.items()}
    port_items=defaultdict(list); window_items=defaultdict(list)
    for pair in geometry["pairs"]:
        eid=pair["edge_id"];a,b=pair["feeder_node_ids"]
        for u,v in ((a,b),(b,a)):
            sid,tid=owners[u],owners[v]
            if sid==tid: side=_facing(center(boxes[u]),center(boxes[v]))
            else:
                side=_facing(center(regions[sid]["bounds"]),center(regions[tid]["bounds"]))
                # Endpoints at both boundaries are ordered by the same global
                # tangent coordinate of their feeder demands, not pair ID alone.
                axis=0 if side in "NS" else 1
                tangent=(center(boxes[u])[axis]+center(boxes[v])[axis])/2
                window_items[sid,side].append((tangent,eid))
                # The window side is not necessarily the feeder port side.
                # Avoid directing several stubs into a narrow title/node gap;
                # compare available escape depth before directional preference.
                dx,dy=VECTORS[side]
                def port_cost(candidate):
                    anchor=_anchor(u,eid,candidate,boxes[u],0,max(distance,degree[u]*pitch))
                    hits=sum(_segment_hits(anchor.point,anchor.escape,r) for r in obstacles[sid])
                    vx,vy=VECTORS[candidate]
                    return hits, -(vx*dx+vy*dy), len(port_items[u,candidate]), candidate
                side=min(VECTORS,key=port_cost)
            axis=0 if side in "NS" else 1
            port_items[u,side].append((center(boxes[v])[axis],eid))
    ports=_allocate(port_items,boxes,distance,pitch)
    windows=_allocate(window_items,{s:r["bounds"] for s,r in regions.items()},distance,pitch,inward=True)
    return ports,windows,owners


class _RegionRouter(OrthogonalRouter):
    def _extra_blocked(self,a,b):
        values=self.protected_y.get(a.y,()) if a.y==b.y else self.protected_x.get(a.x,())
        lo,hi=sorted((a.x,b.x) if a.y==b.y else (a.y,b.y))
        if any(lo<=v<=hi for v in values):return True
        horizontal=a.y==b.y;fixed=a.y if horizontal else a.x
        cache_key=horizontal,fixed
        if cache_key not in self.near_parallel:
            table=self.horizontal if horizontal else self.vertical
            self.near_parallel[cache_key]=[(min(c.x,d.x),max(c.x,d.x)) if horizontal else (min(c.y,d.y),max(c.y,d.y))
                for f,segments in table.items() if abs(f-fixed)<self.parallel_clearance
                for c,d in segments]
        return any(max(lo,left)<min(hi,right) for left,right in self.near_parallel[cache_key])

    def _can_turn(self,p):
        return not (any(min(a.x,b.x)<=p.x<=max(a.x,b.x) for a,b in self.horizontal.get(p.y,())) or
                    any(min(a.y,b.y)<=p.y<=max(a.y,b.y) for a,b in self.vertical.get(p.x,())))

    def _cost(self,a,b):
        if self._extra_blocked(a,b): return None
        return super()._cost(a,b)

    def route(self,pair):
        # Stubs of every relation were reserved together before the first route.
        # Search only between their escape points; it cannot consume another
        # relation's stub or reverse along its own stub.
        start,end=pair[0].escape,pair[1].escape
        self.near_parallel={}
        self.protected_x=defaultdict(list);self.protected_y=defaultdict(list)
        for p in self.protected_points-{start,end}:
            self.protected_x[p.x].append(p.y);self.protected_y[p.y].append(p.x)
        candidates=[(start,end)] if start.x==end.x or start.y==end.y else []
        candidates.extend(((start,Point(start.x,end.y),end),(start,Point(end.x,start.y),end)))
        valid=[]
        for points in candidates:
            points=_simplify(points)
            if any(not self._can_turn(p) for p in points[1:-1]):continue
            costs=[self._cost(a,b) for a,b in zip(points,points[1:])]
            if all(v is not None for v in costs): valid.append((sum(costs)+self.bend_cost*max(0,len(points)-2),points))
        best=min(valid,key=lambda v:v[0]) if valid else None
        # A clear simple route is sufficient at this construction stage. Actual
        # global crossing feedback belongs to step 5.
        route=best[1] if best else self._search(start,end)
        for a,b in zip(route,route[1:]):
            self.used.append((a,b))
            (self.horizontal[a.y] if a.y==b.y else self.vertical[a.x]).append((a,b))
            self._reserve(a,b)
        self.protected_points.update(route[1:-1])
        return _simplify((pair[0].point,*route,pair[1].point))


def _router(obstacles,segments,bounds,values,*,refined=False):
    router=_RegionRouter({k:SimpleNamespace(body=r) for k,r in obstacles.items()},segments,
        bounds.right,bounds.bottom,bounds=bounds,clearance=values["clearance"],
        grid_pitch=values["grid_pitch"],bend_cost=values["bend_cost"],crossing_cost=values["crossing_cost"])
    if refined:
        pitch=values["grid_pitch"]
        router.xs=sorted(set(router.xs)|{bounds.x+i*pitch for i in range(1,ceil(bounds.width/pitch))})
        router.ys=sorted(set(router.ys)|{bounds.y+i*pitch for i in range(1,ceil(bounds.height/pitch))})
        router.xindex={x:i for i,x in enumerate(router.xs)}
        router.yindex={y:i for i,y in enumerate(router.ys)}
    router.protected_points={p.escape for pair in segments.values() for p in pair}
    router.parallel_clearance=values["parallel_clearance"]
    stubs=[]
    for pair in segments.values():
      for port in pair:
        a,b=port.point,port.escape
        if any(_segment_hits(a,b,r) for k,r in obstacles.items() if k!=port.node_id):
            raise ValueError(f"port escape hits an unrelated obstacle: {port.node_id}")
        if any(_overlap(a,b,c,d) for c,d in stubs): raise ValueError("overlapping port escapes")
        stubs.append((a,b))
        router.used.append((a,b))
        (router.horizontal[a.y] if a.y==b.y else router.vertical[a.x]).append((a,b))
        router._reserve(a,b)
    return router


def _route_batch(obstacles,segments,bounds,values):
    if not segments:return {}
    def distance(eid):
        a,b=segments[eid]
        return abs(a.escape.x-b.escape.x)+abs(a.escape.y-b.escape.y)
    orders=[sorted(segments,key=lambda e:(distance(e),e)),sorted(segments,key=lambda e:(-distance(e),e)),sorted(segments)]
    last=None
    attempts=0
    for refined in range(values["grid_refinement_limit"]+1):
      for order in orders[:values["search_order_attempts"]]:
        router=_router(obstacles,segments,bounds,values,refined=bool(refined))
        result={};attempts+=1
        try:
            for eid in order:result[eid]=router.route(segments[eid])
            values["batch_results"].append({"relationship_count":len(segments),"order_attempts":attempts,
                 "grid_refined":bool(refined),"grid_vertices":len(router.xs)*len(router.ys)})
            return result
        except ValueError as exc:last=exc
    raise ValueError(f"routing failed within configured order attempts: {last}")


def route_station_regions(geometry, *, options=None):
    if not geometry.get("step3_passed"): raise ValueError("step 4 requires verified global region placement")
    options=options or RegionRoutingOptions()
    opt=geometry["resolved_options"]
    values=asdict(options)
    values["batch_results"]=[]
    defaults={"clearance": min(opt["node_gap"]/6,opt["font_size"]/3),
              "grid_pitch":opt["port_pitch"]/2,"bend_cost":4*opt["font_size"],"crossing_cost":8*opt["font_size"],
              # The preview stroke is 1.5 px. Two-pixel centerline separation
              # prevents visual merging; more generous separation is configurable.
              "parallel_clearance":2.0}
    for k,v in defaults.items():
        if values[k] is None:values[k]=v
    # Escape only just beyond the expanded node. A whole routing-grid pitch
    # can overshoot into the title above a first-row feeder (14 px free gap).
    distance=values["clearance"]*1.5
    ports,windows,owners=_ports_and_windows(geometry,distance,opt["port_pitch"])
    local_segments=defaultdict(dict); outer_segments={}
    for p in geometry["pairs"]:
        eid=p["edge_id"];a,b=p["feeder_node_ids"];sa,sb=owners[a],owners[b]
        if sa==sb:local_segments[sa][eid]=(ports[a,eid],ports[b,eid])
        else:
            local_segments[sa][eid]=(ports[a,eid],windows[sa,eid])
            local_segments[sb][eid]=(ports[b,eid],windows[sb,eid])
            ends=[]
            for sid in (sa,sb):
                w=windows[sid,eid]
                ends.append(PortAnchor(sid,eid,w.side,w.point,Point(2*w.point.x-w.escape.x,2*w.point.y-w.escape.y)))
            outer_segments[eid]=tuple(ends)
    local_routes={}
    for r in geometry["regions"]:
        sid=r["station_id"];box=r["bounds"]
        obstacles={f:Rect(**b) for f,b in r["nodes"].items()}
        # Only the real title footprint is an obstacle; boundary corridors remain
        # available around it, including access to north-side portals.
        title_width=max(len(r["station_name"])*opt["font_size"],len(sid)*opt["id_font_size"])
        obstacles["title:"+sid]=Rect(box["x"]+opt["region_padding"],box["y"]+opt["region_padding"],title_width,r["title_height"]-opt["node_padding"])
        local_routes[sid]=_route_batch(obstacles,local_segments[sid],Rect(**box),values)
    bounds=Rect(**geometry["bounds"]).expanded(max(geometry["placement"]["channel_widths"].values())+distance)
    exterior=_route_batch({r["station_id"]:Rect(**r["bounds"]) for r in geometry["regions"]},outer_segments,bounds,values)
    routes=[]
    demands={d["pair_edge_id"]:deepcopy(d) for d in geometry["route_demands"]}
    for p in geometry["pairs"]:
        eid=p["edge_id"];a,b=p["feeder_node_ids"];sa,sb=owners[a],owners[b]
        points=local_routes[sa][eid] if sa==sb else _simplify((*local_routes[sa][eid],*exterior[eid],*reversed(local_routes[sb][eid])))
        anchors=[]
        for fid,endpoint in zip((a,b),demands[eid]["endpoints"]):
            port=ports[fid,eid]
            endpoint.update(side=port.side,point=asdict(port.point),escape=asdict(port.escape))
            anchors.append({**asdict(port),"port_id":endpoint["port_id"],"semantics":endpoint["semantics"]})
        route={"edge_id":eid,"feeder_node_ids":[a,b],"station_ids":[sa,sb],
               "points":[[q.x,q.y] for q in points],"ports":anchors,
               "windows":[] if sa==sb else [{**asdict(windows[sid,eid]),
                   "window_id":f"window:{eid}:{sid}","semantics":"boundary_waypoint_not_equipment"} for sid in (sa,sb)]}
        routes.append(route)
    result={**deepcopy(geometry),"stage":"routed_regions","routes":routes,"route_demands":list(demands.values()),
            "routing_options":asdict(options),"resolved_routing_options":values,
            "routing_option_schema":option_schema(RegionRoutingOptions)}
    result["path_refinement"] = _refine_complete_routes(result, options)
    result["route_checks"]=check_region_routes(result)
    if not result["route_checks"]["passed"]:raise ValueError(f"route geometry failed: {result['route_checks']}")
    drawn=[r["bounds"] for r in geometry["regions"]]+[{"x":x,"y":y,"width":0,"height":0} for r in routes for x,y in r["points"]]
    result.update(bounds=centered_canvas(envelope(drawn)),occupied_bounds=envelope(drawn),step4_passed=True,geometric_layout_verified=False,
                  pending=["route_feedback_optimization","switch_expansion","formal_labels","formal_renderer_integration"])
    return result


def _refine_complete_routes(geometry, options):
    """Slide portals with whole-route shortcuts, retaining sides and ordering.

    Candidate paths are geometry, not new relationships. Only fewer bends,
    non-increasing length/crossings and a valid independent route are accepted.
    """
    routes = geometry["routes"]
    values = geometry["resolved_routing_options"]
    gap, clearance = values["parallel_clearance"], values["clearance"]
    boxes = {r["station_id"]:Rect(**r["bounds"]) for r in geometry["regions"]}
    node_boxes = {f:Rect(**b) for r in geometry["regions"] for f,b in r["nodes"].items()}
    opt = geometry["resolved_options"]
    titles = [Rect(r["bounds"]["x"]+opt["region_padding"],r["bounds"]["y"]+opt["region_padding"],
                   max(len(r["station_name"])*opt["font_size"],len(r["station_id"])*opt["id_font_size"]),
                   r["title_height"]-opt["node_padding"]).expanded(clearance) for r in geometry["regions"]]
    pairs = {p["edge_id"]:p for p in geometry["pairs"]}
    def points(route): return tuple(Point(*p) for p in route["points"])
    def segments(path): return tuple(zip(path,path[1:]))
    def length(path): return sum(abs(a.x-b.x)+abs(a.y-b.y) for a,b in segments(path))
    def on(p,a,b):
        return (a.x==b.x==p.x and min(a.y,b.y)<=p.y<=max(a.y,b.y)) or (a.y==b.y==p.y and min(a.x,b.x)<=p.x<=max(a.x,b.x))
    def crossings(path,others): return sum(_cross(a,b,c,d) for a,b in segments(path) for c,d in others)
    before = sum(max(0,len(r["points"])-2) for r in routes)
    tested=accepted=moved=0
    for _ in range(options.refinement_passes):
        changed=False
        for route in sorted(routes,key=lambda r:(-len(r["points"]),r["edge_id"])):
            path=points(route)
            others=[s for r in routes if r is not route for s in segments(points(r))]
            old_cross=crossings(path,others)
            # Far-apart endpoints first remove repeated boundary detours.
            candidates=[];seen=set()
            for span in range(len(path)-1,2,-1):
                for i in range(len(path)-span):
                    j=i+span;a,b=path[i],path[j]
                    bends=[(a,b)] if a.x==b.x or a.y==b.y else [(a,Point(a.x,b.y),b),(a,Point(b.x,a.y),b)]
                    for middle in bends:
                        candidate=_simplify((*path[:i],*middle,*path[j+1:]))
                        if candidate in seen or len(candidate)>=len(path) or length(candidate)>length(path)+1e-7:continue
                        seen.add(candidate);candidates.append(candidate)
            candidates.sort(key=lambda p:(len(p),length(p),tuple((q.x,q.y) for q in p)))
            for candidate in candidates[:options.refinement_candidate_budget]:
                tested+=1
                # Preserve perpendicular outward stubs at the equipment ports.
                if any((neighbor.x-end.x)*VECTORS[port["side"]][0]+(neighbor.y-end.y)*VECTORS[port["side"]][1]<=0
                       for end,neighbor,port in ((candidate[0],candidate[1],route["ports"][0]),
                                                (candidate[-1],candidate[-2],route["ports"][1]))):continue
                strokes=segments(candidate)
                if any(_segment_hits(a,b,t) for a,b in strokes for t in titles):continue
                if any(_segment_hits(a,b,box.expanded(clearance))
                       for index,(a,b) in enumerate(strokes) for fid,box in node_boxes.items()
                       if not (index==0 and fid==route["feeder_node_ids"][0])
                       and not (index==len(strokes)-1 and fid==route["feeder_node_ids"][1])):continue
                bad=False;new_windows=[]
                for window in route["windows"]:
                    box=boxes[window["node_id"]];side=window["side"]
                    fixed=box.y if side=="N" else box.bottom if side=="S" else box.x if side=="W" else box.right
                    hits=set()
                    for a,b in strokes:
                        if side in "NS" and a.x==b.x and min(a.y,b.y)<=fixed<=max(a.y,b.y) and box.x<a.x<box.right:hits.add(Point(a.x,fixed))
                        if side in "EW" and a.y==b.y and min(a.x,b.x)<=fixed<=max(a.x,b.x) and box.y<a.y<box.bottom:hits.add(Point(fixed,a.y))
                    if len(hits)!=1:bad=True;break
                    p=hits.pop();old=Point(**window["point"])
                    tangent=(lambda q:q.x) if side in "NS" else (lambda q:q.y)
                    for other in routes:
                        if other is route:continue
                        for w in other["windows"]:
                            if w["node_id"]!=window["node_id"] or w["side"]!=side:continue
                            v=tangent(Point(**w["point"]))
                            if (tangent(old)-v)*(tangent(p)-v)<=0 or abs(tangent(p)-v)<gap-1e-7:bad=True
                    if bad:break
                    escape=Point(**window["escape"])
                    new_windows.append({**window,"point":asdict(p),"escape":asdict(Point(p.x+escape.x-old.x,p.y+escape.y-old.y))})
                if bad:continue
                for a,b in strokes:
                    for c,d in others:
                        if _overlap(a,b,c,d):bad=True;break
                        if _cross(a,b,c,d):continue
                        if any(on(p,c,d) for p in (a,b)) or any(on(p,a,b) for p in (c,d)):bad=True;break
                        if a.y==b.y and c.y==d.y and abs(a.y-c.y)<gap-1e-7 and max(min(a.x,b.x),min(c.x,d.x))<min(max(a.x,b.x),max(c.x,d.x)):bad=True;break
                        if a.x==b.x and c.x==d.x and abs(a.x-c.x)<gap-1e-7 and max(min(a.y,b.y),min(c.y,d.y))<min(max(a.y,b.y),max(c.y,d.y)):bad=True;break
                    if bad:break
                if bad or crossings(candidate,others)>old_cross:continue
                proposed={**route,"points":[[p.x,p.y] for p in candidate],"windows":new_windows}
                # Reuse boundary/identity checks for this route, with every
                # region and feeder still present as potential obstacles.
                if not check_region_routes({**geometry,"routes":[proposed],"pairs":[pairs[route["edge_id"]]]})["passed"]:continue
                moved+=sum(a["point"]!=b["point"] for a,b in zip(route["windows"],new_windows))
                route.update(proposed);accepted+=1;changed=True;break
        if not changed:break
    return {"candidate_count":tested,"accepted_shortcuts":accepted,"moved_windows":moved,
            "bends_before":before,"bends_after":sum(max(0,len(r["points"])-2) for r in routes)}


def check_region_routes(geometry):
    """Direct construction checks; not final domain or visual acceptance."""
    nodes={f:Rect(**b) for r in geometry["regions"] for f,b in r["nodes"].items()}
    regions={r["station_id"]:Rect(**r["bounds"]) for r in geometry["regions"]}
    expected={p["edge_id"]:p for p in geometry["pairs"]}
    invalid=[];collisions=[];overlaps=[];touches=[];crowding=[];crossings=0;used=[];bends=0;length=0
    gap=geometry["resolved_routing_options"]["parallel_clearance"]
    boundary_errors=[];port_points=set();window_points=set()
    for r in geometry["routes"]:
        eid=r["edge_id"];points=[Point(*p) for p in r["points"]]
        ports=r["ports"]
        if r["feeder_node_ids"]!=expected[eid]["feeder_node_ids"] or len(points)<2:invalid.append(eid)
        if points[0]!=Point(**ports[0]["point"]) or points[-1]!=Point(**ports[1]["point"]):invalid.append(eid)
        for fid,port in zip(r["feeder_node_ids"],ports):
            p=Point(**port["point"]);box=nodes[fid]
            on=(p.x in (box.x,box.right) and box.y<=p.y<=box.bottom) or (p.y in (box.y,box.bottom) and box.x<=p.x<=box.right)
            if not on or p in port_points:invalid.append(eid)
            port_points.add(p)
        for sid in set(r["station_ids"]):
            box=regions[sid];events=set();along=False
            for a,b in zip(points,points[1:]):
                if a.y==b.y:
                    if a.y in (box.y,box.bottom) and max(min(a.x,b.x),box.x)<min(max(a.x,b.x),box.right):along=True
                    for x in (box.x,box.right):
                        if min(a.x,b.x)<=x<=max(a.x,b.x) and box.y<=a.y<=box.bottom:events.add((x,a.y))
                else:
                    if a.x in (box.x,box.right) and max(min(a.y,b.y),box.y)<min(max(a.y,b.y),box.bottom):along=True
                    for y in (box.y,box.bottom):
                        if min(a.y,b.y)<=y<=max(a.y,b.y) and box.x<=a.x<=box.right:events.add((a.x,y))
            windows=[w for w in r["windows"] if w["node_id"]==sid]
            expected_events={(w["point"]["x"],w["point"]["y"]) for w in windows}
            if events!=expected_events or along:boundary_errors.append(eid)
            for event in expected_events:
                if event in window_points:boundary_errors.append(eid)
                window_points.add(event)
        bends+=max(0,len(points)-2)
        for a,b in zip(points,points[1:]):
            if a==b or (a.x!=b.x and a.y!=b.y):invalid.append(eid)
            length+=abs(a.x-b.x)+abs(a.y-b.y)
            if any(_segment_hits(a,b,box) for box in nodes.values()):collisions.append(eid)
            if any(_segment_hits(a,b,box) for sid,box in regions.items() if sid not in r["station_ids"]):collisions.append(eid)
            for oid,c,d in used:
                if _overlap(a,b,c,d):overlaps.append((eid,oid))
                if oid!=eid:
                    if a.y==b.y and c.y==d.y and abs(a.y-c.y)<gap-1e-8 and max(min(a.x,b.x),min(c.x,d.x))<min(max(a.x,b.x),max(c.x,d.x)):crowding.append((eid,oid))
                    if a.x==b.x and c.x==d.x and abs(a.x-c.x)<gap-1e-8 and max(min(a.y,b.y),min(c.y,d.y))<min(max(a.y,b.y),max(c.y,d.y)):crowding.append((eid,oid))
                if oid!=eid and _cross(a,b,c,d):crossings+=1
                elif oid!=eid:
                    def on(p,u,v):
                        return (u.x==v.x==p.x and min(u.y,v.y)<=p.y<=max(u.y,v.y)) or (u.y==v.y==p.y and min(u.x,v.x)<=p.x<=max(u.x,v.x))
                    if any(on(p,c,d) for p in (a,b)) or any(on(p,a,b) for p in (c,d)):touches.append((eid,oid))
            used.append((eid,a,b))
    actual=[r["edge_id"] for r in geometry["routes"]]
    identity=len(actual)==len(set(actual)) and set(actual)==set(expected)
    return {"passed":identity and not invalid and not collisions and not overlaps and not touches and not boundary_errors and not crowding,
            "relationship_count":len(actual),"invalid_routes":sorted(set(invalid)),
            "obstacle_collisions":sorted(set(collisions)),"overlapping_segments":sorted(set(overlaps)),
            "ambiguous_touches":sorted(set(touches)),"boundary_errors":sorted(set(boundary_errors)),
            "parallel_clearance_violations":sorted(set(crowding)),
            "proper_crossings":crossings,"bend_count":bends,"total_length":length}
