"""Visible labels on fixed station geometry: lines may pass under text.

Presentation never moves a feeder, switch, relationship or canvas boundary.
Label collisions are minimized locally and reported, never hidden by dropping text.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import floor
from collections import defaultdict
from .drawing_rules import estimated_label_text_width
from .station_geometry import Rect
from .station_region_options import option, option_schema, _validate


@dataclass(frozen=True)
class StationPresentationOptions:
    label_font_size: float = option(10.0,"开关标签字号","number",1,unit="px")
    label_line_gap: float = option(0.5,"标签行间距","number",0,unit="px")
    label_gap: float = option(3.0,"标签与开关距离","number",0,unit="px")
    label_side_pattern: str = option("alternating","相邻开关标签排列","string",choices=("alternating","same_side"))
    label_search_steps: int = option(4,"标签局部搜索范围","integer",1)
    label_refinement_passes: int = option(3,"标签避让轮数","integer",0)
    text_halo: float = option(1.5,"文字背景描边宽度","number",0,unit="px")
    wire_color: str = option("#344f65","联络线颜色","string")
    text_color: str = option("#172b3a","文字颜色","string")
    focus_fill: str = option("#edf4f8","中心站区域底色","string")
    external_fill: str = option("#f4f6ee","外站区域底色","string")
    region_border: str = option("#9bb4c4","站区边界颜色","string")
    def __post_init__(self): _validate(self)


def _rect(b): return Rect(b['x'],b['y'],b['width'],b['height'])
def _area(a,b): return max(0,min(a.right,b.right)-max(a.x,b.x))*max(0,min(a.bottom,b.bottom)-max(a.y,b.y))
def _box(r):return dict(x=r.x,y=r.y,width=r.width,height=r.height)


class _SpatialIndex:
    def __init__(self,size):self.size=size;self.cells=defaultdict(set);self.boxes={}
    def keys(self,b):
        return [(x,y) for x in range(floor(b.x/self.size),floor(b.right/self.size)+1)
                for y in range(floor(b.y/self.size),floor(b.bottom/self.size)+1)]
    def put(self,key,b):
        if key in self.boxes:
            for cell in self.keys(self.boxes[key]):self.cells[cell].discard(key)
        self.boxes[key]=b
        for cell in self.keys(b):self.cells[cell].add(key)
    def overlap(self,b,exclude=None):
        nearby=set().union(*(self.cells.get(k,set()) for k in self.keys(b)))
        return sum(_area(b,self.boxes[k]) for k in nearby if k!=exclude)


def finalize_station_presentation(geometry,options=None):
    if not geometry.get('step5_passed'):raise ValueError('formal presentation requires verified switch geometry')
    options = StationPresentationOptions(**options) if isinstance(options,dict) else options or StationPresentationOptions()
    result=deepcopy(geometry)
    if not isinstance(options,StationPresentationOptions):raise TypeError('invalid station presentation options')
    canvas=_rect(result['bounds']); font=options.label_font_size
    glyphs={s['node_id']:_rect(s['glyph_bounds']) for s in result['switches']}
    obstacles=list(glyphs.values())+[_rect(b) for r in result['regions'] for b in r['nodes'].values()]
    layout=result['region_layout_options']; fs=layout['font_size']; ids=layout['id_font_size']; padding=layout['region_padding']
    for r in result['regions']:
        b=r['bounds']
        obstacles.append(Rect(b['x']+padding,b['y']+padding,
            max(estimated_label_text_width(r['station_name'],font_size=fs),estimated_label_text_width(r['station_id'],font_size=ids))+6,
            fs+ids+layout['node_padding']+4))
    pitch=result['resolved_options']['lane_pitch']
    fixed_index=_SpatialIndex(font*12)
    for i,b in enumerate(obstacles):fixed_index.put(i,b)
    candidates={}; labels={}
    for s in result['switches']:
        sid=s['node_id']; g=glyphs[sid]
        lines=[s['label'] or '开关未命名',s['raw_id'],s.get('room_name') or '站房未解析']
        width=max(estimated_label_text_width(t,font_size=font) for t in lines)*1.06+2
        height=3*font+2*options.label_line_gap
        row={'node_id':sid,'lines':lines,'font_size':font,'line_gap':options.label_line_gap,
             'text_width':width,'text_height':height}
        variants=[]
        preferred=0 if s['glyph_rotation']==0 else -90
        preferred_side=1 if options.label_side_pattern=='same_side' or s['ordinal']%2==0 else -1
        for rotation in (preferred, -90 if preferred==0 else 0):
            w,h=(width,height) if rotation==0 else (height,width)
            for shift in (0,*[v*pitch for i in range(1,options.label_search_steps+1) for v in (i,-i)]):
                for side in (1,-1):
                    if rotation==0:
                        x=g.right+options.label_gap if side>0 else g.x-options.label_gap-w
                        y=g.y+g.height/2-h/2+shift
                    else:
                        x=g.x+g.width/2-w/2+shift
                        y=g.bottom+options.label_gap if side>0 else g.y-options.label_gap-h
                    b=Rect(x,y,w,h)
                    if b.x<canvas.x or b.right>canvas.right or b.y<canvas.y or b.bottom>canvas.bottom:continue
                    hit=fixed_index.overlap(b)
                    cost=(hit,rotation!=preferred,abs(shift),side!=preferred_side)
                    variants.append((b,rotation,cost,shift))
        if not variants:raise ValueError(f'{sid}: label cannot fit existing canvas; adjust label font/search settings')
        labels[sid]=row;candidates[sid]=variants
    placed={}
    placed_index=_SpatialIndex(font*12)
    order=sorted(labels,key=lambda sid:(-labels[sid]['text_width'],sid))
    def choose(sid):
        def score(v):
            b,rotation,cost,shift=v
            overlap=placed_index.overlap(b,sid)
            # No wire obstacle/cost: covering a relationship is explicitly allowed.
            return (cost[0]>1e-7,cost[0],overlap>1e-7,overlap,*cost[1:])
        return min(candidates[sid],key=score)
    for sid in order:
        placed[sid]=choose(sid);placed_index.put(sid,placed[sid][0])
    for _ in range(options.label_refinement_passes):
        changed=False
        for sid in reversed(order):
            new=choose(sid)
            if new!=placed[sid]:placed[sid]=new;placed_index.put(sid,new[0]);changed=True
        if not changed:break
    overlaps=[];object_hits=[];result['visible_labels']=[]
    for sid in order:
        b,rotation,cost,shift=placed[sid]
        result['visible_labels'].append({**labels[sid],'bounds':_box(b),'rotation':rotation,
            'origin':{'x':b.x,'y':b.y if rotation==0 else b.bottom},
            'shift':shift})
        if cost[0]>1e-7:object_hits.append(sid)
    for i,sid in enumerate(order):
        for oid in order[i+1:]:
            if _area(placed[sid][0],placed[oid][0])>1e-7:overlaps.append([sid,oid])
    result['presentation_options']=asdict(options)
    result['presentation_option_schema']=option_schema(StationPresentationOptions)
    result['presentation_checks']={'label_count':len(labels),'switch_count':len(glyphs),
        'label_overlap_pairs':overlaps,'label_object_collisions':object_hits,
        'line_overlap_allowed':True,'geometry_unchanged':True,'canvas_unchanged':True,
        'overlap_free':not overlaps,
        'passed':not object_hits and len(labels)==len(glyphs)}
    result['stage']='station_total'
    result['step6_passed']=result['presentation_checks']['passed']
    result['geometric_layout_verified']=bool(result['step5_passed'] and result['step6_passed'])
    result['pending']=[] if result['step6_passed'] else ['label_object_collision_review']
    return result
