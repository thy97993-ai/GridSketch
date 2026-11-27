"""Explicit non-electrical overpasses; logical paths and references stay intact."""
import json
import math
import xml.etree.ElementTree as ET
from .local_geometry import WireObstacle


def traversable(boxes, radius):
    result=[]
    for box in boxes:
        if isinstance(box,WireObstacle):
            copy=WireObstacle(box.start,box.end,box.radius)
            copy.allow_crossing=True
            copy.endpoint_clearance=radius+box.radius
            result.append(copy)
        else:result.append(box)
    return result


def detect(path, obstacles_by_record, radius):
    found=[]
    for index,(a,b) in enumerate(zip(path,path[1:])):
        dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
        if not length:continue
        for record,boxes in obstacles_by_record:
            for box in boxes:
                if not isinstance(box,WireObstacle):continue
                ex,ey=box.end[0]-box.start[0],box.end[1]-box.start[1]
                det=dx*ey-dy*ex
                if abs(det)<1e-10 or abs(dx*ex+dy*ey)>1e-8:continue
                ox,oy=box.start[0]-a[0],box.start[1]-a[1]
                t=(ox*ey-oy*ex)/det;u=(ox*dy-oy*dx)/det
                if not (0<t<1 and 0<u<1):continue
                if min(t,1-t)*length<radius+.05 or min(u,1-u)*math.hypot(ex,ey)<radius+box.radius:return None
                x,y=a[0]+t*dx,a[1]+t*dy
                near=next((v for v in found if v['index']==index and math.dist((x,y),(v['x'],v['y']))<v['r']+radius),None)
                if near:
                    left=min(near['t']*length-near['r'],t*length-radius)
                    right=max(near['t']*length+near['r'],t*length+radius)
                    if left<.05 or right>length-.05:return None
                    near['t']=(left+right)/(2*length)
                    near['x'],near['y']=a[0]+near['t']*dx,a[1]+near['t']*dy
                    near['r']=(right-left)/2
                    if record.uid not in near['other']:near['other'].append(record.uid)
                else:
                    found.append(dict(x=x,y=y,dx=dx/length,dy=dy/length,r=radius,other=[record.uid],index=index,t=t))
    return found


def decorate(doc, group, path, markers):
    if not markers:return
    from . import station_style
    parents,rules=station_style._context(doc)
    background='#ffffff'
    for node in doc.tree.getroot().iter():
        if node.get('id','').lower()=='background_layer':
            for shape in node.iter():
                fill=station_style._effective(shape,parents,rules).get('fill')
                if fill and fill!='none':background=fill;break
            break
    polyline=group[0]
    style=station_style._declarations(polyline.get('style',''))
    color=style.get('stroke',polyline.get('stroke','#b94842'))
    width=float(style.get('stroke-width',polyline.get('stroke-width','.1')))
    polyline.set('stroke-opacity','0')
    polyline.set('style',polyline.get('style','')+';stroke-opacity:0')
    group.set('data-editor-crossings',json.dumps(markers,separators=(',',':')))
    visual=ET.SubElement(group,doc._svg_tag('g'),{'data-editor-decoration':'crossing','pointer-events':'none'})
    commands=[f'M {path[0][0]} {path[0][1]}']
    for index,b in enumerate(path[1:]):
        for m in sorted((m for m in markers if m['index']==index),key=lambda m:m['t']):
            x,y,dx,dy,r=(m[k] for k in ('x','y','dx','dy','r'))
            a=(x-dx*r,y-dy*r);end=(x+dx*r,y+dy*r)
            nx,ny=-dy,dx
            curve=f'M {a[0]} {a[1]} C {a[0]+nx*r*1.34} {a[1]+ny*r*1.34} {end[0]+nx*r*1.34} {end[1]+ny*r*1.34} {end[0]} {end[1]}'
            ET.SubElement(visual,doc._svg_tag('path'),{'d':curve,'fill':'none','stroke':background,'stroke-width':str(width+.12),'stroke-linecap':'round'})
            commands.append(f'L {a[0]} {a[1]} '+curve[curve.index('C '):])
        commands.append(f'L {b[0]} {b[1]}')
    ET.SubElement(visual,doc._svg_tag('path'),{'d':' '.join(commands),'fill':'none','stroke':color,'stroke-width':str(width),'stroke-linejoin':'round'})


def envelopes(markers, margin):
    """Reserve the visible bridge and its halo for subsequent edits."""
    result=[]
    for m in markers:
        x,y,dx,dy,r=(m[k] for k in ('x','y','dx','dy','r'))
        nx,ny=-dy,dx
        points=[(x+dx*r*s+nx*r*1.005*h,y+dy*r*s+ny*r*1.005*h)
                for s in (-1,1) for h in (0,1)]
        padding=margin+.06
        result.append((min(p[0] for p in points)-padding,min(p[1] for p in points)-padding,
                       max(p[0] for p in points)+padding,max(p[1] for p in points)+padding))
    return result
