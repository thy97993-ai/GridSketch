"""Small geometry predicates shared by local edit planners.

Wire obstacles reserve a stroked segment, not its entire bounding rectangle.
Their rectangular bounds are only used to construct the routing grid.
"""
import math


class WireObstacle(tuple):
    def __new__(cls, start, end, radius):
        obj = super().__new__(cls, (min(start[0],end[0])-radius,
                                   min(start[1],end[1])-radius,
                                   max(start[0],end[0])+radius,
                                   max(start[1],end[1])+radius))
        obj.start, obj.end, obj.radius = start, end, radius
        return obj


def point_distance(p, a, b):
    dx,dy = b[0]-a[0],b[1]-a[1]
    length = dx*dx+dy*dy
    t = max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length)) if length else 0.
    return math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)


def segment_distance(a,b,c,d):
    def cross(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    if (max(min(a[0],b[0]),min(c[0],d[0])) <= min(max(a[0],b[0]),max(c[0],d[0]))
        and max(min(a[1],b[1]),min(c[1],d[1])) <= min(max(a[1],b[1]),max(c[1],d[1]))
        and cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0):
        return 0.
    return min(point_distance(a,c,d),point_distance(b,c,d),point_distance(c,a,b),point_distance(d,a,b))


def blocked(a,b,box):
    if isinstance(box,WireObstacle):
        if getattr(box,'allow_crossing',False):
            dx,dy=b[0]-a[0],b[1]-a[1]
            ex,ey=box.end[0]-box.start[0],box.end[1]-box.start[1]
            determinant=dx*ey-dy*ex
            if abs(determinant)>1e-10 and abs(dx*ex+dy*ey)<1e-8:
                u=((box.start[0]-a[0])*dy-(box.start[1]-a[1])*dx)/determinant
                if min(u,1-u)*math.hypot(ex,ey)>getattr(box,'endpoint_clearance',.3):
                    return False
        return segment_distance(a,b,box.start,box.end) < box.radius-1e-9
    low,high = 0.,1.
    for p,q,lo,hi in zip(a,b,box[:2],box[2:]):
        delta=q-p
        if abs(delta)<1e-10:
            if p<=lo or p>=hi:
                return False
        else:
            t1,t2=sorted(((lo-p)/delta,(hi-p)/delta))
            low,high=max(low,t1),min(high,t2)
    return low<high and high>0 and low<1


def overlaps(a,b):
    if not (a[0]<b[2]-1e-9 and a[2]>b[0]+1e-9 and a[1]<b[3]-1e-9 and a[3]>b[1]+1e-9):
        return False
    if isinstance(a,WireObstacle) and isinstance(b,WireObstacle):
        return segment_distance(a.start,a.end,b.start,b.end)<a.radius+b.radius-1e-9
    if isinstance(a,WireObstacle):
        a,b=b,a
    if isinstance(b,WireObstacle):
        if blocked(b.start,b.end,a):
            return True
        corners=((a[0],a[1]),(a[2],a[1]),(a[2],a[3]),(a[0],a[3]))
        return min(segment_distance(b.start,b.end,c,d) for c,d in zip(corners,corners[1:]+corners[:1]))<b.radius-1e-9
    return True


def wire_boxes(points,margin):
    return [WireObstacle(a,b,margin) for a,b in zip(points,points[1:])]
