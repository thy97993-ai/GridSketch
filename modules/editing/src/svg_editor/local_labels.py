"""Read-only label relocation plans and world-coordinate application."""
from .local_geometry import blocked, overlaps


def clear_contact(doc, point, obstacles_by_record, clearance, steps=3):
    """Move only labels obstructing this requested electrical contact.

    Text is never discarded as an obstacle. All proposed positions must clear
    both the contact and the existing drawing. Mutation belongs to the caller's
    edit transaction.
    """
    return _relocate(obstacles_by_record,clearance,steps,
                     lambda boxes:any(blocked(point,point,b) for b in boxes))


def avoid_shapes(doc, shapes, obstacles_by_record, clearance, steps=3):
    """Locally move obstructing labels, retaining all non-text obstacles."""
    return _relocate(obstacles_by_record,clearance,steps,
                     lambda boxes:any(overlaps(a,b) for a in shapes for b in boxes),shapes)


def titles_above_frame(uids, frame, obstacles_by_record, occupied, clearance):
    """Keep a station's own caption outside a frame extended upwards."""
    records=list(obstacles_by_record);moves=[]
    for index,(record,boxes) in enumerate(records):
        if record.uid not in uids or not boxes:continue
        left,top=min(b[0] for b in boxes),min(b[1] for b in boxes)
        right,bottom=max(b[2] for b in boxes),max(b[3] for b in boxes)
        base_x=(frame[0]+frame[2]-left-right)/2
        base_y=frame[1]-clearance-bottom
        obstacles=[frame,*occupied,*(b for i,(_,bs) in enumerate(records) if i!=index for b in bs)]
        for up,side in ((u,s) for u in range(3) for s in (0,-1,1)):
            dx=base_x+side*(right-left+clearance)
            dy=base_y-up*(bottom-top+clearance)
            moved=[(b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy) for b in boxes]
            if any(overlaps(a,b) for a in moved for b in obstacles):continue
            records[index]=record,moved;moves.append((record.uid,dx,dy));break
        else:raise ValueError('站房标题附近没有无重叠位置')
    return records,tuple(moves)


def _relocate(obstacles_by_record, clearance, steps, conflicts, occupied=()):
    records = list(obstacles_by_record)
    moves = []
    for index, (record, boxes) in enumerate(records):
        if record.layer.lower() != 'text_layer' or not conflicts(boxes):
            continue
        left,top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right,bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
        width,height = right-left, bottom-top
        candidates = []
        for step in range(1, steps+1):
            for dx,dy in ((step*(width+clearance),0),(-step*(width+clearance),0),
                          (0,step*(height+clearance)),(0,-step*(height+clearance))):
                candidates.append((dx*dx+dy*dy,dx,dy))
        obstacles = [*occupied,*(b for i,(_,bs) in enumerate(records) if i!=index for b in bs)]
        for _,dx,dy in sorted(candidates):
            moved = [(b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy) for b in boxes]
            if conflicts(moved):
                continue
            if any(overlaps(a,b) for a in moved for b in obstacles):
                continue
            records[index] = record,moved
            moves.append((record.uid,dx,dy))
            break
        else:
            raise ValueError(f'目标接点被标签“{record.display_name}”遮挡，附近未找到可用标签位置，本次未修改图纸')
    return records,tuple(moves)


def apply_moves(doc, moves):
    """Apply world-space translations even inside transformed SVG layers."""
    parents = {child: parent for parent in doc.tree.getroot().iter() for child in parent}
    for uid,dx,dy in moves:
        element = doc.records[uid].element
        matrix,parent = (1,0,0,1,0,0),parents.get(element)
        while parent is not None:
            matrix = doc._matrix_multiply(doc._parse_transform(parent.get('transform','')),matrix)
            parent = parents.get(parent)
        a,b,c,d,_,_ = matrix
        det = a*d-b*c
        if abs(det)<1e-12:
            raise ValueError('标签所在图层的变换不可逆，无法安全调整标签位置')
        local_dx,local_dy = (d*dx-c*dy)/det,(-b*dx+a*dy)/det
        element.set('transform',f'translate({local_dx:.9f},{local_dy:.9f}) '+element.get('transform',''))
