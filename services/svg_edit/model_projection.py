"""Model edits from explicit SVG connection references, never line intersections.

The SVG provider is a transaction planner. Its before/after reference graphs
define the requested change; SQL identities and terminal nodes come from the
bound model. Drawing-only connectors are contracted, not exported as devices.
"""
from collections import defaultdict, deque
from copy import deepcopy
import json
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from uuid import uuid4

EQUIPMENT = 'JBS_PWEQUIPINFO'
TERMINAL = 'JBS_PWTERMINAL'
ROOM = 'JBS_PWROOM'
PHYSICAL = {'breaker_layer', 'compositeswitch_layer', 'disconnector_layer',
            'powertransformer_layer', 'energyconsumer_layer', 'busbarsection_layer',
            'aclinesegment_layer', 'fuse_layer', 'loadbreakswitch_layer'}


def oid(record):
    return record.metadata.get('ObjectID') or record.uid


def unique(rows, key):
    result = {}
    ambiguous=set()
    for row in rows:
        value = row.get(key)
        if value is None or value in ambiguous:continue
        if value in result and result[value] != row:
            ambiguous.add(value);result.pop(value);continue
        result[value] = row
    return result


def projection(doc, equipment, terminal_owners=None):
    """Return connected conductor components containing separate device pins."""
    records = {r.uid:r for r in doc.records.values()
               if not r.is_station and r.layer.lower() != 'text_layer'}
    devices = {u:r for u,r in records.items()
               if oid(r) in equipment or r.layer.lower() in PHYSICAL}
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        parent[root(a)]=root(b)
    def pin(u,v):
        if u not in devices:return ('wire',u)
        # A bus is one electrical node with arbitrarily many drawing taps.
        return (u,'bus' if devices[u].layer.lower()=='busbarsection_layer' else v)
    for u,r in records.items():
        for ref in r.refs:
            other=doc.record_for_alias(ref)
            if other and other.uid in records:
                union(pin(u,other.uid),pin(other.uid,u))
    components=defaultdict(set)
    for p in parent:
        if p[0] in devices:components[root(p)].add(p)
    # A zero-terminal CT drawn as a tap on an already connected conductor
    # does not create a model port. Never bridge its two sides to achieve this:
    # both leads must already belong to the same reference-connected group.
    taps=set()
    for u,r in devices.items():
        if (r.layer.lower()=='currenttransformer_layer' and terminal_owners is not None
                and oid(r) not in terminal_owners):
            groups=[g for g in components.values() if any(p[0]==u for p in g)]
            if len(groups)==1:taps.add(u)
    return devices, [frozenset(p for p in g if p[0] not in taps)
                     for g in components.values() if any(p[0] not in taps for p in g)]


def terminal_binding(doc, tables):
    equipment=unique(tables.get(EQUIPMENT,[]),'EQUIP_ID')
    terminals=unique(tables.get(TERMINAL,[]),'ID')
    by_equipment=defaultdict(list)
    for row in terminals.values():by_equipment[row.get('EQUIP_ID')].append(row)
    devices,components=projection(doc,equipment,set(by_equipment))
    candidates={}
    for group in components:
        known=[{t.get('CONNECTIVITYNODE_ID') for t in by_equipment[oid(devices[p[0]])]
                if t.get('CONNECTIVITYNODE_ID')} for p in group]
        shared=set.intersection(*known) if known and all(known) else set()
        for pin in group:
            r=devices[pin[0]]
            choices=by_equipment[oid(r)]
            # Saved pin bindings retain the correct side of series equipment.
            saved=json.loads(r.element.get('data-model-terminals','{}'))
            neighbor=doc.records.get(pin[1])
            key=oid(neighbor) if neighbor else pin[1]
            saved_id=saved.get(key)
            candidates[pin]={t['ID'] for t in choices
                             if (not shared or t.get('CONNECTIVITYNODE_ID') in shared)
                             and (not saved_id or t['ID']==saved_id)}
    assigned={}
    changed=True
    while changed:
        changed=False
        for pin,choices in candidates.items():
            if pin in assigned:continue
            if len(choices)==1:
                assigned[pin]=next(iter(choices));changed=True;continue
            used={tid for p,tid in assigned.items() if p[0]==pin[0]}
            remaining=choices-used
            if len(remaining)==1:
                assigned[pin]=next(iter(remaining));changed=True
        # Repeated leads on a known terminal can join two graphical groups
        # and expose additional model evidence for their unresolved members.
        components=coalesce(components,assigned)
        for group in components:
            nodes={terminals[assigned[p]].get('CONNECTIVITYNODE_ID') for p in group if p in assigned}
            if len(nodes)!=1:continue
            for p in group:
                if p in assigned:continue
                narrowed={tid for tid in candidates[p] if terminals[tid].get('CONNECTIVITYNODE_ID') in nodes}
                if narrowed and narrowed!=candidates[p]:candidates[p]=narrowed;changed=True
    return devices,coalesce(components,assigned),assigned,terminals


def coalesce(groups, pins):
    """Multiple graphical branches may attach to one physical terminal."""
    result=[]
    for group in groups:
        merged=set(group);ids={pins[p] for p in group if p in pins}
        remaining=[]
        for old in result:
            if ids & {pins[p] for p in old if p in pins}:
                merged.update(old);ids.update(pins[p] for p in old if p in pins)
            else:remaining.append(old)
        result=remaining+[frozenset(merged)]
    return result


def reserve_ids(doc,tables):
    reserved={str(value) for rows in tables.values() for row in rows
              for key,value in row.items() if value is not None and
              (key.endswith('_ID') or key in {'ID','CONNECTIVITYNODE_ID'})}
    doc._reserved_object_ids=reserved


def plan_model_change(before, after, workspace, defaults=None):
    """Apply the reference-graph plan to an isolated SQL workspace clone."""
    defaults=defaults or {}
    tables=workspace.tables
    def complete(table,row):
        columns=getattr(workspace,'columns',{}).get(table,tuple(row))
        return {column:row.get(column) for column in columns}
    eq=unique(tables.get(EQUIPMENT,[]),'EQUIP_ID')
    rooms=unique(tables.get(ROOM,[]),'ROOM_ID')
    old_devices,old_groups,old_pin,old_terms=terminal_binding(before,tables)
    new_devices,new_groups=projection(after,eq,{t.get('EQUIP_ID') for t in tables.get(TERMINAL,[])})
    new_groups=coalesce(new_groups,old_pin)
    old_ids={oid(r) for r in old_devices.values()}
    new_ids={oid(r) for r in new_devices.values()}
    added=new_ids-old_ids; removed=old_ids-new_ids
    old_stations={oid(r):r for r in before.records.values() if r.is_station}
    new_stations={oid(r):r for r in after.records.values() if r.is_station}
    old_groups=set(old_groups)
    changed_groups=[g for g in new_groups if g not in old_groups]
    touched={p[0] for g in changed_groups for p in g}
    touched.update(u for u in old_devices if oid(old_devices[u]) in removed)
    # Multiple representations are legal to view, but must be disambiguated
    # before changing the same physical object through separate instances.
    counts=defaultdict(list)
    for u,r in old_devices.items():counts[oid(r)].append(u)
    for ident,instances in counts.items():
        if len(instances)>1 and touched.intersection(instances):
            raise ValueError(f'设备 {ident} 在图中有多个实例，请先指定唯一模型映射')
    for u in touched:
        if u in old_devices and oid(old_devices[u]) not in eq:
            raise ValueError(f'图元 {oid(old_devices[u])} 未匹配后台设备，不能仅修改图形')
    # Validate changed connection sides, not unrelated sides of every device
    # sharing the edited bus. Existing out-of-scope defects remain baseline.
    old_sides={p for group in old_groups for p in group}
    for group in changed_groups:
        for p in group:
            if p in old_sides and p not in old_pin:
                raise ValueError(f'无法唯一定位 {oid(old_devices[p[0]])} 的连接端子，请补齐图模关联')
    adjacency=after.topology_adjacency(include_virtual=False)
    nearest={}
    def inherited(record):
        if record.uid in nearest:return nearest[record.uid]
        queue=deque([(record.uid,0)]);seen=set();found=[];distance=None
        while queue:
            u,d=queue.popleft()
            if u in seen or (distance is not None and d>distance):continue
            seen.add(u);r=after.records.get(u)
            if not r:continue
            if oid(r) in eq:found.append(eq[oid(r)]);distance=d;continue
            for neighbor in adjacency.get(u,()):queue.append((neighbor,d+1))
        values={}
        for key in ('FEEDER_ID','VOLTAGE_TYPE'):
            choices={r.get(key) for r in found if r.get(key)}
            if defaults.get(key):values[key]=defaults[key]
            elif len(choices)==1:values[key]=next(iter(choices))
            elif len(choices)>1:raise ValueError(f'新增设备 {oid(record)} 的 {key} 有多个候选，请填写模型默认值')
            else:raise ValueError(f'新增设备 {oid(record)} 无法确定 {key}，请在绑定模型时补充默认值')
            table,column=('JBS_PWFEEDERLINE','LINE_ID') if key=='FEEDER_ID' else ('JBS_VOLTAGETYPE','VOLTAGE_ID')
            allowed={r.get(column) for r in tables.get(table,[])}
            if allowed and values[key] not in allowed:
                raise ValueError(f'新增设备的 {key}={values[key]} 不在当前模型字典中')
        nearest[record.uid]=values
        return values
    station_members={ident:after.station_members(r.uid) for ident,r in new_stations.items()}
    type_names=json.loads(resource_path("services/svg_edit/model_types.json").read_text(encoding='utf-8'))
    dictionary=tables.get('JBS_ZD_OBJECT',[])
    def model_type(record):
        psr=record.metadata.get('PSRType')
        semantic=type_names.get(psr)
        codes={r.get('OBJ_CODE') for r in dictionary if r.get('OBJ_ENNAME')==semantic and semantic}
        if len(codes)==1:return next(iter(codes))
        codes={eq[oid(r)].get('EQUIP_TYPE') for r in old_devices.values()
               if oid(r) in eq and r.metadata.get('PSRType')==psr}
        if len(codes)==1:return next(iter(codes))
        raise ValueError(f'新增设备 {oid(record)} 无法确定模型设备类型，请检查类型字典与 model_types.json')
    for ident in added:
        r=next(r for r in new_devices.values() if oid(r)==ident)
        if ident in eq:raise ValueError(f'新增设备ID {ident} 已存在于后台模型')
        owners=[key for key,members in station_members.items() if r.uid in members]
        owner=r.metadata.get('OwnerStation') or (owners[0] if len(owners)==1 else None)
        row={'EQUIP_ID':ident,'EQUIP_NAME':r.display_name,'EQUIP_TYPE':model_type(r),
             **inherited(r),'DSUBSTATION_ID':owner,
             'COMPOSITESWITCH':None}
        tables.setdefault(EQUIPMENT,[]).append(complete(EQUIPMENT,row))
    for ident in new_stations.keys()-old_stations.keys():
        if ident in rooms:raise ValueError(f'新增站房ID {ident} 已存在于模型')
        r=new_stations[ident]
        members=[v for v in tables[EQUIPMENT] if v.get('DSUBSTATION_ID')==ident]
        values={}
        for dest,src in [('FEEDER_ID','FEEDER_ID'),('TOP_VOLTAGE_TYPE','VOLTAGE_TYPE')]:
            choices={v.get(src) for v in members if v.get(src)}
            values[dest]=next(iter(choices)) if len(choices)==1 else defaults.get(src)
        tables.setdefault(ROOM,[]).append(complete(ROOM,{'ROOM_ID':ident,'ROOM_NAME':r.display_name,**values}))
    # Do not silently erase retained, off-canvas members of a deleted container.
    removed_rooms=old_stations.keys()-new_stations.keys()
    retained=[r for r in tables[EQUIPMENT] if r.get('DSUBSTATION_ID') in removed_rooms and r.get('EQUIP_ID') not in removed]
    if retained:raise ValueError('站房仍有图外或保留设备，不能删除其模型容器；请先处理所属关系')
    tables[EQUIPMENT]=[r for r in tables[EQUIPMENT] if r.get('EQUIP_ID') not in removed]
    tables[ROOM]=[r for r in tables.get(ROOM,[]) if r.get('ROOM_ID') not in removed_rooms]
    tables[TERMINAL]=[r for r in tables.get(TERMINAL,[]) if r.get('EQUIP_ID') not in removed]
    # Preserve removed equipment measurements in the operation archive; do
    # not leave their references orphaned in the active SQL copy.
    archived=[deepcopy(r) for r in tables.get('JBS_PWREAL',[]) if r.get('TRAN_ID') in removed]
    if archived:
        tables['JBS_PWREAL']=[r for r in tables['JBS_PWREAL'] if r.get('TRAN_ID') not in removed]
    if any(r.get('COMPOSITESWITCH') in removed for r in tables[EQUIPMENT]):
        raise ValueError('删除后仍有设备引用该组合开关，请先处理组合设备所属关系')
    current_terms=unique(tables[TERMINAL],'ID')
    new_pins={p for g in new_groups for p in g}
    assigned={p:tid for p,tid in old_pin.items() if p in new_pins and tid in current_terms}
    # A changed connector identity does not change the device terminal identity.
    for group in new_groups:
        if group in old_groups:continue
        for pin in sorted(group):
            if pin in assigned:continue
            r=new_devices[pin[0]];ident=oid(r)
            if ident not in added:
                all_owned=[tid for tid,t in current_terms.items() if t.get('EQUIP_ID')==ident]
                displaced={tid for p,tid in old_pin.items() if p[0]==pin[0] and p not in new_pins}
                # Graphical leads are not exclusive owners of SQL terminals.
                # A replaced lead can inherit a terminal still referenced by
                # retained branches. Filtering those terminals as "used" both
                # rejects valid bypasses and can hide a genuine two-side tie.
                candidates=[tid for tid in all_owned if tid in displaced]
                if len(all_owned)==1:
                    tid=all_owned[0] # multiple leads on one consumer/terminal
                elif len(candidates)==1:
                    tid=candidates[0]
                elif not candidates:
                    raise ValueError(f'设备 {ident} 未找到可继承端子，不能自动接线')
                else:
                    raise ValueError(f'设备 {ident} 的变更端子存在多个候选，不能自动接线')
            else:
                tid='EDIT-T-'+uuid4().hex
                t={'ID':tid,'EQUIP_ID':ident,'CONNECTIVITYNODE_ID':None}
                tables[TERMINAL].append(t);current_terms[tid]=t
            assigned[pin]=tid
    new_groups=coalesce(new_groups,assigned)
    changed_groups=[g for g in new_groups if g not in old_groups]
    for group in changed_groups:
        missing=[p for p in group if p not in assigned]
        if missing:
            names=', '.join(sorted({oid(new_devices[p[0]]) for p in missing}))
            raise ValueError(f'新增连接涉及尚未解析的原有端子：{names}；请使用匹配的模型版本或补齐端子关联，本次未修改')
    old_nodes={tid:t.get('CONNECTIVITYNODE_ID') for tid,t in old_terms.items()}
    group_nodes={};node_owners=defaultdict(list)
    for i,group in enumerate(new_groups):
        nodes={old_nodes.get(assigned[p]) for p in group if p in assigned}-{None,''}
        group_nodes[i]=nodes
        for node in nodes:node_owners[node].append(i)
    chosen={}
    for node,indices in node_owners.items():
        # Retain original nodes on the unchanged side; create a separate node
        # on other sides of an inserted switch instead of shorting it out.
        chosen[node]=max(indices,key=lambda i:(new_groups[i] in old_groups,
                          sum(p in old_pin for p in new_groups[i]),-i))
    for i,group in enumerate(new_groups):
        if group in old_groups:continue
        nodes=group_nodes[i]
        available=sorted(n for n in nodes if chosen[n]==i)
        node=available[0] if available else 'EDIT-CN-'+uuid4().hex
        # Explicit bypass merges all members of the old nodes, including
        # attached terminals outside this SVG, preserving shared junctions.
        merge={n for n in available if len(node_owners[n])==1}
        for row in tables[TERMINAL]:
            if row.get('CONNECTIVITYNODE_ID') in merge:row['CONNECTIVITYNODE_ID']=node
        for pin in group:current_terms[assigned[pin]]['CONNECTIVITYNODE_ID']=node
    saved_by_uid=defaultdict(dict)
    for pin,tid in assigned.items():
        neighbor=after.records.get(pin[1])
        saved_by_uid[pin[0]][oid(neighbor) if neighbor else pin[1]]=tid
    for u,saved in saved_by_uid.items():
        new_devices[u].element.set('data-model-terminals',json.dumps(saved,separators=(',',':')))
    validate_projection(after,tables,assigned,changed_groups)
    return {'equipment_added':len(added),'equipment_removed':len(removed),
            'rooms_added':len(new_stations.keys()-old_stations.keys()),
            'rooms_removed':len(removed_rooms),'connections_changed':len(changed_groups),'archived_measurements':archived}


def validate_projection(doc,tables,pins,groups):
    eq=unique(tables[EQUIPMENT],'EQUIP_ID');terms=unique(tables[TERMINAL],'ID')
    for group in groups:
        nodes={terms[pins[p]].get('CONNECTIVITYNODE_ID') for p in group if p in pins}
        if len(nodes)>1:raise ValueError('联合校验失败：图形连接与模型连接节点不一致')
        for pin in group:
            if pin not in pins:continue
            row=terms[pins[pin]]
            if row.get('EQUIP_ID') not in eq or not row.get('CONNECTIVITYNODE_ID'):
                raise ValueError('联合校验失败：端子存在悬空引用')
