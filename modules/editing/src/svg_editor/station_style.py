"""Resolve nearby drawing styles without coupling editing to a renderer.

The source-drawing dialect uses presentation attributes, simple CSS selectors
and inline declarations. Preserve the cascade for these selectors and freeze
the selected appearance into inline style on new elements only.
"""
import json
import math
import re
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled


def _local(node):
    return node.tag.rsplit('}', 1)[-1] if isinstance(node.tag, str) else ''


def _declarations(text):
    return dict((k.strip(), v.strip()) for k, v in
                (part.split(':', 1) for part in text.split(';') if ':' in part))


def _matches(selector, node):
    # Deliberately no inference from unsupported complex CSS selectors.
    match = re.fullmatch(r'([\w-]+|\*)?((?:[.#][\w-]+)*)', selector.strip())
    if not match:
        return False
    tag, suffix = match.groups()
    if tag and tag != '*' and tag != _local(node):
        return False
    for kind, value in re.findall(r'([.#])([\w-]+)', suffix):
        if kind == '#' and node.get('id') != value:
            return False
        if kind == '.' and value not in node.get('class', '').split():
            return False
    return True


def _context(doc):
    root = doc.tree.getroot()
    cached = getattr(doc, '_station_style_context', None)
    if cached is not None and cached[0] is root:
        return cached[1:]
    parents = {child: parent for parent in root.iter() for child in parent}
    rules = []
    for node in root.iter():
        if _local(node) == 'style':
            css = re.sub(r'/\*.*?\*/', '', node.text or '', flags=re.S)
            for selectors, body in re.findall(r'([^{}]+)\{([^{}]*)\}', css):
                for selector in selectors.split(','):
                    rules.append((selector.strip(), _declarations(body)))
    doc._station_style_context = (root, parents, rules)
    return parents, rules


def _effective(node, parents, rules):
    chain = []
    while node is not None:
        chain.append(node)
        node = parents.get(node)
    result = {}
    for node in reversed(chain):
        local = {k: (0, 0, 0, v) for k, v in node.attrib.items()
                 if k in {'fill', 'stroke', 'stroke-width', 'font-family'}}
        for order, (selector, values) in enumerate(rules, 1):
            if _matches(selector, node):
                specificity = selector.count('#') * 100 + selector.count('.') * 10 + bool(re.match(r'^\w', selector))
                for k, v in values.items():
                    important = int('!important' in v)
                    candidate = (important, specificity, order, v.replace('!important', '').strip())
                    if k not in local or candidate[:3] >= local[k][:3]:
                        local[k] = candidate
        for k, v in _declarations(node.get('style', '')).items():
            candidate = (int('!important' in v), 1000, 0, v.replace('!important', '').strip())
            if k not in local or candidate[:3] >= local[k][:3]:
                local[k] = candidate
        for k, value in local.items():
            if value[3] != 'inherit':
                result[k] = value[3]
    return result


def resolve(doc, role, point):
    config = json.loads(resource_path("modules/editing/src/svg_editor/station_style.json").read_text(encoding='utf-8'))
    defaults = dict(config['conductor' if role in {'wire', 'busbar'} else role])
    width = config['local_stroke_widths'].get(role)
    if width is not None:
        if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width) or width <= 0:
            raise ValueError(f'站房线宽 {role} 必须为正数')
        defaults['stroke-width'] = str(width)
    layers = {'frame': {'Substation_Layer'}, 'busbar': {'BusbarSection_Layer'}, 'wire': {'ConnLine_Layer'}, 'conductor': {'BusbarSection_Layer', 'ConnLine_Layer', 'ACLineSegment_Layer'}, 'text': {'Text_Layer'}}[role]
    candidates = sorted((r for r in doc.records.values() if r.layer in layers and r.bounds),
                        key=lambda r: math.dist(r.bounds.center, point))
    parents, rules = _context(doc)
    for record in candidates:
        for node in record.element.iter():
            if _local(node) not in ({'text'} if role == 'text' else {'rect', 'polygon', 'polyline', 'path', 'line'}):
                continue
            values = _effective(node, parents, rules)
            color = values.get('fill' if role == 'text' else 'stroke')
            if not color or color in {'none', 'transparent', 'currentColor'}:
                continue
            result = dict(defaults)
            result.update({k: v for k, v in values.items() if k in defaults})
            if width is not None:
                result['stroke-width'] = str(width)
            return result
    return defaults


def apply(node, values):
    node.attrib.update(values)
    # Inline declarations avoid accidental voltage-class colouring of frames.
    node.set('style', node.get('style', '').rstrip(';') + ';' + ';'.join(f'{k}:{v}' for k, v in values.items()))


def normalize_device_strokes(doc, group, point):
    """Give copied device strokes a consistent width in drawing coordinates.

    Inline instance geometry using the editor's existing symbol convention;
    never edit shared definitions. Terminal markers retain their own style.
    """
    from copy import deepcopy
    import xml.etree.ElementTree as ET
    width=float(resolve(doc,'wire',point)['stroke-width'])
    symbols={n.get('id'):n for n in doc.tree.getroot().iter() if n.get('id')}
    parents,rules=_context(doc)
    identity=(1.,0.,0.,1.,0.,0.)

    def visit(node, inherited, stack=()):
        matrix=doc._matrix_multiply(inherited,doc._parse_transform(node.get('transform','')))
        for index,child in enumerate(list(node)):
            if _local(child)=='use':
                href=child.get('{http://www.w3.org/1999/xlink}href') or child.get('href','')
                key=href.removeprefix('#')
                if key=='terminal' or key not in symbols or key in stack:continue
                source=symbols[key]
                # Preserve instance placement exactly as display-use expansion.
                replacement=ET.Element(doc._svg_tag('g'),{k:v for k,v in child.attrib.items()
                    if k.rsplit('}',1)[-1] not in {'href','x','y','width','height','transform'}})
                replacement.set('transform',child.get('transform','')+
                    f" translate({child.get('x','0')} {child.get('y','0')}) "+source.get('transform',''))
                for original in source:
                    copied=deepcopy(original)
                    for before,after in zip(original.iter(),copied.iter()):
                        # Freeze source presentation before leaving its CSS ancestry.
                        values=_effective(before,parents,rules)
                        apply(after,{k:v for k,v in values.items() if k in {'stroke','stroke-width','fill'}})
                    replacement.append(copied)
                node.remove(child);node.insert(index,replacement)
                visit(replacement,matrix,(*stack,key))
            else:
                visit(child,matrix,stack)
        if _local(node) in {'line','polyline','polygon','path','rect','circle','ellipse'}:
            stroke=_declarations(node.get('style','')).get('stroke',node.get('stroke'))
            if stroke and stroke not in {'none','transparent'}:
                scale=max(math.hypot(matrix[0],matrix[1]),math.hypot(matrix[2],matrix[3]))
                if scale>1e-12:apply(node,{'stroke-width':f'{width/scale:.12g}'})

    visit(group,identity)
