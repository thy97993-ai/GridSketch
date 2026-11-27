"""Trace path semantics and the shared relation-switch state palette."""
from html import escape

from .relation_switch_style import STATE_LEGEND, relation_state_style
from .trace import SWITCH_TYPE_CODES

STATE_LABELS = {'分位': '分位', '合位（遥信）': '合位',
                '合位（显式假设）': '默认合位', '状态未解析': '状态未解析'}

PATH_STYLES = {
    '当前供电路径': ('#1d4ed8', 'none'),
    '跨馈线可达电源路径': ('#0f766e', 'none'),
    '跨站可达电源路径': ('#475569', 'none'),
    '源端已定位（源母线未解析）': ('#64748b', '9 3 2 3'),
    '备供路径': ('#64748b', '8 5'),
    '多类路径共用段': ('#334155', 'none'),
}


def path_style(labels, *, backup=False):
    labels = set(labels) - {'备供路径'}
    label = ('备供路径' if backup else next(iter(labels)) if len(labels) == 1
             else '多类路径共用段' if labels else '当前供电路径')
    color, dash = PATH_STYLES.get(label, PATH_STYLES['多类路径共用段'])
    return f'stroke:{color};stroke-width:2;stroke-dasharray:{dash}'


def switch_style(attributes):
    state = str(attributes.get('operating_state') or 'unknown').lower()
    state = {'opened': 'open', '断开': 'open'}.get(state, state)
    # An unresolved state must never be promoted to closed by a stale flag.
    defaulted = state == 'closed' and (
        bool(attributes.get('state_assumed'))
        or attributes.get('operating_basis') == 'no_telemetry'
        or bool(attributes.get('state_defaulted'))
        or attributes.get('state_source') == 'model_default_no_telemetry'
    )
    color, state = relation_state_style({'operating_state': state, 'state_defaulted': defaulted})
    label = next((label for s, d, _, label in STATE_LEGEND
                  if s == state and d == defaulted), '状态未解析')
    return color, state, label


def switch_record(node):
    if getattr(node, 'kind', None) != 'equipment' or str(node.symbol_key) not in SWITCH_TYPE_CODES:
        return None
    color, state, label = switch_style(node.attributes)
    return {'id': str(node.raw_id or node.node_id), 'name': node.label,
            'color': color, 'state': state, 'label': label}


def collapsed_state_markup(node, point):
    records = node.attributes.get('trace_collapsed_switch_states', ())
    groups = {}
    for record in records:
        groups.setdefault((record['color'], record['label']), {})[record['id']] = record
    parts = []
    for index, ((color, label), members) in enumerate(sorted(groups.items())):
        title = label + '：' + '；'.join(f"{r['name']} [{r['id']}]" for r in members.values())
        parts.append(
            f'<g class="trace-collapsed-switch-state" data-switch-ids="{escape(",".join(members), quote=True)}" '
            f'transform="translate({point.x:.2f} {point.y - 30 - index * 16:.2f})">'
            f'<title>{escape(title)}</title><rect x="-45" y="-11" width="90" height="15" rx="3" '
            f'fill="white" stroke="{color}"/><text text-anchor="middle" font-size="11" '
            f'fill="{color}">{STATE_LABELS[label]} ×{len(members)}</text></g>')
    return ''.join(parts)
