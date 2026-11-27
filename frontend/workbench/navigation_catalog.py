"""User-facing tool names and routes."""
WORKSPACE_TITLE = 'GridSketch 配电图工坊'
TOOL_MODULES = (('1', 'SVG 布局优化', 'layout'), ('2', '交互式设备编辑', 'edit'), ('3', '模型驱动绘图', 'generate'))
DIAGRAM_TASKS = (
    ('single_line', '', '单馈线完整单线图'),
    ('tie_relation', '', '馈线联络关系图'),
    ('station_total', '', '全站馈线联络图'),
    ('supply_trace', '', '设备电源追溯图'),
)


def route_title(route):
    if route == 'tools':
        return WORKSPACE_TITLE
    for key, title, _ in TOOL_MODULES:
        if route == f'tools/{key}':
            return title
    for kind, _, title in DIAGRAM_TASKS:
        if route == f'tools/3/{kind}':
            return title
    return WORKSPACE_TITLE
