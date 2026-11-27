"""Shared tie_relation / station_total relation-switch colors and glyphs."""
from typing import Mapping

STATE_LEGEND = (
    ('open', False, '#dc2626', '分位'),
    ('closed', False, '#7c3aed', '合位（遥信）'),
    ('closed', True, '#d97706', '合位（显式假设）'),
)
STATE_COLORS = {(state, defaulted): color for state, defaulted, color, _ in STATE_LEGEND}

def relation_state_style(attributes: Mapping[str, object]) -> tuple[str, str]:
    classification = str(attributes.get("classification") or "")
    state = str(attributes.get("operating_state") or "unknown")
    if state == "open":
        return STATE_COLORS['open', False], "open"
    if (
        classification == "assumed_closed_cross_feeder"
        or bool(attributes.get("state_defaulted"))
        or str(attributes.get("state_source") or "")
        == "model_default_no_telemetry"
    ):
        return STATE_COLORS['closed', True], "closed"
    if state == "closed":
        return STATE_COLORS['closed', False], "closed"
    return "#64748b", "unknown"


def _breaker_markup(color: str, state: str) -> str:
    fill = color if state in {"open", "closed"} else "#ffffff"
    dash = ' stroke-dasharray="3 2"' if state == "unknown" else ""
    opening_mark = (
        '<line x1="0" y1="-4.6" x2="0" y2="4.6" '
        'stroke="#f8fafc" stroke-width="2.4"/>'
        if state == "open" else ""
    )
    return (
        '<g class="breaker" transform="rotate(90) scale(1.35)">'
        f'<path d="M-15 0H-9.52 M9.52 0H15" stroke="{color}" '
        f'stroke-width="3" fill="none"{dash}/>'
        f'<rect x="-9.23" y="-4.3" width="18.46" height="8.6" '
        f'fill="{fill}" stroke="{color}" stroke-width="2.4"{dash}/>'
        f"{opening_mark}</g>"
    )


def _load_break_switch_markup(color: str, state: str) -> str:
    path = (
        "M-15 0H-5.625 M-5.625 0L1.406-7.268 M5.625-1.875V1.875 M5.625 0H15"
        if state != "closed"
        else "M-15 0H-5.625 M-5.625 0L5.741-2.46 M5.625-3.165V1.875 M5.625 0H15"
    )
    dash = ' stroke-dasharray="3 2"' if state == "unknown" else ""
    return (
        '<g class="load-break-switch" transform="rotate(90) scale(1.35)" '
        f'fill="none" stroke="{color}" stroke-width="2.8" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="{path}"{dash}/><circle cx="3.983" cy="0" r="1.8" '
        f'fill="#f8fafc"{dash}/></g>'
    )


def _disconnector_markup(color: str, state: str) -> str:
    blade = (
        '<line x1="-3.463" y1="0" x2="4.93" y2="-8.392"/>'
        if state != "closed"
        else '<line x1="-3.463" y1="0" x2="7.179" y2="-2.414"/>'
    )
    dash = ' stroke-dasharray="3 2"' if state == "unknown" else ""
    return (
        '<g class="disconnector" transform="rotate(90) scale(1.35)" '
        f'fill="none" stroke="{color}" stroke-width="3.1" '
        f'stroke-linecap="round" stroke-linejoin="round"{dash}>'
        '<line x1="-15" y1="0" x2="-3.463" y2="0"/>'
        f"{blade}"
        '<line x1="6.608" y1="-1.678" x2="6.608" y2="1.678"/>'
        '<line x1="6.608" y1="0" x2="15" y2="0"/></g>'
    )


def _ground_disconnector_markup(color: str, state: str) -> str:
    blade = (
        '<line x1="0" y1="0" x2="6.845" y2="-7.174"/>'
        if state != "closed"
        else '<line x1="0" y1="0" x2="10.435" y2="-3.261"/>'
    )
    dash = ' stroke-dasharray="3 2"' if state == "unknown" else ""
    return (
        '<g class="ground-disconnector" transform="rotate(90) scale(1.35)" '
        f'fill="none" stroke="{color}" stroke-width="2.4" '
        f'stroke-linecap="round" stroke-linejoin="round"{dash}>'
        '<line x1="-15.652" y1="-2.609" x2="-15.652" y2="2.609"/>'
        '<line x1="-13.043" y1="-4.894" x2="-13.043" y2="5.217"/>'
        '<line x1="-10.435" y1="-7.503" x2="-10.435" y2="7.503"/>'
        '<line x1="-10.435" y1="0" x2="0.323" y2="0"/>'
        f"{blade}"
        '<line x1="10.435" y1="-2.609" x2="10.435" y2="2.609"/>'
        '<line x1="10.435" y1="0" x2="15.976" y2="0"/></g>'
    )


def relation_switch_markup(symbol_key: str, color: str, state: str) -> str:
    symbol_key = str(symbol_key or "")
    if symbol_key == "1706":
        return _load_break_switch_markup(color, state)
    if symbol_key in {"1708", "1322"}:
        return _disconnector_markup(color, state)
    if symbol_key in {"1709", "1323"}:
        return _ground_disconnector_markup(color, state)
    return _breaker_markup(color, state)



def horizontal_relation_switch_markup(symbol_key: str, color: str, state: str, span: float) -> str:
    """Fit the shared glyph between existing horizontal route terminals."""
    left, right = (-15.652, 15.976) if str(symbol_key) in {'1709', '1323'} else (-15.0, 15.0)
    width = right-left
    scale = span / (1.35*width)
    offset = -(left+right)/2*span/width
    return (f'<g transform="translate({offset:g} 0) scale({scale:g}) rotate(-90)">'
            + relation_switch_markup(symbol_key,color,state) + '</g>')
