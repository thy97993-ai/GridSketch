"""Pure geometry for compact, free-standing station bay layouts.

Coordinates are relative to the station's top-left corner.  This module owns
no topology or SVG mutation and deliberately has no dependency on the layout or
5.3 layout implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
import re
from typing import Iterable, Mapping
import unicodedata


Point = tuple[float, float]
_CONFIG_PATH = resource_path("modules/editing/src/svg_editor/station_layout.json")
_FLOAT_KEYS = (
    "device_gap",
    "lead_length",
    "bay_pitch",
    "border_margin",
    "label_font_size",
    "title_font_size",
    "line_height_ratio",
    "title_gap",
)
_INT_KEYS = ("label_max_units",)
_CONFIG_KEYS = frozenset((*_FLOAT_KEYS, *_INT_KEYS))


@dataclass(frozen=True)
class StationLayoutPlan:
    width: float
    height: float
    bay_pitch: float
    bus_y: float
    device_y: float
    cable_y: float
    device_axis: Point
    bay_xs: tuple[float, ...]
    label_positions: tuple[Point, ...]
    title_position: Point
    label_lines: tuple[tuple[str, ...], ...]
    label_anchor: str = 'start'
    bus_xs: tuple[float, float] | None = None


def settings(config: Mapping[str, object] | None = None) -> dict[str, float | int]:
    """Load the shared JSON defaults, merge overrides, and validate once."""
    try:
        raw = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"站房布局配置无法读取：{exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("站房布局配置根节点必须是对象")
    if config is not None:
        if not isinstance(config, Mapping):
            raise ValueError("站房布局覆盖配置必须是映射")
        unknown = sorted(set(config) - _CONFIG_KEYS)
        if unknown:
            raise ValueError("未知站房布局参数：" + "、".join(str(key) for key in unknown))
        raw.update(config)
    missing = sorted(_CONFIG_KEYS - set(raw))
    if missing:
        raise ValueError("站房布局配置缺少参数：" + "、".join(missing))
    unknown = sorted(set(raw) - _CONFIG_KEYS)
    if unknown:
        raise ValueError("未知站房布局参数：" + "、".join(str(key) for key in unknown))

    values: dict[str, float | int] = {}
    for key in _FLOAT_KEYS:
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"站房布局参数 {key} 必须是正数")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError(f"站房布局参数 {key} 必须是正数")
        values[key] = numeric
    for key in _INT_KEYS:
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"站房布局参数 {key} 必须是正整数")
        values[key] = value
    return values


def _character_units(character: str) -> int:
    return 2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1


def wrap_label(text: str, max_units: int) -> tuple[str, ...]:
    """Wrap a label deterministically using East-Asian display-width units."""
    if not isinstance(text, str):
        raise ValueError("标签必须是字符串")
    if isinstance(max_units, bool) or not isinstance(max_units, int) or max_units < 1:
        raise ValueError("label_max_units 必须是正整数")
    if '\n' in text:
        return tuple(line for paragraph in text.splitlines() if paragraph.strip()
                     for line in wrap_label(paragraph,max_units)) or ('',)
    value = " ".join(text.strip().split())
    if not value:
        return ("",)

    lines: list[str] = []
    current: list[str] = []
    used = 0
    tokens = re.findall(r"\d+|.", value)
    for token in tokens:
        units = sum(_character_units(character) for character in token)
        if current and used + units > max_units:
            line = "".join(current).rstrip()
            if line:
                lines.append(line)
            current = []
            used = 0
        if token.isspace() and not current:
            continue
        if not current and units > max_units:
            lines.append(token)
            continue
        current.append(token)
        used += units
    line = "".join(current).rstrip()
    if line:
        lines.append(line)
    return tuple(lines) or ("",)


def _estimated_text_width(text: str, font_size: float) -> float:
    width = 0.0
    for character in text:
        if character.isspace():
            width += font_size * 0.35
        elif _character_units(character) == 2:
            width += font_size
        else:
            width += font_size * 0.6
    return width


def plan_bays(
    half_lengths: Iterable[float],
    names: Iterable[str],
    busbar_position: str = "top",
    config: Mapping[str, object] | None = None,
) -> StationLayoutPlan:
    """Plan one bus, parallel bay devices, and one cable head per bay."""
    cfg = settings(config)
    raw_lengths = tuple(half_lengths)
    labels = tuple(names)
    if not raw_lengths:
        raise ValueError("站房至少需要 1 个间隔")
    if len(raw_lengths) != len(labels):
        raise ValueError("设备半长与间隔名称数量必须一致")
    if any(not isinstance(name, str) for name in labels):
        raise ValueError("间隔名称必须是字符串")

    lengths: list[float] = []
    for value in raw_lengths:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("设备半长必须是正数")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            raise ValueError("设备半长必须是正数")
        lengths.append(numeric)

    side = busbar_position.strip().lower() if isinstance(busbar_position, str) else ""
    if side not in {"top", "bottom"}:
        raise ValueError("母线位置仅支持 top 或 bottom")

    label_lines = tuple(
        wrap_label(name, int(cfg["label_max_units"])) for name in labels
    )
    font_size = float(cfg["label_font_size"])
    line_height = font_size * float(cfg["line_height_ratio"])
    label_widths = tuple(
        max((_estimated_text_width(line, font_size) for line in lines), default=0.0)
        for lines in label_lines
    )
    label_half_heights = tuple(
        (len(lines) - 1) * line_height / 2.0 + font_size
        for lines in label_lines
    )

    largest_half = max(lengths)
    gap = float(cfg["device_gap"])
    pitch = max(
        float(cfg["bay_pitch"]),
        2.0 * largest_half + gap,
        gap + max(label_widths, default=0.0) + gap,
    )
    margin = float(cfg["border_margin"])
    label_offset = gap
    left_gutter = pitch / 2.0
    right_gutter = max(pitch / 2.0, label_offset + max(label_widths, default=0.0))
    width = 2.0 * margin + left_gutter + right_gutter + pitch * (len(lengths) - 1)
    bay_xs = tuple(margin + left_gutter + pitch * index for index in range(len(lengths)))

    body_half = max(largest_half, max(label_half_heights, default=0.0))
    content_top = (
        margin + float(cfg["title_font_size"]) + float(cfg["title_gap"])
    )
    lead = float(cfg["lead_length"])
    body_depth = 2.0 * lead + 2.0 * body_half
    height = content_top + body_depth + margin
    if side == "top":
        bus_y = content_top
        device_y = bus_y + lead + body_half
        cable_y = device_y + body_half + lead
        axis = (0.0, 1.0)
    else:
        cable_y = content_top
        device_y = cable_y + lead + body_half
        bus_y = device_y + body_half + lead
        axis = (0.0, -1.0)

    label_positions = tuple(
        (
            x + label_offset,
            device_y - (len(lines) - 1) * line_height / 2.0,
        )
        for x, lines in zip(bay_xs, label_lines)
    )
    return StationLayoutPlan(
        width=width,
        height=height,
        bay_pitch=pitch,
        bus_y=bus_y,
        device_y=device_y,
        cable_y=cable_y,
        device_axis=axis,
        bay_xs=bay_xs,
        label_positions=label_positions,
        title_position=(width / 2.0, margin + float(cfg["title_font_size"])),
        label_lines=label_lines,
    )
