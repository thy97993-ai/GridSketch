"""Centralized, process-startup configuration for the layout engine layout engine."""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from types import MappingProxyType
from typing import Any


CONFIG_ENV = "GRIDSKETCH_SVG_LAYOUT_CONFIG"
DEFAULT_CONFIG_PATH = resource_path("modules/layout/config/defaults.json")

_PARAMETERS: tuple[dict[str, Any], ...] = (
    {"key": "target_line_width", "label": "目标线路宽度", "group": "基础布局", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "目标电气线路的最终有效线宽。"},
    {"key": "text_avoidance_radii", "label": "文字避让半径", "group": "文字避让", "type": "list", "minimum": 0.0, "exclusive_minimum": True, "strictly_increasing": True, "description": "按文字参考高度倍数尝试的位移半径，须为严格递增的正数列表。"},
    {"key": "text_avoidance_max_passes", "label": "文字避让最大轮数", "group": "文字避让", "type": "int", "minimum": 1, "description": "整图文字局部避让的最大迭代轮数。"},
    {"key": "canvas_crop_padding_ratio", "label": "画布裁切留白比例", "group": "画布裁切", "type": "float", "minimum": 0.0, "description": "可见业务内容四周按内容宽高保留的比例。"},
    {"key": "station_route_clearance", "label": "站房线路安全间距", "group": "线路路由", "type": "float", "minimum": 0.0, "description": "线路与站房边界之间的附加安全距离。"},
    {"key": "external_max_tracks_per_axis", "label": "单轴最大候选轨道数", "group": "站外路由", "type": "int", "minimum": 2, "description": "站外稀疏路由图在每个坐标轴保留的最大轨道数。"},
    {"key": "external_max_astar_states_per_chain", "label": "单链最大搜索状态数", "group": "站外路由", "type": "int", "minimum": 1, "description": "每条站外逻辑链允许展开的 A* 状态上限。"},
    {"key": "external_max_astar_chain_attempts", "label": "整图最大 A* 尝试次数", "group": "站外路由", "type": "int", "minimum": 0, "description": "一张图中允许启动 A* 链路搜索的总次数。"},
    {"key": "external_max_ripup_passes", "label": "最大拆线重排轮数", "group": "站外路由", "type": "int", "minimum": 0, "description": "冲突链组允许执行的有限拆线重排轮数。"},
    {"key": "external_max_ripup_component", "label": "最大重排冲突组规模", "group": "站外路由", "type": "int", "minimum": 1, "description": "一次局部重排可包含的最大逻辑链数量。"},
    {"key": "orthogonal_tolerance", "label": "正交几何容差", "group": "数值容差", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "通用正交几何判断和零长度判断使用的严格容差。"},
    {"key": "axis_alignment_tolerance", "label": "轴向对齐容差", "group": "数值容差", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "吸收导出坐标噪声时的水平或垂直分类容差。"},
    {"key": "route_join_tolerance", "label": "线路拼接容差", "group": "数值容差", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "引用逻辑线路分段连续拼接时使用的容差。"},
    {"key": "contact_tolerance", "label": "拓扑接触容差", "group": "数值容差", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "拓扑端点、锚点及线路接触判断使用的容差。"},
    {"key": "geometry_tolerance", "label": "站外几何容差", "group": "数值容差", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "站外路由器的点、线段和障碍几何判断容差。"},
    {"key": "station_epsilon", "label": "站内几何容差", "group": "数值容差", "type": "float", "minimum": 0.0, "exclusive_minimum": True, "description": "站内路由器的点、线段和占用判断容差。"},
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"布局配置文件不存在：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"布局配置不是有效 JSON：{path}（{exc.msg}）") from exc
    if not isinstance(value, dict):
        raise ValueError(f"布局配置根节点必须是对象：{path}")
    return value


def _defaults() -> dict[str, Any]:
    return _read_json(DEFAULT_CONFIG_PATH)


def _validate_number(key: str, value: Any, kind: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        expected = "整数" if kind == "int" else "数值"
        raise ValueError(f"配置项 {key} 必须是{expected}")
    if kind == "int" and not isinstance(value, int):
        raise ValueError(f"配置项 {key} 必须是整数")
    if not math.isfinite(float(value)):
        raise ValueError(f"配置项 {key} 必须是有限数值")
    return value


def _validate_complete(values: dict[str, Any]) -> dict[str, Any]:
    expected = {item["key"] for item in _PARAMETERS}
    unknown = sorted(set(values) - expected)
    missing = sorted(expected - set(values))
    if unknown:
        raise ValueError("未知布局配置项：" + ", ".join(unknown))
    if missing:
        raise ValueError("缺少布局配置项：" + ", ".join(missing))

    result: dict[str, Any] = {}
    for item in _PARAMETERS:
        key = item["key"]
        kind = item["type"]
        value = values[key]
        if kind == "list":
            if not isinstance(value, list) or not value:
                raise ValueError(f"配置项 {key} 必须是非空数值列表")
            normalized = [float(_validate_number(key, member, "float")) for member in value]
            minimum = item.get("minimum")
            if minimum is not None and any(
                member <= minimum if item.get("exclusive_minimum") else member < minimum
                for member in normalized
            ):
                relation = "大于" if item.get("exclusive_minimum") else "不小于"
                raise ValueError(f"配置项 {key} 的成员必须{relation} {minimum}")
            if item.get("strictly_increasing") and any(
                first >= second for first, second in zip(normalized, normalized[1:])
            ):
                raise ValueError(f"配置项 {key} 必须严格递增且不得重复")
            result[key] = normalized
            continue

        normalized = _validate_number(key, value, kind)
        minimum = item.get("minimum")
        maximum = item.get("maximum")
        if minimum is not None and (
            normalized <= minimum
            if item.get("exclusive_minimum")
            else normalized < minimum
        ):
            relation = "必须大于" if item.get("exclusive_minimum") else "不得小于"
            raise ValueError(f"配置项 {key} {relation} {minimum}")
        if maximum is not None and normalized > maximum:
            raise ValueError(f"配置项 {key} 不得大于 {maximum}")
        result[key] = normalized
    return result


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a partial configuration and return a normalized full copy."""

    if not isinstance(config, dict):
        raise ValueError("布局配置必须是字典")
    defaults = _defaults()
    unknown = sorted(set(config) - set(defaults))
    if unknown:
        raise ValueError("未知布局配置项：" + ", ".join(unknown))
    merged = deepcopy(defaults)
    merged.update(deepcopy(config))
    return _validate_complete(merged)


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load defaults plus an optional JSON override selected at process start."""

    selected = Path(path) if path is not None else None
    if selected is None:
        env_path = os.environ.get(CONFIG_ENV, "").strip()
        selected = Path(env_path) if env_path else None
    return validate_config(_read_json(selected) if selected is not None else {})


def parameter_schema() -> list[dict[str, Any]]:
    """Return workbench metadata with defaults sourced from defaults.json."""

    defaults = validate_config({})
    return [
        {**deepcopy(item), "default": deepcopy(defaults[item["key"]])}
        for item in _PARAMETERS
    ]


_loaded_config = load_config()
_loaded_config["text_avoidance_radii"] = tuple(_loaded_config["text_avoidance_radii"])
CONFIG = MappingProxyType(_loaded_config)
