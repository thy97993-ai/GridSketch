"""Serializable layout preferences and UI-ready parameter descriptions.

None selects a value computed from the current graph/geometry. Preferences never
relax identity, ownership or relationship preservation.
"""
from dataclasses import dataclass, field, fields
from math import isfinite


def option(default, label, kind, minimum=None, choices=None, unit=None):
    return field(default=default, metadata={"label": label, "type": kind,
                 "minimum": minimum, "choices": choices, "unit": unit,
                 "automatic": default is None})


def _validate(instance):
    for f in fields(instance):
        value, spec = getattr(instance, f.name), f.metadata
        if value is None and spec["automatic"]:
            continue
        kind = spec["type"]
        if kind == "integer" and type(value) is not int:
            raise ValueError(f"{f.name} must be an integer")
        if kind == "number" and (type(value) not in (int, float) or not isfinite(value)):
            raise ValueError(f"{f.name} must be a finite number")
        if spec["minimum"] is not None and value < spec["minimum"]:
            raise ValueError(f"{f.name} must be >= {spec['minimum']}")
        if spec["choices"] is not None and value not in spec["choices"]:
            raise ValueError(f"{f.name} must be one of {spec['choices']}")


def option_schema(cls):
    """The future UI and the config file consume the same field definitions."""
    return {f.name: {**dict(f.metadata), "default": f.default} for f in fields(cls)}


DIRECTION_METRICS = ("peak_regions_per_side", "opposite_shared_feeders",
                     "opposite_shared_components", "outer_station_link_distance", "peak_pair_load")
WINDOW_METRICS = ("coarse_nonplanarity", "window_count", "simple_obstructions", "peak_pair_load")


@dataclass(frozen=True)
class RegionAnalysisOptions:
    direction_candidate_limit: int = option(8, "保留方向候选数", "integer", 1)
    window_candidate_limit: int = option(8, "保留窗口候选数", "integer", 1)
    direction_beam_width: int = option(64, "方向搜索前沿宽度", "integer", 1)
    window_search_budget: int = option(128, "窗口候选评估预算", "integer", 1)
    max_window_splits: int = option(2, "最大窗口拆分次数", "integer", 0)
    window_beam_width: int = option(4, "窗口搜索前沿宽度", "integer", 1)
    partition_enumeration_limit: int | None = option(None, "完整拆分枚举的关系数上限", "integer", 1)
    regions_per_side: int | None = option(None, "每个方向可容纳的区域数", "integer", 1)
    direction_score_order: tuple = option(DIRECTION_METRICS, "方向评分优先顺序", "metric_order")
    window_score_order: tuple = option(WINDOW_METRICS, "窗口评分优先顺序", "metric_order")
    window_search_policy: str = option("first_feasible", "窗口搜索停止策略", "string", choices=("first_feasible", "best_within_budget"))

    def __post_init__(self):
        _validate(self)
        for name, metrics in (("direction_score_order", DIRECTION_METRICS), ("window_score_order", WINDOW_METRICS)):
            order = getattr(self, name)
            if not isinstance(order, (list, tuple)) or any(not isinstance(v, str) for v in order) or len(order) != len(metrics) or set(order) != set(metrics):
                raise ValueError(f"{name} must contain each metric once")
            object.__setattr__(self, name, tuple(order))


@dataclass(frozen=True)
class RegionLayoutOptions:
    font_size: float = option(14.0, "馈线名称字号", "number", 1, unit="px")
    id_font_size: float = option(11.0, "编号字号", "number", 1, unit="px")
    node_padding: float | None = option(None, "图元内边距", "number", 0, unit="px")
    node_min_width: float | None = option(None, "图元最小宽度", "number", 1, unit="px")
    node_min_height: float | None = option(None, "图元最小高度", "number", 1, unit="px")
    node_gap: float | None = option(None, "同组件节点间距", "number", 1, unit="px")
    component_gap: float | None = option(None, "组件间距", "number", 1, unit="px")
    region_padding: float | None = option(None, "区域内边距", "number", 1, unit="px")
    port_pitch: float | None = option(None, "预留绘图端口间距", "number", 1, unit="px")
    preferred_aspect_ratio: float | None = option(None, "目标区域宽高比", "number", 0.1)
    component_orientation: str = option("auto", "区内结构主方向", "string", choices=("auto", "horizontal", "vertical"))
    packing_search_budget: int = option(64, "区域装排候选预算", "integer", 1)
    area_weight: float = option(1.0, "面积评分权重", "number", 0)
    aspect_weight: float = option(1.0, "宽高比评分权重", "number", 0)
    compact_aspect_limit: float = option(2.0, "自动模式紧凑宽高比上限", "number", 1)

    def __post_init__(self):
        _validate(self)
        if self.area_weight + self.aspect_weight == 0:
            raise ValueError("at least one packing score weight must be positive")


@dataclass(frozen=True)
class RegionPlacementOptions:
    candidate_budget: int = option(96, "全局几何候选预算", "integer", 1)
    geometry_variant_limit: int = option(3, "局部宽高候选数", "integer", 1)
    region_gap: float | None = option(None, "区域通道最小宽度", "number", 1, unit="px")
    lane_pitch: float | None = option(None, "独立线路通道间距", "number", 1, unit="px")
    area_weight: float = option(1.0, "全图面积权重", "number", 0)
    length_weight: float = option(1.0, "联络曼哈顿距离权重", "number", 0)
    aspect_weight: float = option(1.0, "全图长宽比权重", "number", 0)
    preferred_aspect_ratio: float | None = option(None, "全图目标宽高比", "number", 0.1)

    def __post_init__(self):
        _validate(self)
        if not self.area_weight + self.length_weight + self.aspect_weight:
            raise ValueError("at least one placement score weight must be positive")


@dataclass(frozen=True)
class RegionRoutingOptions:
    refinement_passes: int = option(2, "完整路径简化轮数", "integer", 0)
    refinement_candidate_budget: int = option(64, "每条路径每轮简化候选预算", "integer", 1)
    clearance: float | None = option(None, "线路与图元最小净距", "number", 0.1, unit="px")
    grid_pitch: float | None = option(None, "路由候选线道间距", "number", 0.1, unit="px")
    bend_cost: float | None = option(None, "折弯代价", "number", 0, unit="px")
    crossing_cost: float | None = option(None, "交叉代价", "number", 0, unit="px")
    parallel_clearance: float | None = option(None, "独立平行线最小中心线距离", "number", 2, unit="px")
    search_order_attempts: int = option(3, "布线顺序尝试数", "integer", 1, choices=(1,2,3))
    grid_refinement_limit: int = option(1, "压缩网格失败后细化次数", "integer", 0, choices=(0,1))

    def __post_init__(self):
        _validate(self)
