from __future__ import annotations

import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Iterable, Iterator

from lxml import etree

from layout_config import CONFIG

from defect_engine import (
    AnchorKind,
    AnchorRecord,
    CandidateIntent,
    DefectCorrectionResult,
    DefectDiscovery,
    DefectKind,
    DefectReportItem,
    DefectSnapshot,
    EndpointKey,
    EndpointRecord,
    EndpointSide,
    LineTargetRecord,
    ReasonCode,
    RepairDecision,
    RouteOption,
    TopologyNodeKind,
    build_logical_topology,
    discover_defects,
    finalize_analysis,
    resolve_global_candidates,
)
from station_optimizer import (
    StationAnchor as StationRoutingAnchor,
    StationAnchorKind,
    StationFrame,
    StationLine,
    StationObstacle,
    StationObstacleKind,
    StationOptimizationPlan,
    StationPort,
    StationRoutingSnapshot,
    StationSkip,
    StationIssueCode,
    plan_station_optimization,
    segment_box_crossings,
)
from external_router import (
    ExternalChain,
    ExternalEdge,
    ExternalIssueCode,
    ExternalNode,
    ExternalNodeKind,
    ExternalObstacle,
    ExternalObstacleKind,
    ExternalPriority,
    ExternalRouteProposal,
    ExternalRoutingPlan,
    ExternalRoutingSnapshot,
    OccupiedSegment,
    route_external_chains,
)
from global_graphics.model import (
    GlobalNodeMutation,
    GlobalGraphicsInput,
    GlobalRestorationCancelled,
    GlobalRestorationFailure,
    GlobalRestorationMetrics,
    GlobalRestorationResult,
    GlobalRouteMutation,
    MacroLayoutConfig,
    MacroLayoutSession,
    MacroNodeKind,
    ProgressCallback,
    RestorationIssue,
    RestorationIssueCode,
    SourceChain,
    SourceLine,
    SourceStation,
    SourceTopologyNode,
)
from global_graphics.restoration import (
    GlobalRestorationPlan,
    RestorableChain,
    RestorableMember,
    RestorableNode,
    RestorationInput,
    RestorationObstacle,
    RigidGeometrySample,
    RouteFragmentWrite,
    TerminalFragment,
    build_restoration_plan,
    repair_restoration_routes,
)
from global_graphics.snapshot import canonicalize_device_terminal_slivers
from global_graphics.single_line_adapter import (
    build_single_line_input,
    is_single_line_svg,
    parse_single_line_document,
)
SVG_NS = "http://www.w3.org/2000/svg"
LINE_LAYER_IDS = frozenset({"ConnLine_Layer", "ACLineSegment_Layer"})
TARGET_LINE_WIDTH = CONFIG["target_line_width"]
TEXT_LAYER_ID = "Text_Layer"
LAYOUT_STROKE_TAGS = frozenset(
    {"line", "polyline", "path", "rect", "circle", "ellipse", "polygon", "use"}
)
BLACK_FILL_TARGET_TAGS_BY_LAYER = {
    "PowerTransformer_Layer": LAYOUT_STROKE_TAGS - {"use"},
    "CurrentTransformer_Layer": LAYOUT_STROKE_TAGS - {"use"},
    "PotentialTransformer_Layer": LAYOUT_STROKE_TAGS - {"use"},
    "EnergyConsumer_Layer": frozenset({"circle"}),
}
TEXT_AVOIDANCE_RADII = tuple(CONFIG["text_avoidance_radii"])
TEXT_AVOIDANCE_MAX_PASSES = CONFIG["text_avoidance_max_passes"]
TARGET_BACKGROUND_COLOR = "#FFFFFF"
TARGET_LINE_COLOR = "#FF0000"
TARGET_TEXT_COLOR = "#000000"
GENERATED_CANVAS_BACKGROUND_ROLE = "canvas-background"
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
TRANSFORM_RE = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
REMOTE_URL_RE = re.compile(r"^(?:https?|ftp|file):|^//", re.IGNORECASE)
STYLE_URL_RE = re.compile(r"url\(\s*['\"]?([^)'\"\s]+)", re.IGNORECASE)
COORDINATE_ATTRIBUTES = frozenset({"x1", "y1", "x2", "y2", "points"})
ROOT_CANVAS_ATTRIBUTES = frozenset({"viewBox", "width", "height"})
BACKGROUND_COORDINATE_ATTRIBUTES = frozenset({"x", "y", "width", "height"})
TEXT_COORDINATE_ATTRIBUTES = frozenset({"x", "y"})
NON_RENDERED_TAGS = frozenset({"defs", "metadata", "style", "title", "desc"})
ORTHOGONAL_TOLERANCE = CONFIG["orthogonal_tolerance"]
# Competition SVG exports contain sub-pixel coordinate noise on lines that are
# visibly and semantically horizontal/vertical.  This tolerance is used only
# for axis classification; identity and topology contact checks stay strict.
AXIS_ALIGNMENT_TOLERANCE = CONFIG["axis_alignment_tolerance"]
# Separate continuity tolerance for joining referenced logical line parts.
# Exported SVG coordinates can differ by a few sub-microunits even when they
# describe the same junction; this tolerance is narrower than axis tolerance
# and is used only for the internal combined route representation.
ROUTE_JOIN_TOLERANCE = CONFIG["route_join_tolerance"]
# Keep the rendered edge of an external route clear of a station outline.
# The line's own half stroke width is added separately for each primitive.
STATION_ROUTE_CLEARANCE = CONFIG["station_route_clearance"]
CANVAS_CROP_PADDING_RATIO = CONFIG["canvas_crop_padding_ratio"]
MUTABLE_USE_ATTRIBUTES = frozenset(
    {"href", "x", "y", "width", "height", "transform", "preserveAspectRatio"}
)
EXCLUDED_SYMBOL_FAMILIES = frozenset({"Junction", "Other"})
DEVICE_EXCLUDED_LAYERS = frozenset(
    {
        "ConnLine_Layer",
        "ACLineSegment_Layer",
        "Junction_Layer",
        "Substation_Layer",
        "Text_Layer",
    }
)


def local_name(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def parse_numbers(value: str | None) -> list[float]:
    return [float(item) for item in NUMBER_RE.findall(value or "")]


def parse_number(value: str | None, default: float = 0.0) -> float:
    values = parse_numbers(value)
    return values[0] if values else default


def format_number(value: float) -> str:
    if abs(value) < 5e-13:
        value = 0.0
    return f"{value:.12f}".rstrip("0").rstrip(".") or "0"


def _root_canvas_size(root: etree._Element) -> tuple[float, float] | None:
    """Return the immutable source-canvas dimensions used by fit-to-view."""

    view_box = parse_numbers(root.get("viewBox"))
    if (
        len(view_box) == 4
        and math.isfinite(view_box[2])
        and math.isfinite(view_box[3])
        and view_box[2] > ORTHOGONAL_TOLERANCE
        and view_box[3] > ORTHOGONAL_TOLERANCE
    ):
        return view_box[2], view_box[3]
    width = parse_number(root.get("width"), math.nan)
    height = parse_number(root.get("height"), math.nan)
    if (
        math.isfinite(width)
        and math.isfinite(height)
        and width > ORTHOGONAL_TOLERANCE
        and height > ORTHOGONAL_TOLERANCE
    ):
        return width, height
    return None


def _is_orthogonal_points(points: Iterable[Point]) -> bool:
    values = tuple(
        point if isinstance(point, Point) else Point(*point)
        for point in points
    )
    return all(
        _signed_direction(first, second) is not None
        for first, second in zip(values, values[1:])
        if not _points_close(first, second)
    )


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class BBox:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @classmethod
    def from_points(cls, points: Iterable[Point]) -> "BBox | None":
        values = tuple(points)
        if not values:
            return None
        return cls(
            min(point.x for point in values),
            min(point.y for point in values),
            max(point.x for point in values),
            max(point.y for point in values),
        )

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    def contains(self, other: "BBox", tolerance: float = ORTHOGONAL_TOLERANCE) -> bool:
        return (
            self.min_x <= other.min_x + tolerance
            and self.min_y <= other.min_y + tolerance
            and self.max_x + tolerance >= other.max_x
            and self.max_y + tolerance >= other.max_y
        )


@dataclass(frozen=True, slots=True)
class Matrix:
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    def __matmul__(self, other: "Matrix") -> "Matrix":
        return Matrix(
            a=self.a * other.a + self.c * other.b,
            b=self.b * other.a + self.d * other.b,
            c=self.a * other.c + self.c * other.d,
            d=self.b * other.c + self.d * other.d,
            e=self.a * other.e + self.c * other.f + self.e,
            f=self.b * other.e + self.d * other.f + self.f,
        )

    def apply(self, point: Point) -> Point:
        return Point(
            self.a * point.x + self.c * point.y + self.e,
            self.b * point.x + self.d * point.y + self.f,
        )

    def inverse(self) -> "Matrix":
        determinant = self.a * self.d - self.b * self.c
        if abs(determinant) < 1e-12:
            raise ValueError("电气线路所在的 SVG transform 不可逆")
        return Matrix(
            self.d / determinant,
            -self.b / determinant,
            -self.c / determinant,
            self.a / determinant,
            (self.c * self.f - self.d * self.e) / determinant,
            (self.b * self.e - self.a * self.f) / determinant,
        )

    @staticmethod
    def translation(tx: float, ty: float) -> "Matrix":
        return Matrix(e=tx, f=ty)

    @staticmethod
    def scale(sx: float, sy: float) -> "Matrix":
        return Matrix(a=sx, d=sy)

    @staticmethod
    def rotation(degrees: float) -> "Matrix":
        radians = math.radians(degrees)
        cosine = math.cos(radians)
        sine = math.sin(radians)
        return Matrix(a=cosine, b=sine, c=-sine, d=cosine)


def parse_transform(value: str | None) -> Matrix:
    text = (value or "").strip()
    if not text:
        return Matrix()

    result = Matrix()
    matches = list(TRANSFORM_RE.finditer(text))
    residue = TRANSFORM_RE.sub("", text).replace(",", " ").strip()
    if not matches or residue:
        raise ValueError(f"无法解析 SVG transform：{text}")

    for match in matches:
        name = match.group(1).lower()
        values = parse_numbers(match.group(2))
        if name == "translate" and 1 <= len(values) <= 2:
            operation = Matrix.translation(values[0], values[1] if len(values) == 2 else 0.0)
        elif name == "scale" and 1 <= len(values) <= 2:
            operation = Matrix.scale(values[0], values[1] if len(values) == 2 else values[0])
        elif name == "rotate" and len(values) in {1, 3}:
            rotation = Matrix.rotation(values[0])
            if len(values) == 3:
                operation = (
                    Matrix.translation(values[1], values[2])
                    @ rotation
                    @ Matrix.translation(-values[1], -values[2])
                )
            else:
                operation = rotation
        elif name == "matrix" and len(values) == 6:
            operation = Matrix(*values)
        elif name == "skewx" and len(values) == 1:
            operation = Matrix(c=math.tan(math.radians(values[0])))
        elif name == "skewy" and len(values) == 1:
            operation = Matrix(b=math.tan(math.radians(values[0])))
        else:
            raise ValueError(f"不支持或参数错误的 SVG transform：{match.group(0)}")
        result = result @ operation
    return result


def _format_matrix(matrix: Matrix) -> str:
    return "matrix(" + ",".join(
        format_number(value)
        for value in (matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f)
    ) + ")"


@dataclass(frozen=True, slots=True)
class CanvasCropResult:
    content_bounds: BBox
    canvas_bounds: BBox
    padding_ratio: float


@dataclass(frozen=True, slots=True)
class ColorNormalizationResult:
    background_rectangles: int
    inserted_background: bool
    electrical_lines: int
    station_frames: int
    text_elements: int
    device_black_fills_removed: int


@dataclass(frozen=True, slots=True)
class TextDeduplicationResult:
    inspected_labels: int
    duplicate_groups: int
    suppressed_elements: int


@dataclass(frozen=True, slots=True)
class ConversionResult:
    external_routing: "ExternalRoutingResult"
    inspected_primitives: int
    converted_primitives: int
    converted_segments: int
    inserted_bends: int
    unchanged_segments: int
    skipped_unsupported_primitives: int
    bends_before: int
    bends_after: int
    removed_bends: int
    merged_segments: int
    optimized_chains: int
    skipped_chains: int
    normalized_line_widths: int
    target_line_width: float
    inspected_devices: int
    semantic_symbol_groups: int
    normalized_devices: int
    skipped_symbol_devices: int
    preserved_symbol_variants: int
    symbol_warnings: tuple[str, ...]
    inspected_text_labels: int
    initial_text_overlaps: int
    moved_text_labels: int
    resolved_text_overlaps: int
    remaining_text_overlaps: int
    skipped_text_labels: int
    text_warnings: tuple[str, ...]
    text_deduplication: TextDeduplicationResult
    canvas_crop: CanvasCropResult
    color_normalization: ColorNormalizationResult


@dataclass(frozen=True, slots=True)
class SymbolNormalizationResult:
    inspected_devices: int
    semantic_groups: int
    normalized_devices: int
    skipped_devices: int
    preserved_variants: int
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TextAvoidanceResult:
    inspected_labels: int
    initial_overlaps: int
    moved_labels: int
    resolved_overlaps: int
    remaining_overlaps: int
    skipped_labels: int
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StationOptimizationResult:
    inspected_stations: int
    reliable_frames: int
    skipped_frames: int
    scoped_lines: int
    diagonal_segments_before: int
    diagonal_segments_after: int
    preserved_bottom_ports: int
    migrated_exits: int
    optimized_primitives: int
    skipped_lines: int
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExternalRoutingResult:
    inspected_chains: int
    routable_chains: int
    optimized_chains: int
    retained_chains: int
    skipped_chains: int
    rewritten_primitives: int
    total_length_before: float
    total_length_after: float
    bends_before: int
    bends_after: int
    crossings_before: int
    crossings_after: int
    overlaps_before: int
    overlaps_after: int
    station_penetrations_before: int
    station_penetrations_after: int
    device_penetrations_before: int
    device_penetrations_after: int
    zero_lengths_before: int
    zero_lengths_after: int
    forced_orthogonal_chains: int
    direct_lz_routes: int
    astar_routes: int
    ripup_components: int
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _StationRouteMutation:
    station_ids: tuple[str, ...]
    path: tuple[int, ...]
    old_points: tuple[Point, ...]
    new_points: tuple[Point, ...]
    anchor_keys: tuple[str, ...]
    ports: tuple[tuple[Point, Point], ...]
    line_to_polyline: bool


@dataclass(frozen=True, slots=True)
class _ExternalRouteMutation:
    chain_keys: tuple[str, ...]
    path: tuple[int, ...]
    source_intervals: tuple[tuple[float, float], ...]
    old_points: tuple[Point, ...]
    external_points: tuple[Point, ...]
    protected_spans: tuple[_ProtectedRouteSpan, ...]
    line_to_polyline: bool


class _RouteSegmentRole(str, Enum):
    """Role of each segment when a mixed SVG primitive is re-routed."""

    MUTABLE = "mutable"
    EXTERNAL_ROUTED = "external_routed"
    STATION_FIXED = "station_fixed"


@dataclass(frozen=True, slots=True)
class _ProtectedRouteSpan:
    """An exact contiguous subroute that later geometry passes must preserve."""

    path: tuple[int, ...]
    role: _RouteSegmentRole
    points: tuple[Point, ...]
    chain_keys: tuple[str, ...] = ()
    source_intervals: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class _RouteChunk:
    path: tuple[int, ...]
    role: _RouteSegmentRole
    points: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class _StationPortConstraint:
    station_id: str
    path: tuple[int, ...]
    port_point: Point
    stub_end: Point
    reliable: bool


@dataclass(frozen=True, slots=True)
class ValidationResult:
    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    checked_primitives: int
    remaining_diagonal_segments: int

    @property
    def summary(self) -> str:
        if self.ok:
            suffix = f"；{len(self.warnings)} 条警告" if self.warnings else ""
            return (
                f"校验通过：{self.checked_primitives} 个电气线路图元，"
                f"拓扑锚点、出线方向、设备端子、图例语义、文字避让与线宽规则均通过{suffix}"
            )
        return "校验未通过：" + "；".join(self.errors)


@dataclass(frozen=True, slots=True)
class _WalkItem:
    path: tuple[int, ...]
    element: etree._Element
    matrix: Matrix
    in_line_layer: bool


@dataclass(frozen=True, slots=True)
class _Primitive:
    path: tuple[int, ...]
    element: etree._Element
    matrix: Matrix
    world_points: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class _TextMember:
    path: tuple[int, ...]
    element: etree._Element
    matrix: Matrix
    original_x: float
    original_y: float
    font_size: float
    bounds: BBox


@dataclass(frozen=True, slots=True)
class _TextLabel:
    key: tuple[int, ...]
    members: tuple[_TextMember, ...]
    original_bounds: BBox
    reference_height: float
    representative_font_size: float
    document_order: int


@dataclass(frozen=True, slots=True)
class _TextOverlapMetrics:
    pairs: frozenset[tuple[tuple[int, ...], tuple[int, ...]]]
    total_area: float


@dataclass(frozen=True, slots=True)
class _TextMutation:
    key: tuple[int, ...]
    member_paths: tuple[tuple[int, ...], ...]
    world_offset: Point
    reference_height: float
    final_coordinates: tuple[tuple[tuple[int, ...], float, float], ...]


@dataclass(frozen=True, slots=True)
class _TextDuplicateGroup:
    label_key: tuple[int, ...]
    normalized_text: str
    survivor_path: tuple[int, ...]
    suppressed_paths: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class _SegmentVariant:
    points: tuple[Point, ...]
    start_direction: str | None
    end_direction: str | None
    internal_bends: int
    tie_penalty: int


@dataclass(frozen=True, slots=True)
class _ChainMember:
    path: tuple[int, ...]
    reversed: bool


@dataclass(frozen=True, slots=True)
class _ChainConstraint:
    members: tuple[_ChainMember, ...]
    anchors: tuple[Point, ...]
    start_direction: str | None
    end_direction: str | None


@dataclass(frozen=True, slots=True)
class _SemanticAttachment:
    anchor_object_id: str
    point: Point
    connection_ids: frozenset[str]
    path: tuple[int, ...]
    position: str


@dataclass(frozen=True, slots=True)
class _StationBox:
    station_object_id: str
    bounds: BBox
    object_ids: frozenset[str] = frozenset()
    glink_refs: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _StationRouteConstraint:
    path: tuple[int, ...]
    station_object_ids: tuple[str, ...]
    source_points: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class _RouteObstacle:
    key: str
    bounds: BBox
    kind: str
    object_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _OccupiedSegment:
    path: tuple[int, ...]
    start: Point
    end: Point


@dataclass(frozen=True, slots=True)
class _SimplificationStats:
    bends_before: int
    bends_after: int
    segments_before: int
    segments_after: int
    optimized_chains: int
    skipped_chains: int


@dataclass(frozen=True, slots=True)
class _RouteOptimizationResult:
    inspected_primitives: int
    converted_primitives: int
    converted_segments: int
    inserted_bends: int
    unchanged_segments: int
    skipped_unsupported_primitives: int
    bends_before: int
    bends_after: int
    removed_bends: int
    merged_segments: int
    optimized_chains: int
    skipped_chains: int


@dataclass(frozen=True, slots=True)
class _TerminalDefinition:
    index: str
    point: Point


@dataclass(frozen=True, slots=True)
class _DeviceSymbolProfile:
    path: tuple[int, ...]
    use: etree._Element
    owner_object_id: str
    layer_id: str
    psr_type: str
    symbol_id: str
    family: str
    terminals: tuple[_TerminalDefinition, ...]
    group_key: tuple[object, ...]
    document_order: int


@dataclass(frozen=True, slots=True)
class _SymbolMutation:
    path: tuple[int, ...]
    object_id: str
    old_symbol_id: str
    new_symbol_id: str
    source_terminals: tuple[tuple[str, Point], ...]
    group_key: tuple[object, ...]
    final_attributes: tuple[tuple[str, str], ...]


class DocumentState(str, Enum):
    LOADED = "loaded"
    CORRECTED = "corrected"
    STATION_OPTIMIZED = "station_optimized"
    OPTIMIZED = "optimized"
    MACRO_LAYOUT_READY = "macro_layout_ready"
    GLOBAL_LAYOUT_RESTORED = "global_layout_restored"


@dataclass(frozen=True, slots=True)
class _DocumentTransactionState:
    root: etree._Element
    state: DocumentState
    defect_result: DefectCorrectionResult | None
    repair_mutations: tuple[RepairDecision, ...]
    layout_endpoints: dict[tuple[int, ...], tuple[Point, Point]]
    layout_zero_length_segments: dict[tuple[int, ...], tuple[tuple[int, int], ...]]
    layout_semantic_attachments: tuple[_SemanticAttachment, ...]
    layout_endpoint_directions: dict[tuple[tuple[int, ...], int], str]
    layout_station_route_constraints: tuple[_StationRouteConstraint, ...]
    layout_station_clearance_pairs: frozenset[tuple[tuple[int, ...], str]]
    chain_constraints: tuple[_ChainConstraint, ...] | None
    canvas_crop: CanvasCropResult | None
    layout_stroke_width: float | None
    color_normalization_result: ColorNormalizationResult | None
    text_deduplication_result: TextDeduplicationResult | None
    symbol_mutations: tuple[_SymbolMutation, ...]
    symbol_warnings: tuple[str, ...]
    text_mutations: tuple[_TextMutation, ...]
    text_warnings: tuple[str, ...]
    layout_optimized: bool
    station_result: StationOptimizationResult | None
    station_mutations: tuple[_StationRouteMutation, ...]
    station_port_constraints: tuple[_StationPortConstraint, ...]
    station_snapshot_warnings: tuple[str, ...]
    station_geometry_baseline: dict[tuple[int, ...], tuple[Point, ...]]
    external_result: ExternalRoutingResult | None
    external_mutations: tuple[_ExternalRouteMutation, ...]
    external_snapshot_warnings: tuple[str, ...]
    macro_layout_session: MacroLayoutSession | None
    global_restoration_result: GlobalRestorationResult | None
    global_node_mutations: tuple[GlobalNodeMutation, ...]
    global_route_mutations: tuple[GlobalRouteMutation, ...]
    global_restoration_source: RestorationInput | None
    global_route_writes: tuple[RouteFragmentWrite, ...]
    global_hidden_auxiliary_paths: tuple[tuple[int, ...], ...]


class SvgDocument:
    """One safely parsed SVG and its endpoint-preserving editable copy."""

    def __init__(self, source_path: Path, source_bytes: bytes, tree: etree._ElementTree):
        self.source_path = source_path
        self.source_bytes = source_bytes
        self.tree = tree
        self.root = tree.getroot()
        self._assert_safe_document()
        self._source_canvas_size = _root_canvas_size(self.root)
        source_device_profiles = tuple(self._device_symbol_profiles())
        self._source_device_profiles_by_path = {
            profile.path: profile for profile in source_device_profiles
        }
        self._source_device_use_paths = frozenset(
            self._source_device_profiles_by_path
        )
        self._source_device_use_attributes = {
            profile.path: tuple(sorted(profile.use.attrib.items()))
            for profile in source_device_profiles
        }
        source_walk_items = {item.path: item for item in self._walk()}
        source_symbols = _symbol_elements_by_id(self.root)
        self._source_device_terminals = {
            profile.path: self._profile_terminal_world_points(
                profile,
                source_walk_items,
                source_symbols,
            )
            for profile in source_device_profiles
        }
        (
            self._source_text_labels,
            self._source_text_warnings,
            self._source_skipped_text_labels,
        ) = self._text_labels()
        self._source_text_labels_by_key = {
            label.key: label for label in self._source_text_labels
        }
        self._source_text_member_paths = frozenset(
            member.path
            for label in self._source_text_labels
            for member in label.members
        )
        self._source_text_coordinates = {
            member.path: (member.original_x, member.original_y)
            for label in self._source_text_labels
            for member in label.members
        }
        self._source_text_metrics = self._text_overlap_metrics(
            self._source_text_labels,
            {},
        )
        source_primitives = list(self._electrical_primitives())
        source_macro_primitives = list(self._macro_route_primitives())
        self._source_electrical_color_paths = frozenset(
            primitive.path for primitive in source_primitives
        )
        self._source_text_color_paths = frozenset(
            item.path
            for item in source_walk_items.values()
            if local_name(item.element.tag) in {"text", "tspan"}
            and _inside_layer(item.element, TEXT_LAYER_ID)
        )
        self._source_station_frame_paths = frozenset(
            frame.source_path for frame in self._station_frames()
        )
        self._source_layout_stroke_paths = self._layout_stroke_paths(
            source_walk_items
        )
        self._source_duplicate_text_groups = self._text_duplicate_groups(
            self._source_text_labels
        )
        self._source_duplicate_text_paths = frozenset(
            path
            for group in self._source_duplicate_text_groups
            for path in group.suppressed_paths
        )
        self._source_duplicate_text_survivor_paths = frozenset(
            group.survivor_path for group in self._source_duplicate_text_groups
        )
        (
            self._source_device_black_fill_paths,
            self._source_black_fill_shared_symbol_ids,
        ) = self._device_black_fill_targets(source_walk_items)
        self._source_semantics = self._semantic_snapshot(frozenset())
        self._source_global_semantics = self._source_semantics
        self._source_layout_semantics = self._semantic_snapshot(
            frozenset(),
            authorize_layout_colors=True,
        )
        self._source_endpoints = {
            primitive.path: (primitive.world_points[0], primitive.world_points[-1])
            for primitive in source_primitives
            if len(primitive.world_points) >= 2
        }
        self._source_zero_length_segments = {
            primitive.path: _zero_length_segment_keys(primitive.world_points)
            for primitive in (
                source_macro_primitives
                if self.format_kind == "single_line"
                else source_primitives
            )
        }
        self._global_route_source_geometry = {
            primitive.path: primitive.world_points
            for primitive in source_macro_primitives
        }
        self._source_semantic_attachments = self._extract_semantic_attachments(
            source_primitives
        )
        self._semantic_attachments = self._source_semantic_attachments
        self._source_semantic_endpoint_directions = _semantic_endpoint_directions(
            self._semantic_attachments,
            {primitive.path: primitive for primitive in source_primitives},
        )
        self._semantic_endpoint_directions = self._source_semantic_endpoint_directions
        self._source_station_route_constraints = self._extract_station_route_constraints(
            source_primitives
        )
        self._station_route_constraints = self._source_station_route_constraints
        self._source_station_clearance_pairs = self._station_clearance_pairs(
            source_primitives
        )
        self._layout_station_clearance_pairs = self._source_station_clearance_pairs
        self._layout_endpoints = dict(self._source_endpoints)
        self._layout_zero_length_segments = dict(self._source_zero_length_segments)
        self._chain_constraints: tuple[_ChainConstraint, ...] | None = None
        self._canvas_crop: CanvasCropResult | None = None
        self._layout_stroke_width: float | None = None
        self._color_normalization_result: ColorNormalizationResult | None = None
        self._text_deduplication_result: TextDeduplicationResult | None = None
        self._symbol_mutations: tuple[_SymbolMutation, ...] = ()
        self._symbol_warnings: tuple[str, ...] = ()
        self._text_mutations: tuple[_TextMutation, ...] = ()
        self._text_avoidance_warnings: tuple[str, ...] = ()
        self._layout_optimized = False
        self._state = DocumentState.LOADED
        self._defect_result: DefectCorrectionResult | None = None
        self._repair_mutations: tuple[RepairDecision, ...] = ()
        self._station_result: StationOptimizationResult | None = None
        self._station_mutations: tuple[_StationRouteMutation, ...] = ()
        self._station_port_constraints: tuple[_StationPortConstraint, ...] = ()
        self._station_snapshot_warnings: tuple[str, ...] = ()
        self._station_geometry_baseline: dict[tuple[int, ...], tuple[Point, ...]] = {}
        self._external_result: ExternalRoutingResult | None = None
        self._external_mutations: tuple[_ExternalRouteMutation, ...] = ()
        self._external_snapshot_warnings: tuple[str, ...] = ()
        self._macro_layout_session: MacroLayoutSession | None = None
        self._global_restoration_result: GlobalRestorationResult | None = None
        self._global_node_mutations: tuple[GlobalNodeMutation, ...] = ()
        self._global_route_mutations: tuple[GlobalRouteMutation, ...] = ()
        self._global_restoration_source: RestorationInput | None = None
        self._global_route_writes: tuple[RouteFragmentWrite, ...] = ()
        self._global_hidden_auxiliary_paths: tuple[tuple[int, ...], ...] = ()

    @classmethod
    def load(cls, path: str | Path) -> "SvgDocument":
        source_path = Path(path).expanduser().resolve()
        if source_path.suffix.lower() != ".svg":
            raise ValueError("请选择 .svg 文件")
        return cls.from_bytes(source_path, source_path.read_bytes())

    @classmethod
    def from_bytes(cls, source_path: str | Path, source_bytes: bytes) -> "SvgDocument":
        if re.search(br"<!\s*(?:DOCTYPE|ENTITY)\b", source_bytes, re.IGNORECASE):
            raise ValueError("不允许包含 DOCTYPE 或 ENTITY 的 SVG")
        parser = etree.XMLParser(
            resolve_entities=False,
            no_network=True,
            load_dtd=False,
            recover=False,
            remove_blank_text=False,
            huge_tree=True,
        )
        tree = etree.ElementTree(etree.fromstring(source_bytes, parser=parser))
        if local_name(tree.getroot().tag) != "svg":
            raise ValueError("输入文件的根元素不是 SVG")
        return cls(Path(source_path).expanduser().resolve(), source_bytes, tree)

    def reset(self) -> "SvgDocument":
        return SvgDocument.load(self.source_path)

    @property
    def state(self) -> DocumentState:
        return self._state

    @property
    def format_kind(self) -> str:
        return "single_line" if is_single_line_svg(self.root) else "domain"

    @property
    def supports_legacy_workflow(self) -> bool:
        return self.format_kind != "single_line"

    @property
    def topology_defect_result(self) -> DefectCorrectionResult | None:
        return self._defect_result

    @property
    def macro_layout_session(self) -> MacroLayoutSession | None:
        return self._macro_layout_session

    def macro_layout_preview_text(self) -> str:
        if self._macro_layout_session is None:
            raise ValueError("当前没有宏节点布局预览")
        return self._macro_layout_session.preview_svg

    def _capture_transaction_state(self) -> _DocumentTransactionState:
        return _DocumentTransactionState(
            root=deepcopy(self.root),
            state=self._state,
            defect_result=self._defect_result,
            repair_mutations=self._repair_mutations,
            layout_endpoints=deepcopy(self._layout_endpoints),
            layout_zero_length_segments=deepcopy(self._layout_zero_length_segments),
            layout_semantic_attachments=self._semantic_attachments,
            layout_endpoint_directions=self._semantic_endpoint_directions,
            layout_station_route_constraints=self._station_route_constraints,
            layout_station_clearance_pairs=self._layout_station_clearance_pairs,
            chain_constraints=self._chain_constraints,
            canvas_crop=self._canvas_crop,
            layout_stroke_width=self._layout_stroke_width,
            color_normalization_result=self._color_normalization_result,
            text_deduplication_result=self._text_deduplication_result,
            symbol_mutations=self._symbol_mutations,
            symbol_warnings=self._symbol_warnings,
            text_mutations=self._text_mutations,
            text_warnings=self._text_avoidance_warnings,
            layout_optimized=self._layout_optimized,
            station_result=self._station_result,
            station_mutations=self._station_mutations,
            station_port_constraints=self._station_port_constraints,
            station_snapshot_warnings=self._station_snapshot_warnings,
            station_geometry_baseline=deepcopy(self._station_geometry_baseline),
            external_result=self._external_result,
            external_mutations=self._external_mutations,
            external_snapshot_warnings=self._external_snapshot_warnings,
            macro_layout_session=self._macro_layout_session,
            global_restoration_result=self._global_restoration_result,
            global_node_mutations=self._global_node_mutations,
            global_route_mutations=self._global_route_mutations,
            global_restoration_source=self._global_restoration_source,
            global_route_writes=self._global_route_writes,
            global_hidden_auxiliary_paths=self._global_hidden_auxiliary_paths,
        )

    def _restore_transaction_state(self, state: _DocumentTransactionState) -> None:
        self.root = deepcopy(state.root)
        self.tree = etree.ElementTree(self.root)
        self._state = state.state
        self._defect_result = state.defect_result
        self._repair_mutations = state.repair_mutations
        self._layout_endpoints = deepcopy(state.layout_endpoints)
        self._layout_zero_length_segments = deepcopy(state.layout_zero_length_segments)
        self._semantic_attachments = state.layout_semantic_attachments
        self._semantic_endpoint_directions = state.layout_endpoint_directions
        self._station_route_constraints = state.layout_station_route_constraints
        self._layout_station_clearance_pairs = state.layout_station_clearance_pairs
        self._chain_constraints = state.chain_constraints
        self._canvas_crop = state.canvas_crop
        self._layout_stroke_width = state.layout_stroke_width
        self._color_normalization_result = state.color_normalization_result
        self._text_deduplication_result = state.text_deduplication_result
        self._symbol_mutations = state.symbol_mutations
        self._symbol_warnings = state.symbol_warnings
        self._text_mutations = state.text_mutations
        self._text_avoidance_warnings = state.text_warnings
        self._layout_optimized = state.layout_optimized
        self._station_result = state.station_result
        self._station_mutations = state.station_mutations
        self._station_port_constraints = state.station_port_constraints
        self._station_snapshot_warnings = state.station_snapshot_warnings
        self._station_geometry_baseline = deepcopy(state.station_geometry_baseline)
        self._external_result = state.external_result
        self._external_mutations = state.external_mutations
        self._external_snapshot_warnings = state.external_snapshot_warnings
        self._macro_layout_session = state.macro_layout_session
        self._global_restoration_result = state.global_restoration_result
        self._global_node_mutations = state.global_node_mutations
        self._global_route_mutations = state.global_route_mutations
        self._global_restoration_source = state.global_restoration_source
        self._global_route_writes = state.global_route_writes
        self._global_hidden_auxiliary_paths = state.global_hidden_auxiliary_paths

    def _capture_corrected_layout_baseline(self) -> None:
        primitives = list(self._electrical_primitives())
        by_path = {item.path: item for item in primitives}
        self._layout_endpoints = {
            item.path: (item.world_points[0], item.world_points[-1])
            for item in primitives
            if len(item.world_points) >= 2
        }
        self._layout_zero_length_segments = {
            item.path: _zero_length_segment_keys(item.world_points)
            for item in primitives
        }
        self._semantic_attachments = self._extract_semantic_attachments(primitives)
        self._semantic_endpoint_directions = _semantic_endpoint_directions(
            self._semantic_attachments,
            by_path,
        )
        self._station_route_constraints = self._extract_station_route_constraints(primitives)
        self._layout_station_clearance_pairs = self._station_clearance_pairs(primitives)

    def ensure_topology_preflight(self) -> DefectCorrectionResult:
        if self._state in {
            DocumentState.STATION_OPTIMIZED,
            DocumentState.OPTIMIZED,
            DocumentState.MACRO_LAYOUT_READY,
        }:
            if self._defect_result is None:
                raise ValueError("优化状态缺少拓扑预检结果")
            return self._defect_result
        return self.correct_topology_defects()

    def correct_topology_defects(self) -> DefectCorrectionResult:
        if not self.supports_legacy_workflow:
            raise ValueError(
                "single_line 格式仅支持‘宏节点布局布线 → 恢复站房形状’流程"
            )
        if self._state in {
            DocumentState.STATION_OPTIMIZED,
            DocumentState.OPTIMIZED,
            DocumentState.MACRO_LAYOUT_READY,
        }:
            raise ValueError("请先恢复源图，再运行拓扑缺陷修正")
        if self._state is DocumentState.CORRECTED:
            if self._defect_result is None:
                raise ValueError("修正状态缺少拓扑缺陷报告")
            return self._defect_result

        original = self._capture_transaction_state()
        try:
            snapshot = self._build_defect_snapshot()
            discovery = discover_defects(snapshot)
            route_options, route_failures = self._plan_candidate_routes(discovery)
            analysis = resolve_global_candidates(
                discovery,
                route_options,
                route_failures,
            )
            accepted: list[RepairDecision] = []
            rejected: list[tuple[RepairDecision, ReasonCode]] = []
            fixed_device_anchors = self._device_terminal_anchors()
            fixed_station_boxes = self._station_boxes()
            current_primitives = {
                item.path: item for item in self._electrical_primitives()
            }
            decisions_by_path: dict[tuple[int, ...], list[RepairDecision]] = defaultdict(list)
            for decision in analysis.repair_candidates:
                decisions_by_path[decision.endpoint.key.path].append(decision)
            normalized_decisions: list[RepairDecision] = []
            for path in sorted(decisions_by_path):
                decisions = decisions_by_path[path]
                route_decisions = [
                    decision for decision in decisions if decision.route_points
                ]
                if len(route_decisions) <= 1:
                    normalized_decisions.extend(decisions)
                    continue
                base = route_decisions[0]
                combined_points = [Point(x, y) for x, y in base.route_points]
                for decision in route_decisions:
                    if decision.endpoint.key.side is EndpointSide.START:
                        combined_points[0] = Point(*decision.new_point)
                    else:
                        combined_points[-1] = Point(*decision.new_point)
                combined = tuple(
                    (point.x, point.y)
                    for point in _merge_monotonic_collinear(combined_points)
                )
                for decision in decisions:
                    normalized_decisions.append(
                        replace(decision, route_points=combined)
                        if decision.route_points
                        else decision
                    )
            for decision in normalized_decisions:
                before_root = self.root
                before_primitives = {
                    path: replace(item, world_points=tuple(item.world_points))
                    for path, item in current_primitives.items()
                }
                before_primitive = before_primitives.get(decision.endpoint.key.path)
                if before_primitive is None:
                    rejected.append((decision, ReasonCode.TARGET_NOT_FIXED))
                    continue
                before_points = before_primitive.world_points
                before_tag = before_primitive.element.tag
                before_attributes = dict(before_primitive.element.attrib)
                before_contacts = _endpoint_contact_paths(
                    before_primitive,
                    before_primitives,
                    decision.endpoint.key.side,
                )
                self._apply_endpoint_repair(decision, current_primitives)
                after_primitives = current_primitives
                if self._repair_is_geometry_safe(
                    before_root,
                    self.root,
                    decision,
                    before_primitives=before_primitives,
                    before_contacts=before_contacts,
                    after_primitives=after_primitives,
                    device_anchors=fixed_device_anchors,
                    station_boxes=fixed_station_boxes,
                ):
                    accepted.append(decision)
                else:
                    self._set_world_points(before_primitive, before_points)
                    before_primitive.element.tag = before_tag
                    before_primitive.element.attrib.clear()
                    before_primitive.element.attrib.update(before_attributes)
                    current_primitives[before_primitive.path] = before_primitive
                    rejected.append((decision, ReasonCode.GEOMETRY_UNSAFE))

            self._repair_mutations = tuple(accepted)
            self._defect_result = finalize_analysis(
                analysis,
                accepted=tuple(accepted),
                rejected=tuple(rejected),
            )
            self._capture_corrected_layout_baseline()
            self._state = DocumentState.CORRECTED
            validation = self.validate()
            if not validation.ok:
                raise ValueError(validation.summary)
            return self._defect_result
        except Exception:
            self._restore_transaction_state(original)
            raise

    def optimize_station_layout(self) -> StationOptimizationResult:
        """Orthogonalize station-local routes without moving station members."""

        if not self.supports_legacy_workflow:
            raise ValueError(
                "single_line 格式仅支持‘宏节点布局布线 → 恢复站房形状’流程"
            )
        if self._state in {
            DocumentState.STATION_OPTIMIZED,
            DocumentState.OPTIMIZED,
            DocumentState.MACRO_LAYOUT_READY,
        }:
            raise ValueError("请先恢复源图，再运行站内优化")
        original = self._capture_transaction_state()
        try:
            self.ensure_topology_preflight()
            self.root = deepcopy(self.root)
            self.tree = etree.ElementTree(self.root)
            self._station_geometry_baseline = {
                item.path: tuple(item.world_points)
                for item in self._electrical_primitives()
            }
            snapshot = self._station_routing_snapshot()
            plan = plan_station_optimization(snapshot)
            mutations = self._apply_station_optimization_plan(plan)
            self._station_mutations = mutations
            self._station_port_constraints = tuple(
                _StationPortConstraint(
                    station_id=port.station_id,
                    path=port.path,
                    port_point=Point(*port.point),
                    stub_end=Point(*port.stub_end),
                    reliable=port.reliable,
                )
                for port in plan.ports
            )
            self._capture_corrected_layout_baseline()
            self._state = DocumentState.STATION_OPTIMIZED
            scoped_paths = {proposal.path for proposal in plan.proposals}
            before_diagonals = sum(
                _diagonal_count(Point(x, y) for x, y in line.points)
                for line in snapshot.lines
                if line.path in scoped_paths
            )
            after_diagonals = sum(
                _diagonal_count(primitive.world_points)
                for primitive in self._electrical_primitives()
                if primitive.path in scoped_paths
            )
            warnings = list(self._station_snapshot_warnings)
            warnings.extend(
                f"{item.code.value}：{item.detail}"
                for item in plan.skipped
            )
            result = StationOptimizationResult(
                inspected_stations=len(snapshot.stations),
                reliable_frames=len(snapshot.stations),
                skipped_frames=sum(
                    item.code is StationIssueCode.STATION_FRAME_AMBIGUOUS
                    for item in plan.skipped
                ),
                scoped_lines=len(scoped_paths),
                diagonal_segments_before=before_diagonals,
                diagonal_segments_after=after_diagonals,
                preserved_bottom_ports=sum(port.reliable for port in plan.ports),
                migrated_exits=sum(not port.reliable for port in plan.ports),
                optimized_primitives=len(mutations),
                skipped_lines=len({item.path for item in plan.skipped if item.path is not None}),
                warnings=tuple(dict.fromkeys(warnings)),
            )
            self._station_result = result
            validation = self.validate()
            if not validation.ok:
                raise ValueError(validation.summary)
            return result
        except Exception:
            self._restore_transaction_state(original)
            raise

    def _apply_station_optimization_plan(
        self,
        plan: StationOptimizationPlan,
    ) -> tuple[_StationRouteMutation, ...]:
        current = {item.path: item for item in self._electrical_primitives()}
        mutations: list[_StationRouteMutation] = []
        for proposal in plan.proposals:
            primitive = current.get(proposal.path)
            if primitive is None:
                raise ValueError(f"站内优化计划包含未知线路 {_path_text(proposal.path)}")
            old_points = tuple(primitive.world_points)
            new_points = tuple(Point(x, y) for x, y in proposal.new_points)
            if _routes_close(old_points, new_points):
                continue
            old_tag = local_name(primitive.element.tag)
            self._set_world_points(primitive, new_points)
            mutations.append(
                _StationRouteMutation(
                    station_ids=proposal.station_ids,
                    path=proposal.path,
                    old_points=old_points,
                    new_points=new_points,
                    anchor_keys=proposal.anchor_keys,
                    ports=tuple(
                        (Point(*port.point), Point(*port.stub_end))
                        for port in proposal.ports
                    ),
                    line_to_polyline=(
                        old_tag == "line"
                        and local_name(primitive.element.tag) == "polyline"
                    ),
                )
            )
        return tuple(mutations)

    def _external_routing_snapshot(self) -> ExternalRoutingSnapshot:
        """Adapt the existing reference-aware topology to the external router.

        This adapter deliberately keeps ``defect_engine`` as the sole source
        of electrical connectivity.  Geometry is only used to classify which
        already-known edge fragments are rigid station portions.
        """

        defect_snapshot = self._build_defect_snapshot()
        topology = build_logical_topology(defect_snapshot)
        frames = self._station_frames()
        frame_boxes = tuple((frame.station_id, BBox(*frame.room_bounds)) for frame in frames)
        station_rigid_paths = {constraint.path for constraint in self._station_route_constraints}
        station_mutation_paths = {mutation.path for mutation in self._station_mutations}

        def external_kind(kind: TopologyNodeKind) -> ExternalNodeKind:
            return {
                TopologyNodeKind.STATION_PORT: ExternalNodeKind.STATION_PORT,
                TopologyNodeKind.DEVICE_TERMINAL: ExternalNodeKind.DEVICE_TERMINAL,
                TopologyNodeKind.JUNCTION: ExternalNodeKind.JUNCTION,
                TopologyNodeKind.VIRTUAL_JUNCTION: ExternalNodeKind.BRANCH,
                TopologyNodeKind.NETWORK_NODE: ExternalNodeKind.NETWORK_NODE,
                TopologyNodeKind.FREE_ENDPOINT: ExternalNodeKind.FREE_ENDPOINT,
            }[kind]

        def external_direction(direction: str | None) -> str | None:
            if direction is None:
                return None
            return {"L": "LEFT", "R": "RIGHT", "U": "UP", "D": "DOWN"}[direction]

        nodes: list[ExternalNode] = []
        for node in topology.nodes:
            point = (float(node.point[0]), float(node.point[1]))
            matching_port = next(
                (
                    port
                    for port in self._station_port_constraints
                    if _points_close(port.stub_end, Point(*node.point))
                    or _points_close(port.port_point, Point(*node.point))
                ),
                None,
            )
            if node.kind is TopologyNodeKind.STATION_PORT:
                matches = [
                    port
                    for port in self._station_port_constraints
                    if port.station_id == node.station_id
                    and _points_close(port.port_point, Point(*node.point))
                ]
                if matches:
                    # The outside route starts after the fixed vertical stub;
                    # the room boundary point itself remains a hard anchor in
                    # the station validation ledger.
                    point = (matches[0].stub_end.x, matches[0].stub_end.y)
            if matching_port is not None:
                point = (matching_port.stub_end.x, matching_port.stub_end.y)
            nodes.append(
                ExternalNode(
                    key=node.key,
                    kind=(
                        ExternalNodeKind.STATION_PORT
                        if matching_port is not None
                        else external_kind(node.kind)
                    ),
                    point=point,
                    object_ids=node.object_ids,
                    glink_refs=node.glink_refs,
                    outward_direction=(
                        None
                        if matching_port is not None
                        else external_direction(node.outward_direction)
                    ),
                    station_id=(
                        matching_port.station_id
                        if matching_port is not None
                        else node.station_id
                    ),
                )
            )
        node_by_key = {node.key: node for node in nodes}

        def edge_is_station_internal(edge: object) -> bool:
            points = getattr(edge, "points")
            if not points:
                return True
            return any(
                any(_point_inside_station(point, bounds) for point in points)
                for _station_id, bounds in frame_boxes
            )

        mutable_edges: list[ExternalEdge] = []
        for order, edge in enumerate(topology.edges):
            start_node = node_by_key.get(edge.start_node)
            end_node = node_by_key.get(edge.end_node)
            if start_node is None or end_node is None:
                continue
            points = tuple((float(point[0]), float(point[1])) for point in edge.points)
            # Keep the primitive's complete source geometry, including the
            # fixed room-boundary→stub portion.  The route planner uses the
            # stub as its external anchor, while the XML apply step splices
            # the new exterior path after that immutable prefix/suffix.
            rigid = bool(edge.rigid) or edge_is_station_internal(edge)
            # A station mutation is only rigid when this topology fragment is
            # actually inside a station; an edge continuing past the stub is
            # still eligible for external routing.
            if edge.path in station_rigid_paths and edge_is_station_internal(edge):
                rigid = True
            if edge.path in station_mutation_paths and edge_is_station_internal(edge):
                rigid = True
            mutable_edges.append(
                ExternalEdge(
                    key=edge.key,
                    path=edge.path,
                    start_node=edge.start_node,
                    end_node=edge.end_node,
                    points=points,
                    source_interval=edge.source_interval,
                    object_ids=edge.object_ids,
                    glink_refs=edge.glink_refs,
                    rigid=rigid,
                    document_order=order,
                )
            )

        degree: Counter[str] = Counter()
        edges_by_key = {edge.key: edge for edge in mutable_edges}
        for edge in mutable_edges:
            degree[edge.start_node] += 1
            degree[edge.end_node] += 1

        def chain_priority(chain: object) -> ExternalPriority:
            endpoint_nodes = [node_by_key.get(key) for key in chain.endpoint_nodes]
            endpoint_kinds = {node.kind for node in endpoint_nodes if node is not None}
            if endpoint_kinds == {ExternalNodeKind.STATION_PORT}:
                return ExternalPriority.TRUNK
            if ExternalNodeKind.STATION_PORT in endpoint_kinds:
                return ExternalPriority.STATION_FEEDER
            member_edges = [edges_by_key.get(key) for key in chain.member_edge_keys]
            member_nodes = {
                node_key
                for edge in member_edges
                if edge is not None
                for node_key in (edge.start_node, edge.end_node)
            }
            if any(degree[node_key] > 2 for node_key in member_nodes):
                return ExternalPriority.BRANCH_STRING
            return ExternalPriority.ORDINARY

        chains: list[ExternalChain] = []
        for chain in topology.chains:
            members = [edges_by_key.get(key) for key in chain.member_edge_keys]
            members = [edge for edge in members if edge is not None]
            if not members:
                continue
            # ``LogicalLineChain.fixed`` means that the chain has semantic
            # endpoint anchors; it does not mean that its exterior geometry
            # is frozen.  Only a rigid member fragment (station interior,
            # bus, or previously accepted fixed route) freezes the chain.
            rigid = any(edge.rigid for edge in members)
            chains.append(
                ExternalChain(
                    key=chain.key,
                    member_edge_keys=tuple(edge.key for edge in members),
                    member_paths=tuple(edge.path for edge in members),
                    endpoint_nodes=chain.endpoint_nodes,
                    object_ids=chain.object_ids,
                    glink_refs=chain.glink_refs,
                    reference_conflict=chain.reference_conflict,
                    priority=chain_priority(chain),
                    fixed=rigid,
                )
            )

        # The core station validator also accounts for the line stroke.  Add
        # a small adapter-side margin so an exterior route found on the sparse
        # track boundary cannot later graze that stroke and be classified as a
        # new station-clearance intersection.
        station_extra_padding = 0.2
        obstacles: list[ExternalObstacle] = [
            ExternalObstacle(
                key=f"station:{frame.station_id}",
                kind=ExternalObstacleKind.STATION,
                bounds=(
                    frame.room_bounds[0] - station_extra_padding,
                    frame.room_bounds[1] - station_extra_padding,
                    frame.room_bounds[2] + station_extra_padding,
                    frame.room_bounds[3] + station_extra_padding,
                ),
                owner_key=frame.station_id,
            )
            for frame in frames
        ]
        for obstacle in self._device_route_obstacles():
            obstacles.append(
                ExternalObstacle(
                    key=obstacle.key,
                    kind=ExternalObstacleKind.DEVICE,
                    bounds=(
                        obstacle.bounds.min_x,
                        obstacle.bounds.min_y,
                        obstacle.bounds.max_x,
                        obstacle.bounds.max_y,
                    ),
                    owner_key=next(iter(sorted(obstacle.object_ids)), None),
                )
            )

        fixed_segments: list[OccupiedSegment] = []
        chain_by_edge = {
            edge_key: chain
            for chain in chains
            for edge_key in chain.member_edge_keys
            if chain.fixed
        }
        for edge in mutable_edges:
            chain = chain_by_edge.get(edge.key)
            if chain is None or edge_is_station_internal(edge):
                continue
            for start, end in zip(edge.points, edge.points[1:]):
                fixed_segments.append(
                    OccupiedSegment(
                        owner_key=chain.key,
                        start=start,
                        end=end,
                        object_ids=edge.object_ids,
                        glink_refs=edge.glink_refs,
                    )
                )
        ordered_obstacles = tuple(sorted(obstacles, key=lambda item: item.key))
        obstacle_index_x = tuple(sorted(ordered_obstacles, key=lambda item: (item.bounds[0], item.key)))
        obstacle_index_y = tuple(sorted(ordered_obstacles, key=lambda item: (item.bounds[1], item.key)))
        return ExternalRoutingSnapshot(
            nodes=tuple(sorted(nodes, key=lambda item: item.key)),
            edges=tuple(sorted(mutable_edges, key=lambda item: (item.document_order, item.key))),
            chains=tuple(sorted(chains, key=lambda item: item.key)),
            obstacles=ordered_obstacles,
            fixed_segments=tuple(fixed_segments),
            clearance=STATION_ROUTE_CLEARANCE,
            obstacles_by_min_x=obstacle_index_x,
            obstacles_by_min_y=obstacle_index_y,
        )

    def _run_external_routing_stage(self) -> ExternalRoutingResult:
        """Plan and apply station-exterior routes inside the caller's transaction."""

        snapshot = self._external_routing_snapshot()
        plan = route_external_chains(snapshot)
        self._external_snapshot_warnings = tuple(
            f"{item.code.value}：{item.detail}" for item in plan.skipped
        )
        mutations = self._apply_external_routing_plan(plan)
        self._external_mutations = mutations
        forced = sum(
            1
            for proposal in plan.proposals
            if not all(
                _is_orthogonal_points(member.old_points)
                for member in proposal.member_routes
            )
        )
        direct_lz = sum(
            1
            for proposal in plan.proposals
            if "ASTAR" not in proposal.method
        )
        result = ExternalRoutingResult(
            inspected_chains=len(snapshot.chains),
            routable_chains=sum(not chain.fixed for chain in snapshot.chains),
            optimized_chains=len(plan.proposals),
            retained_chains=len(plan.retained_chain_keys),
            skipped_chains=len(plan.skipped),
            rewritten_primitives=len(mutations),
            total_length_before=plan.metrics_before.total_length,
            total_length_after=plan.metrics_after.total_length,
            bends_before=plan.metrics_before.total_bends,
            bends_after=plan.metrics_after.total_bends,
            crossings_before=plan.metrics_before.perpendicular_crossings,
            crossings_after=plan.metrics_after.perpendicular_crossings,
            overlaps_before=plan.metrics_before.collinear_overlaps,
            overlaps_after=plan.metrics_after.collinear_overlaps,
            station_penetrations_before=plan.metrics_before.station_penetrations,
            station_penetrations_after=plan.metrics_after.station_penetrations,
            device_penetrations_before=plan.metrics_before.device_penetrations,
            device_penetrations_after=plan.metrics_after.device_penetrations,
            zero_lengths_before=plan.metrics_before.zero_length_segments,
            zero_lengths_after=plan.metrics_after.zero_length_segments,
            forced_orthogonal_chains=forced,
            direct_lz_routes=direct_lz,
            astar_routes=plan.astar_routes,
            ripup_components=plan.ripup_components,
            warnings=self._external_snapshot_warnings,
        )
        self._external_result = result
        return result

    def _reset_final_layout_ledgers(self) -> None:
        """Clear only ledgers produced by a final layout action."""
        self._chain_constraints = None
        self._canvas_crop = None
        self._layout_stroke_width = None
        self._color_normalization_result = None
        self._text_deduplication_result = None
        self._symbol_mutations = ()
        self._symbol_warnings = ()
        self._text_mutations = ()
        self._text_avoidance_warnings = ()
        self._external_result = None
        self._external_mutations = ()
        self._external_snapshot_warnings = ()
        self._layout_optimized = False

    def _complete_layout_after_external(
        self,
        external_result: ExternalRoutingResult,
    ) -> ConversionResult:
        route = self._orthogonalize_routes()
        symbols = self._normalize_device_symbols()
        text_avoidance = self._avoid_text_overlaps()
        text_deduplication = self._suppress_duplicate_texts()
        self._restore_degenerate_layout_primitives()
        canvas_crop = self.crop_canvas(padding_ratio=CANVAS_CROP_PADDING_RATIO)
        target_line_width = self._target_layout_stroke_width(
            canvas_crop.canvas_bounds
        )
        normalized_line_widths = self._normalize_layout_stroke_widths(
            target_line_width
        )
        color_normalization = self._normalize_layout_colors(canvas_crop)
        return ConversionResult(
            external_routing=external_result,
            inspected_primitives=route.inspected_primitives,
            converted_primitives=route.converted_primitives,
            converted_segments=route.converted_segments,
            inserted_bends=route.inserted_bends,
            unchanged_segments=route.unchanged_segments,
            skipped_unsupported_primitives=route.skipped_unsupported_primitives,
            bends_before=route.bends_before,
            bends_after=route.bends_after,
            removed_bends=route.removed_bends,
            merged_segments=route.merged_segments,
            optimized_chains=route.optimized_chains,
            skipped_chains=route.skipped_chains,
            normalized_line_widths=normalized_line_widths,
            target_line_width=target_line_width,
            inspected_devices=symbols.inspected_devices,
            semantic_symbol_groups=symbols.semantic_groups,
            normalized_devices=symbols.normalized_devices,
            skipped_symbol_devices=symbols.skipped_devices,
            preserved_symbol_variants=symbols.preserved_variants,
            symbol_warnings=symbols.warnings,
            inspected_text_labels=text_avoidance.inspected_labels,
            initial_text_overlaps=text_avoidance.initial_overlaps,
            moved_text_labels=text_avoidance.moved_labels,
            resolved_text_overlaps=text_avoidance.resolved_overlaps,
            remaining_text_overlaps=text_avoidance.remaining_overlaps,
            skipped_text_labels=text_avoidance.skipped_labels,
            text_warnings=text_avoidance.warnings,
            text_deduplication=text_deduplication,
            canvas_crop=canvas_crop,
            color_normalization=color_normalization,
        )

    def _external_route_slice(
        self,
        points: tuple[Point, ...],
        start_distance: float,
        end_distance: float,
    ) -> tuple[Point, ...]:
        """Return a distance-parameterized slice of one source primitive."""

        if len(points) < 2:
            return points
        reverse = end_distance < start_distance
        low, high = sorted((start_distance, end_distance))
        cumulative = 0.0

        def at_distance(target: float) -> Point:
            running = 0.0
            for start, end in zip(points, points[1:]):
                length = math.hypot(end.x - start.x, end.y - start.y)
                if running + length >= target - ORTHOGONAL_TOLERANCE:
                    if length <= ORTHOGONAL_TOLERANCE:
                        return start
                    ratio = max(0.0, min(1.0, (target - running) / length))
                    return Point(
                        start.x + ratio * (end.x - start.x),
                        start.y + ratio * (end.y - start.y),
                    )
                running += length
            return points[-1]

        values: list[Point] = [at_distance(low)]
        for index in range(1, len(points) - 1):
            cumulative += math.hypot(
                points[index].x - points[index - 1].x,
                points[index].y - points[index - 1].y,
            )
            if low + ORTHOGONAL_TOLERANCE < cumulative < high - ORTHOGONAL_TOLERANCE:
                values.append(points[index])
        values.append(at_distance(high))
        result: list[Point] = []
        for point in values:
            if not result or not _points_close(result[-1], point):
                result.append(point)
        sliced = tuple(result)
        return tuple(reversed(sliced)) if reverse else sliced

    def _merge_external_route_members(
        self,
        primitive: _Primitive,
        members: Sequence[ExternalMemberRoute],
        chain_keys: tuple[str, ...] = (),
    ) -> tuple[tuple[Point, ...], tuple[_ProtectedRouteSpan, ...]]:
        """Merge disjoint topology fragments back into one XML primitive."""

        source = tuple(primitive.world_points)
        total = _polyline_length_euclidean(source)
        replacements: list[tuple[float, float, tuple[Point, ...], ExternalMemberRoute]] = []
        for member in members:
            start_distance, end_distance = member.source_interval
            low, high = sorted((start_distance, end_distance))
            if low < -ORTHOGONAL_TOLERANCE or high > total + ORTHOGONAL_TOLERANCE:
                raise ValueError(f"站外线路 {_path_text(member.path)} 的源区间超出图元范围")
            routed = tuple(Point(*point) if not isinstance(point, Point) else point for point in member.new_points)
            old_fragment = tuple(Point(*point) if not isinstance(point, Point) else point for point in member.old_points)
            if len(routed) < 2:
                raise ValueError(f"站外线路 {_path_text(member.path)} 的新路线为空")
            if len(old_fragment) >= 2 and _points_close(routed[0], old_fragment[-1]) and _points_close(
                routed[-1], old_fragment[0]
            ):
                routed = tuple(reversed(routed))
            replacements.append((low, high, routed, member))
        replacements.sort(key=lambda item: (item[0], item[1], _path_text(item[3].path)))
        for previous, current in zip(replacements, replacements[1:]):
            if current[0] < previous[1] - ORTHOGONAL_TOLERANCE:
                same_interval = abs(current[0] - previous[0]) <= ORTHOGONAL_TOLERANCE and abs(
                    current[1] - previous[1]
                ) <= ORTHOGONAL_TOLERANCE
                if not same_interval or not _routes_close(current[2], previous[2]):
                    raise ValueError(f"站外线路 {_path_text(current[3].path)} 的源区间与其他逻辑链重叠")
        unique: list[tuple[float, float, tuple[Point, ...], ExternalMemberRoute]] = []
        for replacement in replacements:
            if unique and abs(replacement[0] - unique[-1][0]) <= ORTHOGONAL_TOLERANCE and abs(
                replacement[1] - unique[-1][1]
            ) <= ORTHOGONAL_TOLERANCE:
                continue
            unique.append(replacement)
        replacements = unique
        if not replacements:
            return source, ()
        boundaries = {0.0, total}
        boundaries.update(value for item in replacements for value in item[:2])
        ordered_boundaries = sorted(boundaries)

        def append_unique(target: list[Point], values: Iterable[Point]) -> None:
            for point in values:
                if not target or not _points_close(target[-1], point):
                    target.append(point)

        merged: list[Point] = []
        protected_spans: list[_ProtectedRouteSpan] = []
        for start_distance, end_distance in zip(ordered_boundaries, ordered_boundaries[1:]):
            if end_distance - start_distance <= ORTHOGONAL_TOLERANCE:
                continue
            midpoint = (start_distance + end_distance) / 2.0
            selected = next(
                (
                    item
                    for item in replacements
                    if item[0] - ORTHOGONAL_TOLERANCE <= midpoint <= item[1] + ORTHOGONAL_TOLERANCE
                ),
                None,
            )
            if selected is None:
                append_unique(merged, self._external_route_slice(source, start_distance, end_distance))
            else:
                append_unique(merged, selected[2])
                protected_spans.append(
                    _ProtectedRouteSpan(
                        path=primitive.path,
                        role=_RouteSegmentRole.EXTERNAL_ROUTED,
                        points=tuple(selected[2]),
                        chain_keys=chain_keys,
                        source_intervals=(
                            (selected[0], selected[1]),
                        ),
                    )
                )
        return tuple(merged), _merge_adjacent_protected_spans(protected_spans)

    def _apply_external_routing_plan(
        self,
        plan: ExternalRoutingPlan,
    ) -> tuple[_ExternalRouteMutation, ...]:
        current = {item.path: item for item in self._electrical_primitives()}
        mutations: list[_ExternalRouteMutation] = []
        members_by_path: dict[tuple[int, ...], list[ExternalMemberRoute]] = defaultdict(list)
        for proposal in plan.proposals:
            for member in proposal.member_routes:
                members_by_path[member.path].append(member)
        proposal_keys_by_path = {
            path: tuple(
                sorted(
                    {
                        proposal.chain_key
                        for proposal in plan.proposals
                        if any(item.path == path for item in proposal.member_routes)
                    }
                )
            )
            for path in members_by_path
        }
        for path in sorted(members_by_path):
            members = members_by_path[path]
            member = members[0]
            primitive = current.get(member.path)
            if primitive is None:
                raise ValueError(f"站外路由计划包含未知线路 {_path_text(member.path)}")
            expected_old = tuple(primitive.world_points)
            routed_points, external_spans = self._merge_external_route_members(
                primitive,
                members,
                proposal_keys_by_path[path],
            )
            new_points, station_spans = self._splice_external_route(
                primitive,
                expected_old,
                routed_points,
            )
            protected_spans = tuple(
                sorted(
                    (*station_spans, *external_spans),
                    key=lambda span: (
                        _find_subroute_index(new_points, span.points) is None,
                        _find_subroute_index(new_points, span.points) or 0,
                    ),
                )
            )
            try:
                _split_route_by_protected_spans(path, new_points, protected_spans)
            except ValueError as error:
                self._external_snapshot_warnings += (
                    f"{ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE.value}："
                    f"{_path_text(path)} 保护片段无法回写（{error}），已保留原图元",
                )
                continue
            if (
                len(new_points) < 2
                or not _points_close(new_points[0], expected_old[0])
                or not _points_close(new_points[-1], expected_old[-1])
            ):
                self._external_snapshot_warnings += (
                    f"{ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE.value}："
                    f"{_path_text(path)} 回写后端点无法保持，已保留原图元",
                )
                continue
            candidate_primitive = _Primitive(
                path=primitive.path,
                element=primitive.element,
                matrix=primitive.matrix,
                world_points=new_points,
            )
            new_clearance_pairs = self._station_clearance_pairs([candidate_primitive])
            own_station_ids = {
                constraint.station_id
                for constraint in self._station_port_constraints
                if constraint.path == path
            }
            unsafe_clearance = new_clearance_pairs - self._layout_station_clearance_pairs
            unsafe_clearance = {
                pair for pair in unsafe_clearance if pair[1] not in own_station_ids
            }
            if unsafe_clearance:
                self._external_snapshot_warnings += (
                    f"{ExternalIssueCode.NO_SAFE_EXTERNAL_ROUTE.value}："
                    f"{_path_text(path)} 回写后新增站房安全间距，已保留原图元",
                )
                continue
            old_tag = local_name(primitive.element.tag)
            self._set_world_points(primitive, new_points)
            mutations.append(
                _ExternalRouteMutation(
                    chain_keys=proposal_keys_by_path[path],
                    path=path,
                    source_intervals=tuple(
                        sorted(item.source_interval for item in members)
                    ),
                    old_points=expected_old,
                    external_points=new_points,
                    protected_spans=protected_spans,
                    line_to_polyline=(
                        old_tag == "line"
                        and local_name(primitive.element.tag) == "polyline"
                    ),
                )
            )
        return tuple(mutations)

    def _splice_external_route(
        self,
        primitive: _Primitive,
        old_points: tuple[Point, ...],
        routed_points: tuple[Point, ...],
    ) -> tuple[tuple[Point, ...], tuple[_ProtectedRouteSpan, ...]]:
        """Merge a routed exterior interval with an immutable station stub.

        The pure router starts at ``stub_end`` so it cannot enter a station.
        The SVG primitive, however, may also contain the boundary→stub
        segment.  Preserve that prefix/suffix and replace only the exterior
        continuation.  For ordinary device-to-device edges this reduces to
        returning the route in the primitive's original point order.
        """

        if len(old_points) >= 2 and len(routed_points) >= 2:
            if _points_close(routed_points[0], old_points[-1]) and _points_close(
                routed_points[-1], old_points[0]
            ):
                routed_points = tuple(reversed(routed_points))

        def deduplicate(points: Iterable[Point]) -> tuple[Point, ...]:
            result: list[Point] = []
            for point in points:
                if not result or not _points_close(result[-1], point):
                    result.append(point)
            return tuple(result)

        def station_span(points: Iterable[Point]) -> _ProtectedRouteSpan:
            cleaned = deduplicate(points)
            if len(cleaned) < 2 or _diagonal_count(cleaned):
                raise ValueError(
                    f"线路 {_path_text(primitive.path)} 的站房固定短段不是有效正交线"
                )
            return _ProtectedRouteSpan(
                path=primitive.path,
                role=_RouteSegmentRole.STATION_FIXED,
                points=cleaned,
            )

        for constraint in self._station_port_constraints:
            if constraint.path != primitive.path:
                continue
            port_point = constraint.port_point
            stub_end = constraint.stub_end
            stub_index = next(
                (
                    index
                    for index, point in enumerate(old_points)
                    if _points_close(point, stub_end)
                ),
                None,
            )
            if _points_close(old_points[0], port_point) and _points_close(
                routed_points[0], stub_end
            ):
                prefix = old_points[:stub_index] if stub_index is not None else (old_points[0],)
                if stub_index is None and not _points_close(prefix[-1], stub_end):
                    prefix = prefix + (stub_end,)
                return (
                    deduplicate((*prefix, *routed_points)),
                    (station_span((*prefix, stub_end)),),
                )
            if _points_close(old_points[-1], port_point) and _points_close(
                routed_points[-1], stub_end
            ):
                suffix = old_points[stub_index + 1 :] if stub_index is not None else (old_points[-1],)
                if stub_index is None and not _points_close(stub_end, suffix[0]):
                    suffix = (stub_end,) + suffix
                return (
                    deduplicate((*routed_points, *suffix)),
                    (station_span((stub_end, *suffix)),),
                )
        return deduplicate(routed_points), ()

    def optimize_layout(self) -> ConversionResult:
        """Run the complete rollback-safe layout optimization pipeline."""
        if not self.supports_legacy_workflow:
            raise ValueError(
                "single_line 格式仅支持‘宏节点布局布线 → 恢复站房形状’流程"
            )
        if self._state is not DocumentState.STATION_OPTIMIZED:
            raise ValueError("请先完成站内优化，再运行优化布局")
        original = self._capture_transaction_state()
        try:
            self.root = deepcopy(self.root)
            self.tree = etree.ElementTree(self.root)
            self._reset_final_layout_ledgers()
            external_result = self._run_external_routing_stage()
            result = self._complete_layout_after_external(external_result)
            self._layout_optimized = True
            self._state = DocumentState.OPTIMIZED
            validation = self.validate()
            if not validation.ok:
                raise ValueError(validation.summary)
            return result
        except Exception:
            self._restore_transaction_state(original)
            raise

    def _restore_degenerate_layout_primitives(self) -> None:
        """Keep every registered line/polyline as a two-point-or-more route."""

        current = {item.path: item for item in self._electrical_primitives()}
        for path, primitive in current.items():
            if len(primitive.world_points) >= 2:
                continue
            baseline = self._layout_endpoints.get(path)
            if baseline is None:
                continue
            self._set_world_points(primitive, baseline)

    def _orthogonalize_mutable_chunks(
        self,
        primitive: _Primitive,
        chunks: tuple[_RouteChunk, ...],
        contacts: tuple[tuple[float, Point], ...],
        obstacles: tuple[BBox, ...],
        allowed_obstacles: frozenset[int],
    ) -> tuple[tuple[Point, ...], int, int]:
        """Orthogonalize only mutable chunks and preserve protected chunks exactly."""

        output: list[_RouteChunk] = []
        converted_segments = 0
        inserted_bends = 0
        for chunk_index, chunk in enumerate(chunks):
            if chunk.role is not _RouteSegmentRole.MUTABLE:
                if _diagonal_count(chunk.points):
                    raise ValueError(
                        f"线路 {_path_text(primitive.path)} 的保护片段包含斜线"
                    )
                output.append(chunk)
                continue
            if len(chunk.points) < 2:
                output.append(chunk)
                continue
            local_contacts = _contacts_for_chunk(contacts, chunk)
            input_points = _insert_route_anchors(chunk.points, local_contacts)
            start_direction = None
            end_direction = None
            if chunk_index == 0:
                start_direction = self._semantic_endpoint_directions.get(
                    (primitive.path, 0)
                )
            if chunk_index == len(chunks) - 1:
                end_direction = self._semantic_endpoint_directions.get(
                    (primitive.path, 1)
                )
            local_obstacles = _route_obstacle_indices(input_points, obstacles)
            local_allowed = local_obstacles | allowed_obstacles
            new_points, diagonal_count = _orthogonalize_points(
                input_points,
                obstacles,
                local_allowed,
                start_direction,
                end_direction,
            )
            if len(new_points) < 2 or not _points_close(new_points[0], chunk.points[0]):
                raise ValueError(
                    f"线路 {_path_text(primitive.path)} 的可变片段起点无法保持"
                )
            if not _points_close(new_points[-1], chunk.points[-1]):
                raise ValueError(
                    f"线路 {_path_text(primitive.path)} 的可变片段终点无法保持"
                )
            protected_points = (
                chunk.points[0],
                chunk.points[-1],
                *(point for _, point in local_contacts),
            )
            simplified = _merge_monotonic_collinear(new_points, protected_points)
            if len(simplified) < 2 or _diagonal_count(simplified):
                simplified = new_points
            output.append(
                _RouteChunk(
                    path=chunk.path,
                    role=chunk.role,
                    points=simplified,
                )
            )
            converted_segments += diagonal_count
            inserted_bends += max(len(simplified) - len(input_points), 0)
        stitched = _stitch_route_chunks(tuple(output))
        if len(stitched) < 2:
            raise ValueError(f"线路 {_path_text(primitive.path)} 的拼接结果少于两个点")
        return stitched, converted_segments, inserted_bends

    def _orthogonalize_routes(self) -> _RouteOptimizationResult:
        inspected = 0
        converted_primitives = 0
        converted_segments = 0
        inserted_bends = 0
        unchanged_segments = 0
        skipped = self._unsupported_primitive_count()

        primitives = list(self._electrical_primitives())
        source_references = {
            primitive.path: _primitive_glink_references(primitive.element)
            for primitive in primitives
        }
        source_contacts = _find_protected_contacts(
            primitives,
            source_references,
        )
        source_contacts = _merge_semantic_contacts(
            source_contacts,
            self._semantic_attachments,
            {primitive.path: primitive for primitive in primitives},
        )
        station_frozen_paths = {
            constraint.path for constraint in self._station_route_constraints
        }
        external_by_path = {
            mutation.path: mutation for mutation in self._external_mutations
        }
        frozen_paths = set(station_frozen_paths) | set(external_by_path)
        station_boxes = self._station_boxes()
        for primitive in primitives:
            if len(primitive.world_points) < 2:
                continue
            inspected += 1
            if primitive.path in station_frozen_paths:
                unchanged_segments += len(primitive.world_points) - 1
                continue
            obstacles = _station_obstacle_boxes(primitive, station_boxes)
            if primitive.path in external_by_path:
                mutation = external_by_path[primitive.path]
                chunks = _split_route_by_protected_spans(
                    primitive.path,
                    primitive.world_points,
                    mutation.protected_spans,
                )
                allowed_obstacles = _route_obstacle_indices(
                    primitive.world_points,
                    obstacles,
                )
                new_points, diagonal_count, chunk_bends = (
                    self._orthogonalize_mutable_chunks(
                        primitive,
                        chunks,
                        source_contacts.get(primitive.path, ()),
                        obstacles,
                        allowed_obstacles,
                    )
                )
                unchanged_segments += max(
                    len(primitive.world_points) - 1 - diagonal_count,
                    0,
                )
                if diagonal_count == 0 and _routes_close(
                    new_points, primitive.world_points
                ):
                    continue
                self._set_world_points(primitive, new_points)
                converted_primitives += int(diagonal_count > 0)
                converted_segments += diagonal_count
                inserted_bends += chunk_bends
                continue
            protected_input = _insert_route_anchors(
                primitive.world_points,
                source_contacts.get(primitive.path, ()),
            )
            allowed_obstacles = _route_obstacle_indices(
                protected_input,
                obstacles,
            )
            new_points, diagonal_count = _orthogonalize_points(
                protected_input,
                obstacles,
                allowed_obstacles,
                self._semantic_endpoint_directions.get((primitive.path, 0)),
                self._semantic_endpoint_directions.get((primitive.path, 1)),
            )
            if len(new_points) < 2:
                # Never collapse a registered electrical primitive into a
                # point merely because a sub-pixel segment fell inside the
                # geometric tolerance.  Keeping its original two endpoints
                # lets validation report the source geometry instead of
                # losing the XML/path identity.
                new_points = protected_input
            unchanged_segments += len(protected_input) - 1 - diagonal_count
            if diagonal_count == 0:
                continue
            self._set_world_points(primitive, new_points)
            converted_primitives += 1
            converted_segments += diagonal_count
            inserted_bends += diagonal_count

        repaired_paths = {
            mutation.endpoint.key.path for mutation in self._repair_mutations
        }
        simplification, constraints = self._simplify_logical_routes(
            frozen_paths,
            protected_paths=repaired_paths,
        )
        self._chain_constraints = constraints
        return _RouteOptimizationResult(
            inspected_primitives=inspected,
            converted_primitives=converted_primitives,
            converted_segments=converted_segments,
            inserted_bends=inserted_bends,
            unchanged_segments=unchanged_segments,
            skipped_unsupported_primitives=skipped,
            bends_before=simplification.bends_before,
            bends_after=simplification.bends_after,
            removed_bends=max(
                simplification.bends_before - simplification.bends_after,
                0,
            ),
            merged_segments=max(
                simplification.segments_before - simplification.segments_after,
                0,
            ),
            optimized_chains=simplification.optimized_chains,
            skipped_chains=simplification.skipped_chains,
        )

    def _symbol_consumers_by_layer(self) -> dict[str, frozenset[str]]:
        consumers: dict[str, set[str]] = defaultdict(set)
        symbols = _symbol_elements_by_id(self.root)
        for item in self._walk():
            use = item.element
            if local_name(use.tag) != "use":
                continue
            layer_id = _enclosing_layer_id(use)
            symbol_id = _local_reference_id(use)
            if layer_id and symbol_id in symbols:
                consumers[symbol_id].add(layer_id)
        return {
            symbol_id: frozenset(layer_ids)
            for symbol_id, layer_ids in consumers.items()
        }

    def _used_symbol_ids(self) -> frozenset[str]:
        symbols = _symbol_elements_by_id(self.root)
        used = set(self._symbol_consumers_by_layer())
        pending = list(used)
        while pending:
            symbol_id = pending.pop()
            symbol = symbols.get(symbol_id)
            if symbol is None:
                continue
            for element in symbol.iter():
                if local_name(element.tag) != "use":
                    continue
                nested_id = _local_reference_id(element)
                if nested_id in symbols and nested_id not in used:
                    used.add(nested_id)
                    pending.append(nested_id)
        return frozenset(used)

    def _layout_stroke_paths(
        self,
        walk_items: dict[tuple[int, ...], _WalkItem] | None = None,
    ) -> frozenset[tuple[int, ...]]:
        active_walk = walk_items or {item.path: item for item in self._walk()}
        paths_by_element = {
            item.element: item.path for item in active_walk.values()
        }
        targets = {
            primitive.path for primitive in self._electrical_primitives()
        }
        targets.update(frame.source_path for frame in self._station_frames())

        for item in active_walk.values():
            element = item.element
            name = local_name(element.tag)
            if name not in LAYOUT_STROKE_TAGS:
                continue
            layer_id = _enclosing_layer_id(element)
            if not layer_id or layer_id in {TEXT_LAYER_ID, "BackGround_Layer", "Background_Layer"}:
                continue
            stroke = _effective_presentation_value(element, "stroke")
            if layer_id == "BusbarSection_Layer" or stroke not in {"", "none", "transparent"}:
                targets.add(item.path)

        symbols = _symbol_elements_by_id(self.root)
        for symbol_id in self._used_symbol_ids():
            symbol = symbols.get(symbol_id)
            if symbol is None:
                continue
            for element in symbol.iter():
                if local_name(element.tag) not in LAYOUT_STROKE_TAGS:
                    continue
                stroke = _effective_presentation_value(element, "stroke")
                if stroke in {"", "none", "transparent"}:
                    continue
                path = paths_by_element.get(element)
                if path is not None:
                    targets.add(path)
        return frozenset(targets)

    def _text_duplicate_groups(
        self,
        labels: Iterable[_TextLabel],
    ) -> tuple[_TextDuplicateGroup, ...]:
        groups: list[_TextDuplicateGroup] = []
        for label in labels:
            members_by_text: dict[str, list[_TextMember]] = defaultdict(list)
            for member in label.members:
                if _inherited_presentation_number(
                    member.element,
                    "fill-opacity",
                    1.0,
                ) <= ORTHOGONAL_TOLERANCE:
                    continue
                normalized = " ".join("".join(member.element.itertext()).split())
                if normalized:
                    members_by_text[normalized].append(member)
            for normalized, members in members_by_text.items():
                if len(members) < 2:
                    continue
                anchors = {
                    member.path: member.matrix.apply(
                        Point(member.original_x, member.original_y)
                    )
                    for member in members
                }
                center = Point(
                    sum(point.x for point in anchors.values()) / len(anchors),
                    sum(point.y for point in anchors.values()) / len(anchors),
                )
                survivor = min(
                    members,
                    key=lambda member: (
                        math.hypot(
                            anchors[member.path].x - center.x,
                            anchors[member.path].y - center.y,
                        ),
                        member.path,
                    ),
                )
                groups.append(
                    _TextDuplicateGroup(
                        label_key=label.key,
                        normalized_text=normalized,
                        survivor_path=survivor.path,
                        suppressed_paths=tuple(
                            member.path
                            for member in members
                            if member.path != survivor.path
                        ),
                    )
                )
        return tuple(groups)

    def _device_black_fill_targets(
        self,
        walk_items: dict[tuple[int, ...], _WalkItem] | None = None,
    ) -> tuple[frozenset[tuple[int, ...]], tuple[str, ...]]:
        active_walk = walk_items or {item.path: item for item in self._walk()}
        paths_by_element = {
            item.element: item.path for item in active_walk.values()
        }
        consumers = self._symbol_consumers_by_layer()
        symbols = _symbol_elements_by_id(self.root)
        targets: set[tuple[int, ...]] = set()
        shared: list[str] = []
        for symbol_id, layer_ids in consumers.items():
            target_layers = layer_ids.intersection(BLACK_FILL_TARGET_TAGS_BY_LAYER)
            if not target_layers:
                continue
            symbol = symbols.get(symbol_id)
            if symbol is None:
                continue
            target_tags = frozenset().union(
                *(BLACK_FILL_TARGET_TAGS_BY_LAYER[layer_id] for layer_id in target_layers)
            )
            black_paths = {
                paths_by_element[element]
                for element in symbol.iter()
                if element in paths_by_element
                and local_name(element.tag) in target_tags
                and _is_black_paint(_effective_presentation_value(element, "fill"))
            }
            if not black_paths:
                continue
            if layer_ids - BLACK_FILL_TARGET_TAGS_BY_LAYER.keys():
                shared.append(symbol_id)
                continue
            targets.update(black_paths)
        return frozenset(targets), tuple(sorted(shared))

    def _target_layout_stroke_width(self, canvas_bounds: BBox) -> float:
        del canvas_bounds
        return TARGET_LINE_WIDTH

    def _normalize_layout_stroke_widths(self, target_width: float) -> int:
        if not math.isfinite(target_width) or target_width <= ORTHOGONAL_TOLERANCE:
            raise ValueError("目标业务轮廓线宽无效")
        changed = 0
        target = format_number(target_width)
        walk_items = {item.path: item for item in self._walk()}
        missing = self._source_layout_stroke_paths - walk_items.keys()
        if missing:
            raise ValueError(
                "线宽统一找不到业务轮廓路径 "
                + ", ".join(_path_text(path) for path in sorted(missing))
            )
        for path in sorted(self._source_layout_stroke_paths):
            element = walk_items[path].element
            before = _inherited_presentation_number(
                element,
                "stroke-width",
                1.0,
            )
            _set_presentation_property(element, "stroke-width", target)
            if not _numbers_close(before, target_width):
                changed += 1
        self._layout_stroke_width = target_width
        return changed

    def _suppress_duplicate_texts(self) -> TextDeduplicationResult:
        walk_items = {item.path: item for item in self._walk()}
        missing = self._source_duplicate_text_paths - walk_items.keys()
        if missing:
            raise ValueError(
                "重复文字清理找不到文字路径 "
                + ", ".join(_path_text(path) for path in sorted(missing))
            )
        for path in sorted(self._source_duplicate_text_paths):
            _set_presentation_property(
                walk_items[path].element,
                "fill-opacity",
                "0",
            )
        result = TextDeduplicationResult(
            inspected_labels=len(self._source_text_labels),
            duplicate_groups=len(self._source_duplicate_text_groups),
            suppressed_elements=len(self._source_duplicate_text_paths),
        )
        self._text_deduplication_result = result
        return result

    def _normalize_layout_colors(
        self,
        canvas_crop: CanvasCropResult,
    ) -> ColorNormalizationResult:
        """Apply the approved color palette to exact standard-layout roles."""

        if self._source_black_fill_shared_symbol_ids:
            raise ValueError(
                "指定设备黑色填充图例同时被其他设备引用："
                + ", ".join(self._source_black_fill_shared_symbol_ids)
            )

        backgrounds = _background_rectangles(self.root)
        inserted_background = False
        if not backgrounds:
            background_layers = tuple(
                child for child in self.root if _is_background_layer(child)
            )
            if background_layers:
                layer = background_layers[0]
            else:
                namespace = etree.QName(self.root).namespace
                group_tag = f"{{{namespace}}}g" if namespace else "g"
                layer = etree.Element(group_tag)
                layer.set("id", "BackGround_Layer")
                layer.set("data-thy5-role", GENERATED_CANVAS_BACKGROUND_ROLE)
                insertion_index = next(
                    (
                        index
                        for index, child in enumerate(self.root)
                        if isinstance(child.tag, str)
                        and local_name(child.tag) not in NON_RENDERED_TAGS
                    ),
                    len(self.root),
                )
                self.root.insert(insertion_index, layer)
            namespace = etree.QName(self.root).namespace
            rect_tag = f"{{{namespace}}}rect" if namespace else "rect"
            background = etree.Element(rect_tag)
            background.set("data-thy5-role", GENERATED_CANVAS_BACKGROUND_ROLE)
            layer.insert(0, background)
            backgrounds = (background,)
            inserted_background = True

        bounds = canvas_crop.canvas_bounds
        for background in backgrounds:
            background.set("x", format_number(bounds.min_x))
            background.set("y", format_number(bounds.min_y))
            background.set("width", format_number(bounds.width))
            background.set("height", format_number(bounds.height))
            _set_presentation_property(background, "fill", TARGET_BACKGROUND_COLOR)
            _set_presentation_property(background, "stroke", "none")

        primitives = {
            primitive.path: primitive for primitive in self._electrical_primitives()
        }
        missing_lines = self._source_electrical_color_paths - primitives.keys()
        if missing_lines:
            raise ValueError(
                "颜色统一找不到电气线路路径 "
                + ", ".join(_path_text(path) for path in sorted(missing_lines))
            )
        for path in sorted(self._source_electrical_color_paths):
            _set_presentation_property(
                primitives[path].element,
                "stroke",
                TARGET_LINE_COLOR,
            )

        walk_items = {item.path: item for item in self._walk()}
        missing_frames = self._source_station_frame_paths - walk_items.keys()
        if missing_frames:
            raise ValueError(
                "颜色统一找不到站房外框路径 "
                + ", ".join(_path_text(path) for path in sorted(missing_frames))
            )
        for path in sorted(self._source_station_frame_paths):
            _set_presentation_property(
                walk_items[path].element,
                "stroke",
                TARGET_LINE_COLOR,
            )

        missing_text = self._source_text_color_paths - walk_items.keys()
        if missing_text:
            raise ValueError(
                "颜色统一找不到文字路径 "
                + ", ".join(_path_text(path) for path in sorted(missing_text))
            )
        for path in sorted(self._source_text_color_paths):
            element = walk_items[path].element
            _set_presentation_property(element, "fill", TARGET_TEXT_COLOR)
            _set_presentation_property(element, "stroke", "none")

        missing_device_fills = (
            self._source_device_black_fill_paths - walk_items.keys()
        )
        if missing_device_fills:
            raise ValueError(
                "指定设备填充清理找不到图例路径 "
                + ", ".join(
                    _path_text(path) for path in sorted(missing_device_fills)
                )
            )
        for path in sorted(self._source_device_black_fill_paths):
            _set_presentation_property(
                walk_items[path].element,
                "fill",
                "none",
            )

        result = ColorNormalizationResult(
            background_rectangles=len(backgrounds),
            inserted_background=inserted_background,
            electrical_lines=len(self._source_electrical_color_paths),
            station_frames=len(self._source_station_frame_paths),
            text_elements=len(self._source_text_color_paths),
            device_black_fills_removed=len(
                self._source_device_black_fill_paths
            ),
        )
        self._color_normalization_result = result
        return result

    def _device_symbol_profiles(self) -> tuple[_DeviceSymbolProfile, ...]:
        symbols = _symbol_elements_by_id(self.root)
        symbol_order = {symbol_id: index for index, symbol_id in enumerate(symbols)}
        profiles: list[_DeviceSymbolProfile] = []
        for document_order, item in enumerate(self._walk()):
            use = item.element
            if local_name(use.tag) != "use":
                continue
            symbol_id = _local_reference_id(use)
            symbol = symbols.get(symbol_id)
            if symbol is None or symbol_id == "terminal":
                continue
            owner = _business_owner(use)
            identity = _owner_psr_identity(owner)
            if identity is None:
                continue
            owner_object_id, psr_type = identity
            layer_id = _enclosing_layer_id(use)
            if not layer_id or layer_id in DEVICE_EXCLUDED_LAYERS:
                continue
            family = _symbol_family(symbol_id)
            if family in EXCLUDED_SYMBOL_FAMILIES:
                continue
            terminals = _symbol_terminals(symbol)
            if not terminals:
                continue
            group_key = (
                layer_id,
                psr_type,
                family,
                _symbol_state_signature(symbol),
                _symbol_voltage_signature(use, symbol),
                _terminal_structure_signature(terminals),
                _symbol_internal_structure_signature(symbol),
            )
            profiles.append(
                _DeviceSymbolProfile(
                    path=item.path,
                    use=use,
                    owner_object_id=owner_object_id,
                    layer_id=layer_id,
                    psr_type=psr_type,
                    symbol_id=symbol_id,
                    family=family,
                    terminals=terminals,
                    group_key=group_key,
                    document_order=document_order,
                )
            )
        return tuple(profiles)

    def _profile_terminal_world_points(
        self,
        profile: _DeviceSymbolProfile,
        walk_items: dict[tuple[int, ...], _WalkItem] | None = None,
        symbols: dict[str, etree._Element] | None = None,
    ) -> tuple[tuple[str, Point], ...]:
        active_walk_items = walk_items or {item.path: item for item in self._walk()}
        active_symbols = symbols or _symbol_elements_by_id(self.root)
        item = active_walk_items.get(profile.path)
        symbol = active_symbols.get(profile.symbol_id)
        if item is None or symbol is None:
            return ()
        matrix = _device_instance_matrix(item, symbol)
        return tuple(
            (terminal.index, matrix.apply(terminal.point))
            for terminal in profile.terminals
        )

    def device_terminal_world_points(
        self,
    ) -> dict[str, tuple[tuple[str, Point], ...]]:
        walk_items = {item.path: item for item in self._walk()}
        symbols = _symbol_elements_by_id(self.root)
        return {
            profile.owner_object_id: tuple(
                (
                    index,
                    Point(round(point.x, 8), round(point.y, 8)),
                )
                for index, point in self._profile_terminal_world_points(
                    profile,
                    walk_items,
                    symbols,
                )
            )
            for profile in self._device_symbol_profiles()
        }

    def _expected_device_terminals(
        self,
        path: tuple[int, ...],
    ) -> tuple[tuple[str, Point], ...]:
        """Return the immutable source terminal coordinates for one device."""

        return self._source_device_terminals.get(path, ())

    def _normalize_device_symbols(self) -> SymbolNormalizationResult:
        profiles = self._device_symbol_profiles()
        groups: dict[tuple[object, ...], list[_DeviceSymbolProfile]] = defaultdict(list)
        for profile in profiles:
            groups[profile.group_key].append(profile)

        symbols = _symbol_elements_by_id(self.root)
        definition_order = {
            symbol_id: index for index, symbol_id in enumerate(symbols)
        }
        walk_items = {item.path: item for item in self._walk()}
        mutations: list[_SymbolMutation] = []
        warnings: list[str] = []
        normalized = 0
        skipped = 0

        for group_key, members in groups.items():
            counts = Counter(profile.symbol_id for profile in members)
            canonical_symbol_id = min(
                counts,
                key=lambda symbol_id: (
                    -counts[symbol_id],
                    definition_order.get(symbol_id, math.inf),
                ),
            )
            canonical_symbol = symbols[canonical_symbol_id]
            canonical_terminals = _symbol_terminals(canonical_symbol)
            for profile in members:
                if profile.symbol_id == canonical_symbol_id:
                    continue
                item = walk_items.get(profile.path)
                old_symbol = symbols.get(profile.symbol_id)
                if item is None or old_symbol is None:
                    skipped += 1
                    warnings.append(
                        f"设备 {profile.owner_object_id}：找不到原图例实例，已保留原图例"
                    )
                    continue

                old_transform = parse_transform(profile.use.get("transform"))
                determinant = (
                    old_transform.a * old_transform.d
                    - old_transform.b * old_transform.c
                )
                if abs(determinant) <= ORTHOGONAL_TOLERANCE:
                    skipped += 1
                    warnings.append(
                        f"设备 {profile.owner_object_id}：实例变换不可逆，已保留原图例"
                    )
                    continue

                old_local = _use_terminal_points_below_transform(
                    profile.use,
                    old_symbol,
                    profile.terminals,
                )
                new_local = _use_terminal_points_below_transform(
                    profile.use,
                    canonical_symbol,
                    canonical_terminals,
                )
                if tuple(index for index, _ in old_local) != tuple(
                    index for index, _ in new_local
                ):
                    skipped += 1
                    warnings.append(
                        f"设备 {profile.owner_object_id}：标准图例端子索引不一致，已保留原图例"
                    )
                    continue
                correction = _similarity_from_ordered_points(
                    tuple(point for _, point in new_local),
                    tuple(point for _, point in old_local),
                )
                if correction is None:
                    skipped += 1
                    warnings.append(
                        f"设备 {profile.owner_object_id}：标准图例端子无法精确对齐，已保留原图例"
                    )
                    continue

                source_terminals = self._profile_terminal_world_points(
                    profile,
                    walk_items,
                    symbols,
                )
                original_attributes = dict(profile.use.attrib)
                new_transform = old_transform @ correction
                _set_local_reference_id(profile.use, canonical_symbol_id)
                profile.use.set("transform", _format_matrix(new_transform))

                parent_matrix = item.matrix @ old_transform.inverse()
                candidate_matrix = (
                    parent_matrix
                    @ new_transform
                    @ Matrix.translation(
                        parse_number(profile.use.get("x")),
                        parse_number(profile.use.get("y")),
                    )
                    @ _symbol_viewbox_matrix(profile.use, canonical_symbol)
                    @ parse_transform(canonical_symbol.get("transform"))
                )
                candidate_terminals = tuple(
                    (terminal.index, candidate_matrix.apply(terminal.point))
                    for terminal in canonical_terminals
                )
                if not _indexed_points_close(source_terminals, candidate_terminals):
                    profile.use.attrib.clear()
                    profile.use.attrib.update(original_attributes)
                    skipped += 1
                    warnings.append(
                        f"设备 {profile.owner_object_id}：替换复算未保持端子坐标，已保留原图例"
                    )
                    continue

                mutations.append(
                    _SymbolMutation(
                        path=profile.path,
                        object_id=profile.owner_object_id,
                        old_symbol_id=profile.symbol_id,
                        new_symbol_id=canonical_symbol_id,
                        source_terminals=self._expected_device_terminals(profile.path),
                        group_key=group_key,
                        final_attributes=tuple(sorted(profile.use.attrib.items())),
                    )
                )
                normalized += 1

        self._symbol_mutations = tuple(mutations)
        self._symbol_warnings = tuple(warnings)
        return SymbolNormalizationResult(
            inspected_devices=len(profiles),
            semantic_groups=len(groups),
            normalized_devices=normalized,
            skipped_devices=skipped,
            preserved_variants=len(groups),
            warnings=tuple(warnings),
        )

    def validate(self) -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []

        authorized = (
            frozenset(
                path
                for item in self._global_node_mutations
                for path in item.owner_paths
            )
            if self._state is DocumentState.GLOBAL_LAYOUT_RESTORED
            else frozenset()
        )
        expected_semantics = (
            self._source_global_semantics
            if self._state is DocumentState.GLOBAL_LAYOUT_RESTORED
            else self._source_layout_semantics
            if self._layout_optimized
            else self._source_semantics
        )
        if self._semantic_snapshot(
            authorized,
            authorize_layout_colors=self._layout_optimized,
        ) != expected_semantics:
            errors.append("受保护的 ID、引用、元数据、样式、文字或元素顺序发生变化")
        if self._state is DocumentState.GLOBAL_LAYOUT_RESTORED:
            errors.extend(self._validate_global_restoration())
            if self._canvas_crop is not None:
                errors.extend(self._validate_canvas_crop())
            current_primitives = tuple(self._macro_route_primitives())
            remaining_diagonals = sum(
                _diagonal_count(primitive.world_points)
                for primitive in current_primitives
                if primitive.path
                in {
                    path
                    for mutation in self._global_route_mutations
                    for path in mutation.member_paths
                }
            )
            errors = list(dict.fromkeys(errors))
            return ValidationResult(
                ok=not errors,
                errors=tuple(errors),
                warnings=tuple(warnings),
                checked_primitives=len(current_primitives),
                remaining_diagonal_segments=remaining_diagonals,
            )
        errors.extend(self._validate_repair_mutations())
        errors.extend(self._validate_device_symbol_mutations())
        errors.extend(self._validate_text_mutations())
        if self._layout_optimized:
            errors.extend(self._validate_target_line_widths())
            errors.extend(self._validate_text_deduplication())
            errors.extend(self._validate_color_normalization())

        current_primitives = {item.path: item for item in self._electrical_primitives()}
        current_paths = set(current_primitives)
        layout_paths = set(self._layout_endpoints)
        if current_paths != layout_paths:
            errors.append("电气线路图元的数量或树中位置发生变化")

        if self._chain_constraints is None:
            for path, (layout_start, layout_end) in self._layout_endpoints.items():
                primitive = current_primitives.get(path)
                if primitive is None or len(primitive.world_points) < 2:
                    continue
                if not _points_close(layout_start, primitive.world_points[0]):
                    errors.append(f"线路图元 {_path_text(path)} 的修正后起点发生变化")
                if not _points_close(layout_end, primitive.world_points[-1]):
                    errors.append(f"线路图元 {_path_text(path)} 的修正后终点发生变化")
        else:
            errors.extend(self._validate_chain_constraints(current_primitives))
        errors.extend(self._validate_semantic_attachments(current_primitives))
        if self._state in {
            DocumentState.STATION_OPTIMIZED,
            DocumentState.OPTIMIZED,
        }:
            errors.extend(self._validate_station_optimization_mutations(current_primitives))
            errors.extend(self._validate_station_port_constraints(current_primitives))
        if self._state is DocumentState.OPTIMIZED:
            errors.extend(self._validate_external_routing_mutations(current_primitives))
        errors.extend(self._validate_station_routes(current_primitives))
        current_clearance_pairs = self._station_clearance_pairs(
            list(current_primitives.values())
        )
        for path, station_object_id in sorted(
            current_clearance_pairs - self._layout_station_clearance_pairs
        ):
            errors.append(
                f"线路图元 {_path_text(path)} 新增穿入站房安全间距"
                f"（站房 {station_object_id}）"
            )

        rigid_station_paths = {
            constraint.path for constraint in self._station_route_constraints
        }
        remaining_diagonals = sum(
            _diagonal_count(primitive.world_points)
            for path, primitive in current_primitives.items()
            if path not in rigid_station_paths
        )
        if remaining_diagonals and self._state is DocumentState.OPTIMIZED:
            errors.append(f"仍有 {remaining_diagonals} 个斜向电气线路段")
        retained_station_diagonals = sum(
            _diagonal_count(constraint.source_points)
            for constraint in self._station_route_constraints
        )
        if retained_station_diagonals:
            warnings.append(
                f"站房刚性范围内有 {retained_station_diagonals} 个源图线段按原样保留，"
                "未计入站外正交性校验"
            )

        new_zero_length_segments = 0
        retained_source_zero_length_segments = 0
        retained_source_zero_paths: list[tuple[int, ...]] = []
        for path, primitive in current_primitives.items():
            source_zeros = Counter(self._layout_zero_length_segments.get(path, ()))
            current_zeros = Counter(_zero_length_segment_keys(primitive.world_points))
            new_zero_length_segments += sum((current_zeros - source_zeros).values())
            retained = sum((current_zeros & source_zeros).values())
            retained_source_zero_length_segments += retained
            if retained:
                retained_source_zero_paths.append(path)
        if self._chain_constraints is not None and new_zero_length_segments:
            errors.append(f"优化新增了 {new_zero_length_segments} 个零长度线路段")
        if retained_source_zero_length_segments:
            retained_paths = ", ".join(
                _path_text(path) for path in sorted(retained_source_zero_paths)
            )
            warnings.append(
                f"源图原有 {retained_source_zero_length_segments} 个零长度线路段按原样保留"
                f"（图元：{retained_paths}）"
            )

        if self._canvas_crop is not None:
            errors.extend(self._validate_canvas_crop())

        skipped = self._unsupported_primitive_count()
        if skipped:
            warnings.append(
                f"电气线路层中有 {skipped} 个非 line/polyline 图元，按安全规则保持原样"
            )

        errors = list(dict.fromkeys(errors))
        return ValidationResult(
            ok=not errors,
            errors=tuple(errors),
            warnings=tuple(warnings),
            checked_primitives=len(current_primitives),
            remaining_diagonal_segments=remaining_diagonals,
        )

    def _validate_global_restoration(self) -> list[str]:
        source = self._global_restoration_source
        if source is None or self._macro_layout_session is None:
            return ["全局恢复状态缺少不可变源快照或宏节点会话"]
        errors: list[str] = []
        current = {item.path: item for item in self._macro_route_primitives()}
        if set(current) != set(self._global_route_source_geometry):
            errors.append("恢复后电气线路图元的数量或 DOM 路径发生变化")

        mutation_by_key = {item.node_key: item for item in self._global_node_mutations}
        walk_by_path = {item.path: item for item in self._walk()}
        for node in source.nodes:
            mutation = mutation_by_key.get(node.node_key)
            if mutation is None:
                errors.append(f"真实节点 {node.node_key} 缺少刚性平移记录")
                continue
            for sample in node.rigid_samples:
                item = walk_by_path.get(sample.path)
                if item is None:
                    errors.append(
                        f"真实节点 {node.node_key} 的成员 {_path_text(sample.path)} 已丢失"
                    )
                    continue
                actual = tuple(
                    item.matrix.apply(point)
                    for point in _visible_primitive_points(item.element)
                )
                expected = tuple(
                    Point(x + mutation.dx, y + mutation.dy)
                    for x, y in sample.points
                )
                if not _point_routes_equal(actual, expected):
                    errors.append(f"真实节点 {node.node_key} 的成员没有保持同一刚性平移")

        if self.format_kind == "single_line":
            parsed_nodes = {
                item.node_key: item
                for item in parse_single_line_document(self.root).nodes
            }
            source_node_keys = {item.node_key for item in source.nodes}
            for mutation in self._global_node_mutations:
                if mutation.node_key in source_node_keys:
                    continue
                node = parsed_nodes.get(mutation.node_key)
                if node is None or not _world_box_close(
                    node.bounds,
                    mutation.target_bounds,
                ):
                    errors.append(
                        f"二度连接节点 {mutation.node_key} 没有跟随最终线路移动"
                    )

        station_frames = {item.key: item for item in self._station_frames()}
        for node in source.nodes:
            if node.kind is not MacroNodeKind.STATION:
                continue
            frame = station_frames.get(node.node_key)
            if frame is None or not _world_box_close(frame.room_bounds, node.target_bounds):
                errors.append(f"站房 {node.node_key} 的最终边界没有落到宏节点目标位置")

        chain_by_key = {item.chain_key: item for item in source.chains}
        covered_route_paths: set[tuple[int, ...]] = set()
        for mutation in self._global_route_mutations:
            chain = chain_by_key.get(mutation.chain_key)
            if chain is None:
                errors.append(f"最终路线 {mutation.chain_key} 缺少源线路链记录")
                continue
            for member in chain.members:
                primitive = current.get(member.path)
                if primitive is None or len(primitive.world_points) < 2:
                    errors.append(f"最终路线 {mutation.chain_key} 缺少原线路图元")
                    continue
                covered_route_paths.add(member.path)

        expected_route_paths = {
            member.path for chain in source.chains for member in chain.members
        }
        if covered_route_paths != expected_route_paths:
            errors.append("最终路线没有完整覆盖会话登记的站外线路图元")
        if any(
            Counter(_zero_length_segment_keys(primitive.world_points))
            - Counter(self._source_zero_length_segments.get(path, ()))
            for path, primitive in current.items()
        ):
            errors.append("最终恢复新增了零长度线路段")
        if self._global_route_geometry_issues(
            source,
            GlobalRestorationPlan(
                self._global_node_mutations,
                self._global_route_writes,
                self._global_route_mutations,
                (),
                (),
                (),
            ),
        ):
            errors.append("最终站外路线存在错误连接、断线或斜向线段")
        return errors

    def _validate_repair_mutations(self) -> list[str]:
        errors: list[str] = []
        current_primitives = {item.path: item for item in self._electrical_primitives()}
        source_paths = set(self._source_endpoints)
        mutation_by_endpoint = {
            (mutation.endpoint.key.path, mutation.endpoint.key.side): mutation
            for mutation in self._repair_mutations
        }
        route_mutation_paths = {
            mutation.endpoint.key.path
            for mutation in self._repair_mutations
            if mutation.route_points
        }
        station_mutation_by_path = {
            mutation.path: mutation for mutation in self._station_mutations
        }
        if len(mutation_by_endpoint) != len(self._repair_mutations):
            errors.append("修复清单包含重复线路端点")
        for key, mutation in mutation_by_endpoint.items():
            if key[0] not in source_paths:
                errors.append(f"修复清单包含未知线路 {_path_text(key[0])}")
                continue
            if not _points_close(
                Point(*mutation.new_point),
                Point(*mutation.target.point),
            ):
                errors.append(
                    f"线路图元 {_path_text(key[0])} 的修复目标锚点记录不一致"
                )
        if self._state is DocumentState.OPTIMIZED:
            for mutation in self._repair_mutations:
                primitive = current_primitives.get(mutation.endpoint.key.path)
                if primitive is None or len(primitive.world_points) < 2:
                    errors.append(
                        f"修复清单线路 {_path_text(mutation.endpoint.key.path)} 已丢失"
                    )
                    continue
                index = 0 if mutation.endpoint.key.side is EndpointSide.START else -1
                if not _points_close(
                    primitive.world_points[index],
                    Point(*mutation.new_point),
                ):
                    errors.append(
                        f"线路图元 {_path_text(mutation.endpoint.key.path)} 的修复端点脱离布局锚点"
                    )
                    continue
                expected_direction = (
                    mutation.target.outward_direction
                    or mutation.endpoint.outward_direction
                )
                if expected_direction is not None:
                    actual_direction = _endpoint_outward_direction(
                        primitive.world_points,
                        mutation.endpoint.key.side,
                    )
                    if actual_direction != expected_direction:
                        errors.append(
                            f"线路图元 {_path_text(mutation.endpoint.key.path)} 的修复端点出线方向发生变化"
                        )
            return errors

        for path, (source_start, source_end) in self._source_endpoints.items():
            primitive = current_primitives.get(path)
            if primitive is None or len(primitive.world_points) < 2:
                continue
            for side, index, source_point in (
                (EndpointSide.START, 0, source_start),
                (EndpointSide.END, -1, source_end),
            ):
                mutation = mutation_by_endpoint.get((path, side))
                expected = (
                    Point(*mutation.new_point)
                    if mutation is not None
                    else source_point
                )
                point_matches = (
                    _points_close_with_tolerance(
                        expected,
                        primitive.world_points[index],
                        ROUTE_JOIN_TOLERANCE,
                    )
                    if path in route_mutation_paths
                    else _points_close(expected, primitive.world_points[index])
                )
                if not point_matches:
                    label = "起点" if side is EndpointSide.START else "终点"
                    errors.append(
                        f"线路图元 {_path_text(path)} 的{label}存在未授权端点变化"
                    )
                if mutation is not None:
                    if mutation.route_points:
                        route_points = tuple(
                            Point(x, y) for x, y in mutation.route_points
                        )
                        station_mutation = station_mutation_by_path.get(path)
                        if (
                            self._state is DocumentState.STATION_OPTIMIZED
                            and station_mutation is not None
                        ):
                            # A registered station reroute supersedes the
                            # preflight geometry, but must start from that
                            # exact repair. Keep endpoint/direction checks
                            # below and the station/port validation in validate().
                            if not _routes_close_with_tolerance(
                                station_mutation.old_points,
                                route_points,
                                ROUTE_JOIN_TOLERANCE,
                            ):
                                errors.append(
                                    f"线路图元 {_path_text(path)} 的站内优化未承接正交修复路径"
                                )
                                continue
                            route_points = station_mutation.new_points
                        if not _routes_close_with_tolerance(
                            primitive.world_points,
                            route_points,
                            ROUTE_JOIN_TOLERANCE,
                        ):
                            errors.append(
                                f"线路图元 {_path_text(path)} 的正交修复路径未保持"
                            )
                            continue
                        if mutation.endpoint.key.side is EndpointSide.START:
                            actual = (
                                _signed_direction(route_points[0], route_points[1])
                                if len(route_points) >= 2
                                else None
                            )
                            expected = _opposite_signed_direction(
                                mutation.endpoint.outward_direction
                            )
                        else:
                            actual = (
                                _signed_direction(route_points[-2], route_points[-1])
                                if len(route_points) >= 2
                                else None
                            )
                            expected = mutation.endpoint.outward_direction
                        if expected is not None and actual != expected:
                            errors.append(
                                f"线路图元 {_path_text(path)} 的正交修复端点出线方向发生变化"
                            )
                        continue
                    adjacent = (
                        primitive.world_points[1]
                        if index == 0
                        else primitive.world_points[-2]
                    )
                    if not _same_forward_ray(
                        adjacent,
                        Point(*mutation.old_point),
                        Point(*mutation.new_point),
                    ):
                        errors.append(
                            f"线路图元 {_path_text(path)} 的修复端点出线方向发生变化"
                        )
        return errors

    def _validate_target_line_widths(self) -> list[str]:
        errors: list[str] = []
        if self._layout_stroke_width is None:
            return ["优化结果缺少视觉线宽补偿记录"]
        if self._canvas_crop is None:
            return ["优化结果缺少自动裁切记录，无法校验视觉线宽"]
        expected = self._target_layout_stroke_width(
            self._canvas_crop.canvas_bounds
        )
        if not _numbers_close(self._layout_stroke_width, expected):
            errors.append("视觉线宽补偿记录与最终画布不一致")
        target_text = format_number(self._layout_stroke_width)
        walk_items = {item.path: item for item in self._walk()}
        for path in sorted(self._source_layout_stroke_paths):
            item = walk_items.get(path)
            if item is None:
                errors.append(f"线宽校验找不到业务轮廓 {_path_text(path)}")
                continue
            width = _inherited_presentation_number(
                item.element,
                "stroke-width",
                self._layout_stroke_width,
            )
            if not _numbers_close(width, self._layout_stroke_width):
                errors.append(
                    f"业务轮廓 {_path_text(path)} 的最终线宽不是 {target_text}"
                )
        return errors

    def _validate_text_deduplication(self) -> list[str]:
        result = self._text_deduplication_result
        if result is None:
            return ["优化结果缺少重复文字清理记录"]
        errors: list[str] = []
        expected_suppressed = len(self._source_duplicate_text_paths)
        if result.inspected_labels != len(self._source_text_labels):
            errors.append("重复文字清理的标签检查数量与来源不一致")
        if result.duplicate_groups != len(self._source_duplicate_text_groups):
            errors.append("重复文字清理的重复组数量与来源不一致")
        if result.suppressed_elements != expected_suppressed:
            errors.append("重复文字清理的抑制数量与来源不一致")

        walk_items = {item.path: item for item in self._walk()}
        for path in sorted(self._source_duplicate_text_paths):
            item = walk_items.get(path)
            if item is None:
                errors.append(f"重复文字校验找不到文字 {_path_text(path)}")
                continue
            opacity = _inherited_presentation_number(
                item.element,
                "fill-opacity",
                1.0,
            )
            if opacity > ORTHOGONAL_TOLERANCE:
                errors.append(f"重复文字 {_path_text(path)} 仍然可见")
        for path in sorted(self._source_duplicate_text_survivor_paths):
            item = walk_items.get(path)
            if item is None:
                errors.append(f"重复文字校验找不到保留文字 {_path_text(path)}")
                continue
            opacity = _inherited_presentation_number(
                item.element,
                "fill-opacity",
                1.0,
            )
            if opacity <= ORTHOGONAL_TOLERANCE:
                errors.append(f"重复文字组保留项 {_path_text(path)} 不可见")
        return errors

    def _validate_color_normalization(self) -> list[str]:
        errors: list[str] = []
        if self._color_normalization_result is None:
            return ["优化结果缺少颜色统一记录"]

        backgrounds = _background_rectangles(self.root)
        if not backgrounds:
            errors.append("优化结果缺少白色画布背景")
        for background in backgrounds:
            if _effective_presentation_value(background, "fill") != "#ffffff":
                errors.append("画布背景填充不是 #FFFFFF")
                break
            if _effective_presentation_value(background, "stroke") != "none":
                errors.append("画布背景仍有描边")
                break

        primitives = {
            primitive.path: primitive for primitive in self._electrical_primitives()
        }
        for path in sorted(self._source_electrical_color_paths):
            primitive = primitives.get(path)
            if primitive is None:
                errors.append(f"颜色校验找不到电气线路 {_path_text(path)}")
                continue
            if _effective_presentation_value(primitive.element, "stroke") != "#ff0000":
                errors.append(f"线路图元 {_path_text(path)} 的最终颜色不是 #FF0000")

        walk_items = {item.path: item for item in self._walk()}
        for path in sorted(self._source_station_frame_paths):
            item = walk_items.get(path)
            if item is None:
                errors.append(f"颜色校验找不到站房外框 {_path_text(path)}")
                continue
            if _effective_presentation_value(item.element, "stroke") != "#ff0000":
                errors.append(f"站房外框 {_path_text(path)} 的最终颜色不是 #FF0000")
        for path in sorted(self._source_text_color_paths):
            item = walk_items.get(path)
            if item is None:
                errors.append(f"颜色校验找不到文字 {_path_text(path)}")
                continue
            if _effective_presentation_value(item.element, "fill") != "#000000":
                errors.append(f"文字 {_path_text(path)} 的最终填充不是 #000000")
            if _effective_presentation_value(item.element, "stroke") != "none":
                errors.append(f"文字 {_path_text(path)} 仍有描边")
        for path in sorted(self._source_device_black_fill_paths):
            item = walk_items.get(path)
            if item is None:
                errors.append(f"指定设备填充校验找不到图例 {_path_text(path)}")
                continue
            if _effective_presentation_value(item.element, "fill") != "none":
                errors.append(f"指定设备图例 {_path_text(path)} 仍有黑色填充")
        if (
            self._color_normalization_result.device_black_fills_removed
            != len(self._source_device_black_fill_paths)
        ):
            errors.append("指定设备黑色填充清理数量与来源不一致")
        return errors

    def _validate_device_symbol_mutations(self) -> list[str]:
        errors: list[str] = []
        walk_items = {item.path: item for item in self._walk()}
        symbols = _symbol_elements_by_id(self.root)
        current_profiles = {
            profile.path: profile for profile in self._device_symbol_profiles()
        }
        mutations = {mutation.path: mutation for mutation in self._symbol_mutations}

        unknown_mutation_paths = set(mutations) - set(self._source_device_use_paths)
        for path in sorted(unknown_mutation_paths):
            errors.append(f"图例修改记录包含未知设备路径 {_path_text(path)}")

        for path in sorted(self._source_device_use_paths):
            item = walk_items.get(path)
            if item is None or local_name(item.element.tag) != "use":
                errors.append(f"设备图例路径 {_path_text(path)} 已丢失")
                continue
            current_attributes = tuple(sorted(item.element.attrib.items()))
            mutation = mutations.get(path)
            if mutation is None:
                if current_attributes != self._source_device_use_attributes[path]:
                    object_id = self._source_device_profiles_by_path[path].owner_object_id
                    errors.append(f"未授权修改了设备 {object_id} 的图例实例属性")
                continue

            if current_attributes != mutation.final_attributes:
                errors.append(f"设备 {mutation.object_id} 的图例对齐属性偏离优化记录")
            profile = current_profiles.get(path)
            if profile is None:
                errors.append(f"设备 {mutation.object_id} 的标准图例引用无法解析")
                continue
            if profile.symbol_id != mutation.new_symbol_id:
                errors.append(f"设备 {mutation.object_id} 的标准图例引用发生变化")
            if profile.group_key != mutation.group_key:
                errors.append(f"设备 {mutation.object_id} 的状态、电压或端子语义发生变化")
            terminals = self._profile_terminal_world_points(
                profile,
                walk_items,
                symbols,
            )
            expected_terminals = self._expected_device_terminals(path)
            if not _indexed_points_close(expected_terminals, terminals):
                errors.append(f"设备 {mutation.object_id} 的端子世界坐标发生变化")
        return errors

    def _validate_chain_constraints(
        self,
        current_primitives: dict[tuple[int, ...], _Primitive],
    ) -> list[str]:
        errors: list[str] = []
        covered_paths: set[tuple[int, ...]] = set()
        rigid_source_routes = {
            constraint.path: constraint.source_points
            for constraint in self._station_route_constraints
        }
        repaired_paths = {
            mutation.endpoint.key.path for mutation in self._repair_mutations
        }
        for index, constraint in enumerate(self._chain_constraints or ()):
            repaired_chain = any(
                member.path in repaired_paths
                for member in constraint.members
            )
            if len(constraint.members) == 1:
                member = constraint.members[0]
                primitive = current_primitives.get(member.path)
                rigid_source = rigid_source_routes.get(member.path)
                if (
                    primitive is not None
                    and rigid_source is not None
                    and _routes_close(rigid_source, primitive.world_points)
                ):
                    covered_paths.add(member.path)
                    continue
            combined: list[Point] = []
            for member in constraint.members:
                primitive = current_primitives.get(member.path)
                if primitive is None or len(primitive.world_points) < 2:
                    errors.append(f"逻辑线路链 {index + 1} 缺少原线路图元")
                    continue
                covered_paths.add(member.path)
                points = list(primitive.world_points)
                if member.reversed:
                    points.reverse()
                if combined and not _points_close(combined[-1], points[0]):
                    errors.append(f"逻辑线路链 {index + 1} 内部不连续")
                if combined:
                    combined.extend(points[1:])
                else:
                    combined.extend(points)

            if len(combined) < 2:
                continue
            if not _anchors_appear_in_order(combined, constraint.anchors):
                errors.append(f"逻辑线路链 {index + 1} 的拓扑锚点发生变化")
            if not repaired_chain and (
                constraint.start_direction is not None
                and _signed_direction(combined[0], combined[1])
                != constraint.start_direction
            ):
                errors.append(f"逻辑线路链 {index + 1} 的起点出线方向发生变化")
            if not repaired_chain and (
                constraint.end_direction is not None
                and _signed_direction(combined[-1], combined[-2])
                != constraint.end_direction
            ):
                errors.append(f"逻辑线路链 {index + 1} 的终点出线方向发生变化")

        if covered_paths != set(current_primitives):
            errors.append("逻辑线路链没有完整覆盖全部原线路图元")
        return errors

    def _validate_semantic_attachments(
        self,
        current_primitives: dict[tuple[int, ...], _Primitive],
    ) -> list[str]:
        errors: list[str] = []
        for attachment in self._semantic_attachments:
            primitive = current_primitives.get(attachment.path)
            if primitive is None or len(primitive.world_points) < 2:
                continue
            if attachment.position == "start":
                attached = _points_close(
                    attachment.point,
                    primitive.world_points[0],
                )
            elif attachment.position == "end":
                attached = _points_close(
                    attachment.point,
                    primitive.world_points[-1],
                )
            else:
                attached = (
                    _distance_along_route(
                        attachment.point,
                        primitive.world_points,
                    )
                    is not None
                )
            if not attached:
                errors.append(
                    "Junction 语义锚点 "
                    f"{attachment.anchor_object_id or '(无ObjectID)'} "
                    f"与线路图元 {_path_text(attachment.path)} 脱离"
                )
        return errors

    def _validate_station_routes(
        self,
        current_primitives: dict[tuple[int, ...], _Primitive],
    ) -> list[str]:
        errors: list[str] = []
        external_paths = {
            mutation.path for mutation in self._external_mutations
        }
        for constraint in self._station_route_constraints:
            primitive = current_primitives.get(constraint.path)
            if primitive is None:
                continue
            if (
                self._state is DocumentState.OPTIMIZED
                and constraint.path in external_paths
            ):
                # The immutable station prefix/stub is checked separately by
                # ``_validate_station_port_constraints``; only the exterior
                # continuation is allowed to change in this stage.
                continue
            if not _routes_close(
                constraint.source_points,
                primitive.world_points,
            ):
                station_text = ",".join(constraint.station_object_ids)
                errors.append(
                    f"站房刚性线路 {_path_text(constraint.path)} 的几何发生变化"
                    f"（站房 {station_text}）"
                )
        return errors

    def statistics(self) -> dict[str, int]:
        primitives = list(
            self._macro_route_primitives()
            if self.format_kind == "single_line"
            else self._electrical_primitives()
        )
        return {
            "electrical_primitives": len(primitives),
            "segments": sum(max(len(item.world_points) - 1, 0) for item in primitives),
            "diagonal_segments": sum(_diagonal_count(item.world_points) for item in primitives),
            "unsupported_primitives": self._unsupported_primitive_count(),
        }

    def crop_canvas(
        self,
        padding_ratio: float = CANVAS_CROP_PADDING_RATIO,
    ) -> CanvasCropResult:
        """Crop only the root viewport around visible business-layer geometry."""

        if not math.isfinite(padding_ratio) or padding_ratio < 0.0:
            raise ValueError("画布裕度比例必须是有限的非负数")
        content_bounds = _visible_business_bounds(self.root)
        if (
            content_bounds is None
            or content_bounds.width <= ORTHOGONAL_TOLERANCE
            or content_bounds.height <= ORTHOGONAL_TOLERANCE
        ):
            raise ValueError("SVG 中没有可见的二维业务内容，无法自动裁切画布")

        padding_x = content_bounds.width * padding_ratio
        padding_y = content_bounds.height * padding_ratio
        canvas_bounds = BBox(
            content_bounds.min_x - padding_x,
            content_bounds.min_y - padding_y,
            content_bounds.max_x + padding_x,
            content_bounds.max_y + padding_y,
        )
        self.root.set("viewBox", _format_bbox(canvas_bounds))
        self.root.set("width", format_number(canvas_bounds.width))
        self.root.set("height", format_number(canvas_bounds.height))
        self._fit_background_layer(canvas_bounds)
        result = CanvasCropResult(content_bounds, canvas_bounds, padding_ratio)
        self._canvas_crop = result
        return result

    def _fit_background_layer(self, canvas_bounds: BBox) -> None:
        for element in _background_rectangles(self.root):
            element.set("x", format_number(canvas_bounds.min_x))
            element.set("y", format_number(canvas_bounds.min_y))
            element.set("width", format_number(canvas_bounds.width))
            element.set("height", format_number(canvas_bounds.height))

    def _validate_canvas_crop(self) -> list[str]:
        crop = self._canvas_crop
        if crop is None:
            return []

        errors: list[str] = []
        root_values = parse_numbers(self.root.get("viewBox"))
        if len(root_values) != 4 or not all(math.isfinite(value) for value in root_values):
            return ["自动裁切后的根 viewBox 无效"]
        actual_canvas = BBox(
            root_values[0],
            root_values[1],
            root_values[0] + root_values[2],
            root_values[1] + root_values[3],
        )
        if not _boxes_close(actual_canvas, crop.canvas_bounds):
            errors.append("根 viewBox 与自动裁切结果不一致")
        if not _numbers_close(parse_number(self.root.get("width")), crop.canvas_bounds.width):
            errors.append("根 width 与自动裁切结果不一致")
        if not _numbers_close(parse_number(self.root.get("height")), crop.canvas_bounds.height):
            errors.append("根 height 与自动裁切结果不一致")

        current_content = _visible_business_bounds(self.root)
        if current_content is None:
            errors.append("自动裁切后找不到可见业务内容")
            return errors
        if not actual_canvas.contains(current_content):
            errors.append("自动裁切后的画布截断了可见业务内容")
        expected_canvas = _padded_bounds(current_content, crop.padding_ratio)
        if not _boxes_close(actual_canvas, expected_canvas):
            errors.append(
                "自动裁切后的画布不满足四周 "
                f"{format_number(crop.padding_ratio)} 比例裕度"
            )
        for background in _background_rectangles(self.root):
            x = parse_number(background.get("x"))
            y = parse_number(background.get("y"))
            background_bounds = BBox(
                x,
                y,
                x + parse_number(background.get("width")),
                y + parse_number(background.get("height")),
            )
            if not _boxes_close(background_bounds, actual_canvas):
                errors.append("背景矩形与自动裁切后的实际画布不一致")
                break
        return errors

    def layer_ids(self) -> list[str]:
        return [
            element.get("id")
            for element in self.root.iter()
            if local_name(element.tag) == "g"
            and element.get("id")
            and element.get("id", "").endswith("_Layer")
        ]

    def describe(self, svg_id: str) -> dict[str, object]:
        element = next(
            (item for item in self.root.iter() if item.get("id") == svg_id),
            None,
        )
        if element is None:
            return {"SVG ID": svg_id, "状态": "当前文档中未找到"}

        owner = element
        while owner is not None and not owner.get("id"):
            owner = owner.getparent()

        metadata: list[dict[str, str]] = []
        for child in element.iter():
            name = local_name(child.tag)
            if name in {"PSR_Ref", "GLink_Ref", "Layer_Ref"}:
                metadata.append({"类型": name, **dict(child.attrib)})

        result: dict[str, object] = {
            "SVG ID": svg_id,
            "元素类型": local_name(element.tag),
            "所属对象": owner.get("id") if owner is not None else "",
        }
        protected_attributes = {
            local_name(key): value
            for key, value in element.attrib.items()
            if local_name(key) not in COORDINATE_ATTRIBUTES
        }
        if protected_attributes:
            result["属性"] = protected_attributes
        if metadata:
            result["元数据引用"] = metadata
        return result

    def line_world_points(self, svg_id: str) -> list[Point]:
        for primitive in self._electrical_primitives():
            if primitive.element.get("id") == svg_id:
                return list(primitive.world_points)
        raise KeyError(svg_id)

    def to_bytes(self) -> bytes:
        return etree.tostring(
            self.tree,
            encoding="UTF-8",
            xml_declaration=True,
            pretty_print=False,
        )

    def to_svg_text(self) -> str:
        return self.to_bytes().decode("utf-8")

    def write(self, path: str | Path) -> None:
        if self._state is DocumentState.MACRO_LAYOUT_READY:
            raise ValueError("宏节点预览不能作为最终 SVG 导出")
        target = Path(path).expanduser().resolve()
        if target == self.source_path:
            raise ValueError("不能覆盖源 SVG，请选择新的输出文件名")
        if target.suffix.lower() != ".svg":
            raise ValueError("输出文件必须使用 .svg 扩展名")
        validation = self.validate()
        if not validation.ok:
            raise ValueError(validation.summary)
        target.write_bytes(self.to_bytes())

    def _assert_safe_document(self) -> None:
        for element in self.root.iter():
            if local_name(element.tag).lower() == "script":
                raise ValueError("SVG 中不允许包含 script")
            for attribute, value in element.attrib.items():
                attribute_name = local_name(attribute).lower()
                stripped = value.strip()
                if attribute_name.startswith("on"):
                    raise ValueError(f"SVG 中不允许事件属性：{attribute_name}")
                if attribute_name in {"href", "src"} and REMOTE_URL_RE.search(stripped):
                    raise ValueError("SVG 中不允许远程或 file URL")
                for url in STYLE_URL_RE.findall(stripped):
                    if not url.startswith("#") and not url.lower().startswith("data:"):
                        raise ValueError("SVG 样式中不允许外部 URL")

    def _walk(self) -> Iterator[_WalkItem]:
        def visit(
            element: etree._Element,
            path: tuple[int, ...],
            parent_matrix: Matrix,
            parent_in_line_layer: bool,
        ) -> Iterator[_WalkItem]:
            matrix = parent_matrix @ parse_transform(element.get("transform"))
            in_line_layer = parent_in_line_layer or (
                local_name(element.tag) == "g" and element.get("id") in LINE_LAYER_IDS
            )
            yield _WalkItem(path, element, matrix, in_line_layer)
            logical_index = 0
            for child in element:
                if _is_generated_canvas_background(child):
                    continue
                yield from visit(
                    child,
                    path + (logical_index,),
                    matrix,
                    in_line_layer,
                )
                logical_index += 1

        yield from visit(self.root, (), Matrix(), False)

    def _text_labels(
        self,
    ) -> tuple[tuple[_TextLabel, ...], tuple[str, ...], int]:
        walk_items = tuple(self._walk())
        items_by_element = {item.element: item for item in walk_items}
        labels: list[_TextLabel] = []
        warnings: list[str] = []
        skipped = 0

        for layer_item in walk_items:
            layer = layer_item.element
            if (
                local_name(layer.tag) != "g"
                or layer.get("id") != TEXT_LAYER_ID
            ):
                continue
            for child_index, child in enumerate(layer):
                child_path = layer_item.path + (child_index,)
                members: list[_TextMember] = []
                unsupported_reason = ""
                for element in child.iter():
                    if not isinstance(element.tag, str) or local_name(element.tag) != "text":
                        continue
                    if _element_or_ancestor_is_hidden(element, layer):
                        continue
                    text = "".join(element.itertext()).strip()
                    if not text:
                        continue
                    if any(
                        isinstance(descendant.tag, str)
                        and local_name(descendant.tag) == "tspan"
                        for descendant in element.iterdescendants()
                    ):
                        unsupported_reason = "包含 tspan"
                        break
                    x_text = (element.get("x") or "").strip()
                    y_text = (element.get("y") or "").strip()
                    if (
                        NUMBER_RE.fullmatch(x_text) is None
                        or NUMBER_RE.fullmatch(y_text) is None
                    ):
                        unsupported_reason = "x/y 不是单一数值"
                        break
                    x = float(x_text)
                    y = float(y_text)
                    if not math.isfinite(x) or not math.isfinite(y):
                        unsupported_reason = "x/y 不是有限数值"
                        break
                    item = items_by_element.get(element)
                    if item is None:
                        unsupported_reason = "无法定位 XML 路径"
                        break
                    try:
                        item.matrix.inverse()
                    except ValueError:
                        unsupported_reason = "祖先 transform 不可逆"
                        break
                    font_size = max(
                        _inherited_presentation_number(element, "font-size", 12.0),
                        0.01,
                    )
                    bounds = BBox.from_points(
                        item.matrix.apply(point)
                        for point in _text_geometry_points(element)
                    )
                    if bounds is None:
                        unsupported_reason = "无法计算文字包围盒"
                        break
                    members.append(
                        _TextMember(
                            path=item.path,
                            element=element,
                            matrix=item.matrix,
                            original_x=x,
                            original_y=y,
                            font_size=font_size,
                            bounds=bounds,
                        )
                    )

                if unsupported_reason:
                    skipped += 1
                    label_name = child.get("id") or _path_text(child_path)
                    warnings.append(
                        f"文字标签 {label_name}：{unsupported_reason}，已保持原样"
                    )
                    continue
                if not members:
                    continue
                bounds = _union_bboxes(member.bounds for member in members)
                if bounds is None:
                    continue
                reference_height = max(
                    _matrix_vector_length(
                        member.matrix,
                        Point(0.0, member.font_size * 1.25),
                    )
                    for member in members
                )
                if reference_height <= ORTHOGONAL_TOLERANCE:
                    skipped += 1
                    label_name = child.get("id") or _path_text(child_path)
                    warnings.append(
                        f"文字标签 {label_name}：参考文字高度无效，已保持原样"
                    )
                    continue
                labels.append(
                    _TextLabel(
                        key=child_path,
                        members=tuple(members),
                        original_bounds=bounds,
                        reference_height=reference_height,
                        representative_font_size=max(
                            member.font_size for member in members
                        ),
                        document_order=len(labels),
                    )
                )

        return tuple(labels), tuple(warnings), skipped

    def _text_pair_areas(
        self,
        labels: Iterable[_TextLabel],
        offsets: dict[tuple[int, ...], Point],
    ) -> dict[tuple[tuple[int, ...], tuple[int, ...]], float]:
        values = tuple(labels)
        boxes = {
            label.key: _translated_bbox(
                label.original_bounds,
                offsets.get(label.key, Point(0.0, 0.0)),
            )
            for label in values
        }
        areas: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
        for index, first in enumerate(values):
            for second in values[index + 1 :]:
                area = _bbox_overlap_area(boxes[first.key], boxes[second.key])
                if area > 0.0:
                    areas[(first.key, second.key)] = area
        return areas

    def _text_overlap_metrics(
        self,
        labels: Iterable[_TextLabel],
        offsets: dict[tuple[int, ...], Point],
    ) -> _TextOverlapMetrics:
        areas = self._text_pair_areas(labels, offsets)
        return _TextOverlapMetrics(frozenset(areas), sum(areas.values()))

    def _avoid_text_overlaps(self) -> TextAvoidanceResult:
        source_labels = self._source_text_labels
        current_labels, current_warnings, current_skipped = self._text_labels()
        source_keys = tuple(label.key for label in source_labels)
        current_keys = tuple(label.key for label in current_labels)
        if current_keys != source_keys:
            raise ValueError("文字避让前的标签单元结构与源图不一致")
        if current_skipped != self._source_skipped_text_labels:
            raise ValueError("文字避让前的跳过标签集合与源图不一致")

        labels_by_key = {label.key: label for label in source_labels}
        geometry_by_key = {label.key: label for label in current_labels}
        current_members = {
            member.path: member
            for label in current_labels
            for member in label.members
        }
        order = {label.key: label.document_order for label in source_labels}
        pair_areas = self._text_pair_areas(current_labels, {})
        allowed_pairs = frozenset(pair_areas)
        offsets = {label.key: Point(0.0, 0.0) for label in source_labels}
        current_boxes = {
            label.key: label.original_bounds for label in current_labels
        }

        adjacency: dict[tuple[int, ...], set[tuple[int, ...]]] = defaultdict(set)
        for first, second in allowed_pairs:
            adjacency[first].add(second)
            adjacency[second].add(first)
        components: list[set[tuple[int, ...]]] = []
        unseen = set(adjacency)
        while unseen:
            start = min(unseen, key=order.__getitem__)
            component: set[tuple[int, ...]] = set()
            pending = [start]
            while pending:
                key = pending.pop()
                if key in component:
                    continue
                component.add(key)
                pending.extend(adjacency[key] - component)
            unseen -= component
            components.append(component)

        anchors = {
            max(
                component,
                key=lambda key: (
                    labels_by_key[key].representative_font_size,
                    -labels_by_key[key].document_order,
                ),
            )
            for component in components
        }
        movable = sorted(
            (key for key in adjacency if key not in anchors),
            key=lambda key: (
                -len(adjacency[key]),
                -(
                    labels_by_key[key].original_bounds.width
                    * labels_by_key[key].original_bounds.height
                ),
                labels_by_key[key].document_order,
            ),
        )
        diagonal = math.sqrt(0.5)
        directions = (
            Point(0.0, -1.0),
            Point(0.0, 1.0),
            Point(1.0, 0.0),
            Point(-1.0, 0.0),
            Point(diagonal, -diagonal),
            Point(-diagonal, -diagonal),
            Point(diagonal, diagonal),
            Point(-diagonal, diagonal),
        )

        for _ in range(TEXT_AVOIDANCE_MAX_PASSES):
            pass_improved = False
            for key in movable:
                label = labels_by_key[key]
                old_interactions = {
                    pair: area
                    for pair, area in pair_areas.items()
                    if key in pair
                }
                current_count = len(pair_areas)
                current_area = sum(pair_areas.values())
                base_count = current_count - len(old_interactions)
                base_area = current_area - sum(old_interactions.values())
                candidates = [
                    Point(
                        direction.x * radius * label.reference_height,
                        direction.y * radius * label.reference_height,
                    )
                    for radius in TEXT_AVOIDANCE_RADII
                    for direction in directions
                ]
                candidates.append(Point(0.0, 0.0))
                best: tuple[
                    tuple[int, float, float, int],
                    Point,
                    BBox,
                    dict[tuple[tuple[int, ...], tuple[int, ...]], float],
                ] | None = None

                for candidate_index, candidate in enumerate(candidates):
                    candidate_box = _translated_bbox(
                        geometry_by_key[key].original_bounds,
                        candidate,
                    )
                    interactions: dict[
                        tuple[tuple[int, ...], tuple[int, ...]], float
                    ] = {}
                    valid = True
                    for other_key, other_box in current_boxes.items():
                        if other_key == key:
                            continue
                        area = _bbox_overlap_area(candidate_box, other_box)
                        if area <= 0.0:
                            continue
                        pair = (
                            (key, other_key)
                            if order[key] < order[other_key]
                            else (other_key, key)
                        )
                        if pair not in allowed_pairs:
                            valid = False
                            break
                        interactions[pair] = area
                    if not valid:
                        continue
                    candidate_count = base_count + len(interactions)
                    candidate_area = base_area + sum(interactions.values())
                    improves = candidate_count < current_count or (
                        candidate_count == current_count
                        and candidate_area
                        < current_area - ORTHOGONAL_TOLERANCE
                    )
                    if not improves:
                        continue
                    distance = math.hypot(candidate.x, candidate.y)
                    score = (
                        candidate_count,
                        candidate_area,
                        distance,
                        candidate_index,
                    )
                    if best is None or score < best[0]:
                        best = (score, candidate, candidate_box, interactions)

                if best is None:
                    continue
                for pair in old_interactions:
                    pair_areas.pop(pair, None)
                pair_areas.update(best[3])
                offsets[key] = best[1]
                current_boxes[key] = best[2]
                pass_improved = True
            if not pass_improved:
                break

        mutations: list[_TextMutation] = []
        for label in source_labels:
            offset = offsets[label.key]
            if math.hypot(offset.x, offset.y) <= ORTHOGONAL_TOLERANCE:
                continue
            final_coordinates: list[tuple[tuple[int, ...], float, float]] = []
            for source_member in label.members:
                current_member = current_members[source_member.path]
                current_world = current_member.matrix.apply(
                    Point(current_member.original_x, current_member.original_y)
                )
                target_world = Point(
                    current_world.x + offset.x,
                    current_world.y + offset.y,
                )
                target_local = current_member.matrix.inverse().apply(target_world)
                final_x = target_local.x
                final_y = target_local.y
                current_member.element.set("x", format_number(final_x))
                current_member.element.set("y", format_number(final_y))
                final_coordinates.append(
                    (source_member.path, final_x, final_y)
                )
            mutations.append(
                _TextMutation(
                    key=label.key,
                    member_paths=tuple(member.path for member in label.members),
                    world_offset=offset,
                    reference_height=label.reference_height,
                    final_coordinates=tuple(final_coordinates),
                )
            )

        warnings = list(self._source_text_warnings)
        remaining = len(pair_areas)
        if remaining:
            warnings.append(
                f"文字避让仍有 {remaining} 对重叠受最大位移限制而保留"
            )
        if current_warnings != self._source_text_warnings:
            raise ValueError("文字避让前的标签警告集合与源图不一致")
        self._text_mutations = tuple(mutations)
        self._text_avoidance_warnings = tuple(warnings)
        initial = len(allowed_pairs)
        return TextAvoidanceResult(
            inspected_labels=len(source_labels),
            initial_overlaps=initial,
            moved_labels=len(mutations),
            resolved_overlaps=initial - remaining,
            remaining_overlaps=remaining,
            skipped_labels=self._source_skipped_text_labels,
            warnings=tuple(warnings),
        )

    def _validate_text_mutations(self, *, check_overlap: bool = True) -> list[str]:
        errors: list[str] = []
        current_labels, _, current_skipped = self._text_labels()
        current_by_key = {label.key: label for label in current_labels}
        current_members = {
            member.path: member
            for label in current_labels
            for member in label.members
        }
        source_keys = set(self._source_text_labels_by_key)
        if set(current_by_key) != source_keys:
            errors.append("文字标签单元的数量或树中位置发生变化")
        if current_skipped != self._source_skipped_text_labels:
            errors.append("保持原样的文字标签集合发生变化")

        mutations: dict[tuple[int, ...], _TextMutation] = {}
        for mutation in self._text_mutations:
            if mutation.key in mutations:
                errors.append(
                    f"文字标签 {_path_text(mutation.key)} 存在重复修改记录"
                )
            mutations[mutation.key] = mutation
        for key in sorted(set(mutations) - source_keys):
            errors.append(f"文字修改记录包含未知标签 {_path_text(key)}")

        for source_label in self._source_text_labels:
            mutation = mutations.get(source_label.key)
            expected_paths = tuple(member.path for member in source_label.members)
            expected_offset = Point(0.0, 0.0)
            final_coordinates = {
                member.path: (member.original_x, member.original_y)
                for member in source_label.members
            }
            if mutation is not None:
                expected_offset = mutation.world_offset
                if mutation.member_paths != expected_paths:
                    errors.append(
                        f"文字标签 {_path_text(source_label.key)} 的成员修改记录不完整"
                    )
                if not _numbers_close(
                    mutation.reference_height,
                    source_label.reference_height,
                ):
                    errors.append(
                        f"文字标签 {_path_text(source_label.key)} 的参考高度发生变化"
                    )
                distance = math.hypot(
                    mutation.world_offset.x,
                    mutation.world_offset.y,
                )
                maximum_radius = max(TEXT_AVOIDANCE_RADII)
                if (
                    distance
                    > source_label.reference_height * maximum_radius
                    + ORTHOGONAL_TOLERANCE
                ):
                    errors.append(
                        f"文字标签 {_path_text(source_label.key)} 的位移超过"
                        f"{format_number(maximum_radius)}倍文字高度"
                    )
                final_coordinates = {
                    path: (x, y)
                    for path, x, y in mutation.final_coordinates
                }
                if set(final_coordinates) != set(expected_paths):
                    errors.append(
                        f"文字标签 {_path_text(source_label.key)} 的最终坐标记录不完整"
                    )

            for source_member in source_label.members:
                current_member = current_members.get(source_member.path)
                if current_member is None:
                    errors.append(
                        f"文字路径 {_path_text(source_member.path)} 已丢失或不再受支持"
                    )
                    continue
                expected = final_coordinates.get(source_member.path)
                if expected is None:
                    continue
                if not _numbers_close(current_member.original_x, expected[0]) or not _numbers_close(
                    current_member.original_y,
                    expected[1],
                ):
                    errors.append(
                        f"文字路径 {_path_text(source_member.path)} 的 x/y 偏离修改记录"
                    )
                source_anchor = source_member.matrix.apply(
                    Point(source_member.original_x, source_member.original_y)
                )
                current_anchor = current_member.matrix.apply(
                    Point(current_member.original_x, current_member.original_y)
                )
                actual_offset = Point(
                    current_anchor.x - source_anchor.x,
                    current_anchor.y - source_anchor.y,
                )
                if not _points_close(actual_offset, expected_offset):
                    errors.append(
                        f"文字标签 {_path_text(source_label.key)} 的成员没有保持刚性平移"
                    )

        if check_overlap:
            final_metrics = self._text_overlap_metrics(current_labels, {})
            if len(final_metrics.pairs) > len(self._source_text_metrics.pairs):
                errors.append("文字避让后的重叠对数量增加")
            if final_metrics.total_area > self._source_text_metrics.total_area + ORTHOGONAL_TOLERANCE:
                errors.append("文字避让后的重叠总面积增加")
            new_pairs = final_metrics.pairs - self._source_text_metrics.pairs
            if new_pairs:
                errors.append(f"文字避让新增了 {len(new_pairs)} 对文字重叠")
        return errors

    def _validate_station_optimization_mutations(
        self,
        current_primitives: dict[tuple[int, ...], _Primitive],
    ) -> list[str]:
        errors: list[str] = []
        mutation_by_path = {
            mutation.path: mutation for mutation in self._station_mutations
        }
        paths = set(self._station_geometry_baseline)
        # After the later exterior-routing stage, non-station lines are
        # allowed to change.  The station mutation ledger remains the
        # authoritative set of paths that must match station geometry.
        if self._state is DocumentState.OPTIMIZED:
            paths = set(mutation_by_path)
        for path in sorted(paths):
            baseline = self._station_geometry_baseline[path]
            primitive = current_primitives.get(path)
            if primitive is None:
                continue
            mutation = mutation_by_path.get(path)
            expected = mutation.new_points if mutation is not None else baseline
            if not _routes_close(expected, primitive.world_points):
                errors.append(
                    f"站内优化线路 {_path_text(path)} 脱离已登记几何"
                )
            if mutation is not None and not _routes_close(mutation.old_points, baseline):
                errors.append(
                    f"站内优化线路 {_path_text(path)} 的原始几何记录不一致"
                )
            if mutation is not None:
                if _diagonal_count(primitive.world_points):
                    errors.append(
                        f"站内优化线路 {_path_text(path)} 仍包含斜向线段"
                    )
                if any(
                    _points_close(start, end)
                    for start, end in zip(
                        primitive.world_points,
                        primitive.world_points[1:],
                    )
                ):
                    errors.append(
                        f"站内优化线路 {_path_text(path)} 包含零长度线段"
                    )
        return errors

    def _validate_station_port_constraints(
        self,
        current_primitives: dict[tuple[int, ...], _Primitive],
    ) -> list[str]:
        errors: list[str] = []
        frames = {frame.station_id: frame for frame in self._station_frames()}
        for constraint in self._station_port_constraints:
            primitive = current_primitives.get(constraint.path)
            frame = frames.get(constraint.station_id)
            if primitive is None or frame is None:
                errors.append(
                    f"站房 {constraint.station_id} 的端口线路已丢失"
                )
                continue
            if not _point_on_route(constraint.port_point, primitive.world_points):
                errors.append(
                    f"站房 {constraint.station_id} 的底部端口与线路脱离"
                )
                continue
            if not _point_on_route(constraint.stub_end, primitive.world_points):
                errors.append(
                    f"站房 {constraint.station_id} 的出线短段末端与线路脱离"
                )
            if abs(constraint.port_point.y - frame.room_bounds[3]) > ORTHOGONAL_TOLERANCE:
                errors.append(
                    f"站房 {constraint.station_id} 的端口不在底边"
                )
            if constraint.stub_end.y <= constraint.port_point.y + ORTHOGONAL_TOLERANCE:
                errors.append(
                    f"站房 {constraint.station_id} 的出线短段没有向下"
                )
            has_downward_stub = any(
                abs(start.x - end.x) <= AXIS_ALIGNMENT_TOLERANCE
                and min(start.y, end.y)
                <= constraint.port_point.y + ORTHOGONAL_TOLERANCE
                and max(start.y, end.y)
                >= constraint.stub_end.y - ORTHOGONAL_TOLERANCE
                and abs(constraint.stub_end.x - constraint.port_point.x)
                <= AXIS_ALIGNMENT_TOLERANCE
                for start, end in zip(
                    primitive.world_points,
                    primitive.world_points[1:],
                )
            )
            if not has_downward_stub:
                errors.append(
                    f"站房 {constraint.station_id} 的出线短段不是竖直线"
                )
            sides = [
                side
                for start, end in zip(
                    primitive.world_points,
                    primitive.world_points[1:],
                )
                for side, _ in segment_box_crossings(
                    (start.x, start.y),
                    (end.x, end.y),
                    frame.room_bounds,
                )
            ]
            if sides and any(side != "bottom" for side in sides):
                errors.append(
                    f"站房 {constraint.station_id} 存在非底边出线"
                )
        return errors

    def _validate_external_routing_mutations(
        self,
        current_primitives: dict[tuple[int, ...], _Primitive],
    ) -> list[str]:
        errors: list[str] = []
        seen_paths: set[tuple[int, ...]] = set()
        for mutation in self._external_mutations:
            if mutation.path in seen_paths:
                errors.append(f"站外路由重复登记线路 {_path_text(mutation.path)}")
                continue
            seen_paths.add(mutation.path)
            primitive = current_primitives.get(mutation.path)
            if primitive is None:
                errors.append(f"站外路由线路 {_path_text(mutation.path)} 已丢失")
                continue
            if len(primitive.world_points) < 2:
                errors.append(f"站外线路 {_path_text(mutation.path)} 少于两个点")
                continue
            for span in mutation.protected_spans:
                if _find_subroute_index(primitive.world_points, span.points) is None:
                    errors.append(
                        f"站外线路 {_path_text(mutation.path)} 的"
                        f"{span.role.value}保护片段发生变化"
                    )
                if _diagonal_count(span.points):
                    errors.append(
                        f"站外线路 {_path_text(mutation.path)} 登记了斜向保护片段"
                    )
            current_zero_count = sum(
                _points_close(start, end)
                for start, end in zip(
                    primitive.world_points,
                    primitive.world_points[1:],
                )
            )
            old_zero_count = sum(
                _points_close(start, end)
                for start, end in zip(mutation.old_points, mutation.old_points[1:])
            )
            if current_zero_count > old_zero_count:
                errors.append(f"站外线路 {_path_text(mutation.path)} 新增零长度线段")

        # The existing station-clearance delta check catches a route that newly
        # enters a station.  Repeat the check here with the external ledger so
        # a later stage cannot silently clear that ledger and move the route.
        station_ports_by_path: dict[tuple[int, ...], set[str]] = defaultdict(set)
        for constraint in self._station_port_constraints:
            station_ports_by_path[constraint.path].add(constraint.station_id)
        if self._external_mutations:
            for mutation in self._external_mutations:
                primitive = current_primitives.get(mutation.path)
                if primitive is None:
                    continue
                for station in self._station_boxes():
                    if _route_intersects_bbox(primitive.world_points, station.bounds):
                        # A line may touch its own registered bottom port; the
                        # station port validator above verifies that touch is
                        # on the bottom edge and that the stub points down.
                        if (
                            (mutation.path, station.station_object_id)
                            not in self._layout_station_clearance_pairs
                            and station.station_object_id not in station_ports_by_path.get(mutation.path, set())
                        ):
                            errors.append(
                                f"站外线路 {_path_text(mutation.path)} 新增穿入站房 {station.station_object_id}"
                            )
        return errors

    def _electrical_primitives(self) -> Iterator[_Primitive]:
        for item in self._walk():
            name = local_name(item.element.tag)
            if not item.in_line_layer or name not in {"line", "polyline"}:
                continue
            local_points = _local_primitive_points(item.element)
            world_points = tuple(item.matrix.apply(point) for point in local_points)
            yield _Primitive(item.path, item.element, item.matrix, world_points)

    def _macro_route_primitives(self) -> Iterator[_Primitive]:
        """Yield only route primitives registered for the global workflow."""

        if self.format_kind != "single_line":
            yield from self._electrical_primitives()
            return
        parsed = parse_single_line_document(self.root)
        walk_by_path = {item.path: item for item in self._walk()}
        for edge in parsed.edges:
            if edge.room_id is not None:
                continue
            item = walk_by_path.get(edge.primitive_path)
            if item is None:
                raise ValueError(
                    "single_line 格式预检失败：主边几何的 DOM 路径已丢失"
                )
            local_points = tuple(Point(*point) for point in edge.points)
            world_points = tuple(item.matrix.apply(point) for point in local_points)
            yield _Primitive(item.path, item.element, item.matrix, world_points)

    def _reference_sets(
        self,
        element: etree._Element,
    ) -> tuple[frozenset[str], frozenset[str]]:
        return _owner_reference_ids(_nearest_group(element))

    def _endpoint_records(
        self,
        primitives: tuple[_Primitive, ...],
    ) -> tuple[EndpointRecord, ...]:
        records: list[EndpointRecord] = []
        for primitive in primitives:
            psr_ids, glink_ids = self._reference_sets(primitive.element)
            svg_id = primitive.element.get("id", "")
            values = primitive.world_points
            for side, index in (
                (EndpointSide.START, 0),
                (EndpointSide.END, -1),
            ):
                point = values[index] if values else Point(0.0, 0.0)
                adjacent = point
                supported = len(values) >= 2
                if supported:
                    ordered = values if index == 0 else tuple(reversed(values))
                    adjacent = next(
                        (
                            candidate
                            for candidate in ordered[1:]
                            if not _points_close(ordered[0], candidate)
                        ),
                        point,
                    )
                    supported = not _points_close(point, adjacent)
                outward_direction = (
                    _signed_direction(adjacent, point)
                    if supported
                    else None
                )
                records.append(
                    EndpointRecord(
                        key=EndpointKey(primitive.path, side),
                        svg_id=svg_id,
                        object_ids=psr_ids,
                        glink_refs=glink_ids,
                        point=(point.x, point.y),
                        adjacent=(adjacent.x, adjacent.y),
                        supported=supported,
                        outward_direction=outward_direction,
                    )
                )
        return tuple(sorted(records, key=lambda item: item.key))

    def _device_terminal_anchors(self) -> tuple[AnchorRecord, ...]:
        walk_items = {item.path: item for item in self._walk()}
        symbols = _symbol_elements_by_id(self.root)
        anchors: list[AnchorRecord] = []
        for profile in self._device_symbol_profiles():
            owner = _business_owner(profile.use)
            psr_ids, glink_ids = self._reference_sets(
                owner if owner is not None else profile.use
            )
            object_ids = psr_ids or frozenset({profile.owner_object_id})
            for index, point in self._profile_terminal_world_points(
                profile,
                walk_items,
                symbols,
            ):
                anchor_id = next(iter(sorted(object_ids)), profile.owner_object_id)
                anchors.append(
                    AnchorRecord(
                        key=f"terminal:{anchor_id}:{index}",
                        kind=AnchorKind.DEVICE_TERMINAL,
                        point=(point.x, point.y),
                        object_ids=object_ids,
                        glink_refs=glink_ids,
                        exclusive=True,
                        target_path=profile.path,
                    )
                )
        return tuple(anchors)

    def _junction_anchors(self) -> tuple[AnchorRecord, ...]:
        anchors: list[AnchorRecord] = []
        for item in self._walk():
            element = item.element
            if (
                local_name(element.tag) != "use"
                or not _inside_layer(element, "Junction_Layer")
            ):
                continue
            owner = _nearest_group(element)
            psr_ids, glink_ids = _owner_reference_ids(owner)
            if not psr_ids and not glink_ids:
                continue
            local_point = Point(
                parse_number(element.get("x")),
                parse_number(element.get("y")),
            )
            point = item.matrix.apply(local_point)
            anchor_id = next(iter(sorted(psr_ids)), element.get("id", "junction"))
            anchors.append(
                AnchorRecord(
                    key=f"junction:{anchor_id}:{point.x:.8f}:{point.y:.8f}",
                    kind=AnchorKind.JUNCTION,
                    point=(point.x, point.y),
                    object_ids=psr_ids,
                    glink_refs=glink_ids,
                    exclusive=False,
                )
            )
        return tuple(anchors)

    def _station_port_anchors(
        self,
        primitives: tuple[_Primitive, ...],
    ) -> tuple[AnchorRecord, ...]:
        anchors: list[AnchorRecord] = []
        station_boxes = self._station_boxes()
        for primitive in primitives:
            for station in station_boxes:
                for start, end in zip(
                    primitive.world_points,
                    primitive.world_points[1:],
                ):
                    if abs(start.x - end.x) > AXIS_ALIGNMENT_TOLERANCE:
                        continue
                    if not (
                        station.bounds.min_x - ORTHOGONAL_TOLERANCE
                        <= start.x
                        <= station.bounds.max_x + ORTHOGONAL_TOLERANCE
                    ):
                        continue
                    inside_y = min(start.y, end.y) < station.bounds.max_y - ORTHOGONAL_TOLERANCE
                    outside_y = max(start.y, end.y) > station.bounds.max_y + ORTHOGONAL_TOLERANCE
                    if not (inside_y and outside_y):
                        continue
                    point = Point(start.x, station.bounds.max_y)
                    anchors.append(
                        AnchorRecord(
                            key=f"station-port:{station.station_object_id}:{point.x:.8f}",
                            kind=AnchorKind.STATION_PORT,
                            point=(point.x, point.y),
                            object_ids=station.object_ids
                            or frozenset({station.station_object_id}),
                            glink_refs=station.glink_refs,
                            exclusive=True,
                            target_path=primitive.path,
                            station_id=station.station_object_id,
                            outward_direction="D",
                        )
                    )
        unique: dict[str, AnchorRecord] = {
            anchor.key: anchor for anchor in anchors
        }
        return tuple(unique[key] for key in sorted(unique))

    def _stable_network_node_anchors(
        self,
        primitives: tuple[_Primitive, ...],
    ) -> tuple[AnchorRecord, ...]:
        references = {
            primitive.path: _primitive_glink_references(primitive.element)
            for primitive in primitives
        }
        protected = _find_protected_contacts(list(primitives), references)
        incident_paths: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        incident_ids: dict[tuple[int, int], set[str]] = defaultdict(set)
        incident_refs: dict[tuple[int, int], set[str]] = defaultdict(set)
        for primitive in primitives:
            psr_ids, glink_ids = self._reference_sets(primitive.element)
            for point in (
                primitive.world_points[0],
                primitive.world_points[-1],
            ) if len(primitive.world_points) >= 2 else ():
                key = _point_key(point)
                incident_paths[key].add(primitive.path)
                incident_ids[key].update(psr_ids)
                incident_refs[key].update(glink_ids)
        for path, values in protected.items():
            primitive = next((item for item in primitives if item.path == path), None)
            if primitive is None:
                continue
            psr_ids, glink_ids = self._reference_sets(primitive.element)
            for _distance_value, point in values:
                key = _point_key(point)
                incident_paths[key].add(path)
                incident_ids[key].update(psr_ids)
                incident_refs[key].update(glink_ids)
        anchors: list[AnchorRecord] = []
        for key, paths in sorted(incident_paths.items()):
            if len(paths) < 2:
                continue
            related = [references.get(path, frozenset()) for path in paths]
            has_shared_reference = any(
                first & second
                for index, first in enumerate(related)
                for second in related[index + 1 :]
            )
            if not has_shared_reference:
                continue
            point = (key[0] / 1_000_000.0, key[1] / 1_000_000.0)
            anchors.append(
                AnchorRecord(
                    key=f"network-node:{key[0]}:{key[1]}",
                    kind=AnchorKind.NETWORK_NODE,
                    point=point,
                    object_ids=frozenset(incident_ids[key]),
                    glink_refs=frozenset(incident_refs[key]),
                    exclusive=False,
                )
            )
        return tuple(anchors)

    def _line_target_records(
        self,
        primitives: tuple[_Primitive, ...],
        anchors: tuple[AnchorRecord, ...],
    ) -> tuple[LineTargetRecord, ...]:
        records: list[LineTargetRecord] = []
        for primitive in primitives:
            psr_ids, glink_ids = self._reference_sets(primitive.element)
            fixed = any(
                anchor.target_path == primitive.path
                or _point_on_route(
                    Point(*anchor.point),
                    primitive.world_points,
                )
                for anchor in anchors
                if anchor.kind
                in {
                    AnchorKind.DEVICE_TERMINAL,
                    AnchorKind.JUNCTION,
                    AnchorKind.STATION_PORT,
                    AnchorKind.NETWORK_NODE,
                }
            )
            records.append(
                LineTargetRecord(
                    key=f"line:{_path_text(primitive.path)}",
                    path=primitive.path,
                    object_ids=psr_ids,
                    glink_refs=glink_ids,
                    points=tuple((point.x, point.y) for point in primitive.world_points),
                    fixed=fixed,
                )
            )
        return tuple(sorted(records, key=lambda item: item.key))

    def _source_segment_length_p25(
        self,
        primitives: tuple[_Primitive, ...],
    ) -> float | None:
        lengths = sorted(
            _point_distance(start, end)
            for primitive in primitives
            for start, end in zip(primitive.world_points, primitive.world_points[1:])
            if not _points_close(start, end)
        )
        if not lengths:
            return None
        position = 0.25 * (len(lengths) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return lengths[lower]
        fraction = position - lower
        return lengths[lower] + (lengths[upper] - lengths[lower]) * fraction

    def _root_canvas_bounds(self) -> tuple[float, float, float, float]:
        values = parse_numbers(self.root.get("viewBox"))
        if len(values) != 4 or values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError("根 SVG 缺少有效 viewBox，无法检测图纸边界出线")
        return (values[0], values[1], values[0] + values[2], values[1] + values[3])

    def _build_defect_snapshot(self) -> DefectSnapshot:
        primitives = tuple(self._electrical_primitives())
        anchors = (
            self._device_terminal_anchors()
            + self._junction_anchors()
            + self._station_port_anchors(primitives)
            + self._stable_network_node_anchors(primitives)
        )
        return DefectSnapshot(
            endpoints=self._endpoint_records(primitives),
            anchors=tuple(sorted(anchors, key=lambda item: item.key)),
            line_targets=self._line_target_records(primitives, anchors),
            segment_length_p25=self._source_segment_length_p25(primitives),
            canvas_bounds=self._root_canvas_bounds(),
            inspected_primitives=len(primitives),
            unsupported_primitives=self._unsupported_primitive_count(),
        )

    def create_macro_layout_input(self) -> GlobalGraphicsInput:
        """Create a detached, immutable input for global graphics layout."""

        if self._state not in {DocumentState.LOADED, DocumentState.CORRECTED}:
            raise ValueError("请先恢复源图，再运行宏节点布局布线")
        if self.format_kind == "single_line":
            return build_single_line_input(self.root)
        frames = self._station_frames()
        if self._station_snapshot_warnings:
            raise ValueError("站房边界预检失败：" + "；".join(self._station_snapshot_warnings))
        owner_paths = self._station_owner_paths()
        stations = tuple(
            SourceStation(
                key=frame.key,
                station_id=frame.station_id,
                bounds=frame.room_bounds,
                member_paths=(owner_paths[frame.station_id],),
                object_ids=frame.object_ids,
                glink_refs=frame.glink_refs,
            )
            for frame in frames
            if frame.station_id in owner_paths
        )
        if len(stations) != len(frames):
            raise ValueError("站房边界预检失败：站房缺少唯一业务所有者")

        primitives = tuple(self._electrical_primitives())
        defect_snapshot = self._build_defect_snapshot()
        topology = build_logical_topology(defect_snapshot)
        path_to_chains = dict(topology.path_to_chains)
        lines = tuple(
            SourceLine(
                path=primitive.path,
                svg_id=primitive.element.get("id", _path_text(primitive.path)),
                points=tuple((point.x, point.y) for point in primitive.world_points),
                object_ids=self._reference_sets(primitive.element)[0],
                glink_refs=self._reference_sets(primitive.element)[1],
                chain_keys=path_to_chains.get(primitive.path, ()),
                document_order=index,
                dashed=(
                    _inherited_presentation_value(
                        primitive.element, "stroke-dasharray"
                    )
                    not in {"", "none", "0"}
                ),
            )
            for index, primitive in enumerate(primitives)
        )

        walk_items = tuple(self._walk())
        walk_by_element = {item.element: item for item in walk_items}
        owner_geometry: dict[str, tuple[tuple[int, ...], tuple[float, float, float, float]]] = {}
        for item in walk_items:
            if local_name(item.element.tag) != "g" or item.in_line_layer:
                continue
            identity = _owner_psr_identity(item.element)
            if identity is None:
                continue
            points: list[Point] = []
            for descendant in item.element.iter():
                descendant_item = walk_by_element.get(descendant)
                if descendant_item is None or _element_is_hidden(descendant):
                    continue
                points.extend(
                    descendant_item.matrix.apply(point)
                    for point in _visible_primitive_points(descendant)
                )
            bounds = BBox.from_points(points)
            if bounds is None:
                continue
            owner_geometry.setdefault(
                identity[0],
                (
                    item.path,
                    (bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y),
                ),
            )

        def macro_kind(kind: TopologyNodeKind) -> MacroNodeKind:
            if kind is TopologyNodeKind.DEVICE_TERMINAL:
                return MacroNodeKind.EXTERNAL_DEVICE
            if kind in {
                TopologyNodeKind.JUNCTION,
                TopologyNodeKind.VIRTUAL_JUNCTION,
                TopologyNodeKind.NETWORK_NODE,
            }:
                return MacroNodeKind.EXTERNAL_JUNCTION
            return MacroNodeKind.EXTERNAL_ENDPOINT

        source_nodes: list[SourceTopologyNode] = []
        for node in topology.nodes:
            geometry_candidates = (
                [
                    owner_geometry[object_id]
                    for object_id in sorted(node.object_ids)
                    if object_id in owner_geometry
                ]
                if node.kind is TopologyNodeKind.DEVICE_TERMINAL
                else []
            )
            geometry = min(
                geometry_candidates,
                key=lambda item: (
                    _point_box_distance(node.point, item[1]),
                    (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]),
                    item[0],
                ),
                default=None,
            )
            source_nodes.append(
                SourceTopologyNode(
                    key=node.key,
                    kind=macro_kind(node.kind),
                    point=node.point,
                    object_ids=node.object_ids,
                    glink_refs=node.glink_refs,
                    station_id=node.station_id,
                    bounds=geometry[1] if geometry is not None else None,
                    member_paths=(geometry[0],) if geometry is not None else (),
                )
            )

        edge_by_key = {edge.key: edge for edge in topology.edges}

        def chain_points(chain) -> tuple[tuple[float, float], ...]:
            result: list[tuple[float, float]] = []
            current_node = chain.endpoint_nodes[0]
            for edge_key in chain.member_edge_keys:
                edge = edge_by_key[edge_key]
                if edge.start_node == current_node:
                    points = edge.points
                    current_node = edge.end_node
                elif edge.end_node == current_node:
                    points = tuple(reversed(edge.points))
                    current_node = edge.start_node
                else:
                    return ()
                if result and _points_close(Point(*result[-1]), Point(*points[0])):
                    result.extend(points[1:])
                else:
                    result.extend(points)
            return tuple(result)

        chains = tuple(
            SourceChain(
                key=chain.key,
                member_paths=chain.member_paths,
                endpoint_node_keys=chain.endpoint_nodes,
                object_ids=chain.object_ids,
                glink_refs=chain.glink_refs,
                reference_conflict=chain.reference_conflict,
                points=chain_points(chain),
            )
            for chain in topology.chains
        )
        config = MacroLayoutConfig.from_station_boxes(stations)
        return canonicalize_device_terminal_slivers(
            GlobalGraphicsInput(
                stations,
                lines,
                tuple(source_nodes),
                chains,
                config,
            )
        )

    def attach_macro_layout_session(self, session: MacroLayoutSession) -> None:
        if self._state not in {DocumentState.LOADED, DocumentState.CORRECTED}:
            raise ValueError("当前状态不能接收宏节点布局结果")
        if not session.preview_svg:
            raise ValueError("宏节点布局结果缺少预览 SVG")
        movable_paths = frozenset(
            path
            for _node_key, paths in session.restoration_ledger
            for path in paths
        )
        if self.format_kind == "single_line":
            movable_paths |= frozenset(
                path
                for node in parse_single_line_document(self.root).nodes
                for path in node.owner_paths
            )
        if self.format_kind == "single_line":
            removal_paths = self._single_line_output_removal_paths(session)
            expected = SvgDocument.from_bytes(self.source_path, self.to_bytes())
            expected._replace_with_pruned_placeholders(removal_paths)
            self._source_global_semantics = expected._semantic_snapshot(movable_paths)
            retained_route_paths = {
                path for edge in session.graph.edges for path in edge.member_paths
            }
            self._global_route_source_geometry = {
                path: points
                for path, points in self._global_route_source_geometry.items()
                if path in retained_route_paths
            }
        else:
            self._source_global_semantics = self._semantic_snapshot(movable_paths)
        self._macro_layout_session = session
        self._state = DocumentState.MACRO_LAYOUT_READY

    def create_global_restoration_input(self) -> RestorationInput:
        """Rebind an accepted macro session to immutable source SVG identities."""

        if self._state is not DocumentState.MACRO_LAYOUT_READY:
            raise ValueError("请先完成并验收宏节点布局布线")
        session = self._macro_layout_session
        if session is None:
            raise ValueError("宏节点布局状态缺少布局会话")
        current_bytes = self.to_bytes()
        # Rebuild on a detached document so this read-only adapter cannot alter
        # the accepted document state, ledgers, or XML tree on any failure path.
        detached = SvgDocument.from_bytes(self.source_path, current_bytes)
        source = detached.create_macro_layout_input()

        placement_by_key = {
            item.node_key: item for item in session.physical.placements
        }
        graph_node_keys = {
            item.key for item in session.graph.station_nodes
        } | {item.key for item in session.graph.atomic_nodes}
        if set(placement_by_key) != graph_node_keys:
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                    "placements",
                    "已验收会话的物理位置没有完整覆盖全部宏节点",
                )
            )
        edge_by_chain = {item.chain_key: item for item in session.graph.edges}
        route_by_chain = {item.chain_key: item for item in session.routing.routes}
        if (
            len(edge_by_chain) != len(session.graph.edges)
            or len(route_by_chain) != len(session.routing.routes)
            or set(edge_by_chain) != set(route_by_chain)
        ):
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                    "routes",
                    "已验收会话的结构边和宏节点路线不能一一对应",
                )
            )
        source_chain_by_key = {item.key: item for item in source.chains}
        source_line_by_path = {item.path: item for item in source.lines}
        source_station_by_key = {item.key: item for item in source.stations}
        source_node_by_key = {item.key: item for item in source.topology_nodes}
        ledger = dict(session.restoration_ledger)
        routed_paths = {
            path for edge in session.graph.edges for path in edge.member_paths
        }
        walk_items = tuple(self._walk())
        walk_by_path = {item.path: item for item in walk_items}

        def rigid_samples(paths: tuple[tuple[int, ...], ...]) -> tuple[RigidGeometrySample, ...]:
            values: list[RigidGeometrySample] = []
            for item in walk_items:
                if not any(_path_contains(owner, item.path) for owner in paths):
                    continue
                if item.path in routed_paths or _element_is_hidden(item.element):
                    continue
                points = tuple(
                    item.matrix.apply(point)
                    for point in _visible_primitive_points(item.element)
                )
                if points:
                    values.append(
                        RigidGeometrySample(
                            item.path,
                            tuple((point.x, point.y) for point in points),
                        )
                    )
            return tuple(sorted(values, key=lambda item: item.path))

        station_frames = {item.key: item for item in self._station_frames()}
        restorable_nodes: list[RestorableNode] = []
        for station in sorted(session.graph.station_nodes, key=lambda item: item.key):
            source_station = source_station_by_key.get(station.key)
            frame = station_frames.get(station.key)
            placement = placement_by_key[station.key]
            if source_station is None or frame is None:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                        station.key,
                        "站房缺少当前 SVG 边界或源身份记录",
                    )
                )
            base_paths = tuple(ledger.get(station.key, ()))
            if base_paths != station.member_paths:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                        station.key,
                        "站房恢复账本与结构图成员路径不一致",
                        paths=base_paths,
                    )
                )
            owner_paths = self._global_station_owner_paths(
                BBox(*source_station.bounds),
                base_paths,
                routed_paths,
            )
            restorable_nodes.append(
                RestorableNode(
                    station.key,
                    MacroNodeKind.STATION,
                    source_station.bounds,
                    placement.bounds,
                    owner_paths,
                    rigid_samples(owner_paths),
                    tuple(sorted(station.object_ids)),
                )
            )

        for node in sorted(session.graph.atomic_nodes, key=lambda item: item.key):
            placement = placement_by_key[node.key]
            source_node = source_node_by_key.get(node.key)
            owner_paths = tuple(ledger.get(node.key, ()))
            if owner_paths != node.member_paths:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                        node.key,
                        "外部节点恢复账本与结构图成员路径不一致",
                        paths=owner_paths,
                    )
                )
            owned_source_bounds = node.source_bounds or (
                source_node.bounds if source_node is not None else None
            )
            if owned_source_bounds is not None and owner_paths:
                source_bounds = owned_source_bounds
                width = source_bounds[2] - source_bounds[0]
                height = source_bounds[3] - source_bounds[1]
                center_x = (placement.bounds[0] + placement.bounds[2]) / 2.0
                center_y = (placement.bounds[1] + placement.bounds[3]) / 2.0
                target_bounds = (
                    center_x - width / 2.0,
                    center_y - height / 2.0,
                    center_x + width / 2.0,
                    center_y + height / 2.0,
                )
            else:
                source_bounds = (
                    node.source_point[0],
                    node.source_point[1],
                    node.source_point[0],
                    node.source_point[1],
                )
                center_x = (placement.bounds[0] + placement.bounds[2]) / 2.0
                center_y = (placement.bounds[1] + placement.bounds[3]) / 2.0
                target_bounds = (center_x, center_y, center_x, center_y)
            restorable_nodes.append(
                RestorableNode(
                    node.key,
                    node.kind,
                    source_bounds,
                    target_bounds,
                    owner_paths,
                    rigid_samples(owner_paths),
                    tuple(sorted(node.object_ids)),
                )
            )

        ported_node_by_key = {
            item.key: item
            for item in session.graph.station_nodes + session.graph.atomic_nodes
            if item.ports
        }
        source_bounds_by_key = {
            item.key: item.bounds for item in source.stations
        }
        source_bounds_by_key.update(
            {
                item.key: item.source_bounds
                for item in session.graph.atomic_nodes
                if item.source_bounds is not None
            }
        )
        restorable_chains: list[RestorableChain] = []
        for chain_key in sorted(edge_by_chain):
            edge = edge_by_chain[chain_key]
            source_chain = source_chain_by_key.get(chain_key)
            route = route_by_chain[chain_key]
            if source_chain is None or route.edge_key != edge.key:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                        chain_key,
                        "线路链缺少匹配的源链、结构边或宏节点路线",
                        paths=edge.member_paths,
                    )
                )
            members, ordered_points = _restorable_chain_members(
                source_chain,
                source_line_by_path,
                self._global_route_source_geometry,
            )
            start_terminal = _restoration_terminal_fragment(
                edge.start_node,
                edge.start_port,
                ordered_points,
                True,
                ported_node_by_key,
                source_bounds_by_key,
            )
            end_terminal = _restoration_terminal_fragment(
                edge.end_node,
                edge.end_port,
                ordered_points,
                False,
                ported_node_by_key,
                source_bounds_by_key,
            )
            restorable_chains.append(
                RestorableChain(
                    chain_key,
                    edge.key,
                    edge.start_node,
                    edge.end_node,
                    members,
                    ordered_points,
                    start_terminal,
                    end_terminal,
                    route,
                )
            )

        obstacles: list[RestorationObstacle] = []
        for node in restorable_nodes:
            if (
                node.target_bounds[2] - node.target_bounds[0] > ORTHOGONAL_TOLERANCE
                and node.target_bounds[3] - node.target_bounds[1] > ORTHOGONAL_TOLERANCE
            ):
                obstacles.append(
                    RestorationObstacle(
                        f"node:{node.node_key}",
                        node.node_key,
                        node.target_bounds,
                        0.0,
                    )
                )
        owned_object_ids = {
            object_id for node in restorable_nodes for object_id in node.object_ids
        }
        source_station_boxes = [BBox(*item.bounds) for item in source.stations]
        for obstacle in self._device_route_obstacles():
            if obstacle.object_ids & owned_object_ids:
                continue
            if any(_box_inside(box, obstacle.bounds) for box in source_station_boxes):
                continue
            obstacles.append(
                RestorationObstacle(
                    obstacle.key,
                    None,
                    (
                        obstacle.bounds.min_x,
                        obstacle.bounds.min_y,
                        obstacle.bounds.max_x,
                        obstacle.bounds.max_y,
                    ),
                    0.0,
                )
            )
        return RestorationInput(
            session,
            tuple(restorable_nodes),
            tuple(restorable_chains),
            tuple(sorted(obstacles, key=lambda item: item.key)),
            source.config,
        )

    def _global_station_owner_paths(
        self,
        bounds: BBox,
        base_paths: tuple[tuple[int, ...], ...],
        routed_paths: set[tuple[int, ...]],
    ) -> tuple[tuple[int, ...], ...]:
        """Collect top-level business groups wholly contained by one station."""

        if self.format_kind == "single_line":
            return tuple(sorted(base_paths))
        walk_items = tuple(self._walk())
        points_by_owner: dict[tuple[int, ...], list[Point]] = defaultdict(list)
        routed_owner_paths = {
            path[:2] for path in routed_paths if len(path) >= 2
        }
        for item in walk_items:
            if len(item.path) < 2 or _element_is_hidden(item.element):
                continue
            layer = self.root[item.path[0]]
            if local_name(layer.tag) != "g" or not layer.get("id", "").endswith("_Layer"):
                continue
            owner_path = item.path[:2]
            if owner_path in routed_owner_paths:
                continue
            points_by_owner[owner_path].extend(
                item.matrix.apply(point)
                for point in _visible_primitive_points(item.element)
            )
        selected = set(base_paths)
        for owner_path, points in points_by_owner.items():
            if points and all(
                bounds.min_x - ROUTE_JOIN_TOLERANCE <= point.x <= bounds.max_x + ROUTE_JOIN_TOLERANCE
                and bounds.min_y - ROUTE_JOIN_TOLERANCE <= point.y <= bounds.max_y + ROUTE_JOIN_TOLERANCE
                for point in points
            ):
                selected.add(owner_path)
        return tuple(sorted(selected))

    def _apply_world_translation(
        self,
        path: tuple[int, ...],
        dx: float,
        dy: float,
        walk_by_path: dict[tuple[int, ...], _WalkItem] | None = None,
    ) -> None:
        if not path or not all(math.isfinite(value) for value in (dx, dy)):
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                    _path_text(path),
                    "节点世界坐标平移路径或位移不是有效有限值",
                    paths=(path,),
                )
            )
        if walk_by_path is None:
            walk_by_path = {item.path: item for item in self._walk()}
        item = walk_by_path.get(path)
        parent = walk_by_path.get(path[:-1])
        if item is None or parent is None:
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                    _path_text(path),
                    "节点所有者路径在当前 SVG 中缺失",
                    paths=(path,),
                )
            )
        try:
            local = parse_transform(item.element.get("transform"))
            translated = (
                parent.matrix.inverse()
                @ Matrix.translation(dx, dy)
                @ parent.matrix
                @ local
            )
        except (TypeError, ValueError) as error:
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                    _path_text(path),
                    f"节点所有者世界坐标平移失败：{error}",
                    paths=(path,),
                )
            ) from error
        values = (
            translated.a,
            translated.b,
            translated.c,
            translated.d,
            translated.e,
            translated.f,
        )
        if not all(math.isfinite(value) for value in values):
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                    _path_text(path),
                    "节点平移生成了非有限 transform",
                    paths=(path,),
                )
            )
        item.element.set("transform", _format_matrix(translated))

    def _apply_global_node_translations(
        self,
        mutations: tuple[GlobalNodeMutation, ...],
        source: RestorationInput | None = None,
    ) -> None:
        samples = {
            sample.path: sample.points
            for node in (
                source.nodes
                if source is not None
                else self.create_global_restoration_input().nodes
            )
            for sample in node.rigid_samples
        }
        walk_by_path = {item.path: item for item in self._walk()}
        for path, expected in sorted(samples.items()):
            item = walk_by_path.get(path)
            current = (
                tuple(
                    (point.x, point.y)
                    for point in (
                        item.matrix.apply(local)
                        for local in _visible_primitive_points(item.element)
                    )
                )
                if item is not None
                else ()
            )
            if not _world_points_equal(current, expected):
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(path),
                        "节点刚性成员已偏离恢复快照，拒绝重复或过期平移",
                        paths=(path,),
                    )
                )
        seen: set[tuple[int, ...]] = set()
        for mutation in sorted(mutations, key=lambda item: item.node_key):
            for path in sorted(mutation.owner_paths):
                if path in seen:
                    raise GlobalRestorationFailure(
                        RestorationIssue(
                            RestorationIssueCode.RESTORE_OWNER_AMBIGUOUS,
                            mutation.node_key,
                            "同一节点所有者路径被重复平移",
                            paths=(path,),
                        )
                    )
                seen.add(path)
                self._apply_world_translation(
                    path,
                    mutation.dx,
                    mutation.dy,
                    walk_by_path,
                )

    def _global_route_geometry_by_path(
        self,
        writes: tuple[RouteFragmentWrite, ...],
    ) -> dict[tuple[int, ...], tuple[Point, ...]]:
        grouped: dict[tuple[int, ...], list[RouteFragmentWrite]] = defaultdict(list)
        for write in writes:
            grouped[write.path].append(write)
        result: dict[tuple[int, ...], tuple[Point, ...]] = {}
        for path in sorted(grouped):
            baseline = self._global_route_source_geometry.get(path)
            if baseline is None:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(path),
                        "恢复路线对应的原电气图元基线已丢失",
                        paths=(path,),
                    )
                )
            total = _point_route_length(baseline)
            replacements: list[tuple[float, float, tuple[Point, ...], str]] = []
            for write in grouped[path]:
                low, high = sorted(write.source_interval)
                if low < -ROUTE_JOIN_TOLERANCE or high > total + ROUTE_JOIN_TOLERANCE:
                    raise GlobalRestorationFailure(
                        RestorationIssue(
                            RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                            write.chain_key,
                            "恢复路线源区间超出原线路长度",
                            paths=(path,),
                        )
                    )
                points = tuple(Point(*point) for point in write.points)
                if write.reversed:
                    points = tuple(reversed(points))
                replacements.append(
                    (max(0.0, low), min(total, high), points, write.chain_key)
                )
            replacements.sort(key=lambda item: (item[0], item[1], item[3]))
            deduplicated: list[tuple[float, float, tuple[Point, ...], str]] = []
            for replacement in replacements:
                if (
                    deduplicated
                    and replacement[0]
                    < deduplicated[-1][1] - ROUTE_JOIN_TOLERANCE
                ):
                    previous = deduplicated[-1]
                    if (
                        abs(replacement[0] - previous[0]) <= ROUTE_JOIN_TOLERANCE
                        and abs(replacement[1] - previous[1])
                        <= ROUTE_JOIN_TOLERANCE
                        and _point_routes_equal(replacement[2], previous[2])
                    ):
                        continue
                    raise GlobalRestorationFailure(
                        RestorationIssue(
                            RestorationIssueCode.RESTORE_ROUTE_INTERVAL_CONFLICT,
                            replacement[3],
                            "同一原线路图元收到相互冲突的区间回写",
                            paths=(path,),
                        )
                    )
                deduplicated.append(replacement)
            output: list[Point] = []
            cursor = 0.0
            for low, high, points, chain_key in deduplicated:
                _append_route_points(
                    output,
                    _point_route_slice(baseline, cursor, low),
                )
                if len(points) < 2:
                    raise GlobalRestorationFailure(
                        RestorationIssue(
                            RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                            chain_key,
                            "恢复路线区间少于两个点",
                            paths=(path,),
                        )
                    )
                _append_route_points(output, points)
                cursor = high
            _append_route_points(
                output,
                _point_route_slice(baseline, cursor, total),
            )
            normalized = _normalize_point_route(tuple(output))
            if len(normalized) < 2:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(path),
                        "线路区间拼接后的几何少于两个点",
                        paths=(path,),
                    )
                )
            result[path] = normalized
        return result

    def _apply_global_route_writes(
        self,
        writes: tuple[RouteFragmentWrite, ...],
    ) -> None:
        current_by_path = {item.path: item for item in self._macro_route_primitives()}
        expected_by_path = self._global_route_geometry_by_path(writes)
        prepared: list[tuple[_Primitive, tuple[Point, ...]]] = []
        for path, expected in sorted(expected_by_path.items()):
            primitive = current_by_path.get(path)
            baseline = self._global_route_source_geometry.get(path)
            if primitive is None or baseline is None:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(path),
                        "恢复路线对应的原电气图元已丢失",
                        paths=(path,),
                    )
                )
            if not _point_routes_equal(primitive.world_points, baseline):
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(path),
                        "原线路几何已变化，拒绝重复回写或使用过期计划",
                        paths=(path,),
                    )
                )
            prepared.append((primitive, expected))
        for primitive, points in prepared:
            try:
                self._set_world_points(primitive, points)
            except (TypeError, ValueError) as error:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(primitive.path),
                        f"最终线路世界坐标回写失败：{error}",
                        paths=(primitive.path,),
                    )
                ) from error

    def _hide_single_line_auxiliary_edges(self) -> None:
        """Hide stale crossing helpers after registered main routes change."""

        if self.format_kind != "single_line":
            self._global_hidden_auxiliary_paths = ()
            return
        parsed = parse_single_line_document(self.root)
        walk_by_path = {item.path: item for item in self._walk()}
        for path in parsed.auxiliary_edge_paths:
            item = walk_by_path.get(path)
            if item is None:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_ROUTE_APPLY_FAILED,
                        _path_text(path),
                        "交叉辅助图形的 DOM 路径已丢失",
                        paths=(path,),
                    )
                )
            item.element.set("display", "none")
        self._global_hidden_auxiliary_paths = parsed.auxiliary_edge_paths

    def _single_line_output_removal_paths(
        self,
        session: MacroLayoutSession,
    ) -> tuple[tuple[int, ...], ...]:
        """Resolve a pruning ledger to complete source-owner subtrees."""

        if self.format_kind != "single_line":
            return ()
        parsed = parse_single_line_document(self.root)
        removed_route_paths = set(session.pruning.removed_edge_member_paths)
        removed_edges = tuple(
            edge for edge in parsed.edges if edge.primitive_path in removed_route_paths
        )
        if {edge.primitive_path for edge in removed_edges} != removed_route_paths:
            raise GlobalRestorationFailure(
                RestorationIssue(
                    RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                    "pruning",
                    "孤岛线路删除账本无法完整映射到当前 SVG",
                    paths=tuple(sorted(removed_route_paths)),
                )
            )

        retained_incident_nodes = {
            node_key
            for edge in parsed.edges
            if edge.primitive_path not in removed_route_paths
            for node_key in (edge.source_node, edge.target_node)
        }
        removed_only_nodes = {
            node_key
            for edge in removed_edges
            for node_key in (edge.source_node, edge.target_node)
            if node_key not in retained_incident_nodes
        }
        paths = set(session.pruning.removed_node_member_paths)
        paths.update(edge.owner_path for edge in removed_edges)
        paths.update(
            path
            for node in parsed.nodes
            if node.node_key in removed_only_nodes
            for path in node.owner_paths
        )
        paths.update(
            item.path
            for item in self._walk()
            if len(item.path) == 1
            and local_name(item.element.tag) == "g"
            and item.element.get("id") == "diagnostics"
        )

        roots: list[tuple[int, ...]] = []
        for path in sorted(paths, key=lambda item: (len(item), item)):
            if not any(_path_contains(root, path) for root in roots):
                roots.append(path)
        return tuple(sorted(roots))

    def _replace_with_pruned_placeholders(
        self,
        paths: tuple[tuple[int, ...], ...],
    ) -> None:
        """Remove selected subtrees without shifting sibling XML paths."""

        walk_by_path = {item.path: item for item in self._walk()}
        for path in paths:
            item = walk_by_path.get(path)
            if item is None or item.element.getparent() is None:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                        _path_text(path),
                        "待删除的孤岛或诊断图形已与会话账本不一致",
                        paths=(path,),
                    )
                )
            namespace = etree.QName(item.element).namespace
            tag = f"{{{namespace}}}g" if namespace else "g"
            placeholder = etree.Element(
                tag,
                {
                    "data-thy5-pruned": "global-layout-output",
                    "display": "none",
                },
            )
            placeholder.tail = item.element.tail
            item.element.getparent().replace(item.element, placeholder)

    def _add_single_line_intermediate_node_translations(
        self,
        plan: GlobalRestorationPlan,
    ) -> GlobalRestorationPlan:
        """Keep collapsed degree-two visual nodes attached to rewritten chains."""

        if self.format_kind != "single_line":
            return plan
        parsed = parse_single_line_document(self.root)
        expected_by_path = self._global_route_geometry_by_path(plan.route_writes)
        external_edges = tuple(
            edge
            for edge in parsed.edges
            if edge.room_id is None and edge.primitive_path in expected_by_path
        )
        incident: dict[str, list[object]] = defaultdict(list)
        for edge in external_edges:
            incident[edge.source_node].append(edge)
            incident[edge.target_node].append(edge)
        claimed_paths = {
            path for mutation in plan.node_translations for path in mutation.owner_paths
        }
        additions: list[GlobalNodeMutation] = []
        for node in parsed.nodes:
            edges = incident.get(node.node_key, ())
            if (
                node.room_id is not None
                or node.kind != "connectivity_node"
                or len(edges) != 2
            ):
                continue
            if claimed_paths.intersection(node.owner_paths):
                # Same-direction shared stubs remain explicit graph junctions
                # and already have a normal macro-node translation.
                continue
            targets: list[Point] = []
            for edge in edges:
                points = expected_by_path.get(edge.primitive_path)
                if not points:
                    raise GlobalRestorationFailure(
                        RestorationIssue(
                            RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                            node.node_key,
                            "二度连接节点缺少匹配的最终线路片段",
                            paths=(edge.primitive_path,),
                        )
                    )
                targets.append(
                    points[0] if edge.source_node == node.node_key else points[-1]
                )
            if not _points_close(targets[0], targets[1]):
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_WRONG_ATTACHMENT,
                        node.node_key,
                        "二度连接节点两侧的最终线路端点没有保持连接",
                        paths=tuple(edge.primitive_path for edge in edges),
                    )
                )
            target = targets[0]
            dx = target.x - node.center[0]
            dy = target.y - node.center[1]
            target_bounds = (
                node.bounds[0] + dx,
                node.bounds[1] + dy,
                node.bounds[2] + dx,
                node.bounds[3] + dy,
            )
            additions.append(
                GlobalNodeMutation(
                    node.node_key,
                    node.owner_paths,
                    dx,
                    dy,
                    node.bounds,
                    target_bounds,
                )
            )
            claimed_paths.update(node.owner_paths)
        if not additions:
            return plan
        return replace(
            plan,
            node_translations=tuple(
                sorted(
                    plan.node_translations + tuple(additions),
                    key=lambda item: item.node_key,
                )
            ),
        )

    def _bind_global_restoration_ledgers(
        self,
        source: RestorationInput,
        plan: GlobalRestorationPlan,
    ) -> None:
        self._global_restoration_source = source
        self._global_node_mutations = plan.node_translations
        self._global_route_mutations = plan.expected_routes
        self._global_route_writes = plan.route_writes
        primitives = tuple(self._macro_route_primitives())
        self._layout_endpoints = {
            item.path: (item.world_points[0], item.world_points[-1])
            for item in primitives
            if len(item.world_points) >= 2
        }
        self._layout_zero_length_segments = {
            item.path: _zero_length_segment_keys(item.world_points)
            for item in primitives
        }

    def _global_restoration_result_from_plan(
        self,
        source: RestorationInput,
        plan: GlobalRestorationPlan,
        validation_errors: tuple[str, ...] = (),
    ) -> GlobalRestorationResult:
        kind_by_key = {item.node_key: item.kind for item in source.nodes}
        metrics = GlobalRestorationMetrics(
            moved_stations=sum(
                kind_by_key.get(item.node_key) is MacroNodeKind.STATION
                for item in plan.node_translations
            ),
            moved_atomic_nodes=sum(
                kind_by_key.get(item.node_key) is not MacroNodeKind.STATION
                for item in plan.node_translations
            ),
            written_chains=len(plan.expected_routes),
            written_members=len({item.path for item in plan.route_writes}),
            locally_repaired_chains=sum(
                item.locally_repaired for item in plan.expected_routes
            ),
            route_crossings=sum(item.crossings for item in plan.route_checks),
            route_bends=sum(item.bends for item in plan.route_checks),
            route_total_length=sum(item.length for item in plan.route_checks),
        )
        return GlobalRestorationResult(
            plan.node_translations,
            plan.expected_routes,
            metrics,
            plan.warnings,
            validation_errors,
        )

    def _global_route_geometry_issues(
        self,
        source: RestorationInput,
        plan: GlobalRestorationPlan,
    ) -> set[str]:
        current = {item.path: item for item in self._macro_route_primitives()}
        chain_by_key = {item.chain_key: item for item in source.chains}
        chains_by_path: dict[tuple[int, ...], set[str]] = defaultdict(set)
        for write in plan.route_writes:
            chains_by_path[write.path].add(write.chain_key)
        failed: set[str] = set()
        expected_by_path = self._global_route_geometry_by_path(plan.route_writes)
        for path, expected in expected_by_path.items():
            primitive = current.get(path)
            if primitive is None or not _point_routes_equal(
                primitive.world_points,
                expected,
            ):
                failed.update(chains_by_path[path])

        writes_by_chain: dict[str, list[RouteFragmentWrite]] = defaultdict(list)
        for write in plan.route_writes:
            writes_by_chain[write.chain_key].append(write)
        translation_by_key = {
            item.node_key: item for item in plan.node_translations
        }
        for mutation in plan.expected_routes:
            chain = chain_by_key.get(mutation.chain_key)
            if chain is None:
                failed.add(mutation.chain_key)
                continue
            remaining = list(writes_by_chain.get(mutation.chain_key, ()))
            combined: list[Point] = []
            for member in chain.members:
                match_index = next(
                    (
                        index
                        for index, write in enumerate(remaining)
                        if write.path == member.path
                        and write.reversed == member.reversed
                        and all(
                            abs(first - second) <= ROUTE_JOIN_TOLERANCE
                            for first, second in zip(
                                sorted(write.source_interval),
                                sorted(member.source_interval),
                            )
                        )
                    ),
                    None,
                )
                if match_index is None:
                    failed.add(chain.chain_key)
                    continue
                write = remaining.pop(match_index)
                _append_route_points(
                    combined,
                    tuple(Point(*point) for point in write.points),
                )
            expected = tuple(Point(*point) for point in mutation.expected_points)
            if remaining or not _point_routes_geometrically_equal(
                tuple(combined),
                expected,
            ):
                failed.add(chain.chain_key)
                continue
            start = chain.start_terminal.points[-1]
            end = chain.end_terminal.points[-1]
            start_delta = translation_by_key[chain.start_terminal.node_key]
            end_delta = translation_by_key[chain.end_terminal.node_key]
            start_target = Point(start[0] + start_delta.dx, start[1] + start_delta.dy)
            end_target = Point(end[0] + end_delta.dx, end[1] + end_delta.dy)
            try:
                start_index = next(
                    index
                    for index, point in enumerate(combined)
                    if _point_distance(point, start_target) <= ROUTE_JOIN_TOLERANCE
                )
                end_index = next(
                    index
                    for index in range(len(combined) - 1, -1, -1)
                    if _point_distance(combined[index], end_target)
                    <= ROUTE_JOIN_TOLERANCE
                )
            except StopIteration:
                failed.add(chain.chain_key)
                continue
            exterior = tuple(expected[start_index : end_index + 1])
            if len(exterior) < 2 or not _is_orthogonal_points(exterior):
                failed.add(chain.chain_key)
        return failed

    def restore_station_shapes(
        self,
        *,
        cancel_check,
        progress: ProgressCallback,
        allow_route_repair: bool = True,
    ) -> GlobalRestorationResult:
        if self._state is not DocumentState.MACRO_LAYOUT_READY:
            raise ValueError("请先完成并验收宏节点布局布线")
        original = self._capture_transaction_state()
        try:
            progress("恢复预检", 5)
            source = self.create_global_restoration_input()
            if cancel_check():
                raise GlobalRestorationCancelled()
            plan = build_restoration_plan(source, cancel_check)
            failed = tuple(sorted({item.key for item in plan.route_issues}))
            if failed:
                if not allow_route_repair:
                    raise GlobalRestorationFailure(plan.route_issues[0])
                progress("局部修复线路", 18)
                plan = repair_restoration_routes(
                    source,
                    plan,
                    failed,
                    cancel_check,
                )
            if plan.route_issues:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_LOCAL_ROUTE_FAILED,
                        "routes",
                        "局部修复后仍存在最终线路硬约束错误",
                    )
                )
            plan = self._add_single_line_intermediate_node_translations(plan)
            if cancel_check():
                raise GlobalRestorationCancelled()
            self.root = deepcopy(self.root)
            self.tree = etree.ElementTree(self.root)
            progress("刚性恢复站房", 25)
            self._apply_global_node_translations(plan.node_translations, source)
            if cancel_check():
                raise GlobalRestorationCancelled()
            progress("回写站外线路", 50)
            self._apply_global_route_writes(plan.route_writes)
            self._hide_single_line_auxiliary_edges()
            failed_after_apply = self._global_route_geometry_issues(source, plan)
            if failed_after_apply:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_GEOMETRY_VIOLATION,
                        min(failed_after_apply),
                        "最终路线写入 SVG 后偏离规划几何或不再正交",
                    )
                )
            if self.format_kind == "single_line":
                progress("清理孤岛与诊断图形", 75)
                self._replace_with_pruned_placeholders(
                    self._single_line_output_removal_paths(source.session)
                )
            if cancel_check():
                raise GlobalRestorationCancelled()
            progress("最终精确验证", 85)
            self._bind_global_restoration_ledgers(source, plan)
            self.crop_canvas(source.config.canvas_padding_ratio)
            self._state = DocumentState.GLOBAL_LAYOUT_RESTORED
            validation = self.validate()
            if not validation.ok:
                raise GlobalRestorationFailure(
                    RestorationIssue(
                        RestorationIssueCode.RESTORE_VALIDATION_FAILED,
                        "document",
                        validation.summary,
                    )
                )
            result = self._global_restoration_result_from_plan(source, plan)
            self._global_restoration_result = result
            progress("恢复完成", 100)
            return result
        except Exception:
            self._restore_transaction_state(original)
            raise

    def _device_route_obstacles(self) -> tuple[_RouteObstacle, ...]:
        walk_items = {item.path: item for item in self._walk()}
        symbols = _symbol_elements_by_id(self.root)
        obstacles: list[_RouteObstacle] = []
        for profile in self._device_symbol_profiles():
            item = walk_items.get(profile.path)
            symbol = symbols.get(profile.symbol_id)
            if item is None or symbol is None:
                continue
            matrix = _device_instance_matrix(item, symbol)
            points: list[Point] = []
            for element in _symbol_rendered_primitives(symbol):
                points.extend(matrix.apply(point) for point in _visible_primitive_points(element))
            if not points:
                points.extend(
                    point
                    for _index, point in self._profile_terminal_world_points(
                        profile,
                        walk_items,
                        symbols,
                    )
                )
            bounds = BBox.from_points(points)
            if bounds is None:
                continue
            object_ids = frozenset({profile.owner_object_id})
            obstacles.append(
                _RouteObstacle(
                    key=f"device:{profile.owner_object_id}:{profile.path}",
                    bounds=_expanded_bbox(bounds, STATION_ROUTE_CLEARANCE),
                    kind="device",
                    object_ids=object_ids,
                )
            )
        return tuple(sorted(obstacles, key=lambda item: item.key))

    def _plan_sparse_orthogonal_route(
        self,
        start: Point,
        target: Point,
        source_direction: str | None,
        target_direction: str | None,
        obstacles: tuple[_RouteObstacle, ...],
        occupied: tuple[_OccupiedSegment, ...],
        source_path: tuple[int, ...],
        *,
        allow_grid: bool = True,
        segment_length_p25: float | None = None,
    ) -> tuple[Point, ...] | None:
        if _points_close(start, target):
            return (start, target)
        p25 = segment_length_p25 or self._source_segment_length_p25(
            list(self._electrical_primitives())
        ) or 10.0
        clearance = max(STATION_ROUTE_CLEARANCE, 0.01 * p25)
        stub_length = max(2.0 * clearance, min(0.1 * p25, _point_distance(start, target) * 0.25))
        stub_length = max(stub_length, 2.0 * ORTHOGONAL_TOLERANCE)
        direction_delta = {
            "L": (-stub_length, 0.0),
            "R": (stub_length, 0.0),
            "U": (0.0, -stub_length),
            "D": (0.0, stub_length),
        }
        first_stub = start
        if source_direction in direction_delta:
            dx, dy = direction_delta[source_direction]
            first_stub = Point(start.x + dx, start.y + dy)

        def valid_route(candidate: tuple[Point, ...]) -> bool:
            candidate = _merge_monotonic_collinear(candidate)
            if len(candidate) < 2 or any(
                _segment_direction(first, second) is None
                or _points_close(first, second)
                for first, second in zip(candidate, candidate[1:])
            ):
                return False
            if source_direction is not None and _signed_direction(
                candidate[0], candidate[1]
            ) != source_direction:
                return False
            if target_direction is not None and _signed_direction(
                candidate[-1], candidate[-2]
            ) != _opposite_signed_direction(target_direction):
                return False
            if any(
                _segment_enters_open_bbox(first, second, obstacle.bounds)
                for first, second in zip(candidate, candidate[1:])
                for obstacle in obstacles
            ):
                return False
            if any(
                _segment_overlap_length(first, second, segment.start, segment.end)
                > ORTHOGONAL_TOLERANCE
                for first, second in zip(candidate, candidate[1:])
                for segment in occupied
            ):
                return False
            return True

        prefix = (start, first_stub) if not _points_close(start, first_stub) else (start,)
        tail_candidates = (
            (first_stub, target),
            (first_stub, Point(target.x, first_stub.y), target),
            (first_stub, Point(first_stub.x, target.y), target),
        )
        for tail in tail_candidates:
            candidate = prefix[:-1] + tail
            if valid_route(candidate):
                return _merge_monotonic_collinear(candidate)

        if not allow_grid:
            return None

        canvas = self._root_canvas_bounds()
        canvas_box = BBox(*canvas)
        local_margin = max(4.0 * p25, 4.0 * clearance)
        local_box = BBox(
            max(canvas_box.min_x, min(start.x, target.x, first_stub.x) - local_margin),
            max(canvas_box.min_y, min(start.y, target.y, first_stub.y) - local_margin),
            min(canvas_box.max_x, max(start.x, target.x, first_stub.x) + local_margin),
            min(canvas_box.max_y, max(start.y, target.y, first_stub.y) + local_margin),
        )
        local_occupied = tuple(
            segment
            for segment in occupied
            if not (
                max(segment.start.x, segment.end.x) < local_box.min_x
                or min(segment.start.x, segment.end.x) > local_box.max_x
                or max(segment.start.y, segment.end.y) < local_box.min_y
                or min(segment.start.y, segment.end.y) > local_box.max_y
            )
        )
        relevant_obstacles = tuple(
            obstacle
            for obstacle in obstacles
            if not (
                obstacle.bounds.max_x < local_box.min_x
                or obstacle.bounds.min_x > local_box.max_x
                or obstacle.bounds.max_y < local_box.min_y
                or obstacle.bounds.min_y > local_box.max_y
            )
        )
        x_tracks = {start.x, target.x, first_stub.x, local_box.min_x, local_box.max_x}
        y_tracks = {start.y, target.y, first_stub.y, local_box.min_y, local_box.max_y}
        for obstacle in relevant_obstacles:
            x_tracks.update((obstacle.bounds.min_x, obstacle.bounds.max_x))
            y_tracks.update((obstacle.bounds.min_y, obstacle.bounds.max_y))
        for segment in local_occupied:
            if segment.path == source_path:
                continue
            if (
                max(segment.start.x, segment.end.x) >= local_box.min_x
                and min(segment.start.x, segment.end.x) <= local_box.max_x
                and max(segment.start.y, segment.end.y) >= local_box.min_y
                and min(segment.start.y, segment.end.y) <= local_box.max_y
            ):
                x_tracks.update((segment.start.x, segment.end.x))
                y_tracks.update((segment.start.y, segment.end.y))
        x_values = _bounded_track_values(
            x_tracks,
            (start.x, target.x, first_stub.x, local_box.min_x, local_box.max_x),
            local_box.min_x,
            local_box.max_x,
        )
        y_values = _bounded_track_values(
            y_tracks,
            (start.y, target.y, first_stub.y, local_box.min_y, local_box.max_y),
            local_box.min_y,
            local_box.max_y,
        )
        nodes = tuple(
            Point(x, y)
            for x in x_values
            for y in y_values
            if not any(
                obstacle.bounds.min_x + ORTHOGONAL_TOLERANCE < x < obstacle.bounds.max_x - ORTHOGONAL_TOLERANCE
                and obstacle.bounds.min_y + ORTHOGONAL_TOLERANCE < y < obstacle.bounds.max_y - ORTHOGONAL_TOLERANCE
                for obstacle in relevant_obstacles
            )
        )
        node_set = set(nodes)
        if first_stub not in node_set or target not in node_set:
            return None
        neighbours: dict[Point, list[Point]] = defaultdict(list)
        for y in y_values:
            row = [Point(x, y) for x in x_values if Point(x, y) in node_set]
            for first, second in zip(row, row[1:]):
                neighbours[first].append(second)
                neighbours[second].append(first)
        for x in x_values:
            column = [Point(x, y) for y in y_values if Point(x, y) in node_set]
            for first, second in zip(column, column[1:]):
                neighbours[first].append(second)
                neighbours[second].append(first)

        def valid_edge(first: Point, second: Point) -> tuple[bool, int]:
            if _points_close(first, second):
                return False, 0
            if any(
                _segment_enters_open_bbox(first, second, obstacle.bounds)
                for obstacle in relevant_obstacles
            ):
                return False, 0
            overlap = sum(
                _segment_overlap_length(first, second, segment.start, segment.end)
                for segment in local_occupied
                if segment.path != source_path
            )
            if overlap > ORTHOGONAL_TOLERANCE:
                return False, 0
            crossings = sum(
                1
                for segment in local_occupied
                if segment.path != source_path
                and _proper_perpendicular_crossing(
                    first,
                    second,
                    segment.start,
                    segment.end,
                )
            )
            return True, crossings

        initial_path = (start,)
        if source_direction is not None:
            if not valid_edge(start, first_stub)[0]:
                return None
            initial_path = (start, first_stub)
        elif not _points_close(start, first_stub):
            if valid_edge(start, first_stub)[0]:
                initial_path = (start, first_stub)
            else:
                first_stub = start
        search_start = first_stub
        initial_length = _point_distance(start, first_stub)
        initial_bends = 0
        initial_crossings = (
            valid_edge(start, first_stub)[1]
            if not _points_close(start, first_stub)
            else 0
        )
        queue: list[tuple[float, int, int, tuple[tuple[float, float], ...], Point, str | None, tuple[Point, ...]]] = []
        heapq.heappush(
            queue,
            (
                initial_length,
                initial_bends,
                initial_crossings,
                tuple((point.x, point.y) for point in initial_path),
                search_start,
                source_direction,
                initial_path,
            ),
        )
        best: dict[tuple[Point, str | None], tuple[float, int, int, tuple[tuple[float, float], ...]]] = {}
        while queue:
            length, bends, crossings, path_key, current, incoming, path = heapq.heappop(queue)
            state_key = (current, incoming)
            previous_best = best.get(state_key)
            score = (length, bends, crossings, path_key)
            if previous_best is not None and score > previous_best:
                continue
            best[state_key] = score
            if current == target:
                if target_direction is not None and len(path) >= 2:
                    if _signed_direction(path[-1], path[-2]) != _opposite_signed_direction(target_direction):
                        continue
                return _merge_monotonic_collinear(path)
            for neighbour in sorted(neighbours[current], key=lambda point: (point.x, point.y)):
                direction = _signed_direction(current, neighbour)
                if direction is None:
                    continue
                if incoming is None and source_direction is not None and direction != source_direction:
                    continue
                if target_direction is not None and neighbour == target and direction != _opposite_signed_direction(target_direction):
                    continue
                okay, added_crossings = valid_edge(current, neighbour)
                if not okay:
                    continue
                added_length = _point_distance(current, neighbour)
                new_bends = bends + int(incoming is not None and direction != incoming)
                new_length = length + added_length
                new_crossings = crossings + added_crossings
                new_path = path + (neighbour,)
                new_key = tuple((point.x, point.y) for point in new_path)
                new_score = (new_length, new_bends, new_crossings, new_key)
                existing = best.get((neighbour, direction))
                if existing is None or new_score < existing:
                    heapq.heappush(
                        queue,
                        (
                            new_length,
                            new_bends,
                            new_crossings,
                            new_key,
                            neighbour,
                            direction,
                            new_path,
                        )
                    )
        return None

    def _plan_candidate_routes(
        self,
        discovery: DefectDiscovery,
    ) -> tuple[tuple[RouteOption, ...], tuple[DefectReportItem, ...]]:
        primitives = tuple(self._electrical_primitives())
        by_path = {item.path: item for item in primitives}
        station_boxes = self._station_boxes()
        device_obstacles = self._device_route_obstacles()
        occupied = tuple(
            _OccupiedSegment(primitive.path, start, end)
            for primitive in primitives
            for start, end in zip(primitive.world_points, primitive.world_points[1:])
            if not _points_close(start, end)
        )
        options: list[RouteOption] = []
        failures: list[DefectReportItem] = []
        segment_length_p25 = self._source_segment_length_p25(list(primitives))
        # Full sparse-grid A* is intentionally a bounded fallback.  Most
        # candidates use the constant-time two-segment route; only a small
        # deterministic prefix receives the expensive obstacle detour search.
        grid_budget = 16
        candidate_rank_by_key: dict[str, int] = {}
        grouped_intents: dict[EndpointKey, list[CandidateIntent]] = defaultdict(list)
        for intent in discovery.candidates:
            grouped_intents[intent.endpoint.key].append(intent)
        for endpoint_key, intents in grouped_intents.items():
            ordered = sorted(
                intents,
                key=lambda item: (
                    0 if item.evidence.value == "A" else 1,
                    item.semantic_rank,
                    item.distance,
                    item.key,
                ),
            )
            for rank, intent in enumerate(ordered):
                candidate_rank_by_key[intent.key] = rank

        for intent in discovery.candidates:
            primitive = by_path.get(intent.endpoint.key.path)
            if primitive is None or len(primitive.world_points) < 2:
                failures.append(
                    DefectReportItem(
                        intent.endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.NO_ORTHOGONAL_PATH,
                        (intent.target.key,),
                    )
                )
                continue
            allowed_station = intent.target.station_id
            obstacles = tuple(
                _RouteObstacle(
                    key=f"station:{station.station_object_id}",
                    bounds=_expanded_bbox(station.bounds, STATION_ROUTE_CLEARANCE),
                    kind="station",
                    object_ids=station.object_ids,
                )
                for station in station_boxes
                if station.station_object_id != allowed_station
            ) + tuple(
                obstacle
                for obstacle in device_obstacles
                if not (intent.target.object_ids & obstacle.object_ids)
            )
            occupied_for_candidate = tuple(
                segment for segment in occupied if segment.path != primitive.path
            )
            connector = self._plan_sparse_orthogonal_route(
                Point(*intent.endpoint.point),
                Point(*intent.target.point),
                intent.endpoint.outward_direction,
                intent.target.outward_direction,
                obstacles,
                occupied_for_candidate,
                primitive.path,
                allow_grid=(
                    candidate_rank_by_key.get(intent.key, 0) == 0
                    and grid_budget > 0
                ),
                segment_length_p25=segment_length_p25,
            )
            if candidate_rank_by_key.get(intent.key, 0) == 0 and grid_budget > 0:
                grid_budget -= 1
            if connector is None:
                failures.append(
                    DefectReportItem(
                        intent.endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.NO_ORTHOGONAL_PATH,
                        (intent.target.key,),
                    )
                )
                continue
            original = primitive.world_points
            if intent.endpoint.key.side is EndpointSide.END:
                if len(original) >= 2 and _points_close(
                    Point(*intent.target.point), original[-2]
                ):
                    full_points = tuple(original[:-2]) + (Point(*intent.target.point),)
                else:
                    full_points = tuple(original[:-1]) + connector
            else:
                if len(original) >= 2 and _points_close(
                    Point(*intent.target.point), original[1]
                ):
                    full_points = (Point(*intent.target.point),) + tuple(original[2:])
                else:
                    full_points = tuple(reversed(connector)) + tuple(original[1:])
            full_points = tuple(_merge_monotonic_collinear(full_points))
            if len(full_points) < 2 or any(
                _points_close(first, second)
                for first, second in zip(full_points, full_points[1:])
            ):
                failures.append(
                    DefectReportItem(
                        intent.endpoint,
                        DefectKind.UNRESOLVED_BREAK,
                        ReasonCode.GEOMETRY_UNSAFE,
                        (intent.target.key,),
                    )
                )
                continue
            options.append(
                RouteOption(
                    candidate_key=intent.key,
                    points=tuple((point.x, point.y) for point in full_points),
                    length=_points_route_length(connector),
                    bends=_points_route_bends(connector),
                    crossings=sum(
                        1
                        for segment in occupied_for_candidate
                        for first, second in zip(connector, connector[1:])
                        if _proper_perpendicular_crossing(
                            first,
                            second,
                            segment.start,
                            segment.end,
                        )
                    ),
                )
            )
        return tuple(sorted(options, key=lambda item: item.candidate_key)), tuple(
            sorted(failures, key=lambda item: item.endpoint.key)
        )

    def _apply_endpoint_repair(
        self,
        decision: RepairDecision,
        primitives: dict[tuple[int, ...], _Primitive] | None = None,
    ) -> None:
        if primitives is None:
            primitives = {
                item.path: item for item in self._electrical_primitives()
            }
        primitive = primitives.get(decision.endpoint.key.path)
        if primitive is None:
            raise ValueError("断线修复目标线路已不存在")
        if decision.route_points:
            route_points = tuple(Point(x, y) for x, y in decision.route_points)
            if len(route_points) < 2:
                raise ValueError("断线修复清单包含无效正交路径")
            self._set_world_points(primitive, route_points)
            primitives[primitive.path] = replace(
                primitive,
                world_points=route_points,
            )
            return
        points = list(primitive.world_points)
        index = 0 if decision.endpoint.key.side is EndpointSide.START else -1
        if not _points_close(points[index], Point(*decision.old_point)):
            raise ValueError("断线修复前端点与修复清单不一致")
        points[index] = Point(*decision.new_point)
        self._set_world_points(primitive, points)
        if primitives is not None:
            primitives[primitive.path] = replace(
                primitive,
                world_points=tuple(points),
            )

    def _set_endpoint_world_point(
        self,
        key: EndpointKey,
        point: Point,
    ) -> None:
        primitives = {item.path: item for item in self._electrical_primitives()}
        primitive = primitives.get(key.path)
        if primitive is None or len(primitive.world_points) < 2:
            raise ValueError("断线修正回滚时线路已不存在")
        points = list(primitive.world_points)
        points[0 if key.side is EndpointSide.START else -1] = point
        self._set_world_points(primitive, points)

    def _repair_is_geometry_safe(
        self,
        before_root: etree._Element,
        after_root: etree._Element,
        decision: RepairDecision,
        *,
        before_primitives: dict[tuple[int, ...], _Primitive] | None = None,
        before_contacts: frozenset[tuple[int, ...]] | None = None,
        after_primitives: dict[tuple[int, ...], _Primitive] | None = None,
        device_anchors: tuple[AnchorRecord, ...] | None = None,
        station_boxes: tuple[_StationBox, ...] | None = None,
    ) -> bool:
        current_primitives = after_primitives or {
            item.path: item for item in self._electrical_primitives()
        }
        after_primitives = current_primitives
        current = current_primitives.get(decision.endpoint.key.path)
        if current is None or len(current.world_points) < 2:
            return False
        endpoint_index = 0 if decision.endpoint.key.side is EndpointSide.START else -1
        if not _points_close(
            current.world_points[endpoint_index],
            Point(*decision.new_point),
        ):
            return False
        if len(_zero_length_segment_keys(current.world_points)) > len(
            self._layout_zero_length_segments.get(current.path, ())
        ):
            return False
        if decision.route_points:
            expected_route = tuple(Point(x, y) for x, y in decision.route_points)
            if not _routes_close(expected_route, current.world_points):
                return False
            source_direction = decision.endpoint.outward_direction
            if source_direction is not None and len(current.world_points) >= 2:
                if decision.endpoint.key.side is EndpointSide.START:
                    actual = _signed_direction(
                        current.world_points[0], current.world_points[1]
                    )
                    if actual != _opposite_signed_direction(source_direction):
                        return False
                else:
                    actual = _signed_direction(
                        current.world_points[-2], current.world_points[-1]
                    )
                    if actual != source_direction:
                        return False
            target_direction = decision.target.outward_direction
            if target_direction is not None:
                if decision.endpoint.key.side is EndpointSide.START:
                    actual = _signed_direction(
                        current.world_points[0], current.world_points[1]
                    )
                    expected_target_direction = target_direction
                else:
                    actual = _signed_direction(
                        current.world_points[-1], current.world_points[-2]
                    )
                    expected_target_direction = _opposite_signed_direction(
                        target_direction
                    )
                if actual != expected_target_direction:
                    return False

            fixed_stations = station_boxes or self._station_boxes()
            target_station = decision.target.station_id
            route_obstacles = tuple(
                station.bounds
                for station in fixed_stations
                if station.station_object_id != target_station
            ) + tuple(
                obstacle.bounds
                for obstacle in self._device_route_obstacles()
                if not (decision.target.object_ids & obstacle.object_ids)
            )
            if before_primitives is None:
                before_document = SvgDocument.from_bytes(
                    self.source_path,
                    etree.tostring(before_root, encoding="utf-8"),
                )
                before_primitives = {
                    item.path: item for item in before_document._electrical_primitives()
                }
            before_route_primitive = before_primitives.get(current.path)
            before_points = (
                before_route_primitive.world_points
                if before_route_primitive is not None
                else ()
            )
            # Compare against the pre-repair geometry.  Existing diagonal
            # segments and contacts are allowed to remain; only a newly
            # introduced obstacle penetration or collinear overlap rejects the
            # candidate.
            for obstacle in route_obstacles:
                before_hit = any(
                    _segment_intersects_bbox(start, end, obstacle)
                    for start, end in zip(before_points, before_points[1:])
                )
                after_hit = any(
                    _segment_intersects_bbox(start, end, obstacle)
                    for start, end in zip(
                        current.world_points,
                        current.world_points[1:],
                    )
                )
                if after_hit and not before_hit:
                    return False
            for path, other in current_primitives.items():
                if path == current.path:
                    continue
                before_other = before_primitives.get(path)
                before_overlap = (
                    _route_overlap(before_points, before_other.world_points)
                    if before_other is not None
                    else 0.0
                )
                after_overlap = _route_overlap(
                    current.world_points,
                    other.world_points,
                )
                if after_overlap > before_overlap + ORTHOGONAL_TOLERANCE:
                    return False

            before_route_contacts = _route_contact_paths(
                before_route_primitive,
                before_primitives,
            )
            new_route_contacts: set[tuple[int, ...]] = set()
            for path, other in current_primitives.items():
                if path == current.path:
                    continue
                for first, second in zip(current.world_points, current.world_points[1:]):
                    for other_start, other_end in zip(
                        other.world_points,
                        other.world_points[1:],
                    ):
                        if not _segments_touch_or_cross(
                            first,
                            second,
                            other_start,
                            other_end,
                        ):
                            continue
                        if _proper_perpendicular_crossing(
                            first,
                            second,
                            other_start,
                            other_end,
                        ):
                            continue
                        new_route_contacts.add(path)
            allowed_path = decision.target.target_path
            if any(
                path not in before_route_contacts and path != allowed_path
                for path in new_route_contacts
            ):
                return False
            return True
        if not _same_forward_ray(
            Point(*decision.endpoint.adjacent),
            Point(*decision.endpoint.point),
            Point(*decision.new_point),
        ):
            return False
        if decision.target.kind is AnchorKind.STATION_PORT:
            allowed_station = decision.target.station_id
        else:
            allowed_station = None
        fixed_stations = station_boxes or self._station_boxes()
        baseline_pairs = self._layout_station_clearance_pairs
        for path, station_id in _endpoint_station_pairs(
            current,
            fixed_stations,
            decision.endpoint.key.side,
        ):
            if (path, station_id) in baseline_pairs:
                continue
            if path == current.path and station_id == allowed_station:
                continue
            return False

        if before_primitives is None:
            before_document = SvgDocument.from_bytes(
                self.source_path,
                etree.tostring(before_root, encoding="utf-8"),
            )
            before_primitives = {
                item.path: item for item in before_document._electrical_primitives()
            }
        if before_contacts is None:
            before_contacts = _endpoint_contact_paths(
                before_primitives.get(current.path),
                before_primitives,
                decision.endpoint.key.side,
            )
        after_contacts = _endpoint_contact_paths(
            after_primitives.get(current.path),
            after_primitives,
            decision.endpoint.key.side,
        )
        allowed_path = decision.target.target_path
        if any(
            path not in before_contacts and path != allowed_path
            for path in after_contacts
        ):
            return False
        for anchor in device_anchors or self._device_terminal_anchors():
            if (
                anchor.key != decision.target.key
                and _points_close(
                    Point(*decision.new_point),
                    Point(*anchor.point),
                )
                and not (
                    anchor.object_ids & decision.target.object_ids
                    or anchor.glink_refs & decision.target.glink_refs
                )
            ):
                return False
        return True

    def _extract_semantic_attachments(
        self,
        primitives: list[_Primitive],
    ) -> tuple[_SemanticAttachment, ...]:
        """Bind Junction-layer business symbols to referenced touching routes."""

        primitive_ids = {
            primitive.path: _primitive_business_ids(primitive.element)
            for primitive in primitives
        }
        attachments: list[_SemanticAttachment] = []
        seen: set[tuple[str, tuple[int, ...], str, tuple[int, int]]] = set()
        for item in self._walk():
            element = item.element
            if (
                local_name(element.tag) != "use"
                or not _inside_layer(element, "Junction_Layer")
            ):
                continue
            owner = _nearest_group(element)
            psr_ids, glink_ids = _owner_reference_ids(owner)
            if not glink_ids:
                continue
            anchor_object_id = next(iter(sorted(psr_ids)), owner.get("id", ""))
            local_point = Point(
                parse_number(element.get("x")),
                parse_number(element.get("y")),
            )
            point = item.matrix.apply(local_point)
            for primitive in primitives:
                if not (glink_ids & primitive_ids[primitive.path]):
                    continue
                points = primitive.world_points
                if len(points) < 2:
                    continue
                if _points_close(point, points[0]):
                    position = "start"
                elif _points_close(point, points[-1]):
                    position = "end"
                elif _distance_along_route(point, points) is not None:
                    position = "interior"
                else:
                    continue
                key = (
                    anchor_object_id,
                    primitive.path,
                    position,
                    _point_key(point),
                )
                if key in seen:
                    continue
                seen.add(key)
                attachments.append(
                    _SemanticAttachment(
                        anchor_object_id=anchor_object_id,
                        point=point,
                        connection_ids=glink_ids,
                        path=primitive.path,
                        position=position,
                    )
                )
        return tuple(
            sorted(
                attachments,
                key=lambda item: (
                    item.anchor_object_id,
                    item.path,
                    item.position,
                    item.point.x,
                    item.point.y,
                ),
            )
        )

    def _station_boxes(self) -> tuple[_StationBox, ...]:
        walk_items = tuple(self._walk())
        result: list[_StationBox] = []
        for layer in self.root:
            if local_name(layer.tag) != "g" or layer.get("id") != "Substation_Layer":
                continue
            for owner in layer:
                if local_name(owner.tag) != "g":
                    continue
                psr_ids, glink_ids = _owner_reference_ids(owner)
                station_object_id = next(iter(sorted(psr_ids)), owner.get("id", ""))
                points: list[Point] = []
                for item in walk_items:
                    if item.element is not owner and not _is_descendant_of(
                        item.element,
                        owner,
                    ):
                        continue
                    local_points = _visible_primitive_points(item.element)
                    points.extend(item.matrix.apply(point) for point in local_points)
                bounds = BBox.from_points(points)
                if (
                    bounds is not None
                    and bounds.width > ORTHOGONAL_TOLERANCE
                    and bounds.height > ORTHOGONAL_TOLERANCE
                ):
                    result.append(
                        _StationBox(
                            station_object_id,
                            bounds,
                            psr_ids,
                            glink_ids,
                        )
                    )
        return tuple(result)

    def _station_owner_transform_paths(self) -> tuple[tuple[int, ...], ...]:
        """Return direct station-owner paths whose transform may be translated.

        Only direct children of ``Substation_Layer`` are authorised.  This is
        deliberately narrower than allowing arbitrary transforms so the
        semantic fingerprint still protects every unrelated SVG group.
        """

        paths: list[tuple[int, ...]] = []
        for item in self._walk():
            layer = item.element
            if local_name(layer.tag) != "g" or layer.get("id") != "Substation_Layer":
                continue
            for index, owner in enumerate(layer):
                if local_name(owner.tag) != "g":
                    continue
                psr_ids, _ = _owner_reference_ids(owner)
                if not psr_ids and not owner.get("id"):
                    continue
                paths.append(item.path + (index,))
        return tuple(sorted(set(paths)))

    def _station_frames(self) -> tuple[StationFrame, ...]:
        """Extract the actual station room outline for station-local routing.

        The legacy ``_station_boxes`` intentionally keeps its broad bounding-box
        behavior for the old global layout.  The station-local feature uses a
        stricter frame: a visible rectangular ``rect`` or closed polygon/polyline
        in the station owner group.  Text and outgoing lines therefore cannot
        enlarge the room obstacle.
        """

        if self.format_kind == "single_line":
            parsed = parse_single_line_document(self.root)
            self._station_snapshot_warnings = ()
            return tuple(
                StationFrame(
                    key=f"station:{room.room_id}",
                    station_id=room.room_id,
                    room_bounds=room.bounds,
                    member_bounds=room.bounds,
                    object_ids=frozenset({room.room_id}),
                    glink_refs=frozenset(),
                    source_path=room.frame_path,
                )
                for room in parsed.rooms
            )

        walk_items = tuple(self._walk())
        by_element = {item.element: item for item in walk_items}
        frames: list[StationFrame] = []
        warnings: list[str] = []
        for layer in self.root:
            if local_name(layer.tag) != "g" or layer.get("id") != "Substation_Layer":
                continue
            for owner in layer:
                if local_name(owner.tag) != "g":
                    continue
                psr_ids, glink_ids = _owner_reference_ids(owner)
                station_id = next(iter(sorted(psr_ids)), owner.get("id", ""))
                if not station_id:
                    warnings.append("站房组缺少 ObjectID，已跳过站内优化")
                    continue
                room_candidates: list[tuple[float, tuple[int, ...], BBox]] = []
                member_points: list[Point] = []
                for element in owner.iter():
                    item = by_element.get(element)
                    if item is None or _element_is_hidden(element):
                        continue
                    visible = _visible_primitive_points(element)
                    if visible:
                        member_points.extend(item.matrix.apply(point) for point in visible)
                    name = local_name(element.tag)
                    if name not in {"rect", "polygon", "polyline"}:
                        continue
                    if _inside_layer(element, "ConnLine_Layer"):
                        continue
                    points = tuple(item.matrix.apply(point) for point in visible)
                    bounds = BBox.from_points(points)
                    if bounds is None or bounds.width <= ORTHOGONAL_TOLERANCE or bounds.height <= ORTHOGONAL_TOLERANCE:
                        continue
                    if name == "polygon":
                        # SVG ``polygon`` is implicitly closed; the first
                        # point is not required to be repeated in ``points``.
                        if len(points) < 3:
                            continue
                    elif name == "polyline":
                        if len(points) < 4 or not _points_close(points[0], points[-1]):
                            continue
                    room_candidates.append((bounds.width * bounds.height, item.path, bounds))
                member_bounds = BBox.from_points(member_points)
                if member_bounds is None or not room_candidates:
                    warnings.append(f"站房 {station_id} 没有可靠矩形房框，已跳过")
                    continue
                # Prefer the smallest candidate that contains the station
                # members.  This avoids treating a decorative outer canvas as
                # the room while still selecting the actual outer frame when
                # inner bus/partition rectangles are present.
                containing = [
                    candidate
                    for candidate in room_candidates
                    if all(
                        _point_inside_bbox(point, candidate[2])
                        for point in member_points
                    )
                ]
                selected_candidates = containing or room_candidates
                selected_candidates.sort(key=lambda item: (item[0], item[1]))
                _, room_path, room_bounds = selected_candidates[0]
                frames.append(
                    StationFrame(
                        key=f"station:{station_id}",
                        station_id=station_id,
                        room_bounds=(room_bounds.min_x, room_bounds.min_y, room_bounds.max_x, room_bounds.max_y),
                        member_bounds=(member_bounds.min_x, member_bounds.min_y, member_bounds.max_x, member_bounds.max_y),
                        object_ids=psr_ids or frozenset({station_id}),
                        glink_refs=glink_ids,
                        source_path=room_path,
                    )
                )
        self._station_snapshot_warnings = tuple(sorted(set(warnings)))
        return tuple(sorted(frames, key=lambda item: (item.station_id, item.source_path)))

    def _station_routing_snapshot(self) -> StationRoutingSnapshot:
        """Create a complete world-coordinate snapshot for station-local routing."""

        frames = self._station_frames()
        primitives = tuple(self._electrical_primitives())
        frame_by_id = {frame.station_id: frame for frame in frames}
        walk_items = {item.path: item for item in self._walk()}
        anchors: list[StationRoutingAnchor] = []
        anchor_paths: dict[tuple[int, ...], list[StationRoutingAnchor]] = defaultdict(list)

        for anchor in self._device_terminal_anchors() + self._junction_anchors():
            point = (anchor.point[0], anchor.point[1])
            for frame in frames:
                if _point_inside_station(point, BBox(*frame.room_bounds)):
                    kind = (
                        StationAnchorKind.DEVICE_TERMINAL
                        if anchor.kind is AnchorKind.DEVICE_TERMINAL
                        else StationAnchorKind.JUNCTION
                    )
                    converted = StationRoutingAnchor(
                        key=anchor.key,
                        kind=kind,
                        point=point,
                        station_id=frame.station_id,
                        path=anchor.target_path or (),
                        object_ids=anchor.object_ids,
                        glink_refs=anchor.glink_refs,
                        outward_direction=anchor.outward_direction,
                    )
                    anchors.append(converted)
                    anchor_paths[converted.path].append(converted)

        for attachment in self._semantic_attachments:
            point = (attachment.point.x, attachment.point.y)
            for frame in frames:
                if _point_inside_station(point, BBox(*frame.room_bounds)):
                    converted = StationRoutingAnchor(
                        key=f"attachment:{attachment.anchor_object_id}:{attachment.path}:{attachment.position}",
                        kind=StationAnchorKind.BUS_CONTACT,
                        point=point,
                        station_id=frame.station_id,
                        path=attachment.path,
                        object_ids=frozenset({attachment.anchor_object_id}),
                        glink_refs=attachment.connection_ids,
                    )
                    anchors.append(converted)
                    anchor_paths[converted.path].append(converted)

        for primitive in primitives:
            psr_ids, glink_ids = self._reference_sets(primitive.element)
            for frame in frames:
                inside_indices = [
                    index
                    for index, point in enumerate(primitive.world_points)
                    if _point_inside_station((point.x, point.y), BBox(*frame.room_bounds))
                ]
                if not inside_indices:
                    continue
                for side, index in (("start", 0), ("end", -1)):
                    point = primitive.world_points[index]
                    if not _point_inside_station((point.x, point.y), BBox(*frame.room_bounds)):
                        continue
                    key = f"line-end:{frame.station_id}:{primitive.path}:{side}"
                    converted = StationRoutingAnchor(
                        key=key,
                        kind=StationAnchorKind.EXTERNAL_FIXED,
                        point=(point.x, point.y),
                        station_id=frame.station_id,
                        path=primitive.path,
                        object_ids=psr_ids,
                        glink_refs=glink_ids,
                    )
                    anchors.append(converted)
                    anchor_paths[primitive.path].append(converted)

        anchor_keys_by_path: dict[tuple[int, ...], tuple[str, ...]] = {}
        for path, values in anchor_paths.items():
            primitive = next((item for item in primitives if item.path == path), None)
            if primitive is None:
                continue
            anchor_keys_by_path[path] = tuple(
                value.key
                for value in sorted(
                    values,
                    key=lambda value: (
                        _distance_along_route(Point(*value.point), primitive.world_points) or 0.0,
                        value.key,
                    ),
                )
            )

        bus_paths: set[tuple[int, ...]] = set()
        for primitive in primitives:
            owner = _nearest_group(primitive.element)
            owner_id = (owner.get("id", "") if owner is not None else "").casefold()
            _, psr_type = _owner_psr_identity(owner) or ("", "")
            if "bus" in owner_id or "bus" in psr_type.casefold() or "母线" in psr_type:
                bus_paths.add(primitive.path)

        lines = tuple(
            StationLine(
                path=primitive.path,
                svg_id=primitive.element.get("id", _path_text(primitive.path)),
                points=tuple((point.x, point.y) for point in primitive.world_points),
                object_ids=self._reference_sets(primitive.element)[0],
                glink_refs=self._reference_sets(primitive.element)[1],
                anchor_keys=anchor_keys_by_path.get(primitive.path, ()),
                rigid_bus=primitive.path in bus_paths,
                document_order=index,
            )
            for index, primitive in enumerate(primitives)
        )
        obstacles: list[StationObstacle] = []
        for frame in frames:
            obstacles.append(
                StationObstacle(
                    key=f"station:{frame.station_id}",
                    kind=StationObstacleKind.UNRELATED_STATION,
                    bounds=frame.room_bounds,
                    station_id=frame.station_id,
                )
            )
        symbols = _symbol_elements_by_id(self.root)
        for profile in self._device_symbol_profiles():
            item = walk_items.get(profile.path)
            if item is None:
                continue
            boxes: list[BBox] = []
            _collect_visible_boxes(profile.use, item.matrix, symbols, frozenset(), boxes)
            box = BBox.from_points(
                point
                for bounds in boxes
                for point in (
                    Point(bounds.min_x, bounds.min_y),
                    Point(bounds.max_x, bounds.min_y),
                    Point(bounds.max_x, bounds.max_y),
                    Point(bounds.min_x, bounds.max_y),
                )
            )
            if box is None:
                continue
            for frame in frames:
                if _box_inside(BBox(*frame.room_bounds), box):
                    obstacles.append(
                        StationObstacle(
                            key=f"device:{profile.owner_object_id}",
                            kind=StationObstacleKind.DEVICE,
                            bounds=(box.min_x, box.min_y, box.max_x, box.max_y),
                            station_id=frame.station_id,
                        )
                    )
                    break
        return StationRoutingSnapshot(
            stations=frames,
            lines=lines,
            anchors=tuple(sorted(anchors, key=lambda item: (item.station_id, item.path, item.key))),
            obstacles=tuple(sorted(obstacles, key=lambda item: item.key)),
            clearance=STATION_ROUTE_CLEARANCE,
            preflight_skips=tuple(
                StationSkip(None, None, StationIssueCode.STATION_FRAME_AMBIGUOUS, warning)
                for warning in self._station_snapshot_warnings
            ),
        )

    def _station_owner_paths(self) -> dict[str, tuple[int, ...]]:
        """Map station ObjectID to its direct owner-group XML path."""

        result: dict[str, tuple[int, ...]] = {}
        for item in self._walk():
            layer = item.element
            if local_name(layer.tag) != "g" or layer.get("id") != "Substation_Layer":
                continue
            for index, owner in enumerate(layer):
                if local_name(owner.tag) != "g":
                    continue
                psr_ids, _ = _owner_reference_ids(owner)
                station_id = next(iter(sorted(psr_ids)), owner.get("id", ""))
                if station_id:
                    result.setdefault(station_id, item.path + (index,))
        return result

    def _station_port_stub_end(
        self,
        primitive: _Primitive,
        station: _StationBox,
        port: Point,
    ) -> Point:
        """Find the first source point outside a station's bottom boundary."""

        for first, second in zip(primitive.world_points, primitive.world_points[1:]):
            if abs(first.x - second.x) > AXIS_ALIGNMENT_TOLERANCE:
                continue
            if not (
                min(first.y, second.y) - ORTHOGONAL_TOLERANCE
                <= station.bounds.max_y
                <= max(first.y, second.y) + ORTHOGONAL_TOLERANCE
            ):
                continue
            if max(first.y, second.y) <= station.bounds.max_y + ORTHOGONAL_TOLERANCE:
                continue
            outside = second if second.y > station.bounds.max_y else first
            if outside.y > station.bounds.max_y + ORTHOGONAL_TOLERANCE:
                return outside
        return Point(port.x, port.y + max(STATION_ROUTE_CLEARANCE, 1.0))

    def _extract_station_route_constraints(
        self,
        primitives: list[_Primitive],
    ) -> tuple[_StationRouteConstraint, ...]:
        station_boxes = self._station_boxes()
        constraints: list[_StationRouteConstraint] = []
        for primitive in primitives:
            station_ids = tuple(
                station.station_object_id
                for station in station_boxes
                if _route_intersects_bbox(primitive.world_points, station.bounds)
            )
            if station_ids:
                constraints.append(
                    _StationRouteConstraint(
                        primitive.path,
                        tuple(sorted(station_ids)),
                        primitive.world_points,
                    )
                )
        return tuple(sorted(constraints, key=lambda item: item.path))

    def _station_clearance_pairs(
        self,
        primitives: list[_Primitive],
    ) -> frozenset[tuple[tuple[int, ...], str]]:
        station_boxes = self._station_boxes()
        pairs: set[tuple[tuple[int, ...], str]] = set()
        for primitive in primitives:
            if len(primitive.world_points) < 2:
                continue
            obstacles = _station_obstacle_boxes(primitive, station_boxes)
            for station, obstacle in zip(station_boxes, obstacles):
                if _route_intersects_bbox(primitive.world_points, obstacle):
                    pairs.add((primitive.path, station.station_object_id))
        return frozenset(pairs)

    def _unsupported_primitive_count(self) -> int:
        return sum(
            1
            for item in self._walk()
            if item.in_line_layer and local_name(item.element.tag) in {"path", "polygon"}
        )

    def _simplify_logical_routes(
        self,
        frozen_paths: set[tuple[int, ...]],
        protected_paths: set[tuple[int, ...]] | None = None,
    ) -> tuple[_SimplificationStats, tuple[_ChainConstraint, ...]]:
        primitives = list(self._electrical_primitives())
        by_path = {primitive.path: primitive for primitive in primitives}
        station_boxes = self._station_boxes()
        references = {
            primitive.path: _primitive_glink_references(primitive.element)
            for primitive in primitives
        }
        bends_before = sum(_bend_count(item.world_points) for item in primitives)
        segments_before = sum(_nonzero_segment_count(item.world_points) for item in primitives)

        protected_contacts = _find_protected_contacts(primitives, references)
        protected_contacts = _merge_semantic_contacts(
            protected_contacts,
            self._semantic_attachments,
            by_path,
        )
        semantic_paths = {
            attachment.path for attachment in self._semantic_attachments
        }
        blocked_paths = (
            set(protected_contacts)
            | semantic_paths
            | frozen_paths
            | (protected_paths or set())
        )
        chains, node_degrees = _build_logical_chains(
            primitives,
            references,
            blocked_paths,
        )

        constraints: list[_ChainConstraint] = []
        optimized_chains = 0
        skipped_chains = 0

        # Station members and their boundary-crossing exit stubs are rigid.
        # Excluding them from the usable graph also turns the adjacent external
        # route endpoint into a fixed chain terminal.
        for path in sorted(frozen_paths):
            primitive = by_path[path]
            original = primitive.world_points
            constraints.append(
                _ChainConstraint(
                    members=(_ChainMember(path, False),),
                    anchors=tuple(original),
                    start_direction=(
                        _signed_direction(original[0], original[1])
                        if len(original) >= 2
                        else None
                    ),
                    end_direction=(
                        _signed_direction(original[-1], original[-2])
                        if len(original) >= 2
                        else None
                    ),
                )
            )
            skipped_chains += 1

        # A primitive containing an interior branch contact is simplified in
        # independent anchor-to-anchor intervals.  It is intentionally not
        # contracted across IDs because doing so could move the branch node.
        for path in sorted(blocked_paths - frozen_paths):
            primitive = by_path[path]
            original = _insert_route_anchors(
                primitive.world_points,
                protected_contacts.get(path, ()),
            )
            anchors = (
                original[0],
                *tuple(
                    _snap_point_to_route(contact, original)
                    for _, contact in protected_contacts.get(path, ())
                ),
                original[-1],
            )
            anchors = _deduplicate_points(anchors)
            fallback_start_direction = _signed_direction(
                original[0], original[1]
            )
            fallback_end_direction = _signed_direction(
                original[-1], original[-2]
            )
            if path in (protected_paths or set()):
                # A topology repair has already chosen and validated the
                # endpoint route.  Do not let a stale Junction attachment
                # direction overwrite that route's actual terminal direction
                # during the later orthogonal simplification pass.
                start_direction = fallback_start_direction
                end_direction = fallback_end_direction
            else:
                start_direction = self._semantic_endpoint_directions.get(
                    (path, 0),
                    fallback_start_direction,
                )
                end_direction = self._semantic_endpoint_directions.get(
                    (path, 1),
                    fallback_end_direction,
                )
            obstacles = _station_obstacle_boxes(primitive, station_boxes)
            allowed_obstacles = _route_obstacle_indices(original, obstacles)

            simplified: list[Point] = []
            for interval_index, (start, end) in enumerate(zip(anchors, anchors[1:])):
                interval = _route_interval(original, start, end)
                candidate = _simplify_route(
                    interval,
                    start_direction if interval_index == 0 else None,
                    end_direction if interval_index == len(anchors) - 2 else None,
                    obstacles,
                    allowed_obstacles,
                )
                if simplified:
                    simplified.extend(candidate[1:])
                else:
                    simplified.extend(candidate)
            simplified_points = _merge_monotonic_collinear(simplified, anchors)
            if len(simplified_points) < 2:
                simplified_points = original
            changed = not _routes_close(original, simplified_points)
            if changed:
                self._set_world_points(primitive, simplified_points)
                optimized_chains += 1
            else:
                skipped_chains += 1
            constraints.append(
                _ChainConstraint(
                    members=(_ChainMember(path, False),),
                    anchors=tuple(anchors),
                    start_direction=start_direction,
                    end_direction=end_direction,
                )
            )

        for members, start_node, end_node in chains:
            oriented_parts: list[tuple[Point, ...]] = []
            weights: list[float] = []
            for member in members:
                points = by_path[member.path].world_points
                oriented = tuple(reversed(points)) if member.reversed else points
                oriented_parts.append(oriented)
                weights.append(max(_polyline_length(oriented), ORTHOGONAL_TOLERANCE))
            original = _combine_routes(oriented_parts)
            if len(original) < 2:
                skipped_chains += 1
                constraints.append(
                    _ChainConstraint(tuple(members), tuple(original), None, None)
                )
                continue

            start_direction = (
                _signed_direction(original[0], original[1])
                if node_degrees.get(start_node, 0) == 1
                else None
            )
            end_direction = (
                _signed_direction(original[-1], original[-2])
                if node_degrees.get(end_node, 0) == 1
                else None
            )
            max_stroke_width = max(
                _inherited_presentation_number(
                    by_path[member.path].element,
                    "stroke-width",
                    0.1,
                )
                for member in members
            )
            obstacles = _station_obstacle_boxes_for_stroke(
                station_boxes,
                max_stroke_width,
            )
            allowed_obstacles = _route_obstacle_indices(original, obstacles)
            simplified = _simplify_route(
                original,
                start_direction,
                end_direction,
                obstacles,
                allowed_obstacles,
            )
            changed = not _routes_close(original, simplified)
            if changed:
                assigned = _split_route_by_weights(simplified, weights)
                for member, assigned_points in zip(members, assigned):
                    output_points = (
                        tuple(reversed(assigned_points))
                        if member.reversed
                        else assigned_points
                    )
                    self._set_world_points(by_path[member.path], output_points)
                optimized_chains += 1
            else:
                skipped_chains += 1
            constraints.append(
                _ChainConstraint(
                    members=tuple(members),
                    anchors=(original[0], original[-1]),
                    start_direction=start_direction,
                    end_direction=end_direction,
                )
            )

        current = list(self._electrical_primitives())
        bends_after = sum(_bend_count(item.world_points) for item in current)
        segments_after = sum(_nonzero_segment_count(item.world_points) for item in current)
        if bends_after > bends_before:
            raise ValueError(
                f"线路简化使转折数从 {bends_before} 增加到 {bends_after}，已拒绝结果"
            )
        return (
            _SimplificationStats(
                bends_before=bends_before,
                bends_after=bends_after,
                segments_before=segments_before,
                segments_after=segments_after,
                optimized_chains=optimized_chains,
                skipped_chains=skipped_chains,
            ),
            tuple(constraints),
        )

    def _semantic_snapshot(
        self,
        authorized_geometry_paths: frozenset[tuple[int, ...]] | None = None,
        *,
        authorize_layout_colors: bool = False,
    ) -> tuple[tuple[object, ...], ...]:
        rows: list[tuple[object, ...]] = []
        device_use_paths = getattr(self, "_source_device_use_paths", frozenset())
        electrical_color_paths = getattr(
            self,
            "_source_electrical_color_paths",
            frozenset(),
        )
        station_frame_paths = getattr(
            self,
            "_source_station_frame_paths",
            frozenset(),
        )
        text_color_paths = getattr(
            self,
            "_source_text_color_paths",
            frozenset(),
        )
        layout_stroke_paths = getattr(
            self,
            "_source_layout_stroke_paths",
            frozenset(),
        )
        duplicate_text_paths = getattr(
            self,
            "_source_duplicate_text_paths",
            frozenset(),
        )
        device_fill_paths = getattr(
            self,
            "_source_device_black_fill_paths",
            frozenset(),
        )
        authorized_paths = authorized_geometry_paths or frozenset()
        hidden_auxiliary_paths = frozenset(
            getattr(self, "_global_hidden_auxiliary_paths", ())
        )
        for item in self._walk():
            name = local_name(item.element.tag)
            is_electrical_line = item.in_line_layer and name in {"line", "polyline"}
            parent = item.element.getparent()
            grandparent = parent.getparent() if parent is not None else None
            is_single_line_route = (
                name in {"path", "polyline"}
                and parent is not None
                and local_name(parent.tag) == "g"
                and bool(parent.get("data-edge-id"))
                and grandparent is not None
                and local_name(grandparent.tag) == "g"
                and grandparent.get("id") == "edges"
            )
            is_mutable_text = (
                name == "text" and item.path in self._source_text_member_paths
            )
            is_background_rect = _is_background_rectangle(
                self.root,
                item.element,
            )
            is_electrical_color = (
                authorize_layout_colors and item.path in electrical_color_paths
            )
            is_station_frame_color = (
                authorize_layout_colors and item.path in station_frame_paths
            )
            is_text_color = authorize_layout_colors and item.path in text_color_paths
            is_background_color = authorize_layout_colors and is_background_rect
            is_layout_stroke = (
                authorize_layout_colors and item.path in layout_stroke_paths
            )
            is_duplicate_text = (
                authorize_layout_colors and item.path in duplicate_text_paths
            )
            is_device_fill = (
                authorize_layout_colors and item.path in device_fill_paths
            )
            authorized_presentation_properties: set[str] = set()
            if is_electrical_color or is_station_frame_color:
                authorized_presentation_properties.add("stroke")
            if is_text_color or is_background_color:
                authorized_presentation_properties.update({"fill", "stroke"})
            if is_layout_stroke:
                authorized_presentation_properties.add("stroke-width")
            if is_duplicate_text:
                authorized_presentation_properties.add("fill-opacity")
            if is_device_fill:
                authorized_presentation_properties.add("fill")
            tag_token = (
                "{single-line-route-primitive}"
                if is_single_line_route
                else "{electrical-line-primitive}"
                if is_electrical_line
                else item.element.tag
            )
            projected_attributes: list[tuple[str, object]] = []
            for attribute, value in item.element.attrib.items():
                attribute_name = local_name(attribute)
                if (
                    attribute_name == "transform"
                    and item.path in authorized_paths
                ):
                    continue
                if is_electrical_line and attribute_name in COORDINATE_ATTRIBUTES:
                    continue
                if is_single_line_route and attribute_name in {"d", "points"}:
                    continue
                if is_electrical_line and attribute_name == "stroke-width":
                    continue
                if (
                    item.path in hidden_auxiliary_paths
                    and attribute_name == "display"
                ):
                    continue
                if attribute_name in authorized_presentation_properties:
                    continue
                if is_mutable_text and attribute_name in TEXT_COORDINATE_ATTRIBUTES:
                    continue
                if item.path == () and attribute_name in ROOT_CANVAS_ATTRIBUTES:
                    continue
                if (
                    is_background_rect
                    and attribute_name in BACKGROUND_COORDINATE_ATTRIBUTES
                ):
                    continue
                if (
                    item.path in device_use_paths
                    and attribute_name in MUTABLE_USE_ATTRIBUTES
                ):
                    continue
                if attribute_name == "style" and (
                    is_electrical_line or authorized_presentation_properties
                ):
                    ignored_style_properties = set(
                        authorized_presentation_properties
                    )
                    if is_electrical_line:
                        ignored_style_properties.add("stroke-width")
                    protected_style = _style_without_properties(
                        value,
                        frozenset(ignored_style_properties),
                    )
                    if protected_style:
                        projected_attributes.append((attribute, protected_style))
                else:
                    projected_attributes.append((attribute, value))
            attributes = tuple(sorted(projected_attributes, key=lambda pair: pair[0]))
            rows.append(
                (
                    item.path,
                    tag_token,
                    attributes,
                    item.element.text or "",
                    item.element.tail or "",
                )
            )
        return tuple(rows)

    def _set_world_points(self, primitive: _Primitive, points: Iterable[Point]) -> None:
        inverse = primitive.matrix.inverse()
        local_points = [inverse.apply(point) for point in points]
        element = primitive.element
        name = local_name(element.tag)

        if self.format_kind == "single_line" and name == "path":
            # Single-line SVGs use tag-specific CSS for equipment links and
            # ports. Changing a path to a polyline can activate a wider fallback
            # stroke even though every presentation attribute is preserved.
            element.set(
                "d",
                " ".join(
                    f"{'M' if index == 0 else 'L'} {format_number(point.x)} {format_number(point.y)}"
                    for index, point in enumerate(local_points)
                ),
            )
            element.attrib.pop("points", None)
            return

        if name in {"line", "path"}:
            namespace = etree.QName(element).namespace
            element.tag = f"{{{namespace}}}polyline" if namespace else "polyline"
            for attribute in list(element.attrib):
                if local_name(attribute) in {"x1", "y1", "x2", "y2", "d"}:
                    del element.attrib[attribute]
        element.set(
            "points",
            " ".join(
                f"{format_number(point.x)},{format_number(point.y)}"
                for point in local_points
            ),
        )


def _path_contains(owner: tuple[int, ...], path: tuple[int, ...]) -> bool:
    return len(owner) <= len(path) and path[: len(owner)] == owner


def _restoration_failure(
    key: str,
    detail: str,
    *,
    paths: tuple[tuple[int, ...], ...] = (),
) -> GlobalRestorationFailure:
    return GlobalRestorationFailure(
        RestorationIssue(
            RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
            key,
            detail,
            paths=paths,
        )
    )


def _world_route_length(points: tuple[tuple[float, float], ...]) -> float:
    return sum(
        math.dist(first, second) for first, second in zip(points, points[1:])
    )


def _world_points_equal(
    first: tuple[tuple[float, float], ...],
    second: tuple[tuple[float, float], ...],
) -> bool:
    return len(first) == len(second) and all(
        math.dist(left, right) <= ROUTE_JOIN_TOLERANCE
        for left, right in zip(first, second)
    )


def _world_box_close(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    return all(
        abs(left - right) <= ROUTE_JOIN_TOLERANCE
        for left, right in zip(first, second)
    )


def _point_box_distance(
    point: tuple[float, float],
    bounds: tuple[float, float, float, float],
) -> float:
    dx = max(bounds[0] - point[0], 0.0, point[0] - bounds[2])
    dy = max(bounds[1] - point[1], 0.0, point[1] - bounds[3])
    return math.hypot(dx, dy)


def _point_routes_equal(
    first: tuple[Point, ...],
    second: tuple[Point, ...],
) -> bool:
    return len(first) == len(second) and all(
        math.hypot(left.x - right.x, left.y - right.y) <= ROUTE_JOIN_TOLERANCE
        for left, right in zip(first, second)
    )


def _point_routes_geometrically_equal(
    first: tuple[Point, ...],
    second: tuple[Point, ...],
) -> bool:
    """Compare routes while ignoring monotonic collinear split vertices."""

    return _point_routes_equal(
        _merge_monotonic_collinear(first),
        _merge_monotonic_collinear(second),
    )


def _point_route_length(points: tuple[Point, ...]) -> float:
    return sum(
        math.hypot(second.x - first.x, second.y - first.y)
        for first, second in zip(points, points[1:])
    )


def _point_at_route_distance(points: tuple[Point, ...], target: float) -> Point:
    if not points:
        raise ValueError("空线路没有区间坐标")
    if target <= 0.0:
        return points[0]
    remaining = target
    for start, end in zip(points, points[1:]):
        length = math.hypot(end.x - start.x, end.y - start.y)
        if remaining <= length + ROUTE_JOIN_TOLERANCE:
            if length <= ROUTE_JOIN_TOLERANCE:
                return end
            ratio = min(1.0, max(0.0, remaining / length))
            return Point(
                start.x + (end.x - start.x) * ratio,
                start.y + (end.y - start.y) * ratio,
            )
        remaining -= length
    return points[-1]


def _point_route_slice(
    points: tuple[Point, ...],
    low: float,
    high: float,
) -> tuple[Point, ...]:
    if high <= low + ROUTE_JOIN_TOLERANCE:
        return ()
    total = _point_route_length(points)
    low = min(total, max(0.0, low))
    high = min(total, max(low, high))
    result = [_point_at_route_distance(points, low)]
    traversed = 0.0
    for start, end in zip(points, points[1:]):
        traversed += math.hypot(end.x - start.x, end.y - start.y)
        if low + ROUTE_JOIN_TOLERANCE < traversed < high - ROUTE_JOIN_TOLERANCE:
            result.append(end)
    result.append(_point_at_route_distance(points, high))
    return _normalize_point_route(tuple(result))


def _append_route_points(target: list[Point], values: tuple[Point, ...]) -> None:
    for point in values:
        if not target or math.hypot(
            target[-1].x - point.x,
            target[-1].y - point.y,
        ) > ROUTE_JOIN_TOLERANCE:
            target.append(point)


def _normalize_point_route(points: tuple[Point, ...]) -> tuple[Point, ...]:
    result: list[Point] = []
    for point in points:
        if not result or math.hypot(
            result[-1].x - point.x,
            result[-1].y - point.y,
        ) > ROUTE_JOIN_TOLERANCE:
            result.append(point)
    return tuple(result)


def _restorable_chain_members(
    chain: SourceChain,
    line_by_path: dict[tuple[int, ...], SourceLine],
    original_geometry: dict[tuple[int, ...], tuple[Point, ...]],
) -> tuple[tuple[RestorableMember, ...], tuple[tuple[float, float], ...]]:
    if len(chain.points) < 2:
        raise _restoration_failure(
            chain.key,
            "源线路链没有完整的有序几何",
            paths=chain.member_paths,
        )
    if chain.key.startswith("single-line-chain:"):
        # The single_line schema supplies member_paths in exact topological
        # order.  Follow that declaration directly: geometry-only projection
        # is ambiguous for folded/common source segments and can otherwise
        # assign the same visible interval to the wrong member.
        members: list[RestorableMember] = []
        reconstructed: list[tuple[float, float]] = []
        cursor = chain.points[0]
        for path in chain.member_paths:
            line = line_by_path.get(path)
            if line is None or len(line.points) < 2:
                raise _restoration_failure(
                    chain.key,
                    "线路链成员路径在当前 SVG 中缺失或几何不完整",
                    paths=(path,),
                )
            if math.dist(cursor, line.points[0]) <= ROUTE_JOIN_TOLERANCE:
                oriented = line.points
                reversed_member = False
            elif math.dist(cursor, line.points[-1]) <= ROUTE_JOIN_TOLERANCE:
                oriented = tuple(reversed(line.points))
                reversed_member = True
            else:
                raise _restoration_failure(
                    chain.key,
                    "single_line 线路链成员顺序与显式端点不连续",
                    paths=(path,),
                )
            if reconstructed:
                reconstructed.extend(oriented[1:])
            else:
                reconstructed.extend(oriented)
            cursor = oriented[-1]
            members.append(
                RestorableMember(
                    path,
                    reversed_member,
                    # Single-line members replace the entire original SVG
                    # primitive. Port snapping may change the adapter's length;
                    # write intervals must stay in the original geometry domain.
                    (0.0, _point_route_length(original_geometry[path])),
                    oriented,
                    line.document_order,
                )
            )
        if len(reconstructed) != len(chain.points) or any(
            math.dist(actual, expected) > ROUTE_JOIN_TOLERANCE
            for actual, expected in zip(reconstructed, chain.points)
        ):
            raise _restoration_failure(
                chain.key,
                "single_line 线路链成员几何与转换快照不一致",
                paths=chain.member_paths,
            )
        return tuple(members), chain.points
    lines: dict[tuple[int, ...], SourceLine] = {}
    for path in chain.member_paths:
        line = line_by_path.get(path)
        if line is None or len(line.points) < 2:
            raise _restoration_failure(
                chain.key,
                "线路链成员路径在当前 SVG 中缺失或几何不完整",
                paths=(path,),
            )
        lines.setdefault(path, line)
    segment_assignments: list[tuple[tuple[int, ...], float, float]] = []
    for start, end in zip(chain.points, chain.points[1:]):
        segment_length = math.dist(start, end)
        ranked: list[tuple[float, int, tuple[int, ...], float, float]] = []
        for path, line in lines.items():
            start_positions = _world_route_distances(start, line.points)
            end_positions = _world_route_distances(end, line.points)
            for start_position in start_positions:
                for end_position in end_positions:
                    residual = abs(
                        abs(end_position - start_position) - segment_length
                    )
                    if residual <= max(ROUTE_JOIN_TOLERANCE, segment_length * 1e-7):
                        ranked.append(
                            (
                                residual,
                                line.document_order,
                                path,
                                start_position,
                                end_position,
                            )
                        )
        if not ranked:
            raise _restoration_failure(
                chain.key,
                "线路链的源区间无法绑定到原图元",
                paths=chain.member_paths,
            )
        previous = segment_assignments[-1] if segment_assignments else None

        def assignment_rank(
            item: tuple[float, int, tuple[int, ...], float, float],
        ) -> tuple:
            residual, order, path, start_position, end_position = item
            if previous is None:
                return (0, 0, residual, order, path, start_position, end_position)
            previous_path, previous_start, previous_end = previous
            continuous = (
                path == previous_path
                and abs(start_position - previous_end) <= ROUTE_JOIN_TOLERANCE
            )
            previous_delta = previous_end - previous_start
            current_delta = end_position - start_position
            reverses_source_order = (
                continuous
                and abs(previous_delta) > ROUTE_JOIN_TOLERANCE
                and abs(current_delta) > ROUTE_JOIN_TOLERANCE
                and previous_delta * current_delta < 0.0
            )
            return (
                0 if continuous else 1,
                1 if reverses_source_order else 0,
                residual,
                order,
                path,
                start_position,
                end_position,
            )

        _residual, _order, path, start_position, end_position = min(
            ranked,
            key=assignment_rank,
        )
        segment_assignments.append((path, start_position, end_position))

    runs: list[tuple[tuple[int, ...], float, float, int, int]] = []
    for segment_index, (path, start_position, end_position) in enumerate(
        segment_assignments
    ):
        if (
            runs
            and runs[-1][0] == path
            and abs(runs[-1][2] - start_position) <= ROUTE_JOIN_TOLERANCE
            and (runs[-1][2] - runs[-1][1]) * (end_position - start_position)
            >= -ROUTE_JOIN_TOLERANCE
        ):
            previous = runs[-1]
            runs[-1] = (
                path,
                previous[1],
                end_position,
                previous[3],
                segment_index + 1,
            )
        else:
            runs.append(
                (path, start_position, end_position, segment_index, segment_index + 1)
            )

    members: list[RestorableMember] = []
    for path, start_position, end_position, start_index, end_index in runs:
        line = lines[path]
        source_points = chain.points[start_index : end_index + 1]
        members.append(
            RestorableMember(
                path,
                end_position < start_position,
                tuple(sorted((start_position, end_position))),
                source_points,
                line.document_order,
            )
        )
    return tuple(members), chain.points


def _world_route_distances(
    point: tuple[float, float],
    route: tuple[tuple[float, float], ...],
) -> tuple[float, ...]:
    tolerance = max(ROUTE_JOIN_TOLERANCE, 1e-7)
    cumulative = 0.0
    values: list[float] = []
    for start, end in zip(route, route[1:]):
        length = math.dist(start, end)
        if length <= tolerance:
            cumulative += length
            continue
        residual = math.dist(start, point) + math.dist(point, end) - length
        inside = (
            min(start[0], end[0]) - tolerance
            <= point[0]
            <= max(start[0], end[0]) + tolerance
            and min(start[1], end[1]) - tolerance
            <= point[1]
            <= max(start[1], end[1]) + tolerance
        )
        if residual <= tolerance and inside:
            distance = cumulative + math.dist(start, point)
            if not values or abs(distance - values[-1]) > tolerance:
                values.append(distance)
        cumulative += length
    return tuple(values)


def _split_world_route_at(
    points: tuple[tuple[float, float], ...],
    split: tuple[float, float],
) -> tuple[
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
]:
    for index, point in enumerate(points):
        if math.dist(point, split) <= ROUTE_JOIN_TOLERANCE:
            return points[: index + 1], points[index:]
    for index, (start, end) in enumerate(zip(points, points[1:])):
        direct = math.dist(start, end)
        if direct <= ROUTE_JOIN_TOLERANCE:
            continue
        residual = math.dist(start, split) + math.dist(split, end) - direct
        if residual <= ROUTE_JOIN_TOLERANCE:
            return points[: index + 1] + (split,), (split,) + points[index + 1 :]
    raise ValueError("线路几何没有通过已登记的具体站房端口")


def _restoration_terminal_fragment(
    node_key: str,
    port_key: str | None,
    points: tuple[tuple[float, float], ...],
    is_start: bool,
    ported_node_by_key,
    source_bounds_by_key: dict[str, tuple[float, float, float, float]],
) -> TerminalFragment:
    node = ported_node_by_key.get(node_key)
    if node is None:
        return TerminalFragment(node_key, (points[0] if is_start else points[-1],))
    if not port_key:
        raise _restoration_failure(
            node_key,
            "带端口宏节点的结构端点缺少具体端口身份",
        )
    matches = [port for port in node.ports if port.key == port_key]
    source_bounds = source_bounds_by_key.get(node_key)
    if len(matches) != 1 or source_bounds is None:
        raise _restoration_failure(
            node_key,
            "带端口宏节点的结构端点找不到唯一源端口",
        )
    port = matches[0]
    macro_origin = (
        (source_bounds[0] + source_bounds[2] - node.width) / 2.0,
        (source_bounds[1] + source_bounds[3] - node.height) / 2.0,
    )
    boundary = (
        macro_origin[0] + port.local_point[0],
        macro_origin[1] + port.local_point[1],
    )
    try:
        before, after = _split_world_route_at(points, boundary)
    except ValueError as error:
        raise _restoration_failure(
            node_key,
            str(error),
            paths=port.source_paths,
        ) from error
    fragment = before if is_start else tuple(reversed(after))
    if not fragment:
        raise _restoration_failure(node_key, "宏节点端口刚性终端片段为空")
    return TerminalFragment(node_key, fragment)


def _local_primitive_points(element: etree._Element) -> tuple[Point, ...]:
    name = local_name(element.tag)
    if name == "line":
        return (
            Point(parse_number(element.get("x1")), parse_number(element.get("y1"))),
            Point(parse_number(element.get("x2")), parse_number(element.get("y2"))),
        )
    values = parse_numbers(element.get("points"))
    if len(values) % 2:
        raise ValueError("电气 polyline 的 points 坐标数量不是偶数")
    return tuple(Point(values[index], values[index + 1]) for index in range(0, len(values), 2))


def _visible_business_bounds(root: etree._Element) -> BBox | None:
    elements_by_id = {
        element.get("id", ""): element
        for element in root.iter()
        if element.get("id")
    }
    boxes: list[BBox] = []
    single_line_groups = {
        "room-containers",
        "edges",
        "station-bus-rails",
        "station-boundary-previews",
        "nodes",
        "labels",
    }
    for layer in root:
        layer_id = layer.get("id", "")
        is_single_line_business_group = (
            root.get("data-kind") == "single_line"
            and layer_id in single_line_groups
        )
        is_legacy_business_layer = (
            layer_id.endswith("_Layer")
            and layer_id.casefold().replace("-", "_")
            not in {"background_layer", "backgroundlayer"}
        )
        if local_name(layer.tag) != "g" or not (
            is_single_line_business_group or is_legacy_business_layer
        ):
            continue
        _collect_visible_boxes(
            layer,
            Matrix(),
            elements_by_id,
            frozenset(),
            boxes,
        )

    if not boxes:
        return None
    return BBox(
        min(box.min_x for box in boxes),
        min(box.min_y for box in boxes),
        max(box.max_x for box in boxes),
        max(box.max_y for box in boxes),
    )


def _is_background_layer(element: etree._Element) -> bool:
    if local_name(element.tag) != "g":
        return False
    layer_id = element.get("id", "").casefold().replace("-", "_")
    return layer_id in {"background_layer", "backgroundlayer"}


def _is_generated_canvas_background(element: etree._Element) -> bool:
    if element.get("data-thy5-role") != GENERATED_CANVAS_BACKGROUND_ROLE:
        return False
    return _is_background_layer(element) or _inside_background_layer(element)


def _inside_background_layer(element: etree._Element) -> bool:
    current: etree._Element | None = element.getparent()
    while current is not None:
        if _is_background_layer(current):
            return True
        current = current.getparent()
    return False


def _is_background_rectangle(
    root: etree._Element,
    element: etree._Element,
) -> bool:
    if local_name(element.tag) != "rect":
        return False
    if _inside_background_layer(element):
        return True
    return element.getparent() is root and (
        "canvas" in element.get("class", "").casefold().split()
        or element.get("data-thy5-role") == GENERATED_CANVAS_BACKGROUND_ROLE
    )


def _background_rectangles(root: etree._Element) -> tuple[etree._Element, ...]:
    return tuple(
        element
        for element in root.iter()
        if _is_background_rectangle(root, element)
    )


def _collect_visible_boxes(
    element: etree._Element,
    parent_matrix: Matrix,
    elements_by_id: dict[str, etree._Element],
    active_references: frozenset[str],
    boxes: list[BBox],
) -> None:
    name = local_name(element.tag)
    if name in NON_RENDERED_TAGS or _element_is_hidden(element):
        return

    matrix = parent_matrix @ parse_transform(element.get("transform"))
    if name == "use":
        reference_id = _local_reference_id(element)
        reference = elements_by_id.get(reference_id)
        if reference is not None and reference_id not in active_references:
            reference_matrix = matrix @ Matrix.translation(
                parse_number(element.get("x")),
                parse_number(element.get("y")),
            )
            reference_matrix = reference_matrix @ _symbol_viewbox_matrix(element, reference)
            reference_matrix = reference_matrix @ parse_transform(reference.get("transform"))
            next_references = active_references | {reference_id}
            for child in reference:
                _collect_visible_boxes(
                    child,
                    reference_matrix,
                    elements_by_id,
                    next_references,
                    boxes,
                )
            return

    local_points = _visible_primitive_points(element)
    if local_points:
        box = BBox.from_points(matrix.apply(point) for point in local_points)
        if box is not None and (
            box.width > ORTHOGONAL_TOLERANCE
            or box.height > ORTHOGONAL_TOLERANCE
        ):
            boxes.append(box)

    for child in element:
        _collect_visible_boxes(
            child,
            matrix,
            elements_by_id,
            active_references,
            boxes,
        )


def _visible_primitive_points(element: etree._Element) -> tuple[Point, ...]:
    name = local_name(element.tag)
    if name == "line":
        return (
            Point(parse_number(element.get("x1")), parse_number(element.get("y1"))),
            Point(parse_number(element.get("x2")), parse_number(element.get("y2"))),
        )
    if name in {"polyline", "polygon"}:
        values = parse_numbers(element.get("points"))
        return tuple(
            Point(values[index], values[index + 1])
            for index in range(0, len(values) - 1, 2)
        )
    if name in {"rect", "image"}:
        x = parse_number(element.get("x"))
        y = parse_number(element.get("y"))
        width = parse_number(element.get("width"))
        height = parse_number(element.get("height"))
        if width <= ORTHOGONAL_TOLERANCE or height <= ORTHOGONAL_TOLERANCE:
            return ()
        return (
            Point(x, y),
            Point(x + width, y),
            Point(x + width, y + height),
            Point(x, y + height),
        )
    if name in {"circle", "ellipse"}:
        cx = parse_number(element.get("cx"))
        cy = parse_number(element.get("cy"))
        radius = parse_number(element.get("r"))
        rx = radius if name == "circle" else parse_number(element.get("rx"))
        ry = radius if name == "circle" else parse_number(element.get("ry"))
        if rx <= ORTHOGONAL_TOLERANCE or ry <= ORTHOGONAL_TOLERANCE:
            return ()
        return tuple(
            Point(
                cx + rx * math.cos(index * math.pi / 16.0),
                cy + ry * math.sin(index * math.pi / 16.0),
            )
            for index in range(32)
        )
    if name == "text":
        return _text_geometry_points(element)
    if name == "path":
        values = parse_numbers(element.get("d"))
        return tuple(
            Point(values[index], values[index + 1])
            for index in range(0, len(values) - 1, 2)
        )
    if name == "use":
        x = parse_number(element.get("x"))
        y = parse_number(element.get("y"))
        width = parse_number(element.get("width"))
        height = parse_number(element.get("height"))
        if width <= ORTHOGONAL_TOLERANCE or height <= ORTHOGONAL_TOLERANCE:
            return ()
        return (
            Point(x, y),
            Point(x + width, y),
            Point(x + width, y + height),
            Point(x, y + height),
        )
    return ()


def _unicode_text_width(text: str, font_size: float) -> float:
    units = 0.0
    for character in text:
        if character.isspace():
            units += 0.33
        elif unicodedata.east_asian_width(character) in {"W", "F", "A"}:
            units += 1.0
        else:
            units += 0.62
    return max(units, 0.62) * font_size


def _text_geometry_points(element: etree._Element) -> tuple[Point, ...]:
    x = parse_number(element.get("x")) + parse_number(element.get("dx"))
    y = parse_number(element.get("y")) + parse_number(element.get("dy"))
    font_size = max(_inherited_presentation_number(element, "font-size", 12.0), 0.01)
    text = "".join(element.itertext())
    width = parse_number(element.get("textLength"))
    if width <= ORTHOGONAL_TOLERANCE:
        width = _unicode_text_width(text, font_size)
    anchor = _inherited_presentation_value(element, "text-anchor")
    if anchor == "middle":
        left = x - width / 2.0
    elif anchor == "end":
        left = x - width
    else:
        left = x
    return (
        Point(left, y - font_size),
        Point(left + width, y - font_size),
        Point(left + width, y + font_size * 0.25),
        Point(left, y + font_size * 0.25),
    )


def _translated_bbox(bounds: BBox, offset: Point) -> BBox:
    return BBox(
        bounds.min_x + offset.x,
        bounds.min_y + offset.y,
        bounds.max_x + offset.x,
        bounds.max_y + offset.y,
    )


def _bbox_overlap_area(first: BBox, second: BBox) -> float:
    width = min(first.max_x, second.max_x) - max(first.min_x, second.min_x)
    height = min(first.max_y, second.max_y) - max(first.min_y, second.min_y)
    if width <= ORTHOGONAL_TOLERANCE or height <= ORTHOGONAL_TOLERANCE:
        return 0.0
    return width * height


def _union_bboxes(boxes: Iterable[BBox]) -> BBox | None:
    values = tuple(boxes)
    if not values:
        return None
    return BBox(
        min(box.min_x for box in values),
        min(box.min_y for box in values),
        max(box.max_x for box in values),
        max(box.max_y for box in values),
    )


def _element_is_hidden(element: etree._Element) -> bool:
    style = _style_declarations(element.get("style"))
    display = (style.get("display") or element.get("display") or "").strip().casefold()
    visibility = (
        style.get("visibility") or element.get("visibility") or ""
    ).strip().casefold()
    opacity_text = (style.get("opacity") or element.get("opacity") or "").strip()
    opacity = parse_number(opacity_text, 1.0)
    return (
        display == "none"
        or visibility in {"hidden", "collapse"}
        or (opacity_text != "" and opacity <= ORTHOGONAL_TOLERANCE)
    )


def _element_or_ancestor_is_hidden(
    element: etree._Element,
    stop: etree._Element,
) -> bool:
    current: etree._Element | None = element
    while current is not None:
        if _element_is_hidden(current):
            return True
        if current is stop:
            return False
        current = current.getparent()
    return False


def _matrix_vector_length(matrix: Matrix, vector: Point) -> float:
    origin = matrix.apply(Point(0.0, 0.0))
    endpoint = matrix.apply(vector)
    return math.hypot(endpoint.x - origin.x, endpoint.y - origin.y)


def _style_items(value: str | None) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    positions: dict[str, int] = {}
    for part in (value or "").split(";"):
        if ":" not in part:
            continue
        name, content = part.split(":", 1)
        key = name.strip().casefold()
        if not key:
            continue
        pair = (key, content.strip())
        if key in positions:
            items[positions[key]] = pair
        else:
            positions[key] = len(items)
            items.append(pair)
    return items


def _style_declarations(value: str | None) -> dict[str, str]:
    return dict(_style_items(value))


def _set_inline_style_property(
    element: etree._Element,
    name: str,
    value: str,
) -> None:
    folded = name.casefold()
    items = _style_items(element.get("style"))
    replaced = False
    updated: list[tuple[str, str]] = []
    for key, content in items:
        if key == folded:
            updated.append((folded, value))
            replaced = True
        else:
            updated.append((key, content))
    if not replaced:
        updated.append((folded, value))
    element.set(
        "style",
        ";".join(f"{key}:{content}" for key, content in updated),
    )


def _set_presentation_property(
    element: etree._Element,
    name: str,
    value: str,
) -> None:
    element.set(name, value)
    if element.get("style") is not None or element.get("class"):
        _set_inline_style_property(element, name, f"{value}!important")


def _style_without_properties(
    value: str | None,
    ignored: frozenset[str],
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, content)
        for name, content in _style_items(value)
        if name not in ignored
    )


def _inherited_presentation_value(element: etree._Element, name: str) -> str:
    current: etree._Element | None = element
    folded = name.casefold()
    while current is not None:
        style = _style_declarations(current.get("style"))
        if folded in style:
            return style[folded].strip().casefold()
        value = current.get(name)
        if value is not None:
            return value.strip().casefold()
        current = current.getparent()
    return ""


def _effective_presentation_value(element: etree._Element, name: str) -> str:
    value = _inherited_presentation_value(element, name)
    return re.sub(r"\s*!important\s*$", "", value).strip().casefold()


def _is_black_paint(value: str) -> bool:
    normalized = re.sub(r"\s+", "", value).casefold()
    if normalized in {"black", "#000", "#000000"}:
        return True
    if not normalized.startswith(("rgb(", "rgba(")):
        return False
    channels = parse_numbers(normalized)
    if len(channels) < 3 or any(
        abs(channel) > ORTHOGONAL_TOLERANCE for channel in channels[:3]
    ):
        return False
    return len(channels) < 4 or channels[3] > ORTHOGONAL_TOLERANCE


def _inherited_presentation_number(
    element: etree._Element,
    name: str,
    default: float,
) -> float:
    value = _inherited_presentation_value(element, name)
    return parse_number(value, default)


def _symbol_elements_by_id(root: etree._Element) -> dict[str, etree._Element]:
    return {
        element.get("id", ""): element
        for element in root.iter()
        if local_name(element.tag) == "symbol" and element.get("id")
    }


def _business_owner(element: etree._Element) -> etree._Element | None:
    current = element.getparent()
    while current is not None:
        if local_name(current.tag) == "g" and _owner_psr_identity(current) is not None:
            return current
        current = current.getparent()
    return None


def _owner_psr_identity(
    owner: etree._Element | None,
) -> tuple[str, str] | None:
    if owner is None:
        return None
    identities: set[tuple[str, str]] = set()
    for element in owner.iter():
        if local_name(element.tag) != "PSR_Ref":
            continue
        object_id = next(
            (
                value.strip()
                for attribute, value in element.attrib.items()
                if local_name(attribute) == "ObjectID" and value.strip()
            ),
            "",
        )
        psr_type = next(
            (
                value.strip()
                for attribute, value in element.attrib.items()
                if local_name(attribute) == "PSRType" and value.strip()
            ),
            "",
        )
        if object_id and psr_type:
            identities.add((object_id, psr_type))
    if len(identities) != 1:
        return None
    return next(iter(identities))


def _enclosing_layer_id(element: etree._Element) -> str:
    current: etree._Element | None = element
    while current is not None:
        identifier = current.get("id", "")
        if local_name(current.tag) == "g" and identifier.endswith("_Layer"):
            return identifier
        current = current.getparent()
    return ""


def _symbol_family(symbol_id: str) -> str:
    match = re.match(
        r"^(?P<family>.+?)(?:_TMP)?_[0-9a-fA-F]{8}[0-9a-fA-F-]*$",
        symbol_id,
    )
    if match:
        return match.group("family")
    return symbol_id.rsplit("_", 1)[0] if "_" in symbol_id else symbol_id


def _terminal_index_sort_key(value: str) -> tuple[int, int | str]:
    stripped = value.strip()
    if re.fullmatch(r"[+-]?\d+", stripped):
        return (0, int(stripped))
    return (1, stripped)


def _symbol_terminals(symbol: etree._Element) -> tuple[_TerminalDefinition, ...]:
    terminals: list[_TerminalDefinition] = []

    def visit(element: etree._Element, parent_matrix: Matrix) -> None:
        matrix = parent_matrix @ parse_transform(element.get("transform"))
        if local_name(element.tag) == "use" and element.get("terminal-index"):
            terminals.append(
                _TerminalDefinition(
                    index=element.get("terminal-index", "").strip(),
                    point=matrix.apply(
                        Point(
                            parse_number(element.get("x")),
                            parse_number(element.get("y")),
                        )
                    ),
                )
            )
        for child in element:
            visit(child, matrix)

    for child in symbol:
        visit(child, Matrix())
    indices = [terminal.index for terminal in terminals]
    if len(indices) != len(set(indices)):
        return ()
    return tuple(
        sorted(terminals, key=lambda terminal: _terminal_index_sort_key(terminal.index))
    )


def _normalized_presentation_value(element: etree._Element, name: str) -> str:
    style = _style_declarations(element.get("style"))
    return (style.get(name.casefold()) or element.get(name) or "").strip().casefold()


def _fill_category(element: etree._Element) -> str:
    value = _normalized_presentation_value(element, "fill")
    compact = re.sub(r"\s+", "", value)
    if compact in {"", "none", "transparent"}:
        return "none"
    if compact in {"black", "#000", "#000000", "rgb(0,0,0)"}:
        return "black"
    if compact in {"white", "#fff", "#ffffff", "rgb(255,255,255)"}:
        return "white"
    return "colored"


def _primitive_axis_role(element: etree._Element) -> str:
    name = local_name(element.tag)
    if name == "line":
        points = (
            Point(parse_number(element.get("x1")), parse_number(element.get("y1"))),
            Point(parse_number(element.get("x2")), parse_number(element.get("y2"))),
        )
    elif name in {"polyline", "polygon"}:
        values = parse_numbers(element.get("points"))
        points = tuple(
            Point(values[index], values[index + 1])
            for index in range(0, len(values) - 1, 2)
        )
    else:
        return "shape"
    roles: list[str] = []
    for start, end in zip(points, points[1:]):
        if abs(start.y - end.y) <= AXIS_ALIGNMENT_TOLERANCE:
            roles.append("h")
        elif abs(start.x - end.x) <= AXIS_ALIGNMENT_TOLERANCE:
            roles.append("v")
        else:
            roles.append("d")
    return "".join(roles) or "point"


def _symbol_rendered_primitives(symbol: etree._Element) -> Iterator[etree._Element]:
    for element in symbol.iterdescendants():
        name = local_name(element.tag)
        if name == "use" and element.get("terminal-index"):
            continue
        if name in {"line", "polyline", "polygon", "rect", "circle", "ellipse", "path", "use"}:
            yield element


def _symbol_state_signature(symbol: etree._Element) -> tuple[object, ...]:
    fill_counts = Counter(
        _fill_category(element) for element in _symbol_rendered_primitives(symbol)
    )
    axis_counts = Counter(
        _primitive_axis_role(element)
        for element in _symbol_rendered_primitives(symbol)
        if local_name(element.tag) in {"line", "polyline", "polygon"}
    )
    return (
        tuple(sorted(fill_counts.items())),
        tuple(sorted(axis_counts.items())),
    )


def _symbol_voltage_signature(
    use: etree._Element,
    symbol: etree._Element,
) -> tuple[object, ...]:
    colors: Counter[tuple[str, str]] = Counter()
    classes: set[str] = set(filter(None, (use.get("class", "").strip(),)))
    for element in _symbol_rendered_primitives(symbol):
        class_name = element.get("class", "").strip()
        if class_name:
            classes.add(class_name)
        for attribute in ("stroke", "fill"):
            value = _normalized_presentation_value(element, attribute)
            if value and value not in {"none", "transparent"}:
                colors[(attribute, re.sub(r"\s+", "", value))] += 1
    return (tuple(sorted(classes)), tuple(sorted(colors.items())))


def _terminal_structure_signature(
    terminals: tuple[_TerminalDefinition, ...],
) -> tuple[object, ...]:
    distances = [
        math.hypot(
            first.point.x - second.point.x,
            first.point.y - second.point.y,
        )
        for index, first in enumerate(terminals)
        for second in terminals[index + 1 :]
    ]
    baseline = next(
        (distance for distance in distances if distance > ORTHOGONAL_TOLERANCE),
        1.0,
    )
    normalized = tuple(round(distance / baseline, 6) for distance in distances)
    return (tuple(terminal.index for terminal in terminals), normalized)


def _symbol_internal_structure_signature(
    symbol: etree._Element,
) -> tuple[tuple[tuple[object, ...], int], ...]:
    roles: Counter[tuple[object, ...]] = Counter()
    for element in _symbol_rendered_primitives(symbol):
        name = local_name(element.tag)
        detail: object = ""
        if name in {"line", "polyline", "polygon"}:
            detail = _primitive_axis_role(element)
            if name in {"polyline", "polygon"}:
                detail = (detail, len(parse_numbers(element.get("points"))) // 2)
        elif name == "path":
            detail = tuple(re.findall(r"[A-Za-z]", element.get("d", "")))
        elif name == "use":
            detail = _symbol_family(_local_reference_id(element))
        roles[(name, detail, _fill_category(element))] += 1
    return tuple(sorted(roles.items(), key=repr))


def _device_instance_matrix(item: _WalkItem, symbol: etree._Element) -> Matrix:
    use = item.element
    return (
        item.matrix
        @ Matrix.translation(
            parse_number(use.get("x")),
            parse_number(use.get("y")),
        )
        @ _symbol_viewbox_matrix(use, symbol)
        @ parse_transform(symbol.get("transform"))
    )


def _use_terminal_points_below_transform(
    use: etree._Element,
    symbol: etree._Element,
    terminals: tuple[_TerminalDefinition, ...],
) -> tuple[tuple[str, Point], ...]:
    matrix = (
        Matrix.translation(
            parse_number(use.get("x")),
            parse_number(use.get("y")),
        )
        @ _symbol_viewbox_matrix(use, symbol)
        @ parse_transform(symbol.get("transform"))
    )
    return tuple(
        (terminal.index, matrix.apply(terminal.point)) for terminal in terminals
    )


def _similarity_from_ordered_points(
    source: tuple[Point, ...],
    target: tuple[Point, ...],
) -> Matrix | None:
    if len(source) != len(target) or not source:
        return None
    if len(source) == 1:
        return Matrix.translation(
            target[0].x - source[0].x,
            target[0].y - source[0].y,
        )
    source_dx = source[1].x - source[0].x
    source_dy = source[1].y - source[0].y
    target_dx = target[1].x - target[0].x
    target_dy = target[1].y - target[0].y
    source_length = math.hypot(source_dx, source_dy)
    target_length = math.hypot(target_dx, target_dy)
    if (
        source_length <= ORTHOGONAL_TOLERANCE
        or target_length <= ORTHOGONAL_TOLERANCE
    ):
        return None
    scale = target_length / source_length
    angle = math.degrees(
        math.atan2(target_dy, target_dx)
        - math.atan2(source_dy, source_dx)
    )
    matrix = (
        Matrix.translation(target[0].x, target[0].y)
        @ Matrix.rotation(angle)
        @ Matrix.scale(scale, scale)
        @ Matrix.translation(-source[0].x, -source[0].y)
    )
    if not all(
        _points_close(matrix.apply(item), expected)
        for item, expected in zip(source, target)
    ):
        return None
    return matrix


def _format_matrix(matrix: Matrix) -> str:
    return "matrix({})".format(
        " ".join(
            format_number(value)
            for value in (
                matrix.a,
                matrix.b,
                matrix.c,
                matrix.d,
                matrix.e,
                matrix.f,
            )
        )
    )


def _indexed_points_close(
    first: tuple[tuple[str, Point], ...],
    second: tuple[tuple[str, Point], ...],
) -> bool:
    return len(first) == len(second) and all(
        first_index == second_index and _points_close(first_point, second_point)
        for (first_index, first_point), (second_index, second_point) in zip(
            first,
            second,
        )
    )


def _local_reference_id(element: etree._Element) -> str:
    for attribute, value in element.attrib.items():
        if local_name(attribute) == "href" and value.startswith("#"):
            return value[1:]
    return ""


def _set_local_reference_id(element: etree._Element, reference_id: str) -> None:
    for attribute in element.attrib:
        if local_name(attribute) == "href":
            element.set(attribute, f"#{reference_id}")
            return
    element.set("href", f"#{reference_id}")


def _symbol_viewbox_matrix(use: etree._Element, reference: etree._Element) -> Matrix:
    if local_name(reference.tag) != "symbol":
        return Matrix()
    values = parse_numbers(reference.get("viewBox"))
    if len(values) != 4 or values[2] <= 0.0 or values[3] <= 0.0:
        return Matrix()
    width = parse_number(use.get("width"), parse_number(reference.get("width"), values[2]))
    height = parse_number(use.get("height"), parse_number(reference.get("height"), values[3]))
    if width <= 0.0 or height <= 0.0:
        return Matrix()

    scale_x = width / values[2]
    scale_y = height / values[3]
    preserve = (use.get("preserveAspectRatio") or reference.get("preserveAspectRatio") or "xMidYMid meet")
    if preserve.strip().casefold().startswith("none"):
        return Matrix.scale(scale_x, scale_y) @ Matrix.translation(-values[0], -values[1])

    scale = min(scale_x, scale_y)
    spare_x = width - values[2] * scale
    spare_y = height - values[3] * scale
    align = preserve.split()[0].casefold()
    offset_x = 0.0 if "xmin" in align else spare_x if "xmax" in align else spare_x / 2.0
    offset_y = 0.0 if "ymin" in align else spare_y if "ymax" in align else spare_y / 2.0
    return (
        Matrix.translation(offset_x, offset_y)
        @ Matrix.scale(scale, scale)
        @ Matrix.translation(-values[0], -values[1])
    )


def _padded_bounds(bounds: BBox, padding_ratio: float) -> BBox:
    padding_x = bounds.width * padding_ratio
    padding_y = bounds.height * padding_ratio
    return BBox(
        bounds.min_x - padding_x,
        bounds.min_y - padding_y,
        bounds.max_x + padding_x,
        bounds.max_y + padding_y,
    )


def _format_bbox(bounds: BBox) -> str:
    return " ".join(
        format_number(value)
        for value in (bounds.min_x, bounds.min_y, bounds.width, bounds.height)
    )


def _numbers_close(first: float, second: float) -> bool:
    tolerance = max(
        ORTHOGONAL_TOLERANCE,
        max(abs(first), abs(second), 1.0) * 1e-9,
    )
    return abs(first - second) <= tolerance


def _boxes_close(first: BBox, second: BBox) -> bool:
    return all(
        _numbers_close(first_value, second_value)
        for first_value, second_value in zip(
            (first.min_x, first.min_y, first.max_x, first.max_y),
            (second.min_x, second.min_y, second.max_x, second.max_y),
        )
    )


def _station_obstacle_boxes_for_stroke(
    stations: Iterable[_StationBox],
    stroke_width: float,
) -> tuple[BBox, ...]:
    padding = max(stroke_width, 0.0) / 2.0 + STATION_ROUTE_CLEARANCE
    return tuple(
        BBox(
            station.bounds.min_x - padding,
            station.bounds.min_y - padding,
            station.bounds.max_x + padding,
            station.bounds.max_y + padding,
        )
        for station in stations
    )


def _station_obstacle_boxes(
    primitive: _Primitive,
    stations: Iterable[_StationBox],
) -> tuple[BBox, ...]:
    stroke_width = _inherited_presentation_number(
        primitive.element,
        "stroke-width",
        0.1,
    )
    return _station_obstacle_boxes_for_stroke(stations, stroke_width)


def _route_obstacle_indices(
    points: Iterable[Point],
    obstacles: tuple[BBox, ...],
) -> frozenset[int]:
    route = tuple(points)
    return frozenset(
        index
        for index, obstacle in enumerate(obstacles)
        if _route_intersects_bbox(route, obstacle)
    )


def _route_adds_obstacle_intersection(
    points: Iterable[Point],
    obstacles: tuple[BBox, ...],
    allowed_obstacles: frozenset[int],
) -> bool:
    return bool(_route_obstacle_indices(points, obstacles) - allowed_obstacles)


def _orthogonalize_points(
    points: Iterable[Point],
    obstacles: tuple[BBox, ...] = (),
    allowed_obstacles: frozenset[int] = frozenset(),
    start_direction: str | None = None,
    end_direction: str | None = None,
) -> tuple[tuple[Point, ...], int]:
    original = tuple(points)
    if len(original) < 2:
        return original, 0

    segment_variants = [
        _variants_for_segment(start, end)
        for start, end in zip(original, original[1:])
    ]
    diagonal_count = sum(1 for variants in segment_variants if len(variants) == 2)
    if diagonal_count == 0:
        return original, 0

    # State value: (bend cost, deterministic tie penalty, chosen variants).
    states: dict[str | None, tuple[int, int, tuple[_SegmentVariant, ...]]] = {
        None: (0, 0, ())
    }
    for segment_index, variants in enumerate(segment_variants):
        next_states: dict[str | None, tuple[int, int, tuple[_SegmentVariant, ...]]] = {}
        for previous_direction, (cost, tie, chosen) in states.items():
            for variant in variants:
                if (
                    segment_index == 0
                    and start_direction is not None
                    and _signed_direction(variant.points[0], variant.points[1])
                    != start_direction
                ):
                    continue
                if (
                    segment_index == len(segment_variants) - 1
                    and end_direction is not None
                    and _signed_direction(variant.points[-1], variant.points[-2])
                    != end_direction
                ):
                    continue
                if _route_adds_obstacle_intersection(
                    variant.points,
                    obstacles,
                    allowed_obstacles,
                ):
                    continue
                transition = int(
                    previous_direction is not None
                    and variant.start_direction is not None
                    and previous_direction != variant.start_direction
                )
                new_direction = variant.end_direction or previous_direction
                candidate = (
                    cost + variant.internal_bends + transition,
                    tie + variant.tie_penalty,
                    chosen + (variant,),
                )
                current = next_states.get(new_direction)
                if current is None or candidate[:2] < current[:2]:
                    next_states[new_direction] = candidate
        if not next_states:
            raise ValueError("不存在避开站房安全间距的正交候选路径")
        states = next_states

    best = min(states.values(), key=lambda item: item[:2])
    result = [original[0]]
    for variant in best[2]:
        result.extend(variant.points[1:])
    return tuple(result), diagonal_count


def _variants_for_segment(start: Point, end: Point) -> tuple[_SegmentVariant, ...]:
    direction = _segment_direction(start, end)
    if direction is not None:
        return (_SegmentVariant((start, end), direction, direction, 0, 0),)
    if _points_close(start, end):
        return (_SegmentVariant((start, end), None, None, 0, 0),)
    return (
        _SegmentVariant(
            (start, Point(end.x, start.y), end),
            "H",
            "V",
            1,
            0,
        ),
        _SegmentVariant(
            (start, Point(start.x, end.y), end),
            "V",
            "H",
            1,
            1,
        ),
    )


def _segment_direction(start: Point, end: Point) -> str | None:
    dx = abs(end.x - start.x)
    dy = abs(end.y - start.y)
    if dx <= AXIS_ALIGNMENT_TOLERANCE and dy > ORTHOGONAL_TOLERANCE:
        return "V"
    if dy <= AXIS_ALIGNMENT_TOLERANCE and dx > ORTHOGONAL_TOLERANCE:
        return "H"
    return None


def _diagonal_count(points: Iterable[Point]) -> int:
    values = tuple(points)
    return sum(
        1
        for start, end in zip(values, values[1:])
        if not _points_close(start, end) and _segment_direction(start, end) is None
    )


def _points_close(first: Point, second: Point) -> bool:
    return (
        abs(first.x - second.x) <= ORTHOGONAL_TOLERANCE
        and abs(first.y - second.y) <= ORTHOGONAL_TOLERANCE
    )


def _path_text(path: tuple[int, ...]) -> str:
    return "/".join(map(str, path)) or "根"


def _find_subroute_index(
    route: tuple[Point, ...],
    subroute: tuple[Point, ...],
    start_index: int = 0,
) -> int | None:
    """Find an exact (within route tolerance) contiguous point subroute."""

    if len(subroute) < 2:
        return None
    last_start = len(route) - len(subroute)
    for index in range(max(start_index, 0), last_start + 1):
        if _routes_close(route[index : index + len(subroute)], subroute):
            return index
    return None


def _split_route_by_protected_spans(
    path: tuple[int, ...],
    points: tuple[Point, ...],
    protected_spans: tuple[_ProtectedRouteSpan, ...],
) -> tuple[_RouteChunk, ...]:
    """Split one primitive into mutable chunks and immutable subroutes."""

    chunks: list[_RouteChunk] = []
    cursor = 0
    for span in protected_spans:
        if span.path != path or len(span.points) < 2:
            raise ValueError(f"线路 {_path_text(path)} 的保护片段登记无效")
        start = _find_subroute_index(points, span.points, cursor)
        if start is None:
            raise ValueError(f"线路 {_path_text(path)} 的保护片段在当前几何中不连续")
        end = start + len(span.points) - 1
        if start > cursor:
            chunks.append(
                _RouteChunk(
                    path=path,
                    role=_RouteSegmentRole.MUTABLE,
                    points=points[cursor : start + 1],
                )
            )
        chunks.append(
            _RouteChunk(
                path=path,
                role=span.role,
                points=span.points,
            )
        )
        cursor = end
    if cursor < len(points) - 1:
        chunks.append(
            _RouteChunk(
                path=path,
                role=_RouteSegmentRole.MUTABLE,
                points=points[cursor:],
            )
        )
    if not chunks and len(points) >= 2:
        chunks.append(
            _RouteChunk(
                path=path,
                role=_RouteSegmentRole.MUTABLE,
                points=points,
            )
        )
    return tuple(chunks)


def _stitch_route_chunks(chunks: tuple[_RouteChunk, ...]) -> tuple[Point, ...]:
    """Join chunks without duplicating their shared boundary points."""

    stitched: list[Point] = []
    for chunk in chunks:
        for point in chunk.points:
            if not stitched or not _points_close(stitched[-1], point):
                stitched.append(point)
    return tuple(stitched)


def _merge_adjacent_protected_spans(
    spans: Iterable[_ProtectedRouteSpan],
) -> tuple[_ProtectedRouteSpan, ...]:
    """Merge adjacent spans with identical protection semantics."""

    merged: list[_ProtectedRouteSpan] = []
    for span in spans:
        if not merged:
            merged.append(span)
            continue
        previous = merged[-1]
        can_merge = (
            previous.path == span.path
            and previous.role == span.role
            and previous.chain_keys == span.chain_keys
            and _points_close(previous.points[-1], span.points[0])
        )
        combined = (*previous.points, *span.points[1:]) if can_merge else ()
        if can_merge and _diagonal_count(combined) == 0:
            merged[-1] = _ProtectedRouteSpan(
                path=span.path,
                role=span.role,
                points=tuple(combined),
                chain_keys=span.chain_keys,
                source_intervals=(
                    *previous.source_intervals,
                    *span.source_intervals,
                ),
            )
        else:
            merged.append(span)
    return tuple(merged)


def _contacts_for_chunk(
    contacts: tuple[tuple[float, Point], ...],
    chunk: _RouteChunk,
) -> tuple[tuple[float, Point], ...]:
    """Project semantic contacts onto one mutable chunk's local distance."""

    selected: list[tuple[float, Point]] = []
    for _, point in contacts:
        if not _point_on_route(point, chunk.points):
            continue
        local_distance = _distance_along_route(point, chunk.points)
        if local_distance is None:
            continue
        selected.append((local_distance, _snap_point_to_route(point, chunk.points)))
    return tuple(sorted(selected, key=lambda item: item[0]))


def _nearest_group(element: etree._Element) -> etree._Element | None:
    owner = element.getparent()
    while owner is not None and local_name(owner.tag) != "g":
        owner = owner.getparent()
    return owner


def _owner_reference_ids(
    owner: etree._Element | None,
) -> tuple[frozenset[str], frozenset[str]]:
    psr_ids: set[str] = set()
    glink_ids: set[str] = set()
    if owner is None:
        return frozenset(), frozenset()
    for child in owner.iter():
        name = local_name(child.tag)
        object_id = next(
            (
                value
                for attribute, value in child.attrib.items()
                if local_name(attribute) == "ObjectID" and value
            ),
            "",
        )
        if not object_id:
            continue
        if name == "PSR_Ref":
            psr_ids.add(object_id)
        elif name == "GLink_Ref":
            glink_ids.add(object_id)
    return frozenset(psr_ids), frozenset(glink_ids)


def _primitive_business_ids(element: etree._Element) -> frozenset[str]:
    psr_ids, glink_ids = _owner_reference_ids(_nearest_group(element))
    return psr_ids | glink_ids


def _inside_layer(element: etree._Element, layer_id: str) -> bool:
    current: etree._Element | None = element
    while current is not None:
        if local_name(current.tag) == "g" and current.get("id") == layer_id:
            return True
        current = current.getparent()
    return False


def _is_descendant_of(element: etree._Element, ancestor: etree._Element) -> bool:
    current = element.getparent()
    while current is not None:
        if current is ancestor:
            return True
        current = current.getparent()
    return False


def _semantic_endpoint_directions(
    attachments: tuple[_SemanticAttachment, ...],
    primitives: dict[tuple[int, ...], _Primitive],
) -> dict[tuple[tuple[int, ...], int], str]:
    directions: dict[tuple[tuple[int, ...], int], str] = {}
    for attachment in attachments:
        if attachment.position not in {"start", "end"}:
            continue
        primitive = primitives.get(attachment.path)
        if primitive is None or len(primitive.world_points) < 2:
            continue
        endpoint_index = 0 if attachment.position == "start" else 1
        points = (
            primitive.world_points
            if endpoint_index == 0
            else tuple(reversed(primitive.world_points))
        )
        neighbor = next(
            (point for point in points[1:] if not _points_close(points[0], point)),
            None,
        )
        if neighbor is None:
            continue
        direction = _signed_direction(points[0], neighbor)
        if direction is not None:
            directions[(attachment.path, endpoint_index)] = direction
    return directions


def _route_intersects_bbox(points: tuple[Point, ...], bounds: BBox) -> bool:
    if any(_point_inside_bbox(point, bounds) for point in points):
        return True
    return any(
        _segment_intersects_bbox(start, end, bounds)
        for start, end in zip(points, points[1:])
    )


def _point_inside_station(point: tuple[float, float], bounds: BBox) -> bool:
    return (
        bounds.min_x + ORTHOGONAL_TOLERANCE < point[0] < bounds.max_x - ORTHOGONAL_TOLERANCE
        and bounds.min_y + ORTHOGONAL_TOLERANCE < point[1] < bounds.max_y - ORTHOGONAL_TOLERANCE
    )


def _box_inside(container: BBox, content: BBox) -> bool:
    return (
        container.min_x - ORTHOGONAL_TOLERANCE <= content.min_x
        and container.min_y - ORTHOGONAL_TOLERANCE <= content.min_y
        and container.max_x + ORTHOGONAL_TOLERANCE >= content.max_x
        and container.max_y + ORTHOGONAL_TOLERANCE >= content.max_y
    )


def _expanded_bbox(bounds: BBox, margin: float) -> BBox:
    return BBox(
        bounds.min_x - margin,
        bounds.min_y - margin,
        bounds.max_x + margin,
        bounds.max_y + margin,
    )


def _bounded_track_values(
    values: Iterable[float],
    anchors: Iterable[float],
    lower: float,
    upper: float,
    limit: int = 64,
) -> tuple[float, ...]:
    """Keep sparse-router tracks bounded on very large SVG drawings.

    All endpoint/stub/canvas tracks are mandatory.  If hundreds of unrelated
    device or occupied-line coordinates remain in the local box, retain the
    tracks nearest to those mandatory coordinates.  Collision checks still run
    against every obstacle, so dropping a track can only make a candidate
    unrouteable (which is reported), never permit an unsafe route.
    """

    unique = tuple(
        sorted(
            {
                float(value)
                for value in values
                if lower - ORTHOGONAL_TOLERANCE <= value <= upper + ORTHOGONAL_TOLERANCE
            }
        )
    )
    if len(unique) <= limit:
        return unique
    mandatory = {
        value
        for value in anchors
        if lower - ORTHOGONAL_TOLERANCE <= value <= upper + ORTHOGONAL_TOLERANCE
    }
    ranked = sorted(
        (value for value in unique if value not in mandatory),
        key=lambda value: (
            min(abs(value - anchor) for anchor in mandatory) if mandatory else abs(value),
            value,
        ),
    )
    keep = set(mandatory)
    keep.update(ranked[: max(0, limit - len(keep))])
    return tuple(sorted(keep))


def _segment_enters_open_bbox(start: Point, end: Point, bounds: BBox) -> bool:
    """Return true only when an axis-aligned segment enters box interior."""

    direction = _segment_direction(start, end)
    if direction == "H":
        if not (bounds.min_y < start.y < bounds.max_y):
            return False
        low = max(min(start.x, end.x), bounds.min_x)
        high = min(max(start.x, end.x), bounds.max_x)
        return high - low > ORTHOGONAL_TOLERANCE
    if direction == "V":
        if not (bounds.min_x < start.x < bounds.max_x):
            return False
        low = max(min(start.y, end.y), bounds.min_y)
        high = min(max(start.y, end.y), bounds.max_y)
        return high - low > ORTHOGONAL_TOLERANCE
    return True


def _proper_perpendicular_crossing(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
) -> bool:
    first_direction = _segment_direction(first_start, first_end)
    second_direction = _segment_direction(second_start, second_end)
    if {first_direction, second_direction} != {"H", "V"}:
        return False
    if first_direction == "H":
        horizontal_start, horizontal_end = first_start, first_end
        vertical_start, vertical_end = second_start, second_end
    else:
        horizontal_start, horizontal_end = second_start, second_end
        vertical_start, vertical_end = first_start, first_end
    return (
        min(horizontal_start.x, horizontal_end.x) + ORTHOGONAL_TOLERANCE
        < vertical_start.x
        < max(horizontal_start.x, horizontal_end.x) - ORTHOGONAL_TOLERANCE
        and min(vertical_start.y, vertical_end.y) + ORTHOGONAL_TOLERANCE
        < horizontal_start.y
        < max(vertical_start.y, vertical_end.y) - ORTHOGONAL_TOLERANCE
    )


def _points_route_length(points: Iterable[Point]) -> float:
    values = tuple(points)
    return sum(_point_distance(start, end) for start, end in zip(values, values[1:]))


def _points_route_bends(points: Iterable[Point]) -> int:
    values = tuple(points)
    directions = [
        _segment_direction(start, end)
        for start, end in zip(values, values[1:])
        if not _points_close(start, end)
    ]
    return sum(
        1
        for first, second in zip(directions, directions[1:])
        if first is not None and second is not None and first != second
    )


def _opposite_signed_direction(direction: str | None) -> str | None:
    return {
        "L": "R",
        "R": "L",
        "U": "D",
        "D": "U",
    }.get(direction)


def _point_inside_bbox(point: Point, bounds: BBox) -> bool:
    return (
        bounds.min_x - ORTHOGONAL_TOLERANCE
        <= point.x
        <= bounds.max_x + ORTHOGONAL_TOLERANCE
        and bounds.min_y - ORTHOGONAL_TOLERANCE
        <= point.y
        <= bounds.max_y + ORTHOGONAL_TOLERANCE
    )


def _segment_intersects_bbox(start: Point, end: Point, bounds: BBox) -> bool:
    dx = end.x - start.x
    dy = end.y - start.y
    lower = 0.0
    upper = 1.0
    for coefficient, distance in (
        (-dx, start.x - bounds.min_x),
        (dx, bounds.max_x - start.x),
        (-dy, start.y - bounds.min_y),
        (dy, bounds.max_y - start.y),
    ):
        if abs(coefficient) <= ORTHOGONAL_TOLERANCE:
            if distance < -ORTHOGONAL_TOLERANCE:
                return False
            continue
        ratio = distance / coefficient
        if coefficient < 0.0:
            lower = max(lower, ratio)
        else:
            upper = min(upper, ratio)
        if lower - ORTHOGONAL_TOLERANCE > upper:
            return False
    return True


def _primitive_glink_references(element: etree._Element) -> frozenset[str]:
    _psr_ids, glink_ids = _owner_reference_ids(_nearest_group(element))
    return glink_ids


def _find_protected_contacts(
    primitives: list[_Primitive],
    references: dict[tuple[int, ...], frozenset[str]],
) -> dict[tuple[int, ...], tuple[tuple[float, Point], ...]]:
    endpoints = [
        (primitive.path, point)
        for primitive in primitives
        if len(primitive.world_points) >= 2
        for point in (primitive.world_points[0], primitive.world_points[-1])
    ]
    protected: dict[tuple[int, ...], list[tuple[float, Point]]] = defaultdict(list)
    for primitive in primitives:
        if len(primitive.world_points) < 2:
            continue
        own_refs = references[primitive.path]
        if not own_refs:
            continue
        total_length = _polyline_length(primitive.world_points)
        for other_path, endpoint in endpoints:
            if other_path == primitive.path or not (own_refs & references[other_path]):
                continue
            if _points_close(endpoint, primitive.world_points[0]) or _points_close(
                endpoint, primitive.world_points[-1]
            ):
                continue
            distance = _distance_along_route(endpoint, primitive.world_points)
            if distance is None:
                continue
            if distance <= ORTHOGONAL_TOLERANCE:
                continue
            if total_length - distance <= ORTHOGONAL_TOLERANCE:
                continue
            if any(_points_close(endpoint, value[1]) for value in protected[primitive.path]):
                continue
            protected[primitive.path].append((distance, endpoint))
    return {
        path: tuple(sorted(values, key=lambda item: item[0]))
        for path, values in protected.items()
    }


def _merge_semantic_contacts(
    contacts: dict[tuple[int, ...], tuple[tuple[float, Point], ...]],
    attachments: tuple[_SemanticAttachment, ...],
    primitives: dict[tuple[int, ...], _Primitive],
) -> dict[tuple[int, ...], tuple[tuple[float, Point], ...]]:
    merged: dict[tuple[int, ...], list[tuple[float, Point]]] = {
        path: list(values) for path, values in contacts.items()
    }
    for attachment in attachments:
        if attachment.position != "interior":
            continue
        primitive = primitives.get(attachment.path)
        if primitive is None:
            continue
        distance = _distance_along_route(attachment.point, primitive.world_points)
        if distance is None:
            continue
        values = merged.setdefault(attachment.path, [])
        if any(_points_close(attachment.point, point) for _, point in values):
            continue
        values.append((distance, attachment.point))
    return {
        path: tuple(sorted(values, key=lambda item: item[0]))
        for path, values in merged.items()
    }


def _build_logical_chains(
    primitives: list[_Primitive],
    references: dict[tuple[int, ...], frozenset[str]],
    blocked_paths: set[tuple[int, ...]],
) -> tuple[
    list[tuple[tuple[_ChainMember, ...], object, object]],
    dict[object, int],
]:
    usable = [
        primitive
        for primitive in primitives
        if primitive.path not in blocked_paths and len(primitive.world_points) >= 2
    ]
    by_path = {primitive.path: primitive for primitive in usable}
    coordinate_incidents: dict[
        tuple[int, int],
        list[tuple[tuple[int, ...], int, frozenset[str], Point]],
    ] = defaultdict(list)
    for primitive in usable:
        coordinate_incidents[_point_key(primitive.world_points[0])].append(
            (primitive.path, 0, references[primitive.path], primitive.world_points[0])
        )
        coordinate_incidents[_point_key(primitive.world_points[-1])].append(
            (primitive.path, 1, references[primitive.path], primitive.world_points[-1])
        )

    endpoint_nodes: dict[tuple[tuple[int, ...], int], object] = {}
    node_incidents: dict[object, list[tuple[int, ...]]] = defaultdict(list)
    for coordinate, incidents in sorted(coordinate_incidents.items()):
        parents = list(range(len(incidents)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first: int, second: int) -> None:
            root_first = find(first)
            root_second = find(second)
            if root_first != root_second:
                parents[root_second] = root_first

        for first in range(len(incidents)):
            for second in range(first + 1, len(incidents)):
                if incidents[first][2] and incidents[first][2] & incidents[second][2]:
                    union(first, second)

        components: dict[int, list[int]] = defaultdict(list)
        for index in range(len(incidents)):
            components[find(index)].append(index)
        for component_number, indexes in enumerate(
            sorted(components.values(), key=lambda values: min(values))
        ):
            node = (coordinate, component_number)
            for index in indexes:
                path, endpoint_index, _refs, _point = incidents[index]
                endpoint_nodes[(path, endpoint_index)] = node
                node_incidents[node].append(path)

    node_degrees = {node: len(paths) for node, paths in node_incidents.items()}
    unvisited = set(by_path)
    chains: list[tuple[tuple[_ChainMember, ...], object, object]] = []

    for start_node in sorted(
        (node for node, degree in node_degrees.items() if degree != 2),
        key=repr,
    ):
        for first_path in sorted(node_incidents[start_node]):
            if first_path not in unvisited:
                continue
            members: list[_ChainMember] = []
            current_node = start_node
            current_path = first_path
            while current_path in unvisited:
                start = endpoint_nodes[(current_path, 0)]
                end = endpoint_nodes[(current_path, 1)]
                if start == current_node:
                    reversed_member = False
                    next_node = end
                elif end == current_node:
                    reversed_member = True
                    next_node = start
                else:
                    break
                members.append(_ChainMember(current_path, reversed_member))
                unvisited.remove(current_path)
                current_node = next_node
                if node_degrees.get(current_node, 0) != 2:
                    break
                candidates = [
                    path for path in node_incidents[current_node] if path in unvisited
                ]
                if not candidates:
                    break
                current_path = sorted(candidates)[0]
            if members:
                chains.append((tuple(members), start_node, current_node))

    # Pure degree-two cycles have no stable chain terminal.  Keep their
    # original primitive endpoints and simplify each primitive independently.
    for path in sorted(unvisited):
        start_node = endpoint_nodes[(path, 0)]
        end_node = endpoint_nodes[(path, 1)]
        chains.append(((_ChainMember(path, False),), start_node, end_node))

    return chains, node_degrees


def _simplify_route(
    points: Iterable[Point],
    start_direction: str | None,
    end_direction: str | None,
    obstacles: tuple[BBox, ...] = (),
    allowed_obstacles: frozenset[int] = frozenset(),
) -> tuple[Point, ...]:
    original = _merge_monotonic_collinear(points)
    if len(original) < 2:
        return original
    candidates = [original, *_candidate_routes(original)]
    valid: list[tuple[tuple[object, ...], tuple[Point, ...]]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for candidate in candidates:
        cleaned = _merge_monotonic_collinear(candidate)
        key = tuple(_point_key(point) for point in cleaned)
        if key in seen:
            continue
        seen.add(key)
        if not _route_is_valid(cleaned, original[0], original[-1]):
            continue
        if _route_adds_obstacle_intersection(
            cleaned,
            obstacles,
            allowed_obstacles,
        ):
            continue
        if start_direction and _signed_direction(cleaned[0], cleaned[1]) != start_direction:
            continue
        if end_direction and _signed_direction(cleaned[-1], cleaned[-2]) != end_direction:
            continue
        valid.append((_route_score(cleaned, original), cleaned))
    if not valid:
        return original
    best = min(valid, key=lambda item: item[0])[1]
    original_bends = _bend_count(original)
    best_bends = _bend_count(best)
    original_segments = _nonzero_segment_count(original)
    best_segments = _nonzero_segment_count(best)
    if best_bends < original_bends:
        return best
    if best_bends == original_bends and best_segments < original_segments:
        return best
    return original


def _candidate_routes(original: tuple[Point, ...]) -> list[tuple[Point, ...]]:
    start = original[0]
    end = original[-1]
    x_tracks = _candidate_tracks(
        [point.x for point in original],
        (start.x + end.x) / 2.0,
    )
    y_tracks = _candidate_tracks(
        [point.y for point in original],
        (start.y + end.y) / 2.0,
    )
    candidates: list[tuple[Point, ...]] = [
        (start, end),
        (start, Point(end.x, start.y), end),
        (start, Point(start.x, end.y), end),
    ]
    for x in x_tracks:
        candidates.append((start, Point(x, start.y), Point(x, end.y), end))
    for y in y_tracks:
        candidates.append((start, Point(start.x, y), Point(end.x, y), end))
    for x in x_tracks:
        for y in y_tracks:
            candidates.append(
                (
                    start,
                    Point(x, start.y),
                    Point(x, y),
                    Point(end.x, y),
                    end,
                )
            )
            candidates.append(
                (
                    start,
                    Point(start.x, y),
                    Point(x, y),
                    Point(x, end.y),
                    end,
                )
            )
    return candidates


def _candidate_tracks(values: Iterable[float], midpoint: float) -> tuple[float, ...]:
    unique = sorted({round(value, 9) for value in (*values, midpoint)})
    if len(unique) <= 32:
        return tuple(unique)
    # Preserve both extremes and tracks nearest the midpoint.  This bounds the
    # four-segment Cartesian product for unusually long logical chains.
    ranked = sorted(unique, key=lambda value: (abs(value - midpoint), value))[:30]
    return tuple(sorted({unique[0], unique[-1], *ranked}))


def _route_score(
    candidate: tuple[Point, ...],
    original: tuple[Point, ...],
) -> tuple[object, ...]:
    original_lengths = [
        _point_distance(start, end)
        for start, end in zip(original, original[1:])
        if not _points_close(start, end)
    ]
    short_threshold = _median(original_lengths) * 0.25 if original_lengths else 0.0
    candidate_lengths = [
        _point_distance(start, end)
        for start, end in zip(candidate, candidate[1:])
        if not _points_close(start, end)
    ]
    overlap = _route_overlap(candidate, original)
    projection_distance = sum(
        _point_to_route_distance(point, candidate) for point in original[1:-1]
    )
    short_segments = sum(length < short_threshold for length in candidate_lengths)
    coordinate_tie = tuple(
        value
        for point in candidate
        for value in (round(point.x, 9), round(point.y, 9))
    )
    return (
        _bend_count(candidate),
        -round(overlap, 9),
        round(projection_distance, 9),
        short_segments,
        round(sum(candidate_lengths), 9),
        coordinate_tie,
    )


def _route_is_valid(
    points: tuple[Point, ...],
    expected_start: Point,
    expected_end: Point,
) -> bool:
    if len(points) < 2:
        return False
    if not _points_close(points[0], expected_start) or not _points_close(points[-1], expected_end):
        return False
    return all(
        not _points_close(start, end) and _segment_direction(start, end) is not None
        for start, end in zip(points, points[1:])
    )


def _split_route_by_weights(
    points: tuple[Point, ...],
    weights: list[float],
) -> list[tuple[Point, ...]]:
    if not weights:
        return []
    total_length = _polyline_length(points)
    total_weight = sum(weights)
    boundaries = [0.0]
    cumulative = 0.0
    for weight in weights[:-1]:
        cumulative += weight
        boundaries.append(total_length * cumulative / total_weight)
    boundaries.append(total_length)
    return [
        _subroute_between_distances(points, start, end)
        for start, end in zip(boundaries, boundaries[1:])
    ]


def _subroute_between_distances(
    points: tuple[Point, ...],
    start_distance: float,
    end_distance: float,
) -> tuple[Point, ...]:
    cumulative = [0.0]
    for start, end in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + _point_distance(start, end))
    result = [_point_at_distance(points, cumulative, start_distance)]
    for index in range(1, len(points) - 1):
        if start_distance + ORTHOGONAL_TOLERANCE < cumulative[index] < end_distance - ORTHOGONAL_TOLERANCE:
            result.append(points[index])
    result.append(_point_at_distance(points, cumulative, end_distance))
    return _merge_monotonic_collinear(result)


def _point_at_distance(
    points: tuple[Point, ...],
    cumulative: list[float],
    distance: float,
) -> Point:
    if distance <= ORTHOGONAL_TOLERANCE:
        return points[0]
    if cumulative[-1] - distance <= ORTHOGONAL_TOLERANCE:
        return points[-1]
    for index, (start_distance, end_distance) in enumerate(
        zip(cumulative, cumulative[1:])
    ):
        if start_distance - ORTHOGONAL_TOLERANCE <= distance <= end_distance + ORTHOGONAL_TOLERANCE:
            segment_length = end_distance - start_distance
            if segment_length <= ORTHOGONAL_TOLERANCE:
                continue
            ratio = (distance - start_distance) / segment_length
            start = points[index]
            end = points[index + 1]
            return Point(
                start.x + (end.x - start.x) * ratio,
                start.y + (end.y - start.y) * ratio,
            )
    return points[-1]


def _insert_route_anchors(
    points: tuple[Point, ...],
    anchors: tuple[tuple[float, Point], ...],
) -> tuple[Point, ...]:
    route_points = tuple(points)
    positioned = [(0.0, points[0])]
    cumulative = 0.0
    for start, end in zip(route_points, route_points[1:]):
        cumulative += _point_distance(start, end)
        positioned.append((cumulative, end))
    for distance, anchor in anchors:
        snapped = _snap_point_to_route(anchor, route_points)
        positioned.append((distance, snapped))
    positioned.sort(key=lambda item: item[0])
    return _deduplicate_points(point for _, point in positioned)


def _snap_point_to_route(point: Point, route: Iterable[Point]) -> Point:
    return next(
        (
            existing
            for existing in route
            if _point_distance(existing, point) <= ROUTE_JOIN_TOLERANCE
        ),
        point,
    )


def _route_interval(
    points: tuple[Point, ...],
    start: Point,
    end: Point,
) -> tuple[Point, ...]:
    start_index = next(
        index for index, point in enumerate(points) if _points_close(point, start)
    )
    end_index = next(
        index
        for index in range(start_index + 1, len(points))
        if _points_close(points[index], end)
    )
    return points[start_index : end_index + 1]


def _combine_routes(parts: Iterable[tuple[Point, ...]]) -> tuple[Point, ...]:
    combined: list[Point] = []
    for part in parts:
        if not part:
            continue
        if combined:
            gap = _point_distance(combined[-1], part[0])
            if gap > ROUTE_JOIN_TOLERANCE:
                raise ValueError("引用相容的逻辑线路链在几何上不连续")
            # Snap only the internal combined representation.  Individual
            # SVG primitive endpoints remain governed by their own anchor
            # constraints and are not rewritten here.
            part = (combined[-1], *part[1:])
        if combined:
            combined.extend(part[1:])
        else:
            combined.extend(part)
    return _deduplicate_points(combined)


def _merge_monotonic_collinear(
    points: Iterable[Point],
    protected: Iterable[Point] = (),
) -> tuple[Point, ...]:
    values = list(_deduplicate_points(points))
    protected_points = tuple(protected)
    changed = True
    while changed and len(values) >= 3:
        changed = False
        output = [values[0]]
        for index in range(1, len(values) - 1):
            previous = output[-1]
            current = values[index]
            following = values[index + 1]
            is_protected = any(_points_close(current, point) for point in protected_points)
            first_direction = _signed_direction(previous, current)
            second_direction = _signed_direction(current, following)
            if (
                not is_protected
                and first_direction is not None
                and first_direction == second_direction
            ):
                changed = True
                continue
            output.append(current)
        output.append(values[-1])
        values = output
    return tuple(values)


def _deduplicate_points(points: Iterable[Point]) -> tuple[Point, ...]:
    result: list[Point] = []
    for point in points:
        if not result or not _points_close(result[-1], point):
            result.append(point)
    return tuple(result)


def _anchors_appear_in_order(
    route: Iterable[Point],
    anchors: Iterable[Point],
) -> bool:
    values = tuple(route)
    previous_distance = -ORTHOGONAL_TOLERANCE
    for anchor in anchors:
        distance = next(
            (
                candidate
                for candidate in _distances_along_route(anchor, values)
                if candidate + ORTHOGONAL_TOLERANCE >= previous_distance
            ),
            None,
        )
        if distance is None:
            return False
        previous_distance = distance
    return True


def _signed_direction(start: Point, end: Point) -> str | None:
    direction = _segment_direction(start, end)
    if direction == "H":
        return "R" if end.x > start.x else "L"
    if direction == "V":
        return "D" if end.y > start.y else "U"
    return None


def _endpoint_outward_direction(
    points: Iterable[Point],
    side: EndpointSide,
) -> str | None:
    """Return endpoint direction after ignoring join-tolerance rounding shims."""

    values = tuple(points)
    if len(values) < 2:
        return None
    if side is EndpointSide.START:
        endpoint = values[0]
        adjacent_points = values[1:]
    else:
        endpoint = values[-1]
        adjacent_points = tuple(reversed(values[:-1]))
    for adjacent in adjacent_points:
        if _point_distance(adjacent, endpoint) <= ROUTE_JOIN_TOLERANCE:
            continue
        return _signed_direction(adjacent, endpoint)
    return None


def _bend_count(points: Iterable[Point]) -> int:
    values = tuple(points)
    directions = [
        _segment_direction(start, end)
        for start, end in zip(values, values[1:])
        if not _points_close(start, end)
    ]
    return sum(
        first != second
        for first, second in zip(directions, directions[1:])
        if first is not None and second is not None
    )


def _nonzero_segment_count(points: Iterable[Point]) -> int:
    values = tuple(points)
    return sum(
        not _points_close(start, end)
        for start, end in zip(values, values[1:])
    )


def _polyline_length(points: Iterable[Point]) -> float:
    values = tuple(points)
    return sum(_point_distance(start, end) for start, end in zip(values, values[1:]))


def _polyline_length_euclidean(points: Iterable[Point]) -> float:
    values = tuple(points)
    return sum(
        math.hypot(end.x - start.x, end.y - start.y)
        for start, end in zip(values, values[1:])
    )


def _point_distance(first: Point, second: Point) -> float:
    return abs(first.x - second.x) + abs(first.y - second.y)


def _distance_along_route(point: Point, route: Iterable[Point]) -> float | None:
    distances = _distances_along_route(point, route)
    return distances[0] if distances else None


def _distances_along_route(
    point: Point,
    route: Iterable[Point],
) -> tuple[float, ...]:
    values = tuple(route)
    cumulative = 0.0
    distances: list[float] = []
    for start, end in zip(values, values[1:]):
        if _point_on_segment(point, start, end):
            distance = cumulative + _point_distance(start, point)
            if (
                not distances
                or abs(distance - distances[-1]) > ORTHOGONAL_TOLERANCE
            ):
                distances.append(distance)
        cumulative += _point_distance(start, end)
    return tuple(distances)


def _point_on_segment(point: Point, start: Point, end: Point) -> bool:
    dx = end.x - start.x
    dy = end.y - start.y
    cross = (point.x - start.x) * dy - (point.y - start.y) * dx
    scale = max(abs(dx) + abs(dy), 1.0)
    if abs(cross) > ORTHOGONAL_TOLERANCE * scale:
        return False
    return (
        min(start.x, end.x) - ORTHOGONAL_TOLERANCE
        <= point.x
        <= max(start.x, end.x) + ORTHOGONAL_TOLERANCE
        and min(start.y, end.y) - ORTHOGONAL_TOLERANCE
        <= point.y
        <= max(start.y, end.y) + ORTHOGONAL_TOLERANCE
    )


def _point_on_route(point: Point, route: Iterable[Point]) -> bool:
    values = tuple(route)
    return any(
        _point_on_segment(point, start, end)
        for start, end in zip(values, values[1:])
    )


def _same_forward_ray(origin: Point, old: Point, new: Point) -> bool:
    old_vector = Point(old.x - origin.x, old.y - origin.y)
    new_vector = Point(new.x - origin.x, new.y - origin.y)
    old_length = _point_distance(origin, old)
    new_length = _point_distance(origin, new)
    if old_length <= ORTHOGONAL_TOLERANCE or new_length <= ORTHOGONAL_TOLERANCE:
        return False
    cross = abs(old_vector.x * new_vector.y - old_vector.y * new_vector.x)
    scale = max(old_length * new_length, 1.0)
    return (
        cross <= ORTHOGONAL_TOLERANCE * scale
        and old_vector.x * new_vector.x + old_vector.y * new_vector.y > 0.0
    )


def _segments_touch_or_cross(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
) -> bool:
    def orientation(a: Point, b: Point, c: Point) -> float:
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)

    first = orientation(first_start, first_end, second_start)
    second = orientation(first_start, first_end, second_end)
    third = orientation(second_start, second_end, first_start)
    fourth = orientation(second_start, second_end, first_end)
    scale = max(
        _point_distance(first_start, first_end),
        _point_distance(second_start, second_end),
        1.0,
    )
    tolerance = ORTHOGONAL_TOLERANCE * scale
    if abs(first) <= tolerance and _point_on_segment(second_start, first_start, first_end):
        return True
    if abs(second) <= tolerance and _point_on_segment(second_end, first_start, first_end):
        return True
    if abs(third) <= tolerance and _point_on_segment(first_start, second_start, second_end):
        return True
    if abs(fourth) <= tolerance and _point_on_segment(first_end, second_start, second_end):
        return True
    return (first > tolerance) != (second > tolerance) and (
        third > tolerance
    ) != (fourth > tolerance)


def _routes_touch(first: _Primitive, second: _Primitive) -> bool:
    first_points = first.world_points
    second_points = second.world_points
    return any(
        _segments_touch_or_cross(start, end, other_start, other_end)
        for start, end in zip(first_points, first_points[1:])
        for other_start, other_end in zip(second_points, second_points[1:])
    )


def _route_contact_paths(
    primitive: _Primitive | None,
    primitives: dict[tuple[int, ...], _Primitive],
) -> frozenset[tuple[int, ...]]:
    if primitive is None:
        return frozenset()
    return frozenset(
        path
        for path, other in primitives.items()
        if path != primitive.path and _routes_touch(primitive, other)
    )


def _endpoint_contact_paths(
    primitive: _Primitive | None,
    primitives: dict[tuple[int, ...], _Primitive],
    side: EndpointSide,
) -> frozenset[tuple[int, ...]]:
    """Return contacts involving only the segment changed by an endpoint repair.

    A topology repair moves one endpoint and leaves every other route point
    unchanged.  Comparing that one endpoint segment against each other route
    is equivalent to a full route-contact comparison for detecting newly
    introduced contacts, while avoiding an all-pairs segment scan for every
    candidate on a large drawing.
    """
    if primitive is None or len(primitive.world_points) < 2:
        return frozenset()
    points = primitive.world_points
    if side is EndpointSide.START:
        changed_start, changed_end = points[0], points[1]
    else:
        changed_start, changed_end = points[-2], points[-1]
    contacts: set[tuple[int, ...]] = set()
    for path, other in primitives.items():
        if path == primitive.path:
            continue
        if any(
            _segments_touch_or_cross(
                changed_start,
                changed_end,
                other_start,
                other_end,
            )
            for other_start, other_end in zip(
                other.world_points,
                other.world_points[1:],
            )
        ):
            contacts.add(path)
    return frozenset(contacts)


def _endpoint_station_pairs(
    primitive: _Primitive | None,
    stations: tuple[_StationBox, ...],
    side: EndpointSide,
) -> frozenset[tuple[tuple[int, ...], str]]:
    """Return station-clearance hits on the endpoint segment only."""
    if primitive is None or len(primitive.world_points) < 2:
        return frozenset()
    points = primitive.world_points
    if side is EndpointSide.START:
        changed = (points[0], points[1])
    else:
        changed = (points[-2], points[-1])
    obstacles = _station_obstacle_boxes(primitive, stations)
    return frozenset(
        (primitive.path, station.station_object_id)
        for station, obstacle in zip(stations, obstacles)
        if _route_intersects_bbox(changed, obstacle)
    )


def _route_overlap(first: Iterable[Point], second: Iterable[Point]) -> float:
    first_points = tuple(first)
    second_points = tuple(second)
    return sum(
        _segment_overlap_length(first_start, first_end, second_start, second_end)
        for first_start, first_end in zip(first_points, first_points[1:])
        for second_start, second_end in zip(second_points, second_points[1:])
    )


def _segment_overlap_length(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point,
) -> float:
    first_direction = _segment_direction(first_start, first_end)
    second_direction = _segment_direction(second_start, second_end)
    if first_direction is None or first_direction != second_direction:
        return 0.0
    if first_direction == "H":
        if abs(first_start.y - second_start.y) > ORTHOGONAL_TOLERANCE:
            return 0.0
        return max(
            0.0,
            min(max(first_start.x, first_end.x), max(second_start.x, second_end.x))
            - max(min(first_start.x, first_end.x), min(second_start.x, second_end.x)),
        )
    if abs(first_start.x - second_start.x) > ORTHOGONAL_TOLERANCE:
        return 0.0
    return max(
        0.0,
        min(max(first_start.y, first_end.y), max(second_start.y, second_end.y))
        - max(min(first_start.y, first_end.y), min(second_start.y, second_end.y)),
    )


def _point_to_route_distance(point: Point, route: Iterable[Point]) -> float:
    values = tuple(route)
    return min(
        _point_to_segment_distance(point, start, end)
        for start, end in zip(values, values[1:])
    )


def _point_to_segment_distance(point: Point, start: Point, end: Point) -> float:
    if _segment_direction(start, end) == "H":
        clamped_x = min(max(point.x, min(start.x, end.x)), max(start.x, end.x))
        return abs(point.x - clamped_x) + abs(point.y - start.y)
    clamped_y = min(max(point.y, min(start.y, end.y)), max(start.y, end.y))
    return abs(point.x - start.x) + abs(point.y - clamped_y)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _point_key(point: Point) -> tuple[int, int]:
    return (round(point.x * 1_000_000), round(point.y * 1_000_000))


def _zero_length_segment_keys(
    points: Iterable[Point],
) -> tuple[tuple[int, int], ...]:
    values = tuple(points)
    return tuple(
        _point_key(start)
        for start, end in zip(values, values[1:])
        if _points_close(start, end)
    )


def _routes_close(first: Iterable[Point], second: Iterable[Point]) -> bool:
    first_values = tuple(first)
    second_values = tuple(second)
    return len(first_values) == len(second_values) and all(
        _points_close(first_point, second_point)
        for first_point, second_point in zip(first_values, second_values)
    )


def _points_close_with_tolerance(
    first: Point,
    second: Point,
    tolerance: float,
) -> bool:
    return (
        abs(first.x - second.x) <= tolerance
        and abs(first.y - second.y) <= tolerance
    )


def _routes_close_with_tolerance(
    first: Iterable[Point],
    second: Iterable[Point],
    tolerance: float,
) -> bool:
    first_values = tuple(first)
    second_values = tuple(second)
    return len(first_values) == len(second_values) and all(
        _points_close_with_tolerance(first_point, second_point, tolerance)
        for first_point, second_point in zip(first_values, second_values)
    )
