from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from statistics import median
from typing import Callable

WorldPoint = tuple[float, float]
WorldBox = tuple[float, float, float, float]
XmlPath = tuple[int, ...]
ProgressCallback = Callable[[str, int], None]
CancelCheck = Callable[[], bool]


class BoundarySide(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"


class MacroNodeKind(str, Enum):
    STATION = "station"
    EXTERNAL_DEVICE = "external_device"
    EXTERNAL_JUNCTION = "external_junction"
    EXTERNAL_ENDPOINT = "external_endpoint"


class MacroLayoutMode(str, Enum):
    ONE_SIDE = "one_side"
    TWO_HORIZONTAL = "two_horizontal"
    TWO_VERTICAL = "two_vertical"
    FOUR_SIDE = "four_side"
    BALANCED = "balanced"


class MacroIssueCode(str, Enum):
    MACRO_SNAPSHOT_FAILED = "MACRO_SNAPSHOT_FAILED"
    BOUNDARY_PORT_AMBIGUOUS = "BOUNDARY_PORT_AMBIGUOUS"
    STRUCTURAL_GRAPH_INCOMPLETE = "STRUCTURAL_GRAPH_INCOMPLETE"
    LAYOUT_HUB_NOT_FOUND = "LAYOUT_HUB_NOT_FOUND"
    LAYOUT_FOREST_INVALID = "LAYOUT_FOREST_INVALID"
    LAYOUT_ORDER_FAILED = "LAYOUT_ORDER_FAILED"
    ABSTRACT_LAYOUT_EXHAUSTED = "ABSTRACT_LAYOUT_EXHAUSTED"
    MACRO_PHYSICALIZATION_FAILED = "MACRO_PHYSICALIZATION_FAILED"
    MACRO_ROUTE_FAILED = "MACRO_ROUTE_FAILED"
    MACRO_LAYOUT_CANCELLED = "MACRO_LAYOUT_CANCELLED"
    MACRO_LAYOUT_INTERNAL_ERROR = "MACRO_LAYOUT_INTERNAL_ERROR"


class RestorationIssueCode(str, Enum):
    RESTORE_SESSION_INCOMPLETE = "RESTORE_SESSION_INCOMPLETE"
    RESTORE_OWNER_AMBIGUOUS = "RESTORE_OWNER_AMBIGUOUS"
    RESTORE_TARGET_SIZE_MISMATCH = "RESTORE_TARGET_SIZE_MISMATCH"
    RESTORE_NODE_COLLISION = "RESTORE_NODE_COLLISION"
    RESTORE_ROUTE_INTERVAL_CONFLICT = "RESTORE_ROUTE_INTERVAL_CONFLICT"
    RESTORE_ROUTE_APPLY_FAILED = "RESTORE_ROUTE_APPLY_FAILED"
    RESTORE_LOCAL_ROUTE_FAILED = "RESTORE_LOCAL_ROUTE_FAILED"
    RESTORE_RIGIDITY_VIOLATION = "RESTORE_RIGIDITY_VIOLATION"
    RESTORE_WRONG_ATTACHMENT = "RESTORE_WRONG_ATTACHMENT"
    RESTORE_GEOMETRY_VIOLATION = "RESTORE_GEOMETRY_VIOLATION"
    RESTORE_VALIDATION_FAILED = "RESTORE_VALIDATION_FAILED"
    RESTORE_CANCELLED = "RESTORE_CANCELLED"
    RESTORE_INTERNAL_ERROR = "RESTORE_INTERNAL_ERROR"


@dataclass(frozen=True, slots=True)
class MacroLayoutConfig:
    unit_distance: float
    node_gap: float
    clearance: float
    track_spacing: float
    port_stub_length: float
    canvas_padding_ratio: float = 0.05
    exhaustive_permutation_limit: int = 40_320
    ga_population: int = 100
    ga_crossover_probability: float = 0.85
    ga_mutation_probability: float = 0.25
    ga_elite_count: int = 20
    ga_generations: int = 80
    physical_candidate_limit: int = 12
    max_astar_states: int = 20_000
    astar_heuristic_weight: float = 1.0
    max_ripup_passes: int = 1
    routing_success_limit: int = 2
    component_gap_cells: int = 3
    target_canvas_aspect: float = 1.6
    refinement_enabled: bool = True
    refinement_length_limit_ratio: float = 1.10
    refinement_time_limit_seconds: float = 60.0
    refinement_problem_node_limit: int = 24
    refinement_proxy_candidate_limit: int = 128
    refinement_route_candidate_limit: int = 8
    refinement_move_rounds: int = 2
    refinement_slide_limit: int = 64
    refinement_bend_weight: float = 2.0
    refinement_crossing_weight: float = 8.0
    refinement_line_spacing_weight: float = 1.0
    refinement_node_spacing_weight: float = 0.5
    refinement_movement_weight: float = 0.02
    first_feasible_candidate: bool = False

    def __post_init__(self) -> None:
        positive = (
            self.unit_distance,
            self.node_gap,
            self.clearance,
            self.track_spacing,
            self.port_stub_length,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("macro layout distances must be positive")
        if self.node_gap <= self.track_spacing:
            raise ValueError("node gap must exceed track spacing")
        if not 0.0 <= self.canvas_padding_ratio <= 1.0:
            raise ValueError("canvas padding ratio must be between zero and one")
        if self.ga_population < 2 or self.ga_elite_count < 1:
            raise ValueError("GA population and elite count must be positive")
        if self.component_gap_cells < 1:
            raise ValueError("component gap cells must be positive")
        if self.target_canvas_aspect <= 0.0:
            raise ValueError("target canvas aspect must be positive")
        if self.astar_heuristic_weight < 1.0:
            raise ValueError("A* heuristic weight must be at least one")
        if self.routing_success_limit < 1:
            raise ValueError("routing success limit must be positive")
        if self.refinement_length_limit_ratio < 1.0:
            raise ValueError("refinement length limit ratio must be at least one")
        if self.refinement_time_limit_seconds <= 0.0:
            raise ValueError("refinement time limit must be positive")
        integer_limits = (
            self.refinement_problem_node_limit,
            self.refinement_proxy_candidate_limit,
            self.refinement_route_candidate_limit,
            self.refinement_move_rounds,
        )
        if any(value < 1 for value in integer_limits):
            raise ValueError("refinement search limits must be positive")
        if self.refinement_slide_limit < 0:
            raise ValueError("refinement slide limit cannot be negative")
        if any(
            value < 0.0
            for value in (
                self.refinement_bend_weight,
                self.refinement_crossing_weight,
                self.refinement_line_spacing_weight,
                self.refinement_node_spacing_weight,
                self.refinement_movement_weight,
            )
        ):
            raise ValueError("refinement weights must be non-negative")

    @classmethod
    def from_station_boxes(
        cls,
        stations: tuple[SourceStation, ...],
    ) -> "MacroLayoutConfig":
        short_sides = [min(item.width, item.height) for item in stations]
        unit = max(float(median(short_sides)) if short_sides else 10.0, 1.0)
        return cls(
            unit_distance=unit,
            node_gap=unit * 1.5,
            clearance=unit * 0.05,
            track_spacing=unit * 0.12,
            port_stub_length=unit * 0.25,
        )


@dataclass(frozen=True, slots=True)
class SourceStation:
    key: str
    station_id: str
    bounds: WorldBox
    member_paths: tuple[XmlPath, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("station dimensions must be positive")

    @property
    def width(self) -> float:
        return self.bounds[2] - self.bounds[0]

    @property
    def height(self) -> float:
        return self.bounds[3] - self.bounds[1]


@dataclass(frozen=True, slots=True)
class SourceLine:
    path: XmlPath
    svg_id: str
    points: tuple[WorldPoint, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    chain_keys: tuple[str, ...]
    document_order: int
    dashed: bool


@dataclass(frozen=True, slots=True)
class SourceTopologyNode:
    key: str
    kind: MacroNodeKind
    point: WorldPoint
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    station_id: str | None
    bounds: WorldBox | None = None
    member_paths: tuple[XmlPath, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceChain:
    key: str
    member_paths: tuple[XmlPath, ...]
    endpoint_node_keys: tuple[str, str]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    reference_conflict: bool
    points: tuple[WorldPoint, ...] = ()


@dataclass(frozen=True, slots=True)
class GlobalGraphicsInput:
    stations: tuple[SourceStation, ...]
    lines: tuple[SourceLine, ...]
    topology_nodes: tuple[SourceTopologyNode, ...]
    chains: tuple[SourceChain, ...]
    config: MacroLayoutConfig


@dataclass(frozen=True, slots=True)
class BoundaryPort:
    key: str
    station_key: str
    chain_key: str
    source_paths: tuple[XmlPath, ...]
    local_point: WorldPoint
    side: BoundarySide
    outward_direction: WorldPoint
    local_stub_end: WorldPoint
    shared_group_key: str
    evidence: str


@dataclass(frozen=True, slots=True)
class StationMacro:
    key: str
    station_id: str
    width: float
    height: float
    member_paths: tuple[XmlPath, ...]
    ports: tuple[BoundaryPort, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]


@dataclass(frozen=True, slots=True)
class ExternalAtomicNode:
    key: str
    kind: MacroNodeKind
    width: float
    height: float
    source_point: WorldPoint
    member_paths: tuple[XmlPath, ...]
    object_ids: frozenset[str]
    glink_refs: frozenset[str]
    ports: tuple[BoundaryPort, ...] = ()
    source_bounds: WorldBox | None = None


@dataclass(frozen=True, slots=True)
class StructuralEdge:
    key: str
    start_node: str
    end_node: str
    start_port: str | None
    end_port: str | None
    chain_key: str
    member_paths: tuple[XmlPath, ...]
    evidence_weight: int


@dataclass(frozen=True, slots=True)
class MacroIssue:
    code: MacroIssueCode
    key: str
    detail: str
    object_ids: tuple[str, ...] = ()
    paths: tuple[XmlPath, ...] = ()


@dataclass(frozen=True, slots=True)
class MacroSnapshot:
    stations: tuple[StationMacro, ...]
    atomic_nodes: tuple[ExternalAtomicNode, ...]
    edges: tuple[StructuralEdge, ...]
    issues: tuple[MacroIssue, ...]


@dataclass(frozen=True, slots=True)
class LayoutGraph:
    station_nodes: tuple[StationMacro, ...]
    atomic_nodes: tuple[ExternalAtomicNode, ...]
    edges: tuple[StructuralEdge, ...]
    components: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class MacroPruningResult:
    original_component_count: int = 0
    retained_component_count: int = 0
    removed_station_keys: tuple[str, ...] = ()
    removed_atomic_node_keys: tuple[str, ...] = ()
    removed_edge_keys: tuple[str, ...] = ()
    removed_node_member_paths: tuple[XmlPath, ...] = ()
    removed_edge_member_paths: tuple[XmlPath, ...] = ()

    @property
    def removed_component_count(self) -> int:
        return self.original_component_count - self.retained_component_count


@dataclass(frozen=True, slots=True)
class LayoutFeeder:
    key: str
    component_key: str
    hub_key: str
    root_node: str
    node_keys: tuple[str, ...]
    tree_edge_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LayoutComponent:
    key: str
    node_keys: tuple[str, ...]
    hub_key: str
    tree_edge_keys: tuple[str, ...]
    chord_edge_keys: tuple[str, ...]
    feeders: tuple[LayoutFeeder, ...]


@dataclass(frozen=True, slots=True)
class LayoutForest:
    components: tuple[LayoutComponent, ...]


@dataclass(frozen=True, slots=True)
class FeederOrder:
    component_key: str
    feeder_keys: tuple[str, ...]
    method: str
    fitness: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class AbstractPlacement:
    node_key: str
    grid_x: int
    grid_y: int
    side: BoundarySide


@dataclass(frozen=True, slots=True)
class AbstractLayoutCandidate:
    key: str
    mode: MacroLayoutMode
    placements: tuple[AbstractPlacement, ...]
    estimated_score: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PhysicalPlacement:
    node_key: str
    bounds: WorldBox
    port_points: tuple[tuple[str, WorldPoint], ...]


@dataclass(frozen=True, slots=True)
class PhysicalLayoutCandidate:
    abstract_key: str
    mode: MacroLayoutMode
    placements: tuple[PhysicalPlacement, ...]
    canvas_bounds: WorldBox


@dataclass(frozen=True, slots=True)
class MacroRoute:
    edge_key: str
    chain_key: str
    points: tuple[WorldPoint, ...]
    shared_prefix: tuple[WorldPoint, ...]
    crossings: int
    bends: int
    length: float
    shared_stubs: tuple[tuple[WorldPoint, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class MacroLayoutMetrics:
    station_count: int
    atomic_node_count: int
    component_count: int
    port_count: int
    feeder_count: int
    tree_edge_count: int
    chord_edge_count: int
    route_count: int
    crossings: int
    bends: int
    total_length: float


@dataclass(frozen=True, slots=True)
class MacroRoutingResult:
    routes: tuple[MacroRoute, ...]
    issues: tuple[MacroIssue, ...]
    crossings: int
    bends: int
    total_length: float


class MacroRefinementStopReason(str, Enum):
    NO_IMPROVEMENT = "no_improvement"
    EVALUATION_LIMIT = "evaluation_limit"
    TIME_LIMIT = "time_limit"
    BASELINE_RETAINED = "baseline_retained"


@dataclass(frozen=True, slots=True)
class AestheticMetrics:
    total_length: float
    bends: int
    crossings: int
    line_spacing_penalty: float
    node_spacing_penalty: float
    movement: float
    aesthetic_cost: float


@dataclass(frozen=True, slots=True, eq=False)
class MacroRefinementResult:
    abstract: AbstractLayoutCandidate
    physical: PhysicalLayoutCandidate
    routing: MacroRoutingResult
    baseline_metrics: AestheticMetrics
    final_metrics: AestheticMetrics
    evaluated_proxy_candidates: int
    routed_candidates: int
    accepted_node_moves: int
    accepted_track_moves: int
    stop_reason: MacroRefinementStopReason
    elapsed_seconds: float
    diagnostics: tuple[str, ...]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MacroRefinementResult):
            return NotImplemented
        return (
            self.abstract == other.abstract
            and self.physical == other.physical
            and self.routing == other.routing
            and self.baseline_metrics == other.baseline_metrics
            and self.final_metrics == other.final_metrics
            and self.evaluated_proxy_candidates == other.evaluated_proxy_candidates
            and self.routed_candidates == other.routed_candidates
            and self.accepted_node_moves == other.accepted_node_moves
            and self.accepted_track_moves == other.accepted_track_moves
            and self.stop_reason == other.stop_reason
            and self.diagnostics == other.diagnostics
        )


@dataclass(frozen=True, slots=True)
class MacroLayoutSession:
    graph: LayoutGraph
    forest: LayoutForest
    orders: tuple[FeederOrder, ...]
    abstract: AbstractLayoutCandidate
    physical: PhysicalLayoutCandidate
    routing: MacroRoutingResult
    metrics: MacroLayoutMetrics
    restoration_ledger: tuple[tuple[str, tuple[XmlPath, ...]], ...]
    preview_svg: str = ""
    refinement: MacroRefinementResult | None = None
    pruning: MacroPruningResult = MacroPruningResult()


@dataclass(frozen=True, slots=True)
class RestorationIssue:
    code: RestorationIssueCode
    key: str
    detail: str
    object_ids: tuple[str, ...] = ()
    paths: tuple[XmlPath, ...] = ()


@dataclass(frozen=True, slots=True)
class GlobalNodeMutation:
    node_key: str
    owner_paths: tuple[XmlPath, ...]
    dx: float
    dy: float
    source_bounds: WorldBox
    target_bounds: WorldBox


@dataclass(frozen=True, slots=True)
class GlobalRouteMutation:
    chain_key: str
    member_paths: tuple[XmlPath, ...]
    expected_points: tuple[WorldPoint, ...]
    shared_prefix: tuple[WorldPoint, ...]
    locally_repaired: bool
    shared_stubs: tuple[tuple[WorldPoint, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class GlobalRestorationMetrics:
    moved_stations: int
    moved_atomic_nodes: int
    written_chains: int
    written_members: int
    locally_repaired_chains: int
    route_crossings: int
    route_bends: int
    route_total_length: float


@dataclass(frozen=True, slots=True)
class GlobalRestorationResult:
    node_mutations: tuple[GlobalNodeMutation, ...]
    route_mutations: tuple[GlobalRouteMutation, ...]
    metrics: GlobalRestorationMetrics
    warnings: tuple[str, ...]
    validation_errors: tuple[str, ...] = ()


class MacroLayoutFailure(RuntimeError):
    def __init__(self, issue: MacroIssue):
        super().__init__(f"{issue.code.value}: {issue.detail}")
        self.issue = issue


class MacroLayoutCancelled(MacroLayoutFailure):
    def __init__(self) -> None:
        super().__init__(
            MacroIssue(
                MacroIssueCode.MACRO_LAYOUT_CANCELLED,
                "layout",
                "用户取消宏节点布局",
            )
        )


class GlobalRestorationFailure(RuntimeError):
    def __init__(self, issue: RestorationIssue):
        super().__init__(f"{issue.code.value} [{issue.key}]: {issue.detail}")
        self.issue = issue


class GlobalRestorationCancelled(GlobalRestorationFailure):
    def __init__(self) -> None:
        super().__init__(
            RestorationIssue(
                RestorationIssueCode.RESTORE_CANCELLED,
                "restoration",
                "用户取消恢复站房",
            )
        )
