"""Immutable domain models for auditable GRIDSKETCH business diagrams.

The topology model deliberately stores an incidence graph. It does not expose
equipment-to-equipment or connectivity-node-to-connectivity-node shortcut
edges, because those shortcuts hide terminal evidence and can invent cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Mapping


MODULE_DISTRIBUTION_NAME = "grid-diagrams"
MODULE_IMPORT_NAME = "grid_diagrams"
MODULE_VERSION = "0.3.0"


@dataclass(frozen=True)
class CodeSnapshot:
    """Stable code identity without claiming an unavailable Git revision."""

    package_name: str = MODULE_DISTRIBUTION_NAME
    module_name: str = MODULE_IMPORT_NAME
    module_version: str = MODULE_VERSION
    snapshot_basis: str = "declared_module_version"
    snapshot_id: str = ""

    def __post_init__(self) -> None:
        for field_name in (
            "package_name",
            "module_name",
            "module_version",
            "snapshot_basis",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"CodeSnapshot.{field_name} must not be empty")
        if not self.snapshot_id:
            object.__setattr__(
                self,
                "snapshot_id",
                f"{self.package_name}@{self.module_version}",
            )
        elif not isinstance(self.snapshot_id, str):
            raise TypeError("CodeSnapshot.snapshot_id must be a string")


@dataclass(frozen=True)
class OutputTraceability:
    """Version evidence copied to every generated companion JSON file."""

    preprocessing_version: str
    module_version: str = MODULE_VERSION
    code_snapshot: CodeSnapshot = field(default_factory=CodeSnapshot)

    def __post_init__(self) -> None:
        if not isinstance(self.preprocessing_version, str) or not (
            self.preprocessing_version.strip()
        ):
            raise ValueError("preprocessing_version must not be empty")
        if not isinstance(self.module_version, str) or not self.module_version.strip():
            raise ValueError("module_version must not be empty")
        if self.module_version != self.code_snapshot.module_version:
            raise ValueError(
                "module_version must match code_snapshot.module_version"
            )


class NodeScope(str, Enum):
    DISTRIBUTION = "distribution"
    TRANSMISSION = "transmission"
    SHARED = "shared"


class NodeKind(str, Enum):
    EQUIPMENT = "equipment"
    LINE_END = "line_end"
    TERMINAL = "terminal"
    CONNECTIVITY_NODE = "connectivity_node"


class TopologyEdgeKind(str, Enum):
    """The complete allow-list of physical incidence edge kinds."""

    EQUIPMENT_TERMINAL = "equipment_terminal"
    LINE_END_TERMINAL = "line_end_terminal"
    TERMINAL_CONNECTIVITY_NODE = "terminal_connectivity_node"


class DiagnosticSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class SelectorMatch(str, Enum):
    RAW_ID = "raw_id"
    EXACT_NAME = "exact_name"
    UNIQUE_NAME_PREFIX = "unique_name_prefix"


class EquipmentState(str, Enum):
    """Effective state used by traversal."""

    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class OperatingBasis(str, Enum):
    """Evidence basis that keeps assumed and measured states distinct."""

    TELEMETRY = "telemetry"
    NO_TELEMETRY = "no_telemetry"
    TELEMETRY_CONFLICT = "telemetry_conflict"
    TELEMETRY_UNKNOWN = "telemetry_unknown"
    SVG_GRAPHIC_OPEN = "svg_graphic_open"


class TieAuditClass(str, Enum):
    CONFIRMED_OPEN_TIE = "confirmed_open_tie"
    OPEN_STRUCTURAL_RELATION = "open_structural_relation"
    CLOSED_CROSS_FEEDER = "closed_cross_feeder_boundary"
    ASSUMED_CLOSED_CROSS_FEEDER = "assumed_closed_cross_feeder"
    UNKNOWN_STATE_CROSS_FEEDER = "unknown_state_cross_feeder_boundary"
    CONFLICT_STATE_CROSS_FEEDER = "conflict_state_cross_feeder_boundary"
    SAME_FEEDER = "same_feeder_section_switch"
    SOURCE_UNREACHABLE = "source_bus_unreachable"
    SIDES_ALREADY_CONNECTED = "sides_already_connected_without_candidate"
    TERMINAL_ROOM_EXCLUDED = "terminal_room_excluded"
    MISSING_SIDE = "side_feeder_evidence_missing"
    AMBIGUOUS_SIDE = "side_feeder_evidence_ambiguous"
    INVALID_TERMINALS = "invalid_terminal_structure"


class TraceMode(str, Enum):
    DEFINITE = "definite"
    POSSIBLE = "possible"


@dataclass(frozen=True, order=True)
class NodeKey:
    """Stable identity for one graph node.

    ``raw_id`` must already be a string. In particular, negative connectivity
    IDs such as ``"-7796410"`` are never parsed and formatted again.
    """

    scope: NodeScope
    kind: NodeKind
    raw_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", NodeScope(self.scope))
        object.__setattr__(self, "kind", NodeKind(self.kind))
        if not isinstance(self.raw_id, str):
            raise TypeError("NodeKey.raw_id must be a string")
        if self.raw_id == "":
            raise ValueError("NodeKey.raw_id must not be empty")

    @property
    def stable_id(self) -> str:
        return f"{self.scope.value}:{self.kind.value}:{self.raw_id}"


@dataclass(frozen=True)
class Diagnostic:
    """One non-destructive data or model diagnostic."""

    code: str
    severity: DiagnosticSeverity
    subject: str
    message: str
    source_row_ids: tuple[str, ...] = ()
    raw_target_id: str | None = None
    candidate_node_keys: tuple[NodeKey, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "severity", DiagnosticSeverity(self.severity))
        object.__setattr__(
            self, "source_row_ids", tuple(str(v) for v in self.source_row_ids)
        )
        object.__setattr__(
            self, "candidate_node_keys", tuple(self.candidate_node_keys)
        )


@dataclass(frozen=True)
class TopologyNode:
    """One catalog-backed incidence-graph node."""

    key: NodeKey
    name: str | None = None
    equipment_type_code: str | None = None
    equipment_type_name: str | None = None
    feeder_id: str | None = None
    station_id: str | None = None
    room_id: str | None = None
    voltage_type_code: str | None = None
    source_row_ids: tuple[str, ...] = ()
    composite_switch_id: str | None = None
    composite_member_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "composite_member_ids", tuple(self.composite_member_ids))
        object.__setattr__(
            self, "source_row_ids", tuple(str(v) for v in self.source_row_ids)
        )


@dataclass(frozen=True)
class TopologyEdge:
    """One source-evidenced incidence edge."""

    edge_id: str
    kind: TopologyEdgeKind
    source: NodeKey
    target: NodeKey
    source_row_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", TopologyEdgeKind(self.kind))
        object.__setattr__(
            self, "source_row_ids", tuple(str(v) for v in self.source_row_ids)
        )
        expected = {
            TopologyEdgeKind.EQUIPMENT_TERMINAL: {
                NodeKind.EQUIPMENT,
                NodeKind.TERMINAL,
            },
            TopologyEdgeKind.LINE_END_TERMINAL: {
                NodeKind.LINE_END,
                NodeKind.TERMINAL,
            },
            TopologyEdgeKind.TERMINAL_CONNECTIVITY_NODE: {
                NodeKind.TERMINAL,
                NodeKind.CONNECTIVITY_NODE,
            },
        }[self.kind]
        if {self.source.kind, self.target.kind} != expected:
            raise ValueError(
                f"{self.kind.value} has invalid endpoints: "
                f"{self.source.kind.value}, {self.target.kind.value}"
            )


@dataclass(frozen=True)
class IncidenceTopology:
    """Complete immutable topology derived from one ProjectContext."""

    dataset_fingerprint: str
    public_api_version: str
    context_version: str
    schema_contract_version: str
    nodes: tuple[TopologyNode, ...]
    edges: tuple[TopologyEdge, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        node_keys = [node.key for node in self.nodes]
        if len(node_keys) != len(set(node_keys)):
            raise ValueError("IncidenceTopology contains duplicate node keys")
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("IncidenceTopology contains duplicate edge IDs")
        known = set(node_keys)
        if any(e.source not in known or e.target not in known for e in self.edges):
            raise ValueError("IncidenceTopology contains an edge with a missing node")

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def nodes_by_key(self) -> Mapping[NodeKey, TopologyNode]:
        return MappingProxyType({node.key: node for node in self.nodes})

    def nodes_of_kind(
        self,
        kind: NodeKind | str,
        *,
        scope: NodeScope | str | None = None,
    ) -> tuple[TopologyNode, ...]:
        wanted_kind = NodeKind(kind)
        wanted_scope = NodeScope(scope) if scope is not None else None
        return tuple(
            node
            for node in self.nodes
            if node.key.kind is wanted_kind
            and (wanted_scope is None or node.key.scope is wanted_scope)
        )


@dataclass(frozen=True)
class GraphBuildResult:
    topology: IncidenceTopology
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))


@dataclass(frozen=True)
class ResolvedFeeder:
    selector: str
    raw_id: str
    name: str | None
    matched_by: SelectorMatch
    source_row_ids: tuple[str, ...] = ()
    start_station_id: str | None = None
    voltage_type_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw_id, str):
            raise TypeError("ResolvedFeeder.raw_id must be a string")
        object.__setattr__(self, "matched_by", SelectorMatch(self.matched_by))
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))

    @property
    def feeder_id(self) -> str:
        return self.raw_id


@dataclass(frozen=True)
class ResolvedStation:
    selector: str
    raw_id: str
    name: str | None
    matched_by: SelectorMatch
    source_row_ids: tuple[str, ...] = ()
    feeder_ids: tuple[str, ...] = ()
    voltage_type_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw_id, str):
            raise TypeError("ResolvedStation.raw_id must be a string")
        object.__setattr__(self, "matched_by", SelectorMatch(self.matched_by))
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))
        object.__setattr__(self, "feeder_ids", tuple(self.feeder_ids))

    @property
    def station_id(self) -> str:
        return self.raw_id


@dataclass(frozen=True)
class EquipmentOperatingState:
    """Latest effective state for one switch-like equipment node."""

    equipment_key: NodeKey
    state: EquipmentState
    basis: OperatingBasis
    assumed: bool
    observation_time: datetime | None = None
    source_row_ids: tuple[str, ...] = ()
    raw_states: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.equipment_key.kind is not NodeKind.EQUIPMENT:
            raise ValueError("EquipmentOperatingState requires an equipment NodeKey")
        object.__setattr__(self, "state", EquipmentState(self.state))
        object.__setattr__(self, "basis", OperatingBasis(self.basis))
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))
        object.__setattr__(self, "raw_states", tuple(self.raw_states))
        if self.assumed and self.basis is not OperatingBasis.NO_TELEMETRY:
            raise ValueError("assumed states require an explicit no-telemetry basis")
        if self.assumed and self.state is not EquipmentState.CLOSED:
            raise ValueError("a no-telemetry default state must be closed")
        if self.basis is OperatingBasis.TELEMETRY_CONFLICT and (
            self.state is not EquipmentState.UNKNOWN
        ):
            raise ValueError("conflicting telemetry must remain unknown")

    @property
    def equipment_id(self) -> str:
        return self.equipment_key.raw_id

    @property
    def effective_closed(self) -> bool | None:
        if self.state is EquipmentState.CLOSED:
            return True
        if self.state is EquipmentState.OPEN:
            return False
        return None


@dataclass(frozen=True)
class TieSideEvidence:
    connectivity_node_key: NodeKey
    adjacent_equipment_keys: tuple[NodeKey, ...]
    feeder_ids: tuple[str, ...]
    source_anchor_keys: tuple[NodeKey, ...] = ()
    conductive_component_id: str | None = None
    representative_source_path_keys: tuple[NodeKey, ...] = ()
    feeder_identity_basis: str = "direct_adjacent_non_switch"

    def __post_init__(self) -> None:
        if self.connectivity_node_key.kind is not NodeKind.CONNECTIVITY_NODE:
            raise ValueError("TieSideEvidence requires a connectivity-node key")
        object.__setattr__(
            self, "adjacent_equipment_keys", tuple(self.adjacent_equipment_keys)
        )
        object.__setattr__(self, "feeder_ids", tuple(self.feeder_ids))
        object.__setattr__(self, "source_anchor_keys", tuple(self.source_anchor_keys))
        object.__setattr__(self, "feeder_identity_basis", str(self.feeder_identity_basis))
        object.__setattr__(
            self,
            "representative_source_path_keys",
            tuple(self.representative_source_path_keys),
        )
        if any(
            key.kind is not NodeKind.CONNECTIVITY_NODE
            for key in self.source_anchor_keys
        ):
            raise ValueError("source anchors must be connectivity-node keys")
        if self.representative_source_path_keys:
            if self.representative_source_path_keys[0] != self.connectivity_node_key:
                raise ValueError("representative source path must start at its side node")
            if self.representative_source_path_keys[-1] not in self.source_anchor_keys:
                raise ValueError("representative source path must end at a source anchor")

    @property
    def source_reachable(self) -> bool:
        return bool(self.source_anchor_keys)


@dataclass(frozen=True)
class TieAssessment:
    equipment_key: NodeKey
    terminal_keys: tuple[NodeKey, ...]
    sides: tuple[TieSideEvidence, ...]
    operating_state: EquipmentOperatingState | None
    classification: TieAuditClass
    feeder_pair: tuple[str, str] | None
    rationale: str
    terminal_room_id: str | None = None
    terminal_room_excluded: bool = False

    def __post_init__(self) -> None:
        if self.equipment_key.kind is not NodeKind.EQUIPMENT:
            raise ValueError("TieAssessment requires an equipment key")
        object.__setattr__(self, "terminal_keys", tuple(self.terminal_keys))
        object.__setattr__(self, "sides", tuple(self.sides))
        object.__setattr__(self, "classification", TieAuditClass(self.classification))
        if self.feeder_pair is not None:
            if len(self.feeder_pair) != 2:
                raise ValueError("feeder_pair must contain exactly two feeder IDs")
            object.__setattr__(self, "feeder_pair", tuple(self.feeder_pair))


@dataclass(frozen=True)
class TieRelation:
    switch_key: NodeKey
    feeder_a_id: str
    feeder_b_id: str
    side_node_keys: tuple[NodeKey, NodeKey]
    operating_state: EquipmentOperatingState
    classification: TieAuditClass = TieAuditClass.CONFIRMED_OPEN_TIE
    source_row_ids: tuple[str, ...] = ()
    relation_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.switch_key.kind is not NodeKind.EQUIPMENT:
            raise ValueError("TieRelation requires an equipment switch key")
        if len(self.side_node_keys) != 2:
            raise ValueError("TieRelation requires exactly two side nodes")
        object.__setattr__(self, "side_node_keys", tuple(self.side_node_keys))
        object.__setattr__(self, "classification", TieAuditClass(self.classification))
        object.__setattr__(
            self, "source_row_ids", tuple(str(value) for value in self.source_row_ids)
        )
        object.__setattr__(
            self, "relation_sources", tuple(str(value) for value in self.relation_sources)
        )

    @property
    def canonical_pair(self) -> tuple[str, str]:
        return tuple(sorted((self.feeder_a_id, self.feeder_b_id)))

    @property
    def identity_key(
        self,
    ) -> tuple[NodeKey, tuple[tuple[str, NodeKey], tuple[str, NodeKey]]]:
        """Return the state-independent switch/feeder/side identity."""

        ordered_sides = tuple(
            sorted(
                (
                    (self.feeder_a_id, self.side_node_keys[0]),
                    (self.feeder_b_id, self.side_node_keys[1]),
                ),
                key=lambda item: (item[0], item[1].stable_id),
            )
        )
        return self.switch_key, ordered_sides


@dataclass(frozen=True)
class SourceAnchor:
    connectivity_node_key: NodeKey
    distribution_terminal_keys: tuple[NodeKey, ...]
    transmission_terminal_keys: tuple[NodeKey, ...]

    def __post_init__(self) -> None:
        if self.connectivity_node_key.kind is not NodeKind.CONNECTIVITY_NODE:
            raise ValueError("SourceAnchor requires a connectivity-node key")
        object.__setattr__(
            self,
            "distribution_terminal_keys",
            tuple(self.distribution_terminal_keys),
        )
        object.__setattr__(
            self,
            "transmission_terminal_keys",
            tuple(self.transmission_terminal_keys),
        )


@dataclass(frozen=True)
class SourceBus:
    """One main-grid substation bus (type 1301) treated as a power source."""

    equipment_key: NodeKey
    station_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.equipment_key.kind is not NodeKind.EQUIPMENT:
            raise ValueError("SourceBus requires an equipment key")


@dataclass(frozen=True)
class TracePath:
    source_anchor: SourceAnchor
    node_keys: tuple[NodeKey, ...]
    edge_ids: tuple[str, ...]
    assumed_closed_switch_keys: tuple[NodeKey, ...] = ()
    unknown_switch_keys: tuple[NodeKey, ...] = ()
    source_bus: SourceBus | None = None
    expected_station_id: str | None = None
    crossed_feeder_ids: tuple[str, ...] = ()
    resolution_reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "crossed_feeder_ids", tuple(self.crossed_feeder_ids))
        object.__setattr__(self, "node_keys", tuple(self.node_keys))
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        object.__setattr__(
            self,
            "assumed_closed_switch_keys",
            tuple(self.assumed_closed_switch_keys),
        )
        object.__setattr__(
            self, "unknown_switch_keys", tuple(self.unknown_switch_keys)
        )
        if self.node_keys and len(self.edge_ids) != len(self.node_keys) - 1:
            raise ValueError("TracePath edge count must be one less than node count")

    @property
    def hop_count(self) -> int:
        return len(self.edge_ids)

    @property
    def assumption_based(self) -> bool:
        return bool(self.assumed_closed_switch_keys or self.unknown_switch_keys)

    @property
    def source_status(self) -> str:
        return "bus_reached" if self.source_bus is not None else "interface_only"

    @property
    def ownership_status(self) -> str:
        actual = self.source_bus.station_id if self.source_bus is not None else None
        if actual and self.expected_station_id and actual != self.expected_station_id:
            return "station_mismatch"
        if self.crossed_feeder_ids:
            return "cross_feeder"
        if actual and self.expected_station_id:
            return "aligned"
        return "unverified"

    @property
    def display_label(self) -> str:
        if self.source_bus is None:
            return "源端已定位（源母线未解析）"
        if self.ownership_status == "station_mismatch":
            return "跨站可达电源路径"
        if self.crossed_feeder_ids:
            return "跨馈线可达电源路径"
        return "当前供电路径"


@dataclass(frozen=True)
class BackupSupplyPath:
    """One backup supply path to a substation bus via a closed tie switch."""

    source_bus_key: NodeKey
    node_keys: tuple[NodeKey, ...]
    edge_ids: tuple[str, ...]
    tie_switch_key: NodeKey
    switches_to_close: tuple[NodeKey, ...] = ()
    opposite_feeder_id: str | None = None

    def __post_init__(self) -> None:
        if self.tie_switch_key.kind is not NodeKind.EQUIPMENT:
            raise ValueError("BackupSupplyPath requires an equipment tie switch key")
        if self.source_bus_key.kind is not NodeKind.EQUIPMENT:
            raise ValueError("BackupSupplyPath requires an equipment source bus key")
        object.__setattr__(self, "node_keys", tuple(self.node_keys))
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        object.__setattr__(
            self, "switches_to_close", tuple(self.switches_to_close)
        )
        if len(self.edge_ids) != len(self.node_keys) - 1:
            raise ValueError("BackupSupplyPath edge count must be one less than node count")

    @property
    def hop_count(self) -> int:
        return len(self.edge_ids)


@dataclass(frozen=True)
class TraceResult:
    target_key: NodeKey
    mode: TraceMode
    source_anchors: tuple[SourceAnchor, ...]
    paths: tuple[TracePath, ...]
    suppressed_path_count: int
    diagnostics: tuple[Diagnostic, ...] = ()
    suppressed_path_counts_by_anchor: Mapping[str, int] = field(default_factory=dict)
    backup_paths: tuple[BackupSupplyPath, ...] = ()
    backup_evaluated_open_switch_count: int = 0
    source_buses: tuple[SourceBus, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", TraceMode(self.mode))
        object.__setattr__(self, "source_anchors", tuple(self.source_anchors))
        object.__setattr__(self, "paths", tuple(self.paths))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        object.__setattr__(self, "backup_paths", tuple(self.backup_paths))
        object.__setattr__(self, "source_buses", tuple(self.source_buses))
        suppressed_by_anchor = {
            str(key): int(value)
            for key, value in self.suppressed_path_counts_by_anchor.items()
        }
        object.__setattr__(
            self,
            "suppressed_path_counts_by_anchor",
            MappingProxyType(suppressed_by_anchor),
        )
        if self.suppressed_path_count < 0:
            raise ValueError("suppressed_path_count must not be negative")
        if any(value < 0 for value in suppressed_by_anchor.values()):
            raise ValueError("per-anchor suppressed path counts must not be negative")
        if sum(suppressed_by_anchor.values()) != self.suppressed_path_count:
            raise ValueError("per-anchor suppressed path counts must match the total")
        if self.backup_evaluated_open_switch_count < 0:
            raise ValueError("backup_evaluated_open_switch_count must not be negative")

    @property
    def source_anchor_count(self) -> int:
        return len(self.source_anchors)

    @property
    def reachable_source_anchor_count(self) -> int:
        # ``source_anchors`` is populated independently from the capped list
        # of materialized paths, so this remains exact when one anchor fills
        # the eight-path evidence budget before later anchors are rendered.
        return len(self.source_anchors)


@dataclass(frozen=True)
class OperatingSnapshot:
    """Immutable switch-state overlay for one incidence topology."""

    dataset_fingerprint: str
    observation_time: datetime | None
    equipment_states: tuple[EquipmentOperatingState, ...]
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "equipment_states", tuple(self.equipment_states))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        keys = [item.equipment_key for item in self.equipment_states]
        if len(keys) != len(set(keys)):
            raise ValueError("OperatingSnapshot contains duplicate equipment states")

    @property
    def states(self) -> tuple[EquipmentOperatingState, ...]:
        return self.equipment_states

    @property
    def states_by_key(self) -> Mapping[NodeKey, EquipmentOperatingState]:
        return MappingProxyType(
            {item.equipment_key: item for item in self.equipment_states}
        )

    def state_for(self, equipment_key: NodeKey) -> EquipmentOperatingState | None:
        return next(
            (item for item in self.equipment_states if item.equipment_key == equipment_key),
            None,
        )


class ContextContractError(ValueError):
    """The supplied ProjectContext does not satisfy the 2_3 input contract."""


class SelectorResolutionError(LookupError):
    def __init__(
        self,
        entity_kind: str,
        selector: str,
        candidate_ids: tuple[str, ...] = (),
    ) -> None:
        self.entity_kind = entity_kind
        self.selector = selector
        self.candidate_ids = candidate_ids
        suffix = f"; candidates={','.join(candidate_ids)}" if candidate_ids else ""
        super().__init__(f"cannot uniquely resolve {entity_kind} {selector!r}{suffix}")


class SelectorNotFoundError(SelectorResolutionError):
    pass


class SelectorAmbiguousError(SelectorResolutionError):
    pass
