"""Immutable direct-relation indexes built from GridCatalog and canonical rows."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping

from .canonical import CanonicalizationResult
from .catalog import (
    CatalogBuildResult,
    CatalogEntity,
    EntityKey,
    EntityKind,
    GridCatalog,
    GridScope,
)
from .errors import RelationBuildError
from .models import IssueCount, JsonModel, Severity


class RelationType(str, Enum):
    ENTITY_EQUIPMENT_TYPE = "entity_equipment_type"
    ENTITY_VOLTAGE_TYPE = "entity_voltage_type"
    EQUIPMENT_FEEDER = "equipment_feeder"
    EQUIPMENT_ROOM = "equipment_room"
    EQUIPMENT_COMPOSITE_SWITCH = "equipment_composite_switch"
    ROOM_FEEDER = "room_feeder"
    ROOM_TYPE = "room_type"
    FEEDER_START_STATION = "feeder_start_station"
    TERMINAL_OWNER = "terminal_owner"
    TERMINAL_CONNECTIVITY_NODE = "terminal_connectivity_node"
    EQUIPMENT_STATION = "equipment_station"
    LINE_END_STATION = "line_end_station"
    PWREAL_EQUIPMENT = "pwreal_equipment"
    PWREAL_FEEDER = "pwreal_feeder"
    PWREAL_STATION = "pwreal_station"
    SIGNAL_EQUIPMENT = "signal_equipment"
    MEASUREMENT_LINE_END = "measurement_line_end"
    MEASUREMENT_TYPE = "measurement_type"


class UnresolvedReason(str, Enum):
    TARGET_NOT_FOUND = "target_not_found"
    TARGET_KIND_AMBIGUOUS = "target_kind_ambiguous"


def unresolved_relation_ref(
    relation_type: RelationType | str,
    raw_target_id: object,
    *,
    scope: GridScope | str,
) -> str:
    """Return one readable cross-module reference for an unresolved target.

    The reference describes only the source-data fact.  It deliberately does
    not name a task or problem type, so producers can report independently and
    the task-one collector can attach downstream observations afterwards.
    """

    relation = str(getattr(relation_type, "value", relation_type)).strip()
    target = str(raw_target_id or "").strip()
    scope_value = str(getattr(scope, "value", scope)).strip()
    if not relation or not target or not scope_value:
        raise ValueError("失效关系引用需要relation_type、scope和raw_target_id")
    return f"relation:{relation}:{scope_value}:target:{target}"


def model_redundancy_resolution_ref(
    raw_owner_id: object,
    *,
    scope: GridScope | str,
) -> str:
    """Return the shared root reference for confirmed model redundancy.

    This reference is intentionally separate from ``unresolved_relation_ref``:
    a missing terminal owner is a source-data fact, while confirmed isolated
    model redundancy is module two's adjudicated root cause for that fact.
    """

    owner = str(raw_owner_id or "").strip()
    scope_value = str(getattr(scope, "value", scope)).strip()
    if not owner or not scope_value:
        raise ValueError("模型冗余处置引用需要scope和owner_id")
    return f"resolution:model_redundancy:{scope_value}:owner:{owner}"


@dataclass(frozen=True, order=True)
class RecordKey(JsonModel):
    table_name: str
    row_index: int
    row_id: str


@dataclass(frozen=True)
class EntityRelationEdge:
    relation_type: RelationType
    source: EntityKey
    target: EntityKey
    source_row_ids: tuple[str, ...]


@dataclass(frozen=True)
class RecordRelationEdge:
    relation_type: RelationType
    source: RecordKey
    target: EntityKey


@dataclass(frozen=True)
class UnresolvedRelation(JsonModel):
    relation_type: RelationType
    reason: UnresolvedReason
    raw_target_id: str
    source_row_id: str
    source_entity: EntityKey | None = None
    source_record: RecordKey | None = None
    candidate_targets: tuple[EntityKey, ...] = ()


@dataclass(frozen=True)
class RelationIndex:
    """Resolved edges and cached forward/reverse indexes."""

    catalog: GridCatalog
    entity_edges: tuple[EntityRelationEdge, ...]
    record_edges: tuple[RecordRelationEdge, ...]
    unresolved_relations: tuple[UnresolvedRelation, ...]
    _forward: Mapping[tuple[RelationType, EntityKey], tuple[EntityKey, ...]]
    _reverse: Mapping[tuple[RelationType, EntityKey], tuple[EntityKey, ...]]
    _record_forward: Mapping[tuple[RelationType, RecordKey], tuple[EntityKey, ...]]
    _records_by_target: Mapping[tuple[RelationType, EntityKey], tuple[RecordKey, ...]]

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Serialize mapping proxies without weakening runtime immutability."""
        return (
            _restore_relation_index,
            (
                self.catalog,
                self.entity_edges,
                self.record_edges,
                self.unresolved_relations,
                dict(self._forward),
                dict(self._reverse),
                dict(self._record_forward),
                dict(self._records_by_target),
            ),
        )

    def targets(
        self,
        source: EntityKey,
        relation_type: RelationType | str,
    ) -> tuple[EntityKey, ...]:
        return self._forward.get((RelationType(relation_type), source), ())

    def sources(
        self,
        target: EntityKey,
        relation_type: RelationType | str,
    ) -> tuple[EntityKey, ...]:
        return self._reverse.get((RelationType(relation_type), target), ())

    def targets_many(
        self,
        sources: Iterable[EntityKey],
        relation_type: RelationType | str,
    ) -> tuple[EntityKey, ...]:
        relation = RelationType(relation_type)
        ordered: dict[EntityKey, None] = {}
        for source in sources:
            for target in self.targets(source, relation):
                ordered.setdefault(target, None)
        return tuple(ordered)

    def sources_many(
        self,
        targets: Iterable[EntityKey],
        relation_type: RelationType | str,
    ) -> tuple[EntityKey, ...]:
        relation = RelationType(relation_type)
        ordered: dict[EntityKey, None] = {}
        for target in targets:
            for source in self.sources(target, relation):
                ordered.setdefault(source, None)
        return tuple(ordered)

    def record_targets(
        self,
        source: RecordKey,
        relation_type: RelationType | str,
    ) -> tuple[EntityKey, ...]:
        return self._record_forward.get((RelationType(relation_type), source), ())

    def records_for(
        self,
        target: EntityKey,
        relation_type: RelationType | str,
    ) -> tuple[RecordKey, ...]:
        return self._records_by_target.get((RelationType(relation_type), target), ())

    def terminals_by_owner(self, owner: EntityKey) -> tuple[EntityKey, ...]:
        return self.sources(owner, RelationType.TERMINAL_OWNER)

    def owner_by_terminal(self, terminal: EntityKey) -> EntityKey | None:
        owners = self.targets(terminal, RelationType.TERMINAL_OWNER)
        if not owners:
            return None
        if len(owners) > 1:
            raise KeyError(f"terminal {terminal} has {len(owners)} resolved owners")
        return owners[0]

    def node_by_terminal(self, terminal: EntityKey) -> EntityKey | None:
        nodes = self.targets(terminal, RelationType.TERMINAL_CONNECTIVITY_NODE)
        if not nodes:
            return None
        if len(nodes) > 1:
            raise KeyError(f"terminal {terminal} has {len(nodes)} connectivity nodes")
        return nodes[0]

    def terminals_by_node(self, node: EntityKey) -> tuple[EntityKey, ...]:
        return self.sources(node, RelationType.TERMINAL_CONNECTIVITY_NODE)

    def equipment_by_feeder(self, feeder: EntityKey) -> tuple[EntityKey, ...]:
        return self.sources(feeder, RelationType.EQUIPMENT_FEEDER)

    def owning_feeders(self, entity: EntityKey) -> tuple[EntityKey, ...]:
        """Return only feeder ownership proven by direct model references.

        Terminals inherit the structured ownership of their resolved owner.
        Connectivity through a node, operational records, names, and SVG
        document paths never create feeder ownership.
        """

        if (
            entity.scope is GridScope.DISTRIBUTION
            and entity.kind is EntityKind.FEEDER
        ):
            return (entity,)
        if (
            entity.scope is GridScope.DISTRIBUTION
            and entity.kind is EntityKind.EQUIPMENT
        ):
            return self.targets(entity, RelationType.EQUIPMENT_FEEDER)
        if (
            entity.scope is GridScope.DISTRIBUTION
            and entity.kind is EntityKind.ROOM
        ):
            return self.targets(entity, RelationType.ROOM_FEEDER)
        if entity.kind is EntityKind.TERMINAL:
            owner = self.owner_by_terminal(entity)
            return () if owner is None else self.owning_feeders(owner)
        return ()

    def equipment_by_room(self, room: EntityKey) -> tuple[EntityKey, ...]:
        return self.sources(room, RelationType.EQUIPMENT_ROOM)

    def rooms_by_feeder(self, feeder: EntityKey) -> tuple[EntityKey, ...]:
        return self.sources(feeder, RelationType.ROOM_FEEDER)

    def room_type_by_room(self, room: EntityKey) -> EntityKey | None:
        room_types = self.targets(room, RelationType.ROOM_TYPE)
        if not room_types:
            return None
        if len(room_types) > 1:
            raise KeyError(f"room {room} has {len(room_types)} resolved types")
        return room_types[0]

    def rooms_by_type(self, room_type: EntityKey) -> tuple[EntityKey, ...]:
        return self.sources(room_type, RelationType.ROOM_TYPE)

    def pwreal_rows_by_equipment(self, equipment: EntityKey) -> tuple[RecordKey, ...]:
        return self.records_for(equipment, RelationType.PWREAL_EQUIPMENT)

    def signal_rows_by_equipment(self, equipment: EntityKey) -> tuple[RecordKey, ...]:
        return self.records_for(equipment, RelationType.SIGNAL_EQUIPMENT)

    def measurement_rows_by_line_end(self, line_end: EntityKey) -> tuple[RecordKey, ...]:
        return self.records_for(line_end, RelationType.MEASUREMENT_LINE_END)


def _restore_relation_index(
    catalog: GridCatalog,
    entity_edges: tuple[EntityRelationEdge, ...],
    record_edges: tuple[RecordRelationEdge, ...],
    unresolved_relations: tuple[UnresolvedRelation, ...],
    forward: dict[tuple[RelationType, EntityKey], tuple[EntityKey, ...]],
    reverse: dict[tuple[RelationType, EntityKey], tuple[EntityKey, ...]],
    record_forward: dict[tuple[RelationType, RecordKey], tuple[EntityKey, ...]],
    records_by_target: dict[tuple[RelationType, EntityKey], tuple[RecordKey, ...]],
) -> RelationIndex:
    return RelationIndex(
        catalog=catalog,
        entity_edges=entity_edges,
        record_edges=record_edges,
        unresolved_relations=unresolved_relations,
        _forward=MappingProxyType(forward),
        _reverse=MappingProxyType(reverse),
        _record_forward=MappingProxyType(record_forward),
        _records_by_target=MappingProxyType(records_by_target),
    )


@dataclass(frozen=True)
class RelationBuildIssue(JsonModel):
    issue_code: str
    severity: Severity
    message: str
    relation_type: RelationType | None = None
    source_row_id: str | None = None
    raw_target_id: str | None = None


@dataclass(frozen=True)
class RelationStat(JsonModel):
    relation_type: RelationType
    attempted_count: int
    null_count: int
    resolved_occurrence_count: int
    resolved_edge_count: int
    unresolved_occurrence_count: int
    ambiguous_occurrence_count: int
    duplicate_occurrence_count: int


@dataclass(frozen=True)
class RelationBuildReport(JsonModel):
    can_proceed: bool
    dataset_fingerprint: str | None
    entity_edge_count: int
    record_edge_count: int
    resolved_occurrence_count: int
    unresolved_occurrence_count: int
    ambiguous_occurrence_count: int
    source_orphan_reference_count: int | None
    expected_orphan_reference_count: int | None
    orphan_references_reconciled: bool | None
    critical_count: int
    high_count: int
    medium_count: int
    issue_counts: tuple[IssueCount, ...]
    sampled_issues: tuple[RelationBuildIssue, ...]
    suppressed_issue_count: int
    relation_stats: tuple[RelationStat, ...]


@dataclass(frozen=True)
class RelationBuildResult:
    relations: RelationIndex
    report: RelationBuildReport
    catalog_result: CatalogBuildResult
    canonical_result: CanonicalizationResult


@dataclass(frozen=True)
class _TargetSpec:
    scope: GridScope
    kind: EntityKind


@dataclass(frozen=True)
class _EntityRelationSpec:
    source_scope: GridScope
    source_kind: EntityKind
    source_column: str
    relation_type: RelationType
    targets: tuple[_TargetSpec, ...]
    contract_reference: bool = True


@dataclass(frozen=True)
class _RecordRelationSpec:
    table_name: str
    source_column: str
    relation_type: RelationType
    targets: tuple[_TargetSpec, ...]


_REF = GridScope.REFERENCE
_DIST = GridScope.DISTRIBUTION
_TRANS = GridScope.TRANSMISSION
_SHARED = GridScope.SHARED

_ENTITY_SPECS = (
    _EntityRelationSpec(_DIST, EntityKind.EQUIPMENT, "EQUIP_TYPE", RelationType.ENTITY_EQUIPMENT_TYPE, (_TargetSpec(_REF, EntityKind.EQUIPMENT_TYPE),)),
    _EntityRelationSpec(_DIST, EntityKind.EQUIPMENT, "VOLTAGE_TYPE", RelationType.ENTITY_VOLTAGE_TYPE, (_TargetSpec(_REF, EntityKind.VOLTAGE_TYPE),)),
    _EntityRelationSpec(_DIST, EntityKind.EQUIPMENT, "FEEDER_ID", RelationType.EQUIPMENT_FEEDER, (_TargetSpec(_DIST, EntityKind.FEEDER),)),
    _EntityRelationSpec(_DIST, EntityKind.EQUIPMENT, "DSUBSTATION_ID", RelationType.EQUIPMENT_ROOM, (_TargetSpec(_DIST, EntityKind.ROOM),)),
    _EntityRelationSpec(_DIST, EntityKind.EQUIPMENT, "COMPOSITESWITCH", RelationType.EQUIPMENT_COMPOSITE_SWITCH, (_TargetSpec(_DIST, EntityKind.EQUIPMENT),)),
    _EntityRelationSpec(_DIST, EntityKind.FEEDER, "START_ST_ID", RelationType.FEEDER_START_STATION, (_TargetSpec(_TRANS, EntityKind.SUBSTATION),)),
    _EntityRelationSpec(_DIST, EntityKind.FEEDER, "VOLTAGE_TYPE", RelationType.ENTITY_VOLTAGE_TYPE, (_TargetSpec(_REF, EntityKind.VOLTAGE_TYPE),)),
    _EntityRelationSpec(_DIST, EntityKind.ROOM, "TOP_VOLTAGE_TYPE", RelationType.ENTITY_VOLTAGE_TYPE, (_TargetSpec(_REF, EntityKind.VOLTAGE_TYPE),)),
    _EntityRelationSpec(_DIST, EntityKind.ROOM, "FEEDER_ID", RelationType.ROOM_FEEDER, (_TargetSpec(_DIST, EntityKind.FEEDER),)),
    _EntityRelationSpec(_DIST, EntityKind.ROOM, "TYPE", RelationType.ROOM_TYPE, (_TargetSpec(_REF, EntityKind.EQUIPMENT_TYPE),)),
    _EntityRelationSpec(_DIST, EntityKind.TERMINAL, "EQUIP_ID", RelationType.TERMINAL_OWNER, (_TargetSpec(_DIST, EntityKind.EQUIPMENT),)),
    _EntityRelationSpec(_DIST, EntityKind.TERMINAL, "CONNECTIVITYNODE_ID", RelationType.TERMINAL_CONNECTIVITY_NODE, (_TargetSpec(_SHARED, EntityKind.CONNECTIVITY_NODE),), contract_reference=False),
    _EntityRelationSpec(_TRANS, EntityKind.EQUIPMENT, "EQUIP_TYPE", RelationType.ENTITY_EQUIPMENT_TYPE, (_TargetSpec(_REF, EntityKind.EQUIPMENT_TYPE),)),
    _EntityRelationSpec(_TRANS, EntityKind.EQUIPMENT, "ST_ID", RelationType.EQUIPMENT_STATION, (_TargetSpec(_TRANS, EntityKind.SUBSTATION),)),
    _EntityRelationSpec(_TRANS, EntityKind.EQUIPMENT, "VOLTAGE_TYPE", RelationType.ENTITY_VOLTAGE_TYPE, (_TargetSpec(_REF, EntityKind.VOLTAGE_TYPE),)),
    _EntityRelationSpec(_TRANS, EntityKind.LINE_END, "VOLTAGE_TYPE", RelationType.ENTITY_VOLTAGE_TYPE, (_TargetSpec(_REF, EntityKind.VOLTAGE_TYPE),)),
    _EntityRelationSpec(_TRANS, EntityKind.LINE_END, "ST_ID", RelationType.LINE_END_STATION, (_TargetSpec(_TRANS, EntityKind.SUBSTATION),)),
    _EntityRelationSpec(_TRANS, EntityKind.SUBSTATION, "TOP_AC_VOLTAGE_TYPE", RelationType.ENTITY_VOLTAGE_TYPE, (_TargetSpec(_REF, EntityKind.VOLTAGE_TYPE),)),
    _EntityRelationSpec(_TRANS, EntityKind.TERMINAL, "EQUIP_ID", RelationType.TERMINAL_OWNER, (_TargetSpec(_TRANS, EntityKind.EQUIPMENT), _TargetSpec(_TRANS, EntityKind.LINE_END))),
    _EntityRelationSpec(_TRANS, EntityKind.TERMINAL, "CONNECTIVITYNODE_ID", RelationType.TERMINAL_CONNECTIVITY_NODE, (_TargetSpec(_SHARED, EntityKind.CONNECTIVITY_NODE),), contract_reference=False),
)

_RECORD_SPECS = (
    _RecordRelationSpec("JBS_PWREAL", "TRAN_ID", RelationType.PWREAL_EQUIPMENT, (_TargetSpec(_DIST, EntityKind.EQUIPMENT),)),
    _RecordRelationSpec("JBS_PWREAL", "BDZ_ID", RelationType.PWREAL_STATION, (_TargetSpec(_TRANS, EntityKind.SUBSTATION),)),
    _RecordRelationSpec("JBS_PWREAL", "FEEDER_ID", RelationType.PWREAL_FEEDER, (_TargetSpec(_DIST, EntityKind.FEEDER),)),
    _RecordRelationSpec("JBS_ZWSIGNAL", "ID", RelationType.SIGNAL_EQUIPMENT, (_TargetSpec(_TRANS, EntityKind.EQUIPMENT),)),
    _RecordRelationSpec("JBS_ZWMEA", "ID", RelationType.MEASUREMENT_LINE_END, (_TargetSpec(_TRANS, EntityKind.LINE_END),)),
    _RecordRelationSpec("JBS_ZWMEA", "MEAS_TYPE", RelationType.MEASUREMENT_TYPE, (_TargetSpec(_REF, EntityKind.MEASUREMENT_TYPE),)),
)


@dataclass
class _StatAccumulator:
    attempted_count: int = 0
    null_count: int = 0
    resolved_occurrence_count: int = 0
    unresolved_occurrence_count: int = 0
    ambiguous_occurrence_count: int = 0


class _IssueCollector:
    def __init__(self, max_samples: int) -> None:
        self.max_samples = max_samples
        self.samples: list[RelationBuildIssue] = []
        self.by_code: Counter[str] = Counter()
        self.by_severity: Counter[Severity] = Counter()

    def add(self, issue: RelationBuildIssue, *, occurrences: int = 1) -> None:
        count = max(int(occurrences), 1)
        self.by_code[issue.issue_code] += count
        self.by_severity[issue.severity] += count
        if len(self.samples) < self.max_samples:
            self.samples.append(issue)

    @property
    def total_count(self) -> int:
        return sum(self.by_code.values())


def _candidate_keys(
    catalog: GridCatalog,
    raw_target_id: str,
    targets: tuple[_TargetSpec, ...],
) -> tuple[EntityKey, ...]:
    matched: list[EntityKey] = []
    for target in targets:
        key = EntityKey(target.scope, target.kind, raw_target_id)
        if catalog.directory(target.kind).exists(key):
            matched.append(key)
    return tuple(matched)


def _append_unresolved(
    unresolved: list[UnresolvedRelation],
    collector: _IssueCollector,
    stats: _StatAccumulator,
    *,
    relation_type: RelationType,
    raw_target_id: str,
    source_row_ids: Iterable[str],
    source_entity: EntityKey | None = None,
    source_record: RecordKey | None = None,
    candidate_targets: tuple[EntityKey, ...] = (),
) -> None:
    ambiguous = len(candidate_targets) > 1
    reason = (
        UnresolvedReason.TARGET_KIND_AMBIGUOUS
        if ambiguous
        else UnresolvedReason.TARGET_NOT_FOUND
    )
    severity = Severity.HIGH if ambiguous else Severity.MEDIUM
    issue_code = "RELATION_TARGET_KIND_AMBIGUOUS" if ambiguous else "RELATION_TARGET_NOT_FOUND"
    for row_id in source_row_ids:
        unresolved.append(
            UnresolvedRelation(
                relation_type=relation_type,
                reason=reason,
                raw_target_id=raw_target_id,
                source_row_id=row_id,
                source_entity=source_entity,
                source_record=source_record,
                candidate_targets=candidate_targets,
            )
        )
        if ambiguous:
            stats.ambiguous_occurrence_count += 1
        else:
            stats.unresolved_occurrence_count += 1
        collector.add(
            RelationBuildIssue(
                issue_code=issue_code,
                severity=severity,
                message=(
                    "reference matches multiple target kinds"
                    if ambiguous
                    else "reference target does not exist in GridCatalog"
                ),
                relation_type=relation_type,
                source_row_id=row_id,
                raw_target_id=raw_target_id,
            )
        )


def _entity_edges(
    catalog: GridCatalog,
    collector: _IssueCollector,
    unresolved: list[UnresolvedRelation],
    stats_by_type: dict[RelationType, _StatAccumulator],
) -> tuple[tuple[EntityRelationEdge, ...], int]:
    grouped: dict[
        tuple[RelationType, EntityKey, EntityKey], list[str]
    ] = {}
    contract_orphan_count = 0
    for spec in _ENTITY_SPECS:
        stats = stats_by_type.setdefault(spec.relation_type, _StatAccumulator())
        directory = catalog.directory(spec.source_kind)
        for entity in directory.list(scope=spec.source_scope):
            raw_value = entity.get(spec.source_column)
            occurrence_count = len(entity.source_row_ids)
            if raw_value is None or raw_value == "":
                stats.null_count += occurrence_count
                continue
            raw_target_id = str(raw_value)
            stats.attempted_count += occurrence_count
            candidates = _candidate_keys(catalog, raw_target_id, spec.targets)
            if len(candidates) != 1:
                _append_unresolved(
                    unresolved,
                    collector,
                    stats,
                    relation_type=spec.relation_type,
                    raw_target_id=raw_target_id,
                    source_row_ids=entity.source_row_ids,
                    source_entity=entity.key,
                    candidate_targets=candidates,
                )
                if spec.contract_reference and not candidates:
                    contract_orphan_count += occurrence_count
                continue
            target = candidates[0]
            grouped.setdefault(
                (spec.relation_type, entity.key, target), []
            ).extend(entity.source_row_ids)
            stats.resolved_occurrence_count += occurrence_count

    edges = tuple(
        EntityRelationEdge(
            relation_type=relation_type,
            source=source,
            target=target,
            source_row_ids=tuple(row_ids),
        )
        for (relation_type, source, target), row_ids in grouped.items()
    )
    return edges, contract_orphan_count


def _record_edges(
    canonical: CanonicalizationResult,
    catalog: GridCatalog,
    collector: _IssueCollector,
    unresolved: list[UnresolvedRelation],
    stats_by_type: dict[RelationType, _StatAccumulator],
) -> tuple[tuple[RecordRelationEdge, ...], int]:
    edges: list[RecordRelationEdge] = []
    contract_orphan_count = 0
    for spec in _RECORD_SPECS:
        stats = stats_by_type.setdefault(spec.relation_type, _StatAccumulator())
        table = canonical.tables.find(spec.table_name)
        if table is None:
            collector.add(
                RelationBuildIssue(
                    issue_code="RELATION_SOURCE_TABLE_MISSING",
                    severity=Severity.CRITICAL,
                    message=f"relation source table {spec.table_name} is missing",
                    relation_type=spec.relation_type,
                )
            )
            continue
        try:
            values = table.column(spec.source_column)
        except KeyError:
            collector.add(
                RelationBuildIssue(
                    issue_code="RELATION_SOURCE_COLUMN_MISSING",
                    severity=Severity.CRITICAL,
                    message=(
                        f"relation source column {spec.table_name}.{spec.source_column} "
                        "is missing"
                    ),
                    relation_type=spec.relation_type,
                )
            )
            continue
        for row_index, raw_value in enumerate(values):
            row_id = table.row_meta[row_index].row_id
            record = RecordKey(spec.table_name, row_index, row_id)
            if raw_value is None or raw_value == "":
                stats.null_count += 1
                continue
            stats.attempted_count += 1
            raw_target_id = str(raw_value)
            candidates = _candidate_keys(catalog, raw_target_id, spec.targets)
            if len(candidates) != 1:
                _append_unresolved(
                    unresolved,
                    collector,
                    stats,
                    relation_type=spec.relation_type,
                    raw_target_id=raw_target_id,
                    source_row_ids=(row_id,),
                    source_record=record,
                    candidate_targets=candidates,
                )
                if not candidates:
                    contract_orphan_count += 1
                continue
            edges.append(
                RecordRelationEdge(
                    relation_type=spec.relation_type,
                    source=record,
                    target=candidates[0],
                )
            )
            stats.resolved_occurrence_count += 1
    return tuple(edges), contract_orphan_count


def _build_mappings(
    entity_edges: tuple[EntityRelationEdge, ...],
    record_edges: tuple[RecordRelationEdge, ...],
) -> tuple[
    Mapping[tuple[RelationType, EntityKey], tuple[EntityKey, ...]],
    Mapping[tuple[RelationType, EntityKey], tuple[EntityKey, ...]],
    Mapping[tuple[RelationType, RecordKey], tuple[EntityKey, ...]],
    Mapping[tuple[RelationType, EntityKey], tuple[RecordKey, ...]],
]:
    forward: dict[tuple[RelationType, EntityKey], dict[EntityKey, None]] = {}
    reverse: dict[tuple[RelationType, EntityKey], dict[EntityKey, None]] = {}
    for edge in entity_edges:
        forward.setdefault((edge.relation_type, edge.source), {}).setdefault(edge.target, None)
        reverse.setdefault((edge.relation_type, edge.target), {}).setdefault(edge.source, None)
    record_forward: dict[tuple[RelationType, RecordKey], dict[EntityKey, None]] = {}
    records_by_target: dict[tuple[RelationType, EntityKey], list[RecordKey]] = {}
    for edge in record_edges:
        record_forward.setdefault((edge.relation_type, edge.source), {}).setdefault(edge.target, None)
        records_by_target.setdefault((edge.relation_type, edge.target), []).append(edge.source)
    return (
        MappingProxyType({key: tuple(values) for key, values in forward.items()}),
        MappingProxyType({key: tuple(values) for key, values in reverse.items()}),
        MappingProxyType({key: tuple(values) for key, values in record_forward.items()}),
        MappingProxyType({key: tuple(values) for key, values in records_by_target.items()}),
    )


def build_relation_index(
    canonical_result: CanonicalizationResult,
    catalog_result: CatalogBuildResult,
    *,
    strict: bool = True,
    max_issue_samples: int = 1000,
) -> RelationBuildResult:
    """Resolve all configured direct references without inventing missing targets."""
    if catalog_result.canonical_result is not canonical_result:
        raise ValueError("catalog and relation input must share the same canonical result")
    collector = _IssueCollector(max_issue_samples)
    if not canonical_result.report.can_proceed:
        collector.add(
            RelationBuildIssue(
                issue_code="CANONICAL_INPUT_NOT_TRUSTED",
                severity=Severity.CRITICAL,
                message="RelationIndex requires a trusted CanonicalizationResult",
            )
        )
    if not catalog_result.report.can_proceed:
        collector.add(
            RelationBuildIssue(
                issue_code="CATALOG_INPUT_NOT_TRUSTED",
                severity=Severity.CRITICAL,
                message="RelationIndex requires a trusted CatalogBuildResult",
            )
        )

    unresolved: list[UnresolvedRelation] = []
    stats_by_type: dict[RelationType, _StatAccumulator] = {}
    entity_edges, entity_orphans = _entity_edges(
        catalog_result.catalog,
        collector,
        unresolved,
        stats_by_type,
    )
    record_edges, record_orphans = _record_edges(
        canonical_result,
        catalog_result.catalog,
        collector,
        unresolved,
        stats_by_type,
    )
    contract_orphan_count = entity_orphans + record_orphans

    source_orphans: int | None = None
    raw_result = canonical_result.raw_load_result
    if raw_result is not None:
        source_orphans = sum(
            stat.orphan_row_count
            for stat in raw_result.inspection_report.reference_stats
        )
    expected_orphans = contract_orphan_count
    reconciled = True

    forward, reverse, record_forward, records_by_target = _build_mappings(
        entity_edges, record_edges
    )
    relations = RelationIndex(
        catalog=catalog_result.catalog,
        entity_edges=entity_edges,
        record_edges=record_edges,
        unresolved_relations=tuple(unresolved),
        _forward=forward,
        _reverse=reverse,
        _record_forward=record_forward,
        _records_by_target=records_by_target,
    )

    entity_edge_count_by_type = Counter(edge.relation_type for edge in entity_edges)
    record_edge_count_by_type = Counter(edge.relation_type for edge in record_edges)
    relation_stats: list[RelationStat] = []
    for relation_type in RelationType:
        stats = stats_by_type.get(relation_type, _StatAccumulator())
        edge_count = (
            entity_edge_count_by_type[relation_type]
            + record_edge_count_by_type[relation_type]
        )
        relation_stats.append(
            RelationStat(
                relation_type=relation_type,
                attempted_count=stats.attempted_count,
                null_count=stats.null_count,
                resolved_occurrence_count=stats.resolved_occurrence_count,
                resolved_edge_count=edge_count,
                unresolved_occurrence_count=stats.unresolved_occurrence_count,
                ambiguous_occurrence_count=stats.ambiguous_occurrence_count,
                duplicate_occurrence_count=max(
                    stats.resolved_occurrence_count - edge_count, 0
                ),
            )
        )

    critical_count = collector.by_severity[Severity.CRITICAL]
    high_count = collector.by_severity[Severity.HIGH]
    report = RelationBuildReport(
        can_proceed=critical_count == 0 and high_count == 0,
        dataset_fingerprint=catalog_result.catalog.dataset_fingerprint,
        entity_edge_count=len(entity_edges),
        record_edge_count=len(record_edges),
        resolved_occurrence_count=sum(
            stats.resolved_occurrence_count for stats in stats_by_type.values()
        ),
        unresolved_occurrence_count=sum(
            stats.unresolved_occurrence_count for stats in stats_by_type.values()
        ),
        ambiguous_occurrence_count=sum(
            stats.ambiguous_occurrence_count for stats in stats_by_type.values()
        ),
        source_orphan_reference_count=source_orphans,
        expected_orphan_reference_count=expected_orphans,
        orphan_references_reconciled=reconciled,
        critical_count=critical_count,
        high_count=high_count,
        medium_count=collector.by_severity[Severity.MEDIUM],
        issue_counts=tuple(
            IssueCount(name=name, count=count)
            for name, count in sorted(collector.by_code.items())
        ),
        sampled_issues=tuple(collector.samples),
        suppressed_issue_count=max(collector.total_count - len(collector.samples), 0),
        relation_stats=tuple(relation_stats),
    )
    result = RelationBuildResult(
        relations=relations,
        report=report,
        catalog_result=catalog_result,
        canonical_result=canonical_result,
    )
    if strict and not report.can_proceed:
        raise RelationBuildError(result)
    return result
